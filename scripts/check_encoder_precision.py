"""Frozen synthetic validation of four complete graphs, without tuning on the results."""
from collections import Counter
import gc
from pathlib import Path

from run_encoder_precision import (OUT, BASE, FRAMES, read, sha, durable, draw_field,
                                   xrt_own_pid, cpu_session, npu_session, metric)
from audit_encoder_lite12_preempt import summary_stats, parse_worker_xrt
from run_encoder_npu import DEFAULT_EXPORT
from wide_gemm_probe import context

MODELS = {'base': BASE, 'mix': OUT/'20261213T122208Z-06590a',
          'global': OUT/'20261213T122951Z-85d35e', 'dual': OUT/'20261213T123241Z-a497a2'}
MID = OUT/'20261213T123804Z-5df60a'


def signal(gen, f):
    import numpy as np
    j = np.arange(128)[:, None]
    t = np.linspace(0, 1, f)
    x = gen.normal(-0.45, 0.07, (128, f))
    track = gen.uniform(8, 18) + 2*np.sin(gen.uniform(3, 12)*t)
    for n in range(1, 7):
        x += (0.45 + 0.28*np.sin(23*t+n))*np.exp(-((j-n*track)/3)**2)
    return x[None].astype('f')


def reference(d):
    import numpy as np
    artifacts = read(DEFAULT_EXPORT/'export.json')['artifacts']
    for key in ('encoder_dynamic.onnx','weights.f32'):
        assert sha(DEFAULT_EXPORT/key) == artifacts[key]
    session = cpu_session(DEFAULT_EXPORT/'encoder_dynamic.onnx')
    gen = np.random.default_rng(851043)
    manifest = []
    for f in FRAMES:
        inputs = []
        for i in range(16):
            x = draw_field(gen, i, f) if i<12 else signal(gen, f)
            y = session.run(None,{session.get_inputs()[0].name:x})[0]
            assert y.shape == (13*(f//100),2048) and np.isfinite(y).all()
            inputs.append(x)
            np.save(d/f'cpu-{f}-{i}.npy',y)
        np.save(d/f'inputs-{f}.npy',np.stack(inputs))
        manifest.append({'frames':f,'inputs':sha(d/f'inputs-{f}.npy'),
                         'refs':[sha(d/f'cpu-{f}-{i}.npy') for i in range(16)]})
    durable(d/'synthetic.json',manifest)


def run(d, folder, key, f):
    import os
    import numpy as np
    model = MID if key=='midpoint' else MODELS[key]
    m = read(model/'private/plan.json')['models']['candidate'][str(f)]
    root = Path(m['source'])
    assert sha(root/'encoder.onnx') == m['model_sha256']
    assert sha(root/'encoder_contexts.bin') == m['context_sha256']
    assert 'No hardware contexts running' in context(folder,'before')
    s = npu_session(root/'encoder.onnx',folder,profile=True)
    origin = Path(read(d/'launch.json')['source_run']) if key=='midpoint' else d
    xs = np.load(origin/f'inputs-{f}.npy')
    hashes = []
    for i,x in enumerate(xs):
        y = s.run(None,{'mel':x})[0]
        assert y.shape == (13*(f//100),2048) and np.isfinite(y).all()
        assert not np.any(np.all(y==0,axis=0)) and not np.any(np.all(y==0,axis=1))
        out = folder/f'{i}.npy'
        np.save(out,y)
        hashes.append(sha(out))
    prof = s.end_profiling()
    xrt = xrt_own_pid(folder,'after')
    del s
    gc.collect()
    assert 'No hardware contexts running' in context(folder,'cleanup')
    durable(folder/'check.json',dict(pid=os.getpid(),profile=prof,hashes=hashes,xrt=xrt,model=m))


def verify(d, extension=False, destination=None):
    import numpy as np
    report = {'models':{}, 'shapes':list(FRAMES), 'seed':851043, 'per_shape':16,
              'screen':{}, 'scope':'additional synthetic windows only; CPU M2 reference; no timing or human labels'}
    source = Path(read(d/'launch.json')['source_run']) if extension else d
    for key in [*MODELS, *(['midpoint'] if extension else [])]:
        metrics, total = [], 0
        for item in read(source/'synthetic.json'):
            f = item['frames']
            folder = (d if key=='midpoint' else source)/f'{key}-{f}'
            check = read(folder/'check.json')
            assert sha(source/f'inputs-{f}.npy') == item['inputs']
            events = [e['args'] for e in read(check['profile']) if e.get('args',{}).get('provider')]
            n = (3 + (f!=400) + 2*(key=='dual') + (key=='midpoint'))*16
            expected = Counter({'Split':16,'Concat':16}) if f!=400 else Counter()
            if key != 'base':
                count = 48 if key in ('dual','midpoint') else 16
                expected.update({'Mul':count,'Add':count})
            assert Counter(e['op_name'] for e in events if e['provider']=='CPUExecutionProvider') == expected
            assert len(events) == sum(expected.values())+n
            assert sum(e['provider']=='VitisAIExecutionProvider' for e in events) == n
            assert check['xrt'] == dict(submitted=n,completed=n)
            assert parse_worker_xrt(folder/'after.txt',check['pid']) == n
            total += n
            for i in range(16):
                p = source/f'cpu-{f}-{i}.npy'
                assert sha(p) == item['refs'][i]
                assert sha(folder/f'{i}.npy') == check['hashes'][i]
                y = np.load(folder/f'{i}.npy')
                if key=='dual':
                    a, b = [np.load(source/f'{k}-{f}/{i}.npy') for k in ('global','mix')]
                    assert y.tobytes() == ((a+b)*np.float32(0.5)).tobytes()
                metrics.append(metric(y,np.load(p)))
        assert len(metrics)==64
        rel = np.array([r['relative_l2'] for r in metrics])
        if key == 'base':
            base = rel
        report['models'][key] = dict(xrt=total, improved_vs_base=int(sum(rel<base)),
            worse_vs_base=int(sum(rel>base)), equal_vs_base=int(sum(rel==base)),
            by_shape={str(f):summary_stats(z) for f,z in zip(FRAMES,rel.reshape(4,16))},
            by_field={name:summary_stats(rel.reshape(4,16)[:,ids].ravel())
                      for name,ids in zip(['white','quiet','smooth','padded','harmonic'],
                                          [range(i,12,4) for i in range(4)]+[range(12,16)])},
            **{k:summary_stats([r[k] for r in metrics]) for k in ('max_abs','mean_abs','relative_l2','cosine')})
    if extension:
        assert read(source/'summary.json')['models'] == {k:report['models'][k] for k in MODELS}
        report.update(previous_run=source.name, midpoint_is_additional_check=True)
    for k,z in read(source/'screen.json').items():
        report['screen'][k] = dict(cpu=z['real']['cpu']['relative_l2'],gpu=z['real']['gpu']['relative_l2'],
                                   synthetic=z['synthetic'])
    checked = [read(p) for p in d.glob('*/resources.json') if p.parent.name != 'verify']
    assert len(checked)==(4 if extension else 26) and all(x['exit_code']==0 and not x['remaining_processes'] for x in checked)
    report.update(run=d.name, source=read(d/'launch.json')['head'], peak_sampled_bytes=max(x['peak_sampled_bytes'] for x in checked),
                  minimum_available_bytes=min(x['min_host_available_bytes'] for x in checked))
    if destination:
        report.update(recovered_without_inference=destination.name)
    durable((destination or d)/'summary.json',report)
