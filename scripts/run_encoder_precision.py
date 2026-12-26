"""Numerical experiments on the balanced Encoder. All arrays are server private."""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import uuid

from project_config import ROOT, asset, load_config
from run_encoder_c1 import guarded
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha
from run_encoder_pairfusion import GIB, limits, read, cpu_session, npu_session, metric
from run_encoder_frontsplit import WINDOW_PLAN
from run_encoder_lite12_preempt import PREV_INTACT, FRAMES, CELLS, xrt_own_pid, group_run_shm

BASE = ROOT / 'results/encoder-lite12-preempt/l12p-20261213T115909Z-f74af2'
OUT = ROOT / 'results/encoder-precision'
PLAN = BASE / 'private/plan.json'
PLAN_SHA = '4730161f1e48130bd6eeb184dfbe57e6c26af0850fe218d7cb218e275801c6df'


def cases():
    assert sha(PLAN) == PLAN_SHA
    rows = read(PLAN)['cases']
    assert Counter(c['cohort'] for c in rows) == {'synthetic': 8, 'real': 6}
    for c in rows:
        for w in c['windows']:
            assert sha(w['mel']) == w['mel_sha256']
            for r in w['references'].values():
                assert sha(r['path']) == r['sha256']
            assert sha(BASE / 'private/functional' / (w['key'] + '.candidate.f32')) == w['references']['baseline']['sha256']
    return rows


def spec(cid):
    d = (PREV_INTACT if cid.endswith('_t12_proj') else BASE) / 'components' / cid
    ev = read(d / 'evidence.json')
    assert ev['all_npu'] and ev['partition_info']['enable_preemption'] == 1
    assert sha(d / 'context.onnx_VITISAI.bin') == ev['context_bin_sha256']
    return d, ev


def outputs(d, variant, w, stage):
    return d / f"{variant}-{w['key']}-{stage}.npy"


def run_component(d, folder, cid, variants, cpu=False, selected=None):
    import numpy as np
    from wide_gemm_probe import context
    component, ev = spec(cid)
    if cpu:
        assert sha(ev['source_model']) == ev['source_model_sha256']
        session = cpu_session(ev['source_model'])
    else:
        assert 'No hardware contexts running' in context(folder, 'before')
        session = npu_session(component / 'context.onnx', folder, profile=True)
    name = session.get_inputs()[0].name
    calls = 0
    saved = {}

    def predict(x):
        nonlocal calls
        y = session.run(None, {name: np.ascontiguousarray(x)})[0]
        calls += 1
        assert np.isfinite(y).all()
        return y

    for c in (cases() if selected is None else selected):
        for w in c['windows']:
            f = w['frames']
            if cid.startswith('convonly'):
                b = int(cid[-1])
                start = 0
                for i, size in enumerate(WINDOW_PLAN[f]['conv_chunks']):
                    if size == b:
                        x = np.fromfile(w['mel'], '<f4').reshape(1, 128, f)
                        y = predict(x[:, :, start:start+100*b])
                        assert y.shape == (b, 480, 16, 13)
                        p = outputs(d, variants[0], w, f'conv{i}')
                        np.save(p, y)
                        saved[p.name] = sha(p)
                    start += 100 * size
                assert start == f
                continue
            if not cid.startswith(f'f{f}_'):
                continue
            for v in variants:
                if cid.endswith('_co_t12'):
                    x = conv_input(d, v, w, reuse_base=selected is not None)
                    stage = 'mid'
                else:
                    if selected is not None and v == 'midpoint':
                        x = (np.load(outputs(d, 'mix', w, 'mid')) +
                             np.load(outputs(d, 'global', w, 'mid'))) * np.float32(0.5)
                    elif selected is not None and v.startswith(('local-', 'chain-')):
                        x = np.load(outputs(d, 'mix', w, 'mid'))
                        with np.load(d/(v+'.npz')) as params:
                            x = x*params['gain'] + params['bias']
                    elif v == 'midpoint':
                        x = (np.load(outputs(OUT/'20261213T122018Z-182d61', 'mix', w, 'mid')) +
                             np.load(outputs(OUT/'20261213T122925Z-7ae0eb', 'global', w, 'mid'))) * np.float32(0.5)
                    elif read(d/'launch.json').get('candidate') == 'body':
                        prev = Path(read(d/'launch.json')['source_run'])
                        x = np.load(outputs(prev, 'mix', w, 'mid'))
                        with np.load(d/(v+'.npz')) as params:
                            x = x*params['gain'] + params['bias']
                    else:
                        x = np.load(outputs(d, v, w, 'mid'))
                    stage = 'final'
                y = predict(x)
                assert y.shape == (f // 100 * 13, 1024 if stage == 'mid' else 2048)
                if stage == 'final' and v == 'base':
                    assert y.tobytes() == Path(w['references']['baseline']['path']).read_bytes()
                p = outputs(d, v, w, stage)
                np.save(p, y)
                saved[p.name] = sha(p)
    assert calls > 0
    report = dict(component=cid, cpu=cpu, calls=calls, outputs=saved,
                  model_sha256=ev['source_model_sha256'], context_sha256=ev['context_bin_sha256'])
    if not cpu:
        events = read(session.end_profiling())
        counts = Counter(e['args']['provider'] for e in events if e.get('args', {}).get('provider'))
        assert counts == {'VitisAIExecutionProvider': calls}, counts
        xrt = xrt_own_pid(folder, 'after')
        assert xrt == dict(submitted=calls, completed=calls)
        report.update(providers=counts, xrt=xrt, pid=os.getpid())
        del session
        gc.collect()
        assert 'No hardware contexts running' in context(folder, 'cleanup')
    durable(folder / 'evidence.json', report)


def fit_body(d, folder, cpu):
    """Same-input local error vs cumulative error at block 12 on 24 synthetic windows."""
    import numpy as np
    fit = Path(read(d / 'launch.json')['source_run'])
    comp, ev = spec('f400_co_t12')
    assert sha(ev['source_model']) == ev['source_model_sha256']
    s = cpu_session(ev['source_model']) if cpu else npu_session(comp / 'context.onnx', folder, profile=True)
    with np.load(fit/'mix.npz') as params:
        for i in range(24):
            a = np.load(fit/f'fit-npu/{i}.npy')*params['gain'] + params['bias']
            for key, arr in [('local', a), ('chain', np.load(fit/f'fit-cpu/{i}.npy'))][:2 if cpu else 1]:
                y = s.run(None, {s.get_inputs()[0].name:arr})[0]
                assert y.shape == (52,1024) and np.isfinite(y).all()
                np.save(folder/f'{key}-{i}.npy', y)
    if not cpu:
        counts = Counter(e['args']['provider'] for e in read(s.end_profiling()) if e.get('args',{}).get('provider'))
        assert counts == {'VitisAIExecutionProvider':24}
        assert xrt_own_pid(folder, 'after') == dict(submitted=24, completed=24)
        return
    x = np.concatenate([np.load(d/f'body-npu/local-{i}.npy') for i in range(24)]).astype('d')
    for kind in ['local', 'chain']:
        y = np.concatenate([np.load(folder/f'{kind}-{i}.npy') for i in range(24)]).astype('d')
        a = x - x.mean(0)
        gain = ((a*(y-y.mean(0))).sum(0)/(a*a).sum(0).clip(1e-14)).clip(0.96, 1.04)
        for key, scale in [('affine', gain), ('offset', np.ones_like(gain))]:
            bias = (y-x*scale).mean(0)
            np.savez(d/f'{kind}-{key}.npz', gain=scale.astype('f'), bias=bias.astype('f'))


def draw_field(gen, i, f=400):
    import numpy as np
    m = gen.standard_normal((1, 128, f))
    if i % 4 == 0:
        x = gen.uniform(0.03, 0.14) * m
    elif i % 4 == 1:
        x = gen.uniform(-0.25, 0.4) + gen.uniform(0.001, 0.035) * m
    else:
        smooth = sum(np.roll(m, (j,k), axis=(1,2)) for j in range(5) for k in range(5))/5
        x = gen.uniform(-0.35,0.35) + gen.uniform(0.10,0.36) * smooth + gen.uniform(0.02,0.1)*m
        if i % 4 == 3:
            x = np.maximum(x, gen.uniform(-0.75,-0.05))
            x[:, :, -gen.integers(1,100):] = 0
    return x.astype('f')


def spatial_fit(d, folder, cpu):
    import numpy as np
    comp, ev = spec('convonly_u4')
    assert sha(ev['source_model']) == ev['source_model_sha256']
    s = cpu_session(ev['source_model']) if cpu else npu_session(comp / 'context.onnx', folder, profile=True)
    gen = np.random.default_rng(712594)
    count = 96
    sums = np.zeros((4,480,16,13), dtype='d')
    for i in range(count):
        out = s.run(None, {'mel':draw_field(gen,i)})[0]
        assert out.shape == (4,480,16,13) and np.isfinite(out).all()
        np.save(folder/f'{i}.npy',out)
        if cpu:
            x = np.load(d/f'spatial-npu/{i}.npy').astype('d')
            y = out.astype('d')
            sums += np.stack([u.sum(0) for u in (x,y,x*x,x*y)])
    if not cpu:
        evs = read(s.end_profiling())
        counts = Counter(e['args']['provider'] for e in evs if e.get('args',{}).get('provider'))
        assert counts == {'VitisAIExecutionProvider':count}
        assert xrt_own_pid(folder, 'after') == dict(submitted=count,completed=count)
        return
    mx, my, xx, xy = sums/(count*4)
    var, cov = xx-mx*mx, xy-mx*my
    regularizer = var.mean((1,2),keepdims=True)
    channel = cov.mean((1,2),keepdims=True)/regularizer.clip(1e-14)
    for v, scale in [('global',channel), ('pixel',cov/var.clip(1e-14)),
                     ('pooled',(cov+regularizer*channel)/(var+regularizer).clip(1e-14))]:
        scale = scale.clip(0.94,1.06)
        np.savez(d/f'{v}.npz',gain=scale.astype('f'),bias=(my-mx*scale).astype('f'))


def calibration(study, folder, cpu):
    """Calibrate on synthetic fields only, with separate white and correlated input regimes."""
    import numpy as np
    component, ev = spec('convonly_u4')
    if cpu:
        assert sha(ev['source_model']) == ev['source_model_sha256']
        s = cpu_session(ev['source_model'])
    else:
        s = npu_session(component / 'context.onnx', folder, profile=True)
    gen = np.random.default_rng(318573)
    for i in range(24):
        if i < 8:
            x = gen.normal(0, (0.04, 0.08, 0.12, 0.16)[i % 4], (1, 128, 400))
        else:
            m = gen.normal(0, 1, (1, 128, 400))
            z = sum(np.roll(m, (j, k), axis=(1, 2)) for j in range(5) for k in range(5)) / 5
            x = gen.uniform(-0.3, 0.5) + gen.uniform(0.08, 0.4) * z + 0.06*m
        y = s.run(None, {'mel': x.astype('f')})[0]
        assert y.shape == (4, 480, 16, 13) and np.isfinite(y).all()
        np.save(folder / f'{i}.npy', y)
    if not cpu:
        counts = Counter(e['args']['provider'] for e in read(s.end_profiling()) if e.get('args', {}).get('provider'))
        assert counts == {'VitisAIExecutionProvider': 24}
        assert xrt_own_pid(folder, 'after') == dict(submitted=24, completed=24)
        return
    # Fit the residual with a shared gain per channel and a position-specific offset.
    for kind, ids in [('white', range(8)), ('smooth', range(8, 24)), ('mix', range(24))]:
        x, y = [np.concatenate([np.load(study / ('fit-' + dev) / f'{i}.npy') for i in ids]).astype('d')
                for dev in ('npu', 'cpu')]
        mx, my = x.mean(0), y.mean(0)
        a = np.sum((x-mx)*(y-my), axis=(0, 2, 3))/np.sum((x-mx)**2, axis=(0, 2, 3)).clip(1e-14)
        a = a.clip(0.94, 1.06).reshape(480, 1, 1)
        np.savez(study / (kind+'.npz'), gain=a.astype('f'), bias=(my-a*mx).astype('f'),
                 offset=(my-mx).astype('f'))


def conv_input(d, v, w, reuse_base=False):
    import numpy as np
    source = read(d / 'launch.json').get('source_run')
    key = 'base' if source or (reuse_base and v != 'fpconv') else v
    x = np.concatenate([np.load(outputs(Path(source) if source else d, key, w, f'conv{i}'))
                        for i in range(len(WINDOW_PLAN[w['frames']]['conv_chunks']))])
    if v in ('base', 'fpconv'):
        return x
    if v == 'gain':
        return x / np.float32(1.016)
    if v == 'blend':
        with np.load(OUT/'20261213T122018Z-182d61/mix.npz') as a, np.load(OUT/'20261213T122925Z-7ae0eb/global.npz') as b:
            vals = [(a[k]+b[k])*np.float32(0.5) for k in ('gain','bias')]
            return x*vals[0] + vals[1]
    with np.load(d / (v.split('-')[0]+'.npz')) as params:
        if v.endswith('-offset'):
            return x + params['offset']
        return x * params['gain'] + params['bias']


def summarize(d, variants, selected=None):
    import numpy as np
    data = {}
    for v in variants:
        real = []
        synth = {}
        for c in (cases() if selected is None else selected):
            ws = c['windows']
            y = np.concatenate([np.load(outputs(d, v, w, 'final')) for w in ws])
            row = {}
            for ref in ws[0]['references']:
                t = np.concatenate([np.fromfile(w['references'][ref]['path'], '<f4').reshape(w['shape']) for w in ws])
                row[ref] = metric(y, t)
            if c['cohort'] == 'real':
                real.append(row)
            else:
                synth[c['id']] = row['cpu']
        data[v] = {'synthetic': synth, 'real': {
            r: {k: float(np.mean([x[r][k] for x in real])) for k in real[0][r]} for r in real[0]}}
    durable(d / 'screen.json', data)


def add_branch(m, frames, extra, midpoint=False):
    """Share the NPU convolutions, reuse both trunk contexts and average in FP32."""
    import copy
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh
    g = m.graph
    ep = [n for n in g.node if n.op_type=='EPContext']
    if midpoint:
        tail = copy.deepcopy(ep[-1])
        del g.node[-1]
    else:
        ep[-1].output[0] = 'path_a'
    g.initializer.extend([nh.from_array(extra[k], 'extra_'+k) for k in ('gain','bias')])
    g.initializer.append(nh.from_array(np.array(0.5, dtype='f'),'half'))
    g.node.append(h.make_node('Mul',['v20','extra_gain'],['scaled_b'],name='scale_b'))
    g.node.append(h.make_node('Add',['scaled_b','extra_bias'],['corrected_b'],name='correct_b'))
    for j,(inp,out) in enumerate([('corrected_b','mid_b'),('mid_b','path_b')]):
        if midpoint and j:
            break
        n = copy.deepcopy(ep[j-2])
        n.input[0], n.output[0] = inp, out
        index = len(ep)+j-int(midpoint)
        n.name = f'encoder_context_{index}'
        for attr in n.attribute:
            if attr.name=='partition_name':
                attr.s = n.name.encode()
            if attr.name=='index':
                attr.i = index
        g.node.append(n)
    tokens = frames//100*13
    if midpoint:
        g.value_info.append(h.make_tensor_value_info('corrected_b',onnx.TensorProto.FLOAT,[frames//100,480,16,13]))
        for key in ('mid_b','mean_mid'):
            g.value_info.append(h.make_tensor_value_info(key,onnx.TensorProto.FLOAT,[tokens,1024]))
        g.node.append(h.make_node('Add',['v363','mid_b'],['sum_mid'],name='sum_mid'))
        g.node.append(h.make_node('Mul',['sum_mid','half'],['mean_mid'],name='mean_mid'))
        tail.input[0] = 'mean_mid'
        tail.name = f'encoder_context_{len(ep)}'
        for attr in tail.attribute:
            if attr.name=='partition_name':
                attr.s = tail.name.encode()
            if attr.name=='index':
                attr.i = len(ep)
        g.node.append(tail)
        return
    for key, shape in [('corrected_b',[frames//100,480,16,13]), ('mid_b',[tokens,1024]),
                       ('path_a',[tokens,2048]), ('path_b',[tokens,2048])]:
        g.value_info.append(h.make_tensor_value_info(key,onnx.TensorProto.FLOAT,shape))
    g.node.append(h.make_node('Add',['path_a','path_b'],['sum_ab'],name='sum_ab'))
    g.node.append(h.make_node('Mul',['sum_ab','half'],['audio_embeddings'],name='mean_ab'))


def dual_metadata(meta, midpoint=False):
    import copy
    nodes = meta['metaDef']
    if midpoint:
        tail = nodes.pop()
        second = copy.deepcopy(nodes[-1])
        second.update(id=tail['id'],inputs=['corrected_b'],outputs=['mid_b'])
        tail.update(id=f'vaiml_par_{len(nodes)+1}',inputs=['mean_mid'])
        nodes.extend([second,tail])
        return
    nodes[-1]['outputs'] = ['path_a']
    previous = nodes[-2:]
    for n, (inp,out) in zip(previous,[('corrected_b','mid_b'),('mid_b','path_b')]):
        new = copy.deepcopy(n)
        new.update(id=f'vaiml_par_{len(nodes)}', inputs=[inp], outputs=[out])
        nodes.append(new)


def pack(d, source, variant):
    """Insert explicit host-side FP32 calibration between frozen NPU components."""
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh
    p = read(PLAN)
    p['models']['baseline'] = p['models']['candidate']
    p['models']['candidate'] = {}
    p['runtime_provider_extra']['baseline'] = {}
    dual = variant in ('dual','midpoint')
    params = np.load(source / (('global' if dual else variant) + '.npz'))
    if dual:
        extra = np.load(OUT/'20261213T122018Z-182d61/mix.npz')
    for f in FRAMES:
        old = p['models']['baseline'][str(f)]
        orig = Path(old['source'])
        target = d / 'models' / str(f)
        target.mkdir(parents=True)
        assert sha(orig / 'encoder.onnx') == old['model_sha256']
        assert sha(orig / 'encoder_contexts.bin') == old['context_sha256']
        m = onnx.load(orig / 'encoder.onnx', load_external_data=False)
        g = m.graph
        ep = [n for n in g.node if n.op_type == 'EPContext']
        assert list(ep[-2].input) == ['v20']
        ep[-2].input[0] = 'calibrated'
        i = next(i for i,n in enumerate(g.node) if n.name == ep[-2].name)
        g.initializer.extend([nh.from_array(params[k], k) for k in ('gain', 'bias')])
        g.node.insert(i, h.make_node('Mul', ['v20', 'gain'], ['scaled'], name='channel_gain'))
        g.node.insert(i+1, h.make_node('Add', ['scaled', 'bias'], ['calibrated'], name='position_offset'))
        g.value_info.append(h.make_tensor_value_info('calibrated', onnx.TensorProto.FLOAT, [f//100,480,16,13]))
        if dual:
            add_branch(m,f,extra,variant=='midpoint')
        onnx.checker.check_model(m)
        onnx.save(m, target / 'encoder.onnx')
        with tarfile.open(orig / 'encoder_contexts.bin') as src, tarfile.open(target / 'encoder_contexts.bin', 'w') as dst:
            meta = json.load(src.extractfile('context.json'))
            assert meta['metaDef'][-2]['inputs'] == ['v20']
            meta['metaDef'][-2]['inputs'] = ['calibrated']
            if dual:
                dual_metadata(meta,variant=='midpoint')
            blob = json.dumps(meta).encode()
            info = tarfile.TarInfo('context.json')
            info.size = len(blob)
            dst.addfile(info, io.BytesIO(blob))
            dst.addfile(src.getmember('compiled.rai'), src.extractfile('compiled.rai'))
        p['models']['candidate'][str(f)] = dict(source=str(target), model_sha256=sha(target/'encoder.onnx'),
                                                context_sha256=sha(target/'encoder_contexts.bin'))
    p.update(baseline_commit='1f5bb20', baseline_run=str(BASE), variant=variant)
    (d / 'private').mkdir()
    durable(d / 'private/plan.json', p)


def controller(d):
    limits(12)
    root = asset(load_config(), 'npu_runtime_root')
    states = {}
    def job(tag, *args, cpu=False):
        folder = d / tag
        folder.mkdir()
        cmd = [d / 'runner.py', 'child', d, folder, *args]
        if cpu:
            cmd = [root / 'venv/bin/python', '-B', *cmd]
        else:
            cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
                   ROOT / 'npu/activate_npu.sh', root / 'ryzen-1.9.0-venv/bin/python', '-B', *cmd]
        durable(d / 'state.json', dict(current=tag, finished=states))
        result = guarded(['prlimit', '--as=' + str((6 if cpu else 12)*GIB), '--core=0', *cmd], folder,
                         {'memory_enforcement': 'AS + tree RSS', 'host_reserve_gib': 8,
                          'rss_stop_gib': 4 if cpu else 8, 'child_timeout_s': 300})
        assert result['exit_code'] == 0 and not result['remaining_processes'], tag
        states[tag] = round(result['elapsed_s'], 3)

    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert available() >= 16 * GIB and not model_processes()
        config = read(d / 'launch.json')
        if config['candidate'] == 'recheck':
            job('verify','verify','recheck',cpu=True)
            durable(d / 'state.json',dict(current='complete',finished=states))
            return
        if config['candidate'] == 'extend':
            for f in FRAMES:
                job(f'midpoint-{f}','validation','midpoint',str(f))
            job('verify','verify','extend',cpu=True)
            durable(d / 'state.json', dict(current='complete',finished=states))
            return
        if config['candidate'] == 'validate':
            for f in FRAMES:
                job(f'f{f}_co_t12', 'npu', f'f{f}_co_t12', 'blend')
                job(f'f{f}_t12_proj', 'npu', f'f{f}_t12_proj', 'blend', 'midpoint')
            job('summary','summary','blend','midpoint',cpu=True)
            job('reference','reference',cpu=True)
            for key in ('base','mix','global','dual'):
                for f in FRAMES:
                    job(f'{key}-{f}','validation',key,str(f))
            job('verify','verify',cpu=True)
            durable(d / 'state.json', dict(current='complete',finished=states))
            return
        if config['candidate'] == 'body':
            job('body-npu', 'body-npu')
            job('body-cpu', 'body-cpu', cpu=True)
            variants = [kind+'-'+key for kind in ('local','chain') for key in ('affine','offset')]
            for f in FRAMES:
                job(f'f{f}_t12_proj', 'npu', f'f{f}_t12_proj', *variants)
            job('summary', 'summary', *variants, cpu=True)
            durable(d / 'state.json', dict(current='complete', finished=states))
            return
        if config['candidate'] == 'spatial':
            job('spatial-npu','spatial-npu')
            job('spatial-cpu','spatial-cpu',cpu=True)
            variants = ['global','pixel','pooled']
        elif config['candidate']:
            job('pack', 'pack', cpu=True)
            for g in ('functional', *CELLS):
                job('group-' + g, 'group', g)
            durable(d / 'state.json', dict(current='complete', finished=states))
            return
        elif config['source_run']:
            job('fit-npu', 'fit-npu')
            job('fit-cpu', 'fit-cpu', cpu=True)
            variants = ['gain', 'white', 'smooth', 'mix', 'white-offset', 'smooth-offset', 'mix-offset']
        else:
            for size in (4, 3, 1):
                cid = f'convonly_u{size}'
                job(cid, 'npu', cid, 'base')
                job('cpu-' + cid, 'cpu', cid, 'fpconv', cpu=True)
            variants = ['base', 'fpconv']
        for f in FRAMES:
            for block in ('co_t12', 't12_proj'):
                cid = f'f{f}_{block}'
                job(cid, 'npu', cid, *variants)
        job('summary', 'summary', *variants, cpu=True)
        durable(d / 'state.json', dict(current='complete', finished=states))


def main():
    os.umask(0o077)
    mode, *args = sys.argv[1:]
    if mode == 'launch':
        assert len(args) <= 2
        variant = args[1] if len(args) == 2 else None
        assert variant in (None, 'mix', 'body', 'spatial', 'global', 'pixel', 'pooled', 'dual', 'validate', 'midpoint', 'extend', 'recheck')
        source = None
        if args:
            source = (OUT / args[0]).resolve()
            assert source.parent == OUT
            if variant == 'recheck':
                assert read(source/'launch.json')['candidate']=='extend'
                assert read(source/'verify/resources.json')['exit_code']!=0
            else:
                assert read(source/'state.json')['current']=='complete'
        d = OUT / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6])
        d.mkdir(parents=True)
        shutil.copyfile(__file__, d / 'runner.py')
        if variant in ('validate','extend','recheck'):
            shutil.copyfile(ROOT / 'scripts/check_encoder_precision.py', d / 'check_encoder_precision.py')
        shutil.copyfile(ROOT / 'scripts/run_encoder_lite12_preempt.py', d / 'worker.py')
        durable(d / 'launch.json', dict(source=sha(__file__), baseline=PLAN_SHA, candidate=variant, source_run=str(source) if source else None,
                head=subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()))
        subprocess.run(['tmux', '-L', 'asr-precision', '-f', '/dev/null', 'new-session', '-d',
                        '-s', 'precision-' + d.name, '-c', str(d), 'env', 'PYTHONPATH=' + str(ROOT / 'scripts'),
                        'python3', '-B', str(d / 'runner.py'), 'control', str(d)], check=True)
        print(d)
    elif mode == 'control':
        with (Path(args[0]) / 'controller.log').open('w') as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            controller(Path(args[0]))
    elif mode == 'child':
        d, folder, action, *items = args
        if action == 'summary':
            summarize(Path(d), items)
        elif action == 'reference':
            from check_encoder_precision import reference
            reference(Path(d))
        elif action == 'validation':
            from check_encoder_precision import run
            run(Path(d),Path(folder),items[0],int(items[1]))
        elif action == 'verify':
            from check_encoder_precision import verify
            if items==['recheck']:
                verify(Path(read(Path(d)/'launch.json')['source_run']),True,Path(d))
            else:
                verify(Path(d),items==['extend'])
        elif action.startswith('fit-'):
            calibration(Path(d), Path(folder), action == 'fit-cpu')
        elif action.startswith('body-'):
            fit_body(Path(d), Path(folder), action == 'body-cpu')
        elif action.startswith('spatial-'):
            spatial_fit(Path(d), Path(folder), action == 'spatial-cpu')
        elif action == 'pack':
            cfg = read(Path(d) / 'launch.json')
            pack(Path(d), Path(cfg['source_run']), cfg['candidate'])
        elif action == 'group':
            group_run_shm(Path(d), items[0], Path(__file__).with_name('worker.py'))
        else:
            assert action in ('cpu', 'npu')
            run_component(Path(d), Path(folder), items[0], items[1:], action == 'cpu')
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    main()
