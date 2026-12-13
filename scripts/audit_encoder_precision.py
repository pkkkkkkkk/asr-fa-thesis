"""Recheck saved calibration, actual packages, XRT, repeats and whole-recording metrics."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

from audit_encoder_lite12_preempt import calc_metric, exact_bootstrap_mean, parse_worker_xrt, summary_stats
from run_encoder_precision import BASE, OUT, PLAN, FRAMES, CELLS, cases, outputs, read, sha, durable, ROOT


def stream_digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
    return h.hexdigest()


def packages(d, fit, v, plan):
    import numpy as np
    import onnx
    dual = v in ('dual','midpoint')
    params = np.load(fit / (('global' if dual else v) + '.npz'))
    for frames in FRAMES:
        sources = []
        for label in ['baseline', 'candidate']:
            row = plan['models'][label][str(frames)]
            src = Path(row['source'])
            assert sha(src/'encoder.onnx') == row['model_sha256']
            assert sha(src/'encoder_contexts.bin') == row['context_sha256']
            sources.append(src)
        old, new = sources
        assert old == BASE/'packed/models'/str(frames) and new == d/'models'/str(frames)
        orig = onnx.load(old/'encoder.onnx')
        edited = onnx.load(new/'encoder.onnx')
        g = edited.graph
        if v == 'midpoint':
            extra = np.load(OUT/'20261213T122018Z-182d61/mix.npz')
            for name in ['gain','bias']:
                t = next(t for t in g.initializer if t.name == 'extra_'+name)
                assert np.array_equal(onnx.numpy_helper.to_array(t),extra[name])
            assert onnx.numpy_helper.to_array(g.initializer[-1]).item()==0.5
            assert [n.op_type for n in g.node[-6:]] == ['Mul','Add','EPContext','Add','Mul','EPContext']
            assert [list(n.input) for n in g.node[-6:]] == [['v20','extra_gain'],['scaled_b','extra_bias'],
                ['corrected_b'],['v363','mid_b'],['sum_mid','half'],['mean_mid']]
            assert [n.output[0] for n in g.node[-6:]] == ['scaled_b','corrected_b','mid_b','sum_mid','mean_mid','audio_embeddings']
            del g.node[-6:-1]
            del g.value_info[-3:]
            del g.initializer[-3:]
            tail = g.node[-1]
            tail.input[0] = 'v363'
            tail.name = orig.graph.node[-1].name
            for attr in tail.attribute:
                if attr.name in ('index','partition_name'):
                    attr.CopyFrom(next(x for x in orig.graph.node[-1].attribute if x.name==attr.name))
        elif dual:
            extra = np.load(OUT/'20261213T122018Z-182d61/mix.npz')
            for key in ['gain', 'bias']:
                t = next(x for x in g.initializer if x.name == 'extra_'+key)
                assert np.array_equal(onnx.numpy_helper.to_array(t), extra[key])
            assert onnx.numpy_helper.to_array(g.initializer[-1]).item() == 0.5
            assert [n.op_type for n in g.node[-6:]] == ['Mul','Add','EPContext','EPContext','Add','Mul']
            assert [list(n.input) for n in g.node[-6:]] == [['v20','extra_gain'],['scaled_b','extra_bias'],
                ['corrected_b'],['mid_b'],['path_a','path_b'],['sum_ab','half']]
            assert [n.output[0] for n in g.node[-6:]] == ['scaled_b','corrected_b','mid_b','path_b','sum_ab','audio_embeddings']
            del g.node[-6:]
            del g.value_info[-4:]
            del g.initializer[-3:]
            assert g.node[-1].output[0] == 'path_a'
            g.node[-1].output[0] = 'audio_embeddings'
        for key in ['gain', 'bias']:
            t = next(x for x in g.initializer if x.name == key)
            assert np.array_equal(onnx.numpy_helper.to_array(t), params[key])
            g.initializer.remove(t)
        for key, ins, out in [('Mul', ['v20','gain'], 'scaled'), ('Add', ['scaled','bias'], 'calibrated')]:
            n = next(n for n in g.node if n.op_type == key)
            assert list(n.input) == ins and list(n.output) == [out]
            g.node.remove(n)
        assert g.value_info[-1].name == 'calibrated'
        del g.value_info[-1]
        ep = [n for n in g.node if n.op_type == 'EPContext']
        assert list(ep[-2].input) == ['calibrated']
        ep[-2].input[0] = 'v20'
        assert orig == edited
        with tarfile.open(old/'encoder_contexts.bin') as a, tarfile.open(new/'encoder_contexts.bin') as b:
            assert stream_digest(a.extractfile('compiled.rai')) == stream_digest(b.extractfile('compiled.rai'))
            ma, mb = (json.load(t.extractfile('context.json')) for t in [a, b])
            if v == 'midpoint':
                defs = mb['metaDef']
                assert defs[-2]['vaimlParam'] == defs[-3]['vaimlParam']
                assert defs[-2]['inputs']==['corrected_b'] and defs[-2]['outputs']==['mid_b']
                assert defs[-1]['inputs']==['mean_mid']
                defs[-1].update(inputs=['v363'],id=defs[-2]['id'])
                del defs[-2]
            elif dual:
                defs = mb['metaDef']
                assert [n['vaimlParam'] for n in defs[-2:]] == [n['vaimlParam'] for n in defs[-4:-2]]
                assert [n['inputs'] for n in defs[-2:]] == [['corrected_b'],['mid_b']]
                assert [n['outputs'] for n in defs[-2:]] == [['mid_b'],['path_b']]
                del defs[-2:]
                defs[-1]['outputs'] = ['audio_embeddings']
            assert mb['metaDef'][-2]['inputs'] == ['calibrated']
            mb['metaDef'][-2]['inputs'] = ['v20']
            assert ma == mb


def groups(d, plan):
    import numpy as np
    ops, xrt = Counter(), {}
    times = {}
    rows = {w['key']: w for c in plan['cases'] for w in c['windows']}
    for group in ('functional', *CELLS):
        path = d/'private'/group
        e = read(path/'events.json')
        func = group == 'functional'
        assert e['status'] == 'completed' and e['profile_enabled'] == func
        assert read(path/'worker-exits.json') == {str(f):0 for f in FRAMES}
        calls = plan['groups'][group]['calls']
        reqs = plan['groups'][group]['requests']
        assert len(e['calls']) == len(calls) and len(e['requests']) == len(reqs) == (36 if func else 28)
        xrt[group] = 0
        for f in FRAMES:
            worker = e['workers'][str(f)]
            meta = worker['metadata']
            assert meta['provider_options_extra'] == {} and meta['intra_op_num_threads'] == 1
            ids = [r['request_id'] for r in reqs if r['frames'] == f]
            assert [x['request_id'] for x in worker['events']] == ids == meta['registered_request_ids']
            hits = []
            for t in [e['counters'][0], e['counters'][-1]]:
                p = t['workers'][str(f)]
                raw = parse_worker_xrt(path/str(f)/p['snapshot'], meta['pid'])
                assert raw == p['submitted'] == p['completed']
                hits.append(raw)
            extra = 0 if group.endswith('baseline') else {'dual':2,'midpoint':1}.get(plan['variant'],0)
            n = ((3 if f == 400 else 4) + extra)*len(ids)
            assert hits[1]-hits[0] == n
            xrt[group] += n
            if func:
                evs = [x['args'] for x in read(worker['profile']) if x.get('args', {}).get('provider')]
                cpu = Counter(x['op_name'] for x in evs if x['provider']=='CPUExecutionProvider')
                expected = Counter({'Mul': len(ids), 'Add': len(ids)})
                if extra:
                    expected.update({'Mul':2*len(ids), 'Add':2*len(ids)})
                if f != 400:
                    expected.update({'Split':len(ids), 'Concat':len(ids)})
                assert cpu == expected
                ops.update(cpu)
                assert len(evs) == sum(cpu.values())+n == sum(cpu.values())+sum(
                    x['provider']=='VitisAIExecutionProvider' for x in evs)
        by_id = {}
        for r, expected in zip(e['requests'], reqs):
            assert all(r[k] == val for k,val in expected.items())
            w = rows[r['window_key']]
            p = Path(w['references']['baseline']['path']) if group.endswith('baseline') else (
                d/'private/functional'/(w['key']+'.candidate.f32'))
            assert sha(p) == r['output_sha256']
            by_id[r['request_id']] = p
        times[group] = {}
        for call, orig in zip(e['calls'], calls):
            assert all(call[k] == val for k,val in orig.items())
            assert (path/call['output_file']).read_bytes() == b''.join(by_id[i].read_bytes() for i in call['requests'])
            if call['phase']=='formal':
                t = call['total']
                times[group][call['case_id']] = (t['end_ns']-t['start_ns'])/1e6
    recs = [c['id'] for c in plan['cases'] if c['cohort']=='real']
    avg = {b:np.array([np.mean([times[f'r{i}-{b}'][k] for i in (1,2)]) for k in recs])
           for b in ('baseline','candidate')}
    return dict(cpu_events=ops, xrt=xrt, recording_ms={b:summary_stats(a) for b,a in avg.items()},
                delta_ms=exact_bootstrap_mean(avg['candidate']-avg['baseline']),
                round_means_ms={k:float(np.mean(list(times[k].values()))) for k in CELLS})


def audit(d, folder):
    import numpy as np
    plan = read(d/'private/plan.json')
    cfg = read(d/'launch.json')
    fit = Path(cfg['source_run'])
    v = cfg['candidate']
    assert plan['cases'] == cases() and plan['groups'] == read(PLAN)['groups']
    assert plan['models']['baseline'] == read(PLAN)['models']['candidate']
    assert plan['runtime_provider_extra'] == {'baseline':{}, 'candidate':{}}
    assert read(d/'state.json')['current'] == 'complete'
    packages(d, fit, v, plan)
    result = groups(d, plan)
    # Independent regression from saved CPU/NPU paired activations.
    prefix, n = ('spatial', 96) if v in ('global','dual','midpoint') else ('fit', 24)
    x, y = [np.vstack([np.load(fit/f'{prefix}-{dev}/{i}.npy') for i in range(n)]).astype('d')
            for dev in ('npu','cpu')]
    a, b = x.mean(0), y.mean(0)
    den = np.einsum('bcij,bcij->c', x-a, x-a)
    gain = np.einsum('bcij,bcij->c', x-a, y-b) / den.clip(1e-14)
    gain = gain.clip(0.94,1.06)[:,None,None]
    params = np.load(fit/(('global' if v in ('dual','midpoint') else v)+'.npz'))
    assert np.allclose(gain, params['gain'], rtol=1e-7)
    assert np.allclose(b-a*gain, params['bias'], rtol=1e-7)
    del x, y
    gate = read(ROOT/'configs/encoder-npu-policy.json')['vs_m2_fp32']
    real, synthetic = [], {}
    for c in plan['cases']:
        ys = []
        for w in c['windows']:
            y = np.fromfile(d/'private/functional'/(w['key']+'.candidate.f32'),'<f4').reshape(w['shape'])
            if v == 'midpoint':
                check = OUT/'20261213T123634Z-40340a'
                assert y.tobytes() == np.load(outputs(check,v,w,'final')).tobytes()
            elif v == 'dual':
                a, b = (np.fromfile(OUT/k/'private/functional'/(w['key']+'.candidate.f32'), '<f4')
                        for k in ['20261213T122208Z-06590a', '20261213T122951Z-85d35e'])
                assert y.tobytes() == ((a+b)*np.float32(0.5)).tobytes()
            else:
                assert y.tobytes() == np.load(outputs(fit,v,w,'final')).tobytes()
            assert np.isfinite(y).all()
            ys.append(y)
        arrays = {r:np.concatenate([np.fromfile(w['references'][r]['path'],'<f4').reshape(w['shape'])
                                   for w in c['windows']]) for r in c['windows'][0]['references']}
        arrays['candidate'] = np.concatenate(ys)
        row = {r:{t:calc_metric(arrays[t],arrays[r]) for t in ('baseline','candidate')}
               for r in arrays if r in ('cpu','gpu')}
        if c['cohort'] == 'real':
            real.append(row)
        else:
            entry = row['cpu']
            if c['windows'][0]['frames']==800:
                entry['historical_gate'] = {k:entry['candidate'][k] <= lim for k,lim in gate.items()}
            synthetic[c['id']] = entry
    assert len(real) == 6 and len(synthetic) == 8
    summary = {}
    for r in ('cpu','gpu'):
        summary[r] = {}
        for key in ('max_abs','mean_abs','relative_l2','cosine'):
            baseline, candidate = (np.array([t[r][b][key] for t in real]) for b in ('baseline','candidate'))
            delta = candidate - baseline
            summary[r][key] = dict(baseline=summary_stats(baseline), candidate=summary_stats(candidate),
                                   lower=int(sum(delta<0)), higher=int(sum(delta>0)), equal=int(sum(delta==0)),
                                   delta=exact_bootstrap_mean(delta))
    if v in ('global', 'dual','midpoint'):
        prev = OUT/('20261213T122208Z-06590a' if v=='global' else '20261213T122951Z-85d35e')/'private/functional'
        key = 'vs_mix' if v=='global' else 'vs_global'
        result[key] = {}
        for ref in ['cpu', 'gpu']:
            delta = []
            for c in plan['cases']:
                if c['cohort'] != 'real':
                    continue
                ws = c['windows']
                r = np.concatenate([np.fromfile(w['references'][ref]['path'],'<f4') for w in ws])
                new, old = (np.concatenate([np.fromfile(p/(w['key']+'.candidate.f32'),'<f4')
                                            for w in ws]) for p in [d/'private/functional',prev])
                delta.append(calc_metric(new,r)['relative_l2']-calc_metric(old,r)['relative_l2'])
            result[key][ref] = dict(lower=sum(x<0 for x in delta), delta=exact_bootstrap_mean(delta))
    resources = [read(f) for f in d.glob('*/resources.json')]
    assert len(resources) == 6 and all(x['exit_code']==0 and not x['remaining_processes'] for x in resources)
    result.update(status='passed_saved_evidence_checks', baseline='1f5bb20', variant=v,
                  run=d.name, fit=fit.name, replay=Path(read(fit/'launch.json')['source_run']).name,
                  real_recordings=summary, synthetic=synthetic, historical_gate=gate,
                  peak_sampled_bytes=max(x['peak_sampled_bytes'] for x in resources),
                  minimum_available_bytes=min(x['min_host_available_bytes'] for x in resources),
                  recording_units=6, development_only=True, quality_evaluated=False, numerical_acceptance='pending',
                  default_deployment_changed=False, packed_equal_to_component_replay=True)
    durable(folder/'summary.json', result)


if __name__ == '__main__':
    import fcntl
    import os
    import shutil
    import uuid
    from run_encoder_precision import limits, guarded, LOCK, available, GIB, asset, load_config
    os.umask(0o077)
    if sys.argv[1]=='child':
        audit(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        limits(12)
        d = (OUT/sys.argv[1]).resolve()
        assert d.parent == OUT and d.is_dir()
        folder = d/'audits'/uuid.uuid4().hex[:8]
        folder.mkdir(parents=True)
        shutil.copyfile(__file__, folder/'audit.py')
        print(folder)
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert available() >= 16*GIB
            r = guarded(['prlimit','--as='+str(6*GIB),'--core=0',asset(load_config(),'npu_runtime_root')/'venv/bin/python',
                         '-B',folder/'audit.py','child',d,folder], folder,
                        dict(memory_enforcement='AS + tree RSS',host_reserve_gib=8,rss_stop_gib=4,child_timeout_s=240))
            assert r['exit_code']==0 and not r['remaining_processes']
