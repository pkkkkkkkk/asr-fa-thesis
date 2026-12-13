"""Independent saved-evidence audit for balanced candidate (encoder-lite12-preempt):
1) 7 newly compiled components + 4 reused t12_proj + 2 reused isolation controls (all enable_preemption=1, use_lite=True, tp_size=2, ONNX byte-identical to 67bc8a7)
2) Packed 3/4/4/4 single-ONNX models and native RAI payload byte-equality
3) Pure single-variable 2-round AB/BA ablation vs 05bd819 + numerical comparison vs M2 CPU, M4 GPU, and 67bc8a7
4) 4-round contemporaneous Native Vulkan GPU vs balanced NPU (24 pairs, exact bootstrap CI, diagnostic profile)
Zero new inference during audit; publishes anonymous summary only.
"""
from collections import Counter
import itertools
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

from project_config import ROOT
from run_encoder_real_profile import durable, sha
from run_encoder_pairfusion import read
from run_encoder_opt3 import FRAMES, CELLS, vaiml_tool
from run_encoder_frontsplit import WINDOW_PLAN

CONTEXTS = {400: 3, 500: 4, 700: 4, 800: 4}
CPU_OP_COUNTS = {400: 0, 500: 2, 700: 2, 800: 2}
CPU_OP_NAMES = {400: set(), 500: {'Split', 'Concat'}, 700: {'Split', 'Concat'}, 800: {'Split', 'Concat'}}


def union_ms(intervals):
    if not intervals:
        return 0.0
    xs = sorted(intervals)
    cur_s, cur_e = xs[0]
    tot = 0.0
    for s, e in xs[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            tot += cur_e - cur_s
            cur_s, cur_e = s, e
    tot += cur_e - cur_s
    return tot / 1000.0


def summary_stats(values):
    import numpy as np
    a = np.asarray(values, np.float64)
    return {
        'count': len(values),
        'mean': float(a.mean()),
        'median': float(np.median(a)),
        'empirical_p95': float(np.quantile(a, 0.95, method='linear')),
        'min': float(a.min()),
        'max': float(a.max()),
    }


def simple_stats(values):
    import numpy as np
    a = np.asarray(values, np.float64)
    return {
        'count': len(values),
        'mean_ms': float(a.mean()),
        'median_ms': float(np.median(a)),
        'p95_ms': float(np.percentile(a, 95)),
        'min_ms': float(a.min()),
        'max_ms': float(a.max()),
    }


def calc_metric(actual, reference):
    import numpy as np
    a = np.asarray(actual, np.float64).ravel()
    r = np.asarray(reference, np.float64).ravel()
    diff = np.abs(a - r)
    al2 = float(np.linalg.norm(a))
    rl2 = float(np.linalg.norm(r))
    dl2 = float(np.linalg.norm(a - r))
    return {
        'max_abs': float(diff.max()),
        'mean_abs': float(diff.mean()),
        'relative_l2': float(dl2 / rl2) if rl2 > 0 else float('nan'),
        'cosine': float(np.dot(a, r) / (al2 * rl2)) if (al2 > 0 and rl2 > 0) else float('nan'),
    }


def exact_bootstrap_mean(values):
    import numpy as np
    a = np.asarray(values, np.float64)
    n = len(a)
    assert n == 6
    means = np.fromiter((sum(comb) / n for comb in itertools.product(a, repeat=n)), dtype=np.float64, count=n ** n)
    return {
        'independent_units': n,
        'resamples': int(n ** n),
        'confidence': 0.95,
        'estimate': float(a.mean()),
        'lower': float(np.quantile(means, 0.025, method='linear')),
        'upper': float(np.quantile(means, 0.975, method='linear')),
        'method': 'exact recording-paired percentile bootstrap with replacement; linear quantiles',
    }


def parse_worker_xrt(snapshot_path, pid):
    text = Path(snapshot_path).read_text()
    values = [
        tuple(map(int, m.groups()))
        for m in re.finditer(
            r'\|\s*' + str(pid) + r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',
            text,
        )
    ]
    assert values and all(a == b for a, b in values), f'XRT mismatch in {snapshot_path} for pid {pid}: {values}'
    return sum(b for a, b in values)


def audit(d, control):
    import numpy as np

    plan = read(d / 'private/plan.json')
    launch = read(control / 'launch.json')
    comps_meta = read(d / 'components.json')
    items = comps_meta['items']
    assert len(items) == 7

    # 1. Verify 7 newly compiled components (enable_preemption=1, use_lite=True, tp_size=2)
    comp_xrt_total = 0
    comp_compile_s = 0.0
    for spec in items:
        cid = spec['id']
        ev = read(d / 'components' / cid / 'evidence.json')
        assert ev['status'] == 'compiled_and_verified' and ev['all_npu'] is True
        pinfo = ev['partition_info']
        assert pinfo['use_lite'] is True and pinfo['tp_size'] == 2 and pinfo['enable_preemption'] == 1, (cid, pinfo)
        assert ev['xrt']['submitted'] == ev['xrt']['completed'] == 3 * len(spec['cases'])
        comp_xrt_total += ev['xrt']['completed']
        comp_compile_s += ev['compile_s']

    # 2. Verify packed models (3/4/4/4 EPContexts, enable_preemption=1, native payload byte-equality)
    verified_payload_files = 0
    for f in FRAMES:
        mdir = d / 'packed/models' / str(f)
        mev = read(mdir / 'evidence.json')
        assert sha(mdir / 'encoder.onnx') == mev['model_sha256'] == plan['models']['candidate'][str(f)]['model_sha256']
        assert sha(mdir / 'encoder_contexts.bin') == mev['context_sha256'] == plan['models']['candidate'][str(f)]['context_sha256']
        assert mev['context_count'] == CONTEXTS[f] and mev['enable_preemption'] == 1
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            with tarfile.open(mdir / 'encoder_contexts.bin') as arc:
                pkg = json.load(arc.extractfile('context.json'))
                assert 'enable_preemption' not in pkg['config']['sessionOptions']
                assert len(pkg['metaDef']) == CONTEXTS[f]
                rai_p = td / 'compiled.rai'
                rai_p.write_bytes(arc.extractfile('compiled.rai').read())
            assert sha(rai_p) == mev['rai_sha256']
            dec = td / 'dec'
            dec.mkdir()
            subprocess.run([str(vaiml_tool()), '-m', str(dec), '-c', str(rai_p), '-d', '1'],
                           check=True, stdout=subprocess.DEVNULL)
            for cname, creq in mev['components'].items():
                pinfo = read(dec / cname / 'partition-info.json')
                assert pinfo.get('enable_preemption') == 1 and pinfo.get('use_lite') is True and pinfo.get('tp_size') == 2
                orig_dir = Path(creq['source'])
                orig_dec = td / ('orig_' + cname)
                orig_dec.mkdir()
                subprocess.run([str(vaiml_tool()), '-m', str(orig_dec), '-c', str(orig_dir / 'compiled/compiled.rai'), '-d', '1'],
                               check=True, stdout=subprocess.DEVNULL)
                oname = creq['native_name']
                for fp in sorted((dec / cname).rglob('*')):
                    if fp.is_dir() or fp.name == 'partition-info.json':
                        continue
                    rel = fp.relative_to(dec / cname)
                    assert sha(fp) == sha(orig_dec / oname / rel), f'Payload mismatch {f}/{cname}/{rel}'
                    verified_payload_files += 1

    # 3. Audit functional + 2-round AB/BA ablation vs 05bd819
    func = read(d / 'private/functional/events.json')
    assert func['status'] == 'completed' and func['profile_enabled'] is True
    assert all(v == 0 for v in read(d / 'private/functional/worker-exits.json').values())
    assert func['counters'][-1]['completed_requests'] == 36
    func_xrt = sum(v['completed'] for v in func['counters'][-1]['workers'].values()) - sum(v['completed'] for v in func['counters'][0]['workers'].values())
    assert func_xrt == 135, func_xrt

    real_cases = [c for c in plan['cases'] if c['cohort'] == 'real']
    synth_cases = [c for c in plan['cases'] if c['cohort'] == 'synthetic']
    cpu_ops_func = Counter()
    prof_win_stage = {}
    for f in FRAMES:
        wrep = func['workers'][str(f)]
        assert wrep['metadata']['provider_options_extra'] == {}
        assert wrep['metadata']['ipc_mode'] == 'posix_shared_memory_iobinding'
        assert wrep['metadata']['intra_op_num_threads'] == 1
        evs = read(wrep['profile'])
        n_conv = len(WINDOW_PLAN[f]['conv_chunks'])
        runs = [(e['ts'], e['ts'] + e['dur'], []) for e in evs if e.get('name') == 'model_run']
        for e in evs:
            args = e.get('args', {})
            if not args.get('provider'):
                continue
            ts = e['ts']
            for rs, re_, bucket in runs:
                if rs <= ts <= re_:
                    bucket.append(e)
                    break
        assert len(runs) == len(wrep['events'])
        for req_ev, (rs, re_, bucket) in zip(wrep['events'], runs):
            provs = Counter(e['args']['provider'] for e in bucket)
            expected_p = {'VitisAIExecutionProvider': CONTEXTS[f]}
            if CPU_OP_COUNTS[f] > 0:
                expected_p['CPUExecutionProvider'] = CPU_OP_COUNTS[f]
            assert dict(provs) == expected_p, (f, provs)
            cops = Counter(e['args']['op_name'] for e in bucket if e['args']['provider'] == 'CPUExecutionProvider')
            assert set(cops) == CPU_OP_NAMES[f], (f, cops)
            cpu_ops_func.update(cops)
            if req_ev['phase'] == 'real':
                va = sorted((e['ts'], e['ts'] + e['dur']) for e in bucket if e['args']['provider'] == 'VitisAIExecutionProvider')
                assert len(va) == n_conv + 2
                conv_iv = va[:n_conv]
                co_iv = [va[n_conv]]
                tp_iv = [va[n_conv + 1]]
                cpu_iv = [(e['ts'], e['ts'] + e['dur']) for e in bucket if e['args']['provider'] == 'CPUExecutionProvider']
                all_iv = [(e['ts'], e['ts'] + e['dur']) for e in bucket]
                prof_win_stage[req_ev['window_key']] = {
                    'model_run_ms': (re_ - rs) / 1000.0,
                    'provider_union_ms': union_ms(all_iv),
                    'convonly_ms': union_ms(conv_iv),
                    'co_t12_ms': union_ms(co_iv),
                    't12_proj_ms': union_ms(tp_iv),
                    'body_ms': union_ms(co_iv + tp_iv),
                    'cpu_layout_ms': union_ms(cpu_iv),
                }
    assert dict(cpu_ops_func) == {'Split': 27, 'Concat': 27}

    prof_per_rec = {k: [] for k in ('model_run_ms', 'provider_union_ms', 'convonly_ms', 'co_t12_ms', 't12_proj_ms', 'body_ms', 'cpu_layout_ms')}
    for c in real_cases:
        for k in prof_per_rec:
            prof_per_rec[k].append(sum(prof_win_stage[w['key']][k] for w in c['windows']))

    measure_xrt, init_ms = {}, {}
    rec_times = {'baseline': {1: {}, 2: {}}, 'candidate': {1: {}, 2: {}}}
    outside_sr = {'baseline': [], 'candidate': []}
    for cell in CELLS:
        ev = read(d / 'private' / cell / 'events.json')
        ex = read(d / 'private' / cell / 'worker-exits.json')
        assert ev['status'] == 'completed' and ev['profile_enabled'] is False
        assert all(v == 0 for v in ex.values())
        backend = 'baseline' if cell.endswith('baseline') else 'candidate'
        rnd = 1 if cell.startswith('r1') else 2
        expected_prov = {'enable_preemption': '0'} if backend == 'baseline' else {}
        for f in FRAMES:
            wm = ev['workers'][str(f)]['metadata']
            assert wm['provider_options_extra'] == expected_prov
            assert wm['ipc_mode'] == 'posix_shared_memory_iobinding'
            assert wm['intra_op_num_threads'] == 1
        xrt_n = sum(v['completed'] for v in ev['counters'][-1]['workers'].values()) - sum(v['completed'] for v in ev['counters'][0]['workers'].values())
        assert xrt_n == 105, (cell, xrt_n)
        measure_xrt[cell] = xrt_n
        init_ms[cell] = {
            'spawn_to_ready': sum((ev['ready'][str(f)]['spawn_to_ready']['end_ns'] - ev['ready'][str(f)]['spawn_to_ready']['start_ns']) / 1e6 for f in FRAMES),
            'session_load': sum((ev['ready'][str(f)]['session_load']['end_ns'] - ev['ready'][str(f)]['session_load']['start_ns']) / 1e6 for f in FRAMES),
        }
        sr_by_rid = {}
        for f in FRAMES:
            for wev in ev['workers'][str(f)]['events']:
                sr_by_rid[wev['request_id']] = (wev['session_run']['end_ns'] - wev['session_run']['start_ns']) / 1e6
        for call in ev['calls']:
            if call['phase'] != 'formal':
                continue
            tot_ms = (call['total']['end_ns'] - call['total']['start_ns']) / 1e6
            rec_times[backend][rnd][call['case_id']] = tot_ms
            sr_sum = sum(sr_by_rid[rid] for rid in call['requests'])
            outside_sr[backend].append(tot_ms - sr_sum)

    cids = [c['id'] for c in real_cases]
    b_r1 = [rec_times['baseline'][1][cid] for cid in cids]
    c_r1 = [rec_times['candidate'][1][cid] for cid in cids]
    b_r2 = [rec_times['baseline'][2][cid] for cid in cids]
    c_r2 = [rec_times['candidate'][2][cid] for cid in cids]
    b_avg = [(x + y) / 2.0 for x, y in zip(b_r1, b_r2)]
    c_avg = [(x + y) / 2.0 for x, y in zip(c_r1, c_r2)]
    diff_avg = [c - b for b, c in zip(b_avg, c_avg)]

    # 4. Numerical comparison vs 67bc8a7, M2 CPU, M4 GPU
    ident_synth, synth_num = 0, {}
    for sc in synth_cases:
        w = sc['windows'][0]
        y_cand = np.fromfile(d / 'private/functional' / (w['key'] + '.candidate.f32'), '<f4').reshape(w['shape'])
        y_base = np.fromfile(w['references']['baseline']['path'], '<f4').reshape(w['shape'])
        y_cpu = np.fromfile(w['references']['cpu']['path'], '<f4').reshape(w['shape'])
        if y_cand.tobytes() == y_base.tobytes():
            ident_synth += 1
        synth_num[sc['id']] = {
            'baseline_vs_cpu': calc_metric(y_base, y_cpu),
            'candidate_vs_cpu': calc_metric(y_cand, y_cpu),
            'candidate_vs_baseline': calc_metric(y_cand, y_base),
        }

    ident_real = 0
    num_real = {ref: {m: {'baseline': [], 'candidate': []} for m in ('max_abs', 'mean_abs', 'relative_l2')} for ref in ('cpu', 'gpu')}
    cand_vs_base_real = {'relative_l2': [], 'cosine': []}
    for rc in real_cases:
        y_cand = np.concatenate([np.fromfile(d / 'private/functional' / (w['key'] + '.candidate.f32'), '<f4').reshape(w['shape']) for w in rc['windows']], axis=0)
        y_base = np.concatenate([np.fromfile(w['references']['baseline']['path'], '<f4').reshape(w['shape']) for w in rc['windows']], axis=0)
        if y_cand.tobytes() == y_base.tobytes():
            ident_real += 1
        cb = calc_metric(y_cand, y_base)
        cand_vs_base_real['relative_l2'].append(cb['relative_l2'])
        cand_vs_base_real['cosine'].append(cb['cosine'])
        for ref in ('cpu', 'gpu'):
            y_ref = np.concatenate([np.fromfile(w['references'][ref]['path'], '<f4').reshape(w['shape']) for w in rc['windows']], axis=0)
            mb = calc_metric(y_base, y_ref)
            mc = calc_metric(y_cand, y_ref)
            for m in ('max_abs', 'mean_abs', 'relative_l2'):
                num_real[ref][m]['baseline'].append(mb[m])
                num_real[ref][m]['candidate'].append(mc[m])

    numerical_report = {}
    for ref in ('cpu', 'gpu'):
        numerical_report['versus_' + ref] = {}
        for m in ('max_abs', 'mean_abs', 'relative_l2'):
            bv = num_real[ref][m]['baseline']
            cv = num_real[ref][m]['candidate']
            dv = [c - b for b, c in zip(bv, cv)]
            entry = {
                'baseline': summary_stats(bv),
                'candidate': summary_stats(cv),
                'paired_counts': {
                    'improved': sum(x < -1e-12 for x in dv),
                    'tied': sum(abs(x) <= 1e-12 for x in dv),
                    'worse': sum(x > 1e-12 for x in dv),
                },
                'paired_candidate_minus_baseline': summary_stats(dv),
            }
            if m == 'relative_l2':
                entry['paired_95_percent_bootstrap'] = exact_bootstrap_mean(dv)
            numerical_report['versus_' + ref][m] = entry
    numerical_report['candidate_vs_baseline_real'] = {
        'relative_l2': summary_stats(cand_vs_base_real['relative_l2']),
        'cosine': summary_stats(cand_vs_base_real['cosine']),
    }
    numerical_report['synthetic'] = synth_num

    # 5. Audit contemporaneous 4-round Native Vulkan GPU vs balanced NPU
    gvn_p = d / 'gvn/private'
    gvn_plan = read(gvn_p / 'plan.json')
    gvn_jobs = read(gvn_p / 'jobs.json')
    assert len(gvn_jobs) == 8
    expected_gvn_order = [(r, b) for r in range(1, 5) for b in (('gpu', 'npu') if r % 2 else ('npu', 'gpu'))]
    assert [(j['round'], j['backend']) for j in gvn_jobs] == expected_gvn_order

    gvn_per_backend = {b: {k: [] for k in ('total_ms', 'prepare_ms', 'backend_ms', 'join_ms', 'residual_ms')} for b in ('gpu', 'npu')}
    gvn_loads, gvn_first, gvn_warm = {'gpu': [], 'npu': []}, {'gpu': [], 'npu': []}, {'gpu': [], 'npu': []}
    gvn_pure_sess, gvn_by_pair, gvn_by_round = [], {}, {}
    gvn_by_rec, gvn_rtf = {'gpu': {}, 'npu': {}}, {'gpu': [], 'npu': []}
    gvn_formal_xrt, gvn_warm_xrt = 0, 0
    for j in gvn_jobs:
        folder = gvn_p / j['tag']
        backend = j['backend']
        output = folder / 'output' if backend == 'gpu' else folder
        report = read(output / 'native.json')
        assert report['status'] == 'completed'
        assert len(report['calls']) == 6 and len(report['first_by_shape']) == 4 and len(report['warmup']) == 12
        order = gvn_plan['cases'] if j['round'] % 2 else list(reversed(gvn_plan['cases']))
        assert [c['id'] for c in report['calls']] == [c['id'] for c in order]
        gvn_loads[backend].append(report['model_load_ms'])
        gvn_first[backend] += [v['timing']['total_ms'] for v in report['first_by_shape']]
        gvn_warm[backend] += [v['timing']['total_ms'] for v in report['warmup']]
        if backend == 'npu':
            assert report['profiling_enabled'] is False and report['runtime_provider_extra'] == {}
            assert report['ipc_mode'] == 'posix_shared_memory_iobinding' and report['intra_op_num_threads'] == 1
            assert report['warmup_xrt_completed'] == 60 and report['formal_xrt_completed'] == 45
            gvn_pure_sess.append(sum(report['session_load_ms'].values()))
            wpids = report['worker_pids']
            b_all = sum(parse_worker_xrt(folder / str(f) / 'contexts-before-all.txt', wpids[str(f)]) for f in FRAMES)
            b_form = sum(parse_worker_xrt(folder / str(f) / 'contexts-before-formal.txt', wpids[str(f)]) for f in FRAMES)
            a_form = sum(parse_worker_xrt(folder / str(f) / 'contexts-after-formal.txt', wpids[str(f)]) for f in FRAMES)
            assert b_form - b_all == 60 and a_form - b_form == 45
            gvn_warm_xrt += b_form - b_all
            gvn_formal_xrt += a_form - b_form
        else:
            assert any(row['type'] != 0 and row['bytes'] > 0 for row in report['placement'])
        for saved, case in zip(report['calls'], order):
            path = output / saved['output_file']
            actual = np.fromfile(path, '<f4')
            tkey = 'expected' if backend == 'gpu' else 'npu_expected'
            expected_bytes = b''.join(Path(w[tkey]).read_bytes() for w in case['windows'])
            assert path.read_bytes() == expected_bytes and np.isfinite(actual).all()
            timing = saved['timing']
            residual = timing['total_ms'] - sum(timing[k] for k in ('prepare_ms', 'backend_ms', 'join_ms'))
            assert residual >= -1e-6
            for k in gvn_per_backend[backend]:
                gvn_per_backend[backend][k].append(residual if k == 'residual_ms' else timing[k])
            gvn_by_pair.setdefault((j['round'], case['id']), {})[backend] = timing['total_ms']
            gvn_by_round.setdefault(j['round'], {}).setdefault(backend, []).append(timing['total_ms'])
            gvn_by_rec[backend].setdefault(case['id'], []).append(timing['total_ms'])
            gvn_rtf[backend].append(timing['total_ms'] / 1000 / case['duration_s'])

    assert gvn_formal_xrt == 180 and gvn_warm_xrt == 240 and len(gvn_by_pair) == 24

    diag_f = gvn_p / 'diagnostic'
    diag = read(diag_f / 'native.json')
    assert diag['profiling_enabled'] is True and diag['formal_xrt_completed'] == 15
    assert diag['diagnostic_providers'] == {'VitisAIExecutionProvider': 15, 'CPUExecutionProvider': 6}
    dpids = diag['worker_pids']
    db = sum(parse_worker_xrt(diag_f / str(f) / 'contexts-before-formal.txt', dpids[str(f)]) for f in FRAMES)
    da = sum(parse_worker_xrt(diag_f / str(f) / 'contexts-after-formal.txt', dpids[str(f)]) for f in FRAMES)
    assert da - db == 15
    for f in FRAMES:
        evs = read(next((diag_f / str(f)).glob('profile_*.json')))
        cnt = Counter(e['args']['provider'] for e in evs if e.get('args', {}).get('provider'))
        exp_c = {'VitisAIExecutionProvider': CONTEXTS[f]}
        if CPU_OP_COUNTS[f] > 0:
            exp_c['CPUExecutionProvider'] = CPU_OP_COUNTS[f]
        assert dict(cnt) == exp_c
        assert {e['args']['op_name'] for e in evs if e.get('args', {}).get('provider') == 'CPUExecutionProvider'} == CPU_OP_NAMES[f]

    gvn_rec_ids = [c['id'] for c in gvn_plan['cases']]
    gvn_rec_gpu = [float(np.mean(gvn_by_rec['gpu'][cid])) for cid in gvn_rec_ids]
    gvn_rec_npu = [float(np.mean(gvn_by_rec['npu'][cid])) for cid in gvn_rec_ids]
    gvn_rec_delta = [n - g for g, n in zip(gvn_rec_gpu, gvn_rec_npu)]
    gvn_rec_speedup = [g / n for g, n in zip(gvn_rec_gpu, gvn_rec_npu)]
    gvn_pair_deltas = [v['npu'] - v['gpu'] for v in gvn_by_pair.values()]
    gvn_pair_speedups = [v['gpu'] / v['npu'] for v in gvn_by_pair.values()]

    all_res, gpu_peaks = [], []
    for rp in sorted((d / 'controllers').glob('*/*/resources.json')):
        if rp.parent.name == 'audit':
            continue
        r = read(rp)
        assert r['exit_code'] == 0 and not r['remaining_processes'], (rp, r)
        all_res.append(r)
        gp = rp.parent / 'gpu-memory.json'
        if gp.is_file():
            gm = read(gp)
            assert not gm['reserve_breached'], (gp, gm)
            gpu_peaks.append(max(0, gm['peak_bytes'] - (gm['initial_bytes'] or 0)))
    assert len(all_res) >= 20, len(all_res)

    summary = {
        'status': 'passed_saved_evidence_audit',
        'date': '2026-12-13',
        'run': str(d.relative_to(ROOT)),
        'baseline_for_ablation': 'results/encoder-lite12/lite12-20261213T083242Z-7de96c (runtime 05bd819)',
        'audit': str(control.relative_to(ROOT)),
        'vaiml_config': comps_meta['vaiml_config'],
        'runtime_provider_extra_candidate': {},
        'runtime_provider_extra_baseline': {'enable_preemption': '0'},
        'onnx_graphs_byte_identical_to_67bc8a7': True,
        'candidate_contexts': {str(f): CONTEXTS[f] for f in FRAMES},
        'components_newly_compiled': 7,
        'components_reused_from_129c507': 4,
        'components_compile_s_total': round(comp_compile_s, 3),
        'components_xrt_completed': comp_xrt_total,
        'verified_native_payload_files': verified_payload_files,
        'reused_isolation_controls': comps_meta['reused_isolation_controls'],
        'full_encoder_cpu_semantic_checks': comps_meta['full_encoder_cpu_semantic_checks'],
        'ablation_vs_05bd819': {
            'independent_recordings': 6,
            'repetitions_per_recording_per_backend': 2,
            'recording_two_round_means_ms': {
                'baseline_05bd819': summary_stats(b_avg),
                'candidate_lite12_preempt': summary_stats(c_avg),
            },
            'round_recording_call_ms': {
                '1': {'baseline_05bd819': summary_stats(b_r1), 'candidate_lite12_preempt': summary_stats(c_r1)},
                '2': {'baseline_05bd819': summary_stats(b_r2), 'candidate_lite12_preempt': summary_stats(c_r2)},
            },
            'paired_candidate_minus_baseline_ms': summary_stats(diff_avg),
            'mean_candidate_over_baseline': float(np.mean(c_avg) / np.mean(b_avg)),
            'paired_95_percent_bootstrap_ms': exact_bootstrap_mean(diff_avg),
            'outside_session_run_ms_per_recording': {
                'baseline_05bd819': summary_stats(outside_sr['baseline']),
                'candidate_lite12_preempt': summary_stats(outside_sr['candidate']),
            },
            'initialization_ms': init_ms,
            'xrt_completed': {
                'functional': func_xrt,
                'measure_cells': measure_xrt,
                'full_model_ablation_total': func_xrt + sum(measure_xrt.values()),
            },
        },
        'profile_ms_per_recording': {k: summary_stats(v) for k, v in prof_per_rec.items()},
        'functional_cpu_layout_ops': dict(cpu_ops_func),
        'identical_to_05bd819': {'synthetic': ident_synth, 'real': ident_real},
        'numerical': numerical_report,
        'contemporaneous_gpu_vs_balanced_npu': {
            'recordings': 6,
            'rounds': 4,
            'recording_calls_per_backend': 24,
            'steady_recording_call_ms': {b: {k: simple_stats(v) for k, v in ms.items()} for b, ms in gvn_per_backend.items()},
            'recording_four_round_means_ms': {
                'gpu': simple_stats(gvn_rec_gpu),
                'npu': simple_stats(gvn_rec_npu),
                'paired_npu_minus_gpu_ms': simple_stats(gvn_rec_delta),
                'paired_95_percent_bootstrap_npu_minus_gpu_ms': exact_bootstrap_mean(gvn_rec_delta),
                'paired_95_percent_bootstrap_gpu_over_npu_speedup': exact_bootstrap_mean(gvn_rec_speedup),
                'recording_npu_faster_count': sum(n < g for g, n in zip(gvn_rec_gpu, gvn_rec_npu)),
            },
            'paired_npu_minus_gpu_ms': simple_stats(gvn_pair_deltas),
            'paired_gpu_over_npu_speedup': {'min': min(gvn_pair_speedups), 'mean': float(np.mean(gvn_pair_speedups)), 'max': max(gvn_pair_speedups)},
            'speedup_of_mean_call_times_gpu_over_npu': float(np.mean(gvn_per_backend['gpu']['total_ms']) / np.mean(gvn_per_backend['npu']['total_ms'])),
            'paired_npu_faster_recording_calls': sum(v['npu'] < v['gpu'] for v in gvn_by_pair.values()),
            'round_mean_ms': {str(r): {b: float(np.mean(v)) for b, v in rows.items()} for r, rows in gvn_by_round.items()},
            'process_model_or_session_load_ms': {b: simple_stats(v) for b, v in gvn_loads.items()},
            'npu_four_session_constructor_sum_ms': simple_stats(gvn_pure_sess),
            'first_forward_by_shape_pooled_ms': {b: simple_stats(v) for b, v in gvn_first.items()},
            'warmup_by_shape_pooled_ms': {b: simple_stats(v) for b, v in gvn_warm.items()},
            'rtf': {b: {'min': min(v), 'mean': float(np.mean(v)), 'max': max(v)} for b, v in gvn_rtf.items()},
            'xrt_completed': {
                'formal': gvn_formal_xrt,
                'warmup': gvn_warm_xrt,
                'diagnostic': 15,
                'total': gvn_formal_xrt + gvn_warm_xrt + 15,
            },
            'diagnostic_providers': diag['diagnostic_providers'],
            'diagnostic_cpu_ops_by_shape': diag['diagnostic_cpu_ops_by_shape'],
            'all_outputs_bitwise_equal_to_backend_reference': True,
        },
        'resources': {
            'peak_sampled_tree_rss_bytes': max(r['peak_sampled_bytes'] for r in all_res),
            'minimum_host_available_bytes': min(r['min_host_available_bytes'] for r in all_res),
            'max_sampled_gpu_growth_bytes': max(gpu_peaks) if gpu_peaks else 0,
        },
        'all_workers_exited_zero': True,
        'recognition_evaluated': False,
        'numerical_acceptance': 'pending',
        'default_deployment_changed': False,
        'audit_scope': 'Separate saved-evidence checks, zero new inference during audit.',
        'source_commit': launch['source_commit'],
        'plan_sha256': launch['plan_sha256'],
    }
    durable(d / 'summary.json', summary)
    durable(ROOT / 'experiments/encoder-lite12-preempt/summary.json', summary)
    durable(control / 'audit.json', {'status': 'passed_saved_evidence_audit', 'summary_sha256': sha(d / 'summary.json')})
    print('AUDIT_PASSED',
          summary['ablation_vs_05bd819']['recording_two_round_means_ms'],
          'IDENTICAL:', summary['identical_to_05bd819'],
          'GPU_SPEEDUP:', summary['contemporaneous_gpu_vs_balanced_npu']['speedup_of_mean_call_times_gpu_over_npu'])
