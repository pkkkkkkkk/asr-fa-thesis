"""Independent saved-evidence audit for encoder-opt3 (zero new inference)."""
from collections import Counter
from pathlib import Path

from project_config import ROOT
from run_encoder_opt3 import BASE, PLAN, PREV_WIDER, FRAMES, CELLS, VAIML_CFG
from run_encoder_pairfusion import read
from run_encoder_real_profile import durable, sha
from audit_encoder_diagnostics import distance
from audit_encoder_optaudit import native_archive, file_hashes, context_graph_without_log_paths
from audit_encoder_pairfusion import group_check, duration
from encoder_optaudit_stats import distribution, latency_summary, numerical_summary


def check_res(folder):
    r = read(folder / 'resources.json')
    assert r['exit_code'] == 0 and not r['remaining_processes']
    assert len(r['logical_cpus']) == 2 and r['min_host_available_bytes'] >= 8 * 1024 ** 3
    return r


def audit(d, control):
    import numpy as np
    import onnx
    private = control / 'evidence'
    private.mkdir()
    resources = []

    # 1. Verify all 29 compiled components (source ONNX unchanged, VAIML only, XRT, repeats)
    comps = read(d / 'components.json')['items']
    assert len(comps) == 29
    comp_summary = []
    comp_xrt_total = 0
    for spec in comps:
        cid = spec['id']
        cdir = d / 'components' / cid
        resources.append(check_res(cdir / 'exec'))
        ev = read(cdir / 'evidence.json')
        assert ev['status'] == 'compiled_and_verified' and ev['all_npu']
        assert ev['assignment'].get('VAIML', 0) > 0 and ev['assignment'].get('CPU', 0) == 0
        assert sha(spec['model']) == spec['model_sha256'] == ev['source_model_sha256']
        assert read(cdir / 'ep-config.json')['passes'][1]['vaiml_config'] == VAIML_CFG
        n_calls = 3 * len(spec['cases'])
        assert ev['xrt'] == {'submitted': n_calls, 'completed': n_calls}
        comp_xrt_total += n_calls
        for c in spec['cases']:
            runs = ev['cases'][c['name']]['runs']
            assert len(runs) == 3
            blobs = [Path(r['path']).read_bytes() for r in runs]
            assert len(set(blobs)) == 1
        comp_summary.append({
            'id': cid, 'kind': spec['kind'], 'frames': spec['frames'],
            'compile_s': ev['compile_s'], 'vaiml_nodes': ev['assignment']['VAIML'],
            'xrt_completed': n_calls,
        })

    # 2. Re-extract actual packed archives and verify outer graph, payload integrity, enable_preemption=0
    cache = {}
    packages = []
    for f in FRAMES:
        old_dir = PREV_WIDER / 'packed/models' / str(f)
        new_dir = d / 'packed/models' / str(f)
        ev = read(new_dir / 'evidence.json')
        assert sha(new_dir / 'encoder.onnx') == ev['model_sha256']
        packed = native_archive(ROOT, new_dir / 'encoder_contexts.bin', private / f'packed-{f}', cache)
        assert packed['archive_sha256'] == ev['context_sha256'] and packed['rai_sha256'] == ev['rai_sha256']
        g_old = context_graph_without_log_paths(onnx.load(old_dir / 'encoder.onnx', load_external_data=False))
        g_new = context_graph_without_log_paths(onnx.load(new_dir / 'encoder.onnx', load_external_data=False))
        assert g_old == g_new, f'Outer graph changed for {f}'
        expected = ['frontend'] * (f // 100) + [f'group{s:02d}' for s in range(0, 24, 4)] + ['projection']
        defs = packed['package']['metaDef']
        assert [v['vaimlParam']['subgraphName'] for v in defs] == expected
        verified_files = 0
        for cname, cinfo in ev['components'].items():
            csrc = Path(cinfo['source'])
            dec = native_archive(ROOT, csrc / 'context.onnx_VITISAI.bin', private / f'src-{f}-{cname}', cache)
            src_sub = dec['directory'] / cinfo['native_name']
            act_sub = packed['directory'] / cname
            a, b = file_hashes(src_sub), file_hashes(act_sub)
            assert set(a) == set(b) and a
            for k in a:
                if k == 'partition-info.json':
                    p_src, p_act = read(src_sub / k), read(act_sub / k)
                    assert p_act.get('enable_preemption') == 0 and p_src.get('enable_preemption') == 0
                    p_src.pop('modelname')
                    assert p_act.pop('modelname') == cname
                    assert p_src == p_act
                else:
                    assert a[k] == b[k]
            verified_files += len(a)
        packages.append({
            'frames': f, 'tokens': f // 100 * 13, 'contexts': len(defs),
            'verified_native_files': verified_files, 'outer_graph_unchanged': True,
            'enable_preemption': 0,
        })

    # 3. Verify functional + 4 AB/BA measurement cells
    plan = read(d / 'private/plan.json')
    order = [c['id'] for c in plan['cases'] if c['cohort'] == 'real']
    entries, profiles, totals, init = [], [], {}, {}
    for cell in ('functional', *CELLS):
        rows, xrt, r = group_check(d, cell, plan, baseline_group_size=4)
        resources.append(r)
        events = read(d / 'private' / cell / 'events.json')
        assert len(events['requests']) == (36 if cell == 'functional' else 28)
        assert xrt == (475 if cell == 'functional' else 371)
        totals[cell] = xrt
        if cell == 'functional':
            profiles = [v['profile_ms'] for v in rows if v['phase'] == 'real']
            assert len(profiles) == 6
            for worker in events['workers'].values():
                prof = read(worker['profile'])
                cpu_ops = Counter(e['args']['op_name'] for e in prof if e.get('args', {}).get('provider') == 'CPUExecutionProvider')
                n = len(worker['events'])
                assert cpu_ops == {'Split': n, 'Concat': n}
        else:
            assert Counter(v['phase'] for v in rows) == {'first': 4, 'warmup': 12, 'formal': 6}
            formal = [v for v in rows if v['phase'] == 'formal']
            assert [v['case_id'] for v in formal] == (order if cell.startswith('r1') else order[::-1])
            entries.extend(formal)
            init[cell] = {k: sum(duration(v[k]) for v in events['ready'].values()) for k in ('spawn_to_ready', 'session_load')}
    assert sum(totals.values()) == 1959

    # 4. Compute latency summary + exact recording-paired bootstrap
    latency, pairs = latency_summary(entries, order)
    round_wins = []
    for i in (1, 2):
        vals = {(r['case_id'], r['backend']): r['total_ms'] for r in entries if r['round'] == i}
        round_wins.append(sum(vals[k, 'candidate'] < vals[k, 'baseline'] for k in order))

    # 5. Compute full numerical comparison vs CPU, GPU, and 5ab2861 baseline
    real_records = []
    synthetic = []
    byte_equal = Counter()
    for c in plan['cases']:
        ws = c['windows']
        refs = {k: np.concatenate([np.fromfile(w['references'][k]['path'], '<f4').reshape(w['shape']) for w in ws])
                for k in ws[0]['references']}
        cand = np.concatenate([np.fromfile(d / 'private/functional' / (w['key'] + '.candidate.f32'), '<f4').reshape(w['shape']) for w in ws])
        same = cand.tobytes() == refs['baseline'].tobytes()
        byte_equal[c['cohort']] += int(same)
        if c['cohort'] == 'real':
            real_records.append({
                'case_id': c['id'],
                'baseline': {k: distance(refs['baseline'], refs[k]) for k in ('cpu', 'gpu')},
                'candidate': {k: distance(cand, refs[k]) for k in ('cpu', 'gpu')},
                'candidate_vs_baseline': distance(cand, refs['baseline']),
            })
        else:
            cand_cpu = distance(cand, refs['cpu'])
            base_cpu = distance(refs['baseline'], refs['cpu'])
            item = {
                'case': c['id'], 'frames': ws[0]['frames'], 'same_bytes_as_baseline': same,
                'baseline_vs_cpu': base_cpu, 'candidate_vs_cpu': cand_cpu,
                'candidate_vs_baseline': distance(cand, refs['baseline']),
            }
            if ws[0]['frames'] == 800:
                item['original_800_synthetic_gate'] = {
                    'baseline': base_cpu['max_abs'] <= 0.02 and base_cpu['mean_abs'] <= 0.002 and base_cpu['relative_l2'] <= 0.05,
                    'candidate': cand_cpu['max_abs'] <= 0.02 and cand_cpu['mean_abs'] <= 0.002 and cand_cpu['relative_l2'] <= 0.05,
                }
            synthetic.append(item)

    numerical = numerical_summary(real_records)
    numerical['candidate_vs_baseline'] = {
        m: distribution([r['candidate_vs_baseline'][m] for r in real_records])
        for m in ('relative_l2', 'mean_abs', 'max_abs', 'cosine')
    }

    durable(private / 'recording-pairs.json', {'pairs': pairs, 'entries': entries, 'real_records': real_records})
    nc = read(d / 'launch.json')
    summary = {
        'status': 'passed_saved_evidence_audit',
        'run': str(d.relative_to(ROOT)),
        'baseline': str(PREV_WIDER.relative_to(ROOT)),
        'baseline_commit': '5ab2861',
        'audit': str(control.relative_to(ROOT)),
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': plan['runtime_provider_extra'],
        'compiled_components': {
            'count': len(comp_summary),
            'total_compile_s': round(sum(x['compile_s'] for x in comp_summary), 2),
            'total_xrt_completed': comp_xrt_total,
            'items': comp_summary,
        },
        'packages': packages,
        'latency': latency,
        'faster_by_round': round_wins,
        'profile_ms_per_recording': {k: distribution([v[k] for v in profiles]) for k in profiles[0]},
        'profile_scope': 'Separate functional sessions, real recording totals across two serial windows. Provider wall time includes transfer, execution, and waits.',
        'initialization_ms': init,
        'initialization_scope': 'Sum across four fresh isolated workers per cell, no OS file cache flush; excluded from formal timing.',
        'identical_to_prior_candidate': dict(byte_equal),
        'numerical': numerical,
        'synthetic': synthetic,
        'functional_windows': 36,
        'warmup_first_and_formal_windows': 112,
        'formal_recordings_per_backend': 12,
        'xrt': totals,
        'total_xrt': sum(totals.values()),
        'all_workers_exited_zero': True,
        'resources': {
            'peak_sampled_tree_rss_bytes': max(r['peak_sampled_bytes'] for r in resources),
            'minimum_host_available_bytes': min(r['min_host_available_bytes'] for r in resources),
        },
        'input_domain': 'Same six development recordings, 12 real windows. No transcript or end-to-end quality claims.',
        'recognition_evaluated': False,
        'numerical_acceptance': 'pending',
        'production_changed': False,
        'audit_scope': 'Separate saved-evidence checks, zero new inference during audit.',
        'source_commit': nc['commit'],
        'plan_sha256': nc['plan_sha256'],
    }
    durable(control / 'summary.json', summary)
    durable(ROOT / 'experiments/encoder-opt3/summary.json', summary)
    print('AUDIT PASSED:', summary['latency']['recording_two_round_means_ms']['baseline']['mean'],
          '->', summary['latency']['recording_two_round_means_ms']['candidate']['mean'])
