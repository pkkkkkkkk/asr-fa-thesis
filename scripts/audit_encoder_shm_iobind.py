"""Independent saved-evidence audit for Stage 4 (encoder-shm-iobind, zero new inference)."""
from collections import Counter
from pathlib import Path

from project_config import ROOT
from run_encoder_shm_iobind import BASE, PLAN, PREV_LITE12, FRAMES, CELLS
from run_encoder_pairfusion import read
from run_encoder_real_profile import durable, sha
from audit_encoder_diagnostics import distance
from audit_encoder_lite12 import group_check_lite12
from audit_encoder_pairfusion import duration
from encoder_optaudit_stats import distribution, latency_summary, numerical_summary


def audit(d, control):
    import numpy as np

    private = control / 'evidence'
    private.mkdir()
    resources = []

    plan = read(d / 'private/plan.json')
    # 1. Verify exact byte-identical models reused from 67bc8a7 (baseline == candidate)
    for f in FRAMES:
        mb = plan['models']['baseline'][str(f)]
        mc = plan['models']['candidate'][str(f)]
        assert mb == mc
        src = Path(mc['source'])
        assert sha(src / 'encoder.onnx') == mc['model_sha256']
        assert sha(src / 'encoder_contexts.bin') == mc['context_sha256']

    # 2. Verify functional + 4 AB/BA cells
    order = [c['id'] for c in plan['cases'] if c['cohort'] == 'real']
    entries, profiles, totals, init, cpu_ops_func = [], [], {}, {}, {}
    host_overhead = {'baseline': [], 'candidate': []}

    for cell in ('functional', *CELLS):
        rows, xrt, r, cpu_ops = group_check_lite12(d, cell, plan)
        resources.append(r)
        events = read(d / 'private' / cell / 'events.json')
        assert len(events['requests']) == (36 if cell == 'functional' else 28)
        assert xrt == (135 if cell == 'functional' else 105), (cell, xrt)
        totals[cell] = xrt
        if cell == 'functional':
            profiles = [v['profile_ms'] for v in rows if v['phase'] == 'real']
            assert len(profiles) == 6
            cpu_ops_func = cpu_ops
            for meta in events['ready'].values():
                assert meta.get('ipc_mode') == 'posix_shared_memory_iobinding'
                assert meta.get('intra_op_num_threads') == 1
        else:
            assert Counter(v['phase'] for v in rows) == {'first': 4, 'warmup': 12, 'formal': 6}
            formal = [v for v in rows if v['phase'] == 'formal']
            assert [v['case_id'] for v in formal] == (order if cell.startswith('r1') else order[::-1])
            entries.extend(formal)
            init[cell] = {k: sum(duration(v[k]) for v in events['ready'].values()) for k in ('spawn_to_ready', 'session_load')}
            # Compute per-recording outside-session_run overhead (total_ms - sum(worker session_run_ms))
            w_by_rid = {ev['request_id']: ev for b in events['workers'].values() for ev in b['events']}
            bk = 'baseline' if cell.endswith('baseline') else 'candidate'
            for call in events['calls']:
                if call['phase'] == 'formal':
                    tot = duration(call['total'])
                    srun = sum(duration(w_by_rid[rid]['session_run']) for rid in call['requests'])
                    host_overhead[bk].append(tot - srun)

    # 3. Latency + exact paired bootstrap
    latency, pairs = latency_summary(entries, order)
    round_wins = []
    for i in (1, 2):
        vals = {(r['case_id'], r['backend']): r['total_ms'] for r in entries if r['round'] == i}
        round_wins.append(sum(vals[k, 'candidate'] < vals[k, 'baseline'] for k in order))

    # 4. Verify 100% byte-identical outputs on ALL 8 synthetic + ALL 6 real recordings vs 67bc8a7!
    real_records, synthetic, byte_equal = [], [], Counter()
    for c in plan['cases']:
        ws = c['windows']
        refs = {k: np.concatenate([np.fromfile(w['references'][k]['path'], '<f4').reshape(w['shape']) for w in ws])
                for k in ws[0]['references']}
        cand = np.concatenate([np.fromfile(d / 'private/functional' / (w['key'] + '.candidate.f32'), '<f4').reshape(w['shape']) for w in ws])
        same = cand.tobytes() == refs['baseline'].tobytes()
        assert same, f'Output differed from 67bc8a7 on {c["id"]}!'
        byte_equal[c['cohort']] += 1
        if c['cohort'] == 'real':
            real_records.append({
                'case_id': c['id'],
                'baseline': {k: distance(refs['baseline'], refs[k]) for k in ('cpu', 'gpu')},
                'candidate': {k: distance(cand, refs[k]) for k in ('cpu', 'gpu')},
            })
        else:
            cand_cpu = distance(cand, refs['cpu'])
            item = {'case': c['id'], 'frames': ws[0]['frames'], 'same_bytes_as_baseline': True, 'candidate_vs_cpu': cand_cpu}
            if ws[0]['frames'] == 800:
                item['original_800_synthetic_gate'] = {
                    'baseline': cand_cpu['max_abs'] <= 0.02 and cand_cpu['mean_abs'] <= 0.002 and cand_cpu['relative_l2'] <= 0.05,
                    'candidate': cand_cpu['max_abs'] <= 0.02 and cand_cpu['mean_abs'] <= 0.002 and cand_cpu['relative_l2'] <= 0.05,
                }
            synthetic.append(item)

    assert byte_equal == {'synthetic': 8, 'real': 6}, byte_equal
    numerical = numerical_summary(real_records)

    durable(private / 'recording-pairs.json', {'pairs': pairs, 'entries': entries, 'real_records': real_records})
    nc = read(d / 'launch.json')
    summary = {
        'status': 'passed_saved_evidence_audit',
        'run': str(d.relative_to(ROOT)),
        'baseline': str(PREV_LITE12.relative_to(ROOT)),
        'baseline_commit': '67bc8a7',
        'audit': str(control.relative_to(ROOT)),
        'models_unchanged': True,
        'runtime_provider_extra': plan['runtime_provider_extra'],
        'latency': latency,
        'faster_by_round': round_wins,
        'outside_session_run_ms_per_recording': {
            k: distribution(v) for k, v in host_overhead.items()
        },
        'profile_ms_per_recording': {k: distribution([v[k] for v in profiles]) for k in profiles[0]},
        'functional_cpu_layout_ops': cpu_ops_func,
        'profile_scope': 'Separate functional sessions, real recording totals across two serial windows.',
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
    durable(ROOT / 'experiments/encoder-shm-iobind/summary.json', summary)
    print('AUDIT PASSED:', summary['latency']['recording_two_round_means_ms']['baseline']['mean'],
          '->', summary['latency']['recording_two_round_means_ms']['candidate']['mean'])
