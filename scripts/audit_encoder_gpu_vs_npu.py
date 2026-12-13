"""Audit saved contemporaneous 4-round GPU vs best-NPU timing records; publish no per-recording data."""
from collections import Counter
import itertools
import json
from pathlib import Path
import re
import sys

from project_config import ROOT
from run_encoder_real_profile import durable, sha

FRAMES = (800, 400, 500, 700)
CONTEXTS = {800: 4, 400: 3, 500: 4, 700: 4}
CPU_OP_COUNTS = {800: 2, 400: 0, 500: 2, 700: 2}
CPU_OP_NAMES = {800: {'Split', 'Concat'}, 400: set(), 500: {'Split', 'Concat'}, 700: {'Split', 'Concat'}}


def read(p):
    return json.loads(Path(p).read_text())


def stats(values):
    import numpy as np
    assert values and np.isfinite(values).all()
    a = np.asarray(values, np.float64)
    return {
        'count': len(values),
        'mean_ms': float(a.mean()),
        'median_ms': float(np.median(a)),
        'p95_ms': float(np.percentile(a, 95)),
        'min_ms': float(a.min()),
        'max_ms': float(a.max()),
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


def audit(directory, target=None):
    import numpy as np
    target = target or directory
    p = directory / 'private'
    plan = read(p / 'plan.json')
    jobs = read(p / 'jobs.json')
    policy = read(directory / 'launch.json')
    assert len(jobs) == 8
    expected_order = [(r, b) for r in range(1, 5) for b in (('gpu', 'npu') if r % 2 else ('npu', 'gpu'))]
    assert [(j['round'], j['backend']) for j in jobs] == expected_order

    per_backend = {b: {k: [] for k in ('total_ms', 'prepare_ms', 'backend_ms', 'join_ms', 'residual_ms')} for b in ('gpu', 'npu')}
    loads = {'gpu': [], 'npu': []}
    imports = {'gpu': [], 'npu': []}
    first = {'gpu': [], 'npu': []}
    warm = {'gpu': [], 'npu': []}
    pure_session_loads, worker_imports = [], []
    by_pair, by_round = {}, {}
    by_recording = {'gpu': {}, 'npu': {}}
    rtf = {'gpu': [], 'npu': []}
    all_resources, gpu_peaks = [], []
    npu_formal_submits, npu_warmup_submits = 0, 0

    # Verify NPU model hashes remain intact
    for f in FRAMES:
        m = plan['npu_models'][str(f)]
        src = Path(m['source'])
        assert sha(src / 'encoder.onnx') == m['model_sha256']
        assert sha(src / 'encoder_contexts.bin') == m['context_sha256']

    for j in jobs:
        folder = p / j['tag']
        backend = j['backend']
        r = read(folder / 'resources.json')
        assert r['exit_code'] == 0 and not r['remaining_processes']
        all_resources.append(r)
        memory = read(folder / 'gpu-memory.json')
        assert not memory['reserve_breached']
        gpu_peaks.append(max(0, memory['peak_bytes'] - (memory['initial_bytes'] or 0)))

        output = folder / 'output' if backend == 'gpu' else folder
        report = read(output / 'native.json')
        assert report['status'] == 'completed'
        assert len(report['calls']) == 6 and len(report['first_by_shape']) == 4 and len(report['warmup']) == 12
        order = plan['cases'] if j['round'] % 2 else list(reversed(plan['cases']))
        assert [c['id'] for c in report['calls']] == [c['id'] for c in order]

        loads[backend].append(report['model_load_ms'])
        imports[backend].append(report['library_init_ms'])
        first[backend] += [v['timing']['total_ms'] for v in report['first_by_shape']]
        warm[backend] += [v['timing']['total_ms'] for v in report['warmup']]

        if backend == 'npu':
            assert report['profiling_enabled'] is False
            assert report['resident_shape_sessions'] == report['resident_shape_processes'] == 4
            assert report['ipc_mode'] == 'posix_shared_memory_iobinding'
            assert report['intra_op_num_threads'] == 1
            assert report['runtime_provider_extra'] == {'enable_preemption': '0'}
            assert report['warmup_xrt_completed'] == 60
            assert report['formal_xrt_completed'] == report['formal_xrt_submitted'] == 45
            assert report['total_round_xrt_completed'] == 105
            pure_session_loads.append(sum(report['session_load_ms'].values()))
            worker_imports.append(sum(report['worker_library_import_ms'].values()))

            # Independently re-parse every worker's own raw xrt-smi snapshots
            w_pids = report['worker_pids']
            b_all = sum(parse_worker_xrt(folder / str(f) / 'contexts-before-all.txt', w_pids[str(f)]) for f in FRAMES)
            b_form = sum(parse_worker_xrt(folder / str(f) / 'contexts-before-formal.txt', w_pids[str(f)]) for f in FRAMES)
            a_form = sum(parse_worker_xrt(folder / str(f) / 'contexts-after-formal.txt', w_pids[str(f)]) for f in FRAMES)
            assert b_form - b_all == 60
            assert a_form - b_form == 45
            npu_warmup_submits += b_form - b_all
            npu_formal_submits += a_form - b_form
        else:
            assert any(row['type'] != 0 and row['bytes'] > 0 for row in report['placement'])

        for saved, case in zip(report['calls'], order):
            path = output / saved['output_file']
            actual = np.fromfile(path, '<f4')
            target_key = 'expected' if backend == 'gpu' else 'npu_expected'
            expected_bytes = b''.join(Path(w[target_key]).read_bytes() for w in case['windows'])
            assert path.read_bytes() == expected_bytes and np.isfinite(actual).all()
            assert len(actual) == sum(int(np.prod(w['shape'])) for w in case['windows'])
            timing = saved['timing']
            assert all(timing[k] >= 0 for k in ('total_ms', 'prepare_ms', 'backend_ms', 'join_ms'))
            residual = timing['total_ms'] - sum(timing[k] for k in ('prepare_ms', 'backend_ms', 'join_ms'))
            assert residual >= -1e-6
            for k in per_backend[backend]:
                per_backend[backend][k].append(residual if k == 'residual_ms' else timing[k])
            by_pair.setdefault((j['round'], case['id']), {})[backend] = timing['total_ms']
            by_round.setdefault(j['round'], {}).setdefault(backend, []).append(timing['total_ms'])
            by_recording[backend].setdefault(case['id'], []).append(timing['total_ms'])
            rtf[backend].append(timing['total_ms'] / 1000 / case['duration_s'])

    assert npu_formal_submits == 180 and npu_warmup_submits == 240
    assert len(by_pair) == 24 and all(set(v) == {'gpu', 'npu'} for v in by_pair.values())

    # Independently audit diagnostic profile cell
    diag_folder = p / 'diagnostic'
    diag_res = read(diag_folder / 'resources.json')
    assert diag_res['exit_code'] == 0 and not diag_res['remaining_processes']
    all_resources.append(diag_res)
    diagnostic = read(diag_folder / 'native.json')
    assert diagnostic['profiling_enabled'] is True
    assert diagnostic['diagnostic_providers'] == {'VitisAIExecutionProvider': 15, 'CPUExecutionProvider': 6}
    assert diagnostic['formal_xrt_completed'] == 15
    d_pids = diagnostic['worker_pids']
    d_before = sum(parse_worker_xrt(diag_folder / str(f) / 'contexts-before-formal.txt', d_pids[str(f)]) for f in FRAMES)
    d_after = sum(parse_worker_xrt(diag_folder / str(f) / 'contexts-after-formal.txt', d_pids[str(f)]) for f in FRAMES)
    assert d_after - d_before == 15

    diagnostic_counts = Counter()
    cpu_ops_verified = {}
    for frames in FRAMES:
        events = read(next((diag_folder / str(frames)).glob('profile_*.json')))
        counts = Counter(e['args']['provider'] for e in events if e.get('args', {}).get('provider'))
        expected_c = {'VitisAIExecutionProvider': CONTEXTS[frames]}
        if CPU_OP_COUNTS[frames] > 0:
            expected_c['CPUExecutionProvider'] = CPU_OP_COUNTS[frames]
        assert dict(counts) == expected_c
        ops = {e['args']['op_name'] for e in events if e.get('args', {}).get('provider') == 'CPUExecutionProvider'}
        assert ops == CPU_OP_NAMES[frames]
        diagnostic_counts.update(counts)
        cpu_ops_verified[str(frames)] = sorted(ops)
    assert dict(diagnostic_counts) == diagnostic['diagnostic_providers']

    # Verify frozen inputs & source snapshots
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(Path(w['mel'])) == w['mel_sha256']
            assert sha(Path(w['expected'])) == w['gpu_sha256']
            assert sha(Path(w['npu_expected'])) == w['npu_sha256']
    for name, digest in policy['source_hashes'].items():
        assert sha(directory / 'sources' / name) == digest

    # Pooled 24-call stats (direct schema compatibility with 0e142b1 encoder-call-cost)
    result = {b: {k: stats(v) for k, v in measures.items()} for b, measures in per_backend.items()}
    ratios = [v['npu'] / v['gpu'] for v in by_pair.values()]
    speedups = [v['gpu'] / v['npu'] for v in by_pair.values()]
    deltas = [v['npu'] - v['gpu'] for v in by_pair.values()]

    # Recording-level 4-round averages & exact 46656-resample paired bootstrap CI
    case_ids = [c['id'] for c in plan['cases']]
    rec_gpu = [float(np.mean(by_recording['gpu'][cid])) for cid in case_ids]
    rec_npu = [float(np.mean(by_recording['npu'][cid])) for cid in case_ids]
    rec_delta = [n - g for g, n in zip(rec_gpu, rec_npu)]
    rec_speedup = [g / n for g, n in zip(rec_gpu, rec_npu)]

    summary = {
        'status': 'passed_paired_gpu_vs_npu_saved_evidence_audit',
        'date': '2026-12-13',
        'run': str(directory.relative_to(ROOT)),
        'npu_models_commit': '67bc8a7',
        'npu_runtime_commit': '05bd819',
        'recordings': 6,
        'windows_per_round': 12,
        'rounds': 4,
        'recording_calls_per_backend': 24,
        'window_calls_per_backend': 48,
        'boundary': policy['boundary'],
        'policy': {k: v for k, v in policy.items() if k != 'source_hashes'},
        'steady_recording_call_ms': result,
        'recording_four_round_means_ms': {
            'gpu': stats(rec_gpu),
            'npu': stats(rec_npu),
            'paired_npu_minus_gpu_ms': stats(rec_delta),
            'paired_95_percent_bootstrap_npu_minus_gpu_ms': exact_bootstrap_mean(rec_delta),
            'paired_95_percent_bootstrap_gpu_over_npu_speedup': exact_bootstrap_mean(rec_speedup),
            'recording_npu_faster_count': sum(n < g for g, n in zip(rec_gpu, rec_npu)),
            'aggregation': 'Average each recording across its 4 runs per backend first, then give all 6 recordings equal weight.',
        },
        'paired_npu_minus_gpu_ms': stats(deltas),
        'paired_npu_over_gpu_ratio': {'min': min(ratios), 'mean': float(np.mean(ratios)), 'max': max(ratios)},
        'paired_gpu_over_npu_speedup': {'min': min(speedups), 'mean': float(np.mean(speedups)), 'max': max(speedups)},
        'ratio_of_mean_call_times_npu_over_gpu': result['npu']['total_ms']['mean_ms'] / result['gpu']['total_ms']['mean_ms'],
        'speedup_of_mean_call_times_gpu_over_npu': result['gpu']['total_ms']['mean_ms'] / result['npu']['total_ms']['mean_ms'],
        'paired_npu_faster_recording_calls': sum(v['npu'] < v['gpu'] for v in by_pair.values()),
        'round_mean_ms': {str(r): {b: float(np.mean(v)) for b, v in rows.items()} for r, rows in by_round.items()},
        'process_model_or_session_load_ms': {b: stats(v) for b, v in loads.items()},
        'npu_four_session_constructor_sum_ms': stats(pure_session_loads),
        'npu_four_worker_library_import_sum_ms': stats(worker_imports),
        'initialization_comparison_scope': 'GPU one native context; NPU four process-isolated shape sessions (SHM+IOBinding); not identical initialization work',
        'library_import_or_init_ms': {b: stats(v) for b, v in imports.items()},
        'first_forward_by_shape_pooled_ms': {b: stats(v) for b, v in first.items()},
        'warmup_by_shape_pooled_ms': {b: stats(v) for b, v in warm.items()},
        'rtf': {b: {'min': min(v), 'mean': float(np.mean(v)), 'max': max(v)} for b, v in rtf.items()},
        'formal_npu_xrt_completed': npu_formal_submits,
        'warmup_npu_xrt_completed': npu_warmup_submits,
        'diagnostic_npu_xrt_completed': 15,
        'total_npu_xrt_completed': npu_formal_submits + npu_warmup_submits + 15,
        'formal_profiling_enabled': False,
        'diagnostic_providers': dict(diagnostic_counts),
        'diagnostic_cpu_ops_by_shape': cpu_ops_verified,
        'model_arithmetic_cpu_fallback': False,
        'all_outputs_bitwise_equal_to_backend_reference': True,
        'finite_shapes_order_verified': True,
        'peak_sampled_tree_rss_bytes': max(r['peak_sampled_bytes'] for r in all_resources),
        'minimum_host_available_bytes': min(r['min_host_available_bytes'] for r in all_resources),
        'max_sampled_gpu_growth_bytes': max(gpu_peaks),
        'internal_handoff_timing': 'NPU zero-copy POSIX SHM copy, socket notification, ORT IOBinding, host/device copies, F32/BF16 conversion, device execution, output copy, and synchronization are included in backend_ms',
        'scope': 'Standalone Encoder API cost; excludes WAV/STFT/Mel generation, file IO, text model and FA; host output boundary',
        'p95_scope': 'Empirical percentile on six fixed development recordings, not a population estimate',
        'numerical_acceptance': 'pending',
        'recognition_quality_evaluated': False,
        'end_to_end_pipeline_measured': False,
        'default_deployment_changed': False,
        'additional_device_inference_during_audit': False,
        'plan_sha256': policy['plan_sha256'],
        'latency_interpretation': 'Final optimized Python ORT NPU (lite12 + zero-copy SHM + IOBinding + intra=1) vs native C++ Vulkan GPU implementation, both pinned to 2 logical CPUs under identical host Mel -> host embedding boundary',
    }
    summary['audit_run'] = str(target.relative_to(ROOT))
    durable(target / 'summary.json', summary)
    durable(ROOT / 'experiments/encoder-gpu-vs-npu/summary.json', summary)
    durable((p if target == directory else target) / 'audit.json', {
        'status': 'passed_saved_evidence_audit',
        'summary_sha256': sha(target / 'summary.json'),
    })


if __name__ == '__main__':
    audit(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
