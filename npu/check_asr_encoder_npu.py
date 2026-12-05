#!/usr/bin/env python3
"""M3 worker: strict VitisAI session, assignment, real run and numeric outputs."""
import argparse
import ctypes
import importlib.metadata
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_encoder_reference import sha, write


def limits():
    if os.environ.get('THESIS_C1_SUPERVISED') == '1':
        space = resource.getrlimit(resource.RLIMIT_AS)
        assert space == (6 * 1024**3, 6 * 1024**3)
        assert len(os.sched_getaffinity(0)) <= 2
        assert resource.getrlimit(resource.RLIMIT_CORE) == (0, 0)
        return {'backend': 'tmux_supervisor', 'address_space_limit_per_process': space[0],
                'allowed_logical_cpus': sorted(os.sched_getaffinity(0)),
                'aggregate_rss_stop_bytes': 4 * 1024**3, 'aggregate_limit_is_sampled': True}
    relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    values = {name: (group / name).read_text().strip() for name in ('memory.max', 'memory.swap.max', 'cpu.max')}
    assert values['memory.max'] == str(6 * 1024**3) and values['memory.swap.max'] == '0'
    quota, period = map(int, values['cpu.max'].split())
    assert quota <= 2 * period, 'CPU budget exceeded'
    assert ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) == 0, 'Cannot disable core dump'
    return values


def metric(actual, expected):
    import numpy as np
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return {'max_abs': float(np.abs(delta).max()), 'mean_abs': float(np.abs(delta).mean()),
            'relative_l2': float(np.linalg.norm(delta) / max(np.linalg.norm(expected.astype(np.float64)), 1e-30))}


def assignment_counts(reports):
    counts = {}
    for path in reports:
        for device in json.loads(path.read_text()).get('deviceStat', []):
            counts[device['name']] = counts.get(device['name'], 0) + int(device['nodeNum'])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('preflight', 'prepare', 'prepare-block', 'prepare-boundaries', 'prepare-refine', 'prepare-precision', 'prepare-controls', 'prepare-alignment', 'prepare-portable', 'compile', 'verify', 'verify-boundaries'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--export-dir', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data-storage', choices=('auto', 'unvectorized', 'vectorized'), default='auto')
    parser.add_argument('--study', default='')
    args = parser.parse_args()
    if os.environ.get('THESIS_C1_SUPERVISED') == '1':
        assert args.phase == 'compile'
        assert json.loads((args.model.parent / 'diagnostic.json').read_text())['candidate'] == 'C1'
    directory = args.run_dir
    report = {'status': 'started', 'phase': args.phase, 'limits': limits(),
              'npu_compiled': False, 'npu_executed': False, 'model_sha256': sha(args.model)}
    destination = directory / 'worker.json'
    write(destination, report)
    started = time.monotonic()
    try:
        import onnx
        import onnxruntime as ort
        import numpy as np
        report.update(python=sys.executable, ort_version=ort.__version__, onnx_version=onnx.__version__,
                      available_providers=ort.get_available_providers(),
                      packages={name: importlib.metadata.version(name) for name in ('voe', 'flexml', 'flexmlrt', 'onnxruntime-vitisai')},
                      environment={key: os.environ.get(key) for key in ('XILINX_XRT', 'VIRTUAL_ENV', 'LD_LIBRARY_PATH', 'TMPDIR')})
        assert 'VitisAIExecutionProvider' in report['available_providers']
        for label, extra in [('xrt', []), ('contexts-before', ['--device', '0000:66:00.1', '--report', 'aie-partitions'])]:
            query = subprocess.run(['xrt-smi', 'examine', '--batch', *extra], text=True, capture_output=True, timeout=15)
            (directory / (label + '.txt')).write_text(query.stdout + query.stderr)
            assert query.returncode == 0, 'XRT inspection failed'
            if label == 'contexts-before':
                assert 'No hardware contexts running on device' in query.stdout, 'NPU is already in use'
        onnx.checker.check_model(str(args.model), full_check=True)
        model = onnx.load(str(args.model), load_external_data=False)
        report['graph'] = {'nodes': len(model.graph.node), 'ir_version': model.ir_version,
                           'opset': [(x.domain, x.version) for x in model.opset_import],
                           'float_initializers': sum(x.data_type == 1 for x in model.graph.initializer)}
        if args.phase == 'preflight':
            report['status'] = 'passed'
            return
        if args.phase == 'verify':
            from verify_encoder_npu import verify
            report['audit'] = verify(args.export_dir, directory)
            report['status'] = 'passed'
            return
        if args.phase in ('prepare-boundaries', 'prepare-refine', 'prepare-precision', 'prepare-controls', 'prepare-alignment', 'prepare-portable', 'verify-boundaries'):
            from asr_encoder.boundary_probes import prepare, prepare_refine, prepare_precision, prepare_controls, prepare_alignment, prepare_portable, verify
            assert args.study, 'Boundary investigation requires a study name'
            action = {'prepare-boundaries': prepare, 'prepare-refine': prepare_refine, 'prepare-precision': prepare_precision, 'prepare-controls': prepare_controls, 'prepare-alignment': prepare_alignment, 'prepare-portable': prepare_portable}
            report['boundary'] = (action[args.phase](args.export_dir, directory, args.study) if args.phase in action
                                  else verify(directory, args.study))
            report['status'] = 'passed'
            return
        if args.phase in ('prepare', 'prepare-block'):
            from asr_encoder.diagnostics import prepare, prepare_blocks
            report['diagnostics'] = (prepare if args.phase == 'prepare' else prepare_blocks)(args.export_dir, directory)
            report['status'] = 'passed'
            return
        config = {'passes': [{'name': 'init', 'plugin': 'vaip-pass_init'},
                  {'name': 'vaiml_partition', 'plugin': 'vaip-pass_vaiml_partition',
                   'vaiml_config': {'optimize_level': 1, 'preferred_data_storage': args.data_storage}}],
                  'target': 'VAIML', 'targets': [{'name': 'VAIML', 'pass': ['init', 'vaiml_partition']}]}
        write(directory / 'vai_ep_config.json', config)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 1
        options.enable_profiling = True
        options.profile_file_prefix = str(directory / 'ort-profile')
        options.add_session_config_entry('ep.context_enable', '1')
        options.add_session_config_entry('ep.context_file_path', str(directory / 'encoder_ctx.onnx'))
        options.add_session_config_entry('ep.context_embed_mode', '0')
        provider = {'config_file': str(directory / 'vai_ep_config.json'), 'cache_dir': str(directory),
                    'cache_key': 'compiled', 'enable_cache_file_io_in_mem': '0'}
        os.environ['XLNX_ONNX_EP_REPORT_FILE'] = 'operator_assignment.json'

        class StrictSession(ort.InferenceSession):
            def set_providers(self, providers=None, provider_options=None):
                if not providers or 'VitisAIExecutionProvider' not in providers:
                    raise RuntimeError('Refusing automatic CPU-only retry')
                return super().set_providers(providers, provider_options)

        report.update(status='creating_session', provider_options=provider,
                      precision_request='FP32 ONNX to VAIML BF16 pipeline; inspect lowered IR for actual types')
        write(destination, report)
        created = time.monotonic()
        session = StrictSession(str(args.model), sess_options=options,
                                providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
                                provider_options=[provider, {}])
        session.disable_fallback()
        report['session_creation_s'] = time.monotonic() - created
        report['session_providers'] = session.get_providers()
        assert 'VitisAIExecutionProvider' in report['session_providers'], 'CPU-only session'
        reports = list(directory.rglob('operator_assignment.json'))
        counts = assignment_counts(reports)
        report.update(assignment_reports=[str(x) for x in reports], assignment_counts=counts)
        # BF16 1.9 reports VAIML nodes; INT8 reports NPU nodes. Preserve both
        # raw labels, and require runtime/profile evidence below in either case.
        assert counts.get('NPU', 0) + counts.get('VAIML', 0) > 0, 'No documented NPU assignment'
        report.update(npu_compiled=True, status='session_created')
        report['inputs'] = [{'name': x.name, 'shape': x.shape, 'type': x.type} for x in session.get_inputs()]
        report['outputs'] = [{'name': x.name, 'shape': x.shape, 'type': x.type} for x in session.get_outputs()]
        write(destination, report)
        def contexts(label):
            query = subprocess.run(['xrt-smi', 'examine', '--batch', '--device', '0000:66:00.1', '--report', 'aie-partitions'], text=True, capture_output=True, timeout=15)
            (directory / (label + '.txt')).write_text(query.stdout + query.stderr)
            assert query.returncode == 0, 'XRT context inspection failed'
        contexts('contexts-session')
        # Diagnostic graphs have their own arrays and contracts; no fabricated full-encoder result.
        diagnostic = args.model.parent / 'diagnostic.json'
        if args.model == args.export_dir / 'encoder_800.onnx':
            m2 = json.loads((args.export_dir / 'manifest.json').read_text())
            reference = Path(m2['m1_reference']) / 'native'
            contract = {'input_shape': [1,128,800], 'output_shape': [104,2048],
                        'cases': [{'name': name, 'input': str(reference / (name + '.input.f32')),
                                   'expected': str(args.export_dir / (name + '.onnx.f32'))} for name in ('zero', 'random')]}
        else:
            contract = json.loads(diagnostic.read_text())
        policy = json.loads((directory / 'policy.json').read_text())
        report['runs'] = []
        numeric_ok = True
        for case in contract['cases']:
            data = np.fromfile(case['input'], dtype='<f4').reshape(contract['input_shape'])
            expected = np.fromfile(case['expected'], dtype='<f4').reshape(contract['output_shape'])
            assert data.flags.c_contiguous and np.isfinite(data).all()
            case_report = {'name': case['name'], 'input_sha256': sha(Path(case['input'])),
                           'reference_sha256': sha(Path(case['expected'])), 'measured_ms': []}
            t = time.monotonic()
            session.run(None, {session.get_inputs()[0].name: data})
            case_report['warmup_ms'] = (time.monotonic() - t) * 1000
            for repeat in range(policy['measured_runs_per_input']):
                t = time.monotonic()
                output = session.run(None, {session.get_inputs()[0].name: data})[0]
                report['inference_returned'] = True
                case_report['measured_ms'].append((time.monotonic() - t) * 1000)
                values = metric(output, expected)
                case_report.setdefault('comparisons', []).append(values)
                output_path = directory / (case['name'] + f'.{repeat}.output.f32')
                np.asarray(output, dtype='<f4').tofile(output_path)
                case_report.setdefault('output_sha256', []).append(sha(output_path))
                numeric_ok &= all(values[key] <= limit for key, limit in policy['vs_m2_fp32'].items())
            report['runs'].append(case_report)
            write(destination, report)
        profile = session.end_profiling()
        events = json.loads(Path(profile).read_text())
        providers = sorted({x.get('args', {}).get('provider') for x in events if x.get('args', {}).get('provider')})
        report['executed_profile_providers'] = providers
        assert 'VitisAIExecutionProvider' in providers, 'No VitisAI kernel execution in ORT profile'
        contexts('contexts-after-runs')
        report.update(npu_executed=True, numerical_gate_passed=bool(numeric_ok), profile=profile,
                      scope='Synthetic numerical feasibility; full calls include host conversions, fallback and readback; not end-to-end speed or ASR quality')
        # C1 retains these distances as diagnostics, with independent semantic
        # review. Never reinterpret the legacy M3 gate as ASR quality acceptance.
        report['numerical_policy'] = contract.get('numerical_policy', 'legacy_engineering_gate')
        if report['numerical_policy'] != 'diagnostic_only':
            assert numeric_ok, 'Numerical gate failed'
        report['status'] = 'passed'
    except BaseException:
        report.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        write(destination, report)


if __name__ == '__main__':
    main()
