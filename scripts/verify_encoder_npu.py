#!/usr/bin/env python3
"""Independent saved-output/resource audit; never constructs an ORT session."""
import json
from pathlib import Path
from urllib.request import urlopen

from project_config import ROOT
from run_encoder_reference import processes, sha, write


def verify(export_dir, audit_dir):
    import numpy as np
    base = ROOT / 'results/encoder-npu'
    runs = []
    output_hashes = {}
    for directory in sorted(base.glob('run-*')):
        if directory == audit_dir:
            continue
        result = json.loads((directory / 'result.json').read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        # Keep the original M3 audit separate from named follow-up studies.
        if manifest.get('study'):
            continue
        worker = json.loads((directory / 'worker.json').read_text())
        resources = json.loads((directory / 'resources.json').read_text())
        assert result['status'] != 'running', 'Unfinished task: ' + str(directory)
        assert result['services_unchanged'] and result['services_after'] == manifest['services_before'] == processes()
        assert resources['status'] == 'finished' and resources['memory_limit_gib'] == 6
        events = dict(line.split() for line in resources['memory_events'].splitlines())
        assert all(int(events[key]) == 0 for key in ('max', 'oom', 'oom_kill'))
        assert result['min_host_available_bytes'] >= 4 * 1024**3
        assert int(resources['kernel_memory_peak']) < 6 * 1024**3
        assert worker['limits']['memory.max'] == str(6 * 1024**3)
        quota, period = map(int, worker['limits']['cpu.max'].split())
        assert quota <= 2 * period and worker['limits']['memory.swap.max'] == '0'
        model = Path(manifest['model'])
        assert sha(model) == manifest['model_sha256']
        log = (directory / 'job.log').read_text()
        classification = result['status']
        if 'DataFormat.cpp:1167' in log:
            assert resources['exit_code'] == -6 and not result['npu_executed']
            classification = 'compiler_data_format_assertion'
        elif '77-23363' in log:
            classification = 'aie_hardware_resource_constraint'
            assert not result['npu_executed']
        elif 'No documented NPU assignment' in log and worker.get('assignment_counts', {}).get('VAIML'):
            classification = 'harness_did_not_recognize_BF16_VAIML_label; compiled_but_not_run'
            assert not result['npu_executed']
        elif 'multiple hard links' in log:
            classification = 'diagnostic_preparation_hardlink_rejected; link_removed_and_replaced_by_embedded_prefix_weights'
            assert not result['npu_executed']
        elif worker.get('npu_executed'):
            classification = 'real_NPU_execution_numerical_gate_failed' if not worker['numerical_gate_passed'] else 'real_NPU_execution_passed'
        else:
            assert result['status'] == 'passed', 'Unclassified failure: ' + str(directory)
        entry = {'run': directory.name, 'phase': manifest['phase'], 'model': str(model.relative_to(ROOT)),
                 'model_sha256': manifest['model_sha256'], 'data_storage': manifest['data_storage'],
                 'status': result['status'], 'classification': classification,
                 'child_exit_code': resources['exit_code'], 'peak_cgroup_bytes': int(resources['kernel_memory_peak']),
                 'min_host_available_bytes': result['min_host_available_bytes'], 'elapsed_s': resources['elapsed_s'],
                 'npu_compiled_worker_flag': worker.get('npu_compiled', False), 'npu_executed': worker.get('npu_executed', False),
                 'assignment_counts': worker.get('assignment_counts', {}), 'independent_outputs': []}
        if worker.get('npu_executed'):
            assert 'VitisAIExecutionProvider' in worker['executed_profile_providers']
            context = (directory / 'contexts-after-runs.txt').read_text()
            assert 'HW Contexts:' in context and 'No hardware contexts' not in context
            contract = json.loads((model.parent / 'diagnostic.json').read_text())
            for case in worker['runs']:
                source_case = next(x for x in contract['cases'] if x['name'] == case['name'])
                expected = np.fromfile(source_case['expected'], dtype='<f4').reshape(contract['output_shape'])
                assert sha(Path(source_case['expected'])) == source_case['expected_sha256'] == case['reference_sha256']
                expected64 = expected.astype(np.float64)
                actual_hashes = []
                comparisons = []
                for repeat, saved in enumerate(case['comparisons']):
                    path = directory / (case['name'] + f'.{repeat}.output.f32')
                    actual = np.fromfile(path, dtype='<f4').reshape(contract['output_shape'])
                    assert np.isfinite(actual).all()
                    delta = actual.astype(np.float64) - expected64
                    recomputed = {'max_abs': float(np.max(np.abs(delta))), 'mean_abs': float(np.mean(np.abs(delta))),
                                  'relative_l2': float(np.sqrt(np.sum(delta * delta) / np.sum(expected64 * expected64)))}
                    assert all(abs(recomputed[key] - saved[key]) <= 1e-12 for key in saved)
                    actual_hashes.append(sha(path))
                    comparisons.append(recomputed)
                assert actual_hashes == case['output_sha256']
                assert len(set(actual_hashes)) == 1, 'Output repeat instability'
                entry['independent_outputs'].append({'input': case['name'], 'shape': contract['output_shape'],
                    'finite': True, 'repeats_bitwise_equal': True, 'comparison': comparisons[0],
                    'output_sha256': actual_hashes[0], 'measured_ms': case['measured_ms'], 'warmup_ms': case['warmup_ms']})
                output_hashes.setdefault(case['name'], set()).add(actual_hashes[0])
        names = ['job.log', 'result.json', 'manifest.json', 'worker.json', 'resources.json', 'policy.json', 'command.json',
                 'xrt.txt', 'contexts-before.txt', 'contexts-session.txt', 'contexts-after-runs.txt',
                 'vai_ep_config.json', 'compiled/operator_assignment.json', 'encoder_ctx.onnx']
        entry['record_sha256'] = {name: sha(directory / name) for name in names if (directory / name).is_file()}
        runs.append(entry)
    assert all(len(values) == 1 for values in output_hashes.values()), 'Layout variants have different outputs; report separately'
    m2 = json.loads((export_dir / 'export.json').read_text())['artifacts']
    assert all(sha(export_dir / name) == m2[name] for name in ('encoder_800.onnx', 'weights.f32'))
    assert (export_dir / 'weights.f32').stat().st_nlink == 1, 'M2 weights have a diagnostic hard link'
    health = {}
    for port in (8088, 8765):
        with urlopen(f'http://127.0.0.1:{port}/health', timeout=5) as response:
            health[str(port)] = json.loads(response.read())
        assert health[str(port)]['status'] == 'ok'
    assert health['8765']['fa_ready']
    report = {'status': 'passed_saved_evidence_audit', 'full_encoder_feasibility': 'blocked',
              'scope': 'M3 bounded synthetic-input feasibility and failure localization; not end-to-end or recognition quality',
              'no_additional_inference': True, 'm2_artifacts_unchanged': True,
              'all_recorded_jobs_within_resource_budget': True, 'all_services_unchanged': True,
              'health': health, 'runs': runs,
              'known_harness_issues_preserved': ['initial ONNX hardlink preparation rejection', 'initial BF16 report label parser rejection'],
              'tested_full_layouts': ['auto', 'unvectorized'],
              'unexecuted_variants': ['rank-one constants are CPU-bitwise equivalent only; no NPU compilation attempted'],
              'next': ['localize 28-node frontend format assertion at conv_out/reshape/position boundary',
                       'isolate first-block numerical mismatch using LayerNorm/Gemm/attention diagnostics before any integration']}
    write(audit_dir / 'audit.json', report)
    return {'status': report['status'], 'full_encoder_feasibility': 'blocked', 'runs_verified': len(runs),
            'path': str(audit_dir / 'audit.json'), 'sha256': sha(audit_dir / 'audit.json')}
