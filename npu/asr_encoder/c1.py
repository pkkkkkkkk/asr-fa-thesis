"""C1 same-weight preparation and independent saved-evidence audit.

All arrays stay under ignored server result directories. Numerical distances
are engineering diagnostics, not recognition-quality acceptance thresholds.
"""
import copy
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from run_encoder_real_profile import durable, sha
from project_config import ROOT


def prepare(export_dir, directory):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import helper as h, TensorProto as TP, numpy_helper as nh
    from asr_encoder.diagnostics import embedded_tensors
    from check_asr_encoder_npu import metric

    source = export_dir / 'encoder_800.onnx'
    original = onnx.load(str(source), load_external_data=False)
    nodes = copy.deepcopy(list(original.graph.node[3:21]))
    assert [n.op_type for n in nodes] == ['Conv', 'Mul', 'Div', 'Erf', 'Add', 'Mul'] * 3
    original_input = nodes[0].input[0]
    nodes[0].input[0] = 'conv_input'
    tensors = embedded_tensors(original, nodes, export_dir)
    graph = h.make_graph(nodes, 'C1_same_M2_three_conv_erf_gelu',
        [h.make_tensor_value_info('conv_input', TP.FLOAT, [1,1,128,100])],
        [h.make_tensor_value_info('v20', TP.FLOAT, [1,480,16,13])], tensors)
    model = h.make_model(graph, producer_name='asr-fa-thesis C1', opset_imports=[h.make_opsetid('',17)])
    model.ir_version = 9
    path = directory / 'model.onnx'
    onnx.save_model(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(inferred.graph.output)}
    assert [shapes[n.output[0]] for n in nodes if n.op_type == 'Conv'] == [
        [1,480,64,50], [1,480,32,25], [1,480,16,13]]
    for n in nodes:
        if n.op_type == 'Conv':
            attrs = {a.name: h.get_attribute_value(a) for a in n.attribute}
            assert attrs == {'pads': [1,1,1,1], 'strides': [2,2]}
    options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    # Execute the unchanged batch-eight M2 prefix as a separate layout oracle.
    prefix = copy.deepcopy(list(original.graph.node[:21]))
    batch = h.make_model(h.make_graph(prefix, 'unchanged_M2_prefix',
        [h.make_tensor_value_info('mel', TP.FLOAT, [1,128,800])],
        [h.make_tensor_value_info('v20', TP.FLOAT, [8,480,16,13])],
        embedded_tensors(original, prefix, export_dir)), opset_imports=[h.make_opsetid('',17)])
    batch.ir_version = 9
    onnx.checker.check_model(batch, full_check=True)
    batch_path = directory / 'm2-prefix-reference.onnx'; onnx.save_model(batch, batch_path)
    oracle = ort.InferenceSession(str(batch_path), sess_options=options, providers=['CPUExecutionProvider'])
    weights = {t.name: nh.to_array(t).copy() for t in tensors}
    torch.set_num_threads(2)
    reference = Path(json.loads((export_dir/'manifest.json').read_text())['m1_reference'])/'native'
    contract = {'candidate': 'C1', 'probe': 'c1-conv100', 'source_sha256': sha(source),
        'model_sha256': sha(path), 'input_shape': [1,1,128,100], 'output_shape': [1,480,16,13],
        'layout': 'NCHW', 'nodes': len(nodes), 'operators': dict(Counter(n.op_type for n in nodes)),
        'removed_layout_input': original_input, 'numerical_policy': 'diagnostic_only',
        'cases': [], 'cpu_checks': [], 'conv_out_included': False,
        'gelu': 'x * 0.5 * (1 + erf(x / sqrt(2))); original M2 constants and node order',
        'attention': 'unchanged original window after future concatenation; no 100-frame attention'}
    for name in ('zero','random'):
        full_path = reference/(name+'.input.f32')
        full = np.fromfile(full_path,dtype='<f4').reshape(1,128,800)
        expected_batch = oracle.run(None, {'mel': full})[0]
        blocks = full.reshape(1,128,8,100).transpose(0,2,1,3).reshape(8,1,128,100)
        outputs = [session.run(None, {'conv_input': np.ascontiguousarray(b[None])})[0] for b in blocks]
        joined = np.concatenate(outputs,axis=0)
        assert np.array_equal(joined,expected_batch), 'Changing batch altered CPU prefix semantics'
        x = torch.from_numpy(np.ascontiguousarray(blocks[:1]))
        with torch.no_grad():
            for i in (1,2,3):
                stem = f'a.conv2d.{i}'
                x = torch.nn.functional.conv2d(x,torch.from_numpy(weights[stem+'.weight']),
                    torch.from_numpy(weights[stem+'.bias']),stride=2,padding=1)
                x = x * 0.5 * (1 + torch.erf(x / float(weights['sqrt2'])))
        independent = metric(outputs[0], x.numpy())
        assert independent['max_abs'] < 1e-4 and independent['relative_l2'] < 1e-4, 'CPU semantic reference mismatch'
        input_path = directory/(name+'.input.f32'); output_path = directory/(name+'.expected.f32')
        np.ascontiguousarray(blocks[:1],dtype='<f4').tofile(input_path)
        outputs[0].astype('<f4').tofile(output_path)
        contract['cases'].append({'name': name, 'input': str(input_path), 'input_sha256': sha(input_path),
            'expected': str(output_path), 'expected_sha256': sha(output_path)})
        contract['cpu_checks'].append({'case': name, 'm1_input_sha256': sha(full_path),
            'all_eight_blocks_bitwise_equal_to_M2_prefix': True, 'torch_independent': independent,
            'reference_all_finite': bool(np.isfinite(expected_batch).all()),
            'reference_nonzero_per_channel_min': int(np.count_nonzero(outputs[0],axis=(0,2,3)).min())})
    durable(directory/'diagnostic.json',contract)
    return {'status': 'passed_cpu_semantics_and_layout', 'model': str(path),
            'model_sha256': sha(path), 'checks': contract['cpu_checks']}


def audit(run, destination):
    """Read existing files only. A successful audit can describe failed compile."""
    import numpy as np
    from check_asr_encoder_npu import metric, assignment_counts
    launch = json.loads((run/'launch.json').read_text())
    manifest = json.loads((run/'manifest.json').read_text())
    result = json.loads((run/'result.json').read_text())
    resources = json.loads((run/'resources.json').read_text())
    assert result['status'] in ('completed','failed')
    # The first logout-interrupted controller saved the exit code only in its
    # resource record. Preserve and explicitly identify that incomplete schema.
    if 'child_exit_code' in result:
        assert resources['exit_code'] == result['child_exit_code']
    else:
        assert resources['exit_code'] == -15 and 'InterruptedError' in result.get('error','')
    assert launch['phase'] == 'compile'
    model_path = Path(launch['model'])
    contract = json.loads((model_path.parent/'diagnostic.json').read_text())
    assert json.loads((model_path.parent/'result.json').read_text())['status'] == 'completed'
    assert len(contract['cpu_checks']) == 2
    assert all(c['all_eight_blocks_bitwise_equal_to_M2_prefix'] and c['reference_all_finite'] for c in contract['cpu_checks'])
    assert sha(model_path) == contract['model_sha256'] == manifest['model_sha256']
    assert sha(model_path.parent/'diagnostic.json') == manifest['diagnostic_sha256']
    for name,digest in manifest['sources'].items():
        assert sha(run/'sources'/name) == digest
    for c in contract['cases']:
        assert sha(Path(c['input'])) == c['input_sha256'] and sha(Path(c['expected'])) == c['expected_sha256']
    worker = json.loads((run/'worker.json').read_text())
    log = (run/'child.log').read_text(errors='replace')
    reports = list(run.rglob('operator_assignment.json'))
    preliminary = run/'compiled/preliminary-vaiml-pass-summary.txt'
    hsi = run/'compiled/vaiml_par_0/0/flexmlrt-hsi.json'
    evidence = {'status': 'passed_saved_evidence_audit', 'no_additional_inference': True,
        'run': str(run), 'candidate': 'C1', 'child_exit_code': resources['exit_code'],
        'controller_exit_code_missing': 'child_exit_code' not in result,
        'npu_compiled': worker.get('npu_compiled',False), 'npu_executed': worker.get('npu_executed',False),
        'worker_status': worker['status'], 'assignment_counts': assignment_counts(reports),
        'assignment_report_count': len(reports), 'assignment_final': worker.get('npu_compiled',False),
        'memory_peak_bytes': resources['memory_peak_bytes'], 'memory_events': resources['memory_events'],
        'memory_measurement': resources.get('enforcement','cgroup memory.peak'),
        'min_host_available_bytes': resources['min_host_available_bytes'], 'comparisons': [],
        'cpu_fallback': 'unknown: session not created', 'deployable_npu_candidates': 0,
        'quality_evaluated': False, 'production_processes_unchanged': result['services_unchanged']}
    if preliminary.exists():
        summary_text = preliminary.read_text()
        evidence['preliminary_only'] = {'sha256':sha(preliminary),
            'operators_supported_18_of_18': '18(100.000%)' in summary_text,
            'host_type':'float32' if 'Model data type: float32' in summary_text else 'unknown',
            'device_type':'bfloat16' if 'Device data type: bfloat16' in summary_text else 'unknown'}
    if hsi.exists():
        interface = json.loads(hsi.read_text())
        evidence['lowered_interface_only'] = {key:[{k:v for k,v in item.items() if k in
            ('cpu_shape','cpu_format','cpu_dtype','hw_shape','hw_format','hw_dtype')} for item in interface[key]]
            for key in ('inputs','outputs')}
    assert result['services_unchanged'] and resources['memory_events'].get('oom_kill',0) == 0
    if worker.get('npu_executed'):
        profile = json.loads(Path(worker['profile']).read_text())
        providers = sorted({e.get('args',{}).get('provider') for e in profile if e.get('args',{}).get('provider')})
        assert 'VitisAIExecutionProvider' in providers
        evidence['profile_providers'] = providers
        evidence['cpu_fallback'] = 'CPUExecutionProvider' in providers
        for c, r in zip(contract['cases'],worker['runs']):
            ref = np.fromfile(c['expected'],dtype='<f4').reshape(contract['output_shape'])
            hashes = []
            for i, stored in enumerate(r['comparisons']):
                path = run/(c['name']+f'.{i}.output.f32')
                assert sha(path) == r['output_sha256'][i]
                out = np.fromfile(path,dtype='<f4').reshape(contract['output_shape'])
                actual = metric(out,ref)
                assert all(abs(actual[k]-stored[k]) < 1e-10 for k in actual)
                hashes.append(sha(path))
                evidence['comparisons'].append({'case': c['name'], 'repeat': i, **actual,
                    'all_finite': bool(np.isfinite(out).all()),
                    'all_zero_channels': int(np.all(out == 0,axis=(0,2,3)).sum()),
                    'expected_all_zero_channels': int(np.all(ref == 0,axis=(0,2,3)).sum())})
            assert len(set(hashes)) == 1, 'Unstable deterministic C1 output'
        contexts = (run/'contexts-after-runs.txt').read_text()
        evidence['xrt_execution_context_saved'] = 'context' in contexts.lower()
        evidence['classification'] = 'executed_requires_semantic_and_complete_cost_review'
    else:
        assert resources['exit_code'] != 0
        evidence['compiler_mapping_error_77_23363'] = '77-23363' in log
        evidence['compiler_dataformat_assertion'] = 'DataFormat.cpp:1167' in log
        if resources['exit_code'] == -15 and 'InterruptedError' in result.get('error',''):
            evidence['classification'] = 'invalid_interrupted_task_not_a_model_result'
        else:
            evidence['classification'] = ('blocked_hardware_resource_mapping' if '77-23363' in log
                                          else 'blocked_compile_or_session_creation')
        assert not list(run.glob('*.output.f32')), 'Unexpected output after failed execution'
    regression = subprocess.run([sys.executable,'-B',str(ROOT/'scripts/check_encoder_npu.py')],
        capture_output=True,text=True,timeout=30,check=True)
    durable(destination/'regression.json',json.loads(regression.stdout))
    lifecycle = destination/'supervisor-check'; lifecycle.mkdir()
    regression = subprocess.run([sys.executable,'-B',str(ROOT/'scripts/check_encoder_c1.py'),str(lifecycle)],
        capture_output=True,text=True,timeout=30,check=True)
    durable(destination/'supervisor-check.json',json.loads(regression.stdout))
    durable(destination/'audit.json',evidence)
    return evidence
