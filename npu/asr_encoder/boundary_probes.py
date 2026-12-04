"""M3 follow-up: exact frontend boundaries and single-block numerical probes.

CPU equivalence precedes NPU attempts. All arrays are synthetic and remain on
the server. This module never mutates an M1/M2 artifact or the frozen gates.
"""
import copy
import json
from pathlib import Path

from project_config import ROOT
from run_encoder_reference import sha, write
from asr_encoder.diagnostics import embedded_tensors


def _shape(onnx, value):
    return [int(d.dim_value) for d in value.type.tensor_type.shape.dim]


def prepare(export_dir, directory, study):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as TP, numpy_helper as nh
    source = export_dir / 'encoder_800.onnx'
    source_model = onnx.load(str(source), load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(source_model, strict_mode=True)
    shapes = {v.name: _shape(onnx, v) for v in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    saved = {}
    # Save a first-block CPU timeline once, then reuse it for all narrower probes.
    taps = ['v20', 'v23', 'v27', 'v28', 'v29', 'v31', 'v34', 'v37', 'v39', 'v40', 'v41', 'v42', 'v44', 'v45', 'v46', 'v47', 'v48', 'v53', 'v54', 'v55']
    nodes = copy.deepcopy(list(source_model.graph.node[:56]))
    graph = h.make_graph(nodes, 'same_weight_first_block_cpu_timeline',
                        [h.make_tensor_value_info('mel', TP.FLOAT, [1,128,800])],
                        [h.make_tensor_value_info(name, TP.FLOAT, shapes[name]) for name in taps],
                        embedded_tensors(source_model, nodes, export_dir))
    timeline = h.make_model(graph, producer_name='M3 boundary CPU reference', opset_imports=[h.make_opsetid('',17)])
    timeline.ir_version = 9
    timeline_path = directory / 'timeline.cpu.onnx'
    onnx.save_model(timeline, timeline_path)
    onnx.checker.check_model(str(timeline_path), full_check=True)
    session = ort.InferenceSession(str(timeline_path), sess_options=options, providers=['CPUExecutionProvider'])
    m1 = Path(json.loads((export_dir / 'manifest.json').read_text())['m1_reference']) / 'native'
    for case in ('zero', 'random'):
        mel_path = m1 / (case + '.input.f32')
        outputs = session.run(taps, {'mel': np.fromfile(mel_path, dtype='<f4').reshape(1,128,800)})
        saved[case] = {}
        for name, values in zip(taps, outputs):
            assert list(values.shape) == shapes[name] and np.isfinite(values).all()
            path = directory / (case + '.' + name + '.cpu.f32')
            values.astype('<f4').tofile(path)
            saved[case][name] = path
    del session, timeline
    position_proto = next(t for t in embedded_tensors(source_model, list(source_model.graph.node[25:27]), export_dir)
                          if t.name == 'a.position_embd.weight')
    position = nh.to_array(position_proto)[:13]
    assert position.shape == (13,1024)
    flat_position = nh.from_array(np.tile(position, (8,1)).astype(np.float32), 'position_flat')
    specs = [
        ('frontend-tail', 21, 28, 'v20', 'v27', None),
        ('position-original', 24, 28, 'v23', 'v27', None),
        ('position-flat', 0, 0, 'v23', 'v27', [h.make_node('Add', ['v23','position_flat'], ['v27'], name='position_flat_add')]),
        ('ln1', 28, 29, 'v27', 'v28', None),
        ('q-gemm', 29, 30, 'v28', 'v29', None),
    ]
    summary = []
    for label, begin, end, input_name, output_name, custom in specs:
        target = directory / label
        target.mkdir()
        selected = copy.deepcopy(list(source_model.graph.node[begin:end])) if custom is None else custom
        tensors = embedded_tensors(source_model, selected, export_dir) if custom is None else [flat_position]
        graph = h.make_graph(selected, 'same_weight_boundary_' + label,
                            [h.make_tensor_value_info(input_name, TP.FLOAT, shapes[input_name])],
                            [h.make_tensor_value_info(output_name, TP.FLOAT, shapes[output_name])], tensors)
        proto = h.make_model(graph, producer_name='M3 boundary probe', opset_imports=[h.make_opsetid('',17)])
        proto.ir_version = 9
        path = target / 'model.onnx'
        onnx.save_model(proto, path)
        onnx.checker.check_model(str(path), full_check=True)
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        contract = {'study': study, 'probe': label, 'source_model': str(source), 'source_sha256': sha(source),
                    'model_sha256': sha(path), 'timeline_sha256': sha(timeline_path),
                    'input_shape': shapes[input_name], 'output_shape': shapes[output_name],
                    'input_name': input_name, 'output_name': output_name, 'nodes': [n.name for n in selected],
                    'scope': 'same-weight synthetic boundary probe; not full encoder or speed/recognition acceptance',
                    'cpu_equivalence': [], 'cases': []}
        for case in ('zero', 'random'):
            x = np.fromfile(saved[case][input_name], dtype='<f4').reshape(shapes[input_name])
            expected = np.fromfile(saved[case][output_name], dtype='<f4').reshape(shapes[output_name])
            output = session.run(None, {input_name: x})[0]
            from check_asr_encoder_npu import metric
            values = metric(output, expected)
            assert values['max_abs'] <= 1e-5 and values['mean_abs'] <= 1e-6 and values['relative_l2'] <= 1e-4
            contract['cpu_equivalence'].append(dict(input=case, **values))
            contract['cases'].append({'name': case, 'input': str(saved[case][input_name]),
                'input_sha256': sha(saved[case][input_name]), 'expected': str(saved[case][output_name]),
                'expected_sha256': sha(saved[case][output_name])})
        write(target / 'diagnostic.json', contract)
        summary.append({'probe': label, 'model': str(path), 'sha256': sha(path),
                        'cpu_equivalence': contract['cpu_equivalence']})
        del session
    report = {'study': study, 'status': 'passed_cpu_preparation', 'source_sha256': sha(source),
              'budget': '6GiB, 200% CPU, 600s/task, reserve4GiB; serial NPU probes',
              'round_one_hypotheses': ['rank-changing position broadcast triggers format assertion',
                                       'block numerical error already exists in first LayerNorm or Q Gemm'],
              'probes': summary}
    write(directory / 'boundary-plan.json', report)
    return report


def verify(directory, study):
    """Verify a named study from saved records; never creates an ORT session."""
    import numpy as np
    import onnx
    from urllib.request import urlopen
    from run_encoder_reference import processes
    rows=[]; npu_runs=0; arrays=0
    for run,manifest in study_runs(study):
        if run==directory:
            continue
        result=json.loads((run/'result.json').read_text())
        worker=json.loads((run/'worker.json').read_text())
        resources=json.loads((run/'resources.json').read_text())
        assert result['status'] in ('passed','failed') and resources['status']=='finished'
        assert result['services_unchanged'] and manifest['services_before']==result['services_after']==processes()
        events=dict(line.split() for line in resources['memory_events'].splitlines())
        assert all(int(events[k])==0 for k in ('max','oom','oom_kill'))
        assert int(resources['kernel_memory_peak'])<6*1024**3 and result['min_host_available_bytes']>=4*1024**3
        assert worker['limits']['memory.max']==str(6*1024**3) and worker['limits']['memory.swap.max']=='0'
        quota,period=map(int,worker['limits']['cpu.max'].split()); assert quota<=period*2
        for name,digest in manifest['sources'].items():
            assert sha(run/'sources'/name)==digest, 'Source snapshot mismatch: '+str(run/name)
        assert sha(Path(manifest['model']))==manifest['model_sha256']
        row={'run':run.name,'phase':manifest['phase'],'status':result['status'],
             'peak_cgroup_bytes':int(resources['kernel_memory_peak']),'min_host_available_bytes':result['min_host_available_bytes'],
             'elapsed_s':resources['elapsed_s'],'exit_code':resources['exit_code'],
             'npu_compiled':worker['npu_compiled'],'npu_executed':worker['npu_executed'],'outputs':[]}
        log=(run/'job.log').read_text()
        if manifest['phase']=='compile':
            contract=manifest['diagnostic_contract']
            row['probe']=contract['probe']; row['model_sha256']=manifest['model_sha256']
            assert sha(Path(manifest['model']).parent/'diagnostic.json')==manifest['diagnostic_contract_sha256']
            assert all(all(v[k]<=threshold for k,threshold in [('max_abs',1e-5),('mean_abs',1e-6),('relative_l2',1e-4)]) for v in contract['cpu_equivalence'])
            if 'DataFormat.cpp:1167' in log:
                assert resources['exit_code']==-6 and not worker['npu_executed']
                row['classification']='format_assertion'
            elif '77-23363' in log:
                assert not worker['npu_executed'] and resources['exit_code']!=0
                row['classification']='aie_hardware_resource_constraint'
            else:
                assert worker['npu_executed'] and worker['npu_compiled']
                npu_runs+=1
                assignments=worker['assignment_counts']; assert assignments.get('VAIML',0)+assignments.get('NPU',0)>0
                profile=json.loads(Path(worker['profile']).read_text())
                assert any(e.get('args',{}).get('provider')=='VitisAIExecutionProvider' for e in profile)
                context=(run/'contexts-after-runs.txt').read_text()
                lines=context.splitlines(); submissions=[]; completions=[]
                for index,line in enumerate(lines[:-1]):
                    fields=line.split('|')
                    if len(fields)>4 and fields[1].strip().isdigit():
                        submissions.append(int(fields[3])); completions.append(int(lines[index+1].split('|')[3]))
                policy=json.loads((run/'policy.json').read_text())
                expected_calls=len(contract['cases'])*(policy['warmups_per_input']+policy['measured_runs_per_input'])
                assert sum(submissions)==sum(completions)==expected_calls
                row['submissions']=sum(submissions); row['completions']=sum(completions)
                gates=[]
                for case in contract['cases']:
                    assert sha(Path(case['input']))==case['input_sha256'] and sha(Path(case['expected']))==case['expected_sha256']
                    expected=np.fromfile(case['expected'],dtype='<f4').reshape(contract['output_shape'])
                    expected64=expected.astype(np.float64); denominator=max(float(np.sqrt(np.sum(expected64**2))),1e-30)
                    saved=next(r for r in worker['runs'] if r['name']==case['name'])
                    hashes=[]; comparison=None; first=None
                    for repeat in range(policy['measured_runs_per_input']):
                        path=run/(case['name']+f'.{repeat}.output.f32')
                        output=np.fromfile(path,dtype='<f4').reshape(contract['output_shape']); assert np.isfinite(output).all()
                        delta=output.astype(np.float64)-expected64
                        values={'max_abs':float(np.max(np.abs(delta))),'mean_abs':float(np.mean(np.abs(delta))),
                                'relative_l2':float(np.sqrt(np.sum(delta**2))/denominator)}
                        assert all(abs(v-saved['comparisons'][repeat][k])<=1e-12 for k,v in values.items())
                        hashes.append(sha(path)); arrays+=1
                        gates.append(all(v<=policy['vs_m2_fp32'][k] for k,v in values.items()))
                        comparison=values
                        if first is None: first=output
                    assert hashes==saved['output_sha256'] and len(set(hashes))==1
                    checked={'case':case['name'],'comparison':comparison,'output_sha256':hashes[0],'repeats_bitwise_equal':True}
                    if contract['probe'].startswith('portable-identity-'):
                        width=contract['output_shape'][1]
                        x=np.fromfile(case['input'],dtype='<f4').reshape(128,width)
                        assert np.all((x.view(np.uint32)&np.uint32(0xffff))==0), 'Input is not BF16 exact'
                        assert np.array_equal(expected,x)
                        graph=onnx.load(manifest['model']).graph
                        assert len(graph.node)==1 and graph.node[0].op_type=='Gemm'
                        tensors={t.name:onnx.numpy_helper.to_array(t) for t in graph.initializer}
                        assert np.array_equal(tensors['identity'],np.eye(width,dtype=np.float32))
                        assert np.count_nonzero(tensors['zero_bias'])==0
                        if case['name']=='pattern':
                            row_index=np.arange(128)[:,None]; column_index=np.arange(width)[None,:]
                            assert np.array_equal(x,(((row_index*17+column_index*7)%127)-63).astype(np.float32)/64)
                            checked['last_half_nonzero_elements']=int(np.count_nonzero(first[:,width//2:]))
                            checked['first_half_max_abs']=float(np.max(np.abs(first[:,:width//2]-x[:,:width//2])))
                            checked['last_half_expected_nonzero_elements']=int(np.count_nonzero(x[:,width//2:]))
                    row['outputs'].append(checked)
                assert bool(all(gates))==worker['numerical_gate_passed']
                assert (result['status']=='passed')==all(gates)
                row['classification']='numerical_passed' if all(gates) else 'numerical_gate_failed'
        else:
            assert result['status']=='passed' and resources['exit_code']==0
            row['classification']='cpu_preparation_passed'
        selected=['manifest.json','result.json','worker.json','resources.json','job.log','contexts-after-runs.txt','encoder_ctx.onnx','compiled/compiled.rai']
        row['record_sha256']={name:sha(run/name) for name in selected if (run/name).is_file()}
        rows.append(row)
    health={}
    for port in (8088,8765):
        with urlopen(f'http://127.0.0.1:{port}/health',timeout=5) as response: health[str(port)]=json.loads(response.read())
        assert health[str(port)]['status']=='ok'
    assert health['8765']['fa_ready']
    result={'status':'passed_independent_saved_evidence_audit','study':study,'no_additional_inference':True,
            'full_encoder_deployment':'not_verified','runs_verified':len(rows),'npu_runs_verified':npu_runs,
            'measured_arrays_verified':arrays,'health':health,'all_original_services_unchanged':True,'runs':rows,
            'unexecuted_variants':['conv-out-original','conv-out-zero-bias','q-full-bias'],
            'scope':'bounded boundary diagnosis; raw records remain failed where numerical or compilation gates failed'}
    write(directory/'boundary-audit.json',result)
    return {'status':result['status'],'runs_verified':len(rows),'npu_runs_verified':npu_runs,'arrays_verified':arrays,
            'path':str(directory/'boundary-audit.json'),'sha256':sha(directory/'boundary-audit.json')}


def study_runs(study):
    found = []
    for path in sorted((ROOT / 'results/encoder-npu').glob('run-*')):
        manifest = path / 'manifest.json'
        if manifest.exists():
            data = json.loads(manifest.read_text())
            if data.get('study') == study:
                found.append((path, data))
    return found


def prepare_refine(export_dir, directory, study):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as TP, numpy_helper as nh
    from check_asr_encoder_npu import metric
    previous = [p for p, m in study_runs(study) if m['phase'] == 'prepare-boundaries' and
                json.loads((p / 'result.json').read_text())['status'] == 'passed']
    assert previous
    reference = previous[-1]
    source = export_dir / 'encoder_800.onnx'
    model = onnx.load(str(source), load_external_data=False)
    qnode = copy.deepcopy(model.graph.node[29])
    qweights = embedded_tensors(model, [qnode], export_dir)
    weights = nh.to_array(next(t for t in qweights if t.name.endswith('.weight')))
    bias = nh.to_array(next(t for t in qweights if t.name.endswith('.bias')))
    q_run = [p for p, m in study_runs(study) if m.get('diagnostic_contract', {}).get('probe') == 'q-gemm'][-1]
    q_report = json.loads((q_run / 'worker.json').read_text())
    assert q_report['npu_executed']
    analysis = {}
    for case in ('zero', 'random'):
        x = np.fromfile(reference / (case + '.v28.cpu.f32'), dtype='<f4').reshape(104,1024)
        actual = np.fromfile(q_run / (case + '.0.output.f32'), dtype='<f4').reshape(104,1024)
        candidates = {'correct_transB1': x @ weights.T + bias, 'transB_ignored': x @ weights + bias,
                      'bias_omitted': x @ weights.T, 'bias_doubled': x @ weights.T + 2 * bias}
        analysis[case] = {name: metric(actual, values) for name, values in candidates.items()}
    write(directory / 'q-algebra-analysis.json', {'source_run': str(q_run), 'comparisons': analysis})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    convnode = copy.deepcopy(model.graph.node[23])
    convweights = embedded_tensors(model, [convnode], export_dir)
    for case in ('zero', 'random'):
        conv = np.fromfile(reference / (case + '.v20.cpu.f32'), dtype='<f4').reshape(8,480,16,13)
        x = conv.transpose(0,3,1,2).reshape(104,7680)
        x.astype('<f4').tofile(directory / (case + '.v22.cpu.f32'))
    transposed_weights = [nh.from_array(np.ascontiguousarray(weights.T), 'q_weight_transposed'),
                          copy.deepcopy(next(t for t in qweights if t.name.endswith('.bias')))]
    specs = [
        ('q-pretransposed', [h.make_node('Gemm', ['v28','q_weight_transposed',qnode.input[2]], ['v29'], name='q_gemm_transB0', transB=0)], transposed_weights,
         'v28', 'v29', [104,1024], reference),
        ('q-matmul-add', [h.make_node('MatMul', ['v28','q_weight_transposed'], ['q_no_bias'], name='q_matmul'),
                          h.make_node('Add', ['q_no_bias',qnode.input[2]], ['v29'], name='q_bias_add')], transposed_weights,
         'v28', 'v29', [104,1024], reference),
        ('conv-out-original', [convnode], convweights, 'v22', 'v23', [104,7680], directory),
        ('conv-out-zero-bias', [h.make_node('Gemm', [*convnode.input,'conv_zero_bias'], ['v23'], name='conv_out_explicit_zero_bias', transB=1)],
         convweights + [nh.from_array(np.zeros(1024, dtype=np.float32),'conv_zero_bias')], 'v22', 'v23', [104,7680], directory)
    ]
    summary = []
    for label, nodes, tensors, input_name, output_name, input_shape, input_dir in specs:
        target = directory / label
        target.mkdir()
        graph = h.make_graph(nodes, 'M3_' + label,
                            [h.make_tensor_value_info(input_name, TP.FLOAT, input_shape)],
                            [h.make_tensor_value_info(output_name, TP.FLOAT, [104,1024])], tensors)
        proto = h.make_model(graph, producer_name='M3 Gemm refinement', opset_imports=[h.make_opsetid('',17)])
        proto.ir_version = 9
        path = target / 'model.onnx'
        onnx.save_model(proto, path)
        onnx.checker.check_model(str(path), full_check=True)
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        contract = {'study': study, 'probe': label, 'source_sha256': sha(source), 'model_sha256': sha(path),
                    'reference_directory': str(reference), 'input_shape': input_shape, 'output_shape': [104,1024],
                    'scope': 'exact same-weight Gemm semantics; CPU-equivalent representation diagnostic',
                    'cpu_equivalence': [], 'cases': []}
        for case in ('zero', 'random'):
            input_path = input_dir / (case + '.' + input_name + '.cpu.f32')
            expected_path = reference / (case + '.' + output_name + '.cpu.f32')
            output = session.run(None, {input_name: np.fromfile(input_path, dtype='<f4').reshape(input_shape)})[0]
            values = metric(output, np.fromfile(expected_path, dtype='<f4').reshape(104,1024))
            assert values['max_abs'] <= 1e-5 and values['mean_abs'] <= 1e-6 and values['relative_l2'] <= 1e-4
            contract['cpu_equivalence'].append(dict(input=case, **values))
            contract['cases'].append({'name': case, 'input': str(input_path), 'input_sha256': sha(input_path),
                                      'expected': str(expected_path), 'expected_sha256': sha(expected_path)})
        write(target / 'diagnostic.json', contract)
        summary.append({'probe': label, 'model': str(path), 'cpu_equivalence': contract['cpu_equivalence']})
        del session
    write(directory / 'refinement-plan.json', {'study': study, 'status': 'passed_cpu_preparation',
        'hypotheses': ['Gemm transB or bias lowering explains the Q mismatch', 'missing Gemm bias or convolution/Gemm transition explains format assertion'],
        'reference_directory': str(reference), 'probes': summary, 'q_algebra_analysis': analysis})
    return {'status': 'passed_cpu_preparation', 'probes': summary, 'q_algebra_analysis': analysis}


def bf16_rne(values):
    """Finite FP32 to BF16 round-to-nearest-even, returned as exact FP32 values."""
    import numpy as np
    values = np.ascontiguousarray(values, dtype=np.float32)
    assert np.isfinite(values).all()
    bits = values.view(np.uint32)
    return ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def prepare_precision(export_dir, directory, study):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as TP, numpy_helper as nh
    from check_asr_encoder_npu import metric
    runs = study_runs(study)
    reference = [p for p, m in runs if m['phase'] == 'prepare-boundaries' and json.loads((p / 'result.json').read_text())['status'] == 'passed'][-1]
    q_run = [p for p, m in runs if m.get('diagnostic_contract', {}).get('probe') == 'q-gemm'][-1]
    source = export_dir / 'encoder_800.onnx'
    model = onnx.load(str(source), load_external_data=False)
    qweights = embedded_tensors(model, [model.graph.node[29]], export_dir)
    weight = nh.to_array(next(t for t in qweights if t.name.endswith('.weight')))
    bias = nh.to_array(next(t for t in qweights if t.name.endswith('.bias')))
    precision = {'source_run': str(q_run), 'hypothesis': 'BF16 rounding of same-weight Gemm explains the large discrepancy',
                 'weight_max_abs': float(np.abs(weight).max()), 'weight_rms': float(np.sqrt(np.mean(weight.astype(np.float64)**2))),
                 'bias_max_abs': float(np.abs(bias).max()), 'comparisons': {}}
    for case in ('zero', 'random'):
        x = np.fromfile(reference / (case + '.v28.cpu.f32'), dtype='<f4').reshape(104,1024)
        actual = np.fromfile(q_run / (case + '.0.output.f32'), dtype='<f4').reshape(104,1024)
        expected = np.fromfile(reference / (case + '.v29.cpu.f32'), dtype='<f4').reshape(104,1024)
        both = bf16_rne(x) @ bf16_rne(weight).T + bf16_rne(bias)
        candidates = {'input_bf16_only': bf16_rne(x) @ weight.T + bias,
                      'weight_bf16_only': x @ bf16_rne(weight).T + bias,
                      'all_operands_bf16_fp32_accumulate': both,
                      'all_operands_and_output_bf16': bf16_rne(both)}
        precision['comparisons'][case] = {'input_max_abs': float(np.abs(x).max()),
            'vs_npu': {name: metric(actual, values) for name, values in candidates.items()},
            'vs_fp32': {name: metric(values, expected) for name, values in candidates.items()}}
    write(directory / 'q-precision-oracle.json', precision)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {v.name: _shape(onnx, v) for v in list(inferred.graph.value_info) + list(inferred.graph.input)}
    options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.inter_op_num_threads = 1
    m1 = Path(json.loads((export_dir / 'manifest.json').read_text())['m1_reference']) / 'native'
    summary = []
    for label, end, output_name in [('conv-stack',21,'v20'), ('frontend-no-position',24,'v23')]:
        target = directory / label; target.mkdir()
        nodes = copy.deepcopy(list(model.graph.node[:end]))
        graph = h.make_graph(nodes, 'M3_' + label, [h.make_tensor_value_info('mel', TP.FLOAT, [1,128,800])],
                            [h.make_tensor_value_info(output_name, TP.FLOAT, shapes[output_name])], embedded_tensors(model, nodes, export_dir))
        proto = h.make_model(graph, producer_name='M3 convolution/Gemm boundary', opset_imports=[h.make_opsetid('',17)])
        proto.ir_version = 9
        path = target / 'model.onnx'; onnx.save_model(proto, path); onnx.checker.check_model(str(path), full_check=True)
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        contract = {'study': study, 'probe': label, 'source_sha256': sha(source), 'model_sha256': sha(path),
                    'input_shape': [1,128,800], 'output_shape': shapes[output_name], 'cpu_equivalence': [],
                    'scope': 'exact contiguous frontend prefix; not a speed claim', 'cases': []}
        for case in ('zero','random'):
            input_path = m1 / (case + '.input.f32')
            expected_path = reference / (case + '.' + output_name + '.cpu.f32')
            output = session.run(None, {'mel': np.fromfile(input_path, dtype='<f4').reshape(1,128,800)})[0]
            values = metric(output, np.fromfile(expected_path, dtype='<f4').reshape(shapes[output_name]))
            assert values['max_abs'] <= 1e-5 and values['mean_abs'] <= 1e-6 and values['relative_l2'] <= 1e-4
            contract['cpu_equivalence'].append(dict(input=case, **values))
            contract['cases'].append({'name': case, 'input': str(input_path), 'input_sha256': sha(input_path),
                                      'expected': str(expected_path), 'expected_sha256': sha(expected_path)})
        write(target / 'diagnostic.json', contract)
        summary.append({'probe': label, 'model': str(path), 'cpu_equivalence': contract['cpu_equivalence']})
        del session
    return {'status': 'passed_cpu_preparation', 'precision_oracle': precision, 'probes': summary}


def prepare_controls(export_dir, directory, study):
    """Positive matrix I/O control and explicit full-shape Gemm bias."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as TP, numpy_helper as nh
    from check_asr_encoder_npu import metric
    runs = study_runs(study)
    reference = [p for p, m in runs if m['phase'] == 'prepare-boundaries' and json.loads((p / 'result.json').read_text())['status'] == 'passed'][-1]
    q_run = [p for p, m in runs if m.get('diagnostic_contract', {}).get('probe') == 'q-gemm'][-1]
    model = onnx.load(str(export_dir / 'encoder_800.onnx'), load_external_data=False)
    original = model.graph.node[29]
    tensors = embedded_tensors(model, [original], export_dir)
    weight = next(t for t in tensors if t.name.endswith('.weight'))
    bias = nh.to_array(next(t for t in tensors if t.name.endswith('.bias')))
    bias_matrix = nh.from_array(np.tile(bias, (104,1)), 'q_bias_matrix')
    options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.inter_op_num_threads = 1
    summary = []
    layouts = {}
    specs = [('identity-gemm', [nh.from_array(np.eye(1024,dtype=np.float32),'identity_weight'),
                               nh.from_array(np.zeros(1024,dtype=np.float32),'zero_bias')],
              h.make_node('Gemm',['v28','identity_weight','zero_bias'],['result'],name='identity_gemm',transB=1), 'v28'),
             ('q-full-bias', [weight, bias_matrix],
              h.make_node('Gemm',['v28',original.input[1],'q_bias_matrix'],['result'],name='q_explicit_full_bias',transB=1), 'v29')]
    for label, initializers, node, expected_name in specs:
        target = directory / label; target.mkdir()
        graph = h.make_graph([node], 'M3_' + label, [h.make_tensor_value_info('v28',TP.FLOAT,[104,1024])],
                            [h.make_tensor_value_info('result',TP.FLOAT,[104,1024])], initializers)
        proto = h.make_model(graph, producer_name='M3 matrix controls', opset_imports=[h.make_opsetid('',17)]); proto.ir_version=9
        path = target/'model.onnx'; onnx.save_model(proto,path); onnx.checker.check_model(str(path),full_check=True)
        session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        contract={'study':study,'probe':label,'model_sha256':sha(path),'input_shape':[104,1024],'output_shape':[104,1024],
                  'scope':'matrix I/O positive control' if label=='identity-gemm' else 'same Q projection with a materialized full-shape bias',
                  'cpu_equivalence':[],'cases':[]}
        for case in ('zero','random'):
            input_path=reference/(case+'.v28.cpu.f32'); expected_path=reference/(case+'.'+expected_name+'.cpu.f32')
            x=np.fromfile(input_path,dtype='<f4').reshape(104,1024)
            expected=np.fromfile(expected_path,dtype='<f4').reshape(104,1024)
            values=metric(session.run(None,{'v28':x})[0],expected)
            assert values['max_abs']<=1e-5 and values['mean_abs']<=1e-6 and values['relative_l2']<=1e-4
            contract['cpu_equivalence'].append(dict(input=case,**values))
            contract['cases'].append({'name':case,'input':str(input_path),'input_sha256':sha(input_path),
                                      'expected':str(expected_path),'expected_sha256':sha(expected_path)})
            if case not in layouts:
                q_actual=np.fromfile(q_run/(case+'.0.output.f32'),dtype='<f4').reshape(104,1024)
                q_expected=np.fromfile(reference/(case+'.v29.cpu.f32'),dtype='<f4').reshape(104,1024)
                delta=q_actual.astype(np.float64)-q_expected
                layouts[case]={'error_rms':float(np.sqrt(np.mean(delta**2))),
                    'row_centered_error_rms':float(np.sqrt(np.mean((delta-delta.mean(axis=0,keepdims=True))**2))),
                    'npu_vs_bias_only':metric(q_actual,np.tile(bias,(104,1))),
                    'npu_vs_identity_input':metric(q_actual,x)}
        write(target/'diagnostic.json',contract); summary.append({'probe':label,'model':str(path),'cpu_equivalence':contract['cpu_equivalence']})
        del session
    write(directory/'q-layout-analysis.json',layouts)
    return {'status':'passed_cpu_preparation','probes':summary,'q_error_structure':layouts}


def prepare_alignment(export_dir, directory, study):
    """Change only the Gemm row count in an identity positive control."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from check_asr_encoder_npu import metric
    runs=study_runs(study)
    source_run,manifest=[(p,m) for p,m in runs if m.get('diagnostic_contract',{}).get('probe')=='identity-gemm'][-1]
    contract=manifest['diagnostic_contract']
    model=onnx.load(manifest['model'])
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value=128
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_value=128
    target=directory/'identity-gemm-128'; target.mkdir()
    path=target/'model.onnx'; onnx.save_model(model,path); onnx.checker.check_model(str(path),full_check=True)
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    new={'study':study,'probe':'identity-gemm-128','model_sha256':sha(path),'input_shape':[128,1024],
         'output_shape':[128,1024],'scope':'row-alignment control only; zero-padding is not an attention adaptation',
         'source_model_sha256':manifest['model_sha256'],'cpu_equivalence':[],'cases':[]}
    structure={}
    for case in contract['cases']:
        x=np.fromfile(case['input'],dtype='<f4').reshape(104,1024)
        padded=np.pad(x,((0,24),(0,0)))
        input_path=target/(case['name']+'.input.f32'); padded.astype('<f4').tofile(input_path)
        expected=target/(case['name']+'.reference.f32'); padded.astype('<f4').tofile(expected)
        values=metric(session.run(None,{session.get_inputs()[0].name:padded})[0],padded)
        assert values['max_abs']==0 and values['mean_abs']==0 and values['relative_l2']==0
        new['cpu_equivalence'].append(dict(input=case['name'],**values))
        new['cases'].append({'name':case['name'],'input':str(input_path),'input_sha256':sha(input_path),
                             'expected':str(expected),'expected_sha256':sha(expected)})
        actual=np.fromfile(source_run/(case['name']+'.0.output.f32'),dtype='<f4').reshape(104,1024)
        zero_rows=np.flatnonzero(np.all(actual==0,axis=1)).tolist()
        zero_columns=np.flatnonzero(np.all(actual==0,axis=0)).tolist()
        structure[case['name']]={'zero_fraction':float(np.mean(actual==0)),'zero_rows':zero_rows,
                                 'zero_columns':zero_columns,'vs_bf16_input':metric(actual,bf16_rne(x))}
    write(target/'diagnostic.json',new)
    write(directory/'identity-104-output-structure.json',{'source_run':str(source_run),'structure':structure})
    return {'status':'passed_cpu_preparation','model':str(path),'output_structure_104':structure}


def prepare_portable(export_dir, directory, study):
    """No SFT values: X @ I on exactly BF16-representable integer/64 inputs."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as TP, numpy_helper as nh
    from check_asr_encoder_npu import metric
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    summary=[]
    for width in (1024,128):
        label='portable-identity-'+str(width); target=directory/label; target.mkdir()
        node=h.make_node('Gemm',['x','identity','zero_bias'],['y'],name='portable_identity',transB=1)
        tensors=[nh.from_array(np.eye(width,dtype=np.float32),'identity'),nh.from_array(np.zeros(width,dtype=np.float32),'zero_bias')]
        graph=h.make_graph([node],'portable_identity',[h.make_tensor_value_info('x',TP.FLOAT,[128,width])],
                           [h.make_tensor_value_info('y',TP.FLOAT,[128,width])],tensors)
        proto=h.make_model(graph,producer_name='M3 portable BF16 identity control',opset_imports=[h.make_opsetid('',17)]); proto.ir_version=9
        path=target/'model.onnx'; onnx.save_model(proto,path); onnx.checker.check_model(str(path),full_check=True)
        session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        contract={'study':study,'probe':label,'model_sha256':sha(path),'input_shape':[128,width],'output_shape':[128,width],
                  'scope':'portable synthetic identity; no SFT values, audio or transcript',
                  'contains_sft_values':False,'input_bf16_exact':True,'cpu_equivalence':[],'cases':[]}
        row=np.arange(128,dtype=np.int32)[:,None]; column=np.arange(width,dtype=np.int32)[None,:]
        pattern=(((row*17+column*7)%127)-63).astype(np.float32)/64
        for name,x in [('zero',np.zeros((128,width),dtype=np.float32)),('pattern',pattern)]:
            assert np.array_equal(x,bf16_rne(x))
            input_path=target/(name+'.input.f32'); x.astype('<f4').tofile(input_path)
            expected=target/(name+'.reference.f32'); x.astype('<f4').tofile(expected)
            values=metric(session.run(None,{'x':x})[0],x)
            assert all(value==0 for value in values.values())
            contract['cpu_equivalence'].append(dict(input=name,**values))
            contract['cases'].append({'name':name,'input':str(input_path),'input_sha256':sha(input_path),
                                      'expected':str(expected),'expected_sha256':sha(expected)})
        write(target/'diagnostic.json',contract); summary.append({'probe':label,'model':str(path),'bytes':path.stat().st_size})
        del session
    return {'status':'passed_cpu_preparation','probes':summary}
