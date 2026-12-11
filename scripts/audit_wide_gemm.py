"""Audit saved wide-Gemm experiments with independent metric calculations."""
import json
from pathlib import Path

from project_config import ROOT
from run_encoder_real_profile import durable, sha
from wide_gemm_probe import BASE, load_source


def audit(destination):
    import numpy as np
    import onnx
    import onnxruntime as ort

    rows = []
    regenerated_cpu_references = 0
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    for directory in sorted(BASE.iterdir()):
        if directory == destination or directory.name.endswith('-audit-original'):
            continue
        result_path = directory/'result.json'
        if not result_path.exists():
            raise RuntimeError('Unfinished experiment '+str(directory))
        result = json.loads(result_path.read_text())
        assert result['production_unchanged'] and not result.get('remaining')
        row = {'run':directory.name,'child_exit':result['child_exit'],
               'runner_sha256':sha(directory/'runner.py')}
        evidence_path = directory/'evidence.json'
        if not evidence_path.exists():
            log = (directory/'child.log').read_text()
            assert result['child_exit']==1 and "KeyError: 'w'" in log
            row['classification']='preparation_tool_error_before_npu'
            rows.append(row)
            continue
        evidence = json.loads(evidence_path.read_text())
        if result['child_exit']!=0:
            log = (directory/'child.log').read_text()
            if (evidence['source']=='attention-control' and evidence['variant']=='tile1024x512-heads3d'
                and result['child_exit']==-6 and 'Split' in log and 'external' in log.lower()):
                assert not list(directory.glob('*.output.f32'))
                assert all('output_sha256' not in c for c in evidence.get('cases',{}).values())
                resources=json.loads((directory/'resources.json').read_text())
                assert not resources.get('remaining_processes')
                row.update(classification='split_external_shape_tool_error_before_execution',
                           source=evidence['source'],variant=evidence['variant'])
                rows.append(row)
                continue
            assert evidence['source']=='block' and evidence['variant']=='original'
            assert 'assert np.array_equal(actual,first)' in log
            output_path = directory/'zero.output.f32'
            assert sha(output_path)==evidence['cases']['zero']['output_sha256']
            output = np.fromfile(output_path,'<f4').astype(np.float64)
            expected = np.fromfile(directory/'zero.expected.f32','<f4').astype(np.float64)
            assert output.shape==expected.shape and np.isfinite(output).all()
            delta = output-expected
            values = {'max_abs':float(np.abs(delta).max()),'mean_abs':float(np.abs(delta).mean()),
                      'relative_l2':float(np.linalg.norm(delta)/np.linalg.norm(expected))}
            assert all(abs(values[k]-evidence['cases']['zero']['vs_fp32'][k])<1e-11 for k in values)
            events = json.loads(next(directory.glob('profile_*.json')).read_text())
            returned_kernels = sum(e.get('args',{}).get('provider')=='VitisAIExecutionProvider' for e in events)
            assert returned_kernels==2
            row.update(classification='original_block_repeat_consistency_failed',
                first_output_vs_fp32=values,returned_npu_kernel_events=returned_kernels,
                hardware_counters_saved=False)
            rows.append(row)
            continue
        assert result['child_exit']==0 and evidence['status']=='measured'
        assert sha(directory/'model.onnx')==evidence['graph_sha256']
        model = onnx.load(directory/'model.onnx')
        shape = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
        input_shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
        source, variant = evidence['source'], evidence['variant']
        original = None
        contract = evidence.get('contract')
        if contract is None:
            original, contract = load_source(source,destination)
        for case in contract['cases']:
            for key in ('input','expected'):
                assert sha(Path(case[key]))==case[key+'_sha256']
        row.update(source=source,variant=variant,cases={},assignment=evidence['assignment'])
        profiles = list(directory.glob('profile_*.json'))
        assert len(profiles)==1
        events = json.loads(profiles[0].read_text())
        providers = sorted({e['args']['provider'] for e in events if e.get('args',{}).get('provider')})
        assert providers==evidence['kernel_providers'] and 'VitisAIExecutionProvider' in providers
        assert evidence['xrt_submitted']==evidence['xrt_completed']==9
        row.update(kernel_providers=providers,xrt_completed=evidence['xrt_completed'])
        row['all_npu_kernels'] = providers==['VitisAIExecutionProvider'] and evidence['assignment'].get('CPU',0)==0
        assert row['all_npu_kernels']==evidence['all_npu']
        for name, measured in evidence['cases'].items():
            copied_ref = directory/(name+'.expected.f32')
            if copied_ref.exists():
                ref = np.fromfile(copied_ref,'<f4').reshape(shape)
                assert sha(copied_ref)==measured['expected_sha256']
                assert sha(directory/(name+'.input.f32'))==measured['input_sha256']
            elif name!='independent':
                case = next(c for c in contract['cases'] if c['name']==name)
                ref = np.fromfile(case['expected'],'<f4').reshape(shape)
            else:
                if original is None:
                    original,_ = load_source(source,destination)
                x = np.random.default_rng(72115).integers(-63,64,size=input_shape).astype(np.float32)/64
                if len(original.graph.node)==1 and original.graph.node[0].op_type=='Gemm':
                    from onnx import numpy_helper
                    node = original.graph.node[0]
                    parameters = {t.name:numpy_helper.to_array(t) for t in original.graph.initializer}
                    weights = parameters[node.input[1]]
                    bias = parameters[node.input[2]] if len(node.input)==3 else 0
                    ref = x if source=='identity' else x @ weights.T + bias
                else:
                    session = ort.InferenceSession(original.SerializeToString(),options,providers=['CPUExecutionProvider'])
                    ref = session.run(None,{original.graph.input[0].name:x})[0]
                    del session
                regenerated_cpu_references += 1
            output_path = directory/(name+'.output.f32')
            if 'output_sha256' in measured:
                assert sha(output_path)==measured['output_sha256']
            output = np.fromfile(output_path,'<f4').reshape(shape)
            assert np.isfinite(output).all() and np.isfinite(ref).all()
            delta = output.astype(np.float64)-ref.astype(np.float64)
            norm = np.linalg.norm(ref.astype(np.float64))
            values = {'max_abs':float(np.abs(delta).max()),'mean_abs':float(np.abs(delta).mean()),
                      'relative_l2':float(np.linalg.norm(delta)/max(norm,1e-30))}
            assert all(abs(values[k]-measured['vs_fp32'][k])<1e-11 for k in values)
            assert measured['stable_runs']==3
            zero_columns = np.flatnonzero(np.all(output==0,axis=tuple(range(output.ndim-1)))).tolist()
            active_reference_columns = np.any(ref!=0,axis=tuple(range(ref.ndim-1)))
            lost_columns = np.all(output==0,axis=tuple(range(output.ndim-1))) & active_reference_columns
            row['cases'][name] = dict(values,exact=bool(np.array_equal(output,ref)),
                all_zero_columns=zero_columns,output_sha256=sha(output_path),
                missing_nonzero_columns_count=int(lost_columns.sum()),
                expected_sha256=sha(copied_ref) if copied_ref.exists() else None)
            if output.ndim==3:
                row['cases'][name]['all_zero_heads'] = np.flatnonzero(np.all(output==0,axis=(1,2))).tolist()
        row['classification']='measured_pending_numerical_acceptance'
        if any(c['missing_nonzero_columns_count'] for c in row['cases'].values()):
            row['classification']='reproduces_missing_output_columns'
        if source in ('identity','sum-control','attention-control'):
            exact = all(c['exact'] for c in row['cases'].values())
            if variant=='original':
                assert not exact
                row['classification']='exact_control_reproduces_data_loss'
            else:
                assert exact and row['all_npu_kernels']
                row['classification']='exact_control_passed'
        resources = json.loads((directory/'resources.json').read_text())
        assert resources['exit_code']==0 and not resources.get('remaining_processes')
        row['sampled_peak_tree_rss_bytes'] = resources['peak_sampled_bytes']
        row['min_host_available_bytes'] = resources['min_host_available_bytes']
        rows.append(row)
    summary = {'status':'passed_saved_evidence_audit','additional_npu_inference':False,
        'date':'2026-12-11','experiments':rows,
        'regenerated_cpu_references':regenerated_cpu_references,
        'measured_experiments':sum('cases' in r for r in rows),
        'npu_calls':sum(r.get('xrt_completed',r.get('returned_npu_kernel_events',0)) for r in rows),
        'scope':'Synthetic inputs, same-source first-layer weights, static 104-token block and exact controls',
        'repetition_evidence':'First output saved; three-run equality asserted during execution and recorded by worker',
        'decision':'Gemm tiles K<=1024 and N<=512 plus individual 2D attention heads remove demonstrated missing-data patterns',
        'numerical_acceptance':'Learned-weight candidates pending; original M3 policy retained',
        'quality_evaluated':False,'whole_encoder_executed':False,
        'remaining':'Convolution mapping/layout, complete 24-layer export/execution, numerical acceptance and full costs'}
    durable(destination/'audit.json',summary)
    return summary
