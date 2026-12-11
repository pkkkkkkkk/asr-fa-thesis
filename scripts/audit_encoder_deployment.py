"""Verify frontend and sequential Encoder evidence without device inference."""
import json
from pathlib import Path
import sys

from project_config import ROOT
from run_encoder_real_profile import durable,sha

def read(path):
    return json.loads(Path(path).read_text())

def audit_run(folder):
    import numpy as np
    e=read(folder/'evidence.json')
    assert e['status']=='measured' and e['all_npu']
    assert sha(folder/'model.onnx')==e['graph_sha256']
    contract=e['contract']
    assert e['xrt_completed']==e['xrt_submitted']>=3*len(e['cases'])
    profile=next(folder.glob('profile_*.json'))
    providers={v.get('args',{}).get('provider') for v in read(profile) if v.get('args',{}).get('provider')}
    assert providers=={'VitisAIExecutionProvider'} and not e['assignment'].get('CPU',0)
    for c in contract['cases']:
        for key in ('input','expected'):
            assert sha(Path(c[key]))==c[key+'_sha256']
    cases={}
    for name,c in e['cases'].items():
        for key in ('input','expected','output'):
            assert sha(folder/(name+'.'+key+'.f32'))==c[key+'_sha256']
        expected=np.fromfile(folder/(name+'.expected.f32'),'<f4').reshape(contract['output_shape']).astype(np.float64)
        actual=np.fromfile(folder/(name+'.output.f32'),'<f4').reshape(expected.shape).astype(np.float64)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        delta=actual-expected
        values={'max_abs':float(np.abs(delta).max()),'mean_abs':float(np.abs(delta).mean()),
                'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(expected),1e-30))}
        assert all(abs(values[k]-c['vs_fp32'][k])<1e-10 for k in values)
        assert c['stable_runs']==3
        cases[name]=values
    resource=read(folder/'resources.json')
    assert resource['exit_code']==0 and not resource['remaining_processes']
    return {'directory':str(folder.relative_to(ROOT)),'model_sha256':e['graph_sha256'],
      'assignment':e['assignment'],'xrt_completed':e['xrt_completed'],'cases':cases,
      'peak_sampled_tree_rss_bytes':resource['peak_sampled_bytes'],
      'minimum_host_available_bytes':resource['min_host_available_bytes']}

def main(directory,destination):
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    state=read(directory/'result.json')
    assert state['status']=='completed_full_encoder_execution'
    assert state['completed_stages']==['frontend',*[f'block{i:02d}' for i in range(24)],'projection']
    rows=[audit_run(directory/'frontend')]
    for name in state['completed_stages'][1:]:
        rows.append(audit_run(directory/name/'run'))
    for label in ('zero','random'):
        pieces=[np.fromfile(directory/'frontend'/(label+f'_block{i}.output.f32'),'<f4').reshape(13,1024)
                for i in range(8)]
        first_input=np.fromfile(directory/'block00/run'/(label+'_chain.input.f32'),'<f4').reshape(104,1024)
        assert np.array_equal(np.concatenate(pieces),first_input)
        for previous,current in zip(state['completed_stages'][1:-1],state['completed_stages'][2:]):
            assert sha(directory/previous/'run'/(label+'_chain.output.f32'))==sha(
                directory/current/'run'/(label+'_chain.input.f32'))
    mapping={t['name']:t['fp32_bytes_sha256'] for t in read(ROOT/'results/encoder-export/run-20261204T050328Z-ca71b5a4/export.json')['mapping']}
    verified_parameters=0
    for name in state['completed_stages'][1:]:
        model=onnx.load(directory/'models'/name/'model.onnx')
        for p in model.graph.initializer:
            if p.name in mapping:
                import hashlib
                assert hashlib.sha256(nh.to_array(p).tobytes()).hexdigest()==mapping[p.name]
                verified_parameters+=1
    totals={}
    chain=read(directory/'chain.json')
    for label,path in chain.items():
        x=np.fromfile(path,'<f4').reshape(104,2048).astype(np.float64)
        r=np.fromfile(directory/'reference'/(label+'.embedding.f32'),'<f4').reshape(104,2048).astype(np.float64)
        d=x-r
        values={'max_abs':float(np.abs(d).max()),'mean_abs':float(np.abs(d).mean()),
                'relative_l2':float(np.linalg.norm(d)/np.linalg.norm(r))}
        assert np.isfinite(x).all() and all(abs(values[k]-state['final_metrics'][label][k])<1e-10 for k in values)
        totals[label]=dict(values,shape=[104,2048],output_sha256=sha(Path(path)))
    frontend=[]
    for folder in sorted((ROOT/'results/frontend-npu').iterdir()):
        if not (folder/'result.json').exists():
            continue
        result=read(folder/'result.json')
        resources=read(folder/'resources.json')
        code=result.get('child_exit',resources.get('exit_code'))
        assert result.get('production_unchanged') and not resources.get('remaining_processes')
        if code==0:
            frontend.append(audit_run(folder))
        else:
            log=(folder/'child.log').read_text(errors='replace')
            if 'DataFormat.cpp:1167' in log:
                classification='layout_assertion'
            elif '77-23363' in log:
                classification='resource_mapping'
            elif 'qds_device::wait()' in log and 'UNKNOWN ERROR' in log:
                assert code==-6 and not list(folder.glob('*.output.f32'))
                evidence=read(folder/'evidence.json')
                assert evidence['assignment'].get('VAIML',0)>0
                classification='compiled_first_run_device_error_no_valid_output'
            else:
                assert code==-15 and 'TimeoutError' in resources.get('stop_reason','')
                classification='compile_timeout'
            frontend.append({'directory':str(folder.relative_to(ROOT)),'child_exit':code,
                             'controller_child_exit_missing':'child_exit' not in result,
                             'classification':classification,'elapsed_s':resources['elapsed_s']})
    report={'status':'passed_saved_evidence_audit','additional_device_inference':False,
        'experiment_date':'2026-12-11','deployment_directory':str(directory.relative_to(ROOT)),
        'execution':'all model arithmetic on NPU across sequential ONNX sessions',
        'attention_window_tokens':104,'frontend_blocks_per_window':8,'transformer_blocks':24,
        'stages':rows,'frontend_experiments':frontend,'end_to_end_metrics':totals,
        'verified_original_parameter_tensors':verified_parameters,
        'npu_output_to_next_input_chain_verified':True,
        'xrt_completed_calls':sum(r['xrt_completed'] for r in rows),
        'numerical_acceptance':'pending','recognition_quality_evaluated':False,
        'timing_scope':'feasibility with compilation and CPU reference generation; no deployment latency claim',
        'repetitions':'First outputs saved; three-run equality asserted during execution',
        'remaining':'Original batch-eight single graph format assertion; integrated quality and full call costs'}
    durable(destination/'audit.json',report)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
