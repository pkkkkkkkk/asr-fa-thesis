"""Read-only integrity audit for single-graph Encoder compilation/execution."""
import argparse
import json
from pathlib import Path

from project_config import ROOT
from run_encoder_real_profile import durable,sha

def read(path):
    return json.loads(path.read_text())

def audit(directory):
    import numpy as np
    import onnx
    result=read(directory/'result.json')
    assert result['status'] in ('completed','failed'), 'Experiment still running'
    plan=read(directory/'prepared.json')
    assert sha(directory/'model.onnx')==plan['model_sha256']
    assert sha(directory/'weights.f32')==plan['weights_sha256']
    for name,digest in plan['source_models'].items():
        assert sha(Path(name))==digest
    checks=read(directory/'cpu-check.json')
    assert len(checks['vs_M2'])==2
    for value in checks['vs_M2'].values():
        assert all(value[k]<=limit for k,limit in checks['gate'].items())
    model=onnx.load(directory/'model.onnx',load_external_data=False)
    assert len(model.graph.input)==len(model.graph.output)==1
    assert len(model.graph.node)==plan['nodes']
    assert [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]==[1,128,800]
    assert [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]==[104,2048]
    for case in plan['cases']:
        for key in ('input','expected'):
            assert sha(directory/(case['name']+'.'+key+'.f32'))==case[key+'_sha256']
    resource=read(directory/'npu/resources.json')
    assert not resource.get('remaining_processes') and resource['status'] in ('finished','stopped')
    npu=read(directory/'npu.json')
    report={'status':'passed_saved_evidence_audit','run':str(directory.relative_to(ROOT)),
       'experiment_date':'2026-12-11','additional_model_inference':False,'input_shape':plan['input_shape'],
       'output_shape':plan['output_shape'],'graph_nodes':plan['nodes'],'external_bytes':plan['external_bytes'],
       'model_sha256':plan['model_sha256'],'weights_sha256':plan['weights_sha256'],
       'cpu_vs_M2':checks['vs_M2'],'launch':read(directory/'launch.json'),
       'child_exit':resource['exit_code'],'elapsed_s':resource['elapsed_s'],
       'peak_sampled_tree_rss_bytes':resource['peak_sampled_bytes'],
       'minimum_host_available_bytes':resource['min_host_available_bytes'],
       'compiled':npu.get('compiled',False),'executed':npu.get('executed',False),
       'numerical_acceptance':'pending'}
    if resource['exit_code']:
        log=(directory/'npu/child.log').read_text(errors='replace')
        stop=resource.get('stop_reason','')
        if 'RSS stop threshold' in stop:
            classification='stopped_at_rss_budget'
        elif 'TimeoutError' in stop:
            classification='compile_timeout'
        elif 'DataFormat.cpp:1167' in log:
            classification='layout_assertion'
        elif '77-23363' in log:
            classification='aie_resource_mapping'
        else:
            classification='failed_inspect_saved_log'
        report.update(classification=classification,stop_reason=stop,npu_status=npu['status'])
    else:
        assert npu['compiled'] and npu['executed']
        assert npu['xrt_completed']==npu['xrt_submitted']>=6
        events=read(next(directory.glob('profile_*.json')))
        providers=sorted({e.get('args',{}).get('provider') for e in events if e.get('args',{}).get('provider')})
        assert providers==npu['kernel_providers'] and 'VitisAIExecutionProvider' in providers
        results={}
        for case in plan['cases']:
            name=case['name']
            expected=np.fromfile(directory/(name+'.expected.f32'),'<f4').reshape(104,2048).astype(np.float64)
            values=[]
            hashes=[]
            for i,stored in enumerate(npu['cases'][name]['runs']):
                path=directory/(name+f'.{i}.output.f32')
                assert sha(path)==stored['output_sha256']
                output=np.fromfile(path,'<f4').reshape(104,2048).astype(np.float64)
                assert np.isfinite(output).all()
                delta=output-expected
                metric={'max_abs':float(np.abs(delta).max()),'mean_abs':float(np.abs(delta).mean()),
                        'relative_l2':float(np.linalg.norm(delta)/np.linalg.norm(expected))}
                assert all(abs(metric[k]-stored['vs_M2'][k])<1e-10 for k in metric)
                values.append(metric);hashes.append(sha(path))
            assert len(values)==3 and len(set(hashes))==1
            results[name]=values[0]
        report.update(classification='single_session_all_npu_executed' if npu['all_npu'] else 'single_session_cpu_fallback',
           cases=results,assignment=npu['assignment'],kernel_providers=providers,xrt_completed=npu['xrt_completed'])
    durable(directory/'audit.json',report)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.directory.expanduser().resolve())))
