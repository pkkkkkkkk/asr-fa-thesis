"""Audit packaged Encoder contexts, native payloads and saved execution evidence."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from project_config import ROOT,load_config,asset
from run_encoder_real_profile import durable,sha

def read(path):
    return json.loads(Path(path).read_text())

def metric(actual,expected):
    import numpy as np
    a=actual.astype(np.float64);b=expected.astype(np.float64);d=a-b
    return {'max_abs':float(np.abs(d).max()),'mean_abs':float(np.abs(d).mean()),
            'relative_l2':float(np.linalg.norm(d)/max(np.linalg.norm(b),1e-30))}

def audit(directory,target):
    import numpy as np
    import onnx
    result=read(directory/'result.json');e=read(directory/'evidence.json')
    assert result['child_exit']==0 and not result['remaining']
    assert result['production_model_processes_unchanged']
    assert e['status']=='completed_single_onnx_single_session'
    assert sha(directory/'encoder.onnx')==e['model_sha256']
    assert sha(directory/'encoder_contexts.bin')==e['context_sha256']
    launch=read(directory/'launch.json')
    assert sha(directory/'runner.py')==launch['runner_sha256']
    source=Path(launch['source'])
    frames=launch.get('frames',800);blocks=frames//100;tokens=blocks*13
    assert frames in (400,500,700,800)
    plan=read(source/'prepared.json')
    model=onnx.load(directory/'encoder.onnx');onnx.checker.check_model(model)
    assert len(model.graph.input)==len(model.graph.output)==1
    shape=lambda v:[d.dim_value for d in v.type.tensor_type.shape.dim]
    assert shape(model.graph.input[0])==[1,128,frames] and shape(model.graph.output[0])==[tokens,2048]
    nodes=list(model.graph.node);ep=[n for n in nodes if n.op_type=='EPContext']
    assert len(nodes)==2*blocks+26 and len(ep)==blocks+25
    assert [n.op_type for n in nodes if n.op_type!='EPContext']==['Slice']*blocks+['Concat']
    attrs=[{a.name:onnx.helper.get_attribute_value(a) for a in n.attribute} for n in ep]
    assert sum(v['main_context'] for v in attrs)==1
    assert [v['index'] for v in attrs]==list(range(blocks+25))
    assert all(v['ep_cache_context']==b'encoder_contexts.bin' for v in attrs)
    with tarfile.open(directory/'encoder_contexts.bin') as archive:
        assert sorted(archive.getnames())==['compiled.rai','context.json']
        package=json.load(archive.extractfile('context.json'))
        stream=archive.extractfile('compiled.rai');digest=hashlib.sha256()
        for block in iter(lambda:stream.read(1024**2),b''):digest.update(block)
        rai_sha=digest.hexdigest()
    assert rai_sha==sha(directory/'compiled/compiled.rai')
    definitions=package['metaDef']
    assert len(definitions)==blocks+25
    native_names=[d['vaimlParam']['subgraphName'] for d in definitions]
    names=['frontend',*[f'block{i:02d}' for i in range(24)],'projection']
    assert native_names==['frontend']*blocks+names[1:]
    for node,definition in zip(ep,definitions):
        assert list(node.input)==definition['inputs'] and list(node.output)==definition['outputs']
        assert definition['device']=='VAIML'
    # Extract both the composed RAI and each original RAI afresh. Only the
    # native partition's modelname may change; every execution payload must match.
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    combined=target/'combined';combined.mkdir()
    subprocess.run([str(tool),'-m',str(combined),'-c',str(directory/'compiled/compiled.rai'),'-d','1'],check=True)
    info=read(combined/'flexml_info.json')
    assert info['num_subgraphs']==26 and {v['name'] for v in info['subgraphs']}==set(names)
    payload_files=0;sources={}
    for name in names:
        original=source/'frontend' if name=='frontend' else source/name/'run'
        provenance=read(directory/'parts'/name/'source.json')
        assert Path(provenance['source'])==original
        assert sha(original/'model.onnx')==provenance['model_sha256']
        assert sha(original/'compiled/compiled.rai')==provenance['rai_sha256']
        original_evidence=read(original/'evidence.json')
        assert original_evidence['all_npu'] and not original_evidence['assignment'].get('CPU',0)
        fresh=target/('source-'+name);fresh.mkdir()
        subprocess.run([str(tool),'-m',str(fresh),'-c',str(original/'compiled/compiled.rai'),'-d','1'],check=True)
        old=fresh/'vaiml_par_0';new=combined/name
        files={p.relative_to(old) for p in old.rglob('*') if p.is_file()}
        assert files=={p.relative_to(new) for p in new.rglob('*') if p.is_file()}
        for relative in files:
            if relative==Path('partition-info.json'):
                old_info=read(old/relative);new_info=read(new/relative)
                assert new_info.pop('modelname')==name
                old_info.pop('modelname');assert old_info==new_info
            else:
                assert sha(old/relative)==sha(new/relative),(name,str(relative))
                payload_files+=1
        sources[name]=provenance
    events=read(next(directory.glob('profile_*.json')))
    kernels=[v for v in events if v.get('args',{}).get('provider')]
    npu=[v for v in kernels if v['args']['provider']=='VitisAIExecutionProvider']
    cpu=[v for v in kernels if v['args']['provider']=='CPUExecutionProvider']
    expected_events=(blocks+25)*6
    assert len(kernels)==len(npu)+len(cpu) and len(npu)==expected_events
    assert {v['args']['op_name'] for v in cpu} in ({'Split','Concat'},{'Slice','Concat'})
    assert len(cpu) in (12,6*(blocks+1))
    assert sorted({v['name'] for v in cpu})==e['cpu_ops']
    npu_names={v['name'] for v in npu}
    assert len(npu_names)==blocks+25 and all(sum(v['name']==name for v in npu)==6 for name in npu_names)
    trace=(directory/'contexts-after-combined.txt').read_text()
    counters=[tuple(map(int,m.groups())) for m in re.finditer(
        r'\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
    assert counters and all(a==b for a,b in counters) and sum(b for a,b in counters)>=expected_events
    m2=read(ROOT/'results/encoder-export/run-20261204T050328Z-ca71b5a4/manifest.json')
    native=Path(m2['m1_reference'])/'native'
    cases={}
    for label in ('zero','random'):
        input_source=Path(plan['inputs'][label]) if 'inputs' in plan else native/(label+'.input.f32')
        assert sha(directory/(label+'.input.f32'))==sha(input_source)==e['cases'][label]['input_sha256']
        prior=np.fromfile(source/'projection/run'/(label+'_chain.output.f32'),'<f4').reshape(tokens,2048)
        reference=np.fromfile(source/'reference'/(label+'.embedding.f32'),'<f4').reshape(tokens,2048)
        hashes=[];values=[]
        for i,saved in enumerate(e['cases'][label]['runs']):
            path=directory/(label+f'.{i}.output.f32')
            assert sha(path)==saved['output_sha256']
            output=np.fromfile(path,'<f4').reshape(tokens,2048)
            assert np.isfinite(output).all() and np.array_equal(output,prior)
            calculated=metric(output,reference)
            assert all(abs(calculated[k]-saved['vs_M2'][k])<1e-10 for k in calculated)
            hashes.append(sha(path));values.append(calculated)
        assert len(hashes)==3 and len(set(hashes))==1
        cases[label]={'vs_M2':values[0],'same_as_segmented_npu':True,'repeats':3,'output_sha256':hashes[0]}
    resources=read(directory/'resources.json')
    assert resources['exit_code']==0 and not resources['remaining_processes']
    report={'status':'passed_saved_evidence_audit','additional_device_inference':False,
        'date':'2026-12-11','run':str(directory.relative_to(ROOT)),'audit_run':str(target.relative_to(ROOT)),
        'input_shape':[1,128,frames],'output_shape':[tokens,2048],
        'execution':'one ONNX model and one ORT session with precompiled NPU contexts',
        'joint_standard_operator_compilation':False,'original_batch8_frontend_compiled':False,
        'raw_graph_nodes':len(nodes),'npu_context_nodes':len(ep),'native_subgraphs':26,
        'verified_native_payload_files':payload_files,'native_payloads_match_originals':True,
        'model_sha256':e['model_sha256'],'context_sha256':e['context_sha256'],'rai_sha256':rai_sha,
        'npu_kernel_events':len(npu),'cpu_kernel_events':len(cpu),'cpu_op_types':sorted({v['args']['op_name'] for v in cpu}),
        'cpu_layout_only':True,'model_arithmetic_cpu_fallback':False,
        'xrt_submitted':sum(a for a,b in counters),'xrt_completed':sum(b for a,b in counters),
        'full_encoder_calls':6,'cases':cases,'sources':sources,'launch':launch,
        'peak_sampled_tree_rss_bytes':resources['peak_sampled_bytes'],
        'minimum_host_available_bytes':resources['min_host_available_bytes'],'elapsed_s':resources['elapsed_s'],
        'numerical_acceptance':'pending','recognition_quality_evaluated':False,'real_audio_tested':False,
        'timing_scope':'feasibility calls only; no warmed latency or speedup claim'}
    durable(target/'audit.json',report)

if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
