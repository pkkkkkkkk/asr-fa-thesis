#!/usr/bin/env python3
"""No-session checks of optcall source syntax, frozen counts and cached ONNX port maps."""
import ast
import json
from pathlib import Path
import sys
import tarfile
from project_config import ROOT
from run_encoder_real_mel import ENCODERS
from run_encoder_optcall import manifest
from pack_encoder_optcall import archive_package
from audit_encoder_optcall import bootstrap6

def check(candidate=None):
    import onnx
    files=['run_encoder_optcall.py','pack_encoder_optcall.py','audit_encoder_optcall.py','check_encoder_optcall.py']
    for name in files:ast.parse((ROOT/'scripts'/name).read_text(),filename=name)
    p=json.loads((ROOT/'experiments/encoder-optcall/plan.json').read_text());b=p['budget']
    assert b['functional_profile_xrt']==6*(33+29+30+32)+379==1123
    assert b['total_xrt']==1123+4*(4*(33+29+30+32)+379)==4623
    assert b['total_full_encoder_windows']==36+4*28==148
    fake=[{'id':f'synth-{f}-{label}','cohort':'synthetic','windows':[{'key':f'S{f}-{label}','frames':f}]} for f in (800,400,500,700) for label in ('zero','random')]
    fake += [{'id':f'case{i}','cohort':'real','windows':[{'key':f'{i}a','frames':800},{'key':f'{i}b','frames':[400,400,400,500,700,700][i]}]} for i in range(6)]
    for group in ('functional','r1-baseline','r1-candidate','r2-candidate','r2-baseline'):
        m=manifest(fake,group);expected=36 if group=='functional' else 28
        assert len(m['requests'])==expected and len({x['request_id'] for x in m['requests']})==expected
        for f in (800,400,500,700):
            seq=[r['worker_seq'] for r in m['requests'] if r['frames']==f];assert seq==list(range(len(seq)))
    assert bootstrap6([0.0]*6)['upper_ms']==0 and bootstrap6([1.0]*6)['lower_ms']==1
    for f,source in ENCODERS.items():
        model=onnx.load(source/'encoder.onnx',load_external_data=False);nodes=[n for n in model.graph.node if n.op_type=='EPContext']
        assert len(nodes)==f//100+25
        with tarfile.open(source/'encoder_contexts.bin') as t:package=json.load(t.extractfile('context.json'))
        assert len(package['metaDef'])==len(nodes)
        for n in nodes:
            index=next(a.i for a in n.attribute if a.name=='index');meta=package['metaDef'][index]
            assert list(n.input)==meta['inputs'] and list(n.output)==meta['outputs']
        assert (source/'zero.input.f32').exists() and (source/'random.input.f32').exists()
    if candidate is not None:
        proto,archive,package=archive_package(candidate/'portable/context.onnx');v=package['metaDef'][0]['vaimlParam']
        assert v['inputNames']==['mel'] and v['outputNames']==['positioned']
        assert v['inputShapes']==[{'shapes':['1','128','100']}] and v['outputShapes']==[{'shapes':['13','1024']}]
    print(json.dumps({'status':'passed_no_session_optcall_checks','model_or_device_inference_calls':0,'cached_shape_graphs_checked':4,'full_window_budget':148,'xrt_budget':4623}))
if __name__=='__main__':check(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None)
