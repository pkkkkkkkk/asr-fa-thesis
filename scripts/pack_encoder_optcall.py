#!/usr/bin/env python3
"""CPU-only frontend replacement in four existing single-session Encoder archives."""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import durable,sha
from run_encoder_real_mel import ENCODERS

BASE=ROOT/'results/encoder-optcall'

def read(p):return json.loads(Path(p).read_text())
def tree_hashes(p):return {x.relative_to(p).as_posix():sha(x) for x in sorted(p.rglob('*')) if x.is_file()}
def tool():return asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
def archive_package(model):
    import onnx
    proto=onnx.load(model,load_external_data=False)
    assert len(proto.graph.node)==1 and proto.graph.node[0].op_type=='EPContext'
    cache=next(a.s.decode() for a in proto.graph.node[0].attribute if a.name=='ep_cache_context')
    archive=model.parent/cache
    with tarfile.open(archive) as t:
        assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in t.getmembers())
        package=json.load(t.extractfile('context.json'))
        assert len(package['metaDef'])==1
        assert t.getmember('compiled.rai').isfile()
    return proto,archive,package

def prepare_candidate(candidate,portable,target,*,output_root=BASE):
    assert output_root.resolve().is_relative_to((ROOT/'results').resolve())
    assert target.resolve().is_relative_to(output_root.resolve()) and not target.exists();target.mkdir(parents=True)
    proto,archive,package=archive_package(portable)
    original=candidate/'model.onnx';e=read(candidate/'evidence.json')
    digest=sha(original);assert digest==e.get('graph_sha256',e.get('model_sha256'))
    assert e['all_npu'] and e['source_cache_unchanged'] and e['repeated_outputs_byte_stable']
    portable_evidence=read(portable.parent/'evidence.json')
    assert sha(portable)==portable_evidence['model_sha256'] and sha(archive)==portable_evidence['archive_sha256']
    assert package['metaDef'][0]['vaimlParam']['inputNames']==['mel']
    assert package['metaDef'][0]['vaimlParam']['outputNames']==['positioned']
    v=package['metaDef'][0]['vaimlParam']
    assert v['inputShapes']==[{'shapes':['1','128','100']}] and v['outputShapes']==[{'shapes':['13','1024']}]
    shutil.copyfile(candidate/'ep-config.json',target/'ep-config.json')
    rai=target/'candidate.rai'
    with tarfile.open(archive) as t,rai.open('wb') as f:shutil.copyfileobj(t.extractfile('compiled.rai'),f)
    assert sha(rai)==sha(candidate/'compiled/compiled.rai'),'Portable RAI differs from executed candidate'
    native=target/'native';native.mkdir()
    subprocess.run([str(tool()),'-m',str(native),'-c',str(rai),'-d','1'],check=True)
    info=read(native/'flexml_info.json');assert info['num_subgraphs']==1 and len(info['subgraphs'])==1 and info['subgraphs'][0]['num_subpartitions']==1
    name=info['subgraphs'][0]['name'];assert name==v['subgraphName'] and (native/name).is_dir()
    evidence={'status':'candidate_archive_extracted_without_inference','candidate':str(candidate),'portable_model':str(portable),
        'candidate_graph_sha256':digest,'candidate_evidence_sha256':sha(candidate/'evidence.json'),
        'portable_model_sha256':sha(portable),'portable_archive_sha256':sha(archive),'candidate_rai_sha256':sha(rai),
        'ep_config_sha256':sha(target/'ep-config.json'),'native_name':name,'native_file_hashes':tree_hashes(native/name),
        'contract':{'input':'mel','input_shape':[1,128,100],'output':'positioned','output_shape':[13,1024],'dtype':'float32'},
        'new_inference_calls':0}
    durable(target/'package.json',package);durable(target/'evidence.json',evidence)
    return evidence

def replace_shape(candidate_export,frames,target,*,output_root=BASE,source=None,group_size=1):
    import onnx
    assert output_root.resolve().is_relative_to((ROOT/'results').resolve())
    assert target.resolve().is_relative_to(output_root.resolve()) and not target.exists();target.mkdir(parents=True)
    source=source or ENCODERS[frames];old_e=read(source/'evidence.json')
    assert group_size in (1,4)
    prefix='block' if group_size==1 else 'group'
    body=[f'{prefix}{i:02d}' for i in range(0,24,group_size)]+['projection']
    assert sha(source/'encoder.onnx')==old_e['model_sha256'] and sha(source/'encoder_contexts.bin')==old_e['context_sha256']
    with tarfile.open(source/'encoder_contexts.bin') as t:package=json.load(t.extractfile('context.json'))
    blocks=frames//100;assert len(package['metaDef'])==blocks+len(body)
    assert [m['vaimlParam']['subgraphName'] for m in package['metaDef']]==['frontend']*blocks+body
    exp=read(candidate_export/'evidence.json');front_package=read(candidate_export/'package.json')
    front_meta=front_package['metaDef'][0];new_native=candidate_export/'native';front_name=exp['native_name']
    compiled=target/'compiled';compiled.mkdir();old_compiled=source/'compiled'
    source_payload={};kept_payload={}
    for name in body:
        source_payload[name]=tree_hashes(old_compiled/name)
        shutil.copytree(old_compiled/name,compiled/name)
        kept_payload[name]=tree_hashes(compiled/name);assert kept_payload[name]==source_payload[name]
    shutil.copytree(new_native/front_name,compiled/'frontend')
    partition=read(compiled/'frontend/partition-info.json');partition['modelname']='frontend';durable(compiled/'frontend/partition-info.json',partition)
    front_hash=tree_hashes(compiled/'frontend')
    assert {k:v for k,v in front_hash.items() if k!='partition-info.json'}=={k:v for k,v in exp['native_file_hashes'].items() if k!='partition-info.json'}
    shutil.copyfile(candidate_export/'ep-config.json',target/'ep-config.json')
    model=onnx.load(source/'encoder.onnx',load_external_data=False);changes=[]
    for node in model.graph.node:
        if node.op_type=='EPContext':
            index=next(a.i for a in node.attribute if a.name=='index')
            assert node.name==f'encoder_context_{index}'
            for a in node.attribute:
                if a.name=='log_dir':a.s=str(compiled).encode();changes.append({'node':node.name,'attribute':'log_dir'})
    onnx.save_model(model,target/'encoder.onnx');onnx.checker.check_model(str(target/'encoder.onnx'))
    baseline_map=[];new_map=[]
    for i,old in enumerate(package['metaDef']):
        baseline_map.append({k:old[k] for k in ('id','inputs','outputs')})
        new=copy.deepcopy(front_meta if i<blocks else old)
        new.update(id=old['id'],inputs=old['inputs'],outputs=old['outputs'])
        name='frontend' if i<blocks else body[i-blocks]
        new['vaimlParam'].update(vaimlModelPath=str(compiled/name),vaimlUnarchivePath=str(compiled),subgraphName=name)
        if i<blocks:new['vaimlParam']['configJson']=str(target/'ep-config.json')
        package['metaDef'][i]=new
        new_map.append({'index':i,'subgraph':name,**{k:new[k] for k in ('id','inputs','outputs')}})
    assert baseline_map==[{k:n[k] for k in ('id','inputs','outputs')} for n in new_map]
    package['config']['cacheDir']=str(target);package['config']['cacheKey']='compiled';package['cacheFiles']=['context.json','compiled.rai']
    for key in ('onnxPath','onnxMd5File','onnxMd5A','onnxMd5B'):
        if key in front_package['config']:package['config'][key]=front_package['config'][key]
    package['config']['sessionOptions'].update(cache_dir=str(target),cache_key='compiled',config_file=str(target/'ep-config.json'))
    shapes=read(old_compiled/'partition_io_shapes.json');new_shapes=read(new_native/'partition_io_shapes.json')
    assert set(shapes)==set(new_shapes)
    for group,values in shapes.items():assert front_name in new_shapes[group];values['frontend']=new_shapes[group][front_name]
    durable(compiled/'partition_io_shapes.json',shapes)
    info=read(old_compiled/'flexml_info.json');new_info=read(new_native/'flexml_info.json')
    def rename(value):
        if isinstance(value,str):return value.replace(front_name+'/','frontend/',1) if value.startswith(front_name+'/') else ('frontend' if value==front_name else value)
        if isinstance(value,list):return [rename(x) for x in value]
        if isinstance(value,dict):return {k:rename(v) for k,v in value.items()}
        return value
    info['subgraphs']=[rename(new_info['subgraphs'][0]) if v['name']=='frontend' else v for v in info['subgraphs']]
    info['binaries']=[v for v in info['binaries'] if not v['name'].startswith('frontend/')]+rename(new_info['binaries'])
    info['num_subgraphs']=len(info['subgraphs']);info['num_device_binaries']=len(info['binaries']);assert info['num_subgraphs']==len(body)+1
    durable(compiled/'flexml_info.json',info)
    old_gops=(old_compiled/'gops.csv').read_text().splitlines();fresh=(new_native/'gops.csv').read_text().splitlines()
    rows=[r for r in old_gops[1:] if r and not r.startswith('frontend/')]
    rows+=['frontend/'+r.removeprefix(front_name+'/') for r in fresh[1:] if r]
    (compiled/'gops.csv').write_text(old_gops[0]+'\n'+'\n'.join(rows)+'\n')
    (compiled/'original-model-signature.txt').write_text(hashlib.md5((target/'encoder.onnx').read_bytes()).hexdigest())
    (compiled/'original-info-signature.txt').write_text(hashlib.md5(f'float32:1,128,{frames}->{13*blocks},2048'.encode()).hexdigest())
    durable(compiled/'subgraphs_cache.json',package)
    subprocess.run([str(tool()),'-m',str(compiled),'-c',str(compiled/'compiled.rai'),'-d','0'],check=True)
    payload=json.dumps(package).encode()
    with tarfile.open(target/'encoder_contexts.bin','w') as t:
        member=tarfile.TarInfo('context.json');member.size=len(payload);t.addfile(member,io.BytesIO(payload))
        t.add(compiled/'compiled.rai',arcname='compiled.rai',recursive=False)
    evidence={'status':'prepared_frontend_replacement_not_executed','frames':frames,'source':str(source),
        'source_model_sha256':old_e['model_sha256'],'source_context_sha256':old_e['context_sha256'],
        'source_rai_sha256':sha(old_compiled/'compiled.rai'),'model_sha256':sha(target/'encoder.onnx'),
        'context_sha256':sha(target/'encoder_contexts.bin'),'rai_sha256':sha(compiled/'compiled.rai'),
        'candidate_export':str(candidate_export),'candidate_graph_sha256':exp['candidate_graph_sha256'],
        'meta_map':new_map,'baseline_meta_map':baseline_map,'graph_attribute_changes':changes,
        'kept_body_native_file_hashes':kept_payload,'new_frontend_file_hashes':front_hash,
        'unchanged_body_components':len(body),'unchanged_body_payload_files_excluding_partition_metadata':sum(len(v)-1 for v in kept_payload.values()),
        'semantic_scope':'same outer graph/wires/shapes/positions/full-window attention; only frontend native payload and necessary metadata/signatures/cache paths replaced',
        'new_inference_calls':0,'not_yet_runtime_validated':True}
    durable(target/'evidence.json',evidence);return evidence

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('candidate','shape'))
    p.add_argument('--candidate',type=Path);p.add_argument('--portable',type=Path);p.add_argument('--export',type=Path)
    p.add_argument('--frames',type=int,choices=(400,500,700,800));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.action=='candidate':e=prepare_candidate(a.candidate.resolve(),a.portable.resolve(),a.output.resolve())
    else:e=replace_shape(a.export.resolve(),a.frames,a.output.resolve())
    print(json.dumps({'status':e['status'],'new_inference_calls':0,'output':str(a.output.resolve().relative_to(ROOT))}))
if __name__=='__main__':main()
