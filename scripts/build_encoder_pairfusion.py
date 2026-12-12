"""Serial group compilation and repackaging on top of the improved NPU frontend."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import traceback
import uuid

from project_config import ROOT,load_config,asset
from run_encoder_real_profile import LOCK,available,durable,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_pairfusion import limits,BASE,IMPROVED,GIB


def read(p):return json.loads(Path(p).read_text())


def decode(source,target):
    target.mkdir(parents=True)
    with tarfile.open(source/'context.onnx_VITISAI.bin') as archive:
        package=json.load(archive.extractfile('context.json'))
        with (target/'source.rai').open('wb') as stream:shutil.copyfileobj(archive.extractfile('compiled.rai'),stream)
    assert sha(target/'source.rai')==sha(source/'compiled/compiled.rai')
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    subprocess.run([str(tool),'-m',str(target),'-c',str(target/'source.rai'),'-d','1'],check=True)
    return package


def pack(directory,frames):
    import onnx
    from onnx import helper
    limits(6)
    settings=read(directory/'build.json');count=settings['count']
    source=IMPROVED/'prepared/models'/str(frames)
    original=onnx.load(source/'encoder.onnx',load_external_data=False)
    with tarfile.open(source/'encoder_contexts.bin') as archive:old=json.load(archive.extractfile('context.json'))
    target=directory/'models'/str(frames);target.mkdir(parents=True)
    native=target/'compiled';native.mkdir()
    components={}
    def copy_component(name):
        shutil.copytree(source/'compiled'/name,native/name)
        return {'source':str(source/'compiled'/name),'native_name':name,'unchanged_payload':True}
    for name in ('frontend','projection'):components[name]=copy_component(name)
    group_meta={};group_info={};group_shapes={};group_gops={}
    for start in range(0,24,count):
        name=f'group{start:02d}';src=Path(settings['groups'][str(frames)][str(start)])
        evidence=read(src/'evidence.json');prepared=read(src/'prepared.json')
        assert evidence['all_npu'] and len(evidence['cases'])==5 and prepared['count']==count and prepared['start']==start
        assert evidence['assignment'].get('CPU',0)==0
        assert sha(src/'model.onnx')==prepared['model_sha256']
        extracted=target/'extracted'/name;package=decode(src,extracted)
        assert len(package['metaDef'])==1
        meta=package['metaDef'][0];oldname=meta['vaimlParam']['subgraphName']
        shutil.copytree(extracted/oldname,native/name)
        part=read(native/name/'partition-info.json');part['modelname']=name;durable(native/name/'partition-info.json',part)
        def rename(value):
            if isinstance(value,str):return name+value[len(oldname):] if value==oldname or value.startswith(oldname+'/') else value
            if isinstance(value,list):return [rename(x) for x in value]
            if isinstance(value,dict):return {k:rename(v) for k,v in value.items()}
            return value
        info=rename(read(extracted/'flexml_info.json'));assert len(info['subgraphs'])==1
        group_info[name]=info
        group_shapes[name]=rename(read(extracted/'partition_io_shapes.json'))
        group_gops[name]=[rename(x) for x in (extracted/'gops.csv').read_text().splitlines()[1:]]
        group_meta[name]=meta
        # Keep the actual executed graph's compilation options available at a stable local path.
        shutil.copyfile(src/'ep-config.json',target/(name+'-ep-config.json'))
        components[name]={'source':str(src),'native_name':oldname,'model_sha256':sha(src/'model.onnx'),
            'rai_sha256':sha(src/'compiled/compiled.rai'),'fused_blocks':list(range(start,start+count))}
    nodes=[];defs=[];blocks=frames//100
    for old_node in original.graph.node:
        if old_node.op_type!='EPContext':nodes.append(copy.deepcopy(old_node));continue
        old_index=next(a.i for a in old_node.attribute if a.name=='index')
        if blocks<=old_index<blocks+24:
            start=old_index-blocks
            if start%count:continue
            name=f'group{start:02d}'
            meta=copy.deepcopy(group_meta[name])
            output=old['metaDef'][old_index+count-1]['outputs'][0]
        else:
            name='frontend' if old_index<blocks else 'projection'
            meta=copy.deepcopy(old['metaDef'][old_index]);output=old_node.output[0]
        node=copy.deepcopy(old_node);index=len(defs)
        node.name=f'encoder_context_{index}';node.output[0]=output
        for a in node.attribute:
            if a.name=='index':a.i=index
            elif a.name=='main_context':a.i=int(index==0)
            elif a.name=='ep_cache_context':a.s=b'encoder_contexts.bin'
            elif a.name=='log_dir':a.s=str(native).encode()
            elif a.name=='partition_name':a.s=node.name.encode()
        meta.update(id=f'vaiml_par_{index}',inputs=list(node.input),outputs=list(node.output))
        meta['vaimlParam'].update(vaimlModelPath=str(native/name),vaimlUnarchivePath=str(native),subgraphName=name)
        if name.startswith('group'):meta['vaimlParam']['configJson']=str(target/(name+'-ep-config.json'))
        nodes.append(node);defs.append(meta)
    alive={s for n in nodes for s in list(n.input)+list(n.output)}
    graph=helper.make_graph(nodes,'fused_transformer_encoder',list(original.graph.input),list(original.graph.output),
        list(original.graph.initializer),value_info=[v for v in original.graph.value_info if v.name in alive])
    model=helper.make_model(graph,opset_imports=list(original.opset_import));model.ir_version=original.ir_version
    onnx.save_model(model,target/'encoder.onnx');onnx.checker.check_model(str(target/'encoder.onnx'))
    package=copy.deepcopy(old);package['metaDef']=defs
    package['config']['cacheDir']=str(target);package['config']['cacheKey']='compiled'
    info=read(source/'compiled/flexml_info.json')
    kept=('frontend','projection')
    info['subgraphs']=[v for v in info['subgraphs'] if v['name'] in kept]
    info['binaries']=[v for v in info['binaries'] if v['name'].split('/')[0] in kept]
    shapes=read(source/'compiled/partition_io_shapes.json')
    shapes={k:{n:v for n,v in data.items() if n in kept} for k,data in shapes.items()}
    lines=(source/'compiled/gops.csv').read_text().splitlines()
    gops=[x for x in lines[1:] if x.split('/')[0] in kept]
    for name,part in group_info.items():
        info['subgraphs']+=part['subgraphs'];info['binaries']+=part['binaries']
        for key,data in group_shapes[name].items():shapes.setdefault(key,{}).update(data)
        gops+=group_gops[name]
    info['num_subgraphs']=len(info['subgraphs']);info['num_device_binaries']=len(info['binaries'])
    durable(native/'flexml_info.json',info);durable(native/'partition_io_shapes.json',shapes)
    (native/'gops.csv').write_text(lines[0]+'\n'+'\n'.join(gops)+'\n')
    (native/'original-model-signature.txt').write_text(hashlib.md5((target/'encoder.onnx').read_bytes()).hexdigest())
    (native/'original-info-signature.txt').write_text(hashlib.md5(f'float32:1,128,{frames}->{blocks*13},2048'.encode()).hexdigest())
    durable(native/'subgraphs_cache.json',package)
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    subprocess.run([str(tool),'-m',str(native),'-c',str(native/'compiled.rai'),'-d','0'],check=True)
    data=json.dumps(package).encode()
    with tarfile.open(target/'encoder_contexts.bin','w') as archive:
        entry=tarfile.TarInfo('context.json');entry.size=len(data);archive.addfile(entry,io.BytesIO(data))
        archive.add(native/'compiled.rai',arcname='compiled.rai',recursive=False)
    durable(target/'evidence.json',{'status':'packaged_not_executed','frames':frames,'group_count':24//count,
        'context_count':blocks+24//count+1,'source':str(source),'model_sha256':sha(target/'encoder.onnx'),
        'context_sha256':sha(target/'encoder_contexts.bin'),'rai_sha256':sha(native/'compiled.rai'),
        'components':components,'source_model_sha256':sha(source/'encoder.onnx'),'source_context_sha256':sha(source/'encoder_contexts.bin')})


def worker(directory):
    limits(12);before=model_processes();state={'status':'running','completed':[]}
    durable(directory/'result.json',state)
    config=read(directory/'build.json');runtime=asset(load_config(),'npu_runtime_root')
    cpu=runtime/'venv/bin/python';npu=runtime/'ryzen-1.9.0-venv/bin/python'
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not before and available()>=16*GIB
            def run(cmd,folder,space,rss,deadline):
                folder.mkdir(parents=True)
                z=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],folder,
                    {'memory_enforcement':'Per-process AS and aggregate sampled RSS; no hard RSS/cgroup claim',
                     'host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':deadline})
                assert z['exit_code']==0,str(folder)
            for frames,groups in config['groups'].items():
                for start,source in groups.items():
                    p=Path(source)
                    if p.exists():
                        assert (p/'evidence.json').exists() and read(p/'evidence.json')['all_npu']
                        continue
                    p.mkdir(parents=True)
                    shutil.copyfile(directory/'probe.py',p/'runner.py')
                    durable(p/'launch.json',{'frames':int(frames),'start':int(start),'count':config['count'],'skip_screen':True,
                        'runner_sha256':sha(p/'runner.py'),'reused_pilot':False})
                    run([cpu,'-B',p/'runner.py','prepare',p],p/'prepare',6,4,240)
                    cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',npu,'-B',p/'runner.py','execute',p]
                    run(cmd,p/'execute',12,8,480)
                    state['completed'].append([int(frames),int(start)]);durable(directory/'result.json',state)
                cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',cpu,'-B',directory/'builder.py','pack',directory,'--frames',frames]
                run(cmd,directory/('pack-'+frames),6,4,240)
            state['status']='completed'
    except BaseException as exc:traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state.update(services_unchanged=before==model_processes());durable(directory/'result.json',state)
    return int(state['status']!='completed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['launch','worker','pack'])
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--pilot',type=Path);p.add_argument('--frames',nargs='+',type=int,default=[800])
    a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes()
        pilot=a.pilot.resolve();e=read(pilot/'evidence.json');q=read(pilot/'prepared.json')
        assert e['status']=='executed_pair_probe' and q['start']==0
        assert e['screen_mean_ms']['candidate']<.98*e['screen_mean_ms']['baseline']
        count=q['count'];tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        d=BASE/('build-'+tag);d.mkdir(parents=True)
        groups={str(f):{str(i):str(pilot if f==q['frames'] and i==0 else d/'groups'/str(f)/f'group{i:02d}') for i in range(0,24,count)} for f in a.frames}
        durable(d/'build.json',{'groups':groups,'count':count,'pilot':str(pilot),'pilot_evidence_sha256':sha(pilot/'evidence.json'),
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        shutil.copyfile(__file__,d/'builder.py');shutil.copyfile(ROOT/'scripts/run_encoder_pairfusion.py',d/'probe.py')
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
             'timeout','--signal=TERM','3600s','python3','-B',d/'builder.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','encoder-pairfusion','-f','/dev/null','new-session','-d','-s','build-'+tag,shell],check=True)
        print(d)
    elif a.action=='worker':return worker(a.directory)
    else:pack(a.directory,a.frames[0])


if __name__=='__main__':sys.exit(main())
