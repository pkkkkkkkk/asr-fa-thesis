"""One ONNX/ORT session composed of precompiled NPU Encoder contexts."""
import argparse
import copy
from datetime import datetime,timezone
import fcntl
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_deployment import metric

BASE=ROOT/'results/encoder-context-full'
SOURCE=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'
GIB=1024**3

def read(path):
    return json.loads(Path(path).read_text())

def export_part(source,target):
    import numpy as np
    import onnx
    import onnxruntime as ort
    target.mkdir(parents=True)
    shutil.copytree(source/'compiled',target/'compiled')
    e=read(source/'evidence.json')
    assert e['all_npu'] and sha(source/'model.onnx')==e['graph_sha256']
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.add_session_config_entry('ep.context_enable','1')
    opts.add_session_config_entry('ep.context_file_path',str(target/'context.onnx'))
    opts.add_session_config_entry('ep.context_embed_mode','0')
    session=ort.InferenceSession(str(source/'model.onnx'),sess_options=opts,
       providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
       provider_options=[{'config_file':str(source/'ep-config.json'),'cache_dir':str(target),'cache_key':'compiled',
                          'enable_cache_file_io_in_mem':'0'},{}])
    session.disable_fallback()
    name=next(iter(e['cases']))
    x=np.fromfile(source/(name+'.input.f32'),'<f4').reshape(e['contract']['input_shape'])
    expected=np.fromfile(source/(name+'.output.f32'),'<f4').reshape(e['contract']['output_shape'])
    actual=session.run(None,{session.get_inputs()[0].name:x})[0]
    assert np.array_equal(actual,expected), 'Cached export changes '+str(source)
    del session;gc.collect()
    proto=onnx.load(target/'context.onnx')
    assert len(proto.graph.node)==1 and proto.graph.node[0].op_type=='EPContext'
    cache=next(a.s.decode() for a in proto.graph.node[0].attribute if a.name=='ep_cache_context')
    with tarfile.open(target/cache) as archive:
        package=json.load(archive.extractfile('context.json'))
    assert len(package['metaDef'])==1
    native=target/'native';native.mkdir()
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    subprocess.run([str(tool),'-m',str(native),'-c',str(source/'compiled/compiled.rai'),'-d','1'],check=True)
    renamed=native/target.name
    (native/'vaiml_par_0').rename(renamed)
    partition=read(renamed/'partition-info.json')
    partition['modelname']=target.name
    durable(renamed/'partition-info.json',partition)
    definition=package['metaDef'][0]
    definition['vaimlParam']['vaimlModelPath']=str(renamed)
    definition['vaimlParam']['vaimlUnarchivePath']=str(native)
    definition['vaimlParam']['subgraphName']=target.name
    durable(target/'source.json',{'model_sha256':sha(source/'model.onnx'),'rai_sha256':sha(source/'compiled/compiled.rai'),
          'source':str(source),'same_export_output':True})
    return proto,package

def compute(directory,source=SOURCE,frames=800):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h,numpy_helper as nh,TensorProto as T
    from wide_gemm_probe import context
    assert frames in (400,500,700,800)
    blocks=frames//100;tokens=blocks*13
    plan=read(source/'prepared.json')
    assert plan.get('frames',800)==frames
    assert 'No hardware contexts running' in context(directory,'contexts-before-export')
    state={'status':'exporting','exported':[],'frames':frames,'tokens':tokens,
           'source_directory':str(source)};durable(directory/'evidence.json',state)
    parts=[]
    names=['frontend',*[f'block{i:02d}' for i in range(24)],'projection']
    for name in names:
        component=source/'frontend' if name=='frontend' else source/name/'run'
        parts.append(export_part(component,directory/'parts'/name))
        state['exported'].append(name);durable(directory/'evidence.json',state)
    common_native=directory/'compiled';common_native.mkdir()
    for name,(_,package) in zip(names,parts):
        parameter=package['metaDef'][0]['vaimlParam']
        destination=common_native/name
        Path(parameter['vaimlModelPath']).rename(destination)
        parameter['vaimlModelPath']=str(destination)
        parameter['vaimlUnarchivePath']=str(common_native)
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    assert 'No hardware contexts running' in context(directory,'contexts-before-combined')
    nodes=[];initializers=[];infos=[];definitions=[]
    def append_context(part_index,input_name,output_name):
        proto,package=parts[part_index]
        index=len(definitions)
        definition=copy.deepcopy(package['metaDef'][0])
        definition.update(id=f'vaiml_par_{index}',inputs=[input_name],outputs=[output_name])
        definitions.append(definition)
        node=copy.deepcopy(proto.graph.node[0]);node.name=f'encoder_context_{index}'
        node.input[0]=input_name;node.output[0]=output_name
        for a in node.attribute:
            if a.name=='ep_cache_context':a.s=b'encoder_contexts.bin'
            elif a.name=='main_context':a.i=1 if index==0 else 0
            elif a.name=='index':a.i=index
            elif a.name=='partition_name':a.s=node.name.encode()
            elif a.name=='cache_file_use_cache_key_prefix':a.i=0
            elif a.name=='log_dir':a.s=str(common_native).encode()
        nodes.append(node)
        value=copy.deepcopy(proto.graph.output[0]);value.name=output_name;infos.append(value)
    hidden=[]
    for block in range(blocks):
        chunk=f'mel_chunk{block}'
        inputs=['mel']
        for label,value in [('start',block*100),('end',(block+1)*100),('axis',2)]:
            key=chunk+'_'+label;initializers.append(nh.from_array(np.array([value],np.int64),key));inputs.append(key)
        nodes.append(h.make_node('Slice',inputs,[chunk],name=chunk))
        infos.append(h.make_tensor_value_info(chunk,T.FLOAT,[1,128,100]))
        output=f'front_chunk{block}';append_context(0,chunk,output);hidden.append(output)
    nodes.append(h.make_node('Concat',hidden,['v27'],name='join_frontend',axis=0))
    infos.append(h.make_tensor_value_info('v27',T.FLOAT,[tokens,1024]))
    current='v27'
    for index in range(1,26):
        proto,_=parts[index]
        assert proto.graph.input[0].name==current
        output=proto.graph.output[0].name
        append_context(index,current,output);current=output
    assert current=='audio_embeddings'
    infos=[v for v in infos if v.name!=current]
    graph=h.make_graph(nodes,'single_encoder_context_graph',
       [h.make_tensor_value_info('mel',T.FLOAT,[1,128,frames])],
       [h.make_tensor_value_info('audio_embeddings',T.FLOAT,[tokens,2048])],initializers,value_info=infos)
    model=h.make_model(graph,opset_imports=list(parts[0][0].opset_import));model.ir_version=parts[0][0].ir_version
    onnx.save_model(model,directory/'encoder.onnx');onnx.checker.check_model(str(directory/'encoder.onnx'))
    (common_native/'original-model-signature.txt').write_text(hashlib.md5((directory/'encoder.onnx').read_bytes()).hexdigest())
    signature=f'float32:1,128,{frames}->{tokens},2048'.encode()
    (common_native/'original-info-signature.txt').write_text(hashlib.md5(signature).hexdigest())
    package=copy.deepcopy(parts[0][1]);package['metaDef']=definitions;package['cacheFiles']=['context.json','compiled.rai']
    package['config']['cacheDir']=str(directory)
    package['config']['cacheKey']='compiled'
    # Repackage the unchanged native binaries with one coherent root manifest.
    # These signatures identify this package, not a joint compiler invocation.
    shapes={};summaries=[];binaries=[];gops=['Node,OPs,Note']
    for name in names:
        extracted=directory/'parts'/name/'native'
        for group,entries in read(extracted/'partition_io_shapes.json').items():
            assert list(entries)==['vaiml_par_0']
            shapes.setdefault(group,{})[name]=entries['vaiml_par_0']
        info=read(extracted/'flexml_info.json')
        for subgraph in info['subgraphs']:
            subgraph['name']=name
            for partition in subgraph['subpartitions']:
                partition['binary_name']=partition['binary_name'].replace('vaiml_par_0/',name+'/',1)
            summaries.append(subgraph)
        for binary in info['binaries']:
            binary['name']=binary['name'].replace('vaiml_par_0/',name+'/',1);binaries.append(binary)
        for row in (extracted/'gops.csv').read_text().splitlines()[1:]:
            if row:gops.append(name+'/'+row)
    info.update(subgraphs=summaries,binaries=binaries,num_subgraphs=len(summaries),num_device_binaries=len(binaries))
    durable(common_native/'partition_io_shapes.json',shapes)
    durable(common_native/'subgraphs_cache.json',package)
    durable(common_native/'flexml_info.json',info)
    (common_native/'gops.csv').write_text('\n'.join(gops)+'\n')
    subprocess.run([str(tool),'-m',str(common_native),'-c',str(directory/'combined.rai'),'-d','0'],check=True)
    (directory/'combined.rai').rename(common_native/'compiled.rai')
    data=json.dumps(package).encode()
    with tarfile.open(directory/'encoder_contexts.bin','w') as archive:
        info=tarfile.TarInfo('context.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
        # EPContext must carry the RAI into the pass cache. Native paths alone
        # leave the runtime with only the first model's dispatcher.
        archive.add(common_native/'compiled.rai',arcname='compiled.rai',recursive=False)
    state.update(status='creating_combined_session',graph_nodes=len(nodes),npu_context_nodes=len(definitions))
    durable(directory/'evidence.json',state)
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.enable_profiling=True;opts.profile_file_prefix=str(directory/'profile')
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    session=StrictSession(str(directory/'encoder.onnx'),sess_options=opts,
          providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
          provider_options=[{'cache_dir':str(directory/'runtime')},{}]);session.disable_fallback()
    context(directory,'contexts-session')
    state.update(status='executing',cases={});durable(directory/'evidence.json',state)
    m2=read(ROOT/'results/encoder-export/run-20261204T050328Z-ca71b5a4/manifest.json')
    native=Path(m2['m1_reference'])/'native'
    for label in ('zero','random'):
        input_source=Path(plan['inputs'][label]) if 'inputs' in plan else native/(label+'.input.f32')
        x=np.fromfile(input_source,'<f4').reshape(1,128,frames)
        input_path=directory/(label+'.input.f32');x.tofile(input_path)
        prior=np.fromfile(source/'projection/run'/(label+'_chain.output.f32'),'<f4').reshape(tokens,2048)
        gold=np.fromfile(source/'reference'/(label+'.embedding.f32'),'<f4').reshape(tokens,2048)
        comparisons=[]
        for repeat in range(3):
            started=time.perf_counter()
            actual=session.run(None,{'mel':x})[0]
            elapsed_ms=(time.perf_counter()-started)*1000
            assert actual.shape==(tokens,2048) and np.isfinite(actual).all()
            path=directory/(label+f'.{repeat}.output.f32');actual.astype('<f4').tofile(path)
            comparisons.append({'output_sha256':sha(path),'elapsed_ms':elapsed_ms,'vs_M2':metric(actual,gold),
                                'vs_previous_npu':metric(actual,prior),'same_as_previous_npu':bool(np.array_equal(actual,prior))})
            state['cases'][label]={'input_sha256':sha(input_path),'runs':comparisons};durable(directory/'evidence.json',state)
        assert len({r['output_sha256'] for r in comparisons})==1
        assert all(r['same_as_previous_npu'] for r in comparisons)
    events=read(Path(session.end_profiling()))
    by_provider={}
    for event in events:
        provider=event.get('args',{}).get('provider')
        if provider:by_provider.setdefault(provider,[]).append(event['name'])
    cpu_ops=sorted(set(by_provider.get('CPUExecutionProvider',[])))
    assert all(name.startswith('mel_chunk') or name.startswith('join_frontend') for name in cpu_ops),cpu_ops
    expected_events=(blocks+25)*6
    assert len(by_provider.get('VitisAIExecutionProvider',[]))==expected_events
    trace=context(directory,'contexts-after-combined')
    counters=[tuple(map(int,m.groups())) for m in re.finditer(
        r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
    assert counters and all(a==b for a,b in counters) and sum(b for a,b in counters)>=expected_events
    state.update(status='completed_single_onnx_single_session',npu_kernel_events=len(by_provider['VitisAIExecutionProvider']),
       cpu_kernel_events=len(by_provider.get('CPUExecutionProvider',[])),cpu_ops=cpu_ops,
       xrt_contexts=len(counters),xrt_completed=sum(b for a,b in counters),xrt_submitted=sum(a for a,b in counters),
       model_sha256=sha(directory/'encoder.onnx'),context_sha256=sha(directory/'encoder_contexts.bin'),
       numerical_acceptance='pending',quality_evaluated=False)
    durable(directory/'evidence.json',state)

def worker(directory,source=SOURCE,frames=800):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    policy={'memory_enforcement':'12GiB address space per process; 8GiB sampled RSS',
            'host_reserve_gib':8,'rss_stop_gib':8,'child_timeout_s':1200}
    before=model_processes();result={}
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert available()>=16*GIB and not model_processes()
            npu=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
            cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
                 npu,'-B',directory/'runner.py','compute',directory,'--source',source,'--frames',str(frames)]
            res=guarded(cmd,directory,policy);result.update(child_exit=res['exit_code'],remaining=res['remaining_processes'])
    except BaseException as exc:
        traceback.print_exc();result['error']=f'{type(exc).__name__}: {exc}'
    result['production_model_processes_unchanged']=model_processes()==before
    durable(directory/'result.json',result)
    return 0 if result.get('child_exit')==0 else 1

def audit_worker(directory,target):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='6',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    policy={'memory_enforcement':'6GiB address space, 4GiB sampled tree RSS',
            'host_reserve_gib':4,'rss_stop_gib':4,'child_timeout_s':180}
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert available()>=10*GIB and not model_processes()
        cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
        result=guarded([cpu,'-B',target/'auditor.py',directory,target],target,policy)
        durable(target/'result.json',{'child_exit':result['exit_code'],'remaining':result['remaining_processes']})
        return 0 if result['exit_code']==0 else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('launch','worker','compute','audit','audit-worker'))
    parser.add_argument('directory',nargs='?',type=Path);parser.add_argument('--target',type=Path)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--frames',type=int,choices=(400,500,700,800),default=800)
    args=parser.parse_args();os.umask(0o077)
    if args.action in ('worker','audit-worker'):
        def interrupted(signum,frame):raise InterruptedError(signum)
        signal.signal(signal.SIGTERM,interrupted)
    if args.action=='audit':
        target=args.directory/('audit-'+uuid.uuid4().hex[:6]);target.mkdir()
        shutil.copyfile(__file__,target/'runner.py')
        shutil.copyfile(ROOT/'scripts/audit_encoder_context.py',target/'auditor.py')
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'timeout','--signal=TERM','240s','python3','-B',
             target/'runner.py','audit-worker',args.directory,'--target',target]
        shell='cd '+shlex.quote(str(target))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-context-full','-f','/dev/null','new-session','-d','-s','audit-'+uuid.uuid4().hex[:6],shell],check=True)
        print(target);sys.exit(0)
    if args.action=='audit-worker':sys.exit(audit_worker(args.directory,args.target))
    if args.action=='launch':
        assert available()>=16*GIB and not model_processes()
        folder=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);folder.mkdir(parents=True)
        shutil.copyfile(__file__,folder/'runner.py')
        durable(folder/'launch.json',{'runner_sha256':sha(folder/'runner.py'),'source':str(args.source),'frames':args.frames,
            'logical_cpus':2,'address_space_gib_per_process':12,'rss_stop_gib':8,'host_reserve_gib':8,
            'child_timeout_s':1200,'outer_timeout_s':1500,'method':'precompiled EPContext composition, not joint compilation'})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'timeout','--signal=TERM','1500s','python3','-B',folder/'runner.py','worker',folder,
             '--source',args.source,'--frames',str(args.frames)]
        shell='cd '+shlex.quote(str(folder))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-context-full','-f','/dev/null','new-session','-d','-s','encoder',shell],check=True)
        print(folder)
    elif args.action=='worker':
        sys.exit(worker(args.directory,args.source,args.frames))
    else:
        try:compute(args.directory,args.source,args.frames)
        except BaseException as exc:
            state=read(args.directory/'evidence.json') if (args.directory/'evidence.json').exists() else {}
            state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            durable(args.directory/'evidence.json',state)
            raise
