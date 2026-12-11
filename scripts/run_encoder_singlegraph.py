"""Build and execute one standard ONNX Encoder graph in one ORT session."""
import argparse
import copy
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_npu import DEFAULT_EXPORT,validate_m2
from run_encoder_deployment import metric

BASE=ROOT/'results/encoder-singlegraph'
PARTS=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'
GIB=1024**3

def read(path):
    return json.loads(Path(path).read_text())

def prepare(directory,frontend,compact_heads=False):
    import numpy as np
    import onnx
    from onnx import helper as h,numpy_helper as nh,TensorProto as T
    from wide_gemm_probe import make_model
    manifest,_=validate_m2(DEFAULT_EXPORT,load_config())
    block_paths=[PARTS/f'models/block{i:02d}/model.onnx' if compact_heads else PARTS/f'block{i:02d}/run/model.onnx'
                 for i in range(24)]
    source_paths=[frontend,*block_paths,
                  PARTS/'projection/run/model.onnx']
    nodes=[]; initializers=[]; infos={}; signatures={}; source_hashes={}
    prefix=onnx.load(frontend)
    assert [d.dim_value for d in prefix.graph.input[0].type.tensor_type.shape.dim]==[1,128,800]
    assert [d.dim_value for d in prefix.graph.output[0].type.tensor_type.shape.dim]==[104,1024]
    input_info=copy.deepcopy(prefix.graph.input[0])
    del prefix
    external_bytes=0
    with (directory/'weights.f32').open('xb') as stream:
        def add_tensor(tensor):
            nonlocal external_bytes
            array=nh.to_array(tensor)
            raw=array.tobytes()
            signature=(tensor.data_type,tuple(tensor.dims),hashlib.sha256(raw).hexdigest())
            if tensor.name in signatures:
                assert signatures[tensor.name]==signature,'Initializer collision '+tensor.name
                return
            signatures[tensor.name]=signature
            if tensor.data_type==T.FLOAT and len(raw)>1024:
                offset=stream.tell();stream.write(raw);external_bytes+=len(raw)
                copied=T(name=tensor.name,data_type=T.FLOAT,dims=list(tensor.dims),data_location=T.EXTERNAL)
                for key,value in [('location','weights.f32'),('offset',str(offset)),('length',str(len(raw)))]:
                    field=copied.external_data.add();field.key=key;field.value=value
            else:
                copied=copy.deepcopy(tensor)
            initializers.append(copied)
        current=None
        for index,path in enumerate(source_paths):
            model=onnx.load(path)
            source_hashes[str(path)]=sha(path)
            if compact_heads and 1<=index<=24:
                model=make_model(model,'tile1024x512-heads3d')
            if index:
                assert model.graph.input[0].name==current, (path,current,model.graph.input[0].name)
            nodes.extend(copy.deepcopy(list(model.graph.node)))
            for tensor in model.graph.initializer:
                add_tensor(tensor)
            for value in [*model.graph.input,*model.graph.output,*model.graph.value_info]:
                infos[value.name]=copy.deepcopy(value)
            current=model.graph.output[0].name
            if index==0:
                position_model=onnx.load(ROOT/'results/encoder-npu/run-20261204T084617Z-98a53bcd/position-flat/model.onnx')
                position=nh.to_array(position_model.graph.initializer[0])
                assert position.shape==(104,1024)
                add_tensor(nh.from_array(position.copy(),'single_position'))
                nodes.append(h.make_node('Add',[current,'single_position'],['v27'],name='single_position_add'))
                current='v27'
            output_info=copy.deepcopy(model.graph.output[0])
            del model
    assert current=='audio_embeddings'
    infos.pop(input_info.name,None);infos.pop(current,None)
    graph=h.make_graph(nodes,'single_full_asr_encoder',[input_info],[output_info],initializers,
                       value_info=list(infos.values()))
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',17)]);model.ir_version=9
    model=onnx.shape_inference.infer_shapes(model,strict_mode=True)
    onnx.save_model(model,directory/'model.onnx')
    onnx.checker.check_model(str(directory/'model.onnx'),full_check=True)
    native=Path(manifest['m1_reference'])/'native'
    cases=[]
    for label in ('zero','random'):
        inp=directory/(label+'.input.f32');expected=directory/(label+'.expected.f32')
        shutil.copyfile(native/(label+'.input.f32'),inp)
        shutil.copyfile(DEFAULT_EXPORT/(label+'.onnx.f32'),expected)
        cases.append({'name':label,'input_sha256':sha(inp),'expected_sha256':sha(expected)})
    durable(directory/'prepared.json',{'model_sha256':sha(directory/'model.onnx'),
      'weights_sha256':sha(directory/'weights.f32'),'source_models':source_hashes,
      'nodes':len(nodes),'initializer_tensors':len(initializers),'external_bytes':external_bytes,
      'input_shape':[1,128,800],'output_shape':[104,2048],'cases':cases,
      'source_M2_graph_sha256':sha(DEFAULT_EXPORT/'encoder_800.onnx'),'compact_heads':compact_heads})

def cpu_check(directory):
    import numpy as np
    import onnxruntime as ort
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(directory/'model.onnx'),options,providers=['CPUExecutionProvider'])
    results={}
    for c in read(directory/'prepared.json')['cases']:
        x=np.fromfile(directory/(c['name']+'.input.f32'),'<f4').reshape(1,128,800)
        expected=np.fromfile(directory/(c['name']+'.expected.f32'),'<f4').reshape(104,2048)
        output=session.run(None,{'mel':x})[0]
        values=metric(output,expected);results[c['name']]=values
        durable(directory/'cpu-check.json',{'vs_M2':results,'gate':{'max_abs':1e-4,'mean_abs':1e-5,'relative_l2':1e-4}})
        assert values['max_abs']<=1e-4 and values['mean_abs']<=1e-5 and values['relative_l2']<=1e-4

def npu_execute(directory,storage):
    import importlib.metadata
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(0,str(ROOT/'npu'))
    from check_asr_encoder_npu import assignment_counts
    from wide_gemm_probe import context
    metadata=read(directory/'prepared.json')
    assert sha(directory/'model.onnx')==metadata['model_sha256']
    assert sha(directory/'weights.f32')==metadata['weights_sha256']
    report={'status':'creating_session','compiled':False,'executed':False,'storage':storage,
            'ort_version':ort.__version__,'packages':{p:importlib.metadata.version(p) for p in ('voe','flexml','flexmlrt')}}
    target=directory/'npu.json'
    durable(target,report)
    assert 'No hardware contexts running' in context(directory,'contexts-before')
    config={'passes':[{'name':'init','plugin':'vaip-pass_init'},
        {'name':'vaiml_partition','plugin':'vaip-pass_vaiml_partition',
         'vaiml_config':{'optimize_level':1,'preferred_data_storage':storage}}],
        'target':'VAIML','targets':[{'name':'VAIML','pass':['init','vaiml_partition']}]}
    durable(directory/'ep-config.json',config)
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    options.enable_profiling=True;options.profile_file_prefix=str(directory/'profile')
    os.environ['XLNX_ONNX_EP_REPORT_FILE']='operator_assignment.json'
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    session=None
    started=time.monotonic()
    try:
        session=StrictSession(str(directory/'model.onnx'),sess_options=options,
            providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
            provider_options=[{'config_file':str(directory/'ep-config.json'),'cache_dir':str(directory),
                'cache_key':'compiled','enable_cache_file_io_in_mem':'0'},{}])
        session.disable_fallback()
        counts=assignment_counts(list(directory.rglob('operator_assignment.json')))
        assert counts.get('VAIML',0)>0
        report.update(status='executing',compiled=True,assignment=counts,
                      session_creation_s=time.monotonic()-started,cases={})
        durable(target,report)
        stable=True;valid=True
        for c in metadata['cases']:
            name=c['name']
            x=np.fromfile(directory/(name+'.input.f32'),'<f4').reshape(1,128,800)
            expected=np.fromfile(directory/(name+'.expected.f32'),'<f4').reshape(104,2048)
            item={'runs':[]}
            for i in range(3):
                begin=time.monotonic()
                output=session.run(None,{'mel':x})[0]
                path=directory/(name+f'.{i}.output.f32');output.astype('<f4').tofile(path)
                finite=bool(np.isfinite(output).all());shape_ok=output.shape==expected.shape
                valid &= finite and shape_ok
                item['runs'].append({'elapsed_ms':1000*(time.monotonic()-begin),'finite':finite,'shape':list(output.shape),
                  'output_sha256':sha(path),'vs_M2':metric(output,expected) if finite and shape_ok else None})
                if i==0:first=output.copy()
                else:stable &= bool(np.array_equal(first,output))
                report['cases'][name]=item;durable(target,report)
            item['stable']=len({r['output_sha256'] for r in item['runs']})==1
        providers={e.get('args',{}).get('provider') for e in read(Path(session.end_profiling())) if e.get('args',{}).get('provider')}
        trace=context(directory,'contexts-after')
        import re
        match=re.search(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)
        assert match
        submitted,completed=map(int,match.groups())
        assert submitted==completed and completed>=6 and 'VitisAIExecutionProvider' in providers
        report.update(executed=True,kernel_providers=sorted(providers),xrt_completed=completed,xrt_submitted=submitted,
          all_npu=providers=={'VitisAIExecutionProvider'} and not counts.get('CPU',0),
          stable=stable,finite_and_shapes_valid=valid,numerical_acceptance='pending')
        report['status']='completed_single_session_execution' if stable and valid else 'invalid_execution_outputs'
        durable(target,report)
        assert stable and valid
    except BaseException as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        durable(target,report)
        raise
    finally:
        report['elapsed_s']=time.monotonic()-started
        durable(target,report)

def worker(directory,frontend,storage,reuse=None,compact_heads=False):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',
                      OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    result={'status':'waiting_for_lock'};durable(directory/'result.json',result)
    cfg=load_config();cpu=asset(cfg,'npu_runtime_root')/'venv/bin/python'
    npu=asset(cfg,'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
    policy={'memory_enforcement':'12GiB per-process address space; 8GiB sampled tree RSS',
            'host_reserve_gib':8,'rss_stop_gib':8,'child_timeout_s':540}
    def run(cmd,tag,deadline):
        folder=directory/tag;folder.mkdir()
        report=guarded(cmd,folder,dict(policy,child_timeout_s=deadline))
        assert report['exit_code']==0,tag+' failed with exit '+str(report['exit_code'])
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert not model_processes() and available()>=16*GIB
            runner=directory/'runner.py'
            if reuse:
                meta=read(reuse/'prepared.json')
                assert sha(reuse/'model.onnx')==meta['model_sha256']
                assert sha(reuse/'weights.f32')==meta['weights_sha256']
                checks=read(reuse/'cpu-check.json')['vs_M2']
                assert len(checks)==2 and all(v['max_abs']<=1e-4 and v['mean_abs']<=1e-5 and v['relative_l2']<=1e-4 for v in checks.values())
                names=['model.onnx','weights.f32','prepared.json','cpu-check.json']
                names += [label+suffix for label in ('zero','random') for suffix in ('.input.f32','.expected.f32')]
                for name in names:shutil.copyfile(reuse/name,directory/name)
                result['reused_cpu_validated_model']=str(reuse)
            for action in (('npu',) if reuse else ('prepare','cpu','npu')):
                result.update(status=action,phase=action);durable(directory/'result.json',result)
                cmd=[cpu if action!='npu' else npu,'-B',runner,action,directory,
                     '--frontend',frontend,'--storage',storage]
                if compact_heads:cmd += ['--compact-heads']
                if action=='npu':
                    cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',*cmd]
                run(cmd,action,1800 if action=='npu' else 540)
            result.update(status='completed',npu_result=read(directory/'npu.json'))
    except BaseException as exc:
        traceback.print_exc();result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        result['no_experiment_model_processes']=not model_processes()
        durable(directory/'result.json',result)
    return 0 if result['status']=='completed' else 1

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('launch','worker','prepare','cpu','npu'))
    parser.add_argument('directory',nargs='?',type=Path)
    parser.add_argument('--frontend',type=Path,required=True)
    parser.add_argument('--storage',choices=('auto','unvectorized','vectorized'),default='auto')
    parser.add_argument('--reuse',type=Path)
    parser.add_argument('--compact-heads',action='store_true')
    args=parser.parse_args();os.umask(0o077)
    args.frontend=args.frontend.expanduser().resolve()
    if args.directory:args.directory=args.directory.expanduser().resolve()
    if args.reuse:args.reuse=args.reuse.expanduser().resolve()
    if args.action=='launch':
        assert available()>=16*GIB and not model_processes()
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        folder=BASE/tag;folder.mkdir(parents=True)
        shutil.copyfile(__file__,folder/'runner.py')
        durable(folder/'launch.json',{'frontend':str(args.frontend),'storage':args.storage,'runner_sha256':sha(folder/'runner.py'),
             'child_timeouts_s':{'prepare':540,'cpu':540,'npu':1800},'outer_timeout_s':3000,
             'process_address_space_gib':12,'sampled_rss_stop_gib':8,'host_reserve_gib':8,'logical_cpus':2,
             'reuse':str(args.reuse) if args.reuse else None,'compact_heads':args.compact_heads})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
             'timeout','--signal=TERM','3000s','python3','-B',folder/'runner.py','worker',folder,
             '--frontend',args.frontend,'--storage',args.storage]
        if args.reuse:cmd += ['--reuse',args.reuse]
        if args.compact_heads:cmd += ['--compact-heads']
        shell='cd '+shlex.quote(str(folder))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-singlegraph','-f','/dev/null','new-session','-d','-s','single-'+tag,shell],check=True)
        print(folder)
    elif args.action=='worker':
        def interrupted(signum,frame):raise InterruptedError(signum)
        signal.signal(signal.SIGTERM,interrupted)
        return worker(args.directory,args.frontend,args.storage,args.reuse,args.compact_heads)
    elif args.action=='prepare':prepare(args.directory,args.frontend,args.compact_heads)
    elif args.action=='cpu':cpu_check(args.directory)
    else:npu_execute(args.directory,args.storage)

if __name__=='__main__':
    sys.exit(main())
