"""Bounded synthetic-Mel validation of complete 400/500/700-frame Encoders."""
import argparse
import copy
from datetime import datetime,timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_npu import DEFAULT_EXPORT,validate_m2
from run_encoder_deployment import metric,chain_reference
from run_encoder_context_single import SOURCE as ORIGINAL

BASE=ROOT/'results/encoder-tail-windows'
GIB=1024**3
GATE={'max_abs':1e-4,'mean_abs':1e-5,'relative_l2':1e-4}
SOURCES=['scripts/run_encoder_tail_windows.py','scripts/run_encoder_context_single.py',
    'scripts/run_encoder_deployment.py','scripts/wide_gemm_probe.py','scripts/run_encoder_c1.py',
    'npu/asr_encoder/frontend_probe.py','npu/asr_encoder/model.py','npu/activate_npu.sh']

def read(path):return json.loads(Path(path).read_text())

def check(actual,expected):
    values=metric(actual,expected)
    assert all(values[k]<=v for k,v in GATE.items()),values
    return values

def prepare(directory,frames):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h
    from wide_gemm_probe import make_model
    sys.path.insert(0,str(ROOT/'npu'))
    from asr_encoder.diagnostics import embedded_tensors
    from asr_encoder.frontend_probe import load_frontend,tile_convolutions
    tokens=frames//100*13
    manifest,_=validate_m2(DEFAULT_EXPORT,load_config())
    artifacts=read(DEFAULT_EXPORT/'export.json')['artifacts']
    assert sha(DEFAULT_EXPORT/'encoder_dynamic.onnx')==artifacts['encoder_dynamic.onnx']
    native=Path(manifest['m1_reference'])/'native'
    reference=directory/'reference';reference.mkdir()
    shutil.copyfile(DEFAULT_EXPORT/'weights.f32',reference/'weights.f32')
    inputs={};input_sources={}
    for label in ('zero','random'):
        source=native/(label+'.input.f32')
        mel=np.fromfile(source,'<f4').reshape(1,128,800)
        target=reference/(label+'.input.f32')
        np.ascontiguousarray(mel[:,:,:frames]).tofile(target)
        inputs[label]=str(target)
        input_sources[label]={'path':str(source),'sha256':sha(source),'crop_frames':[0,frames],
                             'input_sha256':sha(target)}
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(DEFAULT_EXPORT/'encoder_dynamic.onnx'),opts,providers=['CPUExecutionProvider'])
    for label,path in inputs.items():
        output=session.run(None,{'mel':np.fromfile(path,'<f4').reshape(1,128,frames)})[0]
        assert output.shape==(tokens,2048) and np.isfinite(output).all()
        output.tofile(reference/(label+'.m2-dynamic.f32'))
    del session;gc.collect()
    model=onnx.load(DEFAULT_EXPORT/'encoder_800.onnx',load_external_data=False)
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value=frames
    model.graph.output[0].type.tensor_type.shape.dim[0].dim_value=tokens
    inferred=onnx.shape_inference.infer_shapes(model,strict_mode=True)
    values={v.name:v for v in [*inferred.graph.input,*inferred.graph.output,*inferred.graph.value_info]}
    starts=[i for i,n in enumerate(model.graph.node) if n.op_type=='LayerNormalization' and
            n.input[1].startswith('a.blk.') and '.ln1.' in n.input[1]]
    tail=next(i for i,n in enumerate(model.graph.node) if n.op_type=='LayerNormalization' and n.input[1]=='a.post_ln.weight')
    assert len(starts)==24 and starts[0]==28
    parts=[list(model.graph.node[a:b]) for a,b in zip(starts,[*starts[1:],tail])]
    hidden=['v27',*[nodes[-1].output[0] for nodes in parts]]
    attention=[]
    for i,nodes in enumerate(parts):
        multiplies=[n for n in nodes if n.op_type=='MatMul']
        shapes=[[d.dim_value for d in values[n.output[0]].type.tensor_type.shape.dim] for n in multiplies]
        assert shapes==[[16,tokens,tokens],[16,tokens,64]],(i,shapes)
        attention.append({'block':i,'qk_shape':shapes[0],'weighted_value_shape':shapes[1]})
    augmented=copy.deepcopy(model);augmented.graph.output.extend([values[n] for n in hidden])
    onnx.save_model(augmented,reference/'model.onnx')
    onnx.checker.check_model(str(reference/'model.onnx'),full_check=True)
    session=ort.InferenceSession(str(reference/'model.onnx'),opts,providers=['CPUExecutionProvider'])
    checks={'fixed_vs_dynamic':{},'lowered_vs_dynamic':{},'gate':GATE}
    for label,path in inputs.items():
        outputs=session.run(None,{'mel':np.fromfile(path,'<f4').reshape(1,128,frames)})
        gold=np.fromfile(reference/(label+'.m2-dynamic.f32'),'<f4').reshape(tokens,2048)
        checks['fixed_vs_dynamic'][label]=check(outputs[0],gold)
        outputs[0].tofile(reference/(label+'.embedding.f32'))
        for i,value in enumerate(outputs[1:]):
            assert value.shape==(tokens,1024) and np.isfinite(value).all()
            value.tofile(reference/(label+f'.hidden{i}.f32'))
    del session,augmented,inferred,outputs;gc.collect()
    front=directory/'lowered/frontend';front.mkdir(parents=True)
    frontend,_=load_frontend('front100-pos',front)
    frontend=make_model(tile_convolutions(frontend),'tile1024x512-heads')
    onnx.save_model(frontend,front/'model.onnx')
    onnx.checker.check_model(str(front/'model.onnx'),full_check=True)
    old=read(ORIGINAL/'frontend/evidence.json')
    assert sha(front/'model.onnx')==old['graph_sha256'],'Frontend changed; cached outputs cannot be reused'
    session=ort.InferenceSession(str(front/'model.onnx'),opts,providers=['CPUExecutionProvider'])
    chain={};reuse={}
    for label,path in inputs.items():
        mel=np.fromfile(path,'<f4').reshape(1,128,frames)
        pieces=[]
        for i in range(frames//100):
            chunk=np.ascontiguousarray(mel[:,:,100*i:100*(i+1)])
            old_case=old['cases'][label+f'_block{i}']
            assert sha(ORIGINAL/'frontend'/(label+f'_block{i}.input.f32'))==old_case['input_sha256']
            assert chunk.tobytes()==(ORIGINAL/'frontend'/(label+f'_block{i}.input.f32')).read_bytes()
            pieces.append(session.run(None,{'mel':chunk})[0])
        chain[label]=np.concatenate(pieces)
        gold=np.fromfile(reference/(label+'.hidden0.f32'),'<f4').reshape(tokens,1024)
        reuse[label]=check(chain[label],gold)
    del session,frontend;gc.collect()
    stages=[]
    for index,nodes in enumerate([*parts,list(model.graph.node[tail:])]):
        name=f'block{index:02d}' if index<24 else 'projection'
        original=directory/'models'/name;original.mkdir(parents=True)
        graph=h.make_graph(nodes,name,[values[nodes[0].input[0]]],[values[nodes[-1].output[0]]],
                           embedded_tensors(model,nodes,DEFAULT_EXPORT))
        proto=h.make_model(graph,opset_imports=list(model.opset_import));proto.ir_version=9
        onnx.save_model(proto,original/'model.onnx')
        folder=directory/'lowered'/name;folder.mkdir()
        lowered=make_model(proto,'tile1024x512-heads')
        onnx.save_model(lowered,folder/'model.onnx');onnx.checker.check_model(str(folder/'model.onnx'),full_check=True)
        session=ort.InferenceSession(str(folder/'model.onnx'),opts,providers=['CPUExecutionProvider'])
        cases=[]
        for label in inputs:
            inp=reference/(label+f'.hidden{index}.f32')
            out=reference/(label+f'.hidden{index+1}.f32') if index<24 else reference/(label+'.embedding.f32')
            cases.append({'name':label+'_reference','input':str(inp),'input_sha256':sha(inp),
                          'expected':str(out),'expected_sha256':sha(out)})
            chain[label]=session.run(None,{session.get_inputs()[0].name:chain[label]})[0]
            assert np.isfinite(chain[label]).all()
        durable(folder/'diagnostic.json',{'model_sha256':sha(folder/'model.onnx'),'stage':name,
            'input_shape':[tokens,1024],'output_shape':[tokens,1024 if index<24 else 2048],
            'cases':cases,'source_M2_graph_sha256':artifacts['encoder_800.onnx']})
        stages.append(str(folder/'model.onnx'))
        del session,proto,lowered;gc.collect()
    for label,output in chain.items():
        output.tofile(reference/(label+'.lowered.embedding.f32'))
        gold=np.fromfile(reference/(label+'.m2-dynamic.f32'),'<f4').reshape(tokens,2048)
        checks['lowered_vs_dynamic'][label]=check(output,gold)
    checks['frontend_vs_M2']=reuse
    durable(directory/'cpu-check.json',checks)
    durable(directory/'prepared.json',{'frames':frames,'tokens':tokens,'inputs':inputs,'input_sources':input_sources,
        'stages':stages,'attention':attention,'frontend_reuse':str(ORIGINAL/'frontend'),
        'source_M2_sha256':artifacts['encoder_800.onnx'],'source_dynamic_sha256':artifacts['encoder_dynamic.onnx'],
        'weights_sha256':artifacts['weights.f32'],'model_sha256':manifest['model']['sha256']})

def run_window(directory,frames,runner,context_runner,cpu,npu):
    import numpy as np
    tokens=frames//100*13
    status={'status':'preparing','frames':frames,'tokens':tokens,'completed_stages':[]}
    durable(directory/'result.json',status)
    def run(command,folder,deadline=540,rss=4):
        folder.mkdir(parents=True)
        policy={'memory_enforcement':'12GiB parent; 6GiB child except 12GiB context packaging; sampled tree RSS',
                'host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':deadline}
        record=guarded(command,folder,policy)
        assert record['exit_code']==0,(folder,record['exit_code'])
    def bounded(command,space=6):return ['prlimit','--as='+str(space*GIB),'--core=0',*command]
    try:
        run(bounded([cpu,'-B',runner,'prepare',directory,'--frames',frames]),directory/'prepare')
        plan=read(directory/'prepared.json')
        shutil.copytree(ORIGINAL/'frontend',directory/'frontend')
        durable(directory/'frontend-reuse.json',{'source':str(ORIGINAL/'frontend'),
            'model_sha256':sha(directory/'frontend/model.onnx'),'compiled_rai_sha256':sha(directory/'frontend/compiled/compiled.rai'),
            'new_device_calls':0,'reason':'Identical 100-frame frontend, verified identical input bytes'})
        chain={}
        for label in ('zero','random'):
            pieces=[np.fromfile(directory/'frontend'/(label+f'_block{i}.output.f32'),'<f4').reshape(13,1024)
                    for i in range(frames//100)]
            path=directory/(label+'.front-hidden.f32');np.concatenate(pieces).tofile(path);chain[label]=str(path)
        durable(directory/'chain.json',chain)
        status.update(status='compiling_and_executing',completed_stages=['frontend_reused'])
        durable(directory/'result.json',status)
        for index,model in enumerate(plan['stages']):
            name=f'block{index:02d}' if index<24 else 'projection'
            work=directory/name;work.mkdir()
            run(bounded([cpu,'-B',runner,'chain',directory,'--index',index,'--work',work]),work/'prepare')
            cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
                 *bounded([npu,'-B',ROOT/'scripts/wide_gemm_probe.py','compute','stage','original',work/'run','--model',work/'model.onnx'])]
            run(cmd,work/'run')
            e=read(work/'run/evidence.json');assert e['status']=='measured' and e['all_npu']
            chain={label:str(work/'run'/(label+'_chain.output.f32')) for label in ('zero','random')}
            durable(directory/'chain.json',chain)
            status['completed_stages'].append(name);status['last_stage_numerical_diagnostics']={
                k:v['vs_fp32'] for k,v in e['cases'].items()}
            durable(directory/'result.json',status)
        combined=directory/'single-session';combined.mkdir()
        shutil.copyfile(context_runner,combined/'runner.py')
        durable(combined/'launch.json',{'source':str(directory),'frames':frames,
            'runner_sha256':sha(combined/'runner.py'),'logical_cpus':2,'address_space_gib_per_process':12,
            'rss_stop_gib':8,'host_reserve_gib':8,'child_timeout_s':1200,
            'method':'Precompiled contexts; full original-window attention'})
        status['status']='packaging_and_executing_single_session';durable(directory/'result.json',status)
        cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
             *bounded([npu,'-B',combined/'runner.py','compute',combined,'--source',directory,'--frames',frames],12)]
        before=model_processes()
        try:
            run(cmd,combined/'execute',1200,8)
        finally:
            resource_path=combined/'execute/resources.json'
            if resource_path.exists():
                r=read(resource_path)
                shutil.copyfile(resource_path,combined/'resources.json')
                durable(combined/'result.json',{'child_exit':r.get('exit_code'),'remaining':r.get('remaining_processes'),
                    'production_model_processes_unchanged':model_processes()==before})
        e=read(combined/'evidence.json');assert e['status']=='completed_single_onnx_single_session'
        status.update(status='completed_tail_window',combined_run=str(combined),
            numerical_acceptance='pending',quality_evaluated=False,real_audio_tested=False)
    except BaseException as exc:
        traceback.print_exc();status.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:durable(directory/'result.json',status)

def worker(directory,frames):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',
                      OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    before=model_processes();state={'status':'waiting_for_lock','completed_frames':[]}
    durable(directory/'result.json',state)
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert available()>=16*GIB and not before
            cfg=load_config();cpu=asset(cfg,'npu_runtime_root')/'venv/bin/python'
            npu=asset(cfg,'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
            assert shutil.which('prlimit')
            for frames_value in frames:
                work=directory/str(frames_value);work.mkdir()
                state.update(status='running',current_frames=frames_value);durable(directory/'result.json',state)
                run_window(work,frames_value,directory/'runner.py',directory/'context_runner.py',cpu,npu)
                state['completed_frames'].append(frames_value);durable(directory/'result.json',state)
            state['status']='completed_tail_windows'
    except BaseException as exc:
        traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state['production_model_processes_unchanged']=model_processes()==before
        durable(directory/'result.json',state)
    return 0 if state['status']=='completed_tail_windows' else 1

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('launch','worker','prepare','chain','audit','audit-worker'))
    p.add_argument('directory',nargs='?',type=Path)
    p.add_argument('--frames',type=int,nargs='+',choices=(400,500,700),default=[400,500,700])
    p.add_argument('--index',type=int);p.add_argument('--work',type=Path)
    args=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if args.action=='audit':
        assert read(args.directory/'result.json')['status']=='completed_tail_windows'
        target=args.directory/('audit-'+uuid.uuid4().hex[:6]);target.mkdir()
        shutil.copyfile(__file__,target/'runner.py')
        shutil.copyfile(ROOT/'scripts/audit_encoder_tail_windows.py',target/'auditor.py')
        command=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2',
            'timeout','--signal=TERM','300s','python3','-B',target/'runner.py','audit-worker',args.directory,'--work',target]
        shell='cd '+shlex.quote(str(target))+' && exec '+shlex.join(list(map(str,command)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-tail-windows','-f','/dev/null','new-session','-d','-s','audit-'+uuid.uuid4().hex[:6],shell],check=True)
        print(target)
    elif args.action=='audit-worker':
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
        resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='6',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert available()>=10*GIB and not model_processes()
            cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
            policy={'memory_enforcement':'6GiB address space; 4GiB sampled tree RSS',
                    'host_reserve_gib':8,'rss_stop_gib':4,'child_timeout_s':240}
            r=guarded([cpu,'-B',args.work/'auditor.py',args.directory,args.work],args.work,policy)
            durable(args.work/'result.json',{'child_exit':r['exit_code'],'remaining':r['remaining_processes']})
            return r['exit_code']
    elif args.action=='launch':
        assert available()>=16*GIB and not model_processes()
        folder=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);folder.mkdir(parents=True)
        shutil.copyfile(__file__,folder/'runner.py')
        shutil.copyfile(ROOT/'scripts/run_encoder_context_single.py',folder/'context_runner.py')
        for name in SOURCES:
            target=folder/'sources'/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target)
        durable(folder/'launch.json',{'frames':args.frames,'source_hashes':{f:sha(ROOT/f) for f in SOURCES},
            'cpu_gate':GATE,'cpu_reference':'M1 synthetic Mel prefixes; original M2 dynamic Encoder',
            'logical_cpus':2,'per_process_address_space_gib':{'prepare_and_stage':6,'combined_session':12},
            'sampled_tree_rss_stop_gib':{'prepare_and_stage':4,'combined_session':8},
            'host_reserve_gib':8,'child_deadline_s':{'prepare_and_stage':540,'combined_session':1200},
            'outer_deadline_s':7200,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
             'timeout','--signal=TERM','7200s','python3','-B',folder/'runner.py','worker',folder,'--frames',*args.frames]
        shell='cd '+shlex.quote(str(folder))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-tail-windows','-f','/dev/null','new-session','-d','-s','tail-'+uuid.uuid4().hex[:6],shell],check=True)
        print(folder)
    elif args.action=='worker':return worker(args.directory,args.frames)
    elif args.action=='prepare':
        assert len(args.frames)==1;prepare(args.directory,args.frames[0])
    else:chain_reference(args.directory,args.index,args.work)

if __name__=='__main__':sys.exit(main())
