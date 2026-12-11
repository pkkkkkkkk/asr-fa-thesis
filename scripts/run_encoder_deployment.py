"""Sequential full-Encoder NPU feasibility, with original 800-frame attention."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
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

from project_config import ROOT, load_config, asset
from run_encoder_real_profile import available, durable, LOCK, model_processes, sha
from run_encoder_c1 import guarded
from run_encoder_npu import DEFAULT_EXPORT, validate_m2

BASE = ROOT/'results/encoder-deployment'
GIB = 1024**3

def read(path):
    return json.loads(Path(path).read_text())

def metric(actual, expected):
    import numpy as np
    assert actual.shape==expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
    delta=actual.astype(np.float64)-expected.astype(np.float64)
    return {'max_abs':float(np.abs(delta).max()),'mean_abs':float(np.abs(delta).mean()),
            'relative_l2':float(np.linalg.norm(delta)/max(np.linalg.norm(expected.astype(np.float64)),1e-30))}

def prepare(directory):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h, TensorProto as T
    sys.path.insert(0,str(ROOT/'npu'))
    from asr_encoder.diagnostics import embedded_tensors
    from asr_encoder.frontend_probe import load_frontend, tile_convolutions

    manifest, _=validate_m2(DEFAULT_EXPORT,load_config())
    model=onnx.load(DEFAULT_EXPORT/'encoder_800.onnx',load_external_data=False)
    inferred=onnx.shape_inference.infer_shapes(model,strict_mode=True)
    values={v.name:v for v in [*inferred.graph.input,*inferred.graph.output,*inferred.graph.value_info]}
    starts=[i for i,n in enumerate(model.graph.node) if n.op_type=='LayerNormalization' and
            n.input[1].startswith('a.blk.') and '.ln1.' in n.input[1]]
    tail=next(i for i,n in enumerate(model.graph.node) if n.op_type=='LayerNormalization' and n.input[1]=='a.post_ln.weight')
    assert len(starts)==24 and starts[0]==28
    blocks=[list(model.graph.node[begin:end]) for begin,end in zip(starts,[*starts[1:],tail])]
    hidden=['v27',*[b[-1].output[0] for b in blocks]]
    reference=directory/'reference'; reference.mkdir()
    shutil.copyfile(DEFAULT_EXPORT/'weights.f32',reference/'weights.f32')
    augmented=copy.deepcopy(model)
    augmented.graph.output.extend([values[n] for n in hidden])
    onnx.save_model(augmented,reference/'model.onnx')
    onnx.checker.check_model(str(reference/'model.onnx'),full_check=True)
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    session=ort.InferenceSession(str(reference/'model.onnx'),options,providers=['CPUExecutionProvider'])
    native=Path(manifest['m1_reference'])/'native'
    cpu_checks={}
    for label in ('zero','random'):
        mel=np.fromfile(native/(label+'.input.f32'),'<f4').reshape(1,128,800)
        outputs=session.run(None,{'mel':mel})
        expected=np.fromfile(DEFAULT_EXPORT/(label+'.onnx.f32'),'<f4').reshape(104,2048)
        check=metric(outputs[0],expected)
        assert check['max_abs']<=1e-5 and check['mean_abs']<=1e-6 and check['relative_l2']<=1e-4
        cpu_checks[label]=check
        outputs[0].astype('<f4').tofile(reference/(label+'.embedding.f32'))
        for i,value in enumerate(outputs[1:]):
            assert value.shape==(104,1024) and np.isfinite(value).all()
            value.astype('<f4').tofile(reference/(label+f'.hidden{i}.f32'))
    del session,augmented,inferred
    stages=[]
    for index,nodes in enumerate([*blocks,list(model.graph.node[tail:])]):
        folder=directory/'models'/('block'+str(index).zfill(2) if index<24 else 'projection')
        folder.mkdir(parents=True)
        input_name=nodes[0].input[0]; output_name=nodes[-1].output[0]
        graph=h.make_graph(nodes,folder.name,[values[input_name]],[values[output_name]],embedded_tensors(model,nodes,DEFAULT_EXPORT))
        proto=h.make_model(graph,opset_imports=list(model.opset_import)); proto.ir_version=9
        onnx.save_model(proto,folder/'model.onnx')
        onnx.checker.check_model(str(folder/'model.onnx'),full_check=True)
        output_shape=[104,1024 if index<24 else 2048]
        cases=[]
        for label in ('zero','random'):
            inp=reference/(label+f'.hidden{index}.f32')
            out=reference/(label+f'.hidden{index+1}.f32') if index<24 else reference/(label+'.embedding.f32')
            cases.append({'name':label+'_reference','input':str(inp),'input_sha256':sha(inp),
                          'expected':str(out),'expected_sha256':sha(out)})
        durable(folder/'diagnostic.json',{'model_sha256':sha(folder/'model.onnx'),'input_shape':[104,1024],
                'output_shape':output_shape,'cases':cases,'stage':folder.name,'source_M2_graph_sha256':sha(DEFAULT_EXPORT/'encoder_800.onnx')})
        stages.append(str(folder/'model.onnx'))
    folder=directory/'models/frontend'; folder.mkdir(parents=True)
    frontend,_=load_frontend('front100-pos',folder)
    frontend=tile_convolutions(frontend)
    onnx.save_model(frontend,folder/'model.onnx')
    onnx.checker.check_model(str(folder/'model.onnx'),full_check=True)
    cases=[]
    for label in ('zero','random'):
        mel=np.fromfile(native/(label+'.input.f32'),'<f4').reshape(1,128,800)
        expected=np.fromfile(reference/(label+'.hidden0.f32'),'<f4').reshape(104,1024)
        for block in range(8):
            name=label+'_block'+str(block)
            inp=folder/(name+'.input.f32'); out=folder/(name+'.expected.f32')
            np.ascontiguousarray(mel[:,:,block*100:(block+1)*100]).astype('<f4').tofile(inp)
            expected[block*13:(block+1)*13].astype('<f4').tofile(out)
            cases.append({'name':name,'input':str(inp),'input_sha256':sha(inp),'expected':str(out),'expected_sha256':sha(out)})
    durable(folder/'diagnostic.json',{'model_sha256':sha(folder/'model.onnx'),'input_shape':[1,128,100],
              'output_shape':[13,1024],'cases':cases,'stage':'frontend','window_attention_tokens':104})
    durable(directory/'prepared.json',{'stages':stages,'frontend':str(folder/'model.onnx'),'cpu_M2_checks':cpu_checks,
           'model_sha256':manifest['model']['sha256'],'source_M2_sha256':sha(DEFAULT_EXPORT/'encoder_800.onnx')})

def chain_reference(directory,index,work):
    import numpy as np
    import onnxruntime as ort
    plan=read(directory/'prepared.json')
    source=Path(plan['stages'][index])
    shutil.copyfile(source,work/'model.onnx')
    contract=read(source.parent/'diagnostic.json')
    options=ort.SessionOptions(); options.intra_op_num_threads=2; options.inter_op_num_threads=1
    session=ort.InferenceSession(str(source),options,providers=['CPUExecutionProvider'])
    previous=read(directory/'chain.json')
    for label,path in previous.items():
        inp=work/(label+'.chain.input.f32'); shutil.copyfile(path,inp)
        x=np.fromfile(inp,'<f4').reshape(contract['input_shape'])
        expected=session.run(None,{session.get_inputs()[0].name:x})[0]
        out=work/(label+'.chain.expected.f32'); expected.astype('<f4').tofile(out)
        contract['cases'].append({'name':label+'_chain','input':str(inp),'input_sha256':sha(inp),
                                 'expected':str(out),'expected_sha256':sha(out)})
    durable(work/'diagnostic.json',contract)

def execute(directory):
    import numpy as np
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    assert not model_processes() and available()>=10*GIB
    policy={'memory_enforcement':'6GiB per-process address space; 4GiB sampled tree RSS',
            'host_reserve_gib':4,'rss_stop_gib':4,'child_timeout_s':540}
    config=load_config()
    cpu=asset(config,'npu_runtime_root')/'venv/bin/python'
    npu=asset(config,'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
    runner=directory/'runner.py'
    status={'status':'running','completed_stages':[],'attention_tokens':104}
    durable(directory/'result.json',status)
    def run(command,folder):
        folder.mkdir(parents=True,exist_ok=True)
        result=guarded(command,folder,policy)
        assert result['exit_code']==0, str(folder)+' child exit '+str(result['exit_code'])
    def npu_run(model,folder):
        cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
             npu,'-B',ROOT/'scripts/wide_gemm_probe.py','compute','stage','tile1024x512-heads',folder,'--model',model]
        run(cmd,folder)
        evidence=read(folder/'evidence.json')
        assert evidence['status']=='measured' and evidence['all_npu']
        return evidence
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run([cpu,'-B',runner,'prepare',directory],directory/'prepare')
            plan=read(directory/'prepared.json')
            evidence=npu_run(plan['frontend'],directory/'frontend')
            chain={}
            for label in ('zero','random'):
                values=[np.fromfile(directory/'frontend'/(label+'_block'+str(i)+'.output.f32'),'<f4').reshape(13,1024) for i in range(8)]
                path=directory/(label+'.front-hidden.f32'); np.concatenate(values).astype('<f4').tofile(path)
                chain[label]=str(path)
            durable(directory/'chain.json',chain)
            status['completed_stages'].append('frontend')
            durable(directory/'result.json',status)
            for index in range(25):
                work=directory/('block'+str(index).zfill(2) if index<24 else 'projection')
                work.mkdir()
                run([cpu,'-B',runner,'chain',directory,'--index',str(index),'--work',work],work/'prepare')
                evidence=npu_run(work/'model.onnx',work/'run')
                chain={label:str(work/'run'/(label+'_chain.output.f32')) for label in ('zero','random')}
                durable(directory/'chain.json',chain)
                status['completed_stages'].append(work.name)
                status['latest_component_metrics']={n:v['vs_fp32'] for n,v in evidence['cases'].items() if n.endswith('_reference')}
                durable(directory/'result.json',status)
            status['final_metrics']={}
            for label,path in chain.items():
                actual=np.fromfile(path,'<f4').reshape(104,2048)
                expected=np.fromfile(directory/'reference'/(label+'.embedding.f32'),'<f4').reshape(104,2048)
                status['final_metrics'][label]=metric(actual,expected)
            status.update(status='completed_full_encoder_execution',numerical_acceptance='pending',quality_evaluated=False)
    except BaseException as exc:
        traceback.print_exc()
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        status['no_model_processes']=not model_processes()
        durable(directory/'result.json',status)
    return 0 if status['status']=='completed_full_encoder_execution' else 1

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('launch','worker','prepare','chain','audit','audit-worker'))
    parser.add_argument('directory',nargs='?',type=Path)
    parser.add_argument('--index',type=int)
    parser.add_argument('--work',type=Path)
    args=parser.parse_args()
    if args.directory:
        args.directory = args.directory.expanduser().resolve()
    if args.work:
        args.work = args.work.expanduser().resolve()
    os.umask(0o077)
    def interrupted(signum,frame):
        raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if args.action=='audit':
        assert read(args.directory/'result.json')['status']=='completed_full_encoder_execution'
        work=args.directory/('audit-'+uuid.uuid4().hex[:6]);work.mkdir()
        shutil.copyfile(__file__,work/'runner.py')
        shutil.copyfile(ROOT/'scripts/audit_encoder_deployment.py',work/'auditor.py')
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2',
             'timeout','--signal=TERM','600s','python3','-B',work/'runner.py','audit-worker',args.directory,'--work',work]
        shell='cd '+shlex.quote(str(work))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-encoder-deploy','-f','/dev/null','new-session','-d','-s','audit-'+uuid.uuid4().hex[:6],shell],check=True)
        print(work)
        return
    if args.action=='audit-worker':
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
        resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.environ['THESIS_C1_SUPERVISED']='1'
        cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
        policy={'memory_enforcement':'6GiB per-process address space; 4GiB sampled tree RSS',
                'host_reserve_gib':4,'rss_stop_gib':4,'child_timeout_s':540}
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            res=guarded([cpu,'-B',args.work/'auditor.py',args.directory,args.work],args.work,policy)
            durable(args.work/'result.json',{'child_exit':res['exit_code'],'remaining':res['remaining_processes']})
        return res['exit_code']
    if args.action=='launch':
        assert available()>=10*GIB and not model_processes()
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        directory=BASE/tag;directory.mkdir(parents=True)
        shutil.copyfile(__file__,directory/'runner.py')
        durable(directory/'launch.json',{'runner_sha256':sha(directory/'runner.py'),'outer_timeout_s':3600,
          'per_child_timeout_s':540,'memory_gib_per_process':6,'sampled_tree_rss_stop_gib':4,'logical_cpus':2})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
             'timeout','--signal=TERM','3600s','python3','-B',directory/'runner.py','worker',directory]
        shell='cd '+shlex.quote(str(directory))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-encoder-deploy','-f','/dev/null','new-session','-d','-s','encoder-'+tag,shell],check=True)
        print(directory)
    elif args.action=='worker':
        return execute(args.directory)
    elif args.action=='prepare':
        prepare(args.directory)
    else:
        chain_reference(args.directory,args.index,args.work)

if __name__=='__main__':
    sys.exit(main())
