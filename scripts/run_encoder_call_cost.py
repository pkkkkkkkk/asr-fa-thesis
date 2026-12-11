"""Paired, bounded GPU/NPU host-Mel -> host-embedding recording call costs."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import fcntl
import gc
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
import threading
import time
import traceback
import uuid
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha,gpu_memory,native_signatures
from run_encoder_c1 import guarded,descendants,still_owned
from run_encoder_real_mel import ENCODERS

BASE=ROOT/'results/encoder-call-cost'
REAL=ROOT/'results/encoder-real-mel/20261211T105235Z-03ba34'
GIB=1024**3
FRAMES=(800,400,500,700)

def read(p):return json.loads(Path(p).read_text())

def prepare(directory):
    import numpy as np
    windows=read(REAL/'private/windows.json')['windows']
    provenance=read(REAL/'private/provenance.json')
    assert provenance['native_signatures']==native_signatures()
    cases=[]
    for c in provenance['cases']:
        assert sha(Path(c['wav']))==c['wav_sha256'] and sha(Path(c['pcm']))==c['pcm_sha256']
        rows=[]
        for w in windows:
            if w['case_id']!=c['id']:continue
            assert sha(Path(w['mel']))==w['mel_sha256'] and sha(Path(w['gpu']))==w['gpu_sha256']
            expected_npu=REAL/'private'/f"full-{w['frames_padded']}"/(w['key']+'.0.f32')
            rows.append({'frames':w['frames_padded'],'mel':w['mel'],'mel_sha256':w['mel_sha256'],
                'expected':w['gpu'],'gpu_sha256':w['gpu_sha256'],'npu_expected':str(expected_npu),
                'npu_sha256':sha(expected_npu),'shape':w['output_shape']})
        assert len(rows)==2
        cases.append({'id':c['id'],'duration_s':c['n_samples']/16000,'windows':rows})
    assert len(cases)==6 and Counter(w['frames'] for c in cases for w in c['windows'])=={800:6,400:3,500:1,700:2}
    for f,source in ENCODERS.items():
        e=read(source/'evidence.json');assert sha(source/'encoder.onnx')==e['model_sha256'] and sha(source/'encoder_contexts.bin')==e['context_sha256']
    durable(directory/'private/plan.json',{'cases':cases,'model':str(asset(load_config(),'asr_mmproj')),
        'native_signatures':provenance['native_signatures'],'windows_source_sha256':sha(REAL/'private/windows.json')})

def shape_worker(directory,round_id,frames,fd,diagnostic):
    from multiprocessing.connection import Connection
    begin=time.perf_counter()
    import numpy as np
    import onnxruntime as ort
    from wide_gemm_probe import context
    import_ms=(time.perf_counter()-begin)*1000
    folder=directory/'private'/('diagnostic' if diagnostic else f'r{round_id}-npu')/str(frames)
    folder.mkdir()
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.enable_profiling=diagnostic;opts.profile_file_prefix=str(folder/'profile')
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    start=time.perf_counter()
    session=StrictSession(str(ENCODERS[frames]/'encoder.onnx'),sess_options=opts,
        providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[{'cache_dir':str(folder/'runtime')},{}])
    session.disable_fallback()
    connection=Connection(fd)
    connection.send({'session_load_ms':(time.perf_counter()-start)*1000,'library_import_ms':import_ms})
    while True:
        message=connection.recv();command=message[0]
        if command=='close':break
        if command=='run':
            x=message[1];assert x.shape==(1,128,frames) and x.dtype==np.float32
            connection.send(session.run(None,{'mel':x})[0])
        elif command=='counters':
            trace=context(folder,message[1])
            values=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
            assert values and all(a==b for a,b in values)
            connection.send(sum(b for a,b in values))
        elif command=='profile':
            events=read(Path(session.end_profiling()))
            counts=Counter(e['args']['provider'] for e in events if e.get('args',{}).get('provider'))
            assert counts=={'VitisAIExecutionProvider':frames//100+25,'CPUExecutionProvider':2}
            assert {e['args']['op_name'] for e in events if e.get('args',{}).get('provider')=='CPUExecutionProvider'}=={'Split','Concat'}
            connection.send(dict(counts))
        else:raise RuntimeError('Unknown private worker command')
    connection.close()


def npu(directory,round_id,diagnostic=False):
    from multiprocessing.connection import Connection
    import socket
    begin=time.perf_counter()
    import numpy as np
    from wide_gemm_probe import context
    import_ms=(time.perf_counter()-begin)*1000
    plan=read(directory/'private/plan.json');cases=plan['cases'] if round_id%2 else list(reversed(plan['cases']))
    folder=directory/'private'/('diagnostic' if diagnostic else f'r{round_id}-npu')
    arrays={c['id']:[(w,np.fromfile(w['mel'],'<f4').reshape(1,128,w['frames'])) for w in c['windows']] for c in cases}
    expected={c['id']:b''.join(Path(w['npu_expected']).read_bytes() for w in c['windows']) for c in cases}
    assert 'No hardware contexts running' in context(folder,'contexts-before-load')
    connections={};processes={};logs=[];loads={};ready_times={};worker_imports={}
    try:
        for f in FRAMES:
            parent,child=socket.socketpair()
            log=(folder/f'worker-{f}.log').open('wb');logs.append(log)
            command=[sys.executable,'-B',directory/'runner.py','shape-worker',directory,'--round',str(round_id),'--frames',str(f),'--fd',str(child.fileno())]
            if diagnostic:command+=['--profile']
            clock=time.perf_counter()
            process=subprocess.Popen(list(map(str,command)),pass_fds=(child.fileno(),),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            child.close();connection=Connection(parent.detach());connections[f]=connection;processes[f]=process
            metadata=connection.recv();ready_times[str(f)]=(time.perf_counter()-clock)*1000
            loads[str(f)]=metadata['session_load_ms'];worker_imports[str(f)]=metadata['library_import_ms']
        def call(rows):
            start=time.perf_counter();prepare_ms=0;backend_ms=0;parts=[]
            for w,x in rows:
                clock=time.perf_counter();value=np.require(x,dtype=np.float32,requirements=['C']);prepare_ms+=(time.perf_counter()-clock)*1000
                clock=time.perf_counter();connections[w['frames']].send(('run',value));parts.append(connections[w['frames']].recv());backend_ms+=(time.perf_counter()-clock)*1000
            clock=time.perf_counter();joined=np.concatenate(parts,axis=0);join_ms=(time.perf_counter()-clock)*1000
            total_ms=(time.perf_counter()-start)*1000
            assert np.isfinite(joined).all()
            return {'total_ms':total_ms,'prepare_ms':prepare_ms,'backend_ms':backend_ms,'join_ms':join_ms},joined
        def counters(label):
            total=0
            for f,connection in connections.items():connection.send(('counters',label));total+=connection.recv()
            return total
        first=[];warm=[]
        representatives={f:next(row for c in cases for row in arrays[c['id']] if row[0]['frames']==f) for f in FRAMES}
        if not diagnostic:
            for f in FRAMES:
                row=representatives[f];v,y=call([row]);assert y.tobytes()==Path(row[0]['npu_expected']).read_bytes()
                first.append({'frames':f,'timing':v})
                for i in range(3):
                    v,y=call([row]);assert y.tobytes()==Path(row[0]['npu_expected']).read_bytes();warm.append({'frames':f,'timing':v})
        before=counters('contexts-before-formal');records=[]
        if diagnostic:
            providers=Counter()
            for f in FRAMES:
                v,y=call([representatives[f]]);assert y.tobytes()==Path(representatives[f][0]['npu_expected']).read_bytes()
                connections[f].send(('profile',));providers.update(connections[f].recv())
        else:
            providers={}
            for i,c in enumerate(cases):
                timing,y=call(arrays[c['id']]);assert y.tobytes()==expected[c['id']]
                path=folder/(str(i)+'.f32');y.tofile(path)
                records.append({'id':c['id'],'timing':timing,'output_file':path.name,'sha256':sha(path),'elements':int(y.size)})
        after=counters('contexts-after-formal');expected_events=124 if diagnostic else 379
        assert after-before==expected_events
        durable(folder/'native.json',{'status':'completed','backend':'npu','round':round_id,'library_init_ms':import_ms,
            'session_load_ms':loads,'worker_start_to_ready_ms':ready_times,'worker_library_import_ms':worker_imports,
            'model_load_ms':sum(ready_times.values()),'model_load_scope':'four worker processes from spawn to ready, including imports and session cache load',
            'first_by_shape':first,'warmup':warm,'calls':records,'profiling_enabled':diagnostic,
            'diagnostic_providers':dict(providers),'formal_xrt_submitted':expected_events,'formal_xrt_completed':after-before,
            'resident_shape_sessions':4,'resident_shape_processes':4,'ipc_included_in_backend_ms':True})
    finally:
        for connection in connections.values():
            try:connection.send(('close',))
            except (BrokenPipeError,EOFError,OSError):pass
        for process in processes.values():
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=15)
        for connection in connections.values():connection.close()
        for log in logs:log.close()

def worker(directory):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    state={'status':'waiting_for_lock'};before=model_processes();durable(directory/'result.json',state)
    cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python';runtime=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
    def run(cmd,name,space=6,timeout=180,rss=4,watch_gpu=False):
        folder=directory/'private'/name;folder.mkdir()
        state['phase']=name;durable(directory/'result.json',state)
        stop=threading.Event();gpu={'initial_bytes':gpu_memory(),'peak_bytes':0,'reserve_breached':False}
        def monitor():
            while not stop.wait(.25):
                value=gpu_memory()
                if value is not None:gpu['peak_bytes']=max(gpu['peak_bytes'],value)
                if watch_gpu and value is not None and gpu['initial_bytes'] is not None and value-gpu['initial_bytes']>3*GIB:
                    gpu['reserve_breached']=True
                    for pid,row in still_owned(descendants(os.getpid())).items():
                        if pid!=os.getpid() and row['ppid']==os.getpid():
                            try:os.kill(pid,signal.SIGTERM)
                            except ProcessLookupError:pass
        thread=threading.Thread(target=monitor,daemon=True);thread.start()
        try:
            result=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],folder,
                {'memory_enforcement':'per-process address space plus sampled descendant RSS; GPU growth checked separately',
                 'host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':timeout})
            assert result['exit_code']==0 and not gpu['reserve_breached'],name+' failed'
        finally:stop.set();thread.join();durable(folder/'gpu-memory.json',gpu)
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            runner=directory/'runner.py';build=directory/'build'
            run(['cmake','-S',ROOT/'scripts/encoder_call_cost','-B',build,'-DCMAKE_BUILD_TYPE=Release'],'configure')
            run(['cmake','--build',build,'-j','2'],'build')
            run([cpu,'-B',runner,'prepare',directory],'prepare')
            plan=read(directory/'private/plan.json');jobs=[]
            for round_id in range(1,5):
                for backend in (('gpu','npu') if round_id%2 else ('npu','gpu')):
                    tag=f'r{round_id}-{backend}'
                    if backend=='gpu':
                        cases=plan['cases'] if round_id%2 else list(reversed(plan['cases']))
                        request={'model':plan['model'],'cases':cases,'output':str(directory/'private'/tag/'output')}
                        request_path=directory/'private'/(tag+'-request.json');durable(request_path,request)
                        env=['env','GGML_BACKEND_DL_PATH='+str(ROOT/'engines/llama.cpp/build/bin'),'GGML_VK_VISIBLE_DEVICES=0']
                        run([*env,build/'encoder-gpu-call-cost',request_path],tag,12,180,4,True)
                    else:
                        cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime,'-B',runner,'npu',directory,'--round',round_id]
                        run(cmd,tag,12,300,8)
                    jobs.append({'round':round_id,'backend':backend,'tag':tag});durable(directory/'private/jobs.json',jobs)
            cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime,'-B',runner,'diagnostic',directory]
            run(cmd,'diagnostic',12,300,8)
            shutil.copyfile(ROOT/'scripts/audit_encoder_call_cost.py',directory/'auditor.py')
            run([cpu,'-B',directory/'auditor.py',directory],'audit',6,180,4)
            state['status']='completed_call_cost_measurement'
    except BaseException as exc:
        traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state['production_model_processes_unchanged']=model_processes()==before;durable(directory/'result.json',state)
    return 0 if state['status']=='completed_call_cost_measurement' else 1

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('launch','worker','prepare','npu','diagnostic','shape-worker','audit','audit-worker'))
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--round',type=int,default=1)
    p.add_argument('--frames',type=int);p.add_argument('--fd',type=int);p.add_argument('--profile',action='store_true')
    p.add_argument('--target',type=Path)
    a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='audit':
        assert read(a.directory/'result.json')['status']=='completed_call_cost_measurement'
        target=a.directory/('audit-'+uuid.uuid4().hex[:6]);target.mkdir()
        shutil.copyfile(__file__,target/'runner.py');shutil.copyfile(ROOT/'scripts/audit_encoder_call_cost.py',target/'auditor.py')
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','timeout','--signal=TERM','240s',
            'python3','-B',target/'runner.py','audit-worker',a.directory,'--target',target]
        shell='cd '+shlex.quote(str(target))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-call-cost','-f','/dev/null','new-session','-d','-s','audit-'+uuid.uuid4().hex[:6],shell],check=True)
        print(target)
    elif a.action=='audit-worker':
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='6',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=10*GIB and not model_processes()
            cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
            r=guarded([cpu,'-B',a.target/'auditor.py',a.directory,a.target],a.target,
                {'memory_enforcement':'6GiB address space; 4GiB sampled RSS','host_reserve_gib':8,'rss_stop_gib':4,'child_timeout_s':180})
            durable(a.target/'result.json',{'child_exit':r['exit_code'],'remaining':r['remaining_processes']});return r['exit_code']
    elif a.action=='launch':
        assert available()>=16*GIB and not model_processes()
        d=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);(d/'private').mkdir(parents=True)
        shutil.copyfile(__file__,d/'runner.py')
        names=['scripts/run_encoder_call_cost.py','scripts/encoder_call_cost/gpu.cpp','scripts/encoder_call_cost/CMakeLists.txt']
        for name in names:
            dest=d/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
        durable(d/'launch.json',{'source_hashes':{n:sha(ROOT/n) for n in names},'rounds':4,'recordings':6,
            'order':'GPU/NPU then NPU/GPU; recording order reversed in even rounds','cpu_affinity_count':2,
            'gpu_host_threads':8,'ort_intra_threads':2,'warmups_per_shape':3,'host_reserve_gib':8,
            'address_space_gib':{'build_and_audit':6,'gpu_and_npu':12},'sampled_tree_rss_stop_gib':{'gpu':4,'npu':8},
            'gpu_growth_stop_gib':3,'per_child_deadline_s':{'cpu_and_gpu':180,'npu':300},'outer_deadline_s':2400,
            'npu_architecture':'four resident shape-isolated processes, one ORT session each, synchronous IPC included',
            'primary_profile_enabled':False,'boundary':'ready host F32 Mel -> concatenated host F32 embeddings',
            'cold_definition':'fresh process/library/model sessions; OS file cache is uncontrolled',
            'timed_io':False,'pcm_preprocessing_in_primary':False})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','timeout','--signal=TERM','2400s','python3','-B',d/'runner.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-call-cost','-f','/dev/null','new-session','-d','-s','cost-'+uuid.uuid4().hex[:6],shell],check=True)
        print(d)
    elif a.action=='worker':return worker(a.directory)
    elif a.action=='prepare':prepare(a.directory)
    elif a.action=='shape-worker':shape_worker(a.directory,a.round,a.frames,a.fd,a.profile)
    else:npu(a.directory,a.round,a.action=='diagnostic')

if __name__=='__main__':sys.exit(main())
