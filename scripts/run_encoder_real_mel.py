"""Server-local real Mel, CPU references and cached single-session NPU validation."""
import argparse
from collections import Counter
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
import wave

from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha,native_signatures
from run_encoder_c1 import guarded
from run_encoder_npu import DEFAULT_EXPORT,validate_m2
from run_encoder_deployment import metric

BASE=ROOT/'results/encoder-real-mel'
M4=ROOT/'results/encoder-real-profile/measure-20261205T030958Z-e5aad3ef'
TAIL=ROOT/'results/encoder-tail-windows/20261211T094442Z-2648b0'
ENCODERS={800:ROOT/'results/encoder-context-full/20261211T084511Z-5c8e00',
          **{f:TAIL/str(f)/'single-session' for f in (400,500,700)}}
GIB=1024**3

def read(p):return json.loads(Path(p).read_text())

def similarity(a,b):
    import numpy as np
    v=metric(a,b);a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    v.update(cosine=float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)),
             norm_ratio=float(np.linalg.norm(a)/max(np.linalg.norm(b),1e-30)))
    return v

def prepare(directory):
    import numpy as np
    cfg=load_config();validate_m2(DEFAULT_EXPORT,cfg)
    old=read(M4/'private/manifest.json')
    assert old['native_signatures']==native_signatures(),'M4 engine/source/library signatures changed'
    selected=read(M4/'private/selection.json')['selected'];assert len(selected)==6
    request=read(M4/'private/r1-plain-request.json')
    gpu=read(M4/'private/r1-plain/native.json');assert gpu['status']=='completed'
    by_id={c['id']:c for c in request['cases'] if not c['warmup']}
    old_cases={c['id']:c for c in gpu['cases'] if not c['warmup']}
    cases=[]
    for row in selected:
        assert sha(Path(row['path']))==row['sha256'],'Recording changed'
        with wave.open(row['path']) as wav:
            assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getcomptype())==(16000,1,2,'NONE')
            samples=wav.getnframes();pcm=np.frombuffer(wav.readframes(samples),'<i2').astype(np.float32)/32768
        c=by_id[row['id']];assert samples==c['n_samples']
        assert pcm.tobytes()==Path(c['pcm']).read_bytes(),'M4 PCM conversion mismatch'
        cases.append({'id':c['id'],'n_samples':samples,'pcm':c['pcm'],'pcm_sha256':sha(Path(c['pcm'])),
            'wav':row['path'],'wav_sha256':row['sha256'],'m4_windows':old_cases[c['id']]['windows']})
    durable(directory/'private/request.json',{'model':str(asset(cfg,'asr_mmproj')),
        'output':str(directory/'private/native'),'cases':cases})
    durable(directory/'private/provenance.json',{'cases':cases,'native_signatures':old['native_signatures'],
        'm4_manifest_sha256':sha(M4/'private/manifest.json'),'m4_selection_sha256':sha(M4/'private/selection.json'),
        'm4_native_sha256':sha(M4/'private/r1-plain/native.json'),'model_sha256':sha(asset(cfg,'asr_mmproj'))})

def reference(directory):
    import numpy as np
    import onnxruntime as ort
    native=read(directory/'private/native/native.json');assert native['status']=='completed_native_mel_export'
    provenance=read(directory/'private/provenance.json');by_id={c['id']:c for c in provenance['cases']}
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(DEFAULT_EXPORT/'encoder_dynamic.onnx'),options,providers=['CPUExecutionProvider'])
    windows=[]
    for c in native['cases']:
        assert c['n_samples']==by_id[c['id']]['n_samples']
        for w,old in zip(c['windows'],by_id[c['id']]['m4_windows']):
            assert all(w[k]==old[k] for k in ('window_index','frames_effective','frames_padded','output_shape'))
            f=w['frames_padded'];assert f in ENCODERS
            mel_path=directory/'private/native'/w['mel_file']
            mel=np.fromfile(mel_path,'<f4').reshape(1,128,f);assert np.isfinite(mel).all()
            if w['frames_effective']<f:assert np.all(mel[:,:,w['frames_effective']:]==0)
            y=session.run(None,{'mel':mel})[0];assert y.shape==(13*f//100,2048) and np.isfinite(y).all()
            name=f'W{len(windows):02d}';target=directory/'private'/(name+'.cpu.f32');y.tofile(target)
            gp=M4/'private/r1-plain'/old['output_file'];gold=np.fromfile(gp,'<f4').reshape(y.shape)
            windows.append(dict(w,key=name,case_id=c['id'],mel=str(mel_path),mel_sha256=sha(mel_path),
                cpu=str(target),cpu_sha256=sha(target),gpu=str(gp),gpu_sha256=sha(gp),cpu_vs_gpu=similarity(y,gold)))
    assert Counter(w['frames_padded'] for w in windows)=={800:6,400:3,500:1,700:2}
    durable(directory/'private/windows.json',{'windows':windows,'pilot_case':native['cases'][0]['id'],
        'cpu_model_sha256':sha(DEFAULT_EXPORT/'encoder_dynamic.onnx'),'cpu_weights_sha256':sha(DEFAULT_EXPORT/'weights.f32')})

def npu(directory,cohort,frames):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from wide_gemm_probe import context
    plan=read(directory/'private/windows.json')
    rows=[w for w in plan['windows'] if w['frames_padded']==frames and (cohort=='full' or w['case_id']==plan['pilot_case'])]
    assert rows
    output=directory/'private'/f'{cohort}-{frames}'
    source=ENCODERS[frames];e=read(source/'evidence.json')
    assert e['status']=='completed_single_onnx_single_session'
    assert sha(source/'encoder.onnx')==e['model_sha256'] and sha(source/'encoder_contexts.bin')==e['context_sha256']
    model=onnx.load(source/'encoder.onnx')
    contexts=sum(n.op_type=='EPContext' for n in model.graph.node);assert contexts==frames//100+25
    assert 'No hardware contexts running' in context(output,'contexts-before')
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.enable_profiling=True;opts.profile_file_prefix=str(output/'profile')
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    evidence={'status':'loading_cached_model','frames':frames,'cohort':cohort,'model_sha256':e['model_sha256'],
        'context_sha256':e['context_sha256'],'source':str(source),'cases':{},'executed':False,
        'compiled_in_this_run':False,'cached_model_loaded':False}
    durable(output/'evidence.json',evidence)
    session=StrictSession(str(source/'encoder.onnx'),sess_options=opts,
        providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[{'cache_dir':str(output/'runtime')},{}])
    session.disable_fallback()
    evidence.update(status='executing',cached_model_loaded=True)
    durable(output/'evidence.json',evidence)
    for w in rows:
        assert sha(Path(w['mel']))==w['mel_sha256']
        x=np.fromfile(w['mel'],'<f4').reshape(w['input_shape'])
        cpu=np.fromfile(w['cpu'],'<f4').reshape(w['output_shape']);gpu=np.fromfile(w['gpu'],'<f4').reshape(w['output_shape'])
        values=[]
        for repeat in range(3):
            actual=session.run(None,{'mel':x})[0]
            assert actual.shape==cpu.shape and np.isfinite(actual).all()
            assert not np.any(np.all(actual==0,axis=1)&np.any(cpu!=0,axis=1)),'Missing nonzero rows'
            assert not np.any(np.all(actual==0,axis=0)&np.any(cpu!=0,axis=0)),'Missing nonzero columns'
            path=output/(w['key']+f'.{repeat}.f32');actual.tofile(path)
            values.append({'sha256':sha(path),'vs_cpu':similarity(actual,cpu),'vs_gpu':similarity(actual,gpu)})
            evidence['cases'][w['key']]={'runs':values};durable(output/'evidence.json',evidence)
        assert len({v['sha256'] for v in values})==1
    events=read(Path(session.end_profiling()));kernels=[v for v in events if v.get('args',{}).get('provider')]
    providers=Counter(v['args']['provider'] for v in kernels)
    assert providers=={'VitisAIExecutionProvider':contexts*3*len(rows),'CPUExecutionProvider':6*len(rows)}
    assert {v['args']['op_name'] for v in kernels if v['args']['provider']=='CPUExecutionProvider'}=={'Split','Concat'}
    import re
    trace=context(output,'contexts-after')
    counts=[tuple(map(int,m.groups())) for m in re.finditer(
        r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
    assert counts and all(a==b for a,b in counts) and sum(b for a,b in counts)==providers['VitisAIExecutionProvider']
    evidence.update(status='completed_real_mel_execution',executed=True,model_arithmetic_cpu_fallback=False,
        cpu_op_types=['Concat','Split'],kernel_events=dict(providers),xrt_completed=sum(b for a,b in counts),
        xrt_submitted=sum(a for a,b in counts),full_encoder_calls=3*len(rows),numerical_acceptance='pending')
    durable(output/'evidence.json',evidence)

def concatenate(directory,cohort):
    import numpy as np
    plan=read(directory/'private/windows.json');cases={}
    ids=list(dict.fromkeys(w['case_id'] for w in plan['windows']))
    if cohort=='smoke':ids=[plan['pilot_case']]
    for case_id in ids:
        rows=[w for w in plan['windows'] if w['case_id']==case_id];assert [w['window_index'] for w in rows]==[0,1]
        cpu=np.concatenate([np.fromfile(w['cpu'],'<f4').reshape(w['output_shape']) for w in rows])
        gpu=np.concatenate([np.fromfile(w['gpu'],'<f4').reshape(w['output_shape']) for w in rows])
        runs=[]
        for repeat in range(3):
            actual=np.concatenate([np.fromfile(directory/'private'/f"{cohort}-{w['frames_padded']}"/(w['key']+f'.{repeat}.f32'),'<f4').reshape(w['output_shape']) for w in rows])
            assert actual.shape==cpu.shape and np.isfinite(actual).all()
            path=directory/'private'/(case_id+f'.{cohort}.{repeat}.joined.f32');actual.tofile(path)
            runs.append({'sha256':sha(path),'vs_cpu':similarity(actual,cpu),'vs_gpu':similarity(actual,gpu)})
        assert len({r['sha256'] for r in runs})==1
        cases[case_id]={'shape':list(cpu.shape),'runs':runs}
    durable(directory/'private'/(cohort+'-joined.json'),{'status':'passed_shape_order_repeat_checks','cases':cases})

def worker(directory):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    state={'status':'waiting_for_lock'};before=model_processes();durable(directory/'result.json',state)
    cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python';runtime=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
    def run(cmd,name,space=6,timeout=180,rss=4):
        folder=directory/'private'/name;folder.mkdir()
        state['phase']=name;durable(directory/'result.json',state)
        result=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],folder,
            {'memory_enforcement':'per-process address space and sampled descendant RSS','host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':timeout})
        assert result['exit_code']==0,name+' failed with exit '+str(result['exit_code'])
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            runner=directory/'runner.py';build=directory/'build'
            run(['cmake','-S',ROOT/'scripts/encoder_real_mel','-B',build,'-DCMAKE_BUILD_TYPE=Release'],'configure')
            run(['cmake','--build',build,'-j','2'],'build',timeout=180)
            run([cpu,'-B',runner,'prepare',directory],'prepare')
            run([build/'encoder-real-mel',directory/'private/request.json'],'export')
            run([cpu,'-B',runner,'reference',directory],'reference')
            plan=read(directory/'private/windows.json')
            for cohort in ('smoke','full'):
                frames=sorted({w['frames_padded'] for w in plan['windows'] if cohort=='full' or w['case_id']==plan['pilot_case']},reverse=True)
                for f in frames:
                    cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
                        runtime,'-B',runner,'npu',directory,'--frames',f,'--cohort',cohort]
                    run(cmd,f'{cohort}-{f}',12,300,8)
                run([cpu,'-B',runner,'concatenate',directory,'--cohort',cohort],cohort+'-concat')
                state[cohort+'_completed']=True;durable(directory/'result.json',state)
            # Re-export native Mel to verify bytewise reproducibility without Encoder inference.
            req=read(directory/'private/request.json');req['output']=str(directory/'private/audit-native')
            durable(directory/'private/audit-request.json',req)
            run([build/'encoder-real-mel',directory/'private/audit-request.json'],'audit-export')
            shutil.copyfile(ROOT/'scripts/audit_encoder_real_mel.py',directory/'auditor.py')
            run([cpu,'-B',directory/'auditor.py',directory],'audit',timeout=240)
            state['status']='completed_real_mel_validation'
    except BaseException as exc:
        traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state['production_model_processes_unchanged']=model_processes()==before;durable(directory/'result.json',state)
    return 0 if state['status']=='completed_real_mel_validation' else 1

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('launch','worker','prepare','reference','npu','concatenate','audit','audit-worker'))
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--frames',type=int);p.add_argument('--cohort',choices=('smoke','full'))
    p.add_argument('--target',type=Path)
    a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='audit':
        assert read(a.directory/'result.json')['status']=='completed_real_mel_validation'
        target=a.directory/('audit-'+uuid.uuid4().hex[:6]);target.mkdir()
        shutil.copyfile(__file__,target/'runner.py');shutil.copyfile(ROOT/'scripts/audit_encoder_real_mel.py',target/'auditor.py')
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','timeout','--signal=TERM','240s',
             'python3','-B',target/'runner.py','audit-worker',a.directory,'--target',target]
        shell='cd '+shlex.quote(str(target))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-real-mel','-f','/dev/null','new-session','-d','-s','audit-'+uuid.uuid4().hex[:6],shell],check=True)
        print(target)
    elif a.action=='audit-worker':
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='6',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=10*GIB and not model_processes()
            cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
            r=guarded([cpu,'-B',a.target/'auditor.py',a.directory,a.target],a.target,
                {'memory_enforcement':'6GiB address space; 4GiB sampled RSS','host_reserve_gib':8,'rss_stop_gib':4,'child_timeout_s':180})
            durable(a.target/'result.json',{'child_exit':r['exit_code'],'remaining':r['remaining_processes']})
            return r['exit_code']
    elif a.action=='launch':
        assert available()>=16*GIB and not model_processes()
        d=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);d.mkdir(parents=True);(d/'private').mkdir()
        shutil.copyfile(__file__,d/'runner.py')
        sources=['scripts/run_encoder_real_mel.py','scripts/encoder_real_mel/export.cpp','scripts/encoder_real_mel/CMakeLists.txt']
        for name in sources:
            dest=d/'sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
        durable(d/'launch.json',{'source_hashes':{s:sha(ROOT/s) for s in sources},'logical_cpus':2,'startup_available_gib':16,
            'host_reserve_gib':8,'address_space_gib':{'cpu':6,'npu':12},'sampled_tree_rss_stop_gib':{'cpu':4,'npu':8},
            'per_child_deadline_s':{'cpu':180,'npu':300,'audit':240},'outer_deadline_s':2400})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','timeout','--signal=TERM','2400s',
             'python3','-B',d/'runner.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-real-mel','-f','/dev/null','new-session','-d','-s','real-'+uuid.uuid4().hex[:6],shell],check=True)
        print(d)
    elif a.action=='worker':return worker(a.directory)
    elif a.action=='prepare':prepare(a.directory)
    elif a.action=='reference':reference(a.directory)
    elif a.action=='npu':npu(a.directory,a.cohort,a.frames)
    else:concatenate(a.directory,a.cohort)

if __name__=='__main__':sys.exit(main())
