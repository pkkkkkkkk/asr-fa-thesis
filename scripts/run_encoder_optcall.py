#!/usr/bin/env python3
"""Staged bounded full-Encoder comparison after frontend-only cache replacement."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import fcntl
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha,native_signatures
from run_encoder_c1 import guarded
from run_encoder_real_mel import ENCODERS
from run_encoder_latency import stamp,span,counter,accel_fdinfo
from plan_encoder_optcall import verify_frozen_public_plan

BASE=ROOT/'results/encoder-optcall'
REAL=ROOT/'results/encoder-real-mel/20261211T105235Z-03ba34'
DEPLOY=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'
FRAMES=(800,400,500,700)
GIB=1024**3
SOURCES=['scripts/run_encoder_optcall.py','scripts/pack_encoder_optcall.py','scripts/audit_encoder_optcall.py',
 'scripts/check_encoder_optcall.py','scripts/plan_encoder_optcall.py','experiments/encoder-optcall/plan.json',
 'scripts/run_encoder_latency.py','scripts/audit_encoder_latency.py','scripts/run_encoder_c1.py','scripts/run_encoder_real_profile.py',
 'scripts/run_encoder_real_mel.py','scripts/project_config.py','scripts/wide_gemm_probe.py','npu/activate_npu.sh']

def read(p):return json.loads(Path(p).read_text())
def valid_dir(p):
    p=Path(p).resolve();assert p.is_relative_to(BASE.resolve());return p

def manifest(cases,group):
    sequence=Counter();requests=[];calls=[]
    def add(phase,case,windows,repeat=0):
        cid=f'{group}-c{len(calls):03d}';call={'call_id':cid,'phase':phase,'case_id':case,'repeat':repeat,'requests':[]}
        for i,w in enumerate(windows):
            rid=cid+f'-w{i}';r={'request_id':rid,'call_id':cid,'phase':phase,'case_id':case,
              'repeat':repeat,'window_index':i,'window_key':w['key'],'frames':w['frames'],'worker_seq':sequence[w['frames']]}
            sequence[w['frames']]+=1;requests.append(r);call['requests'].append(rid)
        calls.append(call)
    real=[c for c in cases if c['cohort']=='real']
    if group=='functional':
        for c in cases:
            if c['cohort']=='synthetic':
                for repeat in range(3):add('synthetic',c['id'],c['windows'],repeat)
        for c in real:add('real',c['id'],c['windows'])
    else:
        reps={f:next(w for c in real for w in c['windows'] if w['frames']==f) for f in FRAMES}
        for f in FRAMES:
            add('first',None,[reps[f]])
            for repeat in range(3):add('warmup',None,[reps[f]],repeat)
        for c in (real if group.startswith('r1-') else list(reversed(real))):add('formal',c['id'],c['windows'])
    return {'requests':requests,'calls':calls}

def prepare_plan(directory):
    data=read(REAL/'private/windows.json');provenance=read(REAL/'private/provenance.json')
    assert provenance['native_signatures']==native_signatures();by_case=defaultdict(list)
    cases=[];models={'baseline':{},'candidate':{}}
    for w in data['windows']:
        f=w['frames_padded'];old=REAL/'private'/f'full-{f}'/(w['key']+'.0.f32')
        row={'key':w['key'],'frames':f,'mel':w['mel'],'mel_sha256':w['mel_sha256'],'shape':w['output_shape'],
          'references':{'cpu':{'path':w['cpu'],'sha256':w['cpu_sha256']},'gpu':{'path':w['gpu'],'sha256':w['gpu_sha256']},
           'baseline':{'path':str(old),'sha256':sha(old)}}}
        assert sha(w['mel'])==w['mel_sha256']
        for ref in row['references'].values():assert sha(ref['path'])==ref['sha256']
        by_case[w['case_id']].append(row)
    for c in provenance['cases']:
        rows=by_case[c['id']];assert len(rows)==2 and rows[0]['frames']==800
        cases.append({'id':c['id'],'cohort':'real','windows':rows})
    assert Counter(w['frames'] for c in cases for w in c['windows'])=={800:6,400:3,500:1,700:2}
    synthetic=[]
    for f in FRAMES:
        source=ENCODERS[f];e=read(source/'evidence.json');new=directory/'prepared/models'/str(f);n=read(new/'evidence.json')
        for backend,path,evidence in [('baseline',source,e),('candidate',new,n)]:
            assert sha(path/'encoder.onnx')==evidence['model_sha256'] and sha(path/'encoder_contexts.bin')==evidence['context_sha256']
            models[backend][str(f)]={'source':str(path),'model_sha256':evidence['model_sha256'],'context_sha256':evidence['context_sha256']}
        ref_source=Path(e.get('source_directory',str(DEPLOY)))
        for label in ('zero','random'):
            mel=source/(label+'.input.f32');old=source/(label+'.0.output.f32');cpu=ref_source/'reference'/(label+'.embedding.f32')
            assert mel.exists() and old.exists() and cpu.exists()
            synthetic.append({'id':f'synthetic-{f}-{label}','cohort':'synthetic','windows':[{'key':f'S{f}-{label}','frames':f,
                'mel':str(mel),'mel_sha256':sha(mel),'shape':[f//100*13,2048],
                'references':{'cpu':{'path':str(cpu),'sha256':sha(cpu)},'baseline':{'path':str(old),'sha256':sha(old)}}}]})
    cases=synthetic+cases;groups={g:manifest(cases,g) for g in ('functional','r1-baseline','r1-candidate','r2-candidate','r2-baseline')}
    assert len(groups['functional']['requests'])==36 and all(len(groups[g]['requests'])==28 for g in groups if g!='functional')
    durable(directory/'private/plan.json',{'cases':cases,'models':models,'groups':groups,
        'source_windows_sha256':sha(REAL/'private/windows.json'),'native_signatures':provenance['native_signatures'],
        'public_plan_sha256':sha(ROOT/'experiments/encoder-optcall/plan.json')})

def assert_plan(directory,check_marker=True):
    plan=read(directory/'private/plan.json')
    if check_marker:
        marker=read(directory/'stages/prepare.json');assert marker['status']=='completed' and marker['plan_sha256']==sha(directory/'private/plan.json')
    verify_frozen_public_plan(plan['public_plan_sha256'])
    for options in plan['models'].values():
        for m in options.values():
            p=Path(m['source']);assert sha(p/'encoder.onnx')==m['model_sha256'] and sha(p/'encoder_contexts.bin')==m['context_sha256']
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(w['mel'])==w['mel_sha256']
            for ref in w['references'].values():assert sha(ref['path'])==ref['sha256']
    return plan

def verify_prepared(directory):
    plan=assert_plan(directory,False)
    from pack_encoder_optcall import tree_hashes
    for f,model in plan['models']['candidate'].items():
        p=Path(model['source']);e=read(p/'evidence.json');assert sha(p/'compiled/compiled.rai')==e['rai_sha256']
        for name,digests in e['kept_body_native_file_hashes'].items():
            assert tree_hashes(p/'compiled'/name)==digests and tree_hashes(Path(e['source'])/'compiled'/name)==digests
        assert tree_hashes(p/'compiled/frontend')==e['new_frontend_file_hashes']
    print(json.dumps({'status':'prepared_assets_revalidated_without_inference','shapes':4,'new_inference_calls':0}))

def shape_worker(directory,group,frames,fd):
    import numpy as np
    start=stamp();import onnxruntime as ort
    plan=read(directory/'private/plan.json');backend='candidate' if group=='functional' or group.endswith('candidate') else 'baseline'
    model=plan['models'][backend][str(frames)];folder=directory/'private'/group/str(frames);folder.mkdir()
    registered=[r for r in plan['groups'][group]['requests'] if r['frames']==frames]
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.enable_profiling=group=='functional';opts.profile_file_prefix=str(folder/'profile')
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    load=stamp();session=StrictSession(str(Path(model['source'])/'encoder.onnx'),sess_options=opts,
        providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[{'cache_dir':str(folder/'runtime')},{}])
    session.disable_fallback();loaded=stamp();c=Connection(fd);events=[];seq=0
    metadata={'pid':os.getpid(),'backend':backend,'frames':frames,'profile_enabled':opts.enable_profiling,
      'import_ms':(load[0]-start[0])/1e6,'session_load':span(load,loaded),'registered_request_ids':[r['request_id'] for r in registered],
      'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'clock':vars(time.get_clock_info('perf_counter')),
      'profiling_start_time_ns':session.get_profiling_start_time_ns() if opts.enable_profiling else None,
      'clock_samples':{'perf_ns':time.perf_counter_ns(),'realtime_ns':time.time_ns()},'accel_fdinfo':accel_fdinfo()}
    c.send(metadata)
    try:
        while True:
            msg=c.recv()
            if msg[0]=='counter':c.send(counter(folder,msg[1]));continue
            if msg[0]=='clock':c.send(stamp());continue
            if msg[0]=='finish':
                assert seq==len(registered);profile=session.end_profiling() if opts.enable_profiling else None
                report={'metadata':metadata,'events':events,'profile':profile};durable(folder/'events.json',report);c.send(report);break
            assert msg[0]=='run' and seq<len(registered);r=registered[seq];x=msg[1]
            assert x.shape==(1,128,frames) and x.dtype==np.float32
            a=stamp();y=session.run(None,{'mel':x})[0];b=stamp();c.send(y)
            events.append(dict(r,pid=os.getpid(),ort_run_ordinal=seq,session_run=span(a,b),response_shape=list(y.shape)));seq+=1
    finally:c.close()

def group_run(directory,group,runner):
    import numpy as np
    from wide_gemm_probe import context
    plan=read(directory/'private/plan.json');manifest_=plan['groups'][group]
    folder=directory/'private'/group;backend='candidate' if group=='functional' or group.endswith('candidate') else 'baseline'
    windows={w['key']:w for c in plan['cases'] for w in c['windows']};requests={r['request_id']:r for r in manifest_['requests']}
    arrays={k:np.fromfile(w['mel'],'<f4').reshape(1,128,w['frames']) for k,w in windows.items()}
    assert 'No hardware contexts running' in context(folder,'contexts-before-load')
    connections={};processes={};logs=[];ready={};snapshots=[];clock=[];calls=[];rows=[];worker={};exits={};success=False
    def counters(label):
        values={};label=f's{len(snapshots):03d}-'+label
        for f,c in connections.items():c.send(('counter',label));values[str(f)]=c.recv()
        snapshots.append({'label':label,'completed_requests':len(rows),'workers':values});return values
    try:
        for f in FRAMES:
            parent,child=socket.socketpair();log=(folder/f'worker-{f}.log').open('wb');logs.append(log);a=stamp()
            cmd=[sys.executable,'-B',runner,'shape-worker',directory,'--group',group,'--frames',f,'--fd',child.fileno()]
            p=subprocess.Popen(list(map(str,cmd)),pass_fds=(child.fileno(),),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes[f]=p;child.close();c=Connection(parent.detach());connections[f]=c;meta=c.recv();meta['spawn_to_ready']=span(a,stamp());ready[str(f)]=meta
            assert meta['registered_request_ids']==[r['request_id'] for r in manifest_['requests'] if r['frames']==f]
            assert meta['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            for _ in range(3):
                a=stamp();c.send(('clock',));w=c.recv();b=stamp();assert a[0]<=w[0]<=b[0]
                clock.append({'frames':f,'parent':span(a,b),'worker_perf_ns':w[0]})
        counters('before-all');phase=None
        for call in manifest_['calls']:
            if call['phase']!=phase:
                if phase is not None:counters('after-'+phase)
                phase=call['phase'];counters('before-'+phase)
            result=dict(call);out=[];parent_rows=[];prep=[];back=[];a=stamp()
            for rid in call['requests']:
                r=requests[rid];w=windows[r['window_key']];c=connections[r['frames']]
                t=stamp();x=np.require(arrays[r['window_key']],dtype=np.float32,requirements=['C']);u=stamp();prep.append(span(t,u))
                t=stamp();c.send(('run',x));y=c.recv();u=stamp();back.append(span(t,u));out.append(y)
                parent_rows.append(dict(r,parent_prepare=prep[-1],parent_backend=back[-1],output_shape=list(y.shape)))
            t=stamp();joined=np.concatenate(out,axis=0);u=stamp();end=stamp()
            result.update(total=span(a,end),prepare=prep,backend=back,join=span(t,u))
            assert np.isfinite(joined).all()
            for r,y in zip(parent_rows,out):
                w=windows[r['window_key']];assert list(y.shape)==w['shape'] and np.isfinite(y).all()
                cpu=np.fromfile(w['references']['cpu']['path'],'<f4').reshape(w['shape'])
                assert not np.any(np.all(y==0,axis=1)&np.any(cpu!=0,axis=1)) and not np.any(np.all(y==0,axis=0)&np.any(cpu!=0,axis=0))
                expected=Path(w['references']['baseline']['path']) if backend=='baseline' else (directory/'private/functional'/(w['key']+'.candidate.f32'))
                if group=='functional':
                    expected=directory/'private/functional'/(w['key']+'.candidate.f32')
                    if expected.exists():assert y.tobytes()==expected.read_bytes(),'Candidate repeat changed'
                    else:y.tofile(expected)
                else:assert y.tobytes()==expected.read_bytes(),'Backend output changed from frozen reference'
                r.update(output_file=str(expected),output_sha256=sha(expected));rows.append(r)
            target=folder/(call['call_id']+'.joined.f32');joined.tofile(target);result.update(output_file=target.name,output_sha256=sha(target))
            calls.append(result);durable(folder/'progress.json',{'phase':phase,'completed_calls':len(calls),'completed_requests':len(rows),'backend':backend})
        counters('after-'+phase);counters('after-all')
        for f,c in connections.items():c.send(('finish',));worker[str(f)]=c.recv()
        durable(folder/'events.json',{'status':'completed','backend':backend,'group':group,'profile_enabled':group=='functional',
          'ready':ready,'calls':calls,'requests':rows,'workers':worker,'counters':snapshots,'clock_checks':clock})
        success=True
    finally:
        for c in connections.values():
            try:c.close()
            except OSError:pass
        for f,p in processes.items():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=10)
            exits[str(f)]={'pid':p.pid,'returncode':p.returncode}
        for log in logs:log.close()
        durable(folder/'worker-exits.json',{'workers':exits,'group_reached_finish':success,'all_zero':len(exits)==4 and all(v['returncode']==0 for v in exits.values())})
    assert success and len(exits)==4 and all(v['returncode']==0 for v in exits.values())
    assert 'No hardware contexts running' in context(folder,'contexts-after-close')


def controller(directory,stage,control):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    before=model_processes();state={'status':'waiting_for_lock','stage':stage};durable(control/'result.json',state)
    def interrupted(signum,frame):raise TimeoutError('Outer deadline or TERM')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(2400)
    runtime=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python';cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
    def run(cmd,folder,space=6,rss=4,seconds=240):
        assert not folder.exists(),'Existing partial stage cannot be repeated automatically';folder.mkdir(parents=True)
        r=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],folder,
            {'memory_enforcement':'per-process AS plus aggregate sampled tree RSS','host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':seconds})
        assert r['exit_code']==0 and not r['remaining_processes'];return r
    def activated(cmd):return ['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',*cmd]
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            state['status']='running';durable(control/'result.json',state);(directory/'stages').mkdir(exist_ok=True);stage_marker=directory/'stages'/(stage+'.json')
            if stage=='prepare':
                assert not stage_marker.exists();launch=read(directory/'launch.json');prepared=directory/'prepared';recovered=False
                if (directory/'private/plan.json').exists():
                    previous=[p for p in (directory/'controllers').glob('prepare-*') if p!=control and (p/'result.json').exists()]
                    assert previous and any('stages/prepare.json.tmp' in read(p/'result.json').get('error','') for p in previous)
                    for old in previous:
                        if 'stages/prepare.json.tmp' not in read(old/'result.json').get('error',''):continue
                        for name in ('candidate-extract','pack-800','pack-400','pack-500','pack-700','plan'):
                            saved=read(old/name/'resources.json');assert saved['exit_code']==0 and not saved['remaining_processes']
                    recovered=True
                else:
                    run(activated([cpu,'-B',control/'packer.py','candidate','--candidate',launch['candidate'],'--portable',launch['portable'],'--output',prepared/'candidate-export']),control/'candidate-extract')
                    for f in FRAMES:run(activated([cpu,'-B',control/'packer.py','shape','--export',prepared/'candidate-export','--frames',f,'--output',prepared/'models'/str(f)]),control/('pack-'+str(f)))
                    run([cpu,'-B',control/'runner.py','prepare-plan',directory],control/'plan')
                run([cpu,'-B',control/'runner.py','verify-prepared',directory],control/'verify-prepared')
                durable(stage_marker,{'status':'completed','plan_sha256':sha(directory/'private/plan.json'),'new_inference_calls':0,'controller':str(control),'recovered_marker_without_repacking':recovered})
            elif stage in ('functional','measure'):
                run([cpu,'-B',control/'runner.py','verify-prepared',directory],control/'verify-inputs')
                plan=read(directory/'private/plan.json')
                if stage=='measure':
                    marker=read(directory/'stages/functional.json');assert marker['status']=='completed'
                    assert marker['events_sha256']==sha(directory/'private/functional/events.json')
                groups=['functional'] if stage=='functional' else ['r1-baseline','r1-candidate','r2-candidate','r2-baseline']
                completed=[]
                for group in groups:
                    folder=directory/'private'/group
                    if folder.exists():
                        saved=read(folder/'resources.json');assert saved['exit_code']==0 and not saved['remaining_processes']
                        assert read(folder/'events.json')['status']=='completed' and read(folder/'worker-exits.json')['all_zero']
                        completed.append(group);continue
                    run(activated([runtime,'-B',control/'runner.py','group',directory,'--group',group,'--control',control]),folder,12,8,360)
                    completed.append(group);durable(control/'progress.json',{'completed_groups':completed})
                marker={'status':'completed','groups':completed,'controller':str(control)}
                if stage=='functional':marker['events_sha256']=sha(directory/'private/functional/events.json')
                durable(stage_marker,marker)
            else:
                assert read(directory/'stages/functional.json')['status']=='completed'
                output=directory/'audits'/control.name
                run([cpu,'-B',control/'auditor.py',directory,output],control/'audit',6,4,240)
                durable(stage_marker,{'status':'completed','output':str(output),'controller':str(control)})
            state['status']='completed'
    except BaseException as e:traceback.print_exc();state.update(status='failed',error=f'{type(e).__name__}: {e}')
    finally:
        signal.alarm(0);state['production_model_processes_unchanged']=model_processes()==before;durable(control/'result.json',state)
    return 0 if state['status']=='completed' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('launch','controller','prepare-plan','verify-prepared','group','shape-worker'))
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--stage',choices=('prepare','functional','measure','audit'),default='prepare')
    p.add_argument('--candidate',type=Path);p.add_argument('--portable',type=Path);p.add_argument('--control',type=Path);p.add_argument('--group');p.add_argument('--frames',type=int,choices=FRAMES);p.add_argument('--fd',type=int)
    a=p.parse_args();os.umask(0o077)
    if a.directory is not None:a.directory=valid_dir(a.directory)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes()
        if a.directory is None:
            assert a.stage=='prepare' and a.candidate is not None and a.portable is not None
            d=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);(d/'private').mkdir(parents=True)
            durable(d/'launch.json',{'candidate':str(a.candidate.resolve()),'portable':str(a.portable.resolve()),
                'public_plan_sha256':sha(ROOT/'experiments/encoder-optcall/plan.json'),'budget':read(ROOT/'experiments/encoder-optcall/plan.json')['budget'],
                'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        else:d=a.directory
        control=d/'controllers'/(a.stage+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);control.mkdir(parents=True)
        for n,dest in [('scripts/run_encoder_optcall.py','runner.py'),('scripts/pack_encoder_optcall.py','packer.py'),('scripts/audit_encoder_optcall.py','auditor.py')]:shutil.copyfile(ROOT/n,control/dest)
        for n in SOURCES:
            dest=control/'sources'/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,dest)
        durable(control/'launch.json',{'stage':a.stage,'source_hashes':{n:sha(ROOT/n) for n in SOURCES},'startup_available_bytes':available(),
            'ordinary_AS_gib':6,'ordinary_tree_RSS_gib':4,'ordinary_deadline_s':240,'NPU_AS_gib':12,'NPU_tree_RSS_gib':8,'NPU_deadline_s':360,'outer_deadline_s':2400})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','timeout','--signal=TERM','2430s','python3','-B',control/'runner.py','controller',d,'--stage',a.stage,'--control',control]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >'+shlex.quote(str(control/'controller.log'))+' 2>&1'
        subprocess.run(['tmux','-L','asr-encoder-optcall','-f','/dev/null','new-session','-d','-s','opt-'+uuid.uuid4().hex[:6],shell],check=True)
        print(json.dumps({'run':str(d),'controller':str(control),'stage':a.stage}))
    elif a.action=='controller':return controller(a.directory,a.stage,a.control)
    elif a.action=='prepare-plan':prepare_plan(a.directory)
    elif a.action=='verify-prepared':verify_prepared(a.directory)
    elif a.action=='group':group_run(a.directory,a.group,a.control/'runner.py')
    else:shape_worker(a.directory,a.group,a.frames,a.fd)
if __name__=='__main__':sys.exit(main())
