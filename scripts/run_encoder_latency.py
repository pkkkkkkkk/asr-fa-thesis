#!/usr/bin/env python3
"""Bounded server-only Encoder latency attribution; launch requires scheduled approval."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import fcntl
import hashlib
import inspect
import json
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
import os
from pathlib import Path
import re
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

BASE=ROOT/'results/encoder-latency'
REAL=ROOT/'results/encoder-real-mel/20261211T105235Z-03ba34'
OLD=ROOT/'results/encoder-call-cost/20261211T135540Z-758408'
FRAMES=(800,400,500,700)
GIB=1024**3
VERSION='latency-probe-v1'
SOURCES=['scripts/run_encoder_latency.py','scripts/audit_encoder_latency.py',
 'scripts/run_encoder_real_profile.py','scripts/run_encoder_c1.py','scripts/run_encoder_real_mel.py',
 'scripts/project_config.py','scripts/wide_gemm_probe.py','npu/activate_npu.sh']

def read(p):return json.loads(Path(p).read_text())
def stamp():return [time.perf_counter_ns(),time.process_time_ns()]
def span(a,b):return {'start_ns':a[0],'end_ns':b[0],'process_cpu_ns':b[1]-a[1]}
def timed(trace,label,fn):
    a=stamp();value=fn();b=stamp();trace[label]=span(a,b);return value

def send_probe(c,value,trace,label):
    c._check_closed();c._check_writable()
    raw=timed(trace,label+'_serialize',lambda:ForkingPickler.dumps(value))
    trace[label+'_payload_bytes']=len(raw)
    timed(trace,label+'_send',lambda:c._send_bytes(raw))

def recv_probe(c,trace,label):
    c._check_closed();c._check_readable()
    raw=timed(trace,label+'_receive',c._recv_bytes)
    trace[label+'_payload_bytes']=raw.getbuffer().nbytes
    return timed(trace,label+'_deserialize',lambda:ForkingPickler.loads(raw.getbuffer()))

def event_manifest(run_id,cases,group):
    requests=[];calls=[];sequences=Counter()
    def add_call(phase,mode,round_id,case,rows):
        call_id=f'{run_id}-{group}-{len(calls):03d}'
        call={'call_id':call_id,'phase':phase,'mode':mode,'round':round_id,'case_id':case,'requests':[]}
        for wi,w in enumerate(rows):
            f=w['frames'];rid=f'{call_id}-w{wi}';seq=sequences[f];sequences[f]+=1
            r={'request_id':rid,'call_id':call_id,'phase':phase,'mode':mode,'round':round_id,
               'frames':f,'worker_seq':seq,'window_index':wi,'window_key':w['key'],'case_id':case}
            requests.append(r);call['requests'].append(rid)
        calls.append(call)
    reps={f:next(w for c in cases for w in c['windows'] if w['frames']==f) for f in FRAMES}
    for f in FRAMES:
        add_call('first','P' if group=='diagnostic' else 'A',0,None,[reps[f]])
        for _ in range(3):add_call('warmup','P' if group=='diagnostic' else 'A',0,None,[reps[f]])
    if group=='diagnostic':
        for c in cases:add_call('formal','P',1,c['id'],c['windows'])
    else:
        for phase in ('formal','control'):
            for r,modes in [(1,('A','B')),(2,('B','A'))]:
                order=cases if r==1 else list(reversed(cases))
                for mode in modes:
                    for c in order:add_call(phase,mode,r,c['id'],c['windows'])
    return {'requests':requests,'calls':calls}

def prepare(directory):
    import onnx
    windows=read(REAL/'private/windows.json')['windows'];provenance=read(REAL/'private/provenance.json')
    assert provenance['native_signatures']==native_signatures()
    old=read(OLD/'private/plan.json');by_case=defaultdict(list)
    for w in windows:
        f=w['frames_padded'];assert sha(Path(w['mel']))==w['mel_sha256']
        gold=REAL/'private'/f'full-{f}'/(w['key']+'.0.f32')
        assert sha(gold)==read(REAL/'private'/f'full-{f}'/'evidence.json')['cases'][w['key']]['runs'][0]['sha256']
        by_case[w['case_id']].append({'key':w['key'],'frames':f,'mel':w['mel'],'mel_sha256':w['mel_sha256'],
            'expected':str(gold),'expected_sha256':sha(gold),'shape':w['output_shape'],
            'cpu':w['cpu'],'cpu_sha256':w['cpu_sha256']})
    cases=[]
    for c in old['cases']:
        rows=by_case[c['id']];assert len(rows)==2 and rows[0]['frames']==800
        assert all(rows[i]['mel']==c['windows'][i]['mel'] for i in range(2))
        cases.append({'id':c['id'],'windows':rows})
    assert Counter(w['frames'] for c in cases for w in c['windows'])=={800:6,400:3,500:1,700:2}
    model_map={}
    for f,source in ENCODERS.items():
        e=read(source/'evidence.json');assert sha(source/'encoder.onnx')==e['model_sha256'] and sha(source/'encoder_contexts.bin')==e['context_sha256']
        m=onnx.load(source/'encoder.onnx',load_external_data=False);nodes=[]
        for n in m.graph.node:
            if n.op_type!='EPContext':continue
            attrs={a.name:a for a in n.attribute};i=attrs['index'].i
            stage='frontend' if i<f//100 else ('transformer' if i<f//100+24 else 'projection')
            nodes.append({'index':i,'name':n.name,'stage':stage,'inputs':list(n.input),'outputs':list(n.output)})
        assert sorted(n['index'] for n in nodes)==list(range(f//100+25))
        model_map[str(f)]={'source':str(source),'model_sha256':e['model_sha256'],
            'context_sha256':e['context_sha256'],'nodes':nodes}
    run_id=read(directory/'launch.json')['run_id']
    plan={'cases':cases,'models':model_map,'source_windows_sha256':sha(REAL/'private/windows.json'),
        'source_plan_sha256':sha(OLD/'private/plan.json'),'native_signatures':provenance['native_signatures'],
        'groups':{g:event_manifest(run_id,cases,g) for g in ('main','diagnostic')}}
    assert len(plan['groups']['main']['requests'])==112 and len(plan['groups']['diagnostic']['requests'])==28
    durable(directory/'private/plan.json',plan)

def accel_fdinfo():
    result=[]
    for entry in Path('/proc/self/fd').iterdir():
        try:
            target=os.readlink(entry)
            if '/dev/accel/' not in target:continue
            data=Path('/proc/self/fdinfo',entry.name).read_text()
            result.append({'fd':int(entry.name),'target':target,'drm_engine_fields':[x for x in data.splitlines() if x.startswith('drm-engine-')], 'fdinfo':data})
        except OSError:pass
    return {'devices':result,'engine_counter_available':any(r['drm_engine_fields'] for r in result)}

def counter(folder,label):
    from wide_gemm_probe import context
    a=time.perf_counter_ns();text=context(folder,label);b=time.perf_counter_ns()
    values=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',text)]
    assert values and all(x==y for x,y in values)
    return {'pid':os.getpid(),'sample_start_ns':a,'sample_end_ns':b,'submitted':sum(x for x,y in values),
        'completed':sum(y for x,y in values),'contexts':len(values),'snapshot':label+'.txt'}

def shape_worker(directory,group,frames,fd):
    import numpy as np
    begin=stamp();import onnxruntime as ort
    folder=directory/'private'/group/str(frames);folder.mkdir()
    plan=read(directory/'private/plan.json');schedule=[r for r in plan['groups'][group]['requests'] if r['frames']==frames]
    by_key={w['key']:w for c in plan['cases'] for w in c['windows']}
    controls={k:np.fromfile(w['expected'],'<f4').reshape(w['shape']) for k,w in by_key.items() if w['frames']==frames}
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    options.enable_profiling=group=='diagnostic';options.profile_file_prefix=str(folder/'profile')
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    load_start=stamp();session=StrictSession(str(ENCODERS[frames]/'encoder.onnx'),sess_options=options,
        providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[{'cache_dir':str(folder/'runtime')},{}])
    session.disable_fallback();load_end=stamp();c=Connection(fd);events=[];next_seq=0;run_ordinal=0
    metadata={'pid':os.getpid(),'frames':frames,'library_and_control_import':span(begin,load_start),
        'session_load':span(load_start,load_end),'profile_enabled':options.enable_profiling,
        'clock':vars(time.get_clock_info('perf_counter')),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'registered_request_ids':[r['request_id'] for r in schedule],
        'profiling_start_time_ns':session.get_profiling_start_time_ns() if options.enable_profiling else None,
        'accel_fdinfo':accel_fdinfo(),'clock_samples':{'perf_ns':time.perf_counter_ns(),'monotonic_ns':time.monotonic_ns(),'realtime_ns':time.time_ns()}}
    c.send(metadata)
    try:
        while True:
            expected=schedule[next_seq] if next_seq<len(schedule) else None
            # Command/control traffic remains on the original Connection API.
            if expected is not None and expected['mode'] in ('B','P'):
                trace={};message=recv_probe(c,trace,'request')
            else:trace={};message=c.recv()
            cmd=message[0]
            if cmd=='clock':c.send(stamp());continue
            if cmd=='counter':c.send(counter(folder,message[1]));continue
            if cmd=='finish':
                assert next_seq==len(schedule)
                profile=session.end_profiling() if options.enable_profiling else None
                durable(folder/'events.json',{'metadata':metadata,'events':events,'profile':profile,'accel_fdinfo_after':accel_fdinfo()})
                c.send({'events':events,'profile':profile,'requests_completed':next_seq});break
            assert cmd=='run' and expected is not None
            x=message[1];assert x.shape==(1,128,frames) and x.dtype==np.float32
            event=dict(expected,pid=os.getpid(),trace=trace)
            if expected['mode'] in ('B','P'):
                if expected['phase']=='control':y=timed(trace,'cached_output_lookup',lambda:controls[expected['window_key']])
                else:
                    event['ort_run_ordinal']=run_ordinal;run_ordinal+=1
                    y=timed(trace,'session_run',lambda:session.run(None,{'mel':x})[0])
                send_probe(c,y,trace,'response')
            else:
                # Original unprofiled path and payload: recv -> session.run -> send ndarray.
                y=controls[expected['window_key']] if expected['phase']=='control' else session.run(None,{'mel':x})[0]
                c.send(y)
                if expected['phase']!='control':event['ort_run_ordinal']=run_ordinal;run_ordinal+=1
            event['response_shape']=list(y.shape);events.append(event);next_seq+=1
    finally:c.close()


def group_run(directory,group):
    import numpy as np
    from wide_gemm_probe import context
    folder=directory/'private'/group;plan=read(directory/'private/plan.json');manifest=plan['groups'][group]
    assert 'No hardware contexts running' in context(folder,'contexts-before-load')
    windows={w['key']:w for c in plan['cases'] for w in c['windows']}
    arrays={k:np.fromfile(w['mel'],'<f4').reshape(1,128,w['frames']) for k,w in windows.items()}
    expected={k:Path(w['expected']).read_bytes() for k,w in windows.items()}
    requests={r['request_id']:r for r in manifest['requests']};connections={};processes={};logs=[];ready={};call_events=[];request_events=[]
    snapshots=[];worker_events={};phase=None;clock_checks=[];exit_codes={};success=False
    def counters(label):
        values={};file_label=f's{len(snapshots):03d}-'+label
        for f,c in connections.items():c.send(('counter',file_label));values[str(f)]=c.recv()
        snapshots.append({'label':label,'file_label':file_label,'completed_requests':len(request_events),'workers':values});return values
    try:
        for f in FRAMES:
            parent,child=socket.socketpair();log=(folder/f'worker-{f}.log').open('wb');logs.append(log);start=stamp()
            cmd=[sys.executable,'-B',directory/'runner.py','shape-worker',directory,'--group',group,'--frames',str(f),'--fd',str(child.fileno())]
            process=subprocess.Popen(list(map(str,cmd)),pass_fds=(child.fileno(),),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes[f]=process;child.close();c=Connection(parent.detach());connections[f]=c
            metadata=c.recv();metadata['spawn_to_ready']=span(start,stamp());ready[str(f)]=metadata
            assert metadata['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            registered=[r['request_id'] for r in manifest['requests'] if r['frames']==f]
            assert metadata['registered_request_ids']==registered
        for f,c in connections.items():
            for _ in range(9):
                a=stamp();c.send(('clock',));w=c.recv();b=stamp();assert a[0]<=w[0]<=b[0]
                clock_checks.append({'frames':f,'parent':span(a,b),'worker_perf_ns':w[0],'offset_lower_ns':a[0]-w[0],'offset_upper_ns':b[0]-w[0]})
        counters('before-first')
        for call_index,call in enumerate(manifest['calls']):
            if call['phase']!=phase:
                if phase is not None:counters('after-'+phase)
                phase=call['phase'];counters('before-'+phase)
            # Per-request diagnostics counters are outside every measured call.
            pre={}
            if group=='diagnostic' and phase=='formal':
                for rid in call['requests']:
                    r=requests[rid];c=connections[r['frames']];c.send(('counter',rid+'-before'));pre[rid]=c.recv()
            result=dict(call,requests=[]);parts=[];prep=[];backend=[]
            call_start=stamp()
            for rid in call['requests']:
                r=requests[rid];c=connections[r['frames']];x=arrays[r['window_key']];trace={}
                a=stamp();value=np.require(x,dtype=np.float32,requirements=['C']);b=stamp();prep.append(span(a,b))
                a=stamp()
                if call['mode'] in ('B','P'):
                    send_probe(c,('run',value),trace,'request');y=recv_probe(c,trace,'response')
                else:c.send(('run',value));y=c.recv()
                b=stamp();backend.append(span(a,b));parts.append(y)
                event=dict(r,trace=trace,parent_backend=backend[-1],parent_prepare=prep[-1],output_shape=list(y.shape))
                request_events.append(event);result['requests'].append(rid)
            join_start=stamp();joined=np.concatenate(parts,axis=0);join_end=stamp();call_end=stamp()
            result.update(total=span(call_start,call_end),prepare=prep,backend=backend,join=span(join_start,join_end))
            # Validation and file IO occur strictly after the measured boundary.
            gold=b''.join(expected[requests[rid]['window_key']] for rid in call['requests'])
            assert joined.tobytes()==gold and np.isfinite(joined).all()
            for y,rid in zip(parts,call['requests']):
                w=windows[requests[rid]['window_key']];assert list(y.shape)==w['shape']
                cpu=np.fromfile(w['cpu'],'<f4').reshape(w['shape'])
                assert not np.any(np.all(y==0,axis=1)&np.any(cpu!=0,axis=1))
                assert not np.any(np.all(y==0,axis=0)&np.any(cpu!=0,axis=0))
            output=folder/(call['call_id']+'.f32');joined.tofile(output)
            result.update(output_file=output.name,output_sha256=sha(output),finite_shape_bytes_missing_row_column_checks=True)
            if pre:
                result['xrt_request_intervals']={}
                for rid in call['requests']:
                    r=requests[rid];c=connections[r['frames']];c.send(('counter',rid+'-after'));post=c.recv()
                    assert post['pid']==pre[rid]['pid'] and post['completed']-pre[rid]['completed']==r['frames']//100+25
                    result['xrt_request_intervals'][rid]={'before':pre[rid],'after':post,
                        'scope':'worker PID cumulative counters; before/after snapshots outside timed call; first and tail serial on distinct workers'}
            call_events.append(result)
            durable(folder/'progress.json',{'group':group,'completed_calls':len(call_events),'completed_requests':len(request_events),'phase':phase,'mode':call['mode']})
        counters('after-'+phase)
        for f,c in connections.items():c.send(('finish',));worker_events[str(f)]=c.recv()
        assert len({r['request_id'] for r in request_events})==len(manifest['requests'])
        durable(folder/'events.json',{'version':VERSION,'group':group,'profiling_enabled':group=='diagnostic',
            'ready':ready,'calls':call_events,'requests':request_events,'workers':worker_events,'counters':snapshots,
            'clock':vars(time.get_clock_info('perf_counter')),'clock_checks':clock_checks,'status':'completed'})
        success=True
    finally:
        for c in connections.values():
            try:c.close()
            except OSError:pass
        for f,p in processes.items():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=10)
            exit_codes[str(f)]={'pid':p.pid,'returncode':p.returncode}
        for log in logs:log.close()
        durable(folder/'worker-exits.json',{'workers':exit_codes,'all_zero':all(v['returncode']==0 for v in exit_codes.values()),'group_reached_finish':success})
    assert success and len(exit_codes)==4 and all(v['returncode']==0 for v in exit_codes.values()),'Worker exit failed'
    assert 'No hardware contexts running' in context(folder,'contexts-after-close')


def selftest(directory):
    """No model imports: protocol and dual-end request registration with synthetic arrays."""
    import numpy as np
    directory.mkdir(parents=True,exist_ok=False)
    a,b=socket.socketpair();left=Connection(a.detach());right=Connection(b.detach());trace={}
    value=np.arange(128*400,dtype=np.float32).reshape(1,128,400)
    # Concurrent peer is required because the test payload exceeds a socket buffer.
    import threading
    got=[]
    def peer():got.append(recv_probe(right,trace,'rx'));right.send(('ok',got[-1][1]))
    thread=threading.Thread(target=peer);thread.start()
    send_probe(left,('run',value),trace,'tx');reply=left.recv();thread.join(timeout=5)
    assert not thread.is_alive() and reply[0]=='ok' and np.array_equal(reply[1],value)
    assert bytes(ForkingPickler.dumps(('run',value)))==bytes(ForkingPickler.dumps(got[0]))
    left.close();right.close()
    fake=[{'id':f'C{i}','windows':[{'key':f'{i}a','frames':800},{'key':f'{i}b','frames':[400,400,400,500,700,700][i]}]} for i in range(6)]
    for g,total in [('main',112),('diagnostic',28)]:
        m=event_manifest('synthetic',fake,g);assert len(m['requests'])==total
        assert len({r['request_id'] for r in m['requests']})==total
        assert all([r['worker_seq'] for r in m['requests'] if r['frames']==f]==list(range(sum(r['frames']==f for r in m['requests']))) for f in FRAMES)
    overhead=[]
    for _ in range(10000):
        q=time.perf_counter_ns();stamp();overhead.append(time.perf_counter_ns()-q)
    durable(directory/'summary.json',{'status':'passed_no_model_synthetic_protocol_selftest','version':VERSION,
        'model_loaded':False,'npu_inference_calls':0,'synthetic_shape':[1,128,400],
        'probe_payload_equal_to_original':True,'request_registration_counts':{'main':112,'diagnostic':28},
        'stamp_mean_ns':sum(overhead)/len(overhead),'stamp_max_ns':max(overhead),
        'connection_send_source':inspect.getsource(Connection.send),'connection_recv_source':inspect.getsource(Connection.recv)})
    print(json.dumps({'status':'passed_no_model_synthetic_protocol_selftest','output':str(directory.relative_to(ROOT))}))


def worker(directory):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    before=model_processes();state={'status':'waiting_for_lock'};durable(directory/'result.json',state)
    def deadline(signum,frame):raise TimeoutError('1200 second outer deadline')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(1200)
    cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python';runtime=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
    def run(cmd,tag,space,rss,seconds):
        folder=directory/'private'/tag;folder.mkdir();state['phase']=tag;durable(directory/'result.json',state)
        result=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],folder,
            {'memory_enforcement':'per-process AS plus aggregate sampled descendant RSS; no cgroup claim',
             'host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':seconds})
        assert result['exit_code']==0 and not result['remaining_processes'],tag+' failed'
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            run([cpu,'-B',directory/'runner.py','prepare',directory],'prepare',6,4,120)
            for group in ('main','diagnostic'):
                command=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime,'-B',directory/'runner.py','group',directory,'--group',group]
                run(command,group,12,8,300)
            run([cpu,'-B',directory/'auditor.py',directory],'audit',6,4,180)
            state['status']='completed_latency_attribution'
    except BaseException as exc:
        traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        signal.alarm(0);state['production_model_processes_unchanged']=model_processes()==before;durable(directory/'result.json',state)
    return 0 if state['status']=='completed_latency_attribution' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('launch','worker','prepare','group','shape-worker','selftest'))
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--group',choices=('main','diagnostic'));p.add_argument('--frames',type=int,choices=FRAMES);p.add_argument('--fd',type=int)
    a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.directory is not None:
        a.directory=a.directory.resolve();assert a.directory.is_relative_to(BASE.resolve())
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes()
        d=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);(d/'private').mkdir(parents=True)
        shutil.copyfile(__file__,d/'runner.py');shutil.copyfile(ROOT/'scripts/audit_encoder_latency.py',d/'auditor.py')
        for name in SOURCES:
            target=d/'sources'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
        durable(d/'launch.json',{'version':VERSION,'run_id':uuid.uuid4().hex,'source_hashes':{n:sha(ROOT/n) for n in SOURCES},
            'baseline_run':str(OLD.relative_to(ROOT)),'real_mel_source':str(REAL.relative_to(ROOT)),
            'inference_window_budget':92,'main_inference_windows':64,'diagnostic_inference_windows':28,
            'main_control_windows_without_inference':48,'expected_xrt_completed':2887,
            'round_modes':[['A','B'],['B','A']],'baseline_path':'original Connection.send/recv, original (run,ndarray) payload',
            'probe_path':'same ForkingPickler and Connection byte methods with wall/process CPU stamps; profile disabled',
            'control_scope':'same input/output bytes and shapes; cached output lookup; not a recoverable-cost measurement',
            'logical_cpus':2,'startup_available_gib':16,'host_reserve_gib':8,'per_process_as_gib':{'cpu':6,'npu':12},
            'sampled_tree_rss_stop_gib':{'cpu':4,'npu':8},'child_deadline_s':{'prepare':120,'npu':300,'audit':180},'outer_deadline_s':1200,
            'os_file_cache_cleared':False,'boundary':'ready CPU F32 Mel -> concatenated CPU F32 embeddings including return/readback',
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
            'timeout','--signal=TERM','1230s','python3','-B',d/'runner.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-encoder-latency','-f','/dev/null','new-session','-d','-s','latency-'+uuid.uuid4().hex[:6],shell],check=True)
        print(d)
    elif a.action=='worker':return worker(a.directory)
    elif a.action=='prepare':prepare(a.directory)
    elif a.action=='group':group_run(a.directory,a.group)
    elif a.action=='shape-worker':shape_worker(a.directory,a.group,a.frames,a.fd)
    else:selftest(a.directory)
if __name__=='__main__':sys.exit(main())
