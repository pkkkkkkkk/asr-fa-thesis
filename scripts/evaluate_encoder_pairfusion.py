"""Paired complete Encoder evaluation against the previous in120/out120 candidate."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

from project_config import ROOT,asset,load_config
from run_encoder_real_profile import LOCK,available,durable,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_pairfusion import BASE,IMPROVED,GIB,limits
from run_encoder_real_mel import ENCODERS
import run_encoder_optcall as original

FRAMES=(800,400,500,700)
REAL=ROOT/'results/encoder-real-mel/20261211T105235Z-03ba34'


def read(p):return json.loads(Path(p).read_text())


def prepare(directory):
    import numpy as np
    limits(6)
    build=Path(read(directory/'launch.json')['build'])
    assert read(build/'result.json')['status']=='completed'
    windows=read(REAL/'private/windows.json')['windows']
    old=read(IMPROVED/'private/plan.json')
    by_key={w['key']:w for c in old['cases'] for w in c['windows']}
    cases=[]
    for c in old['cases']:
        if c['cohort']!='real':continue
        rows=[]
        for w in c['windows']:
            rows.append({**w,'references':{**w['references'],'baseline':{
                'path':str(IMPROVED/'private/functional'/(w['key']+'.candidate.f32')),
                'sha256':sha(IMPROVED/'private/functional'/(w['key']+'.candidate.f32'))}}})
        cases.append({'id':c['id'],'cohort':'real','windows':rows})
    assert len(cases)==6 and Counter(w['frames'] for c in cases for w in c['windows'])=={800:6,400:3,500:1,700:2}
    models={k:{} for k in ('baseline','candidate')};synthetic=[]
    for f in FRAMES:
        for label,path in [('baseline',IMPROVED/'prepared/models'/str(f)),('candidate',build/'models'/str(f))]:
            e=read(path/'evidence.json')
            assert sha(path/'encoder.onnx')==e['model_sha256'] and sha(path/'encoder_contexts.bin')==e['context_sha256']
            models[label][str(f)]={'source':str(path),'model_sha256':e['model_sha256'],'context_sha256':e['context_sha256']}
        for label in ('zero','random'):
            key=f'S{f}-{label}';w=by_key[key]
            out=IMPROVED/'private/functional'/(key+'.candidate.f32')
            synthetic.append({'id':f'synthetic-{f}-{label}','cohort':'synthetic','windows':[
                {**w,'references':{**w['references'],'baseline':{'path':str(out),'sha256':sha(out)}}}]})
    allcases=synthetic+cases
    for c in allcases:
        for w in c['windows']:
            assert sha(w['mel'])==w['mel_sha256']
            for r in w['references'].values():assert sha(r['path'])==r['sha256']
    groups={g:original.manifest(allcases,g) for g in ('functional','r1-baseline','r1-candidate','r2-candidate','r2-baseline')}
    durable(directory/'private/plan.json',{'cases':allcases,'models':models,'groups':groups,
        'baseline_run':str(IMPROVED),'build':str(build),'build_manifest_sha256':sha(build/'build.json'),
        'source_real_windows_sha256':sha(REAL/'private/windows.json'),'count':read(build/'build.json')['count']})


def worker(directory):
    limits(12);before=model_processes();state={'status':'running','completed':[],'services_before':before}
    runtime=asset(load_config(),'npu_runtime_root')
    cpu=runtime/'venv/bin/python';npu=runtime/'ryzen-1.9.0-venv/bin/python'
    def run(cmd,target,space,rss,deadline):
        target.mkdir(parents=True)
        result=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],target,
            {'memory_enforcement':'Per-process AS and aggregate sampled RSS; GPU memory not used',
             'host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':deadline})
        assert result['exit_code']==0,str(target)
        return result
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            run([cpu,'-B',directory/'evaluator.py','prepare',directory],directory/'prepare',6,4,240)
            state['completed'].append('prepare');durable(directory/'result.json',state)
            for group in ('functional','r1-baseline','r1-candidate','r2-candidate','r2-baseline'):
                cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',npu,'-B',directory/'evaluator.py','group',directory,'--group',group]
                run(cmd,directory/'private'/group,12,8,360)
                state['completed'].append(group);durable(directory/'result.json',state)
            state['status']='completed'
    except BaseException as exc:traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state.update(services_after=model_processes(),services_unchanged=before==model_processes())
        durable(directory/'result.json',state)
    return int(state['status']!='completed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['launch','worker','prepare','group','shape-worker'])
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--build',type=Path)
    p.add_argument('--group');p.add_argument('--frames',type=int);p.add_argument('--fd',type=int)
    a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes() and read(a.build/'result.json')['status']=='completed'
        d=BASE/('eval-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);(d/'private').mkdir(parents=True)
        shutil.copyfile(__file__,d/'evaluator.py')
        sources=['scripts/evaluate_encoder_pairfusion.py','scripts/run_encoder_optcall.py','scripts/run_encoder_latency.py',
            'scripts/run_encoder_pairfusion.py','scripts/build_encoder_pairfusion.py','scripts/run_encoder_c1.py',
            'scripts/encoder_optaudit_stats.py','experiments/encoder-pairfusion/plan.json']
        for name in sources:
            out=d/'sources'/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,out)
        durable(d/'launch.json',{'build':str(a.build.resolve()),'source_hashes':{n:sha(ROOT/n) for n in sources},
            'baseline_run':str(IMPROVED),'complete_boundary':'Ready CPU FP32 Mel through both Encoder windows to CPU concatenated embedding',
            'scope':'148 window calls; candidate functional profiles separate; two AB/BA unprofiled rounds, first/warmup excluded',
            'expected_calls':148,'count':read(a.build/'build.json')['count']})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
            'timeout','--signal=TERM','2400s','python3','-B',d/'evaluator.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','encoder-pairfusion','-f','/dev/null','new-session','-d','-s','eval-'+uuid.uuid4().hex[:6],shell],check=True)
        print(d)
    elif a.action=='worker':return worker(a.directory)
    elif a.action=='prepare':prepare(a.directory)
    elif a.action=='group':original.group_run(a.directory,a.group,Path(__file__))
    else:original.shape_worker(a.directory,a.group,a.frames,a.fd)


if __name__=='__main__':sys.exit(main())
