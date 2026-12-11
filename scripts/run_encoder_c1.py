#!/usr/bin/env python3
"""Detached C1 tasks with address-space, aggregate RSS, CPU and time budgets."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
import resource
import shlex
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_npu import validate_m2, DEFAULT_EXPORT
from run_encoder_real_profile import durable, sha, available, model_processes, LOCK

BASE = ROOT/'results/encoder-c1'
POLICY = ROOT/'configs/encoder-c1-policy.json'
SOURCES = ['scripts/run_encoder_c1.py','npu/asr_encoder/c1.py','configs/encoder-c1-policy.json',
    'scripts/check_encoder_npu.py',
    'scripts/check_encoder_c1.py',
    'scripts/run_encoder_npu.py','scripts/run_encoder_real_profile.py','scripts/run_encoder_reference.py',
    'scripts/project_config.py','npu/check_asr_encoder_npu.py','npu/asr_encoder/diagnostics.py',
    'npu/activate_npu.sh','configs/encoder-npu-policy.json']


def group_path():
    if os.environ.get('THESIS_C1_SUPERVISED') == '1':
        assert len(os.sched_getaffinity(0)) <= 2
        address_gib = int(os.environ.get('THESIS_EXPERIMENT_AS_GIB','6'))
        assert address_gib in (6,12)
        assert resource.getrlimit(resource.RLIMIT_AS) == (address_gib*1024**3,address_gib*1024**3)
        return None
    rel = next(s.split(':',2)[2] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    group = Path('/sys/fs/cgroup')/rel.lstrip('/')
    assert int((group/'memory.max').read_text()) == 6*1024**3
    assert (group/'memory.swap.max').read_text().strip() == '0'
    quota,period = map(int,(group/'cpu.max').read_text().split())
    assert quota <= 2*period
    return group


def descendants(root_pid):
    rows = {}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            fields = (p/'stat').read_text().rsplit(')',1)[1].split()
            rows[int(p.name)] = {'ppid':int(fields[1]), 'pgid':int(fields[2]),
                'state':fields[0], 'start':fields[19], 'rss':int(fields[21])*os.sysconf('SC_PAGE_SIZE')}
        except (OSError,ValueError,IndexError): pass
    ids = {root_pid}
    while True:
        expanded = ids | {pid for pid,r in rows.items() if r['ppid'] in ids or r['pgid'] == root_pid}
        if expanded == ids: break
        ids = expanded
    return {pid:rows[pid] for pid in ids if pid in rows and rows[pid]['state'] != 'Z'}


def still_owned(seen):
    alive = {}
    for pid,expected in seen.items():
        try:
            fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            if fields[19] == expected['start'] and fields[0] != 'Z': alive[pid] = expected
        except (OSError,IndexError): pass
    return alive


def guarded(command, directory, policy):
    group = group_path(); start = time.monotonic(); child = None; seen = {}
    report = {'status':'running','command':list(map(str,command)), 'peak_sampled_bytes':0,
              'enforcement':policy['memory_enforcement'], 'logical_cpus':sorted(os.sched_getaffinity(0)),
              'min_host_available_bytes':available()}
    try:
        with (directory/'child.log').open('wb') as log, (directory/'resources.jsonl').open('w') as trace:
            child = subprocess.Popen(list(map(str,command)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while True:
                tree = descendants(child.pid)
                seen.update(tree)
                current = sum(r['rss'] for r in tree.values()) if group is None else int((group/'memory.current').read_text())
                avail = available()
                report['peak_sampled_bytes'] = max(report['peak_sampled_bytes'],current)
                report['min_host_available_bytes'] = min(report['min_host_available_bytes'],avail)
                report['memory_peak_bytes'] = report['peak_sampled_bytes'] if group is None else int((group/'memory.peak').read_text())
                report['memory_events'] = {} if group is None else {k:int(v) for k,v in (s.split() for s in (group/'memory.events').read_text().splitlines())}
                report['elapsed_s'] = time.monotonic()-start
                trace.write(json.dumps({'elapsed_s':report['elapsed_s'],'sampled_memory_bytes':current,'host_available_bytes':avail,'processes':tree})+'\n')
                trace.flush(); os.fsync(trace.fileno()); durable(directory/'resources.json',report)
                if child.poll() is not None: break
                if avail < policy['host_reserve_gib']*1024**3: raise RuntimeError('Host reserve breached')
                if report['memory_events'].get('max',0): raise RuntimeError('Cgroup memory limit event')
                if group is None and current > policy['rss_stop_gib']*1024**3: raise RuntimeError('Aggregate sampled RSS stop threshold')
                if report['elapsed_s'] > policy['child_timeout_s']: raise TimeoutError('C1 child deadline')
                time.sleep(0.25)
            report.update(exit_code=child.returncode,status='finished')
    except BaseException as exc:
        report.update(status='stopped',stop_reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            child.wait(timeout=15)
        if child is not None:
            report['exit_code'] = child.returncode
            remaining = still_owned(seen)
            for pid in remaining:
                try: os.kill(pid,signal.SIGTERM)
                except ProcessLookupError: pass
            deadline = time.monotonic()+10
            while still_owned(seen) and time.monotonic() < deadline: time.sleep(0.1)
            report['remaining_processes'] = still_owned(seen)
        report['elapsed_s'] = time.monotonic()-start
        durable(directory/'resources.json',report)
        assert not report.get('remaining_processes'), 'Own descendant cleanup incomplete'
    return report


def worker(args):
    if os.environ.get('THESIS_C1_SUPERVISED') == '1':
        os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:2]))
        resource.setrlimit(resource.RLIMIT_AS,(6*1024**3,6*1024**3))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    policy = json.loads(POLICY.read_text()); directory = args.directory
    result = {'status':'running','phase':args.phase}; before = model_processes()
    durable(directory/'result.json',result)
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            group_path()
            assert not before and available() >= policy['startup_available_gib']*1024**3
            config = load_config(); m2,artifacts = validate_m2(DEFAULT_EXPORT,config)
            manifest = {'m2_artifacts':artifacts,'m2_result_sha256':sha(DEFAULT_EXPORT/'result.json'),
                'source_weights':m2['model'], 'services_before':before,
                'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                'sources':{n:sha(ROOT/n) for n in SOURCES},
                'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
            for n in SOURCES:
                target = directory/'sources'/n; target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/n,target)
            if args.model:
                contract = json.loads((args.model.parent/'diagnostic.json').read_text())
                assert contract['candidate'] == 'C1' and sha(args.model) == contract['model_sha256']
                manifest.update(model_sha256=sha(args.model),diagnostic_sha256=sha(args.model.parent/'diagnostic.json'))
                for case in contract['cases']:
                    for k in ('input','expected'): assert sha(Path(case[k])) == case[k+'_sha256']
            durable(directory/'manifest.json',manifest)
            # Preserve the legacy policy unchanged: C1 explicitly requests diagnostic-only distances.
            shutil.copyfile(ROOT/'configs/encoder-npu-policy.json',directory/'policy.json')
            if args.phase == 'compile':
                command = ['/bin/bash','-c','source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
                    asset(config,'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python','-B',ROOT/'npu/check_asr_encoder_npu.py',
                    '--phase','compile','--run-dir',directory,'--export-dir',DEFAULT_EXPORT,'--model',args.model,
                    '--data-storage',args.data_storage,'--study','c1-conv100-20261205']
            else:
                # Do not resolve a venv python symlink to the system interpreter.
                raw = json.loads(Path(config['_file']).read_text())['paths']['npu_export_python']
                python = Path(os.path.expandvars(raw)).expanduser()
                if not python.is_absolute(): python = ROOT/python
                command = [python.absolute(),'-B',Path(__file__).resolve(),'_compute',
                           '--phase',args.phase,'--directory',directory]
                if args.target: command += ['--target',args.target]
            resources = guarded(command,directory,policy)
            result['child_exit_code'] = resources['exit_code']
            assert resources['exit_code'] == 0, 'Child failed; preserved child.log and worker evidence'
            result['status'] = 'completed'
    except BaseException as exc:
        traceback.print_exc(); result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        resources_path = directory/'resources.json'
        if resources_path.exists():
            result['child_exit_code'] = json.loads(resources_path.read_text()).get('exit_code')
        result['services_after'] = model_processes(); result['services_unchanged'] = result['services_after'] == before
        durable(directory/'result.json',result)
    return 0 if result['status'] == 'completed' else 1


def launch(args):
    policy = json.loads(POLICY.read_text())
    assert available() >= policy['startup_available_gib']*1024**3 and not model_processes()
    if args.phase == 'compile':
        assert args.model and json.loads((args.model.parent/'result.json').read_text())['status'] == 'completed'
    if args.phase == 'audit': assert args.target and (args.target/'result.json').exists()
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    directory = BASE/(args.phase+'-'+tag); directory.mkdir(parents=True,mode=0o700)
    unit = 'asr-c1-'+tag.lower()
    durable(directory/'launch.json',{'phase':args.phase,'unit':unit,'policy':policy,
        'model':str(args.model) if args.model else None,'target':str(args.target) if args.target else None,
        'data_storage':args.data_storage})
    command = ['/usr/bin/timeout','--signal=TERM','600s',
        '/usr/bin/env','THESIS_C1_SUPERVISED=1','PYTHONDONTWRITEBYTECODE=1',
        'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
        '/usr/bin/python3','-B',str(Path(__file__).resolve()),'_worker','--phase',args.phase,'--directory',str(directory),
                '--data-storage',args.data_storage]
    if args.model: command += ['--model',str(args.model)]
    if args.target: command += ['--target',str(args.target)]
    shell_command = 'cd '+shlex.quote(str(directory))+' && '+shlex.join(command)+' >>'+shlex.quote(str(directory/'controller.log'))+' 2>&1'
    # A private tmux socket avoids changing or depending on the user's sessions.
    subprocess.run(['tmux','-L','asr-c1','-f','/dev/null','new-session','-d','-s',unit,shell_command],check=True)
    print(json.dumps({'status':'launched','directory':str(directory),'unit':unit}))


if __name__ == '__main__':
    os.umask(0o077)
    def interrupted(signum,frame): raise InterruptedError('C1 received signal '+str(signum))
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(sig,interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','compile','audit','_worker','_compute'))
    parser.add_argument('--phase',choices=('prepare','compile','audit'))
    parser.add_argument('--directory',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--target',type=Path)
    parser.add_argument('--data-storage',choices=('auto','unvectorized','vectorized'),default='auto')
    args = parser.parse_args()
    if args.action in ('_worker','_compute'):
        assert args.directory and args.directory.resolve().is_relative_to(BASE)
        if args.action == '_worker': sys.exit(worker(args))
        sys.path.insert(0,str(ROOT/'npu'))
        from asr_encoder.c1 import prepare, audit
        value = prepare(DEFAULT_EXPORT,args.directory) if args.phase == 'prepare' else audit(args.target,args.directory)
        durable(args.directory/'compute.json',value)
    else:
        args.phase = args.action
        for k in ('model','target'):
            if getattr(args,k): setattr(args,k,getattr(args,k).resolve())
        launch(args)
