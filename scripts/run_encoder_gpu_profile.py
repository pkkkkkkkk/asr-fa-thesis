#!/usr/bin/env python3
"""Bounded serial GPU audio-tower profiling; no server/text/FA/NPU execution."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_reference import BASE as M1_BASE, available_bytes, processes, sha, signatures, write

BASE = ROOT / 'results/encoder-gpu-profile'
SOURCE = ROOT / 'scripts/encoder_gpu_profile'
BUILD = BASE / 'build'
BINARY = BUILD / 'asr-encoder-gpu-profile'
M1 = M1_BASE / 'run-20261204T040100Z-b57594a2'
M2 = ROOT / 'results/encoder-export/run-20261204T050328Z-ca71b5a4'
POLICY = ROOT / 'configs/encoder-gpu-profile-policy.json'
LIBRARY_DIR = ROOT / 'engines/llama.cpp/build/bin'


def sources():
    names = ['scripts/encoder_gpu_profile/profile.cpp', 'scripts/encoder_gpu_profile/CMakeLists.txt',
             'scripts/run_encoder_gpu_profile.py', 'scripts/analyze_encoder_gpu_profile.py', 'scripts/finalize_encoder_gpu_screening.py',
             'configs/encoder-gpu-profile-policy.json', 'npu/run_npu_job.py',
             'engines/llama.cpp/tools/mtmd/models/qwen3a.cpp', 'engines/llama.cpp/tools/mtmd/clip.cpp',
             'engines/llama.cpp/ggml/src/ggml-backend.cpp', 'engines/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp']
    result = {name:sha(ROOT/name) for name in names}
    result.update(signatures())
    result['engines/llama.cpp/build/bin/libggml-vulkan.so'] = sha(LIBRARY_DIR/'libggml-vulkan.so')
    return result


def native_sources(items):
    return {key:value for key,value in items.items() if key.startswith('engines/') or key.startswith('scripts/encoder_gpu_profile/')}


def check_build():
    build=json.loads((BUILD/'build-info.json').read_text())
    assert native_sources(build['sources'])==native_sources(sources()) and build['binary_sha256']==sha(BINARY), 'Native tool or libraries changed; rebuild'
    return build


def cpu_python(config):
    raw=json.loads(Path(config['_file']).read_text())['paths']['npu_export_python']
    path=Path(os.path.expandvars(raw)).expanduser()
    # Keep the venv entrypoint; resolve() would follow it to system Python.
    return (path if path.is_absolute() else ROOT/path).absolute()


def result_exit_code(action,report):
    # A new measurement must not return success for failed numerical gates.
    # Read-only analysis/finalization accept evidence integrity, separately.
    return 2 if action=='measure' and report.get('analysis',{}).get('numerical_acceptance') is False else 0


def bounded(directory, tag, child_command, environment):
    if available_bytes() < 8*1024**3:
        raise RuntimeError('Need >=8 GiB available before each job')
    unit = 'asr-fa-gpu-profile-' + tag + '-' + uuid.uuid4().hex[:8]
    command = ['systemd-run', '--user', '--wait', '--pipe', '--collect', '--unit', unit,
               '-p','MemoryMax=4G','-p','MemorySwapMax=0','-p','CPUQuota=200%',
               '-p','RuntimeMaxSec=600','-p','TimeoutStopSec=15','-p','KillMode=control-group','-p','LimitCORE=0',
               '-p','WorkingDirectory='+str(ROOT)]
    for key,value in environment.items(): command += ['--setenv',key+'='+value]
    command += ['/usr/bin/python3',str(ROOT/'npu/run_npu_job.py'),'--report',str(directory/(tag+'-resources.json')),
                '--memory-gib','4','--',*map(str,child_command)]
    write(directory/(tag+'-command.json'), command)
    print('Starting '+tag+' in '+str(directory),flush=True)
    child = None
    started = time.monotonic()
    try:
        with (directory/(tag+'.log')).open('w') as log:
            child = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
            while child.poll() is None:
                if available_bytes() < 4*1024**3: raise RuntimeError('Host available memory below 4 GiB reserve')
                if time.monotonic()-started > 630: raise TimeoutError('Outer job deadline exceeded')
                time.sleep(0.25)
        report = json.loads((directory/(tag+'-resources.json')).read_text())
        assert child.returncode == 0 and report['status']=='finished' and report['exit_code']==0, 'Job failed: '+tag
        assert all(int(value)==0 for key,value in (line.split() for line in report['memory_events'].splitlines()) if key in ('max','oom','oom_kill'))
        return report
    finally:
        subprocess.run(['systemctl','--user','stop',unit],capture_output=True)
        if child is not None and child.poll() is None:
            child.terminate(); child.wait(timeout=20)


def build_worker(directory):
    for command in (['cmake','-S',str(SOURCE),'-B',str(BUILD),'-DCMAKE_BUILD_TYPE=Release'],
                    ['cmake','--build',str(BUILD),'--parallel','1']):
        subprocess.run(command,check=True)
    write(BUILD/'build-info.json',{'status':'passed','sources':sources(),'binary_sha256':sha(BINARY)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','measure','analyze','attribute','finalize'))
    parser.add_argument('--config')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--worker-dir',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--measure-dir',type=Path)
    parser.add_argument('--attribute-dir',type=Path)
    parser.add_argument('--analysis-dir',type=Path)
    args=parser.parse_args()
    if args.worker_dir:
        assert args.action=='build' and args.worker_dir.resolve().is_relative_to(BASE)
        build_worker(args.worker_dir); return
    config=load_config(args.config); policy=json.loads(POLICY.read_text())
    if args.dry_run:
        print(json.dumps({'action':args.action,'binary':str(BINARY),'model':str(asset(config,'asr_mmproj')),
            'jobs':policy['jobs'],'memory_gib':4,'cpu_quota':'200%','runtime_max_s':600,
            'synthetic_only':True,'starts_server':False,'npu_execution':False,'whole_encoder_npu_route':'closed'},indent=2)); return
    if available_bytes()<8*1024**3: raise RuntimeError('Need >=8 GiB available')
    before=processes()
    assert sum(x['name']=='llama-server' for x in before)<=1, 'Multiple existing ASR servers'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    directory=BASE/(args.action+'-'+stamp); BASE.mkdir(parents=True,exist_ok=True)
    environment={'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
                 'LD_LIBRARY_PATH':str(LIBRARY_DIR),'GGML_BACKEND_DL_PATH':str(LIBRARY_DIR),
                 'GGML_VK_VISIBLE_DEVICES':'0'}
    with (M1_BASE/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory.mkdir(); write(directory/'policy.json',policy)
        manifest={'action':args.action,'sources':sources(),'services_before':before,'config':config,
                  'model':{'path':str(asset(config,'asr_mmproj')),'sha256':sha(asset(config,'asr_mmproj'))},
                  'project_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                  'project_dirty':bool(subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain']).strip()),
                  'scope':'synthetic GGML GPU audio tower; no text model/FA/server/NPU/recordings'}
        for name,digest in manifest['sources'].items():
            if '/build/' in name: continue
            target=directory/'sources'/name; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target); assert sha(target)==digest
        write(directory/'manifest.json',manifest)
        report={'status':'running','directory':str(directory),'jobs':[]}
        write(directory/'result.json',report)
        try:
            if args.action=='build':
                bounded(directory,'build',['/usr/bin/python3',__file__,'build','--worker-dir',directory],environment)
            elif args.action=='measure':
                check_build()
                m1=json.loads((M1/'result.json').read_text()); assert m1['status']=='passed'
                assert m1['model']['sha256']==manifest['model']['sha256']
                for name,digest in m1['array_sha256'].items(): assert sha(M1/'native'/name)==digest
                assert json.loads((M2/'result.json').read_text())['status']=='passed'
                cases800=[{'name':name,'input':str(M1/'native'/(name+'.input.f32')),
                           'reference':str(M1/'native'/(name+'.output.f32'))} for name in ('zero','random')]
                cases100=[{'name':'boundary100','input':str(M2/'boundary-100-0.input.f32'),
                           'reference':str(M2/'boundary-100-0.reference.f32')}]
                manifest['inputs']={str(Path(case[key]).relative_to(ROOT)):sha(Path(case[key]))
                    for case in cases800+cases100 for key in ('input','reference')}
                manifest['binary_sha256']=sha(BINARY); write(directory/'manifest.json',manifest)
                for job in policy['jobs']:
                    tag=job['mode']+'-'+str(job['frames'])
                    request=dict(job,model=str(asset(config,'asr_mmproj')),threads=config['runtime']['asr_threads'],
                                 cases=cases800 if job['frames']==800 else cases100,output=str(directory/tag))
                    write(directory/(tag+'-request.json'),request)
                    env=dict(environment)
                    if job['mode']=='perf': env.update(GGML_VK_PERF_LOGGER='1',GGML_VK_PERF_LOGGER_FREQUENCY='1')
                    resources=bounded(directory,tag,[BINARY,directory/(tag+'-request.json')],env)
                    native=json.loads((directory/tag/'native.json').read_text())
                    assert native['status']=='passed' and native['repeat_bitwise_stable']
                    report['jobs'].append({'tag':tag,'status':'passed','peak_bytes':int(resources['kernel_memory_peak'])})
                    write(directory/'result.json',report)
                python=cpu_python(config)
                bounded(directory,'analysis',[python,'-B',ROOT/'scripts/analyze_encoder_gpu_profile.py',directory],environment)
                details=json.loads((directory/'analysis.json').read_text())
                report['analysis']={key:details[key] for key in ('status','cpu_reference_all_passed','instrumentation_all_passed','numerical_acceptance')}
            elif args.action=='analyze':
                assert args.measure_dir and args.measure_dir.resolve().is_relative_to(BASE)
                measured=args.measure_dir.resolve()
                original=json.loads((measured/'manifest.json').read_text())
                assert original['model']['sha256']==manifest['model']['sha256']
                manifest['measured_directory']=str(measured); manifest['measured_manifest_sha256']=sha(measured/'manifest.json')
                write(directory/'manifest.json',manifest)
                python=cpu_python(config)
                command=[python,'-B',ROOT/'scripts/analyze_encoder_gpu_profile.py',measured,directory]
                if args.attribute_dir:
                    assert args.attribute_dir.resolve().is_relative_to(BASE)
                    manifest['attribute_directory']=str(args.attribute_dir.resolve())
                    manifest['attribute_manifest_sha256']=sha(args.attribute_dir/'manifest.json')
                    write(directory/'manifest.json',manifest)
                    command.append(args.attribute_dir.resolve())
                bounded(directory,'analysis',command,environment)
                details=json.loads((directory/'analysis.json').read_text())
                report['analysis']={key:details[key] for key in ('status','cpu_reference_all_passed','instrumentation_all_passed','numerical_acceptance')}
            elif args.action=='attribute':
                check_build()
                assert args.measure_dir and args.measure_dir.resolve().is_relative_to(BASE)
                measured=args.measure_dir.resolve()
                original=json.loads((measured/'manifest.json').read_text())
                assert original['model']['sha256']==manifest['model']['sha256'], 'Attribution model changed'
                for name,digest in original['inputs'].items(): assert sha(ROOT/name)==digest, 'Attribution reference changed'
                request=json.loads((measured/'plain-800-request.json').read_text())
                request.update(output=str(directory/'plain-no-flash-800'),flash_attention='disabled',warmups=1,repeats=3)
                write(directory/'no-flash-request.json',request)
                manifest.update(measured_directory=str(measured),hypothesis='GPU auto flash attention differs from the M1 CPU non-flash reference',
                                measured_manifest_sha256=sha(measured/'manifest.json'),binary_sha256=sha(BINARY))
                write(directory/'manifest.json',manifest)
                resources=bounded(directory,'no-flash',[BINARY,directory/'no-flash-request.json'],environment)
                native=json.loads((directory/'plain-no-flash-800/native.json').read_text())
                assert native['status']=='passed' and native['repeat_bitwise_stable']
                report['jobs'].append({'tag':'no-flash','status':'passed','peak_bytes':int(resources['kernel_memory_peak'])})
            else:
                assert args.measure_dir and args.attribute_dir and args.analysis_dir
                for path in (args.measure_dir,args.attribute_dir,args.analysis_dir): assert path.resolve().is_relative_to(BASE)
                python=cpu_python(config)
                manifest.update(measured_directory=str(args.measure_dir.resolve()),analysis_directory=str(args.analysis_dir.resolve()),
                                attribute_directory=str(args.attribute_dir.resolve()))
                write(directory/'manifest.json',manifest)
                bounded(directory,'verification',[python,'-B',ROOT/'scripts/finalize_encoder_gpu_screening.py',
                    args.measure_dir.resolve(),args.analysis_dir.resolve(),args.attribute_dir.resolve(),directory],environment)
                report['verification']=json.loads((directory/'verification.json').read_text())['status']
                report['numerical_acceptance']=False
            assert before==processes(), 'Existing services changed'
            assert manifest['model']['sha256']==sha(asset(config,'asr_mmproj'))
            assert manifest['sources']==sources(), 'Sources or libraries changed during the run'
            report.update(status='passed',services_after=processes(),services_unchanged=True)
            if report.get('analysis',{}).get('numerical_acceptance') is False:
                report['status']='completed_with_numeric_gate_failures'
        except BaseException as exc:
            report.update(status='failed',error=f'{type(exc).__name__}: {exc}'); raise
        finally:
            write(directory/'result.json',report)
    print(json.dumps(report,indent=2),flush=True)
    return result_exit_code(args.action,report)


if __name__=='__main__':
    def stop(signum,frame): raise SystemExit(128+signum)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,stop)
    raise SystemExit(main())
