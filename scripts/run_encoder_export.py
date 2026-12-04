#!/usr/bin/env python3
"""M2: same-GGUF CPU representation, external ONNX export and boundary checks."""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

from project_config import ROOT,load_config,asset
from run_encoder_reference import available_bytes,processes,sha,signatures,BASE as M1_BASE,BUILD as M1_BUILD,BINARY as M1_BINARY,write

BASE=ROOT/'results/encoder-export'
PHASES=['eager','export','ort','boundary-reference','boundary-eager','boundary-ort']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config')
    p.add_argument('--reference',type=Path,default=M1_BASE/'run-20261204T040100Z-b57594a2')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    config=load_config(args.config)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    directory=BASE/('run-'+stamp)
    # Preserve the venv entrypoint: resolving its python symlink would select
    # /usr/bin/python and silently lose the configured environment's packages.
    raw=json.loads(Path(config['_file']).read_text())['paths']['npu_export_python']
    python=Path(os.path.expandvars(raw)).expanduser()
    python=(ROOT/python if not python.is_absolute() else python).absolute()
    reference=args.reference.expanduser().resolve()
    if args.dry_run:
        print(json.dumps({'model':str(asset(config,'asr_mmproj')),'python':str(python),'reference':str(reference),
            'phases':PHASES,'memory_gib':4,'cpu_quota':'200%','runtime_max_per_phase_s':600,
            'result_dir':str(directory),'uses_recordings':False,'npu_execution':False},indent=2)); return
    if available_bytes()<8*1024**3: raise RuntimeError('Need >=8 GiB available before starting M2')
    before=processes()
    if sum(row['name']=='llama-server' for row in before)>1: raise RuntimeError('Multiple ASR servers present')
    m1=json.loads((reference/'result.json').read_text())
    assert m1['status']=='passed' and m1['native']['repeat_bitwise_stable']
    assert m1['model']['sha256']==sha(asset(config,'asr_mmproj')), 'M1 and M2 must use same weights'
    for name,digest in m1['array_sha256'].items(): assert sha(reference/'native'/name)==digest
    build=json.loads((M1_BUILD/'build-info.json').read_text())
    assert build['signatures']==signatures() and build['binary_sha256']==sha(M1_BINARY), 'M1 engine ABI changed'
    policy=ROOT/'configs/encoder-export-policy.json'
    source_paths=[Path(__file__),ROOT/'npu/check_asr_encoder_onnx.py',ROOT/'npu/asr_encoder/model.py',policy,
        ROOT/'scripts/encoder_boundary_reference/CMakeLists.txt',ROOT/'scripts/encoder_boundary_reference/boundary_reference.cpp',
        ROOT/'engines/llama.cpp/tools/mtmd/models/qwen3a.cpp',ROOT/'engines/llama.cpp/tools/mtmd/clip.cpp',
        ROOT/'engines/llama.cpp/tools/mtmd/mtmd-audio.cpp',ROOT/'engines/llama.cpp/gguf-py/gguf/gguf_reader.py']
    BASE.mkdir(parents=True,exist_ok=True)
    with (M1_BASE/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory.mkdir()
        (directory/'policy.json').write_bytes(policy.read_bytes())
        manifest={'model':{'path':str(asset(config,'asr_mmproj')),'sha256':m1['model']['sha256']},
            'm1_reference':str(reference),'m1_result_sha256':sha(reference/'result.json'),
            'm1_arrays':m1['array_sha256'],'m1_engine_signatures':build['signatures'],
            'sources':{str(path.relative_to(ROOT)):sha(path) for path in source_paths},
            'policy_sha256':sha(policy),'python':str(python),'config':config['_file'],
            'project_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
            'project_dirty':bool(subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain']).strip()),
            'services_before':before,'scope':'synthetic Mel only; CPU audio tower; no text decoder/FA/NPU/server'}
        write(directory/'manifest.json',manifest)
        report={'status':'running','phases':[],'policy_sha256':sha(policy),'result_dir':str(directory)}
        try:
            for phase in PHASES:
                if available_bytes()<8*1024**3: raise RuntimeError('Available memory below 8 GiB before next phase')
                unit='asr-fa-m2-'+phase+'-'+stamp.lower()
                command=['systemd-run','--user','--wait','--pipe','--collect','--unit',unit,
                    '-p','MemoryMax=4G','-p','MemorySwapMax=0','-p','CPUQuota=200%',
                    '-p','RuntimeMaxSec=600','-p','TimeoutStopSec=15','-p','KillMode=control-group','-p','LimitCORE=0']
                for key,value in {'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                    'OPENBLAS_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}.items():
                    command+=['--setenv',key+'='+value]
                command+=['/usr/bin/python3',str(ROOT/'npu/run_npu_job.py'),'--report',str(directory/(phase+'-resources.json')),
                    '--memory-gib','4','--',str(python),str(ROOT/'npu/check_asr_encoder_onnx.py'),
                    '--phase',phase,'--run-dir',str(directory),'--config',config['_file']]
                print('Starting '+phase+' in '+str(directory),flush=True)
                try:
                    with (directory/(phase+'.log')).open('w') as log:
                        child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                        try:
                            import time
                            while child.poll() is None:
                                if available_bytes()<4*1024**3: raise RuntimeError('Host available memory below 4 GiB reserve')
                                time.sleep(0.25)
                            if child.returncode: raise RuntimeError(f'Phase {phase} failed; see {directory}/{phase}.log')
                        finally:
                            if child.poll() is None: child.terminate(); child.wait(timeout=15)
                finally:
                    subprocess.run(['systemctl','--user','stop',unit],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                result=json.loads((directory/(phase+'.json')).read_text())
                resources=json.loads((directory/(phase+'-resources.json')).read_text())
                assert result['status']=='passed' and resources['status']=='finished' and resources['exit_code']==0
                assert all(int(line.split()[1])==0 for line in resources['memory_events'].splitlines() if line.split()[0] in ('oom','oom_kill','max'))
                report['phases'].append({'phase':phase,'status':'passed','peak_bytes':int(resources['kernel_memory_peak'])})
                write(directory/'result.json',report)
            assert before==processes(), 'Existing services changed'
            assert sha(asset(config,'asr_mmproj'))==manifest['model']['sha256']
            assert sha(reference/'result.json')==manifest['m1_result_sha256']
            report.update(status='passed',services_after=processes(),npu_compiled=False,npu_executed=False)
        except BaseException as exc:
            report.update(status='failed',error=f'{type(exc).__name__}: {exc}'); raise
        finally:
            write(directory/'result.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    def stop(signum,frame): raise SystemExit(128+signum)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,stop)
    main()
