"""Validate exclusive SHM access and handover on the frozen midpoint worker pool."""
import copy
import fcntl
from multiprocessing import shared_memory
import os
import signal
from pathlib import Path
import subprocess
import sys

from project_config import ROOT, asset, load_config
from run_encoder_real_profile import available, durable, model_processes, LOCK as WINDOW_LOCK
from run_encoder_pairfusion import read
from run_mtmd_async_prefetch import BridgeDaemon, LOCK, MID_DIR, W2_DIR
from audit_mtmd_async_prefetch import verify_bridge_dir


def check(d):
    import numpy as np
    cfg = load_config()
    src = ROOT/'engines/llama.cpp/tools/mtmd'
    subprocess.run(['c++','-std=c++17','-pthread','-O1','-I',src,'-I',src.parent.parent/'vendor',
                    src/'mtmd-npu-bridge.cpp',ROOT/'scripts/mtmd_async_bench/bridge-test.cpp',
                    '-lrt','-o',d/'test'],check=True,timeout=120)
    daemon = BridgeDaemon(asset(cfg,'npu_runtime_root'), d/'bridge', warmup=1)
    with daemon as manifest:
        small = shared_memory.SharedMemory(create=True,size=64)
        try:
            for bad in ('short','protocol','wrong','truncated','nonce'):
                doc = copy.deepcopy(manifest)
                item = doc['workers']['800']
                if bad=='short':
                    del doc['workers']['800']
                elif bad=='protocol':
                    doc['protocol_version']=1
                elif bad=='wrong':
                    item['tokens']=13
                elif bad=='truncated':
                    item['shm_v2']=small.name
                elif bad=='nonce':
                    item['nonce']=0
                durable(d/(bad+'.json'),doc)
            subprocess.run([d/'test',d,asset(cfg,'asr_mmproj'),daemon.manifest_path],
                           check=True,timeout=60)
        finally:
            small.close()
            small.unlink()
    assert read(daemon.manifest_path)['status']=='stopped'
    assert all(not Path(w['sock']).exists() and not (Path('/dev/shm')/w['shm_v2']).exists()
               for w in manifest['workers'].values())
    for f in range(100,801,100):
        if f in (100,200,300,600):
            expected = np.load(W2_DIR/f'full-{f}/zero.npy').tobytes()
        else:
            expected = (MID_DIR/f'private/functional/S{f}-zero.candidate.f32').read_bytes()
        for i in range(2):
            assert (d/f'{i}-{f}').read_bytes()==expected
    report = verify_bridge_dir(d/'bridge')
    assert report['worker_calls_total']==24
    durable(d/'verified.json',report)
    print('invalid manifests rejected; exclusive open and reconnect; 16/16 outputs; clean shutdown')


def worker_loss(d):
    """Only interrupt an owned experimental NPU worker, never an ASR or FA service."""
    daemon = BridgeDaemon(asset(load_config(),'npu_runtime_root'), d/'loss', warmup=1)
    try:
        with daemon as manifest:
            pid = manifest['workers']['300']['pid']
            parent = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[1])
            if parent != daemon.proc.pid or daemon.proc.poll() is not None:
                raise RuntimeError('Unexpected test process ownership')
            os.kill(pid, signal.SIGTERM)
            daemon.proc.wait(timeout=35)
    except RuntimeError as exc:
        if 'Bridge lifecycle check failed' not in str(exc):
            raise
    else:
        raise AssertionError('Worker loss did not fail the daemon')
    sd = read(d/'loss/shutdown.json')
    assert daemon.proc.returncode != 0 and sd['after_context_clean']
    assert len(sd['exits'])==8 and all(code==0 for code in sd['exits'].values())
    assert read(daemon.manifest_path)['status']=='failed'
    assert sd['resources']['samples']>0 and sd['resources']['peak_worker_rss']>0
    assert all(not Path(w['sock']).exists() and not (Path('/dev/shm')/w['shm_v2']).exists()
               for w in manifest['workers'].values())
    print('worker loss detected, eight workers collected, IPC and XRT clean')


if __name__=='__main__':
    os.umask(0o077)
    with LOCK.open('a') as a, WINDOW_LOCK.open('a') as b:
        for lk in (a,b):
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if available()<16*1024**3 or model_processes():
            raise RuntimeError('expected idle model host with 16 GiB available')
        check(Path(sys.argv[1]).resolve())
        worker_loss(Path(sys.argv[1]).resolve())
