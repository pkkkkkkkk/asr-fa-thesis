"""P5: synthetic HTTP routing and failure checks for the default synchronous NPU path."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import wave

from audit_mtmd_async_prefetch import EXPECTED_XRT, verify_bridge_dir
from check_mtmd_failures import run as fault_check
from project_config import ROOT, asset, asr_command, load_config, runtime_env
from run_encoder_c1 import guarded
from run_encoder_pairfusion import limits, read
from run_encoder_real_profile import LOCK as WINDOW_LOCK, available, model_processes, durable, sha
from run_mtmd_async_prefetch import (
    BUILD_DIR, BridgeDaemon, LOCK, check_port_free, http_transcribe, xrt_snapshot,
)

# Effective frames, after centered STFT. Alternate lengths to expose stale buffers.
SHAPES = (100, 200, 300, 400, 500, 600, 700, 800)
SINGLE = [100, 800, 200, 700, 300, 600, 400, 500]
DOUBLE = [800 + n for n in SINGLE]
BOUNDARIES = [99, 101, 799, 801, 1599, 1601, 2401]
SYNC = SINGLE + DOUBLE + BOUNDARIES + [100, 1000]
SMOKE = [1000]


def windows(n):
    q, r = divmod(n, 800)
    return [800]*q + ([100*((r+99)//100)] if r else [])


def audio(path, n):
    import numpy as np
    samples = (n - 1)*160
    t = np.arange(samples, dtype=np.float64)/16000
    pcm = 5800*np.sin(2*np.pi*(190*t + 13*t*t)) + 1700*np.cos(2*np.pi*613*t)
    with wave.open(str(path), 'wb') as w:
        w.setparams((1, 2, 16000, 0, 'NONE', 'NONE'))
        w.writeframes(pcm.astype('<i2').tobytes())


def check_log(log, mode, expected):
    text = log.read_text(errors='replace')
    hits = [int(v) for v in re.findall(r'prefetch_hit=(\d+)', text)]
    if mode == 'gpu':
        assert 'NPU audio bridge ready' not in text and not hits
        assert 'CLIP using Vulkan0 backend' in text
    else:
        flag = 'on' if mode == 'async' else 'off'
        assert 'NPU audio bridge ready' in text and f'async_prefetch={flag}' in text
        assert hits == [int(mode == 'async')]*len(expected), (mode, hits)
    # No cache, 2048-token batch; each audio chunk goes through a single decode batch.
    observed = [int(n) for n in re.findall(r'audio batch 1/1, n_tokens_batch = (\d+)',text)]
    assert observed == [13*(f//100) for f in expected], (observed,expected)
    return dict(audio_windows=len(observed),prefetch_hits=sum(hits),audio_tokens=observed)


def serve(binary, port, d, mode, lengths, manifest=None):
    cfg = load_config()
    cfg['network']['asr_port'] = port
    cfg['runtime']['max_tokens'] = 8
    cfg['paths']['asr_binary'] = str(binary)
    env = runtime_env(cfg, component='asr')
    base = BUILD_DIR/'bin'
    env.update(GGML_BACKEND_DL_PATH=str(base), GGML_VK_VISIBLE_DEVICES='0',
               LD_LIBRARY_PATH=f'{binary.parent}:{base}:'+env.get('LD_LIBRARY_PATH',''))
    for key in ('MTMD_AUDIO_NPU_MANIFEST','MTMD_AUDIO_ASYNC_PREFETCH','MTMD_AUDIO_NPU_TIMEOUT_MS'):
        env.pop(key,None)
    if manifest:
        env['MTMD_AUDIO_NPU_MANIFEST'] = str(manifest)
    if mode == 'async':
        env['MTMD_AUDIO_ASYNC_PREFETCH'] = '1'
    check_port_free(port)
    subprocess.run(['free', '-g'], check=True)
    if model_processes() or available() < 8*1024**3:
        raise RuntimeError('Existing service or insufficient RAM')
    log = d/(mode+'.log')
    wav = d/'input.wav'
    records, responses = [], {}
    repeats = []
    workers = read(manifest)['workers'] if manifest else {}
    with log.open('wb') as lf:
        proc = subprocess.Popen(asr_command(cfg, slots=1, no_cache_prompt=True),
                                env=env, stdout=lf, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+60
            while True:
                if proc.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError(f'{mode} server failed readiness')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as r:
                        if json.load(r)['status']=='ok':
                            break
                except OSError:
                    time.sleep(.1)
            libs = {Path(line.split()[-1]).resolve() for line in Path(f'/proc/{proc.pid}/maps').read_text().splitlines()
                    if '/libmtmd.so' in line or '/libllama-server-impl.so' in line}
            assert libs == {(binary.parent/name).resolve() for name in ('libmtmd.so.0','libllama-server-impl.so')}
            if binary.parent != BUILD_DIR/'bin' and (binary.parent/'libllama.so.0').is_file():
                mapped = {Path(line.split()[-1]).resolve() for line in Path(f'/proc/{proc.pid}/maps').read_text().splitlines()
                          if '/libllama.so.' in line}
                assert mapped == {(binary.parent/'libllama.so.0').resolve()}
            for n in lengths:
                audio(wav,n)
                response,_ = http_transcribe(port,wav)
                assert isinstance(response.get('text'),str) and 'error' not in response
                timings = response['timings']
                assert timings['predicted_n']>0 and timings['audio_encode_ms']>0
                expected = windows(n)
                records.append(dict(frames=n, windows=expected, prompt_n=timings['prompt_n'],
                                    predicted_n=timings['predicted_n']))
                value = (response['text'], timings['predicted_n'], timings['prompt_n'])
                # After the HTTP response, before sending another request, the
                # last window of each used shape is still resident in its SHM.
                if workers and n in (100, 1000):
                    signals = {}
                    for f in expected:
                        worker = workers[str(f)]
                        buf = (Path('/dev/shm')/worker['shm_v2']).read_bytes()
                        off = worker['out_offset']
                        signals[str(f)] = dict(mel=hashlib.sha256(buf[:off]).hexdigest(),
                                               output=hashlib.sha256(buf[off:off+worker['out_bytes']]).hexdigest())
                    records[-1].update(signals=signals, wav_sha256=sha(wav),
                                       text_sha256=hashlib.sha256(value[0].encode()).hexdigest())
                if n in responses:
                    repeats.append(responses[n]==value)
                responses[n]=value
                durable(d/(mode+'-calls.json'), records)
                assert proc.poll() is None
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=20)
    assert proc.returncode==0, proc.returncode
    check_port_free(port)
    frames = [f for n in lengths for f in windows(n)]
    checked = check_log(log,mode,frames)
    return dict(**checked,requests=records, repeats=repeats),responses


def live(binary, port, d, variant='midpoint'):
    if variant == 'pooled':
        from midpoint_npu_bridge import POOLED_XRT
        expected = POOLED_XRT
        gpu = None  # GPU and fault injection controls are independent of NPU packages.
    else:
        expected = EXPECTED_XRT
        gpu, _ = serve(binary,port,d,'gpu',SMOKE)
    daemon = BridgeDaemon(asset(load_config(),'npu_runtime_root'),d/'bridge',warmup=1, variant=variant)
    with daemon as ready:
        assert ready['protocol_version']==2
        sync, reference = serve(binary,port,d,'sync',SYNC,daemon.manifest_path)
        opt, extra = serve(binary,port,d,'async',SMOKE,daemon.manifest_path)
        async_equal = extra[1000]==reference[1000]
    evidence = verify_bridge_dir(d/'bridge', variant=variant)
    assert read(daemon.manifest_path)['status']=='stopped'
    assert all(not Path(w['sock']).exists() and not (Path('/dev/shm')/w['shm_v2']).exists()
               for w in ready['workers'].values())
    counts = Counter(f for n in SYNC+SMOKE for f in windows(n))
    assert evidence['xrt_cmds_by_shape']=={str(f):(1+counts[f])*expected[str(f)] for f in SHAPES}
    assert evidence['worker_calls_total']==sum(counts.values())+8
    overhead = {r['prompt_n']-sum(f//100*13 for f in r['windows'])
                for group in (gpu,sync,opt) if group for r in group['requests']}
    assert overhead == {15}
    for n in (100, 1000):
        probes = [r for group in (sync,opt) for r in group['requests'] if r['frames']==n]
        assert len(probes) == (2 if n == 100 else 3)
        assert all(r['wav_sha256']==probes[0]['wav_sha256'] and
                   r['signals']==probes[0]['signals'] for r in probes)
    durable(d/'routing.json',dict(sync=sync,async_smoke=opt,bridge=evidence,
                                  async_equal=async_equal, ipc_clean=True))
    assert sync['repeats'] == [True, True] and async_equal, (sync['repeats'], async_equal)
    return dict(gpu=gpu,sync=sync,async_smoke=opt,bridge=evidence,
                fixed_prompt_tokens=overhead.pop(), repeated_sync_identical=True,
                sync_async_smoke_text_and_counts_equal=True, ipc_clean=True)

def main():
    if not __debug__:
        raise RuntimeError('P5 requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--port',type=int,default=8096)
    parser.add_argument('--variant',choices=('midpoint','pooled'),default='midpoint')
    parser.add_argument('--child',choices=['fault','live'])
    args = parser.parse_args()
    if not 8090<=args.port<=65535:
        parser.error('temporary port required')
    os.umask(0o077)
    d = args.directory.resolve()
    binary = args.binary.resolve()
    if args.variant == 'pooled':
        from build_pooled_kv import fixed_server
        fixed = fixed_server()
        if binary not in (fixed, BUILD_DIR/'bin/llama-server'):
            parser.error('Use the thesis server or its isolated pooled build')
        binary = fixed
    if args.child:
        if args.child=='fault':
            data = fault_check(binary,args.port,d,default_sync=True)
            log = (d/'server.log').read_text(errors='replace')
            assert 'async_prefetch=off' in log and 'prefetch_hit=1' not in log
        else:
            data = live(binary,args.port,d,args.variant)
        durable(d/'result.json',data)
        return
    limits(12)
    with LOCK.open('a') as a, WINDOW_LOCK.open('a') as b:
        for lock in (a,b):
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if model_processes() or available()<16*1024**3:
            raise RuntimeError('P5 requires an idle model host and 16 GiB available')
        d.mkdir(parents=True)
        assert 'No hardware contexts running' in xrt_snapshot(d,'before')
        result = dict(run=d.name,scope='Synthetic WAV only; no FA, latency or quality assessment',
                      head=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip(),
                      port=args.port,slots=1,protocol=2,
                      binaries={name:sha(binary.parent/name) for name in ('llama-server','libmtmd.so.0','libllama-server-impl.so')},
                      sources={p.name:sha(p) for p in [Path(__file__),ROOT/'scripts/check_mtmd_failures.py']})
        if args.variant == 'pooled':
            result.update(variant='pooled', kv_sha256=sha(binary.parent/'libllama.so.0'), scope='Pooled HTTP routing only. GPU and mock faults excluded.')
        for phase in (('live',) if args.variant == 'pooled' else ('fault','live')):
            folder = d/phase
            folder.mkdir()
            print('starting',phase,flush=True)
            report = guarded([sys.executable,'-B',Path(__file__).resolve(),binary,folder,
                              '--port',args.port,'--child',phase,'--variant',args.variant],folder,
                             dict(memory_enforcement='12 GiB AS and tree RSS sampling',
                                  host_reserve_gib=8,rss_stop_gib=8,child_timeout_s=240))
            assert report['exit_code']==0 and not report['remaining_processes'], phase
            assert not model_processes()
            check_port_free(args.port)
            result[phase] = read(folder/'result.json')
            result[phase]['resources'] = {k:report[k] for k in ('elapsed_s','peak_sampled_bytes',
                                                                'min_host_available_bytes','exit_code')}
        assert 'No hardware contexts running' in xrt_snapshot(d,'after')
        durable(d/'summary.json',dict(result,status='passed'))
        print('P5 passed',flush=True)


if __name__=='__main__':
    main()
