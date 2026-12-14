"""Real ASR server, synthetic WAV and simulated eight-shape daemon; no FA or NPU."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave

from project_config import ROOT, load_config, runtime_env, asr_command
from run_encoder_real_profile import LOCK, available, model_processes
from run_mtmd_async_prefetch import check_port_free, http_transcribe


def stub(sock, mem, frames, fault, calls):
    conn, _ = sock.accept()
    with conn:
        conn.sendall(struct.pack('<Q',frames))
        while True:
            seq = conn.recv(8, socket.MSG_WAITALL)
            if len(seq) != 8:
                return
            calls.append(frames)
            if frames == 400:
                return  # peer disconnect
            if frames == 500:
                conn.sendall(struct.pack('<Q', struct.unpack('<Q', seq)[0] + 1))
                return
            if frames == 300:
                # A live peer that sends only half an ACK must not stall shutdown.
                conn.sendall(seq[:4])
                conn.recv(1)
                return
            bad = frames == 200 and fault.is_set()
            struct.pack_into('<f', mem.buf, frames * 128 * 4, float('nan') if bad else 0.0)
            conn.sendall(seq)


def simulate(pool, root, fault, calls):
    workers = {}
    for f in range(100, 801, 100):
        path = str(root / f'{f}.sock')
        sock = pool.enter_context(socket.socket(socket.AF_UNIX))
        sock.bind(path)
        sock.listen(1)
        size = f * 128 * 4
        tokens = f // 100 * 13
        out = tokens * 2048 * 4
        mem = shared_memory.SharedMemory(create=True, size=size + out)
        pool.callback(mem.unlink)
        pool.callback(mem.close)
        workers[str(f)] = dict(frames=f, tokens=tokens, shm_v2=mem.name, nonce=f, sock=path, pid=os.getpid(),
                               in_bytes=size, out_offset=size, out_bytes=out)
        threading.Thread(target=stub, args=(sock,mem,f,fault,calls),daemon=True).start()
    manifest = root / 'manifest.json'
    st=Path(load_config()['paths']['asr_mmproj']).stat()
    manifest.write_text(json.dumps(dict(status='ready', protocol_version=2, dtype='float32-le', n_mel=128,
        mmproj=dict(dev=st.st_dev,ino=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns),
        n_embd=2048, workers=workers)))
    return manifest


def run(binary, port, folder, *, default_sync=False):
    cfg = load_config()
    cfg['network']['asr_port'] = port
    cfg['runtime']['max_tokens'] = 4
    cfg['paths']['asr_binary'] = str(binary)
    base = ROOT/'results/build-mtmd-npu/bin'
    env = runtime_env(cfg, component='asr')
    env.update(GGML_BACKEND_DL_PATH=str(base), GGML_VK_VISIBLE_DEVICES='0',
               LD_LIBRARY_PATH=f'{binary.parent}:{base}:'+env.get('LD_LIBRARY_PATH',''))
    fault, calls = threading.Event(), []
    with tempfile.TemporaryDirectory(prefix='mtmd-fault-') as tmp, ExitStack() as stack:
        root = Path(tmp)
        manifest = simulate(stack,root,fault,calls)
        env.update(MTMD_AUDIO_NPU_MANIFEST=str(manifest), MTMD_AUDIO_NPU_TIMEOUT_MS='500')
        if default_sync:
            env.pop('MTMD_AUDIO_ASYNC_PREFETCH', None)
        else:
            env['MTMD_AUDIO_ASYNC_PREFETCH'] = '1'
        wav = root/'silent.wav'
        with wave.open(str(wav),'wb') as w:
            w.setparams((1,2,16000,0,'NONE','NONE'))
            w.writeframes(bytes(2*150400))
        log = stack.enter_context((folder/'server.log').open('wb'))
        check_port_free(port)
        if available()<8*1024**3 or model_processes():
            raise RuntimeError('Insufficient headroom or existing server')
        proc = subprocess.Popen(asr_command(cfg, slots=1, no_cache_prompt=True),
                                env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+60
            while True:
                if proc.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('server not ready')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=2) as r:
                        if json.load(r)['status']=='ok':
                            break
                except OSError:
                    time.sleep(.1)
            statuses = []
            for bad in (False,True,True,True,True,False):
                fault.set() if bad else fault.clear()
                before = len(calls)
                try:
                    payload,_ = http_transcribe(port,wav)
                    assert 'text' in payload
                    status = 200
                except urllib.error.HTTPError as e:
                    status = e.code
                    e.close()
                assert status == (500 if bad else 200), status
                assert calls[before:]==[800,200], calls
                assert proc.poll() is None
                statuses.append(status)
            print('HTTP',statuses, 'same process; windows',len(calls), flush=True)
            failures = {}
            for frames, label in ((300, 'partial_ack'), (400, 'disconnect'), (500, 'wrong_ack')):
                with wave.open(str(wav),'wb') as w:
                    w.setparams((1,2,16000,0,'NONE','NONE'))
                    w.writeframes(bytes(2 * (frames - 50) * 160))
                start = time.monotonic()
                observed = []
                for _ in range(2):
                    try:
                        http_transcribe(port,wav)
                    except urllib.error.HTTPError as exc:
                        observed.append(exc.code)
                        exc.close()
                    else:
                        raise AssertionError('expected failed channel to reject the request')
                elapsed = time.monotonic()-start
                assert observed == [500,500] and calls.count(frames)==1 and elapsed < 5
                if frames == 300:
                    assert elapsed >= .45, 'half ACK should wait for the deadline'
                with wave.open(str(wav),'wb') as w:
                    w.setparams((1,2,16000,0,'NONE','NONE'))
                    w.writeframes(bytes(2*8000))
                before = len(calls)
                assert 'text' in http_transcribe(port,wav)[0] and calls[before:]==[100]
                assert proc.poll() is None
                failures[label] = dict(http=observed, worker_calls=1, recovery_http=200)
            return dict(second_window_nan=statuses, channel_failures=failures, same_server=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=20)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--port',type=int,default=8096)
    parser.add_argument('--default-sync',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    if not 8090<=args.port<=65535:
        parser.error('temporary port required')
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(run(args.binary.resolve(),args.port,args.folder,default_sync=args.default_sync)))
