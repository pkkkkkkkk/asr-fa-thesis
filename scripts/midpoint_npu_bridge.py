"""Eight-process resident NPU daemon exposing direct POSIX SharedMemory + AF_UNIX sockets for C++ libmtmd.

Reuses the verified midpoint (default) or explicitly selected pooled W5 packages
and strict VitisAIExecutionProvider + ORT IOBinding + intra=1 + enable_preemption=1 settings.
"""
import argparse
import gc
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import shutil
import signal
import secrets
import socket
import struct
import sys
import tempfile
import time

from project_config import ROOT, load_config, asset
from run_encoder_npu import DEFAULT_EXPORT
from run_encoder_real_profile import available, durable, sha
from run_encoder_pairfusion import read
from wide_gemm_probe import context

ROOT_W = ROOT / 'results/encoder-windows'
DEFAULT_W2 = ROOT_W / 'w2-20261214T052532Z-889be9'
MID = ROOT / 'results/encoder-precision/20261213T123804Z-5df60a'
ALL = tuple(range(100, 801, 100))
NEW = {100, 200, 300, 600}


def views(shm, f):
    import numpy as np
    return (
        np.ndarray((1, 128, f), dtype='<f4', buffer=shm.buf),
        np.ndarray((13 * (f // 100), 2048), dtype='<f4', buffer=shm.buf, offset=f * 128 * 4),
    )


def load_midpoint_models(w2_dir: Path):
    m = read(MID / 'private/plan.json')['models']['candidate']
    extra = read(w2_dir / 'summary.json')
    if extra['stage'] != 'w2':
        raise ValueError('Expected W2 packages')
    models = {}
    for f in ALL:
        if f in NEW:
            folder = w2_dir / 'models' / str(f)
            expected = extra['results'][str(f)]['package']
        else:
            folder = MID / 'models' / str(f)
            expected = {
                'encoder.onnx': m[str(f)]['model_sha256'],
                'encoder_contexts.bin': m[str(f)]['context_sha256'],
            }
        actual = {k: sha(folder / k) for k in ('encoder.onnx', 'encoder_contexts.bin')}
        if actual != expected:
            raise ValueError(f'Model package hash mismatch for shape {f}')
        models[f] = folder / 'encoder.onnx'
    return models


POOLED_W5 = ROOT/'results/encoder-calibration/extended-20261226T161047Z/pooled/pair/complete.json'
POOLED_SHA = '0a19af736dacb2772e069395576d8bad7744abec9c1d0b06263522aa85cb1290'
POOLED_XRT = dict(zip(map(str, ALL), (3, 4, 3, 3, 4, 4, 4, 4)))


def pooled_reference():
    if sha(POOLED_W5) != POOLED_SHA:
        raise ValueError('Changed pooled W5 evidence')
    ref = read(POOLED_W5)
    if ref['variant'] != 'pooled-eight' or set(ref['models']) != set(POOLED_XRT):
        raise ValueError('Invalid pooled reference')
    return ref


def load_pooled_models():
    models = {}
    for shape, item in pooled_reference()['models'].items():
        folder = ROOT/item['path']
        model = folder/'encoder.onnx'
        if (str(model) != item['model'] or folder.parts[-3:] != ('pooled', 'models', shape)
                or item['commands'] != POOLED_XRT[shape]
                or sha(model) != item['model_sha256']
                or sha(folder/'encoder_contexts.bin') != item['context_sha256']):
            raise ValueError(f'Wrong pooled package for {shape}')
        models[int(shape)] = model
    return models


def recv_exact(conn, n):
    chunks = []
    got = 0
    while got < n:
        try:
            data = conn.recv(n - got)
        except socket.timeout:
            if got:
                return None  # partial frame; never resume at an unknown byte boundary
            raise
        if not data:
            return None
        chunks.append(data)
        got += len(data)
    return b''.join(chunks)


def send_all(conn, data):
    view = memoryview(data)
    while view:
        n = conn.send(view)
        if n <= 0:
            raise OSError('short send')
        view = view[n:]


def npu_socket_worker(ready_conn, model_path, frames, shm_name, sock_path, cache_dir, warmup_count, nonce):
    import numpy as np
    import onnxruntime as ort

    stop_flag = False

    def handle_term(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, handle_term)
    signal.signal(signal.SIGINT, handle_term)

    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers, provider_options)

    shm = shared_memory.SharedMemory(name=shm_name)
    srv = None
    calls = 0
    x = y = session = io_bind = ov_in = ov_out = None
    try:
        x, y = views(shm, frames)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        session = StrictSession(
            str(model_path), sess_options=opts,
            providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
            provider_options=[{'cache_dir': str(cache_dir)}, {}],
        )
        session.disable_fallback()
        for tensors, shape, name in [(session.get_inputs(),x.shape,'mel'),
                                     (session.get_outputs(),y.shape,'audio_embeddings')]:
            if len(tensors)!=1 or tensors[0].name!=name or tensors[0].type!='tensor(float)' or tensors[0].shape!=list(shape):
                raise ValueError(f'Invalid audio tensor contract for {frames}/{name}')

        io_bind = session.io_binding()
        ov_in = ort.OrtValue.ortvalue_from_numpy(x)
        ov_out = ort.OrtValue.ortvalue_from_numpy(y)
        io_bind.bind_ortvalue_input('mel', ov_in)
        io_bind.bind_ortvalue_output('audio_embeddings', ov_out)

        # Optional deterministic warmup before advertising readiness
        if warmup_count > 0:
            x.fill(0.0)
            for _ in range(warmup_count):
                session.run_with_iobinding(io_bind)
                calls += 1

        sock_p = Path(sock_path)
        if sock_p.exists():
            sock_p.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_p))
        os.chmod(sock_p, 0o600)
        srv.listen(4)
        srv.settimeout(0.25)

        ready_conn.send({
            'pid': os.getpid(),
            'frames': frames,
            'warmup_calls': calls,
        })
        ready_conn.close()

        while not stop_flag:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.0)
                # Sent only after the preceding connection has finished using SHM.
                try:
                    send_all(conn, struct.pack('<Q', nonce))
                except OSError:
                    continue
                while not stop_flag:
                    try:
                        hdr = recv_exact(conn, 8)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if hdr is None:
                        break
                    (seq,) = struct.unpack('<Q', hdr)
                    if seq == 0:
                        break  # reserved; only the supervisor shuts down this worker
                    try:
                        session.run_with_iobinding(io_bind)
                        calls += 1
                    except BaseException:
                        try:
                            send_all(conn, struct.pack('<Q', 0))
                        except OSError:
                            pass
                        raise
                    try:
                        send_all(conn, struct.pack('<Q', seq))
                    except OSError:
                        break  # client cancelled after the device completed

        del io_bind, ov_in, ov_out, session, x, y
        io_bind = ov_in = ov_out = session = x = y = None
    finally:
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        try:
            Path(sock_path).unlink()
        except FileNotFoundError:
            pass
        io_bind = ov_in = ov_out = session = x = y = None
        gc.collect()
        shm.close()
        durable(Path(cache_dir).parent / f'worker-{frames}-stats.json', {
            'frames': frames, 'pid': os.getpid(), 'total_calls': calls,
        })


def serve(runtime_dir: Path, w2_dir: Path, warmup: int, variant="midpoint"):
    runtime_dir.mkdir(parents=True, exist_ok=True)
    # The daemon owns a fresh run directory. Never reuse stale readiness.
    manifest_path = runtime_dir / 'manifest.json'
    with manifest_path.open('x') as out:
        json.dump({'status':'starting'},out)
    model = asset(load_config(), 'asr_mmproj')
    model_stat = model.stat()
    digest = sha(model)
    if digest != read(DEFAULT_EXPORT/'manifest.json')['model']['sha256'] or model.stat().st_mtime_ns != model_stat.st_mtime_ns:
        raise ValueError('mmproj differs from frozen M2 source')
    if variant not in ('midpoint', 'pooled'):
        raise ValueError(variant)
    models = load_pooled_models() if variant == 'pooled' else load_midpoint_models(w2_dir)
    if variant == 'pooled' and pooled_reference()['mmproj'] != digest:
        raise ValueError('Pooled mmproj mismatch')
    if 'No hardware contexts running' not in context(runtime_dir, 'before'):
        raise RuntimeError('NPU contexts already active')

    ctx = mp.get_context('spawn')
    procs, shms, socks, workers_meta = {}, {}, {}, {}
    sock_dir = Path(tempfile.mkdtemp(prefix=f'mtmd-npu-{os.getpid()}-', dir='/tmp'))
    os.chmod(sock_dir, 0o700)
    stop_flag = False

    def handle_stop(signum, frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    resources = dict(peak_worker_rss=0, min_host_available=available(), samples=0)
    page = os.sysconf("SC_PAGE_SIZE")

    def monitor():
        # Sampling RSS across the workers can double count shared pages.
        rss = 0
        for frames, proc in procs.items():
            if not proc.is_alive():
                raise RuntimeError(f'worker {frames} exited unexpectedly with code {proc.exitcode}')
            try:
                rss += int(Path(f'/proc/{proc.pid}/statm').read_text().split()[1]) * page
            except FileNotFoundError as exc:
                raise RuntimeError(f'worker {frames} disappeared') from exc
        free = available()
        resources['samples'] += 1
        resources['min_host_available'] = min(resources['min_host_available'], free)
        resources['peak_worker_rss'] = max(resources['peak_worker_rss'], rss)
        if free < 8 * 1024**3 or rss > 8 * 1024**3:
            raise RuntimeError('NPU worker RSS or host reserve limit reached')

    t0 = time.monotonic()
    try:
        for f in ALL:
            if stop_flag:
                return
            monitor()
            nonce = secrets.randbelow(2**63-1)+1
            tokens = 13 * (f // 100)
            in_bytes = 128 * f * 4
            out_bytes = tokens * 2048 * 4
            mem = shared_memory.SharedMemory(create=True, size=in_bytes + out_bytes)
            shms[f] = mem
            sock_path = sock_dir / f'w{f}.sock'
            socks[f] = sock_path
            cache_dir = runtime_dir / f'cache-{f}'
            parent_end, child_end = ctx.Pipe(duplex=False)
            p = ctx.Process(
                target=npu_socket_worker,
                args=(child_end, str(models[f]), f, mem.name, str(sock_path), str(cache_dir), warmup, nonce),
            )
            p.start()
            procs[f] = p
            child_end.close()
            deadline = time.monotonic()+90
            try:
                while not parent_end.poll(.2):
                    if stop_flag:
                        return
                    monitor()
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f'worker {f} did not become ready')
                info = parent_end.recv()
            finally:
                parent_end.close()
            if info['pid'] != p.pid or info['frames'] != f:
                raise RuntimeError('worker identity mismatch')
            workers_meta[str(f)] = {
                'frames': f,
                'tokens': tokens,
                'sock': str(sock_path),
                'shm_v2': mem.name,
                'nonce': nonce,
                'in_bytes': in_bytes,
                'out_offset': in_bytes,
                'out_bytes': out_bytes,
                'pid': p.pid,
                'warmup_calls': info['warmup_calls'],
                'model': str(models[f]),
                'model_sha256': sha(models[f]),
                'context_sha256': sha(models[f].with_name('encoder_contexts.bin')),
            }

        startup_s = time.monotonic() - t0
        context(runtime_dir, 'ready')

        manifest = {
            'status': 'ready',
            'protocol_version': 2,
            'dtype': 'float32-le',
            'mmproj': dict(dev=model_stat.st_dev, ino=model_stat.st_ino, size=model_stat.st_size,
                           mtime_ns=model_stat.st_mtime_ns, sha256=digest),
            'n_mel': 128,
            'n_embd': 2048,
            'supervisor_pid': os.getpid(),
            'startup_s': startup_s,
            'warmup_per_shape': warmup,
            'variant': variant,
            **(dict(w5_sha256=POOLED_SHA) if variant == 'pooled'
               else dict(w2_dir=str(w2_dir), mid_dir=str(MID))),
            'workers': workers_meta,
        }
        monitor()
        if stop_flag:
            raise RuntimeError('bridge stopped before readiness')
        durable(runtime_dir / 'ready-snapshot.json', manifest)
        durable(manifest_path, manifest)
        print(f'[{variant}-npu-bridge] ready in {startup_s:.3f}s manifest={runtime_dir / "manifest.json"}', flush=True)

        while not stop_flag:
            monitor()
            time.sleep(0.2)
    finally:
        try:
            durable(manifest_path, {'status':'stopping'})
        except OSError:
            pass
        # Snapshot XRT before shutting down workers
        try:
            context(runtime_dir, 'before-shutdown')
        except BaseException:
            pass
        # Cleanly signal all workers to stop
        for f, p in procs.items():
            if p.is_alive():
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.monotonic()+15
        for p in procs.values():
            p.join(max(0,deadline-time.monotonic()))
        for mem in shms.values():
            try:
                mem.close()
            except OSError:
                pass
            try:
                mem.unlink()
            except (FileNotFoundError, OSError):
                pass
        for sp in socks.values():
            try:
                sp.unlink()
            except FileNotFoundError:
                pass
        shutil.rmtree(sock_dir, ignore_errors=True)
        exits = {str(f): p.exitcode for f, p in procs.items()}
        durable(manifest_path, {'status':'stopped' if stop_flag and not any(
            code != 0 for code in exits.values()) else 'failed'})
        durable(runtime_dir / 'shutdown.json', {
            'exits': exits,
            'resources': resources,
            'after_context_clean': 'No hardware contexts running' in context(runtime_dir, 'after'),
        })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-dir', type=Path, required=True)
    p.add_argument('--variant', choices=('midpoint', 'pooled'), default='midpoint')
    p.add_argument('--w2', type=Path, default=DEFAULT_W2)
    p.add_argument('--warmup', type=int, default=4, help='Startup warmups per shape (default 4 = 1 first + 3 warmups)')
    a = p.parse_args()
    os.umask(0o077)
    serve(a.runtime_dir, a.w2, a.warmup, a.variant)


if __name__ == '__main__':
    main()
