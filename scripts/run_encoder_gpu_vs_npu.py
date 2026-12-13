"""Contemporaneous 4-round paired call-cost benchmark: Native Vulkan GPU vs final best NPU (lite12 + zero-copy SHM + ORT IOBinding + intra=1)."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gc
import json
from multiprocessing import shared_memory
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
import threading
import time
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_real_profile import available, durable, LOCK, model_processes, sha, gpu_memory, native_signatures
from run_encoder_c1 import guarded, descendants, still_owned
from run_encoder_latency import counter as lat_counter
from run_encoder_opt3 import PROV_EXTRA

BASE = ROOT / 'results/encoder-gpu-vs-npu'
PLAN_SPEC = ROOT / 'experiments/encoder-gpu-vs-npu/plan.json'
REAL = ROOT / 'results/encoder-real-mel/20261211T105235Z-03ba34'
LITE12 = ROOT / 'results/encoder-lite12/lite12-20261213T083242Z-7de96c'
GIB = 1024 ** 3
FRAMES = (800, 400, 500, 700)
CONTEXTS = {800: 4, 400: 3, 500: 4, 700: 4}
CPU_OP_COUNTS = {800: 2, 400: 0, 500: 2, 700: 2}
CPU_OP_NAMES = {800: {'Split', 'Concat'}, 400: set(), 500: {'Split', 'Concat'}, 700: {'Split', 'Concat'}}


def read(p):
    return json.loads(Path(p).read_text())


def prepare(directory):
    windows = read(REAL / 'private/windows.json')['windows']
    provenance = read(REAL / 'private/provenance.json')
    assert provenance['native_signatures'] == native_signatures()
    lite_plan = read(LITE12 / 'private/plan.json')
    npu_models = {}
    for f in FRAMES:
        m = lite_plan['models']['candidate'][str(f)]
        src = Path(m['source'])
        assert sha(src / 'encoder.onnx') == m['model_sha256']
        assert sha(src / 'encoder_contexts.bin') == m['context_sha256']
        npu_models[str(f)] = {
            'source': str(src),
            'model_sha256': m['model_sha256'],
            'context_sha256': m['context_sha256'],
            'expected_contexts': CONTEXTS[f],
        }
    cases = []
    for c in provenance['cases']:
        assert sha(Path(c['wav'])) == c['wav_sha256'] and sha(Path(c['pcm'])) == c['pcm_sha256']
        rows = []
        for w in windows:
            if w['case_id'] != c['id']:
                continue
            assert sha(Path(w['mel'])) == w['mel_sha256'] and sha(Path(w['gpu'])) == w['gpu_sha256']
            expected_npu = LITE12 / 'private/functional' / (w['key'] + '.candidate.f32')
            assert expected_npu.is_file()
            rows.append({
                'key': w['key'],
                'frames': w['frames_padded'],
                'mel': w['mel'],
                'mel_sha256': w['mel_sha256'],
                'expected': w['gpu'],
                'gpu_sha256': w['gpu_sha256'],
                'npu_expected': str(expected_npu),
                'npu_sha256': sha(expected_npu),
                'shape': w['output_shape'],
            })
        assert len(rows) == 2 and rows[0]['frames'] == 800
        cases.append({'id': c['id'], 'duration_s': c['n_samples'] / 16000, 'windows': rows})
    assert len(cases) == 6 and Counter(w['frames'] for c in cases for w in c['windows']) == {800: 6, 400: 3, 500: 1, 700: 2}
    durable(directory / 'private/plan.json', {
        'cases': cases,
        'model': str(asset(load_config(), 'asr_mmproj')),
        'npu_models': npu_models,
        'npu_models_run': str(LITE12),
        'runtime_provider_extra': PROV_EXTRA,
        'native_signatures': provenance['native_signatures'],
        'windows_source_sha256': sha(REAL / 'private/windows.json'),
        'plan_spec_sha256': sha(PLAN_SPEC),
    })


def shape_worker(directory, round_id, frames, fd, diagnostic, shm_in_name, shm_out_name):
    begin = time.perf_counter()
    import numpy as np
    import onnxruntime as ort
    import_ms = (time.perf_counter() - begin) * 1000

    plan = read(directory / 'private/plan.json')
    model_src = Path(plan['npu_models'][str(frames)]['source'])
    folder = directory / 'private' / ('diagnostic' if diagnostic else f'r{round_id}-npu') / str(frames)
    folder.mkdir(parents=True, exist_ok=True)
    tokens = frames // 100 * 13

    shm_in = shared_memory.SharedMemory(name=shm_in_name)
    shm_out = shared_memory.SharedMemory(name=shm_out_name)
    in_buf = np.ndarray((1, 128, frames), dtype=np.float32, buffer=shm_in.buf)
    out_buf = np.ndarray((tokens, 2048), dtype=np.float32, buffer=shm_out.buf)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_profiling = diagnostic
    opts.profile_file_prefix = str(folder / 'profile')

    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers, provider_options)

    p_opts = {'cache_dir': str(folder / 'runtime'), **PROV_EXTRA}
    start = time.perf_counter()
    session = StrictSession(
        str(model_src / 'encoder.onnx'),
        sess_options=opts,
        providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
        provider_options=[p_opts, {}],
    )
    session.disable_fallback()
    io_binding = session.io_binding()
    in_ov = ort.OrtValue.ortvalue_from_numpy(in_buf)
    out_ov = ort.OrtValue.ortvalue_from_numpy(out_buf)
    io_binding.bind_ortvalue_input('mel', in_ov)
    io_binding.bind_ortvalue_output('audio_embeddings', out_ov)
    session_load_ms = (time.perf_counter() - start) * 1000

    connection = Connection(fd)
    connection.send({
        'pid': os.getpid(),
        'session_load_ms': session_load_ms,
        'library_import_ms': import_ms,
        'intra_op_num_threads': 1,
        'ipc_mode': 'posix_shared_memory_iobinding',
        'provider_options_extra': PROV_EXTRA,
    })
    try:
        while True:
            message = connection.recv()
            command = message[0]
            if command == 'close':
                break
            if command == 'run_shm':
                session.run_with_iobinding(io_binding)
                connection.send('ok')
            elif command == 'counters':
                connection.send(lat_counter(folder, message[1]))
            elif command == 'profile':
                events = read(Path(session.end_profiling()))
                counts = Counter(e['args']['provider'] for e in events if e.get('args', {}).get('provider'))
                expected_counts = {'VitisAIExecutionProvider': CONTEXTS[frames]}
                if CPU_OP_COUNTS[frames] > 0:
                    expected_counts['CPUExecutionProvider'] = CPU_OP_COUNTS[frames]
                assert dict(counts) == expected_counts, f'{frames}: got {dict(counts)} expected {expected_counts}'
                cpu_ops = {e['args']['op_name'] for e in events if e.get('args', {}).get('provider') == 'CPUExecutionProvider'}
                assert cpu_ops == CPU_OP_NAMES[frames], f'{frames}: got {cpu_ops} expected {CPU_OP_NAMES[frames]}'
                connection.send({'providers': dict(counts), 'cpu_ops': sorted(cpu_ops)})
            else:
                raise RuntimeError('Unknown private worker command')
    finally:
        connection.close()
        del io_binding, in_ov, out_ov, session
        gc.collect()
        shm_in.close()
        shm_out.close()


def npu(directory, round_id, diagnostic=False):
    begin = time.perf_counter()
    import numpy as np
    from wide_gemm_probe import context
    import_ms = (time.perf_counter() - begin) * 1000

    plan = read(directory / 'private/plan.json')
    cases = plan['cases'] if round_id % 2 else list(reversed(plan['cases']))
    folder = directory / 'private' / ('diagnostic' if diagnostic else f'r{round_id}-npu')
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {c['id']: [(w, np.fromfile(w['mel'], '<f4').reshape(1, 128, w['frames'])) for w in c['windows']] for c in cases}
    expected = {c['id']: b''.join(Path(w['npu_expected']).read_bytes() for w in c['windows']) for c in cases}
    assert 'No hardware contexts running' in context(folder, 'contexts-before-load')

    connections, processes, logs = {}, {}, []
    shms, in_arrs, out_arrs = [], {}, {}
    loads, ready_times, worker_imports, worker_pids = {}, {}, {}, {}
    try:
        for f in FRAMES:
            tokens = f // 100 * 13
            si = shared_memory.SharedMemory(create=True, size=1 * 128 * f * 4)
            so = shared_memory.SharedMemory(create=True, size=tokens * 2048 * 4)
            shms.extend([si, so])
            in_arrs[f] = np.ndarray((1, 128, f), dtype=np.float32, buffer=si.buf)
            out_arrs[f] = np.ndarray((tokens, 2048), dtype=np.float32, buffer=so.buf)

            parent, child = socket.socketpair()
            log = (folder / f'worker-{f}.log').open('wb')
            logs.append(log)
            command = [
                sys.executable, '-B', directory / 'runner.py', 'shape-worker', directory,
                '--round', str(round_id), '--frames', str(f), '--fd', str(child.fileno()),
                '--shm-in', si.name, '--shm-out', so.name,
            ]
            if diagnostic:
                command += ['--profile']
            clock = time.perf_counter()
            process = subprocess.Popen(
                list(map(str, command)), pass_fds=(child.fileno(),),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            child.close()
            connection = Connection(parent.detach())
            connections[f] = connection
            processes[f] = process
            metadata = connection.recv()
            ready_times[str(f)] = (time.perf_counter() - clock) * 1000
            loads[str(f)] = metadata['session_load_ms']
            worker_imports[str(f)] = metadata['library_import_ms']
            worker_pids[str(f)] = metadata['pid']

        def call(rows):
            start = time.perf_counter()
            prepare_ms = 0.0
            backend_ms = 0.0
            parts = []
            for w, x in rows:
                f = w['frames']
                clock = time.perf_counter()
                value = np.require(x, dtype=np.float32, requirements=['C'])
                prepare_ms += (time.perf_counter() - clock) * 1000
                clock = time.perf_counter()
                np.copyto(in_arrs[f], value)
                connections[f].send(('run_shm',))
                ok = connections[f].recv()
                assert ok == 'ok'
                y = out_arrs[f].copy()
                backend_ms += (time.perf_counter() - clock) * 1000
                parts.append(y)
            clock = time.perf_counter()
            joined = np.concatenate(parts, axis=0)
            join_ms = (time.perf_counter() - clock) * 1000
            total_ms = (time.perf_counter() - start) * 1000
            assert np.isfinite(joined).all()
            return {'total_ms': total_ms, 'prepare_ms': prepare_ms, 'backend_ms': backend_ms, 'join_ms': join_ms}, joined

        def counters(label):
            per_shape = {}
            for f, connection in connections.items():
                connection.send(('counters', label))
                per_shape[str(f)] = connection.recv()
            return per_shape

        before_all = counters('contexts-before-all')
        first, warm = [], []
        representatives = {f: next(row for c in cases for row in arrays[c['id']] if row[0]['frames'] == f) for f in FRAMES}
        if not diagnostic:
            for f in FRAMES:
                row = representatives[f]
                v, y = call([row])
                assert y.tobytes() == Path(row[0]['npu_expected']).read_bytes()
                first.append({'frames': f, 'timing': v})
                for _ in range(3):
                    v, y = call([row])
                    assert y.tobytes() == Path(row[0]['npu_expected']).read_bytes()
                    warm.append({'frames': f, 'timing': v})
        before_formal = counters('contexts-before-formal')
        records = []
        providers = Counter()
        cpu_ops_by_shape = {}
        if diagnostic:
            for f in FRAMES:
                v, y = call([representatives[f]])
                assert y.tobytes() == Path(representatives[f][0]['npu_expected']).read_bytes()
                connections[f].send(('profile',))
                prof = connections[f].recv()
                providers.update(prof['providers'])
                cpu_ops_by_shape[str(f)] = prof['cpu_ops']
        else:
            for i, c in enumerate(cases):
                timing, y = call(arrays[c['id']])
                assert y.tobytes() == expected[c['id']]
                path = folder / (str(i) + '.f32')
                y.tofile(path)
                records.append({
                    'id': c['id'], 'timing': timing,
                    'output_file': path.name, 'sha256': sha(path), 'elements': int(y.size),
                })
        after_formal = counters('contexts-after-formal')

        sum_before_all = sum(v['completed'] for v in before_all.values())
        sum_before_formal = sum(v['completed'] for v in before_formal.values())
        sum_after_formal = sum(v['completed'] for v in after_formal.values())
        expected_formal = 15 if diagnostic else 45
        expected_warmup = 0 if diagnostic else 60
        assert sum_before_formal - sum_before_all == expected_warmup, f'warmup XRT {sum_before_formal - sum_before_all} != {expected_warmup}'
        assert sum_after_formal - sum_before_formal == expected_formal, f'formal XRT {sum_after_formal - sum_before_formal} != {expected_formal}'

        durable(folder / 'native.json', {
            'status': 'completed',
            'backend': 'npu',
            'round': round_id,
            'library_init_ms': import_ms,
            'session_load_ms': loads,
            'worker_start_to_ready_ms': ready_times,
            'worker_library_import_ms': worker_imports,
            'worker_pids': worker_pids,
            'model_load_ms': sum(ready_times.values()),
            'model_load_scope': 'four worker processes from spawn to ready, including imports, SHM setup, IOBinding, and session cache load',
            'first_by_shape': first,
            'warmup': warm,
            'calls': records,
            'profiling_enabled': diagnostic,
            'diagnostic_providers': dict(providers),
            'diagnostic_cpu_ops_by_shape': cpu_ops_by_shape,
            'warmup_xrt_completed': sum_before_formal - sum_before_all,
            'formal_xrt_submitted': expected_formal,
            'formal_xrt_completed': sum_after_formal - sum_before_formal,
            'total_round_xrt_completed': sum_after_formal - sum_before_all,
            'counter_snapshots': {
                'before_all': before_all,
                'before_formal': before_formal,
                'after_formal': after_formal,
            },
            'resident_shape_sessions': 4,
            'resident_shape_processes': 4,
            'ipc_mode': 'posix_shared_memory_iobinding',
            'intra_op_num_threads': 1,
            'runtime_provider_extra': PROV_EXTRA,
            'ipc_included_in_backend_ms': True,
        })
    finally:
        for connection in connections.values():
            try:
                connection.send(('close',))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in processes.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
        for connection in connections.values():
            connection.close()
        for log in logs:
            log.close()
        in_arrs.clear()
        out_arrs.clear()
        gc.collect()
        for s in shms:
            try:
                s.close()
            except OSError:
                pass
            try:
                s.unlink()
            except (FileNotFoundError, OSError):
                pass


def worker(directory):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS, (12 * GIB, 12 * GIB))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.update(
        THESIS_C1_SUPERVISED='1', THESIS_EXPERIMENT_AS_GIB='12',
        OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
    )
    state = {'status': 'waiting_for_lock'}
    before = model_processes()
    durable(directory / 'result.json', state)
    cpu = asset(load_config(), 'npu_runtime_root') / 'venv/bin/python'
    runtime = asset(load_config(), 'npu_runtime_root') / 'ryzen-1.9.0-venv/bin/python'

    def run(cmd, name, space=6, timeout=180, rss=4, watch_gpu=False):
        folder = directory / 'private' / name
        folder.mkdir(parents=True, exist_ok=True)
        state['phase'] = name
        durable(directory / 'result.json', state)
        stop = threading.Event()
        gpu = {'initial_bytes': gpu_memory(), 'peak_bytes': 0, 'reserve_breached': False}

        def monitor():
            while not stop.wait(.25):
                value = gpu_memory()
                if value is not None:
                    gpu['peak_bytes'] = max(gpu['peak_bytes'], value)
                if watch_gpu and value is not None and gpu['initial_bytes'] is not None and value - gpu['initial_bytes'] > 3 * GIB:
                    gpu['reserve_breached'] = True
                    for pid, row in still_owned(descendants(os.getpid())).items():
                        if pid != os.getpid() and row['ppid'] == os.getpid():
                            try:
                                os.kill(pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            result = guarded(
                ['prlimit', '--as=' + str(space * GIB), '--core=0', *cmd], folder,
                {
                    'memory_enforcement': 'per-process address space plus sampled descendant RSS; GPU growth checked separately',
                    'host_reserve_gib': 8, 'rss_stop_gib': rss, 'child_timeout_s': timeout,
                },
            )
            assert result['exit_code'] == 0 and not gpu['reserve_breached'], name + ' failed'
        finally:
            stop.set()
            thread.join()
            durable(folder / 'gpu-memory.json', gpu)

    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert available() >= 16 * GIB and not before
            runner = directory / 'runner.py'
            build = directory / 'build'
            run(['cmake', '-S', ROOT / 'scripts/encoder_call_cost', '-B', build, '-DCMAKE_BUILD_TYPE=Release'], 'configure')
            run(['cmake', '--build', build, '-j', '2'], 'build')
            run([cpu, '-B', runner, 'prepare', directory], 'prepare')
            plan = read(directory / 'private/plan.json')
            jobs = []
            for round_id in range(1, 5):
                for backend in (('gpu', 'npu') if round_id % 2 else ('npu', 'gpu')):
                    tag = f'r{round_id}-{backend}'
                    if backend == 'gpu':
                        cases = plan['cases'] if round_id % 2 else list(reversed(plan['cases']))
                        request = {'model': plan['model'], 'cases': cases, 'output': str(directory / 'private' / tag / 'output')}
                        request_path = directory / 'private' / (tag + '-request.json')
                        durable(request_path, request)
                        env = ['env', 'GGML_BACKEND_DL_PATH=' + str(ROOT / 'engines/llama.cpp/build/bin'), 'GGML_VK_VISIBLE_DEVICES=0']
                        run([*env, build / 'encoder-gpu-call-cost', request_path], tag, 12, 180, 4, True)
                    else:
                        cmd = [
                            '/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
                            ROOT / 'npu/activate_npu.sh', runtime, '-B', runner, 'npu', directory, '--round', str(round_id),
                        ]
                        run(cmd, tag, 12, 300, 8)
                    jobs.append({'round': round_id, 'backend': backend, 'tag': tag})
                    durable(directory / 'private/jobs.json', jobs)
            cmd = [
                '/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
                ROOT / 'npu/activate_npu.sh', runtime, '-B', runner, 'diagnostic', directory,
            ]
            run(cmd, 'diagnostic', 12, 300, 8)
            shutil.copyfile(ROOT / 'scripts/audit_encoder_gpu_vs_npu.py', directory / 'auditor.py')
            run([cpu, '-B', directory / 'auditor.py', directory], 'audit', 6, 180, 4)
            state['status'] = 'completed_gpu_vs_npu_measurement'
    except BaseException as exc:
        traceback.print_exc()
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        state['production_model_processes_unchanged'] = model_processes() == before
        durable(directory / 'result.json', state)
    return 0 if state['status'] == 'completed_gpu_vs_npu_measurement' else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('launch', 'worker', 'prepare', 'npu', 'diagnostic', 'shape-worker'))
    p.add_argument('directory', nargs='?', type=Path)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--frames', type=int)
    p.add_argument('--fd', type=int)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--shm-in', type=str)
    p.add_argument('--shm-out', type=str)
    a = p.parse_args()
    os.umask(0o077)

    def interrupted(signum, frame):
        raise InterruptedError(signum)

    signal.signal(signal.SIGTERM, interrupted)

    if a.action == 'launch':
        assert available() >= 16 * GIB and not model_processes()
        d = BASE / ('gpuvsnpu-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6])
        (d / 'private').mkdir(parents=True)
        shutil.copyfile(__file__, d / 'runner.py')
        names = [
            'experiments/encoder-gpu-vs-npu/plan.json',
            'scripts/run_encoder_gpu_vs_npu.py',
            'scripts/audit_encoder_gpu_vs_npu.py',
            'scripts/encoder_call_cost/gpu.cpp',
            'scripts/encoder_call_cost/CMakeLists.txt',
        ]
        for name in names:
            dest = d / 'sources' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        durable(d / 'launch.json', {
            'source_hashes': {n: sha(ROOT / n) for n in names},
            'plan_sha256': sha(PLAN_SPEC),
            'rounds': 4,
            'recordings': 6,
            'order': 'GPU/NPU then NPU/GPU; recording order reversed in even rounds',
            'cpu_affinity_count': 2,
            'gpu_host_threads': 8,
            'ort_intra_threads': 1,
            'runtime_provider_extra': PROV_EXTRA,
            'warmups_per_shape': 3,
            'host_reserve_gib': 8,
            'address_space_gib': {'build_and_audit': 6, 'gpu_and_npu': 12},
            'sampled_tree_rss_stop_gib': {'gpu': 4, 'npu': 8},
            'gpu_growth_stop_gib': 3,
            'per_child_deadline_s': {'cpu_and_gpu': 180, 'npu': 300},
            'outer_deadline_s': 1800,
            'npu_architecture': 'four resident shape-isolated processes, O3 use_lite=True tp_size=2 two-body models (3/4/4/4 EPContexts), zero-copy POSIX SharedMemory IPC + ORT IOBinding + intra=1, synchronous IPC included',
            'primary_profile_enabled': False,
            'boundary': 'ready host F32 Mel -> concatenated host F32 embeddings',
            'cold_definition': 'fresh process/library/model sessions; OS file cache is uncontrolled',
            'timed_io': False,
            'pcm_preprocessing_in_primary': False,
        })
        cmd = [
            'env', 'PYTHONPATH=' + str(ROOT / 'scripts'),
            'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2',
            'timeout', '--signal=TERM', '1800s',
            'python3', '-B', d / 'runner.py', 'worker', d,
        ]
        shell = 'cd ' + shlex.quote(str(d)) + ' && exec ' + shlex.join(list(map(str, cmd))) + ' >controller.log 2>&1'
        subprocess.run(['tmux', '-L', 'asr-gpu-vs-npu', '-f', '/dev/null', 'new-session', '-d', '-s', 'gvn-' + uuid.uuid4().hex[:6], shell], check=True)
        print(d)
    elif a.action == 'worker':
        return worker(a.directory)
    elif a.action == 'prepare':
        prepare(a.directory)
    elif a.action == 'shape-worker':
        shape_worker(a.directory, a.round, a.frames, a.fd, a.profile, a.shm_in, a.shm_out)
    else:
        npu(a.directory, a.round, a.action == 'diagnostic')
    return 0


if __name__ == '__main__':
    sys.exit(main())
