"""Stage 4 (encoder-shm-iobind): Zero-copy POSIX SharedMemory IPC + ORT IOBinding + intra=1 on exact 67bc8a7 (encoder-lite12) models."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import gc
import json
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_c1 import guarded
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha
from run_encoder_pairfusion import GIB, limits, read
from run_encoder_latency import stamp, span, counter as lat_counter, accel_fdinfo
from run_encoder_optcall import manifest
from run_encoder_opt3 import FRAMES, CELLS, PROV_EXTRA
from run_encoder_frontsplit import WINDOW_PLAN, shape_worker_frontsplit

BASE = ROOT / 'results/encoder-shm-iobind'
PLAN = ROOT / 'experiments/encoder-shm-iobind/plan.json'
PREV_LITE12 = ROOT / 'results/encoder-lite12/lite12-20261213T083242Z-7de96c'


def prepare_plan(d):
    limits(6)
    prev_plan = read(PREV_LITE12 / 'private/plan.json')
    models_cand = copy.deepcopy(prev_plan['models']['candidate'])
    for f in FRAMES:
        m = models_cand[str(f)]
        src = Path(m['source'])
        assert sha(src / 'encoder.onnx') == m['model_sha256']
        assert sha(src / 'encoder_contexts.bin') == m['context_sha256']
    cases = copy.deepcopy(prev_plan['cases'])
    for c in cases:
        for w in c['windows']:
            ref_path = PREV_LITE12 / 'private/functional' / (w['key'] + '.candidate.f32')
            assert ref_path.is_file()
            w['references']['baseline'] = {'path': str(ref_path), 'sha256': sha(ref_path)}
    groups = {g: manifest(cases, g) for g in ('functional', *CELLS)}
    assert all(len(g['requests']) == (36 if k == 'functional' else 28) for k, g in groups.items())
    p = d / 'private/plan.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    durable(p, {
        'baseline_run': str(PREV_LITE12),
        'runtime_provider_extra': PROV_EXTRA,
        'models': {'baseline': models_cand, 'candidate': copy.deepcopy(models_cand)},
        'cases': cases,
        'groups': groups,
        'candidate_contexts': {str(f): len(WINDOW_PLAN[f]['conv_chunks']) + 2 for f in FRAMES},
        'baseline_contexts': {str(f): len(WINDOW_PLAN[f]['conv_chunks']) + 2 for f in FRAMES},
    })
    durable(d / 'prepared.json', {'status': 'prepared', 'plan_sha256': sha(p), 'models_unchanged': True})


def shape_worker_shm(directory, group, frames, fd, shm_in_name, shm_out_name):
    import numpy as np
    start = stamp()
    import onnxruntime as ort

    plan = read(directory / 'private/plan.json')
    backend = 'candidate'
    model = plan['models'][backend][str(frames)]
    folder = directory / 'private' / group / str(frames)
    folder.mkdir(parents=True, exist_ok=True)
    registered = [r for r in plan['groups'][group]['requests'] if r['frames'] == frames]
    tokens = frames // 100 * 13

    shm_in = shared_memory.SharedMemory(name=shm_in_name)
    shm_out = shared_memory.SharedMemory(name=shm_out_name)
    in_buf = np.ndarray((1, 128, frames), dtype=np.float32, buffer=shm_in.buf)
    out_buf = np.ndarray((tokens, 2048), dtype=np.float32, buffer=shm_out.buf)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_profiling = group == 'functional'
    opts.profile_file_prefix = str(folder / 'profile')

    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers, provider_options)

    p_opts = {'cache_dir': str(folder / 'runtime'), **PROV_EXTRA}
    load = stamp()
    session = StrictSession(
        str(Path(model['source']) / 'encoder.onnx'),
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
    loaded = stamp()

    c = Connection(fd)
    events = []
    seq = 0
    metadata = {
        'pid': os.getpid(), 'backend': backend, 'frames': frames, 'profile_enabled': opts.enable_profiling,
        'import_ms': (load[0] - start[0]) / 1e6, 'session_load': span(load, loaded),
        'registered_request_ids': [r['request_id'] for r in registered],
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'clock': vars(time.get_clock_info('perf_counter')),
        'profiling_start_time_ns': session.get_profiling_start_time_ns() if opts.enable_profiling else None,
        'clock_samples': {'perf_ns': time.perf_counter_ns(), 'realtime_ns': time.time_ns()},
        'accel_fdinfo': accel_fdinfo(),
        'provider_options_extra': PROV_EXTRA,
        'ipc_mode': 'posix_shared_memory_iobinding',
        'intra_op_num_threads': 1,
    }
    c.send(metadata)
    try:
        while True:
            msg = c.recv()
            if msg[0] == 'counter':
                c.send(lat_counter(folder, msg[1]))
                continue
            if msg[0] == 'clock':
                c.send(stamp())
                continue
            if msg[0] == 'finish':
                assert seq == len(registered)
                prof = session.end_profiling() if opts.enable_profiling else None
                report = {'metadata': metadata, 'events': events, 'profile': prof}
                durable(folder / 'events.json', report)
                c.send(report)
                break
            assert msg[0] == 'run_shm' and seq < len(registered)
            r = registered[seq]
            a = stamp()
            session.run_with_iobinding(io_binding)
            b = stamp()
            c.send(('ok', [tokens, 2048]))
            events.append(dict(r, pid=os.getpid(), ort_run_ordinal=seq, session_run=span(a, b), response_shape=[tokens, 2048]))
            seq += 1
    finally:
        c.close()
        del io_binding, in_ov, out_ov, session
        gc.collect()
        shm_in.close()
        shm_out.close()


def group_run_shm(directory, group, runner):
    """Run candidate group using zero-copy POSIX SharedMemory + IOBinding workers with exact same timing boundary."""
    import numpy as np
    from wide_gemm_probe import context

    plan = read(directory / 'private/plan.json')
    manifest_ = plan['groups'][group]
    folder = directory / 'private' / group
    folder.mkdir(parents=True, exist_ok=True)
    backend = 'candidate'
    windows = {w['key']: w for c in plan['cases'] for w in c['windows']}
    requests = {r['request_id']: r for r in manifest_['requests']}
    arrays = {k: np.fromfile(w['mel'], '<f4').reshape(1, 128, w['frames']) for k, w in windows.items()}
    assert 'No hardware contexts running' in context(folder, 'contexts-before-load')

    connections, processes, logs, ready = {}, {}, [], {}
    shms, in_arrs, out_arrs = [], {}, {}
    snapshots, clock, calls, rows, worker, exits = [], [], [], [], {}, {}
    success = False

    def counters(label):
        values = {}
        label = f's{len(snapshots):03d}-' + label
        for f, c in connections.items():
            c.send(('counter', label))
            values[str(f)] = c.recv()
        snapshots.append({'label': label, 'completed_requests': len(rows), 'workers': values})
        return values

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
            a = stamp()
            cmd = [sys.executable, '-B', runner, 'shape-worker-shm', directory,
                   '--group', group, '--frames', f, '--fd', child.fileno(),
                   '--shm-in', si.name, '--shm-out', so.name]
            p = subprocess.Popen(list(map(str, cmd)), pass_fds=(child.fileno(),),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes[f] = p
            child.close()
            c = Connection(parent.detach())
            connections[f] = c
            meta = c.recv()
            meta['spawn_to_ready'] = span(a, stamp())
            ready[str(f)] = meta
            assert meta['registered_request_ids'] == [r['request_id'] for r in manifest_['requests'] if r['frames'] == f]
            assert meta['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            for _ in range(3):
                a = stamp()
                c.send(('clock',))
                w = c.recv()
                b = stamp()
                assert a[0] <= w[0] <= b[0]
                clock.append({'frames': f, 'parent': span(a, b), 'worker_perf_ns': w[0]})
        counters('before-all')
        phase = None
        for call in manifest_['calls']:
            if call['phase'] != phase:
                if phase is not None:
                    counters('after-' + phase)
                phase = call['phase']
                counters('before-' + phase)
            result = dict(call)
            out, parent_rows, prep, back = [], [], [], []
            a = stamp()
            for rid in call['requests']:
                r = requests[rid]
                w = windows[r['window_key']]
                f = r['frames']
                c = connections[f]
                t = stamp()
                x = np.require(arrays[r['window_key']], dtype=np.float32, requirements=['C'])
                u = stamp()
                prep.append(span(t, u))
                t = stamp()
                np.copyto(in_arrs[f], x)
                c.send(('run_shm',))
                ok, shape = c.recv()
                assert ok == 'ok'
                y = out_arrs[f].copy()
                u = stamp()
                back.append(span(t, u))
                out.append(y)
                parent_rows.append(dict(r, parent_prepare=prep[-1], parent_backend=back[-1], output_shape=list(y.shape)))
            t = stamp()
            joined = np.concatenate(out, axis=0)
            u = stamp()
            end = stamp()
            result.update(total=span(a, end), prepare=prep, backend=back, join=span(t, u))
            for r, y in zip(parent_rows, out):
                w = windows[r['window_key']]
                assert list(y.shape) == w['shape'] and np.isfinite(y).all()
                cpu = np.fromfile(w['references']['cpu']['path'], '<f4').reshape(w['shape'])
                assert not np.any(np.all(y == 0, axis=1) & np.any(cpu != 0, axis=1))
                assert not np.any(np.all(y == 0, axis=0) & np.any(cpu != 0, axis=0))
                expected = directory / 'private/functional' / (w['key'] + '.candidate.f32')
                if group == 'functional':
                    if expected.exists():
                        assert y.tobytes() == expected.read_bytes(), 'Candidate repeat changed'
                    else:
                        y.tofile(expected)
                else:
                    assert y.tobytes() == expected.read_bytes(), 'Backend output changed from frozen reference'
                r.update(output_file=str(expected), output_sha256=sha(expected))
                rows.append(r)
            target = folder / (call['call_id'] + '.joined.f32')
            joined.tofile(target)
            result.update(output_file=target.name, output_sha256=sha(target))
            calls.append(result)
            durable(folder / 'progress.json', {'phase': phase, 'completed_calls': len(calls),
                                               'completed_requests': len(rows), 'backend': backend})
        counters('after-' + phase)
        counters('after-all')
        for f, c in connections.items():
            c.send(('finish',))
            worker[str(f)] = c.recv()
        durable(folder / 'events.json', {
            'status': 'completed', 'backend': backend, 'group': group,
            'profile_enabled': group == 'functional', 'ready': ready,
            'calls': calls, 'requests': rows, 'workers': worker,
            'counters': snapshots, 'clock_checks': clock,
        })
        success = True
    finally:
        for c in connections.values():
            try:
                c.close()
            except OSError:
                pass
        for f, p in processes.items():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=10)
            exits[str(f)] = {'pid': p.pid, 'returncode': p.returncode}
        for log in logs:
            log.close()
        del in_arrs, out_arrs
        for s in shms:
            try:
                s.close()
            except Exception:
                pass
            try:
                s.unlink()
            except Exception:
                pass
        durable(folder / 'worker-exits.json', {
            'workers': exits, 'group_reached_finish': success,
            'all_zero': len(exits) == 4 and all(v['returncode'] == 0 for v in exits.values()),
        })
    assert success and len(exits) == 4 and all(v['returncode'] == 0 for v in exits.values())
    assert 'No hardware contexts running' in context(folder, 'contexts-after-close')


def validate(d, phase):
    limits(6)
    plan = read(d / 'private/plan.json')
    for b in ('baseline', 'candidate'):
        for f in FRAMES:
            m = plan['models'][b][str(f)]
            s = Path(m['source'])
            assert sha(s / 'encoder.onnx') == m['model_sha256']
            assert sha(s / 'encoder_contexts.bin') == m['context_sha256']
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(w['mel']) == w['mel_sha256']
            for ref in w['references'].values():
                assert sha(ref['path']) == ref['sha256']
    assert available() >= 16 * GIB


def run_child(d, control, action, args, space, rss_stop, timeout_s, tag):
    folder = control / tag
    folder.mkdir(parents=True, exist_ok=True)
    runtime = asset(load_config(), 'npu_runtime_root') / 'ryzen-1.9.0-venv/bin/python'
    cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
           str(ROOT / 'npu/activate_npu.sh'), str(runtime), '-B', str(control / 'runner.py'),
           'child', '--control', str(control), '--action', action, str(d), *args]
    r = guarded(['prlimit', '--as=' + str(space * GIB), '--core=0', *cmd], folder, {
        'memory_enforcement': f'{space}GiB AS, {rss_stop}GiB RSS stop',
        'host_reserve_gib': 8, 'rss_stop_gib': rss_stop, 'child_timeout_s': timeout_s})
    assert r['exit_code'] == 0 and not r['remaining_processes'], f'{tag} failed: {r}'
    return r


def controller(d, stage, control):
    limits(12)
    before = model_processes()
    assert not before, f'Model processes present: {before}'
    assert available() >= 16 * GIB
    state = {'status': 'running', 'stage': stage, 'completed': [], 'services_before': before}
    durable(control / 'result.json', state)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage in ('prepare', 'all'):
            if not (d / 'prepared.json').exists():
                state['phase'] = 'prepare'
                durable(control / 'result.json', state)
                run_child(d, control, 'prepare', [], 6, 4, 180, 'prepare')
                state['completed'].append('prepare')
        if stage in ('functional', 'all'):
            if not (d / 'private/functional/events.json').exists():
                state['phase'] = 'functional'
                durable(control / 'result.json', state)
                run_child(d, control, 'validate', ['functional'], 6, 4, 180, 'validate-functional')
                run_child(d, control, 'group', ['functional'], 12, 8, 300, 'group-functional')
                shutil.copyfile(control / 'group-functional/resources.json', d / 'private/functional/resources.json')
                state['completed'].append('functional')
        if stage in ('measure', 'all'):
            run_child(d, control, 'validate', ['measure'], 6, 4, 180, 'validate-measure')
            for cell in CELLS:
                if (d / 'private' / cell / 'events.json').exists():
                    continue
                state['phase'] = f'measure:{cell}'
                durable(control / 'result.json', state)
                run_child(d, control, 'group', [cell], 12, 8, 300, f'group-{cell}')
                shutil.copyfile(control / f'group-{cell}/resources.json', d / 'private' / cell / 'resources.json')
                state['completed'].append(cell)
        if stage in ('audit', 'all'):
            state['phase'] = 'audit'
            durable(control / 'result.json', state)
            run_child(d, control, 'audit', [], 6, 4, 300, 'audit')
            state['completed'].append('audit')
    assert model_processes() == before
    state['status'] = 'completed'
    state['services_unchanged'] = True
    durable(control / 'result.json', state)
    return 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    lp = sub.add_parser('launch')
    lp.add_argument('directory', nargs='?', type=Path)
    lp.add_argument('--stage', default='all', choices=['prepare', 'functional', 'measure', 'audit', 'all'])
    cp = sub.add_parser('controller')
    cp.add_argument('directory', type=Path)
    cp.add_argument('--stage', required=True)
    cp.add_argument('--control', type=Path, required=True)
    ch = sub.add_parser('child')
    ch.add_argument('--control', type=Path, required=True)
    ch.add_argument('--action', required=True)
    ch.add_argument('directory', type=Path)
    ch.add_argument('arg', nargs='*')
    sw = sub.add_parser('shape-worker')
    sw.add_argument('directory', type=Path)
    sw.add_argument('--group', required=True)
    sw.add_argument('--frames', type=int, required=True)
    sw.add_argument('--fd', type=int, required=True)
    sws = sub.add_parser('shape-worker-shm')
    sws.add_argument('directory', type=Path)
    sws.add_argument('--group', required=True)
    sws.add_argument('--frames', type=int, required=True)
    sws.add_argument('--fd', type=int, required=True)
    sws.add_argument('--shm-in', required=True)
    sws.add_argument('--shm-out', required=True)
    a = p.parse_args()

    if a.mode == 'launch':
        assert PLAN.is_file()
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]
        if a.directory is None:
            d = BASE / ('shmiob-' + tag)
            d.mkdir(parents=True)
            durable(d / 'launch.json', {
                'created_utc': tag,
                'plan_sha256': sha(PLAN),
                'runtime_provider_extra': PROV_EXTRA,
                'baseline_run': str(PREV_LITE12),
                'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            })
        else:
            d = a.directory.resolve()
            assert d.is_relative_to(BASE) and (d / 'launch.json').exists()
        control = d / 'controllers' / (a.stage + '-' + tag)
        control.mkdir(parents=True)
        shutil.copyfile(__file__, control / 'runner.py')
        sources = ['run_encoder_shm_iobind.py', 'audit_encoder_shm_iobind.py', 'run_encoder_lite12.py',
                   'audit_encoder_lite12.py', 'run_encoder_frontsplit.py', 'run_encoder_opt3.py',
                   'run_encoder_optcall.py', 'run_encoder_pairfusion.py', 'run_encoder_c1.py',
                   'run_encoder_real_profile.py', 'run_encoder_latency.py', 'encoder_optaudit_stats.py',
                   'audit_encoder_diagnostics.py', 'audit_encoder_optaudit.py',
                   'audit_encoder_pairfusion.py', 'wide_gemm_probe.py']
        for name in sources:
            shutil.copyfile(ROOT / 'scripts' / name, control / name)
        durable(control / 'launch.json', {
            'stage': a.stage,
            'code': {k: sha(control / k) for k in sources},
            'plan_sha256': sha(PLAN),
            'startup_bytes': available(),
            'timeout_s': 1800,
        })
        cmd = ['env', 'PYTHONPATH=' + str(ROOT / 'scripts'), 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2',
               'MKL_NUM_THREADS=2', 'timeout', '--signal=TERM', '1800s', 'python3', '-B',
               control / 'runner.py', 'controller', d, '--stage', a.stage, '--control', control]
        shell = ('cd ' + shlex.quote(str(d)) + ' && ' + shlex.join(list(map(str, cmd)))
                 + ' >' + shlex.quote(str(control / 'controller.log'))
                 + ' 2>&1; tmux -L encoder-shmiob wait-for -S ' + shlex.quote('si-' + tag + '-done'))
        subprocess.run(['tmux', '-L', 'encoder-shmiob', '-f', '/dev/null', 'new-session', '-d', '-s', 'si-' + tag, shell], check=True)
        print(json.dumps({'run': str(d), 'control': str(control), 'signal': 'si-' + tag + '-done'}))
        return 0
    if a.mode == 'controller':
        return controller(a.directory.resolve(), a.stage, a.control.resolve())
    if a.mode == 'shape-worker':
        assert a.directory.resolve().is_relative_to(BASE)
        shape_worker_frontsplit(a.directory.resolve(), a.group, a.frames, a.fd)
        return 0
    if a.mode == 'shape-worker-shm':
        assert a.directory.resolve().is_relative_to(BASE)
        shape_worker_shm(a.directory.resolve(), a.group, a.frames, a.fd, a.shm_in, a.shm_out)
        return 0
    d = a.directory.resolve()
    assert d.is_relative_to(BASE)
    if a.action == 'prepare':
        prepare_plan(d)
    elif a.action == 'validate':
        validate(d, a.arg[0])
    elif a.action == 'group':
        grp = a.arg[0]
        if grp.endswith('baseline'):
            from run_encoder_optcall import group_run
            (d / 'private' / grp).mkdir(parents=True, exist_ok=True)
            group_run(d, grp, Path(__file__))
        else:
            group_run_shm(d, grp, Path(__file__))
    elif a.action == 'audit':
        from audit_encoder_shm_iobind import audit
        audit(d, a.control.resolve())
    else:
        raise ValueError(a.action)
    return 0


if __name__ == '__main__':
    sys.exit(main())
