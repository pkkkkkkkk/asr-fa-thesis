#!/usr/bin/env python3
"""Build/run M1 in a 4 GiB, two-CPU bounded job using synthetic Mel only."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import uuid
from project_config import ROOT, load_config, asset
from source_versions import engine_version

SOURCE = ROOT / 'scripts/encoder_reference'
BASE = ROOT / 'results/encoder-reference'
BUILD = BASE / 'build'
BINARY = BUILD / 'asr-encoder-reference'
ENGINE = ROOT / 'engines/llama.cpp'
LIBRARIES = ENGINE / 'build/bin'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def available_bytes():
    return 1024 * int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                           if line.startswith('MemAvailable:')))


def processes():
    found = []
    for directory in Path('/proc').glob('[0-9]*'):
        try:
            name = (directory / 'comm').read_text().strip()
            command = (directory / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
            if name in ('llama-server', 'qwen3-asr-cli') or (name.startswith('python') and '/asr-fa-server/pipeline_server.py' in command):
                found.append({'pid': int(directory.name), 'name': name, 'command': command})
        except OSError:
            pass
    return sorted(found, key=lambda row: row['pid'])


def effective_limits():
    relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
                    if line.startswith('0::'))
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    limits = {name: (group / name).read_text().strip() for name in ('memory.max', 'memory.swap.max', 'cpu.max')}
    if limits['memory.max'] != str(4 * 1024**3) or limits['memory.swap.max'] != '0':
        raise RuntimeError('Worker must run in the configured 4 GiB/no-swap job')
    quota, period = map(int, limits['cpu.max'].split())
    if quota > 2 * period:
        raise RuntimeError('CPU quota exceeds the two-core budget')
    return limits


def signatures():
    paths = [SOURCE / 'CMakeLists.txt', SOURCE / 'encoder_reference.cpp',
             ENGINE / 'tools/mtmd/clip.h', ENGINE / 'tools/mtmd/mtmd.h',
             ENGINE / 'ggml/include/ggml.h', ENGINE / 'ggml/include/ggml-backend.h']
    paths += [LIBRARIES / name for name in ('libmtmd.so', 'libggml.so', 'libggml-base.so', 'libggml-cpu.so')]
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def worker(args, config, directory):
    report = {'status': 'running', 'action': args.worker, 'limits': effective_limits(),
              'scope': 'M1 audio tower only; synthetic Mel; no text decoder/FA/server',
              'config': config['_file'], 'tool_source_sha256': sha(Path(__file__)),
              'project_dirty': bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain']).strip()),
              'project_commit': subprocess.check_output(
                  ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()}
    destination = directory / 'result.json'
    before = processes()
    report['services_before'] = before
    started = time.monotonic()
    write(destination, report)
    try:
        if args.worker == 'build':
            configure = ['cmake', '-S', str(SOURCE), '-B', str(BUILD), '-DCMAKE_BUILD_TYPE=Release']
            command = ['cmake', '--build', str(BUILD), '--parallel', '1']
            report.update(configure=configure, build=command)
            for cmd in (configure, command):
                subprocess.run(cmd, check=True)
            build_info = {'status': 'passed', 'binary': str(BINARY), 'binary_sha256': sha(BINARY),
                          'signatures': signatures(), 'compiler': subprocess.check_output(
                              ['c++', '--version'], text=True).splitlines()[0],
                          'configure': configure, 'build': command}
            write(BUILD / 'build-info.json', build_info)
            report['build_info'] = build_info
        else:
            if available_bytes() < 8 * 1024**3:
                raise RuntimeError('Less than 8 GiB available before encoder initialization')
            if sum(row['name'] == 'llama-server' for row in before) > 1:
                raise RuntimeError('Multiple pre-existing ASR servers; refusing this workload')
            old = json.loads((BUILD / 'build-info.json').read_text())
            if old['binary_sha256'] != sha(BINARY) or old['signatures'] != signatures():
                raise RuntimeError('Reference tool/engine headers or libraries changed; rebuild the tool first')
            model = asset(config, 'asr_mmproj')
            report['model'] = {'path': str(model), 'bytes': model.stat().st_size, 'sha256': sha(model)}
            report['model_hash_precedes_load'] = True
            report['timing_context'] = 'Shared host; hashing warms file cache; not a cold-load or GPU/NPU speed benchmark'
            report['engine_source'] = engine_version('llama.cpp')
            report['binary_sha256'] = old['binary_sha256']
            report['library_and_header_signatures'] = old['signatures']
            native_dir = directory / 'native'
            command = [str(BINARY), '--model', str(model), '--output', str(native_dir),
                       '--threads', '2', '--frames', '800', '--seed', str(args.seed),
                       '--warmups', '1', '--repeats', '3']
            report['native_command'] = command
            write(destination, report)
            env = os.environ.copy()
            env.update(LD_LIBRARY_PATH=str(LIBRARIES), OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            for name in ('MTMD_DEBUG_EMBEDDINGS', 'MTMD_BACKEND_DEVICE', 'GGML_BACKEND_PATH'):
                env.pop(name, None)
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            with (directory / 'native.log').open('w') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    while child.poll() is None:
                        if available_bytes() < 4 * 1024**3:
                            raise RuntimeError('Host available memory fell below the 4 GiB reserve')
                        time.sleep(0.25)
                    report['native_exit_code'] = child.returncode
                    if child.returncode:
                        raise RuntimeError('Native reference failed; inspect native.json/native.log')
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait(timeout=15)
            native = json.loads((native_dir / 'native.json').read_text())
            assert native['status'] == 'passed' and native['repeat_bitwise_stable']
            assert native['use_gpu'] is False and native['input_shape'] == [1,128,800]
            assert not native['loads_text_model'] and not native['loads_fa'] and not native['starts_server']
            assert len(native['cases']) == 2
            for case in native['cases']:
                assert case['output_shape'] == [104,2048] and case['output_stats']['nonfinite'] == 0
                assert len(case['runs']) == 3 and all(row['vs_first_measured']['bitwise_equal'] for row in case['runs'])
            report['native'] = native
            report['array_sha256'] = {path.name: sha(path) for path in native_dir.glob('*.f32')}
            assert report['model']['sha256'] == sha(model), 'Model file changed during the run'
        after = processes()
        report['services_after'] = after
        if before != after:
            raise RuntimeError('Existing model service set/arguments changed during the job')
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        write(destination, report)
    print(json.dumps({'status': 'passed', 'result': str(destination)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--worker', choices=('build','run'), help=argparse.SUPPRESS)
    parser.add_argument('--run-dir', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.seed <= 0xffffffff:
        parser.error('seed must be a nonzero uint32')
    config = load_config(args.config)
    action = args.worker or ('build' if args.build_only else 'run')
    if args.worker:
        assert args.run_dir and args.run_dir.resolve().is_relative_to(BASE.resolve())
        worker(args, config, args.run_dir.resolve())
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    directory = BASE / (action + '-' + stamp)
    unit = 'asr-fa-m1-' + action + '-' + stamp.lower()
    command = ['systemd-run', '--user', '--wait', '--pipe', '--collect', '--unit', unit,
        '-p', 'MemoryMax=4G', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%',
        '-p', 'RuntimeMaxSec=600', '-p', 'TimeoutStopSec=15', '-p', 'KillMode=control-group', '-p', 'LimitCORE=0',
        '--setenv', 'PYTHONDONTWRITEBYTECODE=1',
        '/usr/bin/python3', str(ROOT / 'npu/run_npu_job.py'), '--report', str(directory / 'resources.json'),
        '--memory-gib', '4', '--', '/usr/bin/python3', str(Path(__file__).resolve()),
        '--worker', action, '--run-dir', str(directory), '--config', config['_file'], '--seed', str(args.seed)]
    if args.dry_run:
        print(json.dumps({'action': action, 'model': config['paths']['asr_mmproj'], 'binary': str(BINARY),
            'command': command, 'starts_llama_server': False, 'loads_text_model': False,
            'input': [1,128,800], 'expected_output': [104,2048], 'result_dir': str(directory)}, indent=2))
        return
    if available_bytes() < 8 * 1024**3:
        raise SystemExit('Need at least 8 GiB available before starting this bounded job')
    if action == 'run' and not (BINARY.is_file() and (BUILD / 'build-info.json').is_file()):
        raise SystemExit('Build the reference tool first with --build-only')
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / 'job.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory.mkdir()
        try:
            with (directory / 'job.log').open('w') as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f'Bounded {action} job failed; inspect {directory}/job.log')
            result = json.loads((directory / 'result.json').read_text())
            resources = json.loads((directory / 'resources.json').read_text())
            if result['status'] != 'passed' or resources.get('exit_code') != 0 or resources['status'] != 'finished':
                raise RuntimeError('Incomplete result/resource record')
            print(json.dumps({'status': 'passed', 'action': action, 'result_dir': str(directory),
                'kernel_memory_peak_bytes': int(resources['kernel_memory_peak']),
                'exit_code': resources['exit_code']}, indent=2))
        finally:
            subprocess.run(['systemctl', '--user', 'stop', unit], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
