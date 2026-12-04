#!/usr/bin/env python3
"""M3 bounded preflight/compile/run; reuses immutable M1/M2 artifacts."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_reference import BASE as M1_BASE, available_bytes, processes, sha, write

BASE = ROOT / 'results/encoder-npu'
DEFAULT_EXPORT = ROOT / 'results/encoder-export/run-20261204T050328Z-ca71b5a4'
POLICY = ROOT / 'configs/encoder-npu-policy.json'


def validate_m2(directory, config):
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert json.loads((directory / 'result.json').read_text())['status'] == 'passed'
    assert json.loads((directory / 'verification.json').read_text())['status'] == 'passed'
    artifacts = json.loads((directory / 'export.json').read_text())['artifacts']
    for name in ('encoder_800.onnx', 'weights.f32'):
        assert sha(directory / name) == artifacts[name], 'M2 artifact changed: ' + name
    assert sha(asset(config, 'asr_mmproj')) == manifest['model']['sha256'], 'Source weights changed'
    reference = Path(manifest['m1_reference'])
    assert sha(reference / 'result.json') == manifest['m1_result_sha256']
    for name, digest in manifest['m1_arrays'].items():
        assert sha(reference / 'native' / name) == digest, 'M1 array changed: ' + name
    for name, digest in manifest['sources'].items():
        assert sha(ROOT / name) == digest, 'M2 source changed: ' + name
    return manifest, {name: artifacts[name] for name in ('encoder_800.onnx', 'weights.f32')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight', 'prepare', 'prepare-block', 'prepare-boundaries', 'prepare-refine', 'prepare-precision', 'prepare-controls', 'prepare-alignment', 'prepare-portable', 'compile', 'verify', 'verify-boundaries'))
    parser.add_argument('--config')
    parser.add_argument('--export-dir', type=Path, default=DEFAULT_EXPORT)
    parser.add_argument('--model', type=Path, help='Only for a separately recorded diagnostic graph')
    parser.add_argument('--data-storage', choices=('auto', 'unvectorized', 'vectorized'), default='auto')
    parser.add_argument('--study', default='', help='Group a bounded investigation without changing old records')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    policy = json.loads(POLICY.read_text())
    export_dir = args.export_dir.expanduser().resolve()
    model = args.model.expanduser().resolve() if args.model else export_dir / 'encoder_800.onnx'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    directory = BASE / ('run-' + stamp)
    plan = {'phase': args.phase, 'export_dir': str(export_dir), 'model': str(model),
            'result_dir': str(directory), 'memory_gib': policy['memory_gib'],
            'cpu_quota_percent': policy['cpu_quota_percent'], 'runtime_max_s': policy['runtime_max_s'],
            'host_reserve_gib': policy['host_reserve_gib'], 'data_storage': args.data_storage,
            'synthetic_only': True, 'config': config['_file'], 'study': args.study}
    if args.dry_run:
        print(json.dumps(plan, indent=2)); return
    required = max(8, policy['memory_gib'] + policy['host_reserve_gib']) * 1024**3
    if available_bytes() < required:
        raise RuntimeError('Need >=10 GiB available for 6 GiB job + 4 GiB reserve')
    before = processes()
    if sum(row['name'] == 'llama-server' for row in before) > 1:
        raise RuntimeError('Multiple ASR servers present')
    BASE.mkdir(parents=True, exist_ok=True)
    with (M1_BASE / 'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m2, artifacts = validate_m2(export_dir, config)
        directory.mkdir()
        (directory / 'policy.json').write_bytes(POLICY.read_bytes())
        source_names = ['scripts/run_encoder_npu.py', 'scripts/check_encoder_npu.py', 'scripts/verify_encoder_npu.py',
                        'npu/check_asr_encoder_npu.py', 'npu/asr_encoder/diagnostics.py', 'npu/asr_encoder/boundary_probes.py',
                        'npu/activate_npu.sh', 'npu/run_npu_job.py', 'configs/encoder-npu-policy.json']
        manifest = dict(plan, m2_result_sha256=sha(export_dir / 'result.json'),
                        m2_artifacts=artifacts, model_sha256=sha(model),
                        m1_reference=m2['m1_reference'], policy_sha256=sha(POLICY),
                        sources={name: sha(ROOT / name) for name in source_names},
                        services_before=before, source_weights=m2['model'],
                        project_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                        project_dirty=bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain']).strip()))
        for name in source_names:
            snapshot = directory / 'sources' / name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, snapshot)
            assert sha(snapshot) == manifest['sources'][name]
        if args.model:
            contract = model.parent / 'diagnostic.json'
            manifest['diagnostic_contract_sha256'] = sha(contract)
            manifest['diagnostic_contract'] = json.loads(contract.read_text())
            assert manifest['diagnostic_contract']['model_sha256'] == manifest['model_sha256'], 'Diagnostic model/contract mismatch'
            for case in manifest['diagnostic_contract']['cases']:
                for key in ('input', 'expected'):
                    assert sha(Path(case[key])) == case[key + '_sha256'], 'Diagnostic array changed'
        write(directory / 'manifest.json', manifest)
        unit = 'asr-fa-m3-' + stamp.lower()
        command = ['systemd-run', '--user', '--wait', '--pipe', '--unit', unit,
                   '-p', 'MemoryMax=6G', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%',
                   '-p', 'RuntimeMaxSec=600', '-p', 'TimeoutStopSec=15',
                   '-p', 'KillMode=control-group', '-p', 'LimitCORE=0',
                   '-p', 'WorkingDirectory=' + str(directory),
                   '--setenv', 'THESIS_CONFIG=' + config['_file'],
                   '--setenv', 'OPENBLAS_NUM_THREADS=2',
                   '/bin/bash', '-c', 'source "$1"; shift; exec "$@"', '_', str(ROOT / 'npu/activate_npu.sh'),
                   '/usr/bin/python3', str(ROOT / 'npu/run_npu_job.py'),
                   '--report', str(directory / 'resources.json'), '--memory-gib', '6', '--',
                   str(asset(config, 'npu_runtime_root') / 'ryzen-1.9.0-venv/bin/python'),
                   str(ROOT / 'npu/check_asr_encoder_npu.py'), '--phase', args.phase,
                   '--run-dir', str(directory), '--export-dir', str(export_dir),
                   '--model', str(model), '--data-storage', args.data_storage, '--study', args.study]
        write(directory / 'command.json', command)
        result = {'status': 'running', 'npu_compiled': False, 'npu_executed': False,
                  'result_dir': str(directory), 'unit': unit, 'min_host_available_bytes': available_bytes()}
        write(directory / 'result.json', result)
        print('Starting ' + args.phase + ': ' + str(directory), flush=True)
        child = None
        started = time.monotonic()
        try:
            with (directory / 'job.log').open('w') as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    available = available_bytes()
                    result['min_host_available_bytes'] = min(result['min_host_available_bytes'], available)
                    if available < policy['host_reserve_gib'] * 1024**3:
                        raise RuntimeError('Host available memory below 4 GiB reserve')
                    if time.monotonic() - started > policy['runtime_max_s'] + 30:
                        raise TimeoutError('Outer deadline exceeded')
                    time.sleep(0.25)
                result['systemd_run_exit_code'] = child.returncode
            worker_path = directory / 'worker.json'
            worker = json.loads(worker_path.read_text()) if worker_path.exists() else {}
            result.update(npu_compiled=worker.get('npu_compiled', False), npu_executed=worker.get('npu_executed', False))
            resources = json.loads((directory / 'resources.json').read_text())
            result['child_exit_code'] = resources.get('exit_code')
            if child.returncode or resources.get('exit_code') or worker.get('status') != 'passed':
                raise RuntimeError('Worker failed; inspect job.log, worker.json and resources.json')
            for line in resources['memory_events'].splitlines():
                key, value = line.split()
                if key in ('max', 'oom', 'oom_kill') and int(value):
                    raise RuntimeError('Memory limit event: ' + line)
            assert processes() == before, 'Existing services changed'
            assert sha(model) == manifest['model_sha256'], 'Compile input changed'
            result['status'] = 'passed'
        except BaseException as exc:
            result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            subprocess.run(['systemctl', '--user', 'stop', unit], capture_output=True)
            if child is not None and child.poll() is None:
                child.terminate(); child.wait(timeout=20)
            audit = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'Result', '-p', 'ExecMainCode', '-p', 'ExecMainStatus', '-p', 'ActiveState'], capture_output=True, text=True)
            (directory / 'unit-status.txt').write_text(audit.stdout + audit.stderr)
            subprocess.run(['systemctl', '--user', 'reset-failed', unit], capture_output=True)
            result.update(elapsed_s=time.monotonic() - started, services_after=processes(),
                          services_unchanged=processes() == before)
            write(directory / 'result.json', result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
