#!/usr/bin/env python3
"""Run NPU tools in a bounded user service; --dry-run never imports the SDK."""
import argparse
from datetime import datetime
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import uuid
from project_config import ROOT, load_config, asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--memory-gib', type=int, default=6, choices=range(1, 13))
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('task', choices=('export', 'compile', 'externalize', 'quicktest'))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('timeout must be positive')
    config = load_config(args.config)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    report = asset(config, 'npu_work_dir') / 'jobs' / (stamp + '.json')
    tasks = {'export': 'check_fa_encoder_onnx.py', 'compile': 'check_fa_encoder_npu.py',
             'externalize': 'prepare_external_encoder.py', 'quicktest': 'run_official_quicktest.sh'}
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    entry = ROOT / 'npu' / tasks[args.task]
    cpu_tool = args.task in ('export', 'externalize')
    python = str(asset(config, 'npu_export_python')) if cpu_tool else 'python'
    child = ['bash', str(entry), *arguments] if args.task == 'quicktest' else [python, str(entry), *arguments]
    bounded_child = [python, str(ROOT / 'npu/run_npu_job.py'), '--report', str(report),
                     '--memory-gib', str(args.memory_gib), '--', *child]
    unit = 'asr-fa-thesis-npu-' + stamp.lower()
    command = ['systemd-run', '--user', '--wait', '--pipe', '--collect', '--unit', unit,
               '-p', f'MemoryMax={args.memory_gib}G', '-p', 'MemorySwapMax=0', '-p', 'CPUQuota=200%',
               '-p', f'RuntimeMaxSec={args.timeout}', '-p', f'WorkingDirectory={asset(config, "npu_work_dir")}',
               '--setenv', 'THESIS_CONFIG=' + config['_file'], '--setenv', 'PYTHONDONTWRITEBYTECODE=1',
               '--setenv', 'TMPDIR=' + str(asset(config, 'npu_work_dir') / 'tmp'),
               '--setenv', 'GGUF_PY_PATH=' + str(ROOT / 'engines/llama.cpp/gguf-py')]
    if cpu_tool:
        command += ['--setenv', 'LD_LIBRARY_PATH=', '--setenv', 'OMP_NUM_THREADS=2',
                    '--setenv', 'MKL_NUM_THREADS=2', *bounded_child]
    else:
        command += ['/bin/bash', '-c', 'source "$1"; shift; exec "$@"', '_',
                    str(ROOT / 'npu/activate_npu.sh'), *bounded_child]
    if args.dry_run:
        print(json.dumps({'command': command, 'report': str(report)}, indent=2))
        return
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    if available < (args.memory_gib + 4) * 1024**3:
        raise SystemExit('Requested memory budget would leave less than 4 GiB available; choose an idle window or a smaller budget')
    report.parent.mkdir(parents=True, exist_ok=True)
    (asset(config, 'npu_work_dir') / 'tmp').mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(command)
        raise SystemExit(completed.returncode)
    finally:
        # Only this invocation's uniquely named service is eligible for cleanup.
        subprocess.run(['systemctl', '--user', 'stop', unit], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
