"""Run one experiment with resource sampling inside a bounded user service."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument('--report', type=Path, required=True)
parser.add_argument('--memory-gib', type=int, required=True)
parser.add_argument('command', nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command[1:] if args.command[:1] == ['--'] else args.command
relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
                if line.startswith('0::'))
group = Path('/sys/fs/cgroup') / relative.lstrip('/')
assert (group / 'memory.max').read_text().strip() == str(args.memory_gib*1024**3)
assert (group / 'memory.swap.max').read_text().strip() == '0'
started = time.monotonic()
report = {'command': command, 'cgroup': str(group), 'memory_limit_gib': args.memory_gib,
          'sampled_peak_cgroup_bytes': 0, 'min_host_available_kib': None}


def sample():
    current = int((group / 'memory.current').read_text())
    report['sampled_peak_cgroup_bytes'] = max(report['sampled_peak_cgroup_bytes'], current)
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))
    report['min_host_available_kib'] = min(report['min_host_available_kib'] or available, available)
    report['status'] = 'running'
    report['elapsed_s'] = time.monotonic()-started
    report['kernel_memory_peak'] = (group / 'memory.peak').read_text().strip()
    report['memory_events'] = (group / 'memory.events').read_text()
    temporary = args.report.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(args.report)


child = subprocess.Popen(command)
try:
    while child.poll() is None:
        sample()
        time.sleep(0.25)
    sample()
    report['exit_code'] = child.returncode
    report['status'] = 'finished'
finally:
    if child.poll() is None:
        child.terminate()
        child.wait(timeout=30)
    report['elapsed_s'] = time.monotonic()-started
    report['child_peak_rss_kib'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report['kernel_memory_peak'] = (group / 'memory.peak').read_text().strip()
    report['memory_events'] = (group / 'memory.events').read_text()
    args.report.write_text(json.dumps(report, indent=2) + '\n')
raise SystemExit(report['exit_code'])
