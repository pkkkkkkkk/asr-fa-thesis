"""Verify the experiment's effective memory limit with a 64 MiB allocation."""
from pathlib import Path
import json
import os
import resource

relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines()
                if line.startswith('0::'))
group = Path('/sys/fs/cgroup') / relative.lstrip('/')
limit = (group / 'memory.max').read_text().strip()
before = int((group / 'memory.current').read_text())
data = bytearray(64*1024*1024)
for index in range(0, len(data), 4096):
    data[index] = 1
after = int((group / 'memory.current').read_text())
result = {'pid': os.getpid(), 'cgroup': str(group), 'memory_max': limit,
          'memory_current_before': before, 'memory_current_after': after,
          'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
print(json.dumps(result, indent=2), flush=True)
assert limit == str(256*1024*1024), 'The expected cgroup memory limit is not effective'
assert after-before > 50*1024*1024, 'Allocation is not charged to the experiment cgroup'
