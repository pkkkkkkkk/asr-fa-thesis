#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT="asr-fa-thesis-build-$(date +%Y%m%d-%H%M%S)-$$"
REPORT="$ROOT/results/build/resources-$(date +%Y%m%d-%H%M%S).json"
COMMAND=(systemd-run --user --wait --pipe --collect --unit "$UNIT"
    --working-directory="$PWD"
    -p MemoryMax=6G -p MemorySwapMax=0 -p CPUQuota=100% -p RuntimeMaxSec=3600
    /usr/bin/python3 "$ROOT/npu/run_npu_job.py" --report "$REPORT" --memory-gib 6
    -- /usr/bin/python3 "$ROOT/scripts/build.py" --jobs 1)
if [ -n "${THESIS_CONFIG:-}" ]; then
    COMMAND+=(--config "$THESIS_CONFIG")
fi
if [ "${1:-}" = "--dry-run" ]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
/usr/bin/python3 -c 'from pathlib import Path; a=int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))); assert a >= 9*1024**2, "Need at least 9 GiB available for a 6 GiB bounded build"'
mkdir -p "$ROOT/results/build"
exec 9>"$ROOT/results/build/build.lock"
flock -n 9 || { printf 'Another bounded build is running\n' >&2; exit 1; }
cleanup() { systemctl --user stop "$UNIT" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${COMMAND[@]}" "$@"
