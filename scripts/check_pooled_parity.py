"""Run Gate B only, against the pooled W5 outputs, on the frozen AISHELL extended set."""
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import os
import shutil
import subprocess

from audit_mtmd_async_prefetch import verify_bridge_dir
from midpoint_npu_bridge import POOLED_XRT, POOLED_SHA, pooled_reference
from project_config import ROOT, load_config, asset
from run_encoder_aishell import data, OUT, verify, LOCK as WINDOW_LOCK
from run_encoder_real_profile import sha, durable, model_processes, available
from run_encoder_pairfusion import read
from run_mtmd_async_prefetch import run_all_gates, LOCK, BUILD_DIR, BENCH_BIN, SERVER_BIN


def main():
    os.umask(0o077)
    if not __debug__ or os.getenv('THESIS_CONFIG'):
        raise RuntimeError('Use the standard config with assertions enabled')
    cfg = load_config()
    verify()
    ref = pooled_reference()
    assert ref['manifest'] == sha(OUT/'extended60.jsonl')
    assert ref['mmproj'] == sha(asset(cfg, 'asr_mmproj'))
    pinned = read(ROOT/'experiments/pooled-integration/packages.json')
    assert pinned['w5_sha256'] == POOLED_SHA
    files = dict(bench_bin=BENCH_BIN, libmtmd=BUILD_DIR/'bin/libmtmd.so', server_bin=SERVER_BIN)
    assert {k:sha(p) for k,p in files.items()} == pinned['binaries']
    rows = data('extended60')
    counts = Counter(str(f) for r in rows for f in r['frames'])
    assert len(rows) == 60 and set(counts) == set(POOLED_XRT) and sum(counts.values()) == 75
    items = []
    for i,r in enumerate(rows):
        y = ref['outputs'][r['id']]
        assert sha(y['path']) == y['sha256']
        items.append(dict(case_index=i, id=r['id'], wav_path=str(ROOT/r['wav']),
                          duration_s=r['n_samples']/16000, window_frames=r['frames'],
                          ref_pooled_sha256=y['sha256']))
    with ExitStack() as stack:
        for p in (LOCK, WINDOW_LOCK):
            fcntl.flock(stack.enter_context(p.open('a')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(['free','-g'],check=True)
        assert not model_processes() and available() >= 14*2**30
        assert shutil.disk_usage(ROOT).free >= 4*2**30
        tag = datetime.now(timezone.utc).strftime('parity-%Y%m%dT%H%M%SZ')
        d = ROOT/'results/pooled-integration'/tag
        d.mkdir(parents=True)
        print(d,flush=True)
        run_all_gates(d, cfg, (items, ROOT/data('warmup8')[0]['wav']), pooled_parity=True)
        gate = d/'gate-b-parity'
        checks = read(gate/'parity-summary.json')
        assert checks['all_exact_frozen_pooled'] and checks['all_exact_sync_vs_async']
        assert checks['total_windows'] == checks['total_async_hits'] == 75
        bridge = verify_bridge_dir(gate/'bridge', variant='pooled')
        assert bridge['xrt_cmds_by_shape'] == {k:(4+2*counts[k])*v for k,v in POOLED_XRT.items()}
        assert {k:sha(p) for k,p in files.items()} == pinned['binaries'] and not model_processes()
        durable(d/'summary.json', dict(run=tag, variant='pooled', w5_sha256=POOLED_SHA,
                                      recordings=len(rows), windows=counts, exact_sync_async=True,
                                      exact_w5=True, prefetch_hits=75, bridge=bridge,
                                      resources=read(gate/'bridge/shutdown.json')['resources']))


if __name__ == '__main__':
    main()
