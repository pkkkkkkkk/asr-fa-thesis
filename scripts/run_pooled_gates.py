"""Run one pooled-only AISHELL gate. Separate immutable blocks, no production control."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

from audit_mtmd_async_prefetch import verify_bridge_dir
from midpoint_npu_bridge import POOLED_SHA, POOLED_XRT, pooled_reference
from project_config import ROOT, asset, load_config
from run_encoder_aishell import OUT, data, verify, LOCK as WINDOW_LOCK
from run_encoder_pairfusion import read
from run_encoder_real_profile import available, durable, model_processes, native_signatures, sha
from run_mtmd_async_prefetch import (LOCK, BENCH_BIN, BUILD_DIR, SERVER_BIN, BridgeDaemon,
                                     baseline_bin_hashes, bench_env, run_bench_proc)

MODES = ('npu-sync', 'npu-async')
BASE = ROOT/'results/pooled-integration'


def inputs():
    verify()
    cfg = load_config()
    ref = pooled_reference()
    assert ref['manifest'] == sha(OUT/'extended60.jsonl')
    assert ref['mmproj'] == sha(asset(cfg, 'asr_mmproj'))
    rows = data('extended60')
    warm = data('warmup8')[0]
    assert len(rows) == 60 and sum(len(r['frames']) for r in rows) == 75
    assert len(warm['frames']) == 1
    for r in rows + [warm]:
        assert sha(ROOT/r['wav']) == r['sha256']
    return cfg, rows, warm


def signatures():
    pinned = read(ROOT/'experiments/pooled-integration/packages.json')
    assert pinned['w5_sha256'] == POOLED_SHA
    bins = dict(bench_bin=BENCH_BIN, libmtmd=BUILD_DIR/'bin/libmtmd.so', server_bin=SERVER_BIN)
    assert {k: sha(p) for k, p in bins.items()} == pinned['binaries']
    return dict(native=native_signatures(), baseline=baseline_bin_hashes(), binaries=pinned['binaries'])


def cases(gate, i, rows, warm):
    if gate == 'd':
        items = [dict(id=f'synth-w{w}-rep{j}', group=f'w{w}', repeat=j, synthetic_windows=w,
                      seed=1000+w*31+j, max_tokens=1)
                 for j in range(4) for w in range(1, 5)[::(-1)**j]]
        prep = [dict(id=f'synth-warmup-{j}', synthetic_windows=2, seed=998+j, max_tokens=1)
                for j in range(2)]
    else:
        items = [dict(id=r['id'], group='dev', repeat=i, wav_path=str(ROOT/r['wav']), max_tokens=256)
                 for r in rows[::(-1)**i]]
        prep = [dict(id=f'warmup-{j}', wav_path=str(ROOT/warm['wav']), max_tokens=32)
                for j in range(2)]
    return items, prep


def plan(d, cfg, mode, items, prep):
    return dict(mode='asr', label=d.name+'-'+mode, model=str(asset(cfg, 'asr_model')),
                mmproj=str(asset(cfg, 'asr_mmproj')), n_ctx=4096, n_batch=2048, n_threads=8,
                n_gpu_layers=99, max_tokens=items[0]['max_tokens'], force_serial_sync=mode=='npu-serial',
                output_json=str(d/(mode+'.json')), warmup_cases=prep, cases=items)


def bridge_check(d, gate, rows, warm, modes):
    result = verify_bridge_dir(d/'bridge', variant='pooled')
    frames = [f for r in rows for f in r['frames']]
    windows = {'c': frames + 2*warm['frames'], 'd': [800]*44, 'e': frames*2 + warm['frames']}[gate]
    counts = Counter(map(str, windows))
    assert result['xrt_cmds_by_shape'] == {k: (4+len(modes)*counts[k])*v for k,v in POOLED_XRT.items()}
    return result


def run(d, gate, i, cfg, rows, warm):
    assert not model_processes() and available() >= 14*2**30 and shutil.disk_usage(ROOT).free >= 4*2**30
    before = signatures()
    d.mkdir(parents=True)
    modes = ('npu-serial', *MODES) if gate == 'd' else MODES[::(-1)**i]
    meta = dict(gate=gate, block=i, variant='pooled', w5=POOLED_SHA, order=modes, signatures=before,
                script=sha(Path(__file__)), model=sha(asset(cfg, 'asr_model')))
    durable(d/'start.json', meta)
    procs = {}
    daemon = BridgeDaemon(asset(cfg, 'npu_runtime_root'), d/'bridge', warmup=4, variant='pooled')
    with daemon:
        manifest = d/'bridge/manifest.json'
        for mode in modes:
            print(d.name, mode, flush=True)
            subprocess.run(['free', '-g'], check=True)
            assert not model_processes() and available() >= 8*2**30
            if gate == 'e':
                from pooled_gate_http import measure
                proc = measure(d, cfg, daemon, rows, warm, mode)
            else:
                items, prep = cases(gate, i, rows, warm)
                path = d/(mode+'-cfg.json')
                durable(path, plan(d, cfg, mode, items, prep))
                proc = run_bench_proc(path, d/(mode+'.log'), bench_env(manifest, mode=='npu-async'))
                assert len(read(d/(mode+'.json'))['cases']) == len(items)
            assert proc['min_avail_bytes'] >= 8*2**30
            procs[mode] = proc
            durable(d/(mode+'-proc.json'), proc)
            os.sync()
            time.sleep(9)
    assert signatures() == before and not model_processes()
    bridge = bridge_check(d, gate, rows, warm, modes)
    os.sync()
    durable(d/'complete.json', dict(meta, bridge=bridge, resources=procs))
    print('Verified', d, bridge, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gate', choices=['c','d','e'])
    parser.add_argument('tag', help='New output name under results/pooled-integration')
    parser.add_argument('--block', type=int, choices=range(4), action='append')
    args = parser.parse_args()
    if not __debug__ or os.getenv('THESIS_CONFIG') or Path(args.tag).name != args.tag or args.tag in ('','..'):
        parser.error('Require assertions, default config and a plain run name')
    os.umask(0o077)
    with ExitStack() as stack:
        for lock in (LOCK, WINDOW_LOCK):
            fcntl.flock(stack.enter_context(lock.open('a')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg, rows, warm = inputs()
        blocks = range(4 if args.gate == 'c' else 1)
        for i in args.block or blocks:
            assert i in blocks
            run(BASE/args.tag/f'{args.gate}-{i}', args.gate, i, cfg, rows, warm)
