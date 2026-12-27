"""Serial full-pipeline comparison on the frozen AISHELL-1 test subset."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import time
import wave

from project_config import ROOT, asset, load_config, validate
from run_encoder_real_profile import durable, sha
from run_pipeline import add_repetition_options, plan_for, running, check_idle
from run_placement_ab import pipeline_request, process_ids, descendant_ids, rss_bytes

DATA = ROOT / 'results/datasets/aishell1-test-300'
MANIFEST = 'd43c93e46628706b104f67a5d0ecc2f483536bd8a07f948fcc5a18ec2250328a'
WARM = [ROOT / f'results/fa-llama/synth{i}.wav' for i in (0, 2)]
BLOCKS = [('gpu', 0), ('npu-sync', 0), ('npu-sync', 1), ('gpu', 1)]


def samples():
    source = DATA / 'manifest.jsonl'
    if sha(source) != MANIFEST:
        raise ValueError('unexpected AISHELL-1 manifest')
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    assert len({x['sample_id'] for x in rows}) == len(rows) == 300
    assert sorted(Counter(x['speaker_id'] for x in rows).values()) == [15]*20
    for row in rows:
        path = DATA / row['audio_filepath']
        assert path.stem == row['sample_id'] and sha(path) == row['sha256']
        assert row['reference_text'].strip()
    random.Random(20261217).shuffle(rows)
    return rows


def shapes(path):
    with wave.open(str(path)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        q, r = divmod(1 + wav.getnframes() // 160, 800)
        return [800]*q + ([100*((r+99)//100)] if r else [])


def check_device(pid, binary, manifest=None):
    proc = Path('/proc') / str(pid)
    assert (proc / 'exe').resolve() == binary.resolve()
    mappings = (proc / 'maps').read_text().splitlines()
    libs = {Path(x.split()[-1]).resolve() for x in mappings if '/libmtmd.so' in x}
    if binary.name == 'llama-server':
        impl = {Path(x.split()[-1]).resolve() for x in mappings if '/libllama-server-impl.so' in x}
        assert impl == {(binary.parent/'libllama-server-impl.so').resolve()}
    assert libs == {(binary.parent / 'libmtmd.so.0').resolve()}
    env = dict(x.split('=', 1) for x in (proc / 'environ').read_text().split('\0') if '=' in x)
    assert env.get('MTMD_AUDIO_NPU_MANIFEST') == (str(manifest) if manifest else None)
    assert 'MTMD_AUDIO_ASYNC_PREFETCH' not in env
    if binary.name == 'llama-fa':
        assert env['FA_COMPUTE_MODE'] == 'both'
    return dict(pid=pid, binary=str(binary), mtmd=str(libs.pop()), manifest=bool(manifest))


def block(cfg, directory, mode, batch, repeat_guard, *, pause_s=0, asr_dry=False, npu_variant='midpoint'):
    directory.mkdir()
    plan = plan_for(cfg, 1, mode, repeat_guard, asr_dry)
    if npu_variant != 'midpoint':
        if mode != 'npu-sync' or npu_variant != 'pooled':
            raise ValueError('Unexpected encoder selection')
        plan['npu_variant'] = npu_variant
    subprocess.run(['free', '-g'], check=True)
    start = time.monotonic()
    with running(cfg, plan, directory) as (asr, pipe, guard, daemon):
        ready_s = time.monotonic() - start
        fa_pid, = process_ids('llama-fa')
        assert fa_pid in descendant_ids(pipe.proc.pid)
        devices = [check_device(asr.proc.pid, asset(cfg, 'asr_binary'),
                                daemon.manifest_path if daemon else None),
                   check_device(fa_pid, asset(cfg, 'fa_binary'))]
        durable(directory/'start.json', dict(plan=plan, devices=devices, ready_s=ready_s, pause_s=pause_s))
        print(directory.name, 'ready', round(ready_s, 2), flush=True)
        peak = 0
        with (directory/'requests.jsonl').open('x') as out:
            for i, row in enumerate([None]*len(WARM) + batch):
                path = DATA / row['audio_filepath'] if row else WARM[i]
                guard.check()
                payload, wall = pipeline_request(path, plan['pipeline_url'])
                if ('asr_repeat_period' in payload['asr_profile']) != repeat_guard:
                    raise RuntimeError('repeat guard mismatch: check server build and environment')
                guard.check()
                if daemon and daemon.proc.poll() is not None:
                    raise RuntimeError('bridge exited')
                if not Path(f'/proc/{fa_pid}').exists():
                    raise RuntimeError('FA child exited')
                item = dict(id=row['sample_id'] if row else None, wall_ms=wall*1000,
                            windows=shapes(path), response=payload)
                out.write(json.dumps(item, ensure_ascii=False)+'\n')
                out.flush()
                if pause_s:
                    os.fsync(out.fileno())
                    time.sleep(pause_s)  # outside the timed HTTP call
                n = i + 1 - len(WARM)
                if n == 0:
                    guard.steady = True
                if n >= 0 and n % 10 == 0:
                    pids = descendant_ids(asr.proc.pid) | descendant_ids(pipe.proc.pid)
                    if daemon:
                        pids |= descendant_ids(daemon.proc.pid)
                    peak = max(peak, rss_bytes(pids))
                    print(directory.name, n, 'elapsed_s', round(time.monotonic()-start),
                          'peak_MiB', round(peak/2**20), 'free_min_GiB',
                          guard.stats()['min_available_gib'], flush=True)
        guard.check()
        resources = guard.stats()
    check_idle(cfg['network'])
    durable(directory/'finish.json', dict(resources=resources, tree_peak_sampled_mib=peak/2**20,
                                          exit_codes=[asr.proc.returncode, pipe.proc.returncode],
                                          elapsed_s=time.monotonic()-start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--preflight', action='store_true')
    add_repetition_options(parser)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('requires Python assertions')
    os.umask(0o077)
    cfg = load_config(ROOT/'configs/llama-fa.json')
    validate(cfg)
    assert cfg['runtime']['fa_backend'] == 'llama' and cfg['runtime']['fa_mode'] == 'both'
    rows = samples()
    assert all(shapes(p) for p in WARM)
    if args.preflight:
        from midpoint_npu_bridge import load_midpoint_models, DEFAULT_W2
        assert len(load_midpoint_models(DEFAULT_W2)) == 8
        print('verified 300 inputs, both warmups, eight NPU packages')
        return
    directory = args.run.resolve()
    assert directory.is_relative_to(ROOT/'results')
    directory.mkdir(parents=True)
    assets = [asset(cfg, k) for k in ('asr_binary', 'asr_model', 'asr_mmproj', 'fa_binary',
                                      'fa_model', 'fa_mmproj', 'pipeline_script')]
    assets.extend([Path(__file__), ROOT/'scripts/run_pipeline.py', ROOT/'scripts/run_placement_ab.py',
                   ROOT/'scripts/midpoint_npu_bridge.py', asset(cfg, 'asr_binary').parent/'libmtmd.so.0',
                   asset(cfg, 'asr_binary').parent/'libllama-server-impl.so',
                   Path(cfg['_file']), *WARM])
    durable(directory/'setup.json', dict(manifest=MANIFEST, sha256={str(p): sha(p) for p in assets},
                                         config=cfg, order=BLOCKS, seed=20261217,
                                         repeat_guard=args.repeat_guard, asr_dry=args.asr_dry))
    for i, (mode, half) in enumerate(BLOCKS):
        block(cfg, directory/f'{i}-{mode}', mode, rows[150*half:150*(half+1)], args.repeat_guard,
              asr_dry=args.asr_dry)
    print('all blocks complete', flush=True)


if __name__ == '__main__':
    def stop(sig, frame):
        raise SystemExit(128 + sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
