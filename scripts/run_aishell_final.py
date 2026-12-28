"""Final measurements. Only --execute may start services; --audit reads existing evidence."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import random
import signal
import time

from audit_concurrency_attribution import audit_block, read_json
from audit_aishell_final import KV_SHA, audit_runtime, summarize
from build_pooled_kv import LIB, fixed_server
from midpoint_npu_bridge import POOLED_SHA, POOLED_W5, POOLED_XRT, load_pooled_models
from prepare_aishell_final import ROOT, TARGET, SEED, fixed, verify, require
from project_config import load_config, validate, DEFAULT_CONFIG
from run_concurrency_attribution import WARM, shapes, run_block, collect_asset_hashes
from run_encoder_real_profile import durable, sha
from run_pipeline import check_idle, plan_for
from run_prefill_schedule import flush_block

RESULTS = ROOT / 'results/aishell-final'
LOCKFILE = ROOT / 'experiments/aishell-final/dataset.json'
CPU, GPU, NPU = 'cpu-asr', 'gpu', 'npu-sync'


def schedule(stage, rows):
    require(stage in ('main', 'load'), 'unknown stage')
    rng = random.Random(SEED)
    specs = []

    def add(backend, clients, rnd, ids, chunk):
        specs.append(
            dict(
                block_id=f'b{len(specs)+1:02d}',
                stage=stage,
                round=rnd,
                chunk=chunk,
                encoder=backend,
                npu_variant='pooled' if backend == NPU else None,
                path_mode='R1',
                slots=1 if stage == 'main' else 4,
                concurrency=clients,
                fa_mode='both',
                fa_serial=False,
                fa_lock_policy='plain',
                sample_ids=list(ids),
                expected_requests=len(ids),
            )
        )

    if stage == 'main':
        by_speaker = defaultdict(list)
        for r in rows:
            by_speaker[r['speaker_id']].append(r['sample_id'])
        for pool in by_speaker.values():
            rng.shuffle(pool)
        # All six orders, then three cyclic permutations and one reverse.
        orders = [
            (CPU, GPU, NPU),
            (NPU, GPU, CPU),
            (GPU, NPU, CPU),
            (CPU, NPU, GPU),
            (NPU, CPU, GPU),
            (GPU, CPU, NPU),
            (CPU, GPU, NPU),
            (GPU, NPU, CPU),
            (NPU, CPU, GPU),
            (NPU, GPU, CPU),
        ]
        for i, order in enumerate(orders):
            ids = [sid for pool in by_speaker.values() for sid in pool[5 * i : 5 * i + 5]]
            rng.shuffle(ids)
            for backend in order:
                add(backend, 1, 1, ids, i + 1)
    else:
        ids = [r['sample_id'] for r in rows]
        rng.shuffle(ids)
        for rnd, levels in enumerate(((1, 2, 4, 6), (6, 4, 2, 1), (4, 1, 6, 2)), 1):
            if rnd == 2:
                ids.reverse()
            elif rnd == 3:
                rng.shuffle(ids)
            for clients in levels:
                first_gpu = ((1, 2, 4, 6).index(clients) + rnd) % 2 == 1
                for backend in (GPU, NPU) if first_gpu else (NPU, GPU):
                    add(backend, clients, rnd, ids, 1)
    return specs


def freeze(stage):
    for name, h in read_json(LOCKFILE)['files'].items():
        fixed(TARGET / name, h)
    main, load = verify(TARGET)
    rows = main if stage == 'main' else load
    cfg = load_config(DEFAULT_CONFIG)
    validate(cfg)
    pinned = dict(fa_backend='llama', fa_mode='both', asr_ngl=99, context_per_slot=4096,
                  cache_ram_mib=0, temperature=0, seed=1234, max_tokens=256)
    require(all(cfg['runtime'][k] == v for k, v in pinned.items()), 'configuration drift')

    # The ASR binary directory leads its own LD_LIBRARY_PATH. Use the isolated
    # build for all three placements. Pipeline and FA still use DEFAULT_CONFIG.
    server = fixed_server()
    kv_lib = server.parent / LIB
    require(sha(kv_lib) == KV_SHA, 'unexpected KV cleanup library')
    require(sha(server) == sha(Path(cfg['paths']['asr_binary'])), 'ASR executable drift')
    cfg['paths']['asr_binary'] = str(server)
    assets = collect_asset_hashes(cfg, TARGET, WARM)
    models = load_pooled_models()
    require(read_json(POOLED_W5)['mmproj'] == assets[cfg['paths']['asr_mmproj']], 'W5 mmproj drift')
    for model in models.values():
        for path in (model, model.with_name('encoder_contexts.bin')):
            assets[str(path)] = sha(path)
    for path in [
        Path(__file__).resolve(),
        LOCKFILE,
        TARGET / 'load200.jsonl',
        ROOT / 'scripts/audit_aishell_final.py',
        ROOT / 'scripts/prepare_aishell_final.py',
        ROOT / 'scripts/audit_mtmd_async_prefetch.py',
        ROOT / 'scripts/run_mtmd_async_prefetch.py',
        ROOT / 'scripts/build_pooled_kv.py',
        ROOT / 'scripts/run_prefill_schedule.py',
        POOLED_W5,
        kv_lib,
        server.parent / 'build.json',
        Path(cfg['paths']['fa_binary']).parent / LIB,
    ]:
        assets[str(path)] = sha(path)
    require(not {sha(p) for p in WARM} & {r['sha256'] for r in main}, 'warmup overlap')
    setup = dict(
        stage=stage,
        protocol=dict(name='aishell-final-pooled-kv-v1', npu_variant='pooled',
                      w5_sha256=POOLED_SHA, xrt_per_window=POOLED_XRT, asr_kv_sha256=KV_SHA),
        config=cfg,
        sha256=assets,
        repeat_guard=True,
        asr_dry=True,
        blocks=schedule(stage, rows),
        selected_samples=rows,
        warmup_files=[dict(name=p.name, sha256=sha(p), windows=shapes(p)) for p in WARM],
    )
    return setup


def audited(directory, spec, setup, refs):
    start = read_json(directory / 'start.json')
    require(start['block_spec'] == spec, 'wrong block')
    expected = plan_for(
        setup['config'],
        spec['slots'],
        spec['encoder'],
        repeat_guard=True,
        asr_dry=True,
        fa_mode='both',
        allow_multislot_npu=spec['slots'] != 1,
    )
    if spec['encoder'] == NPU:
        # running() appends this switch after constructing the base plan.
        expected['asr_command'].append('--no-kv-unified')
        expected.update(npu_variant='pooled', pooled_kv_sha256=KV_SHA)
    require(all(start['plan'][k] == v for k, v in expected.items()), 'runtime plan drift')
    records, ev = audit_block(directory, spec, setup, verify_assets=False, data_dir=TARGET, ref_texts=refs)
    audit_runtime(directory, spec, start, ev, len(setup['warmup_files']))
    return records, ev


def process(stage, run, execute, resume):
    setup = freeze(stage)
    cfg = setup['config']
    if execute:
        require(not os.environ.get('LD_PRELOAD'), 'unexpected inherited LD_PRELOAD')
        require(not any(k.startswith('LLAMA_ARG_') for k in os.environ), 'unexpected llama overrides')
        check_idle(cfg['network'])
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
        durable(run / 'setup.json', setup)
    require(read_json(run / 'setup.json') == setup, 'setup, data or asset drift')
    rows = {r['sample_id']: r for r in setup['selected_samples']}
    refs = {k: v['reference_text'] for k, v in rows.items()}
    groups = defaultdict(list)
    evidence = defaultdict(list)
    attempts = {}
    for spec in setup['blocks']:
        label = spec['block_id']
        # Never skip a completed but invalid block or overwrite an interrupted one.
        previous = sorted(run.glob(label + '-attempt-*'))
        finished = [d for d in previous if (d / 'finish.json').is_file()]
        require(len(finished) <= 1, 'ambiguous completed block')
        if not finished:
            require(execute, 'missing block ' + label)
            directory = run / f'{label}-attempt-{len(previous)+1:02d}'
            check_idle(cfg['network'])
            run_block(cfg, directory, spec, rows, setup, data_dir=TARGET)
            flush_block(directory)
            time.sleep(3)
        else:
            directory = finished[0]
        recs, ev = audited(directory, spec, setup, refs)
        print('Verified', label, spec['encoder'], len(recs), directory.name, flush=True)
        condition = (spec['concurrency'], spec['encoder'])
        groups[condition].extend(recs)
        evidence[condition].append(ev)
        attempts[label] = directory.name
    for path, h in setup['sha256'].items():
        require(sha(Path(path)) == h, 'asset changed during measurement')
    summary = summarize(stage, groups, evidence, refs)
    summary.update(protocol=setup['protocol'], attempts=attempts, setup_sha256=sha(run / 'setup.json'))
    summary['block_audits'] = {
        ev['block_id']: {
            k: ev[k]
            for k in (
                'encoder',
                'npu_variant',
                'slots',
                'concurrency',
                'round',
                'ready_s',
                'batch_wall_s',
                'windows_with_warmup',
                'logs',
                'bridge',
                'exit_codes',
            )
        }
        for blocks in evidence.values()
        for ev in blocks
    }
    path = run / 'summary.json'
    if path.exists():
        require(read_json(path) == summary, 'summary mismatch')
    else:
        durable(path, summary)
    print('Audited:', path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['main', 'load'])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--execute', action='store_true')
    action.add_argument('--audit', type=Path)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if not __debug__ or (args.resume and not args.execute):
        parser.error('Assertions required. Resume requires --execute.')
    os.umask(0o077)
    previous = args.audit or args.resume
    run = previous or RESULTS / (
        args.stage + '-pooled-kv-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    )
    require(run.resolve().parent == RESULTS.resolve(), 'unexpected run path')
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print('Directory:', run, flush=True)
        process(args.stage, run, args.execute, previous is not None)


if __name__ == '__main__':

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
