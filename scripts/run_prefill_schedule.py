"""Paired ASR prompt admission / sampler preparation study and opt-in launcher."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import signal
import time

import run_concurrency_attribution as runner
from audit_concurrency_attribution import audit_block, load_reference_texts
from build_prefill_schedule import BIN, OUT, MODES, SOURCE, transform
from project_config import ROOT, load_config
from run_encoder_real_profile import durable, sha
from run_pipeline import plan_for, running, check_idle


def get_config():
    cfg = load_config(ROOT / 'configs/llama-fa.json')
    assert (BIN / SOURCE.name).read_text() == transform(SOURCE.read_text())
    for name, digest in json.loads((BIN / 'build.json').read_text()).items():
        assert sha(Path(name)) == digest, name
    cfg['paths']['asr_binary'] = str(BIN / 'llama-server')
    return cfg


def schedule(selected):
    specs = []
    templates = runner.build_stage_plan('stage2', selected)
    # Reverse the entire order and sample list for the second round.
    order = [(4, mode) for mode in ('continuous', 'overlap', 'bounded', 'combined', 'drain')]
    order += [(c, m) for c in (2, 1) for m in ('continuous', 'overlap')]
    for r in range(2):
        for c, mode in order if r == 0 else reversed(order):
            (template,) = [
                s
                for s in templates
                if s['round'] == r
                and s['encoder'] == 'npu-sync'
                and s['path_mode'] == 'R1'
                and s['concurrency'] == c
            ]
            specs.append(
                dict(
                    template,
                    index=len(specs),
                    policy=mode,
                    stage='schedule',
                    block_id=f'{len(specs):02d}-r{r}-c{c}-{mode}',
                )
            )
    return specs


def inspect_events(lines, mode, expected, warm=2):
    # The two warmups are serial. Drop everything through their last sample.
    assert lines[0] == 'policy ' + mode
    events = []
    samples = defaultdict(list)
    joins, waits = {}, Counter()
    for line in lines[1:]:
        kind, *nums = line.split()
        x, y, z = map(int, nums)
        events.append((kind, x, y, z))
        if kind == 'S':
            assert len(samples[x]) + 1 == y
            samples[x].append(z)
        elif kind == 'J':
            assert x not in joins and z >= 0
            joins[x] = z
        elif kind == 'W':
            waits[x] += 1
        else:
            assert kind == 'B' and 0 <= x <= min(y, 4)
    assert len(samples) == len(expected) + warm
    assert set(joins) == (set(samples) if mode in ('overlap', 'combined') else set())
    assert set(waits) <= set(samples)
    if mode != 'drain':
        assert max(waits.values(), default=0) <= (3 if mode in ('bounded', 'combined') else 0)
    ids = list(samples)[warm:]
    assert sorted((len(samples[i]), samples[i][-1] - samples[i][0]) for i in ids) == sorted(expected)
    cut = max((samples[i][-1] for i in list(samples)[:warm]), default=-1)
    batches = [(g, n) for k, g, n, t in events if k == 'B' and g and t > cut]
    assert sum(g for g, n in batches) == sum(n - 1 for n, _ in expected)
    return dict(
        width=[g for g, n in batches],
        mixed=sum(g < n for g, n in batches),
        gaps=[(b - a) / 1000 for i in ids for a, b in zip(samples[i], samples[i][1:])],
        deferred=[waits[i] for i in ids],
        join_ms=[joins[i] / 1000 for i in ids if i in joins],
    )


def check_block(directory, spec, meta, refs):
    records, evidence = audit_block(directory, spec, meta, verify_assets=False, ref_texts=refs)
    start = json.loads((directory / 'start.json').read_text())
    assert start['block_spec'] == spec and start['devices'][0]['binary'] == str(BIN / 'llama-server')
    assert all(r['valid_boundaries'] for r in records)
    raw = [json.loads(s) for s in (directory / 'requests.jsonl').read_text().splitlines()]
    profiles = {x['request_id']: x['response']['asr_profile'] for x in raw if not x['is_warmup']}
    expected = []
    for row in records:
        prof = profiles[row['request_id']]
        row['times']['first_sample_ms'] = sum(
            prof[k] for k in ('input_prepare_ms', 'queue_ms', 'prompt_ms')
        )
        expected.append((prof['predicted_n'], round(1000 * prof['predicted_ms'])))
    trace = inspect_events(
        (directory / 'schedule.txt').read_text().splitlines(), spec['policy'], expected
    )
    return records, evidence, trace


def flush_block(path):
    # Make a completed block recoverable without flushing unrelated filesystems.
    entries = list(path.rglob('*'))
    for p in entries:
        if p.is_file() and not p.is_symlink():
            with p.open('rb') as handle:
                os.fsync(handle.fileno())
    for p in [x for x in reversed(entries) if x.is_dir()] + [path, path.parent]:
        fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def study(cfg, folder, gate=False, pooled=False):
    raw, digest = runner.load_verified_manifest()
    selected = runner.select_stratified_40(raw)
    rows = {r['sample_id']: r for r in selected}
    specs = schedule(selected)
    if gate:
        subset = runner.select_gate0_8(selected)
        specs = [dict(specs[1], concurrency=1, block_id='gate-overlap-c1', expected_requests=8,
                      sample_ids=[s['sample_id'] for s in subset])]
    print(f'{len(specs)} blocks / {sum(s["expected_requests"] for s in specs)} formal calls', flush=True)
    if folder is None:
        return
    assert folder.resolve().parent == OUT.resolve()
    check_idle(cfg['network'])
    folder.mkdir(exist_ok=False)
    hashes = runner.collect_asset_hashes(cfg)
    for p in (Path(__file__), Path(runner.__file__), BIN / 'build.json', BIN / SOURCE.name):
        hashes[str(p)] = sha(p)
    if pooled:
        specs = runner.pooled_setup(specs, hashes)
    meta = dict(
        config=cfg,
        manifest_sha256=digest,
        sha256=hashes,
        selected_samples=selected,
        blocks=specs,
        repeat_guard=True,
        asr_dry=True,
        warmup_files=[dict(name=p.name, windows=runner.shapes(p)) for p in runner.WARM],
    )
    durable(folder / 'setup.json', meta)
    flush_block(folder)
    refs = load_reference_texts()
    for spec in specs:
        block = folder / spec['block_id']
        os.environ['THESIS_ASR_SCHEDULE'] = spec['policy']
        os.environ['THESIS_SCHEDULE_TRACE'] = str(block / 'schedule.txt')
        try:
            runner.run_block(cfg, block, spec, rows, meta)
        finally:
            os.environ.pop('THESIS_ASR_SCHEDULE', None)
            os.environ.pop('THESIS_SCHEDULE_TRACE', None)
        flush_block(block)
        records, _, trace = check_block(block, spec, meta, refs)
        print(
            'AUDIT OK',
            block.name,
            len(records),
            'mixed',
            trace['mixed'],
            'joins',
            len(trace['join_ms']),
            flush=True,
        )
        time.sleep(9 if pooled else 3)
    for p, h in hashes.items():
        assert sha(Path(p)) == h
    print('COMPLETE', flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--run', help='new study directory name (default dry-run)')
    group.add_argument('--gate', help='8-sample C=1 overlap smoke in a new directory')
    group.add_argument('--serve', choices=MODES, help='foreground thesis server, 4 slots, NPU + GPU FA')
    parser.add_argument('--pooled', action='store_true')
    args = parser.parse_args()
    if args.pooled and not (args.run or args.gate):
        parser.error('--pooled requires --run or --gate')
    os.umask(0o077)
    cfg = get_config()
    if not args.serve:
        name = args.run or args.gate
        study(cfg, OUT / name if name else None, gate=bool(args.gate), pooled=args.pooled)
        return
    os.environ['THESIS_ASR_SCHEDULE'] = args.serve
    os.environ.pop('THESIS_SCHEDULE_TRACE', None)
    plan = plan_for(cfg, 4, 'npu-sync', allow_multislot_npu=True)
    with running(cfg, plan) as (asr, pipe, guard, daemon):
        print('Ready:', args.serve, plan['pipeline_url'], flush=True)
        while True:
            guard.check()
            if any(p.proc.poll() is not None for p in (asr, pipe, daemon)):
                raise RuntimeError('service exited')
            time.sleep(0.5)


if __name__ == '__main__':

    def stop(sig, frame):
        raise SystemExit(128 + sig)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
