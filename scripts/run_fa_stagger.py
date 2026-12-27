"""Stagger FA relative to ASR submission. Raw traces stay in ignored results/."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

import run_concurrency_attribution as runner
from audit_concurrency_attribution import audit_block, load_reference_texts
from build_fa_stagger import OUT, BIN, ROOT
from project_config import load_config
from run_encoder_real_profile import durable, sha
from run_pipeline import check_idle
from run_prefill_schedule import flush_block

FIXED = ('25', '50', '100', '150', '200')


def plan(selected, stage, best=None):
    templates = runner.build_stage_plan('stage2', selected)
    if stage == 'gate':
        order = [(4, 'first')]
    elif stage == 'screen':
        order = [(1, mode) for mode in ('original', '0', *FIXED, 'first')]
    else:
        assert stage == 'multi' and best in FIXED
        order = [(c, mode) for c in (2, 4, 6) for mode in ('0', best, 'first')]
        order.insert(3, (4, 'original'))
    specs = []
    for r in range(1 if stage == 'gate' else 2):
        for c, mode in (order if not r else reversed(order)):
            template, = [s for s in templates if s['round'] == r and s['encoder'] == 'npu-sync'
                         and s['path_mode'] == 'R1' and s['concurrency'] == min(4, c)]
            spec = dict(template, index=len(specs), concurrency=c, stage=stage, policy=mode,
                        block_id=f'{len(specs):02d}-r{r}-c{c}-{mode}')
            if stage == 'gate':
                spec.update(expected_requests=8,
                            sample_ids=[s['sample_id'] for s in runner.select_gate0_8(selected)])
            specs.append(spec)
    return specs


def config(mode):
    return load_config(ROOT/'configs/llama-fa.json' if mode == 'original' else BIN/'config.json')


def timeline(path, mode, records):
    """Intersect each request's prompt minus NPU windows with its own and all FA encodes."""
    prompts, first, windows = {}, {}, defaultdict(list)
    active = None
    for line in (path/'events.txt').read_text().splitlines():
        kind, key, a, b = line.split()
        a, b = int(a), int(b)
        if kind == 'P':
            assert key not in prompts
            prompts[key] = a
        elif kind == 'A':
            assert key in prompts and active is None
            active = key, a
        elif kind == 'N':
            ticket, start = active
            assert start <= a < b
            windows[ticket].append((a, b))
            active = None
        else:
            assert kind == 'F' and key in prompts and key not in first
            first[key] = a
    raw = [json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines()]
    assert active is None and len(prompts) == len(raw)
    assert prompts.keys() == first.keys() == windows.keys()
    by_id = {r['request_id']: r for r in records}
    encodes, spans = {}, {}
    for call in raw:
        res = call['response']
        t, p = res['phase_ts_ns'], res['asr_profile']
        k = t['stagger_key']
        assert k not in encodes
        a, f = prompts[k], first[k]
        end = f + round(p['predicted_ms'] * 1e6)
        assert t['asr_start_ns'] <= a < f <= end <= t['asr_end_ns'] + 100000
        assert abs((f-a)/1e6 - p['prompt_ms']) < 0.2
        assert len(windows[k]) == len(call['windows'])
        segments = []
        for u, v in windows[k]:
            assert a <= u < v <= f
            segments.append((a, u))
            a = v
        segments.append((a, f))
        assert abs(sum(y-x for x, y in segments)/1e6 - p['text_prefill_wall_ms']) < 0.5
        s = t['encoder_start_ns']
        e = s + round(res['timing']['fa_encode_only_ms'] * 1e6)
        assert t['fa_enc_acquired_ns'] <= s < e <= t['fa_enc_release_ns'] + 1000
        due = f if mode == 'first' else t['asr_submit_ns'] + int(mode)*1000000
        assert t['fa_enc_submit_ns'] >= due
        if call['is_warmup']:
            continue
        encodes[k] = s, e
        spans[k] = (segments, [(f, end)])
        row = by_id[call['request_id']]
        row['key'] = k
        row['times'].update(fa_start_ms=(s-t['asr_submit_ns'])/1e6,
                            trigger_lag_ms=(t['fa_enc_submit_ns']-due)/1e6,
                            fa_slack_ms=(t['asr_end_ns']-t['fa_enc_done_ns'])/1e6)
    ordered = sorted(encodes.values())
    assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
    for row in records:
        k = row.pop('key')
        for phase, parts in zip(('prefill', 'decode'), spans[k]):
            for name, intervals in [('own', [encodes[k]]), ('any', ordered)]:
                row['times'][phase+'_'+name+'_ms'] = sum(
                    max(0, min(b, y)-max(a, x)) for a, b in parts for x, y in intervals)/1e6


def verify(path, spec, meta, refs):
    rows, ev = audit_block(path, spec, meta, verify_assets=False, ref_texts=refs)
    start = json.loads((path/'start.json').read_text())
    if spec['policy'] == 'original' and 'reused_stage2' in meta:
        assert path.is_symlink() and path.resolve().parent.name == meta['reused_stage2']
        assert start['block_spec']['stage'] == 'stage2'
        for k in ('npu_variant', 'concurrency', 'round', 'sample_ids', 'path_mode', 'fa_lock_policy'):
            assert start['block_spec'][k] == spec[k]
    else:
        assert start['block_spec'] == spec
    cfg = config(spec['policy'])
    for device, name in zip(start['devices'], ('asr_binary', 'fa_binary')):
        assert device['binary'] == cfg['paths'][name]
    assert ev['bridge']['ipc_clean'] and ev['bridge']['after_clean']
    assert all(r['valid_boundaries'] and not r['repeat_stop'] and not r['capped'] for r in rows)
    if spec['policy'] != 'original':
        timeline(path, spec['policy'], rows)
    for row in rows:
        t = row['times']
        t['first_ms'] = sum(t[k] for k in ('queue_ms', 'input_prepare_ms', 'prompt_ms'))
    return rows, ev


def study(folder, stage, best=None, pooled_controls=None):
    raw, digest = runner.load_verified_manifest()
    selected = runner.select_stratified_40(raw)
    by_id = {r['sample_id']: r for r in selected}
    specs = plan(selected, stage, best)
    hashes = runner.collect_asset_hashes(config('original'))
    hashes.update(runner.collect_asset_hashes(config('0')))
    hashes.update(json.loads((BIN/'build.json').read_text()))
    for p in (Path(__file__), BIN/'build.json', Path(runner.__file__)):
        hashes[str(p)] = sha(p)
    if pooled_controls:
        from pooled_controls import Controls
        specs = runner.pooled_setup(specs, hashes)
        controls = Controls(pooled_controls, hashes)
    for p, h in hashes.items():
        assert sha(Path(p)) == h, p
    meta = dict(config=config('0'), original_config=config('original'),
                manifest_sha256=digest, sha256=hashes, selected_samples=selected, blocks=specs,
                repeat_guard=True, asr_dry=True, best=best,
                warmup_files=[dict(name=p.name, windows=runner.shapes(p)) for p in runner.WARM])
    refs = load_reference_texts()
    print(stage, len(specs), 'blocks', best, flush=True)
    if folder is None:
        return
    folder.mkdir(exist_ok=False)
    if pooled_controls:
        meta['reused_stage2'] = controls.root.name
        for spec in specs:
            if spec['policy'] == 'original':
                controls.link(folder, spec)
    durable(folder/'setup.json', meta)
    flush_block(folder)
    clients = defaultdict(list)
    for spec in specs:
        path = folder/spec['block_id']
        mode = spec['policy']
        if pooled_controls and mode == 'original':
            continue
        cfg = config(mode)
        subprocess.run(['free', '-g'], check=True)
        check_idle(cfg['network'])
        os.environ.update(STAGGER_TRACE=str(path/'events.txt'), STAGGER_POLICY=mode)
        try:
            runner.run_block(cfg, path, spec, by_id, meta)
        finally:
            os.environ.pop('STAGGER_TRACE')
            os.environ.pop('STAGGER_POLICY')
        flush_block(path)
        rows, ev = verify(path, spec, meta, refs)
        clients[mode].extend(r['times']['client_wall_ms'] for r in rows)
        print('AUDIT OK', path.name, len(rows), flush=True)
        time.sleep(9 if pooled_controls else 3)
    if stage == 'screen':
        return min(FIXED, key=lambda m: statistics.mean(clients[m]))


def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', help='new results directory name, omit for offline preflight')
    parser.add_argument('--pooled-controls', type=Path, help='audited pooled Stage 2 directory')
    args = parser.parse_args()
    folder = None
    if args.run:
        folder = OUT/args.run
        assert folder.resolve().parent == OUT.resolve()
        folder.mkdir(exist_ok=False)
    def stage(name, best=None):
        return study(folder/name if folder else None, name, best, args.pooled_controls)
    stage('gate')
    best = stage('screen')
    stage('multi', best or FIXED[0])
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    def stop(sig, frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
