"""Paired GPU-only ASR KV-library ablation using the Stage 2 R1 workload."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import time
from unittest.mock import patch

import run_concurrency_attribution as runner
from audit_aishell_final import KV_SHA, SEED, audit_runtime, paired
from audit_concurrency_attribution import audit_block, read_json, summarize_condition
from build_pooled_kv import LIB, fixed_server
from project_config import DEFAULT_CONFIG, ROOT, asset, load_config, validate
from run_encoder_real_profile import durable, sha
from run_pipeline import check_idle, plan_for
from run_prefill_schedule import flush_block


RESULTS = ROOT / 'results/gpu-kv-ab'
ORIGINAL = '5507f84ea5626570519ab70b7a0acad21a5b9d8301b83bc1c50213215cd70c1b'
ARMS = ('original', 'fixed')


def freeze():
    rows, manifest = runner.load_verified_manifest()
    selected = runner.select_stratified_40(rows)
    specs = []
    for base in runner.build_stage_plan('stage2', selected):
        if base['encoder'] != 'gpu' or base['path_mode'] != 'R1' or base['concurrency'] == 2:
            continue
        # Both loads receive AB and BA. Stage 2 reverses load and audio order in round 2.
        reverse = (base['concurrency'] == 4) != bool(base['round'])
        for arm in reversed(ARMS) if reverse else ARMS:
            idx = len(specs)
            label = f"{idx:02d}-r{base['round']}-c{base['concurrency']}-{arm}"
            specs.append(dict(base, stage='gpu-kv-ab', index=idx, block_id=label,
                              arm=arm, npu_variant=None))
    assert len(specs) == 8
    cfg = load_config(DEFAULT_CONFIG)
    validate(cfg)
    stock = asset(cfg, 'asr_binary')
    fixed = fixed_server()
    fa = asset(cfg, 'fa_binary')
    assert sha(stock) == sha(fixed)
    assert sha(stock.parent / LIB) == sha(fa.parent / LIB) == ORIGINAL
    assert sha(fixed.parent / LIB) == KV_SHA
    assert cfg['runtime']['fa_backend'] == 'llama'
    hashes = runner.collect_asset_hashes(cfg)
    for p in (stock.parent / LIB, fixed, fixed.parent / LIB, fixed.parent / 'build.json',
              Path(__file__).resolve(), ROOT / 'scripts/audit_aishell_final.py',
              ROOT / 'scripts/build_pooled_kv.py', ROOT / 'scripts/run_prefill_schedule.py'):
        hashes[str(p)] = sha(p)
    for lib in ('libmtmd.so.0', 'libllama-server-impl.so', 'libllama-common.so.0',
                'libggml-vulkan.so.0', 'libggml.so.0', 'libggml-base.so.0', 'libggml-cpu.so.0'):
        path = (stock.parent / lib).resolve(strict=True)
        assert (fixed.parent / lib).resolve(strict=True) == path
        hashes[str(path)] = sha(path)
    return dict(config=cfg, fixed_server=str(fixed), sha256=hashes, manifest=manifest,
                selected_samples=selected, blocks=specs, repeat_guard=True, asr_dry=True,
                warmup_files=[dict(name=p.name, windows=runner.shapes(p), sha256=sha(p))
                              for p in runner.WARM])


original_check = runner.check_device


def with_loaded_library(pid, binary, **kwargs):
    device = original_check(pid, binary, **kwargs)
    maps = Path(f'/proc/{pid}/maps').read_text().splitlines()
    libs = {Path(line.split()[-1]).resolve() for line in maps if '/libllama.so.' in line}
    expected = (binary.parent / LIB).resolve(strict=True)
    assert libs == {expected}, 'unexpected runtime library'
    return dict(device, kv_library=str(expected))


def check_block(folder, spec, cfg, setup, refs):
    start = read_json(folder / 'start.json')
    assert start['block_spec'] == spec
    plan = plan_for(cfg, 4, 'gpu', True, True, fa_mode='both', allow_multislot_npu=True)
    assert all(start['plan'][k] == v for k, v in plan.items())
    for dev, name in zip(start['devices'], ('asr_binary', 'fa_binary')):
        binary = asset(cfg, name)
        assert dev['binary'] == str(binary)
        assert dev['kv_library'] == str((binary.parent / LIB).resolve())
    records, ev = audit_block(folder, spec, setup, verify_assets=False, ref_texts=refs)
    log = (folder / 'asr.log').read_text(errors='replace')
    if spec['arm'] == 'fixed':
        audit_runtime(folder, spec, start, ev, len(runner.WARM))
    else:
        assert '[asr-kv]' not in log and not (folder / 'bridge').exists()
        assert re.search(r'llama_context: kv_unified\s*=\s*false\b', log)
        assert ('Flash Attention was auto, set to enabled' in log or
                re.search(r'llama_context: flash_attn\s*=\s*enabled\b', log))
        ev['logs']['kv_clears_by_stream'] = {}
    return records, ev


def compare(left, right, repeat=False):
    # In repeat mode the two arms are the forward/reverse passes of one library.
    def index(rows):
        result = {(0 if repeat else r['round'], r['sample_id']): r for r in rows}
        assert len(result) == len(rows)
        return result

    a, b = index(left), index(right)
    assert a.keys() == b.keys()
    return dict(pairs=len(a), raw_equal=sum(a[k]['text'] == b[k]['text'] for k in a),
                normalized_equal=sum(a[k]['hyp'] == b[k]['hyp'] for k in a),
                words_equal=sum(a[k]['words'] == b[k]['words'] for k in a),
                token_count_equal=sum(a[k]['times']['predicted_n'] == b[k]['times']['predicted_n']
                                      for k in a))


def summary(setup, records, evidence):
    result = dict(recordings=40, requests=320, slots=4, manifest=setup['manifest'],
                  direction='fixed minus original', bootstrap=dict(unit='speaker', draws=10000,
                                                                  seed=SEED),
                  sample_seed=runner.SAMPLE_SEED, library_sha256=dict(original=ORIGINAL, fixed=KV_SHA),
                  runner_sha256=setup['sha256'][str(Path(__file__).resolve())],
                  block_order=[s['block_id'] for s in setup['blocks']], conditions={}, comparisons={})
    for c in (1, 4):
        for arm in ARMS:
            recs, blocks = records[c, arm], evidence[c, arm]
            assert len(recs) == 80 and len(blocks) == 2
            info = summarize_condition(recs, blocks)
            rounds = [[r for r in recs if r['round'] == j] for j in (0, 1)]
            assert all(len(part) == 40 for part in rounds)
            result['conditions'][f'C{c}_{arm}'] = dict(
                quality=info['quality'], throughput=info['throughput'], memory=info['memory'],
                failures=info['failed_requests'], timeouts=info['timeout_requests'],
                latency_ms=info['latencies_ms']['client_wall_ms'],
                kv_clears_by_stream=[b['logs']['kv_clears_by_stream'] for b in blocks],
                across_rounds=compare(*rounds, repeat=True))
        a, b = (records[c, arm] for arm in ARMS)
        comp = paired(a, b)
        comp.update(compare(a, b))
        rates = [80 / sum(e['batch_wall_s'] for e in evidence[c, arm]) for arm in ARMS]
        comp['throughput_pct'] = 100 * (rates[1] / rates[0] - 1)
        comp['rounds'] = []
        for j in (0, 1):
            x, y = ([r for r in group if r['round'] == j] for group in (a, b))
            w0, w1 = (evidence[c, arm][j]['batch_wall_s'] for arm in ARMS)
            delta = (sum(r['times']['client_wall_ms'] for r in y) -
                     sum(r['times']['client_wall_ms'] for r in x)) / len(x)
            comp['rounds'].append(dict(compare(x, y), mean_delta_ms=delta,
                                       throughput_pct=100 * (w0 / w1 - 1)))
        result['comparisons'][f'C{c}_fixed_vs_original'] = comp
    result['across_loads'] = {arm: compare(records[1, arm], records[4, arm]) for arm in ARMS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--execute', action='store_true')
    action.add_argument('--audit', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions required')
    os.umask(0o077)
    setup = freeze()
    print('Plan:', [s['block_id'] for s in setup['blocks']], flush=True)
    if args.check:
        return
    run = args.audit or RESULTS / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    assert run.resolve().parent == RESULTS.resolve()
    if args.execute:
        assert not os.environ.get('LD_PRELOAD') and not any(k.startswith('LLAMA_ARG_') for k in os.environ)
        check_idle(setup['config']['network'])
        run.mkdir(parents=True, exist_ok=False)
        durable(run / 'setup.json', setup)
    print('Directory:', run, flush=True)
    assert setup == read_json(run / 'setup.json')
    rows = {r['sample_id']: r for r in setup['selected_samples']}
    refs = {k: v['reference_text'] for k, v in rows.items()}
    records, evidence = defaultdict(list), defaultdict(list)
    for spec in setup['blocks']:
        cfg = setup['config']
        if spec['arm'] == 'fixed':
            cfg = dict(cfg, paths=dict(cfg['paths'], asr_binary=setup['fixed_server']))
        folder = run / spec['block_id']
        if args.execute:
            # Extend the shared runner's live device checks without changing historical runners.
            with patch.object(runner, 'check_device', with_loaded_library):
                runner.run_block(cfg, folder, spec, rows, setup)
            flush_block(folder)
            time.sleep(runner.DEFAULT_COOLDOWN_S)
        recs, ev = check_block(folder, spec, cfg, setup, refs)
        key = spec['concurrency'], spec['arm']
        records[key].extend(recs)
        evidence[key].append(ev)
        print('Verified', spec['block_id'], len(recs), flush=True)
    assert all(sha(Path(p)) == h for p, h in setup['sha256'].items())
    report = summary(setup, records, evidence)
    target = run / 'summary.json'
    if args.execute:
        durable(target, report)
    assert read_json(target) == json.loads(json.dumps(report))
    print('Audited:', target)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    main()
