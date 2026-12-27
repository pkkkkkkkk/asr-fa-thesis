"""Read-only aggregate audit for the matched ASR/FA staggering experiment."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from audit_concurrency_attribution import load_reference_texts, pair_consistency, percentile
from audit_decode_probe import stats, rounded
from run_fa_stagger import BIN, OUT, FIXED, config, plan, runner, sha, verify

METRICS = (
    'client_wall_ms', 'first_ms', 'queue_ms', 'audio_encode_ms', 'text_prefill_wall_ms',
    'predicted_ms', 'asr_branch_ms', 'fa_mel_ms', 'fa_encode_only_ms', 'fa_enc_lock_wait_ms',
    'fa_enc_wall_ms', 'fa_enc_wait_after_asr_ms', 'fa_dec_lock_wait_ms', 'fa_dec_compute_ms',
    'fa_dec_wall_ms', 'fa_start_ms', 'trigger_lag_ms', 'fa_slack_ms', 'prefill_own_ms',
    'prefill_any_ms', 'decode_own_ms', 'decode_any_ms',
)
PAIRED = ('client_wall_ms', 'first_ms', 'text_prefill_wall_ms', 'predicted_ms',
          'fa_enc_wait_after_asr_ms', 'fa_dec_wall_ms')


def distribution(xs):
    return dict(stats(xs), p99=percentile(sorted(xs), .99))


def describe(blocks):
    rows = [r for rs, _ in blocks for r in rs]
    ev = [e for _, e in blocks]
    res = [e['resources'] for e in ev]
    times = [r['times'] for r in rows]
    by_phase = {k: distribution([t[k] for t in times]) for k in METRICS if k in times[0]}
    for phase in ('prefill', 'decode'):
        if phase+'_own_ms' in by_phase:
            by_phase[phase+'_other_ms'] = distribution(
                [t[phase+'_any_ms']-t[phase+'_own_ms'] for t in times])
    return dict(
        requests=len(rows),
        req_s=len(rows)/sum(e['batch_wall_s'] for e in ev),
        rounds_req_s=[e['throughput_req_per_s'] for e in ev],
        rounds_client_ms=[mean(r['times']['client_wall_ms'] for r in rs) for rs, _ in blocks],
        ms=by_phase,
        by_windows={str(n): {k: mean(r['times'][k] for r in rows if r['n_windows'] == n)
                             for k in PAIRED} for n in (1, 2)},
        fa_late=sum(t['fa_enc_wait_after_asr_ms'] > 0 for t in times),
        tokens=sum(t['predicted_n'] for t in times),
        gpu_busy_pct_by_round=[b['gpu_busy_percent']['mean'] for b in res],
        peak_rss_mib=max(b['simultaneous_peak_rss_mib'] for b in res),
        min_available_gib=min(b['min_available_gib'] for b in res),
        ref_chars=sum(r['ref_chars'] for r in rows),
        edits=sum(r['edits'] for r in rows),
        cer_pct=100*sum(r['edits'] for r in rows)/sum(r['ref_chars'] for r in rows),
    )


def contrast(before, after, base, test):
    """Resample speakers with replacement; each cluster retains both rounds."""
    pairs = pair_consistency(before, after)
    lookup = {(r['round'], r['sample_id']): r for r in before}
    per_speaker = defaultdict(list)
    for row in after:
        old = lookup[row['round'], row['sample_id']]
        per_speaker[row['speaker_id']].append(
            tuple(row['times'][k]-old['times'][k] for k in PAIRED))
    ids = sorted(per_speaker)
    groups = [(len(per_speaker[i]), *(sum(col) for col in zip(*per_speaker[i]))) for i in ids]
    rng = random.Random(runner.SAMPLE_SEED)
    draws = [[] for _ in PAIRED]
    for _ in range(10000):
        n, *totals = map(sum, zip(*rng.choices(groups, k=len(groups))))
        for slot, total in zip(draws, totals):
            slot.append(total/n)
    intervals = {}
    for k, values in zip(PAIRED, draws):
        values.sort()
        intervals[k] = dict(delta=test['ms'][k]['mean']-base['ms'][k]['mean'],
                            speaker_ci95=[percentile(values, q) for q in (.025, .975)])
    return dict(throughput_change_pct=100*(test['req_s']/base['req_s']-1),
                per_round_pct=[100*(b/a-1) for a, b in zip(base['rounds_req_s'], test['rounds_req_s'])],
                paired_ms=intervals, consistency=pairs)


def audit(folder, partial=False):
    raw, digest = runner.load_verified_manifest()
    selected = runner.select_stratified_40(raw)
    refs = load_reference_texts()
    best = source = None
    groups = defaultdict(list)
    checked = {}
    counts = Counter()
    for stage in ('gate', 'screen', 'multi'):
        d = folder/stage
        if partial and not (d/'setup.json').exists():
            break
        meta = json.loads((d/'setup.json').read_text())
        assert meta['selected_samples'] == selected and meta['manifest_sha256'] == digest
        assert meta['repeat_guard'] and meta['asr_dry']
        assert meta['config'] == config('0') and meta['original_config'] == config('original')
        expected = plan(selected, stage, best)
        if 'reused_stage2' in meta:
            expected = [dict(s, npu_variant='pooled') for s in expected]
        if stage == 'gate':
            source = meta.get('reused_stage2')
        assert meta.get('reused_stage2') == source
        assert meta['best'] == best and meta['blocks'] == expected
        assert str(BIN/'build.json') in meta['sha256']
        for p, h in meta['sha256'].items():
            if p not in checked:
                checked[p] = sha(Path(p))
            assert checked[p] == h, p
        for spec in meta['blocks']:
            block = d/spec['block_id']
            if partial and not (block/'finish.json').exists():
                break
            rows, e = verify(block, spec, meta, refs)
            if stage == 'gate':
                assert len(rows) == 8
                counts['gate_requests'] = len(rows)
                continue
            assert len(rows) == 40 and e['resources']['gpu_busy_percent']['samples'] > 0
            if block.is_symlink():
                assert source and spec['policy'] == 'original'
                counts['reused_formal'] += len(rows)
            else:
                counts['new_formal'] += len(rows)
            counts['blocks'] += 1
            counts['formal'] += len(rows)
            counts['warmups'] += len(meta['warmup_files'])
            for k in ('xrt_cmds_total', 'xrt_delta_total', 'worker_calls_total'):
                counts[k] += e['bridge'][k]
            groups[spec['concurrency'], spec['policy']].append((rows, e))
        if stage == 'screen' and all(len(groups.get((1, m), [])) == 2 for m in FIXED):
            best = min(FIXED, key=lambda m: mean(r['times']['client_wall_ms']
                                                 for rs, _ in groups[1, m] for r in rs))
    if not partial:
        assert counts['blocks'] == 36 and counts['formal'] == 1440 and len(groups) == 18
        assert all(len(v) == 2 for v in groups.values())
        if source:
            assert counts['new_formal'] == 1280 and counts['reused_formal'] == 160
    conditions = {f'C{c}_{m}': describe(blocks) for (c, m), blocks in groups.items()}
    comparisons = {}
    for (c, mode), blocks in groups.items():
        if mode == '0' or len(blocks) != 2 or len(groups.get((c, '0'), [])) != 2:
            continue
        a, b = ('original', '0') if mode == 'original' else ('0', mode)
        before, after = [[r for rs, _ in groups[c, m] for r in rs] for m in (a, b)]
        comparisons[f'C{c}_{b}_vs_{a}'] = contrast(
            before, after, conditions[f'C{c}_{a}'], conditions[f'C{c}_{b}'])
    return rounded(dict(run=folder.name, reused_stage2=source, complete=not partial, counts=dict(counts), slots=4,
                        manifest_sha256=digest, selection_seed=runner.SAMPLE_SEED,
                        recordings=len(selected), speakers=len({s['speaker_id'] for s in selected}),
                        best_fixed_ms=int(best) if best else None, bootstrap_draws=10000,
                        conditions=conditions, comparisons=comparisons))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(OUT/args.run, args.partial), indent=2, allow_nan=False))
