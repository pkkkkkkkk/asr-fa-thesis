"""Audit matched scheduling runs; emit only numeric aggregates."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics as st

from audit_concurrency_attribution import bootstrap_ci, load_reference_texts, pair_consistency
from audit_decode_probe import stats, rounded
from build_prefill_schedule import OUT, MODES
from run_prefill_schedule import check_block, get_config, schedule
from run_concurrency_attribution import load_verified_manifest, select_stratified_40
from run_encoder_real_profile import sha


def validate_steps(block, mode):
    """Account for every generated row exactly once, including warmups.

    S timestamps mark CPU sampling completion, while J records a duration.
    W is emitted before the next batch is submitted. No backend fence is added.
    """
    lines = (block / 'schedule.txt').read_text().splitlines()
    remaining = 0
    previous = 0
    started, joined = set(), set()
    for line in lines[1:]:
        kind, a, b, c = line.split()
        x, y, t = int(a), int(b), int(c)
        if kind == 'J':
            assert x not in started and x not in joined
            joined.add(x)
            continue
        assert t >= previous
        previous = t
        if kind == 'B':
            assert remaining == 0
            remaining = x
        elif kind == 'S':
            if y == 1:
                assert x not in started
                assert (x in joined) == (mode in ('overlap', 'combined'))
                started.add(x)
            else:
                assert x in started and remaining > 0
                remaining -= 1
        elif kind == 'W':
            assert x not in started and y >= (1 if mode == 'drain' else 2)
        else:
            raise ValueError('unexpected event')
    assert remaining == 0


def summarize(folder, partial=False):
    cfg = get_config()
    meta = json.loads((folder / 'setup.json').read_text())
    assert meta['repeat_guard'] and meta['asr_dry']
    rows, digest = load_verified_manifest()
    assert digest == meta['manifest_sha256'] and cfg == meta['config']
    assert select_stratified_40(rows) == meta['selected_samples']
    expected = schedule(meta['selected_samples'])
    if meta['blocks'][0].get('npu_variant') == 'pooled':
        expected = [dict(s, npu_variant='pooled') for s in expected]
    assert meta['blocks'] == expected
    for file, digest in meta['sha256'].items():
        assert sha(Path(file)) == digest, file
    refs = load_reference_texts()
    groups = defaultdict(list)
    for spec in meta['blocks']:
        path = folder / spec['block_id']
        if partial and not (path / 'finish.json').exists():
            continue
        validate_steps(path, spec['policy'])
        groups[(spec['concurrency'], spec['policy'])].append(check_block(path, spec, meta, refs))
    result = dict(
        round_size=len(meta['selected_samples']),
        slots=4,
        complete=not partial,
        run=folder.name,
        verified_manifest=meta['manifest_sha256'],
        speakers=len({s['speaker_id'] for s in meta['selected_samples']}),
        windows=dict(Counter(len(s['windows']) for s in meta['selected_samples'])),
        xrt=Counter(),
        blocks=sum(map(len, groups.values())),
        formal=0,
        conditions={},
        contrasts={},
    )
    columns = (
        'client_wall_ms',
        'first_sample_ms',
        'queue_ms',
        'audio_encode_ms',
        'text_prefill_wall_ms',
        'predicted_ms',
        'predicted_n',
        'asr_branch_ms',
        'fa_enc_wall_ms',
        'fa_dec_lock_wait_ms',
        'fa_dec_wall_ms',
    )
    for (c, mode), items in sorted(groups.items()):
        key = f'C{c}_{mode}'
        records = [r for recs, _, _ in items for r in recs]
        ev = [e for _, e, _ in items]
        for e in ev:
            assert e['encoder'] == 'npu-sync' and e['path_mode'] == 'R1' and e['slots'] == 4
            assert not (e['failed_requests'] or e['timeout_requests'])
            assert e['bridge']['ipc_clean'] and e['bridge']['after_clean']
            result['xrt'].update(
                {k: e['bridge'][k] for k in ('xrt_cmds_total', 'xrt_delta_total', 'worker_calls_total')}
            )
        if not partial:
            assert len(items) == 2 and len(records) == 80 and {r['round'] for r in records} == {0, 1}
        result['formal'] += len(records)
        trace = {
            k: [x for _, _, t in items for x in t[k]] for k in ('width', 'gaps', 'deferred', 'join_ms')
        }
        w = trace['width']
        assert len(trace['gaps']) == sum(w)
        assert abs(sum(trace['gaps']) - sum(r['times']['predicted_ms'] for r in records)) < 0.01
        assert all(r['valid_boundaries'] for r in records)
        assert all(0 < r['times']['first_sample_ms'] <= r['times']['asr_branch_ms'] + 1 for r in records)
        if mode in ('overlap', 'combined'):
            assert len(trace['join_ms']) == len(records)
        if mode in ('bounded', 'combined', 'drain'):
            assert any(trace['deferred'])
        stats_for_mode = dict(
            requests=len(records),
            req_s=len(records) / sum(b['batch_wall_s'] for b in ev),
            rounds_req_s=[b['throughput_req_per_s'] for b in ev],
            rounds_mean_ms=[st.mean(r['times']['client_wall_ms'] for r in recs) for recs, _, _ in items],
            rounds_p95_ms=[
                stats([r['times']['client_wall_ms'] for r in recs])['p95'] for recs, _, _ in items
            ],
            rounds_mean_width=[st.mean(t['width']) for _, _, t in items],
            rounds_first_ms=[
                st.mean(r['times']['first_sample_ms'] for r in recs) for recs, _, _ in items
            ],
            rounds_decode_ms=[st.mean(r['times']['predicted_ms'] for r in recs) for recs, _, _ in items],
            timings_ms={
                k: stats([r['times'][k] for r in records]) for k in columns if k != 'predicted_n'
            },
            predicted_n_mean=st.mean(r['times']['predicted_n'] for r in records),
            output_tokens_s=sum(b['output_tokens_total'] for b in ev)
            / sum(b['batch_wall_s'] for b in ev),
            steps=len(w),
            mean_width=st.mean(w),
            width_hist=dict(sorted(Counter(w).items())),
            full_step_pct=100 * w.count(4) / len(w),
            full_token_pct=400 * w.count(4) / sum(w),
            mixed_steps=sum(t['mixed'] for _, _, t in items),
            gap_ms=stats(trace['gaps']),
            deferred_requests=sum(x > 0 for x in trace['deferred']),
            max_deferred_steps=max(trace['deferred']),
            sampler_join_ms=stats(trace['join_ms']) if trace['join_ms'] else None,
            gpu_mean_pct_by_round=[b['resources']['gpu_busy_percent']['mean'] for b in ev],
            min_available_gib=min(b['resources']['min_available_gib'] for b in ev),
            peak_rss_mib=max(b['resources']['simultaneous_peak_rss_mib'] for b in ev),
            caps=sum(r['capped'] for r in records),
            repeat_stops=sum(r['repeat_stop'] for r in records),
            ref_chars=sum(r['ref_chars'] for r in records),
            edits=sum(r['edits'] for r in records),
            cer_pct=100 * sum(r['edits'] for r in records) / sum(r['ref_chars'] for r in records),
        )
        result['conditions'][key] = stats_for_mode
        if mode == 'continuous':
            continue
        base = groups.get((c, 'continuous'), [])
        if not base or len(base) != len(items):
            assert partial
            continue
        baseline = [r for recs, _, _ in base for r in recs]
        before = {(r['sample_id'], r['round']): r for r in baseline}
        pairs = []
        for r in records:
            b = before[r['sample_id'], r['round']]
            pairs.append(
                dict(
                    sample_id=r['sample_id'],
                    speaker_id=r['speaker_id'],
                    delta=r['times']['client_wall_ms'] - b['times']['client_wall_ms'],
                    first=r['times']['first_sample_ms'] - b['times']['first_sample_ms'],
                    decode=r['times']['predicted_ms'] - b['times']['predicted_ms'],
                )
            )
        ref_rate = len(baseline) / sum(b['batch_wall_s'] for _, b, _ in base)
        result['contrasts'][key] = dict(
            throughput_change_pct=100 * (stats_for_mode['req_s'] / ref_rate - 1),
            consistency=pair_consistency(baseline, records),
            client_delta_ms=bootstrap_ci(pairs, lambda x: x['delta'], resamples=10000),
            first_delta_ms=bootstrap_ci(pairs, lambda x: x['first'], resamples=10000),
            decode_delta_ms=bootstrap_ci(pairs, lambda x: x['decode'], resamples=10000),
            faster_pairs=sum(p['delta'] < 0 for p in pairs),
        )
    if not partial:
        assert result['blocks'] == 18 and result['formal'] == 720 and len(groups) == 9
        assert all(f'C4_{m}' in result['conditions'] for m in MODES)
    result['npu_variant'] = expected[0].get('npu_variant', 'midpoint')
    return rounded(result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='schedule02')
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    print(json.dumps(summarize(OUT / args.run, args.partial), indent=2))
