"""Paired thesis metrics. No transcript, utterance ID or per-request log in the report."""

from collections import defaultdict
import random
from statistics import mean
from audit_concurrency_attribution import norm_text, summarize_condition, describe_metric
from prepare_aishell_final import SEED, require
from run_placement_ab import percentile


def errors(ref, hyp):
    # Levenshtein traceback, deterministic tie priority diagonal, delete, insert.
    dist = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(dist[-1][j - 1] + (a != b), dist[-1][j] + 1, row[-1] + 1))
        dist.append(row)
    i, j = len(ref), len(hyp)
    sub = delete = insert = 0
    while i or j:
        if i and j and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            sub += int(ref[i - 1] != hyp[j - 1])
            i -= 1
            j -= 1
        elif i and dist[i][j] == dist[i - 1][j] + 1:
            delete += 1
            i -= 1
        else:
            insert += 1
            j -= 1
    return sub, delete, insert


def paired(base, test):
    # The same speaker draw is used for both backends, including all repetitions.
    def index(records):
        pairs = {(r['round'], r['sample_id']): r for r in records}
        require(len(pairs) == len(records), 'duplicate measurement')
        return pairs

    a, b = index(base), index(test)
    require(a.keys() == b.keys(), 'not paired')
    speakers = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    equal = both = better = worse = faster = identical_fa = 0
    deltas = []
    for key in sorted(a):
        x, y = a[key], b[key]
        require(
            x['speaker_id'] == y['speaker_id'] and x['ref_chars'] == y['ref_chars'], 'pair mismatch'
        )
        dx, dy = x['edits'], y['edits']
        same = x['hyp'] == y['hyp']
        equal += same
        identical_fa += same and x['words'] == y['words']
        both += dx == dy == 0
        better += dy < dx
        worse += dy > dx
        delta = y['times']['client_wall_ms'] - x['times']['client_wall_ms']
        faster += delta < 0
        deltas.append(delta)
        v = speakers[x['speaker_id']]
        v[0] += 1
        v[1] += delta
        v[2] += x['ref_chars']
        v[3] += dy - dx
        v[4] += int(dy == 0) - int(dx == 0)
        v[5] += x['times']['client_wall_ms']

    def estimate(groups):
        n, ms, chars, edits, correct, base_ms = map(sum, zip(*groups))
        return ms / n, 100 * edits / chars, 100 * correct / n, 100 * ms / base_ms

    rng = random.Random(SEED)
    units = [speakers[s] for s in sorted(speakers)]
    require(len(units) == 20, 'speaker count')
    draws = [estimate(rng.choices(units, k=len(units))) for _ in range(10000)]
    metrics = {}
    for name, value, samples in zip(
        ('mean_ms', 'cer_pp', 'sentence_accuracy_pp', 'mean_latency_pct'),
        estimate(units),
        zip(*draws),
    ):
        metrics[name] = dict(delta=value, ci95=[percentile(samples, q) for q in (0.025, 0.975)])
    return dict(
        pairs=len(a),
        speakers=len(units),
        paired_delta=metrics,
        normalized_equal=equal,
        equal_with_identical_alignment=identical_fa,
        both_correct=both,
        edits_lower=better,
        edits_higher=worse,
        faster=faster,
        latency_deltas_ms=describe_metric(deltas),
    )


def summarize(stage, groups, evidence, refs):
    report = dict(
        stage=stage,
        conditions={},
        comparisons={},
        direction='candidate minus reference',
        quantiles='linear',
        bootstrap=dict(unit='speaker', seed=SEED, draws=10000),
        distinct_recordings=len(refs),
    )
    levels = [1] if stage == 'main' else [1, 2, 4, 6]
    backends = ['cpu-asr', 'gpu', 'npu-sync'] if stage == 'main' else ['gpu', 'npu-sync']
    rounds = 1 if stage == 'main' else 3
    require(len(refs) == (1000 if stage == 'main' else 200), 'sample count')
    expected = {(rnd, sid) for rnd in range(1, rounds + 1) for sid in refs}
    require(set(groups) == {(c, b) for c in levels for b in backends}, 'unexpected conditions')
    for (c, backend), records in sorted(groups.items()):
        require(
            len(records) == len(expected)
            and {(r['round'], r['sample_id']) for r in records} == expected,
            'incomplete condition',
        )
        blocks = evidence[c, backend]
        info = summarize_condition(records, blocks)
        info['blocks'] = len(blocks)
        info['rounds'] = rounds
        # Reused summarizer labels its per-block arrays as per-round.
        for field in ('throughput', 'memory', 'gpu_busy_percent'):
            info[field] = {k.replace('_by_round', '_by_block'): v for k, v in info[field].items()}
        info['audio_seconds'] = sum(r['duration_s'] for r in records)
        info['rtf'] = sum(r['times']['client_wall_ms'] for r in records) / (
            1000 * info['audio_seconds']
        )
        info['quality']['sentence_accuracy_pct'] = (
            100 * info['quality']['exact_match'] / len(records)
        )
        totals = [0, 0, 0]
        for r in records:
            counts = errors(norm_text(refs[r['sample_id']]), r['hyp'])
            require(sum(counts) == r['edits'], 'edit count disagreement')
            totals = [a + b for a, b in zip(totals, counts)]
        info['quality'].update(dict(zip(('substitutions', 'deletions', 'insertions'), totals)))
        info['by_window_count'] = {}
        for win in sorted({r['n_windows'] for r in records}):
            subset = [r for r in records if r['n_windows'] == win]
            info['by_window_count'][str(win)] = dict(
                client_ms=describe_metric([r['times']['client_wall_ms'] for r in subset]),
                cer_pct=100 * sum(r['edits'] for r in subset) / sum(r['ref_chars'] for r in subset),
            )
        report['conditions'][f'C{c}_{backend}'] = info
    for c in levels:
        for i, base in enumerate(backends):
            for test in backends[i + 1 :]:
                comp = paired(groups[c, base], groups[c, test])

                def rate(b):
                    return len(groups[c, b]) / sum(x['batch_wall_s'] for x in evidence[c, b])

                comp['throughput_change_pct'] = 100 * (rate(test) / rate(base) - 1)
                report['comparisons'][f'C{c}_{test}_vs_{base}'] = comp
    report['requests'] = sum(map(len, groups.values()))
    return report
