"""Count distinct recordings affected by changing the GPU ASR KV library."""
import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata

from run_gpu_kv_ab import ARMS, RESULTS, check_block, freeze, read_json, sha


def count_outputs(run):
    assert run.resolve().parent == RESULTS.resolve()
    setup = freeze()
    assert setup == read_json(run / 'setup.json')
    report = read_json(run / 'summary.json')
    refs = {r['sample_id']: r['reference_text'] for r in setup['selected_samples']}
    by_arm = {arm: {key: [] for key in refs} for arm in ARMS}
    positions = [(c, j) for c in (1, 4) for j in (0, 1)]
    for spec in setup['blocks']:
        cfg = setup['config']
        arm = spec['arm']
        if arm == 'fixed':
            cfg = dict(cfg, paths=dict(cfg['paths'], asr_binary=setup['fixed_server']))
        rows, _ = check_block(run / spec['block_id'], spec, cfg, setup, refs)
        for r in rows:
            by_arm[arm][r['sample_id']].append(((spec['concurrency'], r['round']), r))

    fields = ('text', 'hyp', 'words')
    stable = {}
    indexed = {}
    for arm, groups in by_arm.items():
        indexed[arm] = {}
        totals = Counter()
        for key, runs in groups.items():
            values = dict(runs)
            assert len(runs) == 4 and set(values) == set(positions)
            indexed[arm][key] = values
            for field in fields:
                totals[field] += all(r[field] == values[positions[0]][field] for r in values.values())
        stable[arm] = dict(totals)

    def stripped(text):
        return ''.join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith('P'))

    affected = {field: set() for field in fields}
    changes = {}
    for c in (1, 4):
        transitions = Counter()
        raw_only = 0
        for key in refs:
            for j in (0, 1):
                a, b = (indexed[arm][key][c, j] for arm in ARMS)
                for field in fields:
                    if a[field] != b[field]:
                        affected[field].add(key)
                if a['hyp'] != b['hyp']:
                    transitions[a['edits'], b['edits']] += 1
                elif a['text'] != b['text']:
                    raw_only += stripped(a['text']) == stripped(b['text'])
        comp = report['comparisons'][f'C{c}_fixed_vs_original']
        assert sum(transitions.values()) == comp['pairs'] - comp['normalized_equal']
        changes[f'C{c}'] = dict(
            punctuation_or_space_only=raw_only,
            changed_hypotheses=[dict(original=x, fixed=y, pairs=n)
                                for (x, y), n in sorted(transitions.items())])
    return dict(summary_sha256=sha(run / 'summary.json'), recordings=len(refs),
                identical_all_four=stable, affected_recordings={k: len(v) for k, v in affected.items()},
                edit_counts=changes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    if not __debug__:
        parser.error('Assertions required')
    print(json.dumps(count_outputs(parser.parse_args().run), indent=2, sort_keys=True))
