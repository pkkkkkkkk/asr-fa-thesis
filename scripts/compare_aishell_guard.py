"""Match affected AISHELL requests across runs, including an interrupted first run."""
import argparse
import json
from pathlib import Path

from audit_aishell_pipeline import (BLOCKS, DATA, MANIFEST, audit_block, describe,
                                    intervals, llama_fa_text, paired, read, record, samples, shapes)
from run_encoder_real_profile import durable


def observations(directory, rows, *, partial=False):
    assert read(directory/'setup.json')['manifest'] == MANIFEST
    records = {}
    for i, (mode, half) in enumerate(BLOCKS):
        path = directory/f'{i}-{mode}'/'requests.jsonl'
        if partial and not path.exists():
            continue
        lines = path.read_bytes().splitlines()
        for index, line in enumerate(lines):
            try:
                item = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if partial and index == len(lines)-1 and not line.endswith(b'}'):
                    print(f'Ignored incomplete last record in {path.parent.name}')
                    break
                raise
            if index < 2:
                assert item['id'] is None
                continue
            row = rows[150*half+index-2]
            key = (mode, item['id'])
            assert item['id'] == row['sample_id'] and key not in records
            res = item['response']
            assert res['success'] and res['text'] and res['words'] and item['wall_ms'] > 0
            assert [w['word'] for w in res['words']] == llama_fa_text(res['text']).split()
            prof = res['asr_profile']
            assert prof['cache_n'] == 0 and prof['predicted_n'] > 0
            assert prof['prompt_n'] == 15 + sum(13*(w//100) for w in item['windows'])
            assert 'asr_repeat_period' not in prof
            records[key] = record(item, row)
    if not partial:
        assert len(records) == 600
    return records


def comparison(before, after, keys):
    pairs = [(before[key], after[key]) for key in keys]
    if not pairs:
        return {'n': 0}

    def metrics(group):
        errors = sum(r['errors'] for r in group)
        chars = sum(r['chars'] for r in group)
        tokens = [r['times']['predicted_n'] for r in group]
        return dict(chars=chars, edits=errors, cer_pct=round(errors*100/chars, 4),
                    capped=sum(n >= 256 for n in tokens), stopped=sum(r['repeat_stop'] for r in group),
                    tokens=describe(tokens), wall_ms=describe([r['times']['wall_ms'] for r in group]),
                    valid_fa=sum(r['valid'] for r in group))

    return dict(n=len(pairs), original=metrics([a for a,b in pairs]),
                guarded=metrics([b for a,b in pairs]),
                unchanged=sum(a['text']==b['text'] for a,b in pairs),
                fewer_edits=sum(b['errors']<a['errors'] for a,b in pairs),
                more_edits=sum(b['errors']>a['errors'] for a,b in pairs))


def run(original, extra):
    rows = samples()
    prior = observations(original, rows, partial=True)
    old = prior.copy()
    assert len(prior) == 411
    assert read(extra/'setup.json')['manifest'] == MANIFEST
    orig_setup = read(original/'setup.json')
    cfg = read(extra/'setup.json')['config']
    assert cfg == orig_setup['config']
    for path, digest in read(extra/'setup.json')['sha256'].items():
        if path in orig_setup['sha256'] and path != cfg['paths']['asr_binary']:
            assert digest == orig_setup['sha256'][path]
    blocks = {}

    def check(path, mode, batch, guarded=False):
        start = read(path/'start.json')
        assert start['plan'].get('repeat_guard', False) == guarded
        assert start['plan']['asr_command'] == read(original/'0-gpu/start.json')['plan']['asr_command']
        calls, info = audit_block(path, mode, batch)
        blocks[path.name] = info
        return {(mode, x['sample_id']):record(c, x) for x,c in zip(batch,calls)}

    for i, mode in enumerate(('gpu', 'npu-sync')):
        verified = check(original/f'{i}-{mode}', mode, rows[:150])
        assert all(prior[key] == val for key,val in verified.items())
    # The reboot interrupted this block. Validate individual responses, but
    # never attribute whole-block XRT counters or a clean shutdown to it.
    partial_dir = original/'2-npu-sync'
    start = read(partial_dir/'start.json')
    assert [d['manifest'] for d in start['devices']] == [True,False]
    log = (partial_dir/'asr.log').read_text(errors='replace')
    assert 'NPU audio bridge ready' in log and 'async_prefetch=off' in log
    assert 'prefetch_hit=1' not in log
    partial = [prior['npu-sync',x['sample_id']] for x in rows[150:261]]
    assert all(r['valid'] and r['times']['audio_encode_ms'] > 0 for r in partial)
    assert all(r['windows']==shapes(DATA/x['audio_filepath']) for r,x in zip(partial,rows[150:261]))
    old.update(check(extra/'gpu-missing','gpu',rows[150:]))

    def cap(r):
        return r['times']['predicted_n'] >= 256

    first_ids = {k[1] for k,v in old.items() if cap(v)}
    for off in (0,13,26):
        old.update(check(extra/f'npu-missing-{off}','npu-sync',rows[261+off:274+off]))
    assert len(old)==600
    affected = {k[1] for k,v in old.items() if cap(v)}
    fresh = {}
    for mode in ('gpu','npu-sync'):
        for label, ids in [('retest',first_ids), ('extra',affected-first_ids)]:
            if ids:
                batch = [r for r in rows if r['sample_id'] in ids]
                fresh.update(check(extra/f'{label}-{mode}',mode,batch,True))
    assert len(fresh) == len(affected)*2

    def summarize(data):
        pairs = [(data['gpu',r['sample_id']],data['npu-sync',r['sample_id']]) for r in rows]
        assert all(a['windows']==b['windows'] for a,b in pairs)
        return dict(overall=paired(pairs), speaker_bootstrap_95=intervals(pairs),
                    by_windows={n:paired([(a,b) for a,b in pairs if len(a['windows'])==n]) for n in (1,2)})
    report = dict(original_count=len(prior), completed_count=len(old), affected_ids=len(affected),
                  partial_log_windows=log.count('prefetch_hit='),
                  baseline=summarize(old), blocks=blocks, retest_count=len(fresh),
                  interrupted_block_valid=len(partial),
                  prior_capped=comparison(prior,fresh,[k for k,v in prior.items() if cap(v)]),
                  all_capped=comparison(old,fresh,[k for k,v in old.items() if cap(v)]),
                  controls=comparison(old,fresh,[k for k in fresh if not cap(old[k])]),
                  noncapped_pairs=paired([(old['gpu',r['sample_id']],old['npu-sync',r['sample_id']])
                                         for r in rows if r['sample_id'] not in affected]))
    for mode in ('gpu','npu-sync'):
        report[mode] = comparison(old,fresh,[k for k in fresh if k[0]==mode and cap(old[k])])
    assert all(v['valid'] for v in fresh.values())
    durable(extra/'recovery.json',report)
    print(json.dumps(report['all_capped'],indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('extra',type=Path)
    args = parser.parse_args()
    run(args.original,args.extra)
