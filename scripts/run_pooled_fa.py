"""WordVoice-5A pooled FA evaluation against human labels and archived outputs. No CER."""
import argparse
import os
from pathlib import Path
import random
import signal
import time

from audit_fa_groundtruth import audit_e2e_block, assert_no_cjk, read_json
from fa_gt_metrics import align_word_lists, block_layout, evaluate_alignment_corpus, norm_text
from run_fa_groundtruth import (ROOT, DATA, WARM, load_dataset, shuffled_rows, load_config,
                                run_e2e_block, durable, sha, check_idle)

ARCHIVE = ROOT/'results/fa-groundtruth/wv200-01/e2e'
OUT = ROOT/'results/pooled-integration'


def alignment(pairs, side, *, direct=False, exact=False):
    if not pairs:
        return None
    items = [dict(sample_id=row['sample_id'], duration_s=row['duration_s'],
                  pred_words=pred[side]['words'],
                  ref_words=pred[0]['words'] if direct else row['gt_words']) for row, pred in pairs]
    scores = evaluate_alignment_corpus(items, match_mode='exact' if exact else 'levenshtein')
    scores.pop('token_edits')
    return scores


def paired_delta(pairs):
    # Bootstrap utterance clusters, weighting matched boundaries within each draw.
    def totals(row, res):
        matches, _ = align_word_lists(res['words'], row['gt_words'])
        return (2*len(matches), sum(abs(res['words'][i][key]-row['gt_words'][j][key])*1000
                                    for i,j in matches for key in ('start','end')))
    data = [(*totals(row,a), *totals(row,b)) for row,(a,b) in pairs]
    def delta(draw):
        an, at, bn, bt = map(sum, zip(*draw))
        return bt/bn - at/an
    rng = random.Random(20261224)
    draws = sorted(delta(rng.choices(data,k=len(data))) for _ in range(10000))
    return dict(aas_ms=round(delta(data), 5), ci95_ms=[round(draws[i],5) for i in (249,9749)])


def common_boundaries(pairs):
    # Intersect indices on the human transcript so both systems are scored
    # against exactly the same start/end positions, including repeated words.
    n = identical = 0
    errors = [0.0, 0.0]
    largest = 0.0
    for row, systems in pairs:
        truth = row['gt_words']
        maps = [{j:res['words'][i] for i,j in align_word_lists(res['words'], truth)[0]}
                for res in systems]
        for j in sorted(maps[0].keys() & maps[1].keys()):
            for edge in ('start', 'end'):
                preds = [m[j][edge] for m in maps]
                for i, value in enumerate(preds):
                    errors[i] += abs(value-truth[j][edge])*1000
                n += 1
                identical += preds[0] == preds[1]
                largest = max(largest, abs(preds[0]-preds[1])*1000)
    return dict(boundaries=n, identical=identical, max_difference_ms=round(largest,5),
                archived_aas_ms=round(errors[0]/n,5), pooled_aas_ms=round(errors[1]/n,5))


def compare(rows, previous, current):
    pairs = [(r,(previous[r['sample_id']], current[r['sample_id']])) for r in rows]
    same, diff, exact = [], [], []
    for r, (a,b) in pairs:
        item = (r,(a,b))
        if norm_text(a['text']) == norm_text(b['text']):
            same.append(item)
            if norm_text(a['text']) == norm_text(r['reference_text']):
                exact.append(item)
        else:
            diff.append(item)
    return dict(archived=alignment(pairs,0), common_reference=common_boundaries(pairs),
                same_normalized=len(same), same_fa=sum(a['words']==b['words'] for _,(a,b) in same),
                both_exact=len(exact), exact_pooled=alignment(exact,1,exact=True),
                exact_archived=alignment(exact,0,exact=True),
                different_text=len(diff), different_direct=alignment(diff,1,direct=True),
                different_pooled=alignment(diff,1), different_archived=alignment(diff,0),
                pooled_minus_archived=paired_delta(pairs))


def run(folder, audit_only, resume=False):
    assert folder.resolve().parent == OUT.resolve()
    rows, digest = load_dataset()
    cfg = load_config()
    old = read_json(ARCHIVE/'setup.json')
    assert old['manifest_sha256'] == digest and old['block_size'] == 25
    assert old['asr_dry'] and old['repeat_guard'] and old['config'] == cfg
    files = [Path(s) for s in old['sha256']]
    assert all(sha(p)==old['sha256'][str(p)] for p in files if p.suffix != '.py' or p.name=='phase2_pipeline.py')
    files += [Path(__file__), OUT/'kv-bin/libllama.so.0', ARCHIVE/'setup.json']
    files += [ROOT/'scripts'/name for name in ('audit_concurrency_attribution.py',
              'audit_mtmd_async_prefetch.py', 'build_pooled_kv.py', 'run_prefill_schedule.py')]
    layout = list(block_layout(shuffled_rows(rows), block_size=25))
    files += [ARCHIVE/name/'requests.jsonl' for name,_,_ in layout]
    hashes = {str(p):sha(p) for p in files}
    setup = dict(manifest_sha256=digest, sha256=hashes, config=cfg, block_size=25, pause_s=0.5)
    if not audit_only:
        check_idle(cfg['network'])
        if not resume:
            folder.mkdir(exist_ok=False)
            durable(folder/'setup.json', setup)
    assert read_json(folder/'setup.json') == setup
    results = {'gpu':{}, 'midpoint':{}, 'pooled':{}}
    blocks = []
    def collect(key, calls):
        for c in calls:
            assert c['id'] not in results[key]
            results[key][c['id']] = c['response']
    for name,mode,batch in layout:
        calls, _ = audit_e2e_block(ARCHIVE/name, mode, batch, DATA)
        collect('gpu' if mode=='gpu' else 'midpoint', calls)
        if mode != 'npu-sync':
            continue
        path = folder/name
        if not audit_only and not (resume and path.exists()):
            run_e2e_block(cfg, path, mode, batch, True, True, 0.5, pooled=True)
            from run_prefill_schedule import flush_block
            flush_block(path)
            time.sleep(9)
        calls, block = audit_e2e_block(path, mode, batch, DATA, pooled=True)
        block['repeat_stops'] = sum(c['response']['asr_profile'].get('asr_repeat_period',0)>0 for c in calls)
        block['token_caps'] = sum(c['response']['asr_profile']['predicted_n'] >= cfg['runtime']['max_tokens']
                                  for c in calls)
        collect('pooled', calls)
        blocks.append(block)
        print('AUDIT OK', name, flush=True)
    assert all(len(v)==200 for v in results.values()) and len(blocks)==8
    assert all(sha(p)==hashes[str(p)] for p in files)
    report = dict(manifest_sha256=digest, archive='wv200-01', run=folder.name, blocks=blocks,
                  warmup_requests_per_block=len(WARM), new_requests=200,
                  kv_sha256=hashes[str(OUT/'kv-bin/libllama.so.0')],
                  pooled=alignment([(r,(results['pooled'][r['sample_id']],)) for r in rows],0),
                  comparison={k:compare(rows, results[k], results['pooled']) for k in ('gpu','midpoint')})
    report['totals'] = {k:sum(b['bridge'][k] for b in blocks)
                        for k in ('xrt_cmds_total','xrt_delta_total','worker_calls_total')}
    report['totals'].update({k:sum(b[k] for b in blocks)
                             for k in ('kv_clears','repeat_stops','token_caps')})
    assert_no_cjk(report)
    durable(folder/'summary.json', report)
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    os.umask(0o077)
    def stop(sig, frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run')
    group.add_argument('--audit')
    group.add_argument('--resume', help='audit finished blocks, execute missing directories only')
    args = parser.parse_args()
    run(OUT/(args.run or args.audit or args.resume), bool(args.audit), bool(args.resume))
