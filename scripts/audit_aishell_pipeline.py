"""Audit a completed run without inference. Export aggregates only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics as stats
import sys
import unicodedata

from audit_mtmd_async_prefetch import EXPECTED_XRT, verify_bridge_dir
from check_midpoint_p5 import check_log
from run_aishell_pipeline import BLOCKS, DATA, MANIFEST, WARM, samples, shapes
from run_encoder_real_profile import durable
from project_config import ROOT

sys.path.insert(0, str(ROOT / 'pipeline'))
from phase2_pipeline import llama_fa_text


def norm(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith('P'))


def distance(a, b):
    prev = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]


def describe(values):
    values = sorted(values)
    assert all(math.isfinite(v) for v in values)
    return {k: round(v, 4) for k, v in dict(mean=stats.mean(values), p50=stats.median(values),
            p90=values[math.ceil(.9*len(values))-1], p95=values[math.ceil(.95*len(values))-1],
            p99=values[math.ceil(.99*len(values))-1], maximum=values[-1]).items()}


def read(path):
    return json.loads(path.read_text())


def audit_block(path, mode, batch, *, variant='midpoint'):
    start, finish = read(path/'start.json'), read(path/'finish.json')
    npu = mode == 'npu-sync'
    assert start['plan']['encoder'] == mode and start['plan']['fa_mode'] == 'both'
    assert [x['manifest'] for x in start['devices']] == [npu, False]
    if start['plan'].get('asr_dry'):
        from run_pipeline import DRY_SETTINGS
        assert start['plan']['dry_verified'] == DRY_SETTINGS
    assert finish['exit_codes'] == [0, 0]
    calls = [json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines()]
    assert [x['id'] for x in calls] == [None]*len(WARM) + [x['sample_id'] for x in batch]
    inputs = WARM + [DATA / x['audio_filepath'] for x in batch]
    expected = []
    for item, audio in zip(calls, inputs):
        assert item['windows'] == shapes(audio)
        expected.extend(item['windows'])
        res = item['response']
        prof = res['asr_profile']
        assert ('asr_repeat_period' in prof) == start['plan'].get('repeat_guard', False)
        assert 0 <= prof.get('asr_repeat_period', 0) <= 16
        assert res['success'] and res['words'] and res['text'] and item['wall_ms'] > 0
        assert [w['word'] for w in res['words']] == llama_fa_text(res['text']).split()
        assert prof['audio_encode_ms'] > 0 and prof['cache_n'] == 0
        assert prof['prompt_n'] == 15 + sum(13*(w//100) for w in item['windows'])
        assert prof['predicted_n'] > 0
        assert all(res['timing'][key] > 0 for key in ('asr_s','fa_encode_s','fa_decode_s'))
    check_log(path/'asr.log', 'sync' if npu else 'gpu', expected)
    for name in ('asr.log', 'pipeline.log'):
        log = (path/name).read_text(errors='replace')
        assert 'offloaded 29/29 layers to GPU' in log
        if name == 'pipeline.log':
            assert 'CLIP using Vulkan0 backend' in log and 'NPU audio bridge ready' not in log
    result = dict(mode=mode, count=len(batch), ready_s=round(start['ready_s'], 3),
                  windows_with_warmup=len(expected), **finish)
    if npu:
        bridge = path/'bridge'
        assert start['plan'].get('npu_variant', 'midpoint') == variant
        info = verify_bridge_dir(bridge, variant=variant)
        from midpoint_npu_bridge import POOLED_XRT
        expected_xrt = POOLED_XRT if variant == 'pooled' else EXPECTED_XRT
        ready = read(bridge/'ready-snapshot.json')
        assert ready['protocol_version'] == 2 and read(bridge/'manifest.json')['status'] == 'stopped'
        counts = Counter(map(str, expected))
        assert info['xrt_cmds_by_shape'] == {k: (counts[k]+1)*v for k,v in expected_xrt.items()}
        assert info['worker_calls_total'] == len(expected)+8
        assert all(not Path(w['sock']).exists() and not (Path('/dev/shm')/w['shm_v2']).exists()
                   for w in ready['workers'].values())
        result['bridge'] = info
    return calls[len(WARM):], result


def record(item, row):
    res = item['response']
    ref, hyp = norm(row['reference_text']), norm(res['text'])
    assert ref
    timings = {k: res['asr_profile'][k] for k in ('audio_preprocess_ms', 'audio_encode_ms',
               'text_prefill_wall_ms', 'prompt_ms', 'predicted_ms', 'predicted_n', 'queue_ms')}
    timings.update({k[:-2]+'_ms':1000*res['timing'][k] for k in
                    ('asr_s','fa_encode_s','fa_decode_s','overlap_s','total_s')})
    timings['wall_ms'] = item['wall_ms']
    words = res['words']
    edges = [w[k] for w in words for k in ('start','end')]
    return dict(times=timings, text=res['text'], hyp=hyp, chars=len(ref),
                repeat_stop=res['asr_profile'].get('asr_repeat_period', 0) > 0,
                errors=distance(ref, hyp), words=words, duration=row['duration_s'],
                valid=edges == sorted(edges) and 0 <= edges[0] <= edges[-1] <= row['duration_s']+.001,
                speaker=row['speaker_id'], windows=item['windows'], duration_bin=row['duration_bin'])


def summarize(group):
    chars = sum(x['chars'] for x in group)
    errors = sum(x['errors'] for x in group)
    wall = sum(x['times']['wall_ms'] for x in group)
    duration = sum(x['duration'] for x in group)
    return dict(n=len(group), reference_chars=chars, edits=errors, cer_pct=round(100*errors/chars, 5),
                exact=sum(x['errors']==0 for x in group), valid_boundaries=sum(x['valid'] for x in group),
                words=sum(len(x['words']) for x in group), audio_s=duration,
                wall_s=round(wall/1000, 4), rtf=round(wall/1000/duration, 6),
                capped=sum(x['times']['predicted_n']>=256 for x in group),
                repeat_stops=sum(x['repeat_stop'] for x in group),
                repeat_stop_edits=sum(x['errors'] for x in group if x['repeat_stop']),
                capped_edits=sum(x['errors'] for x in group if x['times']['predicted_n']>=256),
                times={k:describe([x['times'][k] for x in group]) for k in group[0]['times']})


def paired(pairs):
    delta = [b['times']['wall_ms']-a['times']['wall_ms'] for a,b in pairs]
    same = [(a,b) for a,b in pairs if a['hyp']==b['hyp']]
    return dict(gpu=summarize([a for a,b in pairs]), npu=summarize([b for a,b in pairs]),
                delta_wall_ms=describe(delta), npu_faster=sum(v<0 for v in delta),
                raw_equal=sum(a['text']==b['text'] for a,b in pairs), normalized_equal=len(same),
                same_hyp_identical_fa=sum(a['words']==b['words'] for a,b in same),
                fewer_edits=sum(b['errors']<a['errors'] for a,b in pairs),
                more_edits=sum(b['errors']>a['errors'] for a,b in pairs))


def intervals(pairs):
    """Resample whole speakers, keeping both measurements of each utterance."""
    rng = random.Random(20261217)
    groups = []
    for sp in sorted({a['speaker'] for a,b in pairs}):
        sub = [(a,b) for a,b in pairs if a['speaker']==sp]
        groups.append((sum(a['chars'] for a,b in sub), sum(b['errors']-a['errors'] for a,b in sub),
                       sum(b['times']['wall_ms']-a['times']['wall_ms'] for a,b in sub)))
    cer, ms = [], []
    for _ in range(10000):
        chars, errors, wall = map(sum, zip(*rng.choices(groups, k=len(groups))))
        cer.append(100*errors/chars)
        ms.append(wall/len(pairs))
    return {k:[round(sorted(v)[i], 5) for i in (249,9749)]
            for k,v in [('cer_delta_pp',cer),('wall_delta_ms',ms)]}


def audit(directory):
    setup = read(directory/'setup.json')
    assert setup['manifest'] == MANIFEST and setup['config']['runtime']['fa_backend'] == 'llama'
    rows = samples()
    by_mode = {'gpu':{}, 'npu-sync':{}}
    blocks = []
    plans = []
    for i, (mode, half) in enumerate(BLOCKS):
        batch = rows[150*half:150*(half+1)]
        block_dir = directory/f'{i}-{mode}'
        plan = read(block_dir/'start.json')['plan']
        plans.append({k:v for k,v in plan.items() if k != 'encoder'})
        calls, evidence = audit_block(block_dir, mode, batch)
        blocks.append(evidence)
        for item, row in zip(calls,batch):
            by_mode[mode][item['id']] = record(item,row)
    assert all(plan == plans[0] for plan in plans)
    pairs = [(by_mode['gpu'][x['sample_id']], by_mode['npu-sync'][x['sample_id']]) for x in rows]
    assert all(a['windows']==b['windows'] for a,b in pairs)
    uncapped = [(a,b) for a,b in pairs if max(a['times']['predicted_n'],b['times']['predicted_n']) < 256]
    matched = [b['times']['wall_ms']-a['times']['wall_ms'] for a,b in pairs if a['hyp']==b['hyp']]
    assert setup.get('repeat_guard', False) == plans[0].get('repeat_guard', False)
    assert setup.get('asr_dry', False) == plans[0].get('asr_dry', False)
    report = dict(run=directory.name, repeat_guard=setup.get('repeat_guard', False),
                  asr_dry=setup.get('asr_dry', False),
                  blocks=blocks, overall=paired(pairs),
                  both_below_limit=paired(uncapped) if uncapped else None,
                  by_duration={label:paired([(a,b) for a,b in pairs if a['duration_bin']==label])
                               for label in ('lt4','4to6','6to8','8to10','ge10')},
                  same_normalized_text_wall_delta_ms=describe(matched) if matched else None,
                  windows=dict(Counter(w for a,b in pairs for w in a['windows'])),
                  speaker_bootstrap_95_npu_minus_gpu=intervals(pairs),
                  by_windows={n:paired([(a,b) for a,b in pairs if len(a['windows'])==n]) for n in (1,2)},
                  by_order=[paired(pairs[:150]), paired(pairs[150:])])
    durable(directory/'summary.json', report)
    print(json.dumps(report['overall'], indent=2))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('requires Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    audit(parser.parse_args().run)
