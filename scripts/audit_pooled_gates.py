"""Reconstruct pooled C/D/E aggregates from private evidence, without inference."""
import argparse
from collections import defaultdict
from math import isfinite
import json
from statistics import mean

import numpy as np

from audit_mtmd_async_prefetch import extract_asr_text
from run_pooled_gates import (BASE, MODES, POOLED_SHA, asset, bridge_check, cases, inputs,
                              plan, read, sha, signatures)


def offline(d, gate, i, cfg, rows, warm, mode):
    items, prep = cases(gate, i, rows, warm)
    config = plan(d, cfg, mode, items, prep)
    assert read(d/(mode+'-cfg.json')) == config
    result = read(d/(mode+'.json'))
    assert result['npu_enabled'] and result['async_prefetch_enabled'] == (mode == 'npu-async')
    for k in ('mode','label','max_tokens','n_ctx','n_batch','n_gpu_layers','n_threads'):
        assert config[k] == result[k]
    shapes = {r['id']:r['frames'] for r in rows}
    for key, specs in [('warmup', prep), ('cases', items)]:
        assert [r['id'] for r in result[key]] == [s['id'] for s in specs]
        for r,s in zip(result[key], specs):
            frames = ([800]*s['synthetic_windows'] if gate == 'd' else
                      warm['frames'] if key == 'warmup' else shapes[s['id']])
            assert r['audio_windows'] == len(frames)
            assert r['prefetch_hits'] == (len(frames) if mode == 'npu-async' else 0)
            if key == 'cases':
                assert r['repeat'] == s['repeat'] and r['window_tokens'] == [13*f//100 for f in frames]
                assert 0 < len(r['token_ids']) == r['n_decoded'] <= s['max_tokens']
                assert isfinite(r['prompt_eval_wall_ms']) and r['prompt_eval_wall_ms'] > 0
    return [dict(r, round=i, transcript=extract_asr_text(r['text'])) for r in result['cases']]


def paired(gate, rows, runs):
    n = 4 if gate == 'c' else 2
    fields = (['total_asr_wall_ms','prompt_eval_wall_ms','audio_encode_wait_ms','llm_prefill_ms','decode_wall_ms']
              if gate == 'c' else ['http_wall_ms','prompt_ms','audio_encode_ms','text_prefill_wall_ms','predicted_ms'])
    groups = defaultdict(list)
    sizes = {r['id']:len(r['frames']) for r in rows}
    for r in rows:
        groups[r['speaker_id']].append(r['id'])
    assert len(groups) == 20 and all(len(v) == 3 for v in groups.values())
    pairs, capped, stats = {}, set(), {}
    for mode in MODES:
        calls = runs[mode]
        assert len(calls) == n*60
        pairs[mode] = {(r['round'],r['id']):r for r in calls}
        assert set(pairs[mode]) == {(j,k) for k in sizes for j in range(n)}
        assert all(isfinite(r[k]) and r[k] >= 0 for k in fields for r in calls)
        limits = [r['id'] for r in calls if r['n_decoded'] == 256]
        capped.update(limits)
        stats[mode] = dict(calls=len(calls), capped=len(limits),
                           **{k:mean(r[k] for r in calls) for k in fields})
        if gate == 'c':
            stats[mode]['hits'] = sum(r['prefetch_hits'] for r in calls)
    sync, prefetch = (pairs[m] for m in MODES)
    stats['equal_text'] = sum(sync[k]['transcript'] == prefetch[k]['transcript'] for k in sync)
    stats['uncapped_recordings'] = len(sizes)-len(capped)
    stats['uncapped_ms'] = {m:mean(r[fields[0]] for r in runs[m] if r['id'] not in capped) for m in MODES}
    stats['async_minus_sync'] = {}
    for metric in fields[:2]:
        delta = {k:prefetch[k][metric]-sync[k][metric] for k in sync}
        speaker = np.array([mean(delta[j,k] for k in ids for j in range(n)) for ids in groups.values()])
        indices = np.random.default_rng(20261226).integers(len(speaker), size=(10000,len(speaker)))
        ci = np.percentile(speaker[indices].mean(axis=1), [2.5,97.5])
        stats['async_minus_sync'][metric] = dict(
            mean=mean(delta.values()), ci=ci.tolist(), faster=sum(v<0 for v in delta.values()),
            round_ms=[mean(delta[j,k] for k in sizes) for j in range(n)],
            by_windows_ms=[mean(v for (_,k),v in delta.items() if sizes[k]==w) for w in (1,2)])
    return stats


def scaling(runs):
    out = {}
    for mode, calls in runs.items():
        assert len(calls) == 16
        out[mode] = dict(hits=sum(r['prefetch_hits'] for r in calls),
                         prompt_eval_ms=[mean(r['prompt_eval_wall_ms'] for r in calls
                                              if r['audio_windows']==w) for w in range(1,5)])
    baseline = out['npu-sync']['prompt_eval_ms']
    for mode in ('npu-serial','npu-async'):
        out[mode]['minus_sync_ms'] = [a-b for a,b in zip(out[mode]['prompt_eval_ms'],baseline)]
    return out


def audit(gate, folder):
    cfg, rows, warm = inputs()
    sig = signatures()
    model = sha(asset(cfg, 'asr_model'))
    runs = defaultdict(list)
    http = {}
    bridges, resources, scripts = [], [], set()
    for i in range(4 if gate == 'c' else 1):
        d = folder/f'{gate}-{i}'
        modes = ('npu-serial', *MODES) if gate == 'd' else MODES[::(-1)**i]
        meta = read(d/'complete.json')
        assert meta['order'] == list(modes) and meta['gate'] == gate and meta['block'] == i
        assert meta['w5'] == POOLED_SHA and meta['variant'] == 'pooled'
        assert meta['signatures'] == sig and meta['model'] == model
        scripts.add(meta['script'])
        bridge = bridge_check(d, gate, rows, warm, modes)
        assert bridge == meta['bridge']
        bridges.append(bridge)
        for mode in modes:
            proc = read(d/(mode+'-proc.json'))
            assert proc == meta['resources'][mode] and proc['min_avail_bytes'] >= 8*2**30
            resources.append(proc)
            if gate == 'e':
                from pooled_gate_http import audit_http
                runs[mode], http[mode] = audit_http(d, cfg, rows, warm, mode)
            else:
                runs[mode].extend(offline(d, gate, i, cfg, rows, warm, mode))
    assert len(scripts) == 1
    return dict(**({'http':http} if http else {}),
                run=folder.name, gate=gate, variant='pooled', w5=POOLED_SHA, runner=scripts.pop(),
                bridges=bridges, xrt=sum(b['xrt_cmds_total'] for b in bridges),
                min_available_gib=min(r['min_avail_bytes'] for r in resources)/2**30,
                metrics=scaling(runs) if gate=='d' else paired(gate,rows,runs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gate', choices=['c','d','e'])
    parser.add_argument('tag')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Enable assertions')
    print(json.dumps(audit(args.gate, BASE/args.tag), indent=2, allow_nan=False))
