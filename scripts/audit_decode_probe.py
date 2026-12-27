"""Offline aggregate-only audit of ASR generation intervals and Vulkan shape controls."""

import argparse
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from audit_concurrency_attribution import audit_block, load_reference_texts
from build_decode_probe import OUT, BUILD, ENGINE
from run_encoder_real_profile import sha


def stats(values):
    values = sorted(values)
    assert values

    def pct(q):
        pos = q * (len(values) - 1)
        i = int(pos)
        return values[i] + (pos - i) * (values[min(i + 1, len(values) - 1)] - values[i])

    return dict(n=len(values), mean=st.mean(values), p50=pct(0.5), p95=pct(0.95))


def matrix_mib(model):
    # Static storage, never a DRAM traffic counter. This GGUF ties the output
    # projection to the embedding table. Count this matrix exactly once.
    sys.path.insert(0, str(ENGINE / 'gguf-py'))
    import gguf

    matrices = Counter()
    for t in gguf.GGUFReader(str(model)).tensors:
        if len(t.shape) != 2:
            continue
        name = t.name.split('.')[-2]
        if name.startswith('ffn_'):
            group = 'ffn'
        elif name.startswith('attn_'):
            group = 'other_matmul'
        else:
            assert name == 'token_embd' and tuple(t.shape) == (2048, 151936)
            group = 'output'
        matrices[group] += t.n_bytes
    return {k: int(v)/2**20 for k,v in matrices.items()}


def read_micro(folder, model):
    hashes = json.loads((folder / 'hashes.json').read_text())
    for p in [
        Path(__file__).with_name('decode_micro.cpp'),
        OUT / 'decode-micro',
        model,
        BUILD / 'bin/libllama.so',
        BUILD / 'bin/libggml-vulkan.so',
    ]:
        assert sha(p) == hashes[p.name]
    steps = defaultdict(list)
    for line in (folder / 'regular.txt').read_text().splitlines():
        r, prefix, width, step, ms = line.split()
        steps[int(prefix), int(width)].append((int(r), int(step), float(ms)))
    for name in ('regular', 'profile'):
        log = (folder / f'{name}.log').read_text()
        assert 'offloaded 29/29 layers to GPU' in log and 'n_seq_max     = 4' in log
    assert len(steps) == 8
    operators = defaultdict(Counter)
    nprofile = Counter()
    in_step = False
    for line in log.splitlines():
        if line.startswith('PROBE '):
            _, prefix, width, step = map(int, line.split()[1:])
            key = prefix, width
            in_step = step >= 4
            seen = Counter()
        elif in_step and line == 'END_PROBE':
            assert seen['output'] > 0 and seen['attention'] > 0 and seen['ffn'] > 0
            operators[key].update(seen)
            nprofile[key] += 1
            in_step = False
        elif in_step and ' us = ' in line:
            desc, duration = line.split(' us = ')
            us = float(duration.split()[0])
            if 'MUL_MAT' in desc:
                m, k = (int(re.search(' ' + x + r'=(\d+)', desc)[1]) for x in ('m', 'k'))
                if m == 151936:
                    part = 'output'
                elif 6144 in (m, k):
                    part = 'ffn'
                else:
                    part = 'other_matmul'
            elif 'FLASH_ATTN' in desc:
                part = 'attention'
            else:
                part = 'other'
            seen[part] += us
    out = {}
    for (prefix, b), arr in sorted(steps.items()):
        assert sorted((r, i) for r, i, _ in arr) == [(r, i) for r in range(2) for i in range(4, 36)]
        times = stats([v for _, _, v in arr])
        cost = times['mean'] / b
        counts = operators[prefix, b]
        assert nprofile[prefix, b] == 8
        out[f'p{prefix}_b{b}'] = dict(
            step_ms=times,
            amortized_ms=cost,
            tokens_s=1000 / cost,
            speedup=st.mean(v for _, _, v in steps[prefix, 1]) / cost,
            profiled_steps=8,
            vk_percent={k: 100 * v / sum(counts.values()) for k, v in counts.items()},
        )
    return out


def parse_events(lines, expected, n_warm):
    """Verify every sample index. Rebuild wall intervals independently of request order."""
    samples = defaultdict(list)
    inits = []
    events, batches = [], []
    prev = 0
    for line in lines:
        kind, *values = line.split()
        a, b, x, y, z = map(int, values)
        assert prev <= a <= b
        prev = b
        if kind == 'I':
            inits.append((x, a))
        if kind == 'S':
            assert y == len(samples[x]) + 1
            samples[x].append(b)
        events.append((kind, a, b, x, y, z))
    assert len(inits) == len(samples) == len(expected) + n_warm
    assert {i for i, _ in inits} == set(samples)
    cut = inits[n_warm][1]
    assert all(samples[i][-1] < cut for i, _ in inits[:n_warm])
    seq = [samples[i] for i, _ in inits[n_warm:]]
    # Exact multiset match to the HTTP timing, independent of concurrent response order.
    assert sorted((len(s), s[-1] - s[0]) for s in seq) == sorted(expected)
    spans = []
    for k, a, b, x, y, z in events:
        if a < cut:
            continue
        if k == 'D':
            assert 0 <= x <= min(y, 4) and z in (0, 1)
            typ = 'pure' if x and x == y and not z else ('mixed' if x else 'prompt')
            batches.append(dict(typ=typ, g=x, n=y, sync=None, indices=[], call=b - a, sample=0))
            name = typ + '_call'
        elif k == 'Y':
            cur = batches[-1]
            assert (x, y) == (cur['g'], cur['n']) and cur['sync'] is None
            cur['sync'] = b - a
            name = cur['typ'] + '_sync'
        elif k == 'S':
            cur = batches[-1]
            assert cur['sync'] is not None and z < cur['n']
            assert (y > 1) == (z < cur['g'])
            if y > 1:
                cur['indices'].append(z)
            cur['sample'] += b - a
            name = 'sample_accept'
        elif k == 'A':
            assert z == 0
            name = 'media_chunk'
        else:
            assert k == 'I'
            name = 'sampler_init'
        spans.append((name, a, b))
    for batch in batches:
        assert sorted(batch['indices']) == list(range(batch['g']))
    assert sum(q['g'] for q in batches) == sum(len(s) - 1 for s in seq)
    # Clip each non-overlapping host event to every request's first..last sample.
    # Shared work is charged to each overlapping request only in this latency view.
    bills, gaps = [], []
    for s in seq:
        cost = Counter()
        pointer = 0
        for name, a, b in spans:
            if a >= s[-1]:
                break
            if b > s[0]:
                cost[name] += min(b, s[-1]) - max(a, s[0])
        cost['residual'] = s[-1] - s[0] - sum(cost.values())
        assert cost['residual'] >= 0
        bills.append(cost)
        for start, stop in zip(s, s[1:]):
            # Mark a gap once if other prompt work was encountered. Same-batch
            # text rows make the whole step mixed, including its generation rows.
            interrupted = False
            while pointer < len(spans) and spans[pointer][1] < stop:
                label, _, end = spans[pointer]
                if end > start and label not in ('pure_call', 'pure_sync', 'sample_accept'):
                    interrupted = True
                pointer += 1
            gaps.append((interrupted, (stop - start) / 1000))
    assert len(gaps) == sum(batch['g'] for batch in batches)
    return batches, bills, [(b - a) / 1000 for k, a, b, *_ in events if k == 'I' and a >= cut], gaps


def decode_stats(parts):
    batches, bills, init, gaps = ([elem for p in parts for elem in p[i]] for i in range(4))
    total = sum(bills, Counter())
    pure = [q for q in batches if q['typ'] == 'pure']
    gen = [q for q in batches if q['g']]
    n = sum(q['g'] for q in gen)
    hist = Counter(q['g'] for q in gen)
    timing = {}
    for b in sorted(hist):
        group = [q for q in pure if q['g'] == b]
        if group:
            step = stats([(q['call'] + q['sync'] + q['sample']) / 1000 for q in group])
            timing[b] = dict(step_ms=step, amortized_ms=step['mean'] / b)
    keys = sorted(total)
    gap_stats = {}
    for mark, label in [(False, 'generation_only'), (True, 'with_other_prompt_or_init')]:
        values = [x for flag, x in gaps if flag == mark]
        if values:
            gap_stats[label] = dict(
                **stats(values),
                count_pct=100 * len(values) / n,
                generation_time_pct=100000 * sum(values) / sum(total.values()),
            )
    assert abs(sum(x for _, x in gaps) * 1000 - sum(total.values())) < 0.01
    return dict(
        requests=len(bills),
        generation_steps=len(gen),
        generation_rows=n,
        consecutive_sample_gaps_ms=gap_stats,
        width_histogram=dict(sorted(hist.items())),
        mean_width=n / len(gen),
        full_width_step_pct=100 * hist[4] / len(gen),
        full_width_row_pct=400 * hist[4] / n,
        mixed_steps=len(gen) - len(pure),
        pure_by_width=timing,
        mean_generation_ms=sum(total.values()) / len(bills) / 1000,
        mean_inclusive_ms={k: total[k] / len(bills) / 1000 for k in keys},
        inclusive_pct={k: 100 * total[k] / sum(total.values()) for k in keys},
        sampler_init_ms=stats(init),
    )


def summarize(directory, micro, partial=False):
    meta = json.loads((directory / 'setup.json').read_text())
    for path, h in meta['sha256'].items():
        assert sha(Path(path)) == h, path
    refs = load_reference_texts()
    parts = defaultdict(list)
    groups = defaultdict(list)
    blocks = defaultdict(list)
    for spec in meta['blocks']:
        block = directory / spec['block_id']
        if partial and not (block / 'finish.json').exists():
            continue
        recs, evidence = audit_block(block, spec, meta, verify_assets=False, ref_texts=refs)
        assert len(recs) == 40
        if spec['path_mode'] == 'R1':
            assert all(r['valid_boundaries'] for r in recs)
        is_trace = spec['mode'] == 'trace'
        start = json.loads((block / 'start.json').read_text())
        actual = Path(start['devices'][0]['binary'])
        assert actual == (
            OUT / 'trace-bin/llama-server' if is_trace else Path(meta['config']['paths']['asr_binary'])
        )
        key = f"{spec['encoder']}_{spec['path_mode']}_C{spec['concurrency']}_{spec['mode']}"
        groups[key].extend(recs)
        blocks[key].append(evidence)
        if is_trace:
            expected = [
                (r['times']['predicted_n'], round(r['times']['predicted_ms'] * 1000)) for r in recs
            ]
            parts[key].append(
                parse_events(
                    (block / 'trace.txt').read_text().splitlines(), expected, len(meta['warmup_files'])
                )
            )
    result = dict(
        blocks=sum(map(len, blocks.values())),
        requests=sum(map(len, groups.values())),
        samples_per_round=len(meta['selected_samples']),
        slots=4,
        source=directory.name,
        micro=micro.name,
        conditions={},
        controls={},
        fixed_width=read_micro(micro, Path(meta['config']['paths']['asr_model'])),
        matrix_mib=matrix_mib(Path(meta['config']['paths']['asr_model'])),
    )
    if not partial:
        if 'reused_stage2' in meta:
            assert all(s['npu_variant'] == 'pooled' for s in meta['blocks'])
            assert (result['blocks'], result['requests'], len(groups)) == (12, 480, 6)
            assert sum((directory/s['block_id']).is_symlink() for s in meta['blocks']) == 4
            result.update(npu_variant='pooled', new_requests=320, reused_requests=160,
                          reused_stage2=meta['reused_stage2'])
        else:
            assert (result['blocks'], result['requests'], len(groups)) == (14, 560, 7)
    for key, records in groups.items():
        ev = blocks[key]
        if not partial:
            assert len(records) == 80 and sorted(e['round'] for e in ev) == [0, 1]
        metrics = {
            k: stats([r['times'][k] for r in records])
            for k in (
                'client_wall_ms',
                'queue_ms',
                'audio_encode_ms',
                'text_prefill_wall_ms',
                'predicted_ms',
                'predicted_n',
            )
        }
        cur = dict(
            metrics=metrics,
            req_s=len(records) / sum(e['batch_wall_s'] for e in ev),
            by_round_req_s=[e['throughput_req_per_s'] for e in ev],
            gpu_busy_pct_by_round=[e['resources']['gpu_busy_percent']['mean'] for e in ev],
            by_round_predicted_ms=[
                st.mean(r['times']['predicted_ms'] for r in records if r['round'] == e['round'])
                for e in ev
            ],
            min_available_gib=min(e['resources']['min_available_gib'] for e in ev),
            peak_tree_rss_mib=max(e['resources']['simultaneous_peak_rss_mib'] for e in ev),
            caps=sum(r['capped'] for r in records),
            guards=sum(r['repeat_stop'] for r in records),
            edits=sum(r['edits'] for r in records),
            reference_chars=sum(r['ref_chars'] for r in records),
        )
        if key in parts:
            cur['trace'] = decode_stats(parts[key])
            cur['trace']['round_widths'] = [decode_stats([p])['mean_width'] for p in parts[key]]
            assert abs(metrics['predicted_ms']['mean'] - cur['trace']['mean_generation_ms']) < 0.001
        result['conditions'][key] = cur
    for c in (1, 4):
        tag = f'npu-sync_R1_C{c}_'
        ref, test = (groups.get(tag + m, []) for m in ('control', 'trace'))
        if not ref or len(test) != len(ref):
            assert partial
            continue

        def index(items):
            return {(r['round'], r['sample_id']): r for r in items}

        left, right = index(ref), index(test)
        assert left.keys() == right.keys() and len(left) == len(ref)
        equal = [k for k in left if left[k]['hyp'] == right[k]['hyp']]
        out = dict(
            n=len(ref),
            normalized_equal=len(equal),
            same_hyp_fa_exact=sum(left[k]['words'] == right[k]['words'] for k in equal),
        )
        for col in ('client_wall_ms', 'predicted_ms'):
            out[col + '_change_pct'] = 100 * (
                sum(r['times'][col] for r in test) / sum(r['times'][col] for r in ref) - 1
            )
        result['controls'][f'C{c}'] = out
    return result


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj, 5) if isinstance(obj, float) else obj


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='real01')
    parser.add_argument('--micro', default='micro01')
    parser.add_argument('--partial', action='store_true', help='diagnostics only, never publish')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(rounded(summarize(OUT / args.run, OUT / args.micro, args.partial)), indent=2))
