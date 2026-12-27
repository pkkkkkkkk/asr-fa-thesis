#!/usr/bin/env python3
"""Offline saved-evidence audit for encoder-async-prefetch (zero new inference)."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics

from project_config import ROOT
from run_encoder_real_profile import durable
from run_encoder_pairfusion import read
from audit_encoder_lite12_preempt import exact_bootstrap_mean, parse_worker_xrt

EXPECTED_XRT = {'100': 4, '200': 5, '300': 4, '400': 4, '500': 5, '600': 5, '700': 5, '800': 5}


def verify_bridge_dir(bdir: Path, *, variant='midpoint'):
    snapshot = bdir / 'ready-snapshot.json'
    m = read(snapshot if snapshot.exists() else bdir / 'manifest.json')
    sd = read(bdir / 'shutdown.json')
    assert m['status'] == 'ready' and m.get('variant', 'midpoint') == variant
    assert set(m['workers']) == set(sd['exits']) == set(EXPECTED_XRT)
    expected = EXPECTED_XRT
    if variant == 'pooled':
        from midpoint_npu_bridge import POOLED_XRT, POOLED_SHA, pooled_reference
        assert m['w5_sha256'] == POOLED_SHA
        ref = pooled_reference()
        assert m['mmproj']['sha256'] == ref['mmproj']
        for f, worker in m['workers'].items():
            for k in ('model', 'model_sha256', 'context_sha256'):
                assert worker[k] == ref['models'][f][k]
        expected = POOLED_XRT
    else:
        assert variant == 'midpoint'
    assert sd['after_context_clean'] is True
    assert all(v == 0 for v in sd['exits'].values()), f'Non-zero worker exit in {bdir}: {sd["exits"]}'
    before = (bdir / 'before.txt').read_text()
    after = (bdir / 'after.txt').read_text()
    assert 'No hardware contexts running' in before
    assert 'No hardware contexts running' in after
    ready_p = bdir / 'ready.txt'
    bs_p = bdir / 'before-shutdown.txt'
    by_shape = {}
    calls_by_shape = {}
    for f, info in m['workers'].items():
        pid = info['pid']
        st = read(bdir / f'worker-{f}-stats.json')
        assert st['pid'] == pid
        ready_cmds = parse_worker_xrt(ready_p, pid)
        bs_cmds = parse_worker_xrt(bs_p, pid)
        expected_ready = info['warmup_calls'] * expected[f]
        expected_bs = st['total_calls'] * expected[f]
        assert ready_cmds == expected_ready, f'XRT ready cmd mismatch for {f} in {bdir}: {ready_cmds} vs {expected_ready}'
        assert bs_cmds == expected_bs, f'XRT shutdown cmd mismatch for {f} in {bdir}: {bs_cmds} vs {expected_bs}'
        by_shape[f] = bs_cmds
        calls_by_shape[f] = st['total_calls']
    return {
        'startup_s': round(m['startup_s'], 3),
        'xrt_cmds_by_shape': by_shape,
        'xrt_cmds_total': sum(by_shape.values()),
        'worker_calls_total': sum(calls_by_shape.values()),
        'after_clean': True,
    }


def extract_asr_text(raw: str) -> str:
    m = re.search(r'<asr_text>(.*?)(?:</asr_text>|$)', raw, re.S)
    return (m.group(1).strip() if m else raw.strip())


def char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def summarize_paired_metric(by_mode: dict, metric_key: str, n_cases: int = 6):
    # by_mode[mode][case_idx] = list of 4 round values
    out = {}
    for mode in ('gpu-sync', 'npu-sync', 'npu-async'):
        per_case = [statistics.mean(by_mode[mode][i]) for i in range(n_cases)]
        all_vals = [v for i in range(n_cases) for v in by_mode[mode][i]]
        n_rounds = len(by_mode[mode][0])
        round_means = [
            statistics.mean(by_mode[mode][i][r] for i in range(n_cases))
            for r in range(n_rounds)
        ]
        out[mode] = {
            'mean_ms': round(statistics.mean(per_case), 3),
            'median_ms': round(statistics.median(per_case), 3),
            'min_case_mean_ms': round(min(per_case), 3),
            'max_case_mean_ms': round(max(per_case), 3),
            'all_calls_mean_ms': round(statistics.mean(all_vals), 3),
            'round_means_ms': [round(x, 3) for x in round_means],
        }

    def pair_diff(a_mode, b_mode):
        # Negative delta means a_mode is faster (lower ms) than b_mode
        diffs_case = [statistics.mean(by_mode[a_mode][i]) - statistics.mean(by_mode[b_mode][i]) for i in range(n_cases)]
        faster_pairs = sum(
            by_mode[a_mode][i][r] < by_mode[b_mode][i][r]
            for i in range(n_cases)
            for r in range(len(by_mode[a_mode][i]))
        )
        total_pairs = sum(len(by_mode[a_mode][i]) for i in range(n_cases))
        b_mean = statistics.mean(statistics.mean(by_mode[b_mode][i]) for i in range(n_cases))
        a_mean = statistics.mean(statistics.mean(by_mode[a_mode][i]) for i in range(n_cases))
        boot = exact_bootstrap_mean(diffs_case)
        return {
            'delta_mean_ms': round(a_mean - b_mean, 3),
            'pct_change': round(((a_mean - b_mean) / b_mean) * 100.0, 2) if b_mean > 0 else 0.0,
            'speedup_b_over_a': round(b_mean / a_mean, 4) if a_mean > 0 else None,
            'a_faster_pairs': faster_pairs,
            'total_pairs': total_pairs,
            'exact_bootstrap_case_delta_ms': {k: round(v, 3) if isinstance(v, float) else v for k, v in boot.items()},
        }

    out['paired'] = {
        'npu_async_vs_npu_sync': pair_diff('npu-async', 'npu-sync'),
        'npu_async_vs_gpu_sync': pair_diff('npu-async', 'gpu-sync'),
        'npu_sync_vs_gpu_sync': pair_diff('npu-sync', 'gpu-sync'),
    }
    return out


def audit(run_dir: Path, publish_path: Path = None):
    meta = read(run_dir / 'run-meta.json')
    priv_ds = read(run_dir / 'private-dataset.json')
    build_meta = read(ROOT / 'results/build-mtmd-npu/build-meta.json')
    assert meta['status'] == 'completed'
    assert meta['baseline_preserved_after_run'] is True
    assert build_meta['baseline_preserved'] is True
    assert 'No hardware contexts running' in (run_dir / 'xrt/initial.txt').read_text()
    assert 'No hardware contexts running' in (run_dir / 'xrt/final.txt').read_text()

    id_to_idx = {d['id']: d['case_index'] for d in priv_ds['dev_items']}
    forbidden_tokens = set()
    for d in priv_ds['dev_items']:
        forbidden_tokens.add(d['id'])
        forbidden_tokens.add(Path(d['wav_path']).stem)
        forbidden_tokens.add(Path(d['wav_path']).name)

    # Gate B audit
    gate_b = read(run_dir / 'gate-b-parity/parity-summary.json')
    b_bridge = verify_bridge_dir(run_dir / 'gate-b-parity/bridge')
    assert gate_b['all_exact_frozen_midpoint'] is True
    assert gate_b['all_exact_sync_vs_async'] is True
    assert gate_b['total_windows'] == 12
    assert gate_b['total_async_hits'] == 12

    # Gate C audit
    gate_c_dir = run_dir / 'gate-c-mtmd-helper'
    gate_c_meta = read(gate_c_dir / 'gate-c-meta.json')
    c_bridges = [verify_bridge_dir(gate_c_dir / f'round-{r}/bridge') for r in range(4)]

    metrics = [
        'prompt_eval_wall_ms', 'audio_encode_wait_ms', 'audio_encode_npu_ms',
        'llm_prefill_ms', 'overlap_hidden_ms', 'tokenize_wall_ms',
        'decode_wall_ms', 'total_asr_wall_ms',
    ]
    c_data = {m: {mode: [[] for _ in range(6)] for mode in ('gpu-sync', 'npu-sync', 'npu-async')} for m in metrics}
    c_tokens = {mode: [[] for _ in range(6)] for mode in ('gpu-sync', 'npu-sync', 'npu-async')}
    c_texts = {mode: [[] for _ in range(6)] for mode in ('gpu-sync', 'npu-sync', 'npu-async')}
    c_hits = {'gpu-sync': 0, 'npu-sync': 0, 'npu-async': 0}
    c_wins = {'gpu-sync': 0, 'npu-sync': 0, 'npu-async': 0}
    c_init_ms = {'gpu-sync': [], 'npu-sync': [], 'npu-async': []}
    c_peak_rss = {'gpu-sync': [], 'npu-sync': [], 'npu-async': []}

    for r_idx in range(4):
        r_meta = {x['mode']: x for x in gate_c_meta[r_idx]['runs']}
        for mode in ('gpu-sync', 'npu-sync', 'npu-async'):
            rep = read(gate_c_dir / f'round-{r_idx}/{mode}.json')
            c_init_ms[mode].append(rep['init_ms'])
            c_peak_rss[mode].append(r_meta[mode]['proc']['peak_rss_bytes'])
            assert len(rep['cases']) == 6
            for row in rep['cases']:
                ci = id_to_idx[row['id']]
                c_wins[mode] += row['audio_windows']
                c_hits[mode] += row['prefetch_hits']
                for m in metrics:
                    c_data[m][mode][ci].append(row[m])
                c_tokens[mode][ci].append(row['token_ids'])
                c_texts[mode][ci].append(row['text'])

    # Determinism & exact equality checks
    assert c_hits['gpu-sync'] == 0
    assert c_hits['npu-sync'] == 0
    assert c_hits['npu-async'] == c_wins['npu-async'] == 48, f'Expected 48/48 hits, got {c_hits["npu-async"]}/{c_wins["npu-async"]}'

    npu_sync_async_exact_calls = 0
    repeat_stable = {}
    for mode in ('gpu-sync', 'npu-sync', 'npu-async'):
        repeat_stable[mode] = all(
            all(seq == c_tokens[mode][ci][0] for seq in c_tokens[mode][ci])
            for ci in range(6)
        )
    for ci in range(6):
        for r_idx in range(4):
            if c_tokens['npu-sync'][ci][r_idx] == c_tokens['npu-async'][ci][r_idx]:
                npu_sync_async_exact_calls += 1
    assert npu_sync_async_exact_calls == 24, f'npu-sync vs npu-async token mismatch! ({npu_sync_async_exact_calls}/24)'

    # Anonymous GPU vs NPU transcript quality comparison (no text published!)
    gpu_vs_npu_exact_cases = 0
    total_ref_chars = 0
    total_edit_chars = 0
    per_case_cer = []
    for ci in range(6):
        g_txt = extract_asr_text(c_texts['gpu-sync'][ci][0])
        n_txt = extract_asr_text(c_texts['npu-async'][ci][0])
        if g_txt == n_txt:
            gpu_vs_npu_exact_cases += 1
        ed = char_edit_distance(g_txt, n_txt)
        total_ref_chars += len(g_txt)
        total_edit_chars += ed
        per_case_cer.append(round(ed / len(g_txt), 4) if g_txt else 0.0)

    gate_c_summary = {
        'rounds': 4,
        'recordings_per_round': 6,
        'formal_calls_per_mode': 24,
        'audio_windows_per_mode': c_wins,
        'prefetch_hits_per_mode': c_hits,
        'repeat_token_deterministic': repeat_stable,
        'npu_sync_vs_npu_async_exact_token_calls': npu_sync_async_exact_calls,
        'gpu_vs_npu_transcript_proxy': {
            'note': 'Comparison of NPU midpoint ASR output against GPU Vulkan ASR output on 6 fixed dev recordings (no human ground-truth labels; proxy only).',
            'exact_text_match_cases': gpu_vs_npu_exact_cases,
            'total_cases': 6,
            'char_diff_rate_vs_gpu_aggregate': round(total_edit_chars / total_ref_chars, 4) if total_ref_chars else 0.0,
            'per_case_char_diff_rate_sorted': sorted(per_case_cer),
        },
        'init_ms_mean': {m: round(statistics.mean(c_init_ms[m]), 2) for m in c_init_ms},
        'bench_peak_rss_mib_max': {m: round(max(c_peak_rss[m]) / (1024**2), 1) for m in c_peak_rss},
        'bridge_startup_s_mean': round(statistics.mean(b['startup_s'] for b in c_bridges), 3),
        'metrics': {m: summarize_paired_metric(c_data[m], m, n_cases=6) for m in metrics},
    }

    # Gate D audit (synthetic 1/2/3/4-window scaling + pure-serial decomposition)
    gate_d_dir = run_dir / 'gate-d-scaling'
    d_bridge = verify_bridge_dir(gate_d_dir / 'bridge')
    d_modes = ('gpu-sync', 'npu-serial', 'npu-sync', 'npu-async') if (gate_d_dir / 'npu-serial.json').exists() else ('gpu-sync', 'npu-sync', 'npu-async')
    d_by_w = {}
    for w in (1, 2, 3, 4):
        d_by_w[f'w{w}'] = {}
        for mode in d_modes:
            rep = read(gate_d_dir / f'{mode}.json')
            rows = [r for r in rep['cases'] if r['group'] == f'w{w}']
            assert len(rows) == 4
            assert all(r['audio_windows'] == w for r in rows)
            if mode == 'npu-async':
                assert all(r['prefetch_hits'] == w for r in rows)
            else:
                assert all(r['prefetch_hits'] == 0 for r in rows)
            d_by_w[f'w{w}'][mode] = {
                'repeats': 4,
                'prompt_eval_mean_ms': round(statistics.mean(r['prompt_eval_wall_ms'] for r in rows), 3),
                'audio_encode_wait_mean_ms': round(statistics.mean(r['audio_encode_wait_ms'] for r in rows), 3),
                'audio_encode_npu_mean_ms': round(statistics.mean(r['audio_encode_npu_ms'] for r in rows), 3),
                'llm_prefill_mean_ms': round(statistics.mean(r['llm_prefill_ms'] for r in rows), 3),
                'overlap_hidden_mean_ms': round(statistics.mean(r['overlap_hidden_ms'] for r in rows), 3),
                'prefetch_hits_total': sum(r['prefetch_hits'] for r in rows),
                'windows_total': sum(r['audio_windows'] for r in rows),
            }
        ns = d_by_w[f'w{w}']['npu-sync']
        na = d_by_w[f'w{w}']['npu-async']
        gs = d_by_w[f'w{w}']['gpu-sync']
        deltas = {
            'npu_async_vs_npu_sync_prompt_ms': round(na['prompt_eval_mean_ms'] - ns['prompt_eval_mean_ms'], 3),
            'npu_async_vs_npu_sync_prompt_pct': round(((na['prompt_eval_mean_ms'] - ns['prompt_eval_mean_ms']) / ns['prompt_eval_mean_ms']) * 100.0, 2),
            'npu_async_vs_gpu_sync_prompt_ms': round(na['prompt_eval_mean_ms'] - gs['prompt_eval_mean_ms'], 3),
            'npu_async_vs_gpu_sync_prompt_pct': round(((na['prompt_eval_mean_ms'] - gs['prompt_eval_mean_ms']) / gs['prompt_eval_mean_ms']) * 100.0, 2),
            'npu_hidden_fraction_of_npu_time': round(na['overlap_hidden_mean_ms'] / na['audio_encode_npu_mean_ms'], 4) if na['audio_encode_npu_mean_ms'] > 0 else 0.0,
        }
        if 'npu-serial' in d_by_w[f'w{w}']:
            nser = d_by_w[f'w{w}']['npu-serial']
            deltas['npu_sync_vs_npu_serial_prompt_ms'] = round(ns['prompt_eval_mean_ms'] - nser['prompt_eval_mean_ms'], 3)
            deltas['npu_async_vs_npu_serial_prompt_ms'] = round(na['prompt_eval_mean_ms'] - nser['prompt_eval_mean_ms'], 3)
            deltas['npu_async_vs_npu_serial_prompt_pct'] = round(((na['prompt_eval_mean_ms'] - nser['prompt_eval_mean_ms']) / nser['prompt_eval_mean_ms']) * 100.0, 2)
        d_by_w[f'w{w}']['deltas'] = deltas

    # Gate E audit (live llama-server HTTP /v1/audio/transcriptions)
    gate_e_dir = run_dir / 'gate-e-server'
    e_bridge = verify_bridge_dir(gate_e_dir / 'bridge')
    e_raw = {m: read(gate_e_dir / f'{m}/server-results.json') for m in ('gpu-sync', 'npu-sync', 'npu-async')}
    e_metrics = {
        'http_wall_ms': {m: [[] for _ in range(6)] for m in e_raw},
        'prompt_ms': {m: [[] for _ in range(6)] for m in e_raw},
        'audio_encode_ms': {m: [[] for _ in range(6)] for m in e_raw},
        'text_prefill_wall_ms': {m: [[] for _ in range(6)] for m in e_raw},
        'predicted_ms': {m: [[] for _ in range(6)] for m in e_raw},
    }
    e_texts = {m: [[] for _ in range(6)] for m in e_raw}
    for m, rep in e_raw.items():
        assert len(rep['calls']) == 12
        for c in rep['calls']:
            ci = c['case_index']
            t = c['timings']
            e_metrics['http_wall_ms'][m][ci].append(c['http_wall_ms'])
            e_metrics['prompt_ms'][m][ci].append(t.get('prompt_ms', 0.0))
            e_metrics['audio_encode_ms'][m][ci].append(t.get('audio_encode_ms', 0.0))
            e_metrics['text_prefill_wall_ms'][m][ci].append(t.get('text_prefill_wall_ms', 0.0))
            e_metrics['predicted_ms'][m][ci].append(t.get('predicted_ms', 0.0))
            e_texts[m][ci].append(c['text'])

    e_npu_exact = sum(
        e_texts['npu-sync'][ci][r] == e_texts['npu-async'][ci][r]
        for ci in range(6) for r in range(2)
    )
    assert e_npu_exact == 12, f'llama-server npu-sync vs npu-async mismatch ({e_npu_exact}/12)'
    # Warmup (2 windows) + 12 calls * 2 windows = 26 audio windows processed by llama-server
    assert e_raw['npu-sync']['server_log_npu_prefetch_hits_total'] == 0
    assert e_raw['npu-sync']['server_log_npu_chunks_total'] >= 24
    assert e_raw['npu-async']['server_log_npu_prefetch_hits_total'] == e_raw['npu-async']['server_log_npu_chunks_total']
    assert e_raw['npu-async']['server_log_npu_chunks_total'] >= 24
    assert e_bridge['worker_calls_total'] >= 32 + 48, f'Gate E bridge worker_calls_total too low: {e_bridge["worker_calls_total"]}'

    gate_e_summary = {
        'rounds': 2,
        'formal_calls_per_mode': 12,
        'startup_s': {m: e_raw[m]['startup_s'] for m in e_raw},
        'peak_rss_mib': {m: round(e_raw[m]['peak_rss_bytes'] / (1024**2), 1) for m in e_raw},
        'npu_sync_vs_npu_async_exact_text_calls': e_npu_exact,
        'server_log_npu_chunks_total': {
            'npu-sync': e_raw['npu-sync']['server_log_npu_chunks_total'],
            'npu-async': e_raw['npu-async']['server_log_npu_chunks_total'],
        },
        'server_log_npu_prefetch_hits_total': {
            'npu-sync': e_raw['npu-sync']['server_log_npu_prefetch_hits_total'],
            'npu-async': e_raw['npu-async']['server_log_npu_prefetch_hits_total'],
        },
        'bridge': e_bridge,
        'metrics': {k: summarize_paired_metric(v, k, n_cases=6) for k, v in e_metrics.items()},
    }

    summary = {
        'schema_version': 1,
        'experiment': 'encoder-async-prefetch',
        'run_id': meta['run_id'],
        'audited': True,
        'epistemic_scope': {
            'dataset': '6 fixed development recordings (11.01-14.91s, 12 windows) + synthetic 1/2/3/4 x 800f scaling waveforms',
            'caveats': [
                'Development recordings are not an independent held-out test set and have no human ground-truth transcripts.',
                'GPU vs NPU transcript comparison is a backend-agreement proxy, not final human-labeled WER/CER acceptance.',
                'Synthetic scaling sweep uses synthetic waveforms with max_tokens=1 and measures prompt-eval overlap scaling only.',
                'Baseline deployment (configs/baseline-gpu.json and engines/llama.cpp/build/) remains untouched.',
            ],
        },
        'gate_a_build': {
            'out_of_tree_dir': 'results/build-mtmd-npu',
            'baseline_preserved': True,
            'libmtmd_sha256': meta['libmtmd_sha256'],
            'llama_server_sha256': meta['server_bin_sha256'],
            'mtmd_async_bench_sha256': meta['bench_bin_sha256'],
        },
        'gate_b_parity': {
            'all_exact_frozen_midpoint': gate_b['all_exact_frozen_midpoint'],
            'all_exact_sync_vs_async': gate_b['all_exact_sync_vs_async'],
            'total_windows': gate_b['total_windows'],
            'total_async_hits': gate_b['total_async_hits'],
            'bridge': b_bridge,
        },
        'gate_c_mtmd_helper': gate_c_summary,
        'gate_d_synthetic_scaling': {
            'bridge': d_bridge,
            'by_windows': d_by_w,
        },
        'gate_e_llama_server': gate_e_summary,
        'xrt_verified_sessions': 1 + 4 + 1 + 1,
        'all_xrt_teardowns_clean': True,
    }

    # Privacy leakage scan on serialized public summary
    serialized = json.dumps(summary, ensure_ascii=False)
    for tok in forbidden_tokens:
        if tok and len(tok) >= 4 and tok in serialized:
            raise AssertionError(f'Privacy check failed: forbidden identifier leaked into summary!')
    for ci in range(6):
        txt = extract_asr_text(c_texts['gpu-sync'][ci][0])
        if len(txt) >= 8 and txt[:8] in serialized:
            raise AssertionError('Privacy check failed: transcript snippet leaked into summary!')

    durable(run_dir / 'audit-summary.json', summary)
    if publish_path is not None:
        publish_path.parent.mkdir(parents=True, exist_ok=True)
        durable(publish_path, summary)
    print(f'[AUDIT PASS] Zero privacy leaks; all Gates A-E verified! Published: {publish_path}', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--publish', type=Path, default=ROOT / 'experiments/encoder-async-prefetch/summary.json')
    args = p.parse_args()
    audit(args.run_dir, args.publish)


if __name__ == '__main__':
    main()
