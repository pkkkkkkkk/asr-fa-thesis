#!/usr/bin/env python3
"""Zero-inference offline auditor and statistical attribution script for concurrency experiments.

Verifies per-block SHA-256 digests, /props, DRY/repeat-guard, device logs, exact XRT
cumulative and post-ready delta counts, timestamp monotonicity & recomputation, and
exports privacy-scanned aggregate summaries.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import statistics as stats
import sys
import unicodedata

from audit_encoder_lite12_preempt import parse_worker_xrt
from audit_mtmd_async_prefetch import EXPECTED_XRT, verify_bridge_dir
from project_config import ROOT
from run_concurrency_attribution import DATA, MANIFEST_SHA, SAMPLE_SEED
from run_encoder_real_profile import durable, sha
from run_pipeline import DRY_SETTINGS
from run_placement_ab import percentile

sys.path.insert(0, str(ROOT / 'pipeline'))
from phase2_pipeline import extract_transcript, llama_fa_text


REQUIRED_PHASE_KEYS = (
    'req_start_ns', 'recv_done_ns', 'norm_start_ns', 'norm_end_ns',
    'asr_submit_ns', 'asr_start_ns', 'asr_end_ns', 'asr_join_ns',
    'fa_enc_submit_ns', 'fa_enc_acquired_ns', 'fa_enc_release_ns', 'fa_enc_done_ns',
    'fa_dec_submit_ns', 'fa_dec_acquired_ns', 'fa_dec_release_ns', 'fa_dec_done_ns',
    'resp_ready_ns',
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def norm_text(text):
    return ''.join(
        c for c in unicodedata.normalize('NFKC', text).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith('P')
    )


def char_distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def describe_metric(values):
    vals = sorted(float(v) for v in values)
    assert vals and all(math.isfinite(v) for v in vals), f'Invalid metric values: {values[:5]}'
    return {
        'n': len(vals),
        'mean': round(stats.mean(vals), 4),
        'p50': round(percentile(vals, 0.50), 4),
        'p95': round(percentile(vals, 0.95), 4),
        'p99_supplementary': round(percentile(vals, 0.99), 4),
        'min': round(vals[0], 4),
        'max': round(vals[-1], 4),
    }


def verify_phase_timestamps(ts, timing, serial_overlap):
    """Verify full CLOCK_MONOTONIC ordering and no double counting in Pipeline phase_ts_ns."""
    for key in REQUIRED_PHASE_KEYS:
        assert key in ts, f'Missing phase timestamp {key}'
        assert isinstance(ts[key], int) and ts[key] > 0, f'Invalid timestamp {key}={ts[key]!r}'

    assert ts['req_start_ns'] <= ts['recv_done_ns'] <= ts['norm_start_ns'] <= ts['norm_end_ns']
    assert ts['norm_end_ns'] <= ts['asr_submit_ns'] <= ts['asr_start_ns'] <= ts['asr_end_ns'] <= ts['asr_join_ns']
    assert ts['norm_end_ns'] <= ts['fa_enc_submit_ns'] <= ts['fa_enc_acquired_ns'] <= ts['fa_enc_release_ns'] <= ts['fa_enc_done_ns']
    assert ts['fa_enc_done_ns'] <= ts['fa_dec_submit_ns'] <= ts['fa_dec_acquired_ns'] <= ts['fa_dec_release_ns'] <= ts['fa_dec_done_ns'] <= ts['resp_ready_ns']
    assert ts['asr_join_ns'] <= ts['fa_dec_submit_ns']

    if serial_overlap:
        assert ts['asr_end_ns'] <= ts['asr_join_ns'] <= ts['fa_enc_submit_ns'], (
            'R1-serial violated zero-overlap ordering'
        )
    else:
        assert ts['asr_submit_ns'] <= ts['fa_enc_submit_ns']
        assert ts['fa_enc_done_ns'] <= ts['asr_join_ns']

    # Recompute derived durations (ms) from monotonic_ns
    asr_branch_ms = (ts['asr_end_ns'] - ts['asr_start_ns']) / 1e6
    fa_enc_wall_ms = (ts['fa_enc_done_ns'] - ts['fa_enc_submit_ns']) / 1e6
    fa_enc_lock_wait_ms = (ts['fa_enc_acquired_ns'] - ts['fa_enc_submit_ns']) / 1e6
    fa_enc_lock_hold_ms = (ts['fa_enc_release_ns'] - ts['fa_enc_acquired_ns']) / 1e6
    fa_dec_wall_ms = (ts['fa_dec_done_ns'] - ts['fa_dec_submit_ns']) / 1e6
    fa_dec_lock_wait_ms = (ts['fa_dec_acquired_ns'] - ts['fa_dec_submit_ns']) / 1e6
    fa_dec_lock_hold_ms = (ts['fa_dec_release_ns'] - ts['fa_dec_acquired_ns']) / 1e6
    pipeline_total_ms = (ts['fa_dec_done_ns'] - ts['norm_start_ns']) / 1e6
    pipeline_full_ms = (ts['resp_ready_ns'] - ts['req_start_ns']) / 1e6
    recv_parse_ms = (ts['recv_done_ns'] - ts['req_start_ns']) / 1e6
    normalize_ms = (ts['norm_end_ns'] - ts['norm_start_ns']) / 1e6
    post_dec_resp_ms = (ts['resp_ready_ns'] - ts['fa_dec_done_ns']) / 1e6

    true_overlap_ms = max(0, min(ts['asr_end_ns'], ts['fa_enc_done_ns']) - max(ts['asr_start_ns'], ts['fa_enc_submit_ns'])) / 1e6
    if serial_overlap:
        assert true_overlap_ms == 0.0, f'Expected 0 overlap in R1-serial, got {true_overlap_ms}'

    # Verify reported timing consistency and no double counting of mel + encode_only
    fa_mel_ms = float(timing['fa_mel_ms'])
    fa_encode_only_ms = float(timing['fa_encode_only_ms'])
    fa_enc_compute_ms = float(timing['fa_encode_compute_s']) * 1000.0
    fa_dec_compute_ms = float(timing['fa_decode_compute_s']) * 1000.0
    assert abs((fa_mel_ms + fa_encode_only_ms) - fa_enc_compute_ms) <= 0.02, (
        f'fa_mel_ms + fa_encode_only_ms != fa_encode_compute_s*1000: '
        f'{fa_mel_ms}+{fa_encode_only_ms} vs {fa_enc_compute_ms}'
    )
    assert abs(float(timing['fa_encode_lock_wait_s']) * 1000.0 - fa_enc_lock_wait_ms) <= 0.02
    assert abs(float(timing['fa_decode_lock_wait_s']) * 1000.0 - fa_dec_lock_wait_ms) <= 0.02
    assert abs(float(timing['asr_s']) * 1000.0 - asr_branch_ms) <= 2.0
    assert abs(float(timing['fa_encode_s']) * 1000.0 - fa_enc_wall_ms) <= 2.0
    assert abs(float(timing['fa_decode_s']) * 1000.0 - fa_dec_wall_ms) <= 2.0
    assert abs(float(timing['total_s']) * 1000.0 - pipeline_total_ms) <= 2.0

    return {
        'pipeline_total_ms': pipeline_total_ms,
        'pipeline_full_ms': pipeline_full_ms,
        'recv_parse_ms': recv_parse_ms,
        'normalize_ms': normalize_ms,
        'asr_branch_ms': asr_branch_ms,
        'true_overlap_ms': true_overlap_ms,
        'asr_wait_after_fa_enc_ms': max(0, ts['asr_join_ns'] - ts['fa_enc_done_ns']) / 1e6,
        'fa_enc_wait_after_asr_ms': max(0, ts['fa_enc_done_ns'] - ts['asr_end_ns']) / 1e6,
        'fa_enc_wall_ms': fa_enc_wall_ms,
        'fa_enc_lock_wait_ms': fa_enc_lock_wait_ms,
        'fa_enc_lock_hold_ms': fa_enc_lock_hold_ms,
        'fa_enc_compute_ms': fa_enc_compute_ms,
        'fa_mel_ms': fa_mel_ms,
        'fa_encode_only_ms': fa_encode_only_ms,
        'fa_enc_lock_internal_overhead_ms': fa_enc_lock_hold_ms - fa_enc_compute_ms,
        'fa_dec_wall_ms': fa_dec_wall_ms,
        'fa_dec_lock_wait_ms': fa_dec_lock_wait_ms,
        'fa_dec_lock_hold_ms': fa_dec_lock_hold_ms,
        'fa_dec_compute_ms': fa_dec_compute_ms,
        'fa_dec_lock_internal_overhead_ms': fa_dec_lock_hold_ms - fa_dec_compute_ms,
        'post_dec_resp_ms': post_dec_resp_ms,
    }


def check_asr_and_pipeline_logs(block_dir, block_spec, all_expected_windows):
    asr_log = (block_dir / 'asr.log').read_text(encoding='utf-8', errors='replace')
    pipe_log = (block_dir / 'pipeline.log').read_text(encoding='utf-8', errors='replace')

    if block_spec['encoder'] == 'cpu-asr':
        assert 'CLIP using CPU backend' in asr_log and 'CLIP using Vulkan0 backend' not in asr_log
        assert 'offloaded 0/29 layers to GPU' in asr_log
        assert not re.search(r'offloaded [1-9]\d*/\d+ layers to GPU', asr_log)
    else:
        assert 'offloaded 29/29 layers to GPU' in asr_log, 'ASR missing 29/29 GPU layer offload'
    assert 'disabling NPU audio bridge' not in asr_log, 'NPU bridge was disabled during run'
    assert 'NPU bridge error' not in asr_log, 'NPU bridge error logged'

    expected_tokens = [13 * (w // 100) for w in all_expected_windows]
    observed_tokens = [int(m) for m in re.findall(r'audio batch 1/1, n_tokens_batch = (\d+)', asr_log)]
    if block_spec['concurrency'] == 1:
        assert observed_tokens == expected_tokens, (
            f'Sequential audio token batch mismatch: {len(observed_tokens)} vs {len(expected_tokens)}'
        )
    else:
        assert Counter(observed_tokens) == Counter(expected_tokens), (
            f'Concurrent audio token batch multiset mismatch: {Counter(observed_tokens)} vs {Counter(expected_tokens)}'
        )

    hits = [int(v) for v in re.findall(r'prefetch_hit=(\d+)', asr_log)]
    if block_spec['encoder'] in ('gpu', 'cpu-asr'):
        assert 'NPU audio bridge ready' not in asr_log
        if block_spec['encoder'] == 'gpu':
            assert 'CLIP using Vulkan0 backend' in asr_log
        assert not hits
    else:
        assert 'NPU audio bridge ready' in asr_log
        assert 'async_prefetch=off' in asr_log
        assert len(hits) == len(all_expected_windows), (
            f'NPU window log count mismatch: {len(hits)} vs {len(all_expected_windows)}'
        )
        assert all(h == 0 for h in hits), f'Unexpected non-zero prefetch_hit under npu-sync: {set(hits)}'

    assert 'NPU audio bridge ready' not in pipe_log, 'FA pipeline log unexpectedly loaded NPU bridge'
    fa_mode = block_spec['fa_mode']
    if fa_mode in ('both', 'gpu_decoder'):
        assert 'offloaded 29/29 layers to GPU' in pipe_log, f'FA ({fa_mode}) missing 29/29 GPU decoder offload'
    if fa_mode in ('both', 'gpu_encoder'):
        assert 'CLIP using Vulkan0 backend' in pipe_log, f'FA ({fa_mode}) missing Vulkan0 encoder log'
    elif fa_mode in ('gpu_decoder', 'cpu'):
        assert 'CLIP using CPU backend' in pipe_log, f'FA ({fa_mode}) missing CPU encoder log'
        assert 'CLIP using Vulkan0 backend' not in pipe_log, f'FA ({fa_mode}) unexpectedly used Vulkan0 encoder'

    return {
        'asr_audio_windows_logged': len(observed_tokens),
        'asr_prefetch_hits_total': sum(hits),
        'fa_mode_log_verified': fa_mode,
    }


def verify_npu_bridge_xrt(bridge_dir, all_expected_windows, startup_warmups_per_shape=1, *, variant='midpoint'):
    """Verify both cumulative (n_s + warmup)*EXPECTED_XRT[s] and post-ready delta n_s*EXPECTED_XRT[s]."""
    from midpoint_npu_bridge import POOLED_XRT
    expected = POOLED_XRT if variant == 'pooled' else EXPECTED_XRT
    info = verify_bridge_dir(bridge_dir, variant=variant)
    ready_snap = read_json(bridge_dir / 'ready-snapshot.json')
    manifest_after = read_json(bridge_dir / 'manifest.json')
    assert ready_snap['protocol_version'] == 2
    assert manifest_after['status'] == 'stopped'

    counts = Counter(str(w) for w in all_expected_windows)
    expected_cum = {k: (counts[k] + startup_warmups_per_shape) * v for k, v in expected.items()}
    expected_delta = {k: counts[k] * v for k, v in expected.items()}
    assert info['xrt_cmds_by_shape'] == expected_cum, (
        f'Cumulative XRT mismatch: {info["xrt_cmds_by_shape"]} vs {expected_cum}'
    )
    assert info['worker_calls_total'] == len(all_expected_windows) + 8 * startup_warmups_per_shape

    ready_txt = bridge_dir / 'ready.txt'
    bs_txt = bridge_dir / 'before-shutdown.txt'
    delta_by_shape = {}
    for shape_key, worker_info in ready_snap['workers'].items():
        pid = worker_info['pid']
        ready_cmds = parse_worker_xrt(ready_txt, pid)
        bs_cmds = parse_worker_xrt(bs_txt, pid)
        assert ready_cmds == startup_warmups_per_shape * expected[shape_key]
        delta_by_shape[shape_key] = bs_cmds - ready_cmds
    assert delta_by_shape == expected_delta, (
        f'Post-ready delta XRT mismatch: {delta_by_shape} vs {expected_delta}'
    )

    for w in ready_snap['workers'].values():
        assert not Path(w['sock']).exists(), f'Leftover bridge socket: {w["sock"]}'
        assert not (Path('/dev/shm') / w['shm_v2']).exists(), f'Leftover SHM: {w["shm_v2"]}'

    return {
        **info,
        'xrt_delta_by_shape': delta_by_shape,
        'xrt_delta_total': sum(delta_by_shape.values()),
        'ipc_clean': True,
    }


def analyze_fa_lock_timeline(formal_calls, inversion_grace_ns=1_000_000):
    """Decompose each formal R1 request's FA /decode lock wait into in-flight vs queued ahead.

    Returns (per_req_by_id, block_summary).
    Priority inversion is flagged when an /encode acquires the lock >= inversion_grace_ns
    after a /decode was submitted (filtering sub-millisecond thread-entry jitter while also
    recording exact h_acq >= sub overlap).
    """
    intervals = []
    for c in formal_calls:
        ts = c['response']['phase_ts_ns']
        rid = c['request_id']
        intervals.append((ts['fa_enc_acquired_ns'], ts['fa_enc_release_ns'], 'enc', rid))
        intervals.append((ts['fa_dec_acquired_ns'], ts['fa_dec_release_ns'], 'dec', rid))
    intervals.sort()

    per_req = {}
    inv_count = 0
    exact_inv_count = 0
    fa_exceeds_asr_count = 0
    for c in formal_calls:
        ts = c['response']['phase_ts_ns']
        rid = c['request_id']
        sub = ts['fa_dec_submit_ns']
        acq = ts['fa_dec_acquired_ns']
        if_enc = if_dec = q_enc = q_enc_exact = q_dec = 0.0
        had_inv = False
        had_exact_inv = False
        for h_acq, h_rel, kind, h_rid in intervals:
            if h_rid == rid and kind == 'dec':
                continue
            ov_s = max(sub, h_acq)
            ov_e = min(acq, h_rel)
            if ov_e <= ov_s:
                continue
            dur_ms = (ov_e - ov_s) / 1e6
            if h_acq < sub:
                if kind == 'enc':
                    if_enc += dur_ms
                else:
                    if_dec += dur_ms
            else:
                if kind == 'enc':
                    q_enc_exact += dur_ms
                    had_exact_inv = True
                    if h_acq >= sub + inversion_grace_ns:
                        q_enc += dur_ms
                        had_inv = True
                else:
                    q_dec += dur_ms
        if had_inv:
            inv_count += 1
        if had_exact_inv:
            exact_inv_count += 1
        fa_extra = max(0, ts['fa_enc_done_ns'] - ts['asr_end_ns']) / 1e6
        if fa_extra > 0:
            fa_exceeds_asr_count += 1
        per_req[rid] = {
            'fa_dec_wait_inflight_enc_ms': if_enc,
            'fa_dec_wait_inflight_dec_ms': if_dec,
            'fa_dec_wait_queued_enc_ahead_ms': q_enc,
            'fa_dec_wait_queued_enc_ahead_exact_ms': q_enc_exact,
            'fa_dec_wait_queued_dec_ahead_ms': q_dec,
            'fa_priority_inversion': 1.0 if had_inv else 0.0,
            'fa_exceeds_asr': 1.0 if fa_extra > 0 else 0.0,
        }

    n = len(formal_calls)
    summary = {
        'formal_requests': n,
        'priority_inversion_requests': inv_count,
        'priority_inversion_exact_requests': exact_inv_count,
        'fa_exceeds_asr_requests': fa_exceeds_asr_count,
        'inflight_enc_mean_ms': round(stats.mean(v['fa_dec_wait_inflight_enc_ms'] for v in per_req.values()), 4) if n else 0.0,
        'inflight_dec_mean_ms': round(stats.mean(v['fa_dec_wait_inflight_dec_ms'] for v in per_req.values()), 4) if n else 0.0,
        'queued_enc_ahead_mean_ms': round(stats.mean(v['fa_dec_wait_queued_enc_ahead_ms'] for v in per_req.values()), 4) if n else 0.0,
        'queued_enc_ahead_exact_mean_ms': round(stats.mean(v['fa_dec_wait_queued_enc_ahead_exact_ms'] for v in per_req.values()), 4) if n else 0.0,
        'queued_dec_ahead_mean_ms': round(stats.mean(v['fa_dec_wait_queued_dec_ahead_ms'] for v in per_req.values()), 4) if n else 0.0,
    }
    return per_req, summary


def audit_block(block_dir, block_spec, setup_info, *, verify_assets=True, data_dir=DATA, ref_texts=None):
    block_dir = Path(block_dir)
    if verify_assets:
        for path_str, expected_digest in setup_info.get('sha256', {}).items():
            p = Path(path_str)
            assert p.is_file(), f'Missing audited asset: {p}'
            assert sha(p) == expected_digest, f'Asset SHA-256 mismatch for {p}'

    start = read_json(block_dir / 'start.json')
    finish = read_json(block_dir / 'finish.json')
    gpu_busy_file = read_json(block_dir / 'gpu_busy_steady.json')

    plan = start['plan']
    assert plan['encoder'] == block_spec['encoder']
    assert plan['fa_mode'] == block_spec['fa_mode']
    assert bool(plan.get('fa_serial', False)) == bool(block_spec['fa_serial'])
    expected_lock_policy = block_spec.get('fa_lock_policy', 'plain')
    assert plan.get('fa_lock_policy', 'plain') == expected_lock_policy, (
        f'Lock policy mismatch: {plan.get("fa_lock_policy")!r} vs {expected_lock_policy!r}'
    )
    assert int(plan.get('slots', 1)) == int(block_spec['slots'])
    assert bool(plan.get('repeat_guard', False)) == bool(setup_info['repeat_guard'])
    assert bool(plan.get('asr_dry', False)) == bool(setup_info['asr_dry'])

    expected_slot_ctx = setup_info['config']['runtime']['context_per_slot']
    assert plan.get('props_verified') == {
        'total_slots': int(block_spec['slots']),
        'slot_n_ctx': expected_slot_ctx,
    }, f'Invalid /props verification: {plan.get("props_verified")}'
    if setup_info['asr_dry']:
        assert plan.get('dry_verified') == DRY_SETTINGS, f'DRY settings mismatch: {plan.get("dry_verified")}'

    is_npu = block_spec['encoder'] == 'npu-sync'
    devices = start['devices']
    assert len(devices) == 2
    assert devices[0]['manifest'] is is_npu
    assert devices[1]['manifest'] is False
    assert devices[1]['fa_compute_mode'] == block_spec['fa_mode']

    assert finish['status'] == 'completed'
    assert finish['exit_codes'] == [0, 0], f'Non-zero exit codes: {finish["exit_codes"]}'
    assert finish['failed_requests'] == 0 and finish['timeout_requests'] == 0
    assert finish['resources'].get('stop_reason') is None
    assert finish['resources']['min_available_gib'] >= 8.0

    raw_lines = [line for line in (block_dir / 'requests.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    calls = [json.loads(line) for line in raw_lines]

    warm_meta = setup_info['warmup_files']
    sample_meta = {s['sample_id']: s for s in setup_info['selected_samples']}
    warm_calls = [c for c in calls if c.get('is_warmup')]
    formal_calls = [c for c in calls if not c.get('is_warmup')]
    assert len(warm_calls) == len(warm_meta), f'Warmup count mismatch: {len(warm_calls)} vs {len(warm_meta)}'
    assert [c['warmup_name'] for c in warm_calls] == [w['name'] for w in warm_meta]
    assert len(formal_calls) == len(block_spec['sample_ids']), (
        f'Formal request count mismatch: {len(formal_calls)} vs {len(block_spec["sample_ids"])}'
    )
    assert Counter(c['sample_id'] for c in formal_calls) == Counter(block_spec['sample_ids'])
    if block_spec['concurrency'] == 1:
        assert [c['sample_id'] for c in formal_calls] == block_spec['sample_ids'], (
            'C=1 formal request order does not match planned sample_ids'
        )
    assert len({c['request_id'] for c in calls}) == len(calls), 'Duplicate request_id detected'

    # Recompute steady-state gpu_busy summary from raw series
    raw_gpu_samples = gpu_busy_file.get('samples', [])
    if raw_gpu_samples:
        prev_ns = -1
        vals = []
        for ts_ns, busy in raw_gpu_samples:
            assert isinstance(ts_ns, int) and ts_ns >= prev_ns
            assert isinstance(busy, int) and 0 <= busy <= 100
            prev_ns = ts_ns
            vals.append(busy)
        gb = finish['resources']['gpu_busy_percent']
        assert gb['samples'] == len(vals)
        assert gb['peak'] == max(vals)
        assert abs(gb['mean'] - round(stats.mean(vals), 3)) <= 0.002

    is_r0 = block_spec['path_mode'] == 'R0'
    repeat_guard = bool(setup_info['repeat_guard'])
    all_expected_windows = []
    parsed_formal = []

    for c, w_info in zip(warm_calls, warm_meta):
        assert c['windows'] == w_info['windows']
        all_expected_windows.extend(w_info['windows'])

    # In C=1, formal_calls are in exact sample_ids order; in C>1, match by sample_id
    for c in formal_calls:
        s_info = sample_meta[c['sample_id']]
        assert c['windows'] == s_info['windows']
        all_expected_windows.extend(s_info['windows'])

    # Recompute batch_wall_s and throughput from monotonic client timestamps
    first_send_ns = min(c['client_send_ns'] for c in formal_calls)
    last_recv_ns = max(c['client_recv_ns'] for c in formal_calls)
    batch_wall_s = (last_recv_ns - first_send_ns) / 1e9
    assert batch_wall_s > 0
    assert abs(batch_wall_s - finish['batch_wall_s']) <= 1e-4
    assert abs((len(formal_calls) / batch_wall_s) - finish['throughput_req_per_s']) <= 1e-3

    # Per-request validation (warmups + formal)
    for c in calls:
        assert c['client_prep_start_ns'] <= c['client_send_ns'] < c['client_recv_ns']
        recomp_wall = (c['client_recv_ns'] - c['client_send_ns']) / 1e6
        recomp_full = (c['client_recv_ns'] - c['client_prep_start_ns']) / 1e6
        assert abs(recomp_wall - c['client_wall_ms']) <= 1e-3
        assert abs(recomp_full - c['client_full_wall_ms']) <= 1e-3

        res = c['response']
        prof = res['timings'] if is_r0 else res['asr_profile']
        assert ('asr_repeat_period' in prof) == repeat_guard
        assert 0 <= prof.get('asr_repeat_period', 0) <= 16
        assert prof['audio_encode_ms'] > 0
        assert prof['cache_n'] == 0, f'Unexpected non-zero cache_n={prof["cache_n"]}'
        expected_prompt_n = 15 + sum(13 * (w // 100) for w in c['windows'])
        assert prof['prompt_n'] == expected_prompt_n, (
            f'prompt_n mismatch: {prof["prompt_n"]} vs {expected_prompt_n}'
        )
        assert prof['predicted_n'] > 0

        derived_pipe = None
        valid_boundaries = None
        words = None
        if is_r0:
            transcript = extract_transcript(res['text'])
            assert transcript
        else:
            assert res['success'] is True
            assert res['request_id'] == c['request_id']
            transcript = res['text']
            words = res['words']
            assert transcript and words
            assert [w['word'] for w in words] == llama_fa_text(transcript).split()
            fa_meta = res.get('fa_meta', {})
            assert isinstance(fa_meta.get('session_id'), str) and fa_meta['session_id']
            assert isinstance(fa_meta.get('generation'), int) and fa_meta['generation'] >= 1
            assert bool(fa_meta.get('serial_overlap')) == bool(block_spec['fa_serial'])
            assert fa_meta.get('lock_policy', 'plain') == expected_lock_policy, (
                f'Response fa_meta lock_policy mismatch: {fa_meta.get("lock_policy")!r} vs {expected_lock_policy!r}'
            )
            derived_pipe = verify_phase_timestamps(res['phase_ts_ns'], res['timing'], block_spec['fa_serial'])
            if not c.get('is_warmup'):
                dur = sample_meta[c['sample_id']]['duration_s']
                edges = [w[k] for w in words for k in ('start', 'end')]
                valid_boundaries = (edges == sorted(edges) and 0 <= edges[0] <= edges[-1] <= dur + 0.001)

        if not c.get('is_warmup'):
            s_info = sample_meta[c['sample_id']]
            hyp = norm_text(transcript)
            ref_raw = ref_texts.get(c['sample_id']) if ref_texts else None
            ref = norm_text(ref_raw) if ref_raw is not None else None
            edits = char_distance(ref, hyp) if ref is not None else None
            times = {
                'client_wall_ms': recomp_wall,
                'client_full_wall_ms': recomp_full,
                'input_prepare_ms': float(prof.get('input_prepare_ms', 0.0)),
                'audio_preprocess_ms': float(prof['audio_preprocess_ms']),
                'queue_ms': float(prof['queue_ms']),
                'audio_encode_ms': float(prof['audio_encode_ms']),
                'text_prefill_wall_ms': float(prof['text_prefill_wall_ms']),
                'prompt_ms': float(prof['prompt_ms']),
                'predicted_ms': float(prof['predicted_ms']),
                'predicted_n': int(prof['predicted_n']),
                'ms_per_token': float(prof['predicted_ms']) / int(prof['predicted_n']),
            }
            if derived_pipe is not None:
                times.update(derived_pipe)
            parsed_formal.append({
                'sample_id': c['sample_id'],
                'speaker_id': s_info['speaker_id'],
                'duration_s': s_info['duration_s'],
                'duration_bin': s_info['duration_bin'],
                'windows': list(c['windows']),
                'n_windows': len(c['windows']),
                'round': block_spec['round'],
                'request_id': c['request_id'],
                'text': transcript,
                'hyp': hyp,
                'ref_chars': len(ref) if ref is not None else None,
                'edits': edits,
                'repeat_stop': prof.get('asr_repeat_period', 0) > 0,
                'capped': int(prof['predicted_n']) >= 256,
                'words': words,
                'valid_boundaries': valid_boundaries,
                'times': times,
            })

    fa_lock_timeline = None
    if not is_r0:
        per_req_lock, fa_lock_timeline = analyze_fa_lock_timeline(formal_calls)
        for rec in parsed_formal:
            rec['times'].update(per_req_lock[rec['request_id']])

    log_info = check_asr_and_pipeline_logs(block_dir, block_spec, all_expected_windows)
    bridge_info = None
    if is_npu:
        variant = block_spec.get('npu_variant', 'midpoint')
        assert plan.get('npu_variant', 'midpoint') == variant
        if variant == 'pooled':
            assert plan['pooled_kv_sha256'] == 'd52041412b182d293df94c1ed3c11082e586f2dd27fee2931eb1a22deeff5ce5'
            assert '--no-kv-unified' in plan['asr_command'] and '--no-cache-prompt' in plan['asr_command']
            clears = re.findall(r'\[asr-kv\] cleared stream (\d+) through (\d+) rows', (block_dir/'asr.log').read_text(errors='replace'))
            assert len(calls) - plan['slots'] <= len(clears) < len(calls), (len(calls), len(clears))
            assert all(int(s) < plan['slots'] and 0 < int(n) <= expected_slot_ctx for s,n in clears)
            log_info['kv_clears_by_stream'] = dict(Counter(s for s,n in clears))
        bridge_info = verify_npu_bridge_xrt(block_dir / 'bridge', all_expected_windows, variant=variant)

    evidence = {
        'block_id': block_spec['block_id'],
        'stage': block_spec['stage'],
        'round': block_spec['round'],
        'encoder': block_spec['encoder'],
        'path_mode': block_spec['path_mode'],
        'fa_mode': block_spec['fa_mode'],
        'fa_serial': block_spec['fa_serial'],
        'fa_lock_policy': expected_lock_policy,
        'concurrency': block_spec['concurrency'],
        'slots': block_spec['slots'],
        'ready_s': start['ready_s'],
        'batch_wall_s': finish['batch_wall_s'],
        'throughput_req_per_s': finish['throughput_req_per_s'],
        'output_tokens_total': finish['output_tokens_total'],
        'output_tokens_per_s': finish['output_tokens_per_s'],
        'failed_requests': finish['failed_requests'],
        'timeout_requests': finish['timeout_requests'],
        'exit_codes': finish['exit_codes'],
        'resources': finish['resources'],
        'fa_lock_timeline': fa_lock_timeline,
        'logs': log_info,
        'bridge': bridge_info,
        'windows_with_warmup': len(all_expected_windows),
    }
    return parsed_formal, evidence


def load_reference_texts(data_dir=DATA):
    manifest_path = Path(data_dir) / 'manifest.jsonl'
    if not manifest_path.is_file():
        return {}
    rows = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return {r['sample_id']: r['reference_text'] for r in rows}


def bootstrap_ci(paired_items, value_fn, *, seed=SAMPLE_SEED, resamples=10000):
    """Compute both speaker-cluster and recording-paired bootstrap 95% CIs."""
    if not paired_items:
        return None
    rng = random.Random(seed)
    # 1) Speaker-cluster bootstrap
    by_sp = defaultdict(list)
    for item in paired_items:
        by_sp[item['speaker_id']].append(value_fn(item))
    sp_groups = [by_sp[sp] for sp in sorted(by_sp)]
    sp_means = []
    for _ in range(resamples):
        picked = rng.choices(sp_groups, k=len(sp_groups))
        flat = [v for g in picked for v in g]
        sp_means.append(stats.mean(flat))
    sp_means.sort()

    # 2) Recording-paired bootstrap (group by sample_id so both rounds move together)
    by_rec = defaultdict(list)
    for item in paired_items:
        by_rec[item['sample_id']].append(value_fn(item))
    rec_groups = [by_rec[sid] for sid in sorted(by_rec)]
    rec_means = []
    for _ in range(resamples):
        picked = rng.choices(rec_groups, k=len(rec_groups))
        flat = [v for g in picked for v in g]
        rec_means.append(stats.mean(flat))
    rec_means.sort()

    raw_vals = [value_fn(item) for item in paired_items]
    return {
        'estimate_mean': round(stats.mean(raw_vals), 4),
        'n_pairs': len(raw_vals),
        'speaker_cluster_ci95': [round(percentile(sp_means, 0.025), 4), round(percentile(sp_means, 0.975), 4)],
        'recording_paired_ci95': [round(percentile(rec_means, 0.025), 4), round(percentile(rec_means, 0.975), 4)],
        'resamples': resamples,
    }


def summarize_condition(records, block_evidences):
    assert records and block_evidences
    total_ok = len(records)
    total_batch_wall_s = sum(b['batch_wall_s'] for b in block_evidences)
    total_tokens = sum(b['output_tokens_total'] for b in block_evidences)
    agg_throughput = total_ok / total_batch_wall_s
    agg_tok_per_s = total_tokens / total_batch_wall_s

    # Memory aggregation across blocks of this condition
    sim_peaks = [b['resources']['simultaneous_peak_rss_mib'] for b in block_evidences]
    min_avails = [b['resources']['min_available_gib'] for b in block_evidences]
    tree_keys = sorted({k for b in block_evidences for k in b['resources'].get('per_tree_peak_rss_mib', {})})
    per_tree_max = {
        k: max(b['resources']['per_tree_peak_rss_mib'].get(k, 0.0) for b in block_evidences)
        for k in tree_keys
    }

    # Steady-state GPU busy aggregation (sample-weighted mean + overall peak)
    gb_blocks = [b['resources']['gpu_busy_percent'] for b in block_evidences]
    total_gb_samples = sum(g['samples'] for g in gb_blocks)
    if total_gb_samples > 0:
        weighted_mean = sum(g['mean'] * g['samples'] for g in gb_blocks if g['samples'] > 0) / total_gb_samples
        overall_peak = max(g['peak'] for g in gb_blocks if g['samples'] > 0)
    else:
        weighted_mean = None
        overall_peak = None

    # Quality metrics
    has_ref = all(r['ref_chars'] is not None for r in records)
    ref_chars = sum(r['ref_chars'] for r in records) if has_ref else None
    edits = sum(r['edits'] for r in records) if has_ref else None
    cer_pct = round(100.0 * edits / ref_chars, 5) if has_ref and ref_chars else None
    exact = sum(r['edits'] == 0 for r in records) if has_ref else None
    is_r1 = records[0]['words'] is not None
    valid_bounds = sum(bool(r['valid_boundaries']) for r in records) if is_r1 else None

    metric_keys = list(records[0]['times'].keys())
    latencies = {k: describe_metric([r['times'][k] for r in records]) for k in metric_keys}
    total_pred_ms = sum(r['times']['predicted_ms'] for r in records)
    total_pred_n = sum(r['times']['predicted_n'] for r in records)

    return {
        'requests': total_ok,
        'rounds': len(block_evidences),
        'failed_requests': sum(b['failed_requests'] for b in block_evidences),
        'timeout_requests': sum(b['timeout_requests'] for b in block_evidences),
        'throughput': {
            'req_per_s': round(agg_throughput, 4),
            'req_per_s_by_round': [round(b['throughput_req_per_s'], 4) for b in block_evidences],
            'output_tokens_per_s': round(agg_tok_per_s, 4),
            'batch_wall_s_by_round': [round(b['batch_wall_s'], 4) for b in block_evidences],
        },
        'memory': {
            'simultaneous_peak_rss_mib': round(max(sim_peaks), 1),
            'simultaneous_peak_rss_mib_by_round': [round(v, 1) for v in sim_peaks],
            'per_tree_peak_rss_mib': {k: round(v, 1) for k, v in per_tree_max.items()},
            'min_available_gib': round(min(min_avails), 3),
            'rss_dedup_note': block_evidences[0]['resources']['rss_dedup_note'],
        },
        'gpu_busy_percent': {
            'mean': round(weighted_mean, 3) if weighted_mean is not None else None,
            'peak': overall_peak,
            'mean_by_round': [g['mean'] for g in gb_blocks],
            'peak_by_round': [g['peak'] for g in gb_blocks],
            'total_samples': total_gb_samples,
            'interval_s': gb_blocks[0]['interval_s'],
            'epistemic_note': 'Whole-GPU busy percentage as auxiliary saturation indicator only; not direct proof of GPU queue wait or pure compute time.',
        },
        'quality': {
            'reference_chars': ref_chars,
            'edits': edits,
            'cer_pct': cer_pct,
            'exact_match': exact,
            'valid_boundaries': valid_bounds,
            'capped_requests': sum(r['capped'] for r in records),
            'repeat_stops': sum(r['repeat_stop'] for r in records),
            'aggregate_ms_per_token': round(total_pred_ms / total_pred_n, 4) if total_pred_n else None,
        },
        'latencies_ms': latencies,
    }


def pair_consistency(base_records, test_records):
    """Compare test_records against base_records paired by (sample_id, round)."""
    base_map = {(r['sample_id'], r['round']): r for r in base_records}
    test_map = {(r['sample_id'], r['round']): r for r in test_records}
    keys = sorted(set(base_map) & set(test_map))
    assert keys and len(keys) == len(base_map) == len(test_map)

    raw_eq = 0
    norm_eq = 0
    fa_exact_given_norm = 0
    max_boundary_diff_ms = 0.0
    boundary_pairs = 0
    within_80ms = 0
    base_edits = 0
    test_edits = 0
    ref_chars = 0
    has_ref = all(base_map[k]['ref_chars'] is not None for k in keys)

    for k in keys:
        a, b = base_map[k], test_map[k]
        if a['text'] == b['text']:
            raw_eq += 1
        if a['hyp'] == b['hyp']:
            norm_eq += 1
            if a['words'] is not None and b['words'] is not None:
                if a['words'] == b['words']:
                    fa_exact_given_norm += 1
                if [w['word'] for w in a['words']] == [w['word'] for w in b['words']]:
                    for wa, wb in zip(a['words'], b['words']):
                        diff = max(abs(wa['start'] - wb['start']), abs(wa['end'] - wb['end'])) * 1000.0
                        boundary_pairs += 1
                        if diff <= 80.0001:
                            within_80ms += 1
                        if diff > max_boundary_diff_ms:
                            max_boundary_diff_ms = diff
        if has_ref:
            base_edits += a['edits']
            test_edits += b['edits']
            ref_chars += a['ref_chars']

    return {
        'paired_requests': len(keys),
        'raw_text_exact': raw_eq,
        'normalized_text_exact': norm_eq,
        'normalized_exact_rate': round(norm_eq / len(keys), 5),
        'fa_exact_given_same_norm_text': fa_exact_given_norm if base_map[keys[0]]['words'] is not None else None,
        'word_boundary_pairs_compared': boundary_pairs if base_map[keys[0]]['words'] is not None else None,
        'word_boundary_within_80ms': within_80ms if base_map[keys[0]]['words'] is not None else None,
        'max_boundary_diff_ms': round(max_boundary_diff_ms, 3) if boundary_pairs else None,
        'cer_delta_pp_test_minus_base': round(100.0 * (test_edits - base_edits) / ref_chars, 5) if has_ref and ref_chars else None,
    }


def stage1_decomposition(by_cond):
    """Exact paired decomposition A_{G,o}-A_{N,o} = (A_{G,s}-A_{N,s}) + (I_G - I_N)."""
    gs_map = {(r['sample_id'], r['round']): r for r in by_cond[('gpu', 'R1-serial')]}
    go_map = {(r['sample_id'], r['round']): r for r in by_cond[('gpu', 'R1')]}
    ns_map = {(r['sample_id'], r['round']): r for r in by_cond[('npu-sync', 'R1-serial')]}
    no_map = {(r['sample_id'], r['round']): r for r in by_cond[('npu-sync', 'R1')]}
    keys = sorted(gs_map)
    assert keys == sorted(go_map) == sorted(ns_map) == sorted(no_map)

    quads = [
        {
            'sample_id': k[0],
            'round': k[1],
            'speaker_id': gs_map[k]['speaker_id'],
            'n_windows': gs_map[k]['n_windows'],
            'gs': gs_map[k], 'go': go_map[k], 'ns': ns_map[k], 'no': no_map[k],
        }
        for k in keys
    ]

    def decompose_subset(subset):
        metrics = ('asr_branch_ms', 'audio_encode_ms', 'text_prefill_wall_ms', 'predicted_ms')
        out = {}
        for m in metrics:
            total_gain = [q['go']['times'][m] - q['no']['times'][m] for q in subset]
            base_gain = [q['gs']['times'][m] - q['ns']['times'][m] for q in subset]
            i_g = [q['go']['times'][m] - q['gs']['times'][m] for q in subset]
            i_n = [q['no']['times'][m] - q['ns']['times'][m] for q in subset]
            interf_gain = [ig - in_ for ig, in_ in zip(i_g, i_n)]
            # Exact algebraic identity check on per-pair and paired means
            for tg, bg, ig_diff in zip(total_gain, base_gain, interf_gain):
                assert abs(tg - (bg + ig_diff)) < 1e-9
            assert abs(stats.mean(total_gain) - (stats.mean(base_gain) + stats.mean(interf_gain))) < 1e-9
            out[m] = {
                'total_overlap_gain_ms': bootstrap_ci(subset, lambda q, k=m: q['go']['times'][k] - q['no']['times'][k]),
                'base_migration_gain_ms': bootstrap_ci(subset, lambda q, k=m: q['gs']['times'][k] - q['ns']['times'][k]),
                'overlap_interference_change_gain_ms': bootstrap_ci(
                    subset, lambda q, k=m: (q['go']['times'][k] - q['gs']['times'][k]) - (q['no']['times'][k] - q['ns']['times'][k])
                ),
                'I_G_ms': describe_metric(i_g),
                'I_N_ms': describe_metric(i_n),
                'total_gain_dist_ms': describe_metric(total_gain),
                'base_gain_dist_ms': describe_metric(base_gain),
                'interf_change_dist_ms': describe_metric(interf_gain),
                'identity_note': 'Exact identity A_{G,o}-A_{N,o} = (A_{G,s}-A_{N,s}) + (I_G - I_N) holds on pairs and paired means only; never substitute group P95s.',
            }
        # Separate R1 client E2E gain (not conflated with ASR branch gain)
        out['R1_client_e2e_gain_ms'] = {
            'gpu_minus_npu': bootstrap_ci(subset, lambda q: q['go']['times']['client_wall_ms'] - q['no']['times']['client_wall_ms']),
            'dist_ms': describe_metric([q['go']['times']['client_wall_ms'] - q['no']['times']['client_wall_ms'] for q in subset]),
            'note': 'Separate end-to-end R1 client wall gain (includes FA decode, join wait, and pipeline overhead).',
        }
        return out

    # Bounded contrasts (P0-2)
    def paired_diff_summary(recs_a, recs_b, metrics):
        ma = {(r['sample_id'], r['round']): r for r in recs_a}
        mb = {(r['sample_id'], r['round']): r for r in recs_b}
        ks = sorted(ma)
        assert ks == sorted(mb)
        items = [
            {'sample_id': k[0], 'round': k[1], 'speaker_id': ma[k]['speaker_id'], 'a': ma[k], 'b': mb[k]}
            for k in ks
        ]
        return {
            m: {
                'a_minus_b_ci': bootstrap_ci(items, lambda x, k=m: x['a']['times'][k] - x['b']['times'][k]),
                'a_minus_b_dist_ms': describe_metric([x['a']['times'][m] - x['b']['times'][m] for x in items]),
            }
            for m in metrics
        }

    bounded_contrasts = {
        'R1_vs_R1_fa_cpu_enc': {
            'epistemic_boundary': 'Moving FA encode GPU->CPU simultaneously changes FA encode device, CPU thread load, memory traffic, and overlap duration; do NOT interpret solely as pure GPU queue wait.',
            'gpu': paired_diff_summary(
                by_cond[('gpu', 'R1')], by_cond[('gpu', 'R1-fa-cpu-enc')],
                ('asr_branch_ms', 'audio_encode_ms', 'fa_enc_wall_ms', 'client_wall_ms'),
            ),
            'npu-sync': paired_diff_summary(
                by_cond[('npu-sync', 'R1')], by_cond[('npu-sync', 'R1-fa-cpu-enc')],
                ('asr_branch_ms', 'audio_encode_ms', 'fa_enc_wall_ms', 'client_wall_ms'),
            ),
        },
        'R1_fa_cpu_enc_vs_R1_serial': {
            'epistemic_boundary': 'Simultaneously changes FA encode device (CPU vs GPU) and execution order (overlap vs serial); do NOT attribute solely to pure CPU-encode overlap.',
            'gpu': paired_diff_summary(
                by_cond[('gpu', 'R1-fa-cpu-enc')], by_cond[('gpu', 'R1-serial')],
                ('asr_branch_ms', 'fa_enc_wall_ms', 'client_wall_ms'),
            ),
            'npu-sync': paired_diff_summary(
                by_cond[('npu-sync', 'R1-fa-cpu-enc')], by_cond[('npu-sync', 'R1-serial')],
                ('asr_branch_ms', 'fa_enc_wall_ms', 'client_wall_ms'),
            ),
        },
        'R1_serial_vs_R0_asr_path': {
            'epistemic_boundary': 'Compares aligned R1-serial ASR branch wall vs R0 direct ASR client wall; NEVER subtract FA-inclusive R1-serial E2E from R0 to estimate HTTP wrapper overhead. Pipeline non-FA overhead is measured directly via phase_ts_ns (recv_parse_ms, normalize_ms, post_dec_resp_ms).',
            'by_encoder': {},
        },
    }
    for enc in ('gpu', 'npu-sync'):
        r0_m = {(r['sample_id'], r['round']): r for r in by_cond[(enc, 'R0')]}
        rs_m = {(r['sample_id'], r['round']): r for r in by_cond[(enc, 'R1-serial')]}
        ks = sorted(r0_m)
        items = [{'sample_id': k[0], 'round': k[1], 'speaker_id': r0_m[k]['speaker_id'], 'r0': r0_m[k], 'rs': rs_m[k]} for k in ks]
        bounded_contrasts['R1_serial_vs_R0_asr_path']['by_encoder'][enc] = {
            'r1_serial_asr_branch_minus_r0_client_wall_ms': bootstrap_ci(
                items, lambda x: x['rs']['times']['asr_branch_ms'] - x['r0']['times']['client_wall_ms']
            ),
            'pipeline_direct_stage_ms': {
                'recv_parse_ms': describe_metric([rs_m[k]['times']['recv_parse_ms'] for k in ks]),
                'normalize_ms': describe_metric([rs_m[k]['times']['normalize_ms'] for k in ks]),
                'post_dec_resp_ms': describe_metric([rs_m[k]['times']['post_dec_resp_ms'] for k in ks]),
            },
        }

    return {
        'exact_paired_decomposition': {
            'all': decompose_subset(quads),
            '1_window': decompose_subset([q for q in quads if q['n_windows'] == 1]),
            '2_window': decompose_subset([q for q in quads if q['n_windows'] == 2]),
        },
        'bounded_contrasts': bounded_contrasts,
    }


def pooled_stage1(by_cond):
    contrasts = {}
    for name, left, right in [('overlap_minus_serial', 'R1', 'R1-serial'),
                              ('fa_cpu_minus_default', 'R1-fa-cpu-enc', 'R1')]:
        a, b = [{(r['sample_id'], r['round']): r for r in by_cond['npu-sync', key]}
                for key in (left, right)]
        assert a.keys() == b.keys() and len(a) == 80
        contrasts[name] = {
            m: bootstrap_ci(list(a.values()), lambda r: r['times'][m] -
                            b[r['sample_id'], r['round']]['times'][m])
            for m in ('asr_branch_ms', 'audio_encode_ms', 'text_prefill_wall_ms',
                      'predicted_ms', 'client_wall_ms')}
    return contrasts


def stage2_analysis(by_cond, conditions_summary=None, stage1_summary=None):
    """Compute same-4-slot delta_queue_ms, cross-concurrency consistency, and optional Stage1 C=1 anchor."""
    delta_queue = {}
    cross_conc_consistency = {}
    encoders = sorted({e for e, path, c in by_cond})
    for enc in encoders:
        for path_mode in ('R0', 'R1'):
            c1 = by_cond[(enc, path_mode, 1)]
            c1_map = {(r['sample_id'], r['round']): r for r in c1}
            for conc in (2, 4):
                cc = by_cond[(enc, path_mode, conc)]
                cc_map = {(r['sample_id'], r['round']): r for r in cc}
                ks = sorted(c1_map)
                dq_vals = [cc_map[k]['times']['queue_ms'] - c1_map[k]['times']['queue_ms'] for k in ks]
                key = f'{enc}__{path_mode}__C{conc}_vs_C1'
                delta_queue[key] = {
                    'delta_queue_ms': describe_metric(dq_vals),
                    'note': 'Same encoder, same path, same -np 4 relative to C=1; includes scheduling and sampler-init variance (not 100% pure queueing).',
                }
                cross_conc_consistency[key] = pair_consistency(c1, cc)

    anchor = None
    if stage1_summary is not None and stage1_summary.get('stage') == 'stage1':
        anchor = {}
        s1_conds = stage1_summary['conditions']
        for enc in encoders:
            for path_mode in ('R0', 'R1'):
                s1_key = f'{enc}__{path_mode}__C1'
                s2_recs = by_cond[(enc, path_mode, 1)]
                if s1_key in s1_conds:
                    s1_lat = s1_conds[s1_key]['latencies_ms']
                    s2_rss = (conditions_summary[s1_key]['memory']['simultaneous_peak_rss_mib']
                              if conditions_summary and s1_key in conditions_summary else None)
                    anchor[f'{enc}__{path_mode}'] = {
                        'np1_client_wall_mean_ms': s1_lat['client_wall_ms']['mean'],
                        'np4_c1_client_wall_mean_ms': round(stats.mean(r['times']['client_wall_ms'] for r in s2_recs), 4),
                        'np1_queue_mean_ms': s1_lat['queue_ms']['mean'],
                        'np4_c1_queue_mean_ms': round(stats.mean(r['times']['queue_ms'] for r in s2_recs), 4),
                        'np1_peak_rss_mib': s1_conds[s1_key]['memory']['simultaneous_peak_rss_mib'],
                        'np4_c1_peak_rss_mib': s2_rss,
                    }
    return {
        'delta_queue_same_4slot': delta_queue,
        'cross_concurrency_consistency': cross_conc_consistency,
        'stage1_np1_vs_stage2_np4_c1_anchor': anchor,
    }


def gate0_verdict(by_cond, block_evidences, slots):
    hard_pass = {
        'zero_failed_or_timeout_requests': all(b['failed_requests'] == 0 and b['timeout_requests'] == 0 for b in block_evidences),
        'zero_nonzero_exit_codes': all(b['exit_codes'] == [0, 0] for b in block_evidences),
        'all_xrt_cumulative_and_delta_verified': all(b['bridge'] is not None and b['bridge']['after_clean'] and b['bridge']['ipc_clean'] for b in block_evidences),
        'all_blocks_audited_clean': True,
    }
    quality_review = {}
    for path_mode in ('R0', 'R1'):
        c1 = by_cond[('npu-sync', path_mode, 1)]
        cn = by_cond[('npu-sync', path_mode, slots)]
        quality_review[f'{path_mode}_C{slots}_vs_C1'] = pair_consistency(c1, cn)

    min_avail = min(b['resources']['min_available_gib'] for b in block_evidences)
    max_rss = max(b['resources']['simultaneous_peak_rss_mib'] for b in block_evidences)
    resources_and_teardown = {
        'host_min_available_gib': round(min_avail, 3),
        'host_floor_8gib_ok': min_avail >= 8.0,
        'simultaneous_peak_rss_mib': round(max_rss, 1),
        'self_imposed_rss_alert_below_8gib': max_rss < 8192.0,
        'all_bridges_stopped_and_ipc_clean': all(b['bridge']['ipc_clean'] for b in block_evidences),
    }
    return {
        'hard_pass': {**hard_pass, 'passed': all(hard_pass.values())},
        'quality_review': {
            **quality_review,
            'policy_note': 'Differences between C=4 and C=1 are audited for root cause rather than requiring 100% verbatim equality as sole hard gate.',
        },
        'resources_and_teardown': resources_and_teardown,
    }


def fa_lock_ab_analysis(by_lock_key, conditions_summary):
    """Paired AB/BA comparison of decode_first vs plain FA lock policy across (encoder, C)."""
    out = {}
    pairs_tested = sorted({(enc, conc) for (enc, conc, _pol) in by_lock_key})
    for enc, conc in pairs_tested:
        plain_recs = by_lock_key[(enc, conc, 'plain')]
        prio_recs = by_lock_key[(enc, conc, 'decode_first')]
        p_map = {(r['sample_id'], r['round']): r for r in plain_recs}
        d_map = {(r['sample_id'], r['round']): r for r in prio_recs}
        ks = sorted(p_map)
        assert ks == sorted(d_map)
        items = [
            {'sample_id': k[0], 'round': k[1], 'speaker_id': p_map[k]['speaker_id'],
             'plain': p_map[k], 'prio': d_map[k]}
            for k in ks
        ]
        plain_ckey = f'{enc}__R1__C{conc}__plain'
        prio_ckey = f'{enc}__R1__C{conc}__decode_first'
        plain_thr = conditions_summary[plain_ckey]['throughput']['req_per_s']
        prio_thr = conditions_summary[prio_ckey]['throughput']['req_per_s']

        def summarize_lock_decomp(recs):
            return {
                'priority_inversion_requests': int(sum(r['times']['fa_priority_inversion'] for r in recs)),
                'fa_exceeds_asr_requests': int(sum(r['times']['fa_exceeds_asr'] for r in recs)),
                'fa_enc_wait_after_asr_max_ms': round(max(r['times']['fa_enc_wait_after_asr_ms'] for r in recs), 4),
                'inflight_enc_mean_ms': round(stats.mean(r['times']['fa_dec_wait_inflight_enc_ms'] for r in recs), 4),
                'inflight_dec_mean_ms': round(stats.mean(r['times']['fa_dec_wait_inflight_dec_ms'] for r in recs), 4),
                'queued_enc_ahead_mean_ms': round(stats.mean(r['times']['fa_dec_wait_queued_enc_ahead_ms'] for r in recs), 4),
                'queued_enc_ahead_exact_mean_ms': round(stats.mean(r['times']['fa_dec_wait_queued_enc_ahead_exact_ms'] for r in recs), 4),
                'queued_dec_ahead_mean_ms': round(stats.mean(r['times']['fa_dec_wait_queued_dec_ahead_ms'] for r in recs), 4),
            }

        cell_key = f'{enc}__C{conc}'
        out[cell_key] = {
            'throughput': {
                'plain_req_per_s': plain_thr,
                'decode_first_req_per_s': prio_thr,
                'delta_pct': round(((prio_thr - plain_thr) / plain_thr) * 100.0, 3) if plain_thr > 0 else 0.0,
            },
            'client_wall_ms': {
                'plain': describe_metric([p_map[k]['times']['client_wall_ms'] for k in ks]),
                'decode_first': describe_metric([d_map[k]['times']['client_wall_ms'] for k in ks]),
                'decode_first_minus_plain_ci': bootstrap_ci(
                    items, lambda x: x['prio']['times']['client_wall_ms'] - x['plain']['times']['client_wall_ms']
                ),
            },
            'fa_dec_lock_wait_ms': {
                'plain': describe_metric([p_map[k]['times']['fa_dec_lock_wait_ms'] for k in ks]),
                'decode_first': describe_metric([d_map[k]['times']['fa_dec_lock_wait_ms'] for k in ks]),
                'decode_first_minus_plain_ci': bootstrap_ci(
                    items, lambda x: x['prio']['times']['fa_dec_lock_wait_ms'] - x['plain']['times']['fa_dec_lock_wait_ms']
                ),
            },
            'fa_enc_lock_wait_ms': {
                'plain': describe_metric([p_map[k]['times']['fa_enc_lock_wait_ms'] for k in ks]),
                'decode_first': describe_metric([d_map[k]['times']['fa_enc_lock_wait_ms'] for k in ks]),
            },
            'lock_timeline_decomposition': {
                'plain': summarize_lock_decomp(plain_recs),
                'decode_first': summarize_lock_decomp(prio_recs),
            },
            'cross_policy_consistency': pair_consistency(plain_recs, prio_recs),
        }
    return out


def scan_privacy_leakage(summary_obj, setup_info, all_records):
    serialized = json.dumps(summary_obj, ensure_ascii=False)
    forbidden = set()
    for s in setup_info.get('selected_samples', []):
        forbidden.add(s['sample_id'])
        forbidden.add(s['speaker_id'])
        forbidden.add(Path(s['audio_filepath']).name)
    for r in all_records:
        txt = r.get('text', '')
        if len(txt) >= 6:
            forbidden.add(txt[:6])
        hyp = r.get('hyp', '')
        if len(hyp) >= 6:
            forbidden.add(hyp[:6])
    for tok in forbidden:
        if tok and tok in serialized:
            raise AssertionError(f'Privacy leakage scan failed: forbidden token found in public summary!')


def verify_setup_assets(setup_info):
    for path_str, expected_digest in setup_info.get('sha256', {}).items():
        p = Path(path_str)
        assert p.is_file(), f'Missing audited asset: {p}'
        assert sha(p) == expected_digest, f'Asset SHA-256 mismatch for {p}'


def audit_run(run_dir, *, publish_dir=None, stage1_summary_path=None, verify_assets=True, data_dir=DATA):
    run_dir = Path(run_dir)
    setup_info = read_json(run_dir / 'setup.json')
    if verify_assets:
        verify_setup_assets(setup_info)
    stage = setup_info['stage']
    ref_texts = load_reference_texts(data_dir)

    block_evidences = []
    all_records = []
    by_cond_records = defaultdict(list)
    by_cond_blocks = defaultdict(list)
    by_stage1_key = defaultdict(list)
    by_stage2_key = defaultdict(list)
    by_lock_key = defaultdict(list)

    for spec in setup_info['blocks']:
        bdir = run_dir / spec['block_id']
        recs, ev = audit_block(
            bdir, spec, setup_info,
            verify_assets=False, data_dir=data_dir, ref_texts=ref_texts,
        )
        block_evidences.append(ev)
        all_records.extend(recs)
        pol = spec.get('fa_lock_policy', 'plain')
        cond_key = (
            f'{spec["encoder"]}__{spec["path_mode"]}__C{spec["concurrency"]}__{pol}'
            if stage == 'fa-lock-ab'
            else f'{spec["encoder"]}__{spec["path_mode"]}__C{spec["concurrency"]}'
        )
        by_cond_records[cond_key].extend(recs)
        by_cond_blocks[cond_key].append(ev)
        by_stage1_key[(spec['encoder'], spec['path_mode'])].extend(recs)
        by_stage2_key[(spec['encoder'], spec['path_mode'], spec['concurrency'])].extend(recs)
        by_lock_key[(spec['encoder'], spec['concurrency'], pol)].extend(recs)

    conditions_summary = {
        key: summarize_condition(by_cond_records[key], by_cond_blocks[key])
        for key in sorted(by_cond_records)
    }

    report = {
        'schema_version': 1,
        'experiment': 'concurrency-attribution',
        'run_id': run_dir.name,
        'stage': stage,
        'slots': setup_info['slots'],
        'audited': True,
        'quantile_method': 'linear interpolation; primary tables report mean/p50/p95, p99_supplementary is auxiliary only',
        'decoding_controls': {
            'repeat_guard': setup_info['repeat_guard'],
            'asr_dry': setup_info['asr_dry'],
            'dry_settings': DRY_SETTINGS if setup_info['asr_dry'] else None,
        },
        'dataset_summary': {
            'manifest_sha256': setup_info['manifest_sha256'],
            'sample_seed': setup_info['sample_seed'],
            'samples_per_round': len(setup_info['selected_samples']),
            'windows_dist': dict(Counter(len(s['windows']) for s in setup_info['selected_samples'])),
            'speakers_covered': len({s['speaker_id'] for s in setup_info['selected_samples']}),
            'duration_bins': dict(Counter(s['duration_bin'] for s in setup_info['selected_samples'])),
        },
        'total_blocks': len(block_evidences),
        'total_formal_requests': len(all_records),
        'conditions': conditions_summary,
        'blocks': block_evidences,
    }

    if setup_info['blocks'][0].get('npu_variant') == 'pooled':
        assert all(s.get('npu_variant') == 'pooled' for s in setup_info['blocks'])
        report['npu_variant'] = 'pooled'
        report['kv_sha256'] = 'd52041412b182d293df94c1ed3c11082e586f2dd27fee2931eb1a22deeff5ce5'
    if stage == 'stage1' and report.get('npu_variant') == 'pooled':
        report['pooled_contrasts'] = pooled_stage1(by_stage1_key)
    elif stage == 'stage1':
        report['stage1_attribution'] = stage1_decomposition(by_stage1_key)
    elif stage == 'gate0':
        report['gate0_verdict'] = gate0_verdict(by_stage2_key, block_evidences, setup_info['slots'])
    elif stage == 'stage2':
        s1_summary = read_json(stage1_summary_path) if stage1_summary_path else None
        report['stage2_analysis'] = stage2_analysis(by_stage2_key, conditions_summary=conditions_summary, stage1_summary=s1_summary)
    elif stage == 'fa-lock-ab':
        report['fa_lock_ab_analysis'] = fa_lock_ab_analysis(by_lock_key, conditions_summary)

    durable(run_dir / 'audit-summary.json', report)

    if publish_dir is not None:
        pub = Path(publish_dir)
        pub.mkdir(parents=True, exist_ok=True)
        # Strip server-private block paths if any; scan strictly for leakage
        scan_privacy_leakage(report, setup_info, all_records)
        durable(pub / f'{stage}-summary.json', report)
        print(f'[AUDIT PASS] Privacy scan clean; published {pub / f"{stage}-summary.json"}', flush=True)
    else:
        scan_privacy_leakage(report, setup_info, all_records)
        print(f'[AUDIT PASS] stage={stage} blocks={len(block_evidences)} requests={len(all_records)} (privacy clean)', flush=True)
    return report


def main():
    if not __debug__:
        raise RuntimeError('requires Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Completed run directory under results/')
    parser.add_argument('--publish-dir', type=Path, default=None,
                        help='Optional public experiments/ directory for sanitized summary export')
    parser.add_argument('--stage1-summary', type=Path, default=None,
                        help='Optional Stage 1 audit-summary.json for Stage 2 C=1 (-np 1 vs -np 4) anchor')
    parser.add_argument('--skip-asset-sha', action='store_true',
                        help='Skip re-hashing static binaries/models (only for offline archive replay)')
    args = parser.parse_args()
    audit_run(
        args.run_dir,
        publish_dir=args.publish_dir,
        stage1_summary_path=args.stage1_summary,
        verify_assets=not args.skip_asset_sha,
    )


if __name__ == '__main__':
    main()
