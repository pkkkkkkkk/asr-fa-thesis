#!/usr/bin/env python3
"""Controlled Stage 1 / Gate 0 / Stage 2 concurrency & contention attribution runner.

Zero C++ changes; reuses verified out-of-tree binaries via configs/llama-fa.json.
Raw audio, transcripts, per-utterance logs, and steady-state gpu_busy series stay
under server-local gitignored results/ directories only.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave

from project_config import ROOT, asset, load_config, validate
from run_encoder_real_profile import durable, sha
from run_pipeline import DRY_SETTINGS, add_repetition_options, check_idle, plan_for, running
from run_placement_ab import ExperimentError, descendant_ids, process_ids

DATA = ROOT / 'results/datasets/aishell1-test-300'
MANIFEST_SHA = 'd43c93e46628706b104f67a5d0ecc2f483536bd8a07f948fcc5a18ec2250328a'
WARM = [ROOT / 'results/fa-llama/synth0.wav', ROOT / 'results/fa-llama/synth2.wav']
SAMPLE_SEED = 20261219
GUARD_INTERVAL_S = 0.1
RSS_LIMIT_BYTES = 8 * 1024**3
DEFAULT_COOLDOWN_S = 3.0
HTTP_TIMEOUT_S = 180.0

SAFE_ENV_KEYS = (
    'FA_COMPUTE_MODE',
    'FA_SERIAL_OVERLAP',
    'LLAMA_ASR_REPEAT_GUARD',
    'GGML_VK_VISIBLE_DEVICES',
    'PYTHONDONTWRITEBYTECODE',
)


def shapes_from_frames(num_frames):
    q, r = divmod(1 + int(num_frames) // 160, 800)
    return [800] * q + ([100 * ((r + 99) // 100)] if r else [])


def shapes(path):
    with wave.open(str(path), 'rb') as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        return shapes_from_frames(wav.getnframes())


def load_verified_manifest(data_dir=DATA, expected_manifest_sha=MANIFEST_SHA, verify_wavs=True):
    source = Path(data_dir) / 'manifest.jsonl'
    if not source.is_file():
        raise FileNotFoundError(f'Missing AISHELL-1 manifest: {source}')
    actual_sha = sha(source)
    if expected_manifest_sha and actual_sha != expected_manifest_sha:
        raise ValueError(f'Unexpected AISHELL-1 manifest SHA-256: {actual_sha}')
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len({r['sample_id'] for r in rows}) == len(rows) == 300
    assert sorted(Counter(r['speaker_id'] for r in rows).values()) == [15] * 20
    annotated = []
    for row in rows:
        item = dict(row)
        wins = shapes_from_frames(item['num_frames'])
        if verify_wavs:
            wav_path = Path(data_dir) / item['audio_filepath']
            assert wav_path.stem == item['sample_id']
            assert sha(wav_path) == item['sha256']
            assert shapes(wav_path) == wins
            assert item['reference_text'].strip()
        item['windows'] = wins
        annotated.append(item)
    return annotated, actual_sha


def select_stratified_40(rows, seed=SAMPLE_SEED, warm_paths=WARM):
    """Deterministically select 40 clips: 20 single-window + 20 two-window across all 20 speakers.

    Handles speakers with 0 two-window clips (S0766, S0904 in aishell1-test-300):
    1) Pick 1 single-window clip from each of the 20 speakers (rotating preferred
       duration bins lt4/4to6/6to8 so all 3 single-window bins are covered).
    2) Pick 1 two-window clip from each speaker that has >=1 two-window clip (18 speakers),
       then deterministically draw the remaining 2 distinct two-window clips from the
       speaker pool with the highest two-window clip count.
    """
    ordered = sorted((dict(r) for r in rows), key=lambda r: r['sample_id'])
    warm_stems = {Path(p).stem for p in warm_paths}
    warm_names = {Path(p).name for p in warm_paths}
    by_sp = defaultdict(lambda: {1: [], 2: []})
    for row in ordered:
        wins = list(row['windows']) if 'windows' in row else shapes_from_frames(row['num_frames'])
        row['windows'] = wins
        if len(wins) not in (1, 2):
            raise ValueError(f'Unexpected window count {len(wins)} for {row["sample_id"]}')
        assert row['sample_id'] not in warm_stems
        assert Path(row['audio_filepath']).name not in warm_names
        by_sp[row['speaker_id']][len(wins)].append(row)

    speakers = sorted(by_sp)
    assert len(speakers) == 20, f'Expected 20 speakers, got {len(speakers)}'
    rng = random.Random(seed)

    # 1) 20 single-window clips (1 per speaker, covering lt4 / 4to6 / 6to8)
    pref_bins = ('lt4', '4to6', '6to8')
    picked_1w = []
    for idx, sp in enumerate(speakers):
        pool = by_sp[sp][1]
        assert pool, f'Speaker {sp} has no 1-window clips'
        preferred = pref_bins[idx % len(pref_bins)]
        in_bin = [r for r in pool if r.get('duration_bin') == preferred]
        picked_1w.append(rng.choice(in_bin if in_bin else pool))

    # 2) 20 two-window clips (1 per speaker having 2w clips + deterministic top-pool fill)
    picked_2w = []
    picked_ids = {r['sample_id'] for r in picked_1w}
    sp_with_2w = [sp for sp in speakers if by_sp[sp][2]]
    for sp in sp_with_2w:
        choice = rng.choice(by_sp[sp][2])
        picked_2w.append(choice)
        picked_ids.add(choice['sample_id'])

    need = 20 - len(picked_2w)
    if need < 0:
        raise ValueError(f'More than 20 speakers with 2-window clips: {len(picked_2w)}')
    if need > 0:
        max_2w = max(len(by_sp[sp][2]) for sp in speakers)
        top_speakers = [
            sp for sp in speakers
            if len(by_sp[sp][2]) == max_2w
            and any(r['sample_id'] not in picked_ids for r in by_sp[sp][2])
        ]
        if len(top_speakers) >= need:
            extra_speakers = rng.sample(top_speakers, need)
            for sp in extra_speakers:
                rem = [r for r in by_sp[sp][2] if r['sample_id'] not in picked_ids]
                choice = rng.choice(rem)
                picked_2w.append(choice)
                picked_ids.add(choice['sample_id'])
        else:
            # Fallback if synthetic pool has fewer tied top speakers than needed
            remaining_pool = [
                r for sp in sorted(speakers, key=lambda s: (-len(by_sp[s][2]), s))
                for r in by_sp[sp][2] if r['sample_id'] not in picked_ids
            ]
            for choice in rng.sample(remaining_pool, need):
                picked_2w.append(choice)
                picked_ids.add(choice['sample_id'])

    selected = sorted(picked_1w + picked_2w, key=lambda r: r['sample_id'])
    rng.shuffle(selected)

    assert len(selected) == 40
    assert len({r['sample_id'] for r in selected}) == 40
    assert sum(len(r['windows']) == 1 for r in selected) == 20
    assert sum(len(r['windows']) == 2 for r in selected) == 20
    assert len({r['speaker_id'] for r in selected}) == 20
    return selected


def select_gate0_8(selected_40):
    """Select 8 representative clips (4 single-window + 4 two-window), interleaved."""
    one_w = [r for r in selected_40 if len(r['windows']) == 1][:4]
    two_w = [r for r in selected_40 if len(r['windows']) == 2][:4]
    assert len(one_w) == 4 and len(two_w) == 4
    interleaved = []
    for a, b in zip(one_w, two_w):
        interleaved.extend([a, b])
    assert len({r['sample_id'] for r in interleaved}) == 8
    return interleaved


def build_stage_plan(stage, selected_rows, *, gate0_slots=4):
    """Return ordered list of block specs for stage1, gate0, stage2, c4-ablation, or fa-lock-ab."""
    base_ids = [r['sample_id'] for r in selected_rows]
    rev_ids = list(reversed(base_ids))
    specs = []

    def add_block(round_idx, encoder, path_mode, fa_mode, fa_serial, concurrency, slots,
                  reverse_samples, fa_lock_policy='plain'):
        idx = len(specs)
        suffix = f'-{fa_lock_policy}' if stage == 'fa-lock-ab' else ''
        block_id = f'{idx:02d}-r{round_idx}-{encoder}-{path_mode}-c{concurrency}{suffix}'
        specs.append({
            'index': idx,
            'block_id': block_id,
            'stage': stage,
            'round': round_idx,
            'encoder': encoder,
            'path_mode': path_mode,
            'fa_mode': fa_mode,
            'fa_serial': bool(fa_serial),
            'fa_lock_policy': fa_lock_policy,
            'concurrency': int(concurrency),
            'slots': int(slots),
            'reverse_samples': bool(reverse_samples),
            'sample_ids': rev_ids if reverse_samples else base_ids,
            'expected_requests': len(base_ids),
        })

    if stage == 'stage1':
        assert len(selected_rows) == 40
        cond_meta = {
            'R0': ('both', False),
            'R1-serial': ('both', True),
            'R1': ('both', False),
            'R1-fa-cpu-enc': ('gpu_decoder', False),
        }
        for r_idx in (0, 1):
            encoders = ('gpu', 'npu-sync') if r_idx % 2 == 0 else ('npu-sync', 'gpu')
            conds = ('R0', 'R1-serial', 'R1', 'R1-fa-cpu-enc') if r_idx % 2 == 0 else (
                'R1-fa-cpu-enc', 'R1', 'R1-serial', 'R0'
            )
            for enc in encoders:
                for path_mode in conds:
                    fa_mode, fa_serial = cond_meta[path_mode]
                    add_block(r_idx, enc, path_mode, fa_mode, fa_serial, 1, 1, r_idx % 2 == 1)
        assert len(specs) == 16
    elif stage == 'gate0':
        assert len(selected_rows) == 8
        if gate0_slots not in (2, 4):
            raise ValueError(f'Gate 0 requires --slots 2 or 4, got {gate0_slots}')
        for path_mode in ('R0', 'R1'):
            for conc in (1, gate0_slots):
                add_block(0, 'npu-sync', path_mode, 'both', False, conc, gate0_slots, False)
        assert len(specs) == 4
    elif stage == 'stage2':
        assert len(selected_rows) == 40
        for r_idx in (0, 1):
            encoders = ('gpu', 'npu-sync') if r_idx % 2 == 0 else ('npu-sync', 'gpu')
            concs = (1, 2, 4) if r_idx % 2 == 0 else (4, 2, 1)
            paths = ('R0', 'R1') if r_idx % 2 == 0 else ('R1', 'R0')
            for enc in encoders:
                for conc in concs:
                    for path_mode in paths:
                        add_block(r_idx, enc, path_mode, 'both', False, conc, 4, r_idx % 2 == 1)
        assert len(specs) == 24
    elif stage == 'c4-ablation':
        assert len(selected_rows) == 40
        for r_idx in (0, 1):
            encoders = ('gpu', 'npu-sync') if r_idx % 2 == 0 else ('npu-sync', 'gpu')
            for enc in encoders:
                add_block(r_idx, enc, 'R1-fa-cpu-enc', 'gpu_decoder', False, 4, 4, r_idx % 2 == 1)
        assert len(specs) == 4
    elif stage == 'fa-lock-ab':
        assert len(selected_rows) == 40
        for r_idx in (0, 1):
            encoders = ('gpu', 'npu-sync') if r_idx % 2 == 0 else ('npu-sync', 'gpu')
            concs = (4, 6) if r_idx % 2 == 0 else (6, 4)
            policies = ('plain', 'decode_first') if r_idx % 2 == 0 else ('decode_first', 'plain')
            for enc in encoders:
                for conc in concs:
                    for policy in policies:
                        add_block(r_idx, enc, 'R1', 'both', False, conc, 4,
                                  r_idx % 2 == 1, fa_lock_policy=policy)
        assert len(specs) == 16
    else:
        raise ValueError(f'Unknown stage: {stage}')
    return specs


def check_device(pid, binary, expected_fa_mode='both', manifest=None, proc_root=Path('/proc')):
    """Verify running binary, shared libs, FA compute mode, and strict NPU manifest isolation."""
    binary = Path(binary)
    proc = Path(proc_root) / str(pid)
    assert (proc / 'exe').resolve() == binary.resolve(), f'exe mismatch for pid {pid}'
    mappings = (proc / 'maps').read_text(encoding='utf-8', errors='replace').splitlines()
    libs = {Path(line.split()[-1]).resolve() for line in mappings if '/libmtmd.so' in line}
    assert libs == {(binary.parent / 'libmtmd.so.0').resolve()}, f'unexpected libmtmd: {libs}'
    if binary.name == 'llama-server':
        impl = {Path(line.split()[-1]).resolve() for line in mappings if '/libllama-server-impl.so' in line}
        assert impl == {(binary.parent / 'libllama-server-impl.so').resolve()}, f'unexpected impl lib: {impl}'
    env = dict(entry.split('=', 1) for entry in (proc / 'environ').read_text(encoding='utf-8', errors='replace').split('\0') if '=' in entry)
    assert 'MTMD_AUDIO_ASYNC_PREFETCH' not in env, 'MTMD_AUDIO_ASYNC_PREFETCH must not be set'
    if binary.name == 'llama-fa':
        assert 'MTMD_AUDIO_NPU_MANIFEST' not in env, 'llama-fa must never inherit MTMD_AUDIO_NPU_MANIFEST'
        assert env.get('FA_COMPUTE_MODE') == expected_fa_mode, (
            f'FA_COMPUTE_MODE mismatch: got {env.get("FA_COMPUTE_MODE")!r}, expected {expected_fa_mode!r}'
        )
        return {
            'pid': pid,
            'binary': str(binary),
            'mtmd': str(next(iter(libs))),
            'manifest': False,
            'fa_compute_mode': env.get('FA_COMPUTE_MODE'),
        }
    expected_manifest = str(manifest) if manifest else None
    assert env.get('MTMD_AUDIO_NPU_MANIFEST') == expected_manifest, (
        f'MTMD_AUDIO_NPU_MANIFEST mismatch: got {env.get("MTMD_AUDIO_NPU_MANIFEST")!r}, expected {expected_manifest!r}'
    )
    return {
        'pid': pid,
        'binary': str(binary),
        'mtmd': str(next(iter(libs))),
        'manifest': bool(manifest),
        'fa_compute_mode': None,
    }


def sanitize_env_snapshot(plan, cfg, has_manifest):
    return {
        'FA_COMPUTE_MODE': plan['fa_mode'],
        'FA_SERIAL_OVERLAP': '1' if plan.get('fa_serial') else '0',
        'FA_LOCK_POLICY': plan.get('fa_lock_policy', 'plain'),
        'LLAMA_ASR_REPEAT_GUARD': '1' if plan.get('repeat_guard') else '0',
        'MTMD_AUDIO_NPU_MANIFEST_SET': bool(has_manifest),
        'MTMD_AUDIO_ASYNC_PREFETCH_SET': False,
        'THESIS_CONFIG_NAME': Path(cfg['_file']).name,
    }


def send_audio_request(base_url, wav_path, path_mode, request_id, timeout_s=HTTP_TIMEOUT_S):
    """Aligned client-side boundary for R0 (/v1/audio/transcriptions) and R1* (/pipeline)."""
    is_r0 = path_mode == 'R0'
    endpoint = f'{base_url}/v1/audio/transcriptions' if is_r0 else f'{base_url}/pipeline'
    field_name = 'file' if is_r0 else 'audio'

    prep_start_ns = time.monotonic_ns()
    boundary = f'----ConcAttr{uuid.uuid4().hex}'
    wav_bytes = Path(wav_path).read_bytes()
    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="{field_name}"; filename="audio.wav"\r\n'
        f'Content-Type: audio/wav\r\n\r\n'
    ).encode('utf-8') + wav_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            'Content-Type': f'multipart/form-data; boundary={boundary}',
            'X-Request-Id': request_id,
        },
    )
    send_ns = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.load(resp)
    recv_ns = time.monotonic_ns()

    if is_r0:
        if not isinstance(payload, dict) or not payload.get('text') or not isinstance(payload.get('timings'), dict):
            raise ExperimentError('R0 ASR response missing text or timings')
    else:
        if not isinstance(payload, dict) or not payload.get('success'):
            raise ExperimentError('Pipeline returned success=false')
        if not payload.get('text') or not payload.get('words'):
            raise ExperimentError('Pipeline returned empty transcript or alignment')
        if payload.get('request_id') != request_id:
            raise ExperimentError(f'request_id mismatch: sent {request_id}, got {payload.get("request_id")}')
        if not isinstance(payload.get('phase_ts_ns'), dict) or not isinstance(payload.get('asr_profile'), dict):
            raise ExperimentError('Pipeline response missing phase_ts_ns or asr_profile')

    return {
        'client_prep_start_ns': prep_start_ns,
        'client_send_ns': send_ns,
        'client_recv_ns': recv_ns,
        'client_wall_ms': (recv_ns - send_ns) / 1e6,
        'client_full_wall_ms': (recv_ns - prep_start_ns) / 1e6,
        'response': payload,
    }


def collect_asset_hashes(cfg, data_dir=DATA, warm_paths=WARM):
    bin_dir = asset(cfg, 'asr_binary').parent
    paths = [
        asset(cfg, 'asr_binary'),
        asset(cfg, 'asr_model'),
        asset(cfg, 'asr_mmproj'),
        asset(cfg, 'fa_binary'),
        asset(cfg, 'fa_model'),
        asset(cfg, 'fa_mmproj'),
        asset(cfg, 'pipeline_script'),
        bin_dir / 'libmtmd.so.0',
        bin_dir / 'libllama-server-impl.so',
        Path(__file__).resolve(),
        ROOT / 'scripts/audit_concurrency_attribution.py',
        ROOT / 'scripts/run_pipeline.py',
        ROOT / 'scripts/run_placement_ab.py',
        ROOT / 'scripts/midpoint_npu_bridge.py',
        ROOT / 'scripts/project_config.py',
        Path(cfg['_file']).resolve(),
        Path(data_dir) / 'manifest.jsonl',
        *[Path(p).resolve() for p in warm_paths],
    ]
    return {str(p): sha(p) for p in paths}


def should_skip_resumed_block(block_dir, block_spec, setup_info, *, verify_assets=True, data_dir=DATA):
    """Strict --resume gate: skip only if block passes full offline audit; raise on tampered/partial block."""
    if not block_dir.exists():
        return False
    from audit_concurrency_attribution import audit_block
    try:
        audit_block(block_dir, block_spec, setup_info, verify_assets=verify_assets, data_dir=data_dir)
    except Exception as exc:
        raise ExperimentError(
            f'Refusing to skip existing block {block_spec["block_id"]} during --resume: '
            f'offline audit failed ({type(exc).__name__}: {exc})'
        ) from exc
    return True


def pooled_setup(specs, hashes):
    from build_pooled_kv import fixed_server
    lib = fixed_server().parent / 'libllama.so.0'
    hashes[str(lib)] = sha(lib)
    assert hashes[str(lib)] == 'd52041412b182d293df94c1ed3c11082e586f2dd27fee2931eb1a22deeff5ce5'
    return [dict(s, npu_variant='pooled') for s in specs if s['encoder'] == 'npu-sync']


def run_block(cfg, block_dir, spec, row_by_id, setup_info, *,
              data_dir=DATA, warm_paths=WARM, guard_interval_s=GUARD_INTERVAL_S,
              rss_limit_bytes=RSS_LIMIT_BYTES):
    block_dir.mkdir(exist_ok=False)
    repeat_guard = setup_info['repeat_guard']
    asr_dry = setup_info['asr_dry']
    plan = plan_for(
        cfg,
        spec['slots'],
        spec['encoder'],
        repeat_guard=repeat_guard,
        asr_dry=asr_dry,
        fa_mode=spec['fa_mode'],
        fa_serial=spec['fa_serial'],
        fa_lock_policy=spec.get('fa_lock_policy', 'plain'),
        allow_multislot_npu=(spec['slots'] != 1),
    )
    if spec.get('npu_variant') == 'pooled':
        assert repeat_guard and asr_dry and spec['encoder'] == 'npu-sync'
        plan['npu_variant'] = 'pooled'
    subprocess.run(['free', '-g'], check=True)
    t_block_start = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    is_r0 = spec['path_mode'] == 'R0'
    target_url = plan['asr_url'] if is_r0 else plan['pipeline_url']

    formal_records = []
    warmup_records = []
    failed_requests = 0
    timeout_requests = 0
    resources = None
    steady_series = []

    with running(
        cfg, plan, block_dir,
        guard_interval_s=guard_interval_s,
        rss_limit_bytes=rss_limit_bytes,
    ) as (asr, pipe, guard, daemon):
        ready_s = time.monotonic() - t_block_start
        fa_pid, = process_ids('llama-fa')
        assert fa_pid in descendant_ids(pipe.proc.pid)
        devices = [
            check_device(
                asr.proc.pid, asset(cfg, 'asr_binary'),
                expected_fa_mode=spec['fa_mode'],
                manifest=(daemon.manifest_path if daemon else None),
            ),
            check_device(
                fa_pid, asset(cfg, 'fa_binary'),
                expected_fa_mode=spec['fa_mode'],
                manifest=None,
            ),
        ]
        with urllib.request.urlopen(plan['pipeline_url'] + '/health', timeout=5) as resp:
            pipe_health = json.load(resp)
        if bool(pipe_health.get('serial_overlap')) != bool(spec['fa_serial']):
            raise ExperimentError(
                f'Pipeline serial_overlap mismatch: got {pipe_health.get("serial_overlap")}, '
                f'expected {spec["fa_serial"]}'
            )
        expected_policy = spec.get('fa_lock_policy', 'plain')
        if pipe_health.get('fa_lock_policy', 'plain') != expected_policy:
            raise ExperimentError(
                f'Pipeline fa_lock_policy mismatch: got {pipe_health.get("fa_lock_policy")!r}, '
                f'expected {expected_policy!r}'
            )
        durable(block_dir / 'start.json', {
            'block_spec': spec,
            'plan': plan,
            'devices': devices,
            'ready_s': round(ready_s, 4),
            'warmup_order': [Path(p).name for p in warm_paths],
            'sample_order': list(spec['sample_ids']),
            'env_snapshot': sanitize_env_snapshot(plan, cfg, daemon is not None),
            'started_at': started_at,
        })
        print(f'[{spec["block_id"]}] ready in {ready_s:.2f}s (C={spec["concurrency"]}, '
              f'slots={spec["slots"]}, enc={spec["encoder"]}, path={spec["path_mode"]})', flush=True)

        def check_health_and_profile(payload):
            prof = payload['timings'] if is_r0 else payload['asr_profile']
            if ('asr_repeat_period' in prof) != repeat_guard:
                raise ExperimentError('repeat guard mismatch in ASR response')
            guard.check()
            if daemon is not None and daemon.proc.poll() is not None:
                raise ExperimentError('NPU bridge daemon exited unexpectedly')
            if not Path(f'/proc/{fa_pid}').exists():
                raise ExperimentError('FA child process exited unexpectedly')

        write_lock = threading.Lock()
        with (block_dir / 'requests.jsonl').open('x', encoding='utf-8') as out:
            def persist_record(rec):
                with write_lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    out.flush()

            # 1) Disjoint synthetic warmups (serial, excluded from steady-state window)
            for w_idx, w_path in enumerate(warm_paths):
                guard.check()
                req_id = f'{spec["block_id"]}-warm-{w_idx}-{uuid.uuid4().hex[:8]}'
                res = send_audio_request(target_url, w_path, spec['path_mode'], req_id)
                check_health_and_profile(res['response'])
                rec = {
                    'request_id': req_id,
                    'sample_id': None,
                    'warmup_name': Path(w_path).name,
                    'is_warmup': True,
                    'round': spec['round'],
                    'order_index': w_idx,
                    'worker_id': 0,
                    'windows': shapes(w_path),
                    **res,
                }
                warmup_records.append(rec)
                persist_record(rec)

            # 2) Closed-loop formal batch under steady-state monitoring
            work_q = queue.Queue()
            for o_idx, sid in enumerate(spec['sample_ids']):
                work_q.put((o_idx, row_by_id[sid]))

            abort_event = threading.Event()
            worker_errors = []
            err_lock = threading.Lock()
            completed_lock = threading.Lock()
            completed_count = [0]

            def worker_fn(worker_id):
                nonlocal failed_requests, timeout_requests
                while not abort_event.is_set():
                    try:
                        o_idx, row = work_q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        guard.check()
                        req_id = f'{spec["block_id"]}-r{spec["round"]}-i{o_idx:02d}-{uuid.uuid4().hex[:8]}'
                        wav_path = Path(data_dir) / row['audio_filepath']
                        res = send_audio_request(target_url, wav_path, spec['path_mode'], req_id)
                        check_health_and_profile(res['response'])
                        rec = {
                            'request_id': req_id,
                            'sample_id': row['sample_id'],
                            'warmup_name': None,
                            'is_warmup': False,
                            'round': spec['round'],
                            'order_index': o_idx,
                            'worker_id': worker_id,
                            'windows': list(row['windows']),
                            **res,
                        }
                        persist_record(rec)
                        with completed_lock:
                            formal_records.append(rec)
                            completed_count[0] += 1
                            done = completed_count[0]
                        if done % 10 == 0 or done == len(spec['sample_ids']):
                            st = guard.stats()
                            print(
                                f'[{spec["block_id"]}] {done}/{len(spec["sample_ids"])} '
                                f'rss={st["simultaneous_peak_rss_mib"]}MiB '
                                f'free_min={st["min_available_gib"]}GiB '
                                f'gpu_mean={st["gpu_busy_percent"]["mean"]}%',
                                flush=True,
                            )
                    except Exception as exc:
                        abort_event.set()
                        with err_lock:
                            failed_requests += 1
                            if isinstance(exc, TimeoutError) or (
                                isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError)
                            ):
                                timeout_requests += 1
                            worker_errors.append(f'worker {worker_id} idx {o_idx}: {type(exc).__name__}: {exc}')
                        return
                    finally:
                        work_q.task_done()

            guard.steady = True
            try:
                with ThreadPoolExecutor(max_workers=spec['concurrency']) as pool:
                    futs = [pool.submit(worker_fn, wid) for wid in range(spec['concurrency'])]
                    for fut in futs:
                        fut.result()
            finally:
                guard.steady = False

            if worker_errors:
                raise ExperimentError('; '.join(worker_errors))

        guard.check()
        resources = guard.stats()
        steady_series = guard.steady_gpu_busy_series()

    check_idle(cfg['network'])

    assert len(formal_records) == len(spec['sample_ids'])
    first_send_ns = min(r['client_send_ns'] for r in formal_records)
    last_recv_ns = max(r['client_recv_ns'] for r in formal_records)
    batch_wall_s = (last_recv_ns - first_send_ns) / 1e9
    assert batch_wall_s > 0
    throughput_req_per_s = len(formal_records) / batch_wall_s
    output_tokens_total = sum(
        (r['response']['timings'] if is_r0 else r['response']['asr_profile'])['predicted_n']
        for r in formal_records
    )
    output_tokens_per_s = output_tokens_total / batch_wall_s

    durable(block_dir / 'gpu_busy_steady.json', {
        'interval_s': guard_interval_s,
        'samples': steady_series,
    })
    durable(block_dir / 'finish.json', {
        'block_id': spec['block_id'],
        'status': 'completed',
        'warmup_requests': len(warmup_records),
        'formal_requests': len(formal_records),
        'failed_requests': failed_requests,
        'timeout_requests': timeout_requests,
        'first_send_ns': first_send_ns,
        'last_recv_ns': last_recv_ns,
        'batch_wall_s': round(batch_wall_s, 6),
        'throughput_req_per_s': round(throughput_req_per_s, 6),
        'output_tokens_total': output_tokens_total,
        'output_tokens_per_s': round(output_tokens_per_s, 6),
        'resources': resources,
        'exit_codes': [asr.proc.returncode, pipe.proc.returncode],
        'elapsed_s': round(time.monotonic() - t_block_start, 4),
        'finished_at': datetime.now(timezone.utc).isoformat(),
    })
    print(
        f'[{spec["block_id"]}] DONE throughput={throughput_req_per_s:.3f} req/s '
        f'gpu_busy(mean={resources["gpu_busy_percent"]["mean"]}%, peak={resources["gpu_busy_percent"]["peak"]}%) '
        f'rss={resources["simultaneous_peak_rss_mib"]}MiB',
        flush=True,
    )


def summarize_selected_privacy_safe(selected_rows):
    return {
        'count': len(selected_rows),
        'windows_dist': dict(Counter(len(r['windows']) for r in selected_rows)),
        'speakers_covered': len({r['speaker_id'] for r in selected_rows}),
        'duration_bins': dict(Counter(r['duration_bin'] for r in selected_rows)),
        'window_shapes': dict(Counter(w for r in selected_rows for w in r['windows'])),
    }


def main():
    if not __debug__:
        raise RuntimeError('requires Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('stage1', 'gate0', 'stage2', 'c4-ablation', 'fa-lock-ab'), required=True)
    parser.add_argument('--config', default=None)
    parser.add_argument('--run-dir', type=Path, default=None,
                        help='Private output directory under results/ (for fresh run)')
    parser.add_argument('--resume', type=Path, default=None,
                        help='Resume an existing run directory (runs strict offline audit before skipping blocks)')
    parser.add_argument('--slots', type=int, choices=(2, 4), default=4,
                        help='Slot count for --stage gate0 (default: 4)')
    parser.add_argument('--cooldown-s', type=float, default=DEFAULT_COOLDOWN_S,
                        help='Inter-block cooldown seconds outside measurement (default: 3.0)')
    parser.add_argument('--pooled', action='store_true', help='Pooled-only with isolated per-stream KV cleanup')
    parser.add_argument('--dry-run', action='store_true',
                        help='Print frozen plan and dataset stratification summary without starting any models')
    add_repetition_options(parser, default=True)
    args = parser.parse_args()

    if args.pooled and (args.dry_run or not args.repeat_guard or not args.asr_dry):
        parser.error('Pooled execution requires DRY and repeat guard')
    if args.run_dir and args.resume:
        parser.error('Use either --run-dir or --resume, not both')
    if args.cooldown_s < 0:
        parser.error('--cooldown-s must be non-negative')

    cfg = load_config(args.config)
    assert cfg['runtime']['fa_backend'] == 'llama'

    dataset_present = (DATA / 'manifest.jsonl').is_file()
    if args.dry_run:
        if dataset_present:
            rows, manifest_sha = load_verified_manifest(DATA, MANIFEST_SHA, verify_wavs=True)
            selected_40 = select_stratified_40(rows, seed=SAMPLE_SEED)
            selected = select_gate0_8(selected_40) if args.stage == 'gate0' else selected_40
            specs = build_stage_plan(args.stage, selected, gate0_slots=args.slots)
            sample_summary = summarize_selected_privacy_safe(selected)
        else:
            manifest_sha = None
            n = 8 if args.stage == 'gate0' else 40
            dummy_rows = [{'sample_id': f'sample_{i:02d}'} for i in range(n)]
            specs = build_stage_plan(args.stage, dummy_rows, gate0_slots=args.slots)
            sample_summary = {'dataset_present': False, 'planned_samples': n}

        dry_blocks = [
            {k: v for k, v in spec.items() if k != 'sample_ids'}
            for spec in specs
        ]
        print(json.dumps({
            'dry_run': True,
            'stage': args.stage,
            'config': Path(cfg['_file']).name,
            'repeat_guard': args.repeat_guard,
            'asr_dry': args.asr_dry,
            'guard_interval_s': GUARD_INTERVAL_S,
            'rss_limit_gib': RSS_LIMIT_BYTES / 1024**3,
            'host_available_floor_gib': 8.0,
            'cooldown_s': args.cooldown_s,
            'dataset_present': dataset_present,
            'manifest_sha256_verified': manifest_sha == MANIFEST_SHA if manifest_sha else False,
            'sample_summary': sample_summary,
            'total_blocks': len(dry_blocks),
            'total_formal_requests': sum(b['expected_requests'] for b in dry_blocks),
            'blocks': dry_blocks,
        }, ensure_ascii=False, indent=2))
        return

    os.umask(0o077)
    validate(cfg)
    rows, manifest_sha = load_verified_manifest(DATA, MANIFEST_SHA, verify_wavs=True)
    assert all(p.is_file() and shapes(p) for p in WARM)
    selected_40 = select_stratified_40(rows, seed=SAMPLE_SEED)
    selected = select_gate0_8(selected_40) if args.stage == 'gate0' else selected_40
    row_by_id = {r['sample_id']: r for r in selected}
    specs = build_stage_plan(args.stage, selected, gate0_slots=args.slots)
    current_hashes = collect_asset_hashes(cfg, DATA, WARM)
    if args.pooled:
        specs = pooled_setup(specs, current_hashes)

    if args.resume:
        run_dir = args.resume.resolve()
        assert run_dir.is_relative_to(ROOT / 'results'), 'run_dir must be under results/'
        setup_path = run_dir / 'setup.json'
        if not setup_path.is_file():
            raise ExperimentError(f'Missing setup.json in resume dir: {run_dir}')
        setup_info = json.loads(setup_path.read_text(encoding='utf-8'))
        if setup_info['stage'] != args.stage:
            raise ExperimentError(f'Resume stage mismatch: dir has {setup_info["stage"]}, requested {args.stage}')
        if setup_info['manifest_sha256'] != manifest_sha:
            raise ExperimentError('Resume manifest SHA-256 mismatch')
        if setup_info['repeat_guard'] != args.repeat_guard or setup_info['asr_dry'] != args.asr_dry:
            raise ExperimentError('Resume repetition control flags mismatch')
        if [b['block_id'] for b in setup_info['blocks']] != [b['block_id'] for b in specs]:
            raise ExperimentError('Resume block schedule mismatch')
        if setup_info['sha256'] != current_hashes:
            changed = [k for k in set(setup_info['sha256']) | set(current_hashes)
                       if setup_info['sha256'].get(k) != current_hashes.get(k)]
            raise ExperimentError(f'Refusing resume: asset SHA-256 changed since initial run: {changed}')
    else:
        if args.run_dir is None:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            run_dir = (ROOT / 'results/concurrency-attribution' / f'{args.stage}-{stamp}').resolve()
        else:
            run_dir = args.run_dir.resolve()
        assert run_dir.is_relative_to(ROOT / 'results'), 'run_dir must be under results/'
        run_dir.mkdir(parents=True, exist_ok=False)
        setup_info = {
            'schema_version': 1,
            'stage': args.stage,
            'slots': args.slots if args.stage == 'gate0' else (1 if args.stage == 'stage1' else 4),
            'manifest_sha256': manifest_sha,
            'sample_seed': SAMPLE_SEED,
            'repeat_guard': args.repeat_guard,
            'asr_dry': args.asr_dry,
            'guard_interval_s': GUARD_INTERVAL_S,
            'rss_limit_bytes': RSS_LIMIT_BYTES,
            'cooldown_s': args.cooldown_s,
            'config': cfg,
            'sha256': current_hashes,
            'warmup_files': [
                {'name': p.name, 'path': str(p), 'sha256': sha(p), 'windows': shapes(p)}
                for p in WARM
            ],
            'selected_samples': [
                {
                    'sample_id': r['sample_id'],
                    'speaker_id': r['speaker_id'],
                    'audio_filepath': r['audio_filepath'],
                    'sha256': r['sha256'],
                    'duration_s': r['duration_s'],
                    'duration_bin': r['duration_bin'],
                    'num_frames': r['num_frames'],
                    'windows': list(r['windows']),
                }
                for r in selected
            ],
            'blocks': specs,
            'created_at': datetime.now(timezone.utc).isoformat(),
        }
        durable(run_dir / 'setup.json', setup_info)

    for idx, spec in enumerate(specs):
        block_dir = run_dir / spec['block_id']
        if args.resume and should_skip_resumed_block(block_dir, spec, setup_info, verify_assets=True, data_dir=DATA):
            print(f'[resume] verified & skipping {spec["block_id"]}', flush=True)
            continue
        run_block(
            cfg, block_dir, spec, row_by_id, setup_info,
            data_dir=DATA, warm_paths=WARM,
            guard_interval_s=GUARD_INTERVAL_S,
            rss_limit_bytes=RSS_LIMIT_BYTES,
        )
        if args.pooled:
            from audit_concurrency_attribution import audit_block, load_reference_texts
            audit_block(block_dir, spec, setup_info, verify_assets=False, ref_texts=load_reference_texts())
            print('AUDIT OK', block_dir.name, flush=True)
        if args.cooldown_s > 0 and idx + 1 < len(specs):
            time.sleep(args.cooldown_s)

    print(f'[ALL BLOCKS COMPLETE] stage={args.stage} run_dir={run_dir}', flush=True)


if __name__ == '__main__':
    def _stop(signum, frame):
        raise SystemExit(128 + signum)
    for _sig in (signal.SIGTERM, signal.SIGINT, getattr(signal, 'SIGHUP', None)):
        if _sig is not None:
            signal.signal(_sig, _stop)
    try:
        main()
    except ExperimentError as exc:
        print(json.dumps({'error': str(exc)}), file=sys.stderr)
        sys.exit(1)
