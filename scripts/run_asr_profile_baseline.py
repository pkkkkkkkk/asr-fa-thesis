#!/usr/bin/env python3
"""ASR stage timing and closed-loop C=1/2/4 baselines; sanitized output only."""
import argparse
import concurrent.futures
from contextlib import contextmanager
import datetime
import json
import os
from pathlib import Path
import random
import signal
import statistics
import sys
import time
import urllib.request
import uuid

from project_config import load_config, asset, runtime_env, asr_command
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import phase2_pipeline as pipeline_api
from run_placement_ab import (ManagedProcess, MemoryGuard, ExperimentError,
                              available_bytes, process_ids, descendant_ids,
                              assert_ports_free, wait_ready, percentile)

CONFIG = load_config()
ASR_URL = f"http://{CONFIG['network']['host']}:{CONFIG['network']['asr_port']}"
PIPE_URL = f"http://{CONFIG['network']['host']}:{CONFIG['network']['pipeline_port']}"
PROFILE_KEYS = ('audio_preprocess_ms', 'input_prepare_ms', 'audio_encode_ms', 'queue_ms',
                'text_prefill_wall_ms', 'prompt_ms', 'predicted_ms', 'prompt_n', 'predicted_n', 'cache_n')


def command(binary, slots):
    return asr_command(CONFIG, slots=slots, binary=binary, no_cache_prompt=True)


@contextmanager
def services(binary, slots):
    if process_ids('llama-server') or process_ids('qwen3-asr-cli'):
        raise ExperimentError('existing model process; refusing another instance')
    assert_ports_free((CONFIG['network']['asr_port'], CONFIG['network']['pipeline_port']))
    if available_bytes() < 8 * 1024**3:
        raise ExperimentError('less than 8 GiB available before startup')
    asr = pipe = None
    children = set()
    try:
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = str(binary.parent) + ':' + env.get('LD_LIBRARY_PATH', '')
        asr = ManagedProcess(command(binary, slots), env=env)
        # FA must load its own GGML libraries, not the ASR build's libraries.
        env = os.environ.copy()
        env['FA_COMPUTE_MODE'] = 'both'
        env.update(runtime_env(CONFIG))
        for key in ('FA_DEBUG_CLASSES', 'FA_DEBUG_MEL', 'FA_DEBUG_FEATURES'):
            env.pop(key, None)
        pipe = ManagedProcess([sys.executable, CONFIG['paths']['pipeline_script'],
                               '--config', CONFIG['_file'], '--host', CONFIG['network']['host'],
                               '--port', str(CONFIG['network']['pipeline_port']), '--asr-url', ASR_URL], env=env)
        with MemoryGuard(asr, pipe) as guard:
            wait_ready(ASR_URL, asr, guard)
            wait_ready(PIPE_URL, pipe, guard, ASR_URL)
            children = descendant_ids(pipe.proc.pid) - {pipe.proc.pid}
            if asr.offloaded_layers != [29, 29] or pipe.fa_compute_mode != 'gpu_both':
                raise ExperimentError('expected all-GPU placement was not confirmed')
            with urllib.request.urlopen(ASR_URL + '/props', timeout=5) as response:
                props = json.load(response)
            if props['total_slots'] != slots or props['default_generation_settings']['n_ctx'] != CONFIG['runtime']['context_per_slot']:
                raise ExperimentError('runtime slot count/context size mismatch')
            yield guard
    finally:
        errors = []
        for child in (asr, pipe):
            if child is not None:
                try:
                    child.stop()
                except ExperimentError as exc:
                    errors.append(str(exc))
        remaining = [pid for pid in children if Path(f'/proc/{pid}').exists()]
        if remaining:
            errors.append(f'owned child processes remain: {remaining}')
        if errors:
            raise ExperimentError('; '.join(errors))


def request(path, workload, require_profile=True):
    boundary = '----ProfileBaseline' + uuid.uuid4().hex
    field = 'file' if workload == 'asr' else 'audio'
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
            'filename="sample.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += path.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
    url = ASR_URL + '/v1/audio/transcriptions' if workload == 'asr' else PIPE_URL + '/pipeline'
    req = urllib.request.Request(url, data=body,
                                 headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = json.load(response)
    wall = time.perf_counter() - start
    if workload == 'asr':
        text = pipeline_api.extract_transcript(payload.get('text', ''))
        language = pipeline_api.detect_language(payload.get('text', ''))
        profile = payload.get('timings', {})
        words = ()
        timing = {'total_s': wall, 'asr_s': wall}
    else:
        if not payload.get('success') or not payload.get('words'):
            raise ExperimentError('pipeline failed or returned empty alignment')
        text, language = payload.get('text', ''), payload.get('language', '')
        words = tuple((word['word'], word['start'], word['end']) for word in payload['words'])
        profile = payload.get('asr_profile', {})
        timing = payload['timing']
    if not text:
        raise ExperimentError('empty transcript')
    numeric = {key: profile[key] for key in PROFILE_KEYS if key in profile}
    if require_profile:
        if set(numeric) != set(PROFILE_KEYS):
            raise ExperimentError('ASR profile fields missing')
        if numeric['audio_preprocess_ms'] <= 0 or numeric['audio_encode_ms'] <= 0:
            raise ExperimentError('audio stage was not executed; possible audio cache hit')
        if numeric['cache_n'] != 0:
            raise ExperimentError('prompt cache hit despite disabled prompt caching')
        if abs(numeric['prompt_ms'] - numeric['audio_encode_ms'] - numeric['text_prefill_wall_ms']) > 0.01:
            raise ExperimentError('prompt timing decomposition mismatch')
    stage_sum_ms = sum(numeric.get(k, 0) for k in
                       ('input_prepare_ms', 'queue_ms', 'prompt_ms', 'predicted_ms'))
    timing = {**timing, 'client_wall_s': round(wall, 6),
              'asr_other_wall_s': round(max(0, timing['asr_s'] - stage_sum_ms / 1000), 6)}
    return (text, language, words), {'timing': timing, 'asr_profile': numeric}


def stats(values):
    return {'mean': round(statistics.mean(values), 6),
            'median': round(statistics.median(values), 6),
            'p95': round(percentile(values, .95), 6)}


def checkpoint(path, result, records, runs, status):
    state = {**result, 'status': status, 'runs': runs, 'numeric_request_records': records}
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def main():
    global CONFIG, ASR_URL, PIPE_URL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config')
    ap.add_argument('--audio-dir', type=Path)
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--probe', action='store_true', help='4 clips, 1 round before the full baseline')
    ap.add_argument('--resume', type=Path, help='resume completed numeric batches from a checkpoint')
    args = ap.parse_args()
    CONFIG = load_config(args.config)
    ASR_URL = f"http://{CONFIG['network']['host']}:{CONFIG['network']['asr_port']}"
    PIPE_URL = f"http://{CONFIG['network']['host']}:{CONFIG['network']['pipeline_port']}"
    output_dir = args.output_dir or asset(CONFIG, 'results_dir') / 'asr-profile'
    if args.probe:
        args.samples, args.rounds = 4, 1
    binary = asset(CONFIG, 'asr_binary')
    old_binary = asset(CONFIG, 'original_asr_binary')
    conditions = [(workload, c) for workload in ('asr', 'pipeline') for c in (1, 2, 4)]
    metadata = {'samples': args.samples, 'rounds': args.rounds, 'warmups': 2,
                'conditions': conditions, 'slots': 4, 'context_total': 4 * CONFIG['runtime']['context_per_slot'],
                'context_per_slot': CONFIG['runtime']['context_per_slot'], 'config': CONFIG['_file'],
                'asr_command': command(binary, 4), 'fa_compute_mode': 'both',
                'load_model': 'closed loop; one persistent ASR+FA pair; prompt caching disabled and cache_n checked zero',
                'cooldown_between_conditions_s': 3,
                'timing_scope': 'wall-clock stages; prefill excludes own audio encode but includes interleaved server work',
                'audio_preprocess_scope': 'mel plus padding/normalization inside audio preprocessor',
                'privacy': 'audio/transcript stay local; only numeric request records and aggregate consistency saved'}
    if args.dry_run:
        print(json.dumps(metadata, indent=2))
        return
    clips = sorted((args.audio_dir or asset(CONFIG, 'audio_dir')).glob('real_*_16k.wav'))
    if args.samples < 4 or args.rounds < 1 or len(clips) < args.samples + 2:
        raise ExperimentError('invalid sample/round count or not enough disjoint warmups')
    measured, warmup = clips[:args.samples], clips[args.samples:args.samples + 2]
    output_dir.mkdir(parents=True, exist_ok=True)
    recovered = None
    if args.resume:
        recovered = json.loads(args.resume.read_text(encoding='utf-8'))
        if recovered['status'] == 'complete':
            raise ExperimentError('checkpoint is already complete')
        for key in ('samples', 'rounds', 'slots', 'asr_command', 'load_model'):
            if recovered['metadata'][key] != metadata[key]:
                raise ExperimentError('checkpoint parameters differ from this run')
    # Compare original/profiled builds on the same fresh-process single-slot inputs.
    validation = {}
    for name, executable in ([] if recovered else [('original', old_binary), ('profiled', binary)]):
        with services(executable, 1) as guard:
            for path in warmup:
                request(path, 'asr', require_profile=name == 'profiled')
            values = []
            for index in (0, args.samples // 2, args.samples - 1):
                canonical, row = request(measured[index], 'asr', require_profile=name == 'profiled')
                guard.check()
                values.append(canonical[:2])
            validation[name] = values
    exact = (recovered['instrumentation_validation']['asr_exact'] if recovered else
             sum(a == b for a, b in zip(validation['original'], validation['profiled'])))
    if exact != 3:
        raise ExperimentError('instrumentation output comparison failed')
    result = {'metadata': metadata, 'instrumentation_validation': {'requests': 3, 'asr_exact': exact}}
    print(json.dumps({'validation_asr_exact': exact, 'validation_requests': 3}), flush=True)
    if args.validate_only:
        return
    records = recovered['numeric_request_records'] if recovered else []
    runs = recovered['runs'] if recovered else []
    sensitive = {}
    completed = {(run['round'], run['condition']) for run in runs}
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    checkpoint_path = args.resume or output_dir / f'asr-profile-checkpoint-{stamp}.json'
    if recovered:
        metadata['resumed_from'] = str(args.resume)
    checkpoint(checkpoint_path, result, records, runs, 'starting')
    with services(binary, 4) as guard:
        for r in range(args.rounds):
            order = conditions if r % 2 == 0 else list(reversed(conditions))
            sample_order = list(range(args.samples))
            random.Random(1234 + r).shuffle(sample_order)
            for workload, concurrency in order:
                condition = f'{workload}_c{concurrency}'
                if (r + 1, condition) in completed:
                    continue
                guard.steady = False
                guard.history.clear()
                guard.min_available = available_bytes()
                guard.peak_rss = guard.peak_gpu_busy = 0
                for path in warmup:
                    request(path, workload)
                guard.steady = True
                start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    futures = {pool.submit(request, measured[i], workload): i for i in sample_order}
                    for future in concurrent.futures.as_completed(futures):
                        canonical, row = future.result()
                        guard.check()
                        index = futures[future]
                        sensitive.setdefault((r, index, workload), {})[concurrency] = canonical
                        records.append({'condition': condition, 'round': r + 1, 'sample_id': index + 1, **row})
                wall = time.perf_counter() - start
                guard.check()
                run = {'condition': condition, 'round': r + 1, 'requests': args.samples,
                       'batch_wall_s': round(wall, 6), 'requests_per_s': round(args.samples / wall, 6),
                       **guard.stats()}
                runs.append(run)
                checkpoint(checkpoint_path, result, records, runs, 'running')
                print(json.dumps(run), flush=True)
                guard.steady = False
                time.sleep(3)
    summary = {}
    for workload, concurrency in conditions:
        condition = f'{workload}_c{concurrency}'
        selected = [row for row in records if row['condition'] == condition]
        condition_runs = [run for run in runs if run['condition'] == condition]
        keys = sorted(set.intersection(*(set(row['timing']) for row in selected)))
        metric = {'requests': len(selected), 'timing': {k: stats([row['timing'][k] for row in selected]) for k in keys},
                  'asr_profile_ms_or_tokens': {k: stats([row['asr_profile'][k] for row in selected]) for k in PROFILE_KEYS},
                  'requests_per_s': round(len(selected) / sum(run['batch_wall_s'] for run in condition_runs), 6),
                  'output_tokens_per_s': round(sum(row['asr_profile']['predicted_n'] for row in selected) /
                                               sum(run['batch_wall_s'] for run in condition_runs), 6)}
        summary[condition] = metric
    consistency = {}
    for workload in ('asr', 'pipeline'):
        for c in (2, 4):
            pairs = [(values[1], values[c]) for (r, i, kind), values in sensitive.items()
                     if kind == workload and 1 in values and c in values]
            equal = [(a, b) for a, b in pairs if a[:2] == b[:2]]
            consistency[f'{workload}_c1_vs_c{c}'] = {
                'paired_requests': len(pairs), 'expected_pairs': args.samples * args.rounds,
                'asr_exact': len(equal),
                'fa_exact_given_same_asr': sum(a[2] == b[2] for a, b in equal) if workload == 'pipeline' else None}
    result.update(summary=summary, consistency=consistency, runs=runs, numeric_request_records=records)
    prefix = 'asr-profile-probe-' if args.probe else 'asr-profile-concurrency-'
    output = output_dir / (prefix + stamp + '.json')
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    checkpoint(checkpoint_path, result, records, runs, 'complete')
    print(json.dumps({'output': str(output), 'summary': summary, 'consistency': consistency}), flush=True)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        main()
    except Exception as exc:
        message = str(exc) if isinstance(exc, ExperimentError) else type(exc).__name__
        print(json.dumps({'error': message}), file=sys.stderr)
        sys.exit(1)
