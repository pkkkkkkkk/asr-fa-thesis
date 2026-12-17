#!/usr/bin/env python3
"""Serial, single-request ASR/FA placement A/B. Keep audio/text on this host only.

Only timing/resource records and aggregate consistency counts are persisted.
Each mode/round uses a fresh ASR and FA process; warmup clips are disjoint
from measured clips, and every measured clip is sent once per process.
"""
import argparse
import collections
import concurrent.futures
import datetime
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

from project_config import load_config, asset, runtime_env, asr_command


class ExperimentError(RuntimeError):
    """Messages in this class contain operational metadata only."""


def available_bytes():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise ExperimentError('MemAvailable is unavailable')


def process_ids(name):
    found = []
    for directory in Path('/proc').glob('[0-9]*'):
        try:
            if (directory / 'comm').read_text().strip() == name:
                found.append(int(directory.name))
        except OSError:
            pass
    return found


def descendant_ids(pid):
    result = {pid}
    try:
        children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
    except OSError:
        children = []
    for child in children:
        result.update(descendant_ids(int(child)))
    return result


def rss_bytes(pids):
    total = 0
    for pid in pids:
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    total += int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
    return total


def assert_ports_free(ports):
    for port in ports:
        try:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(('127.0.0.1', port))
        except OSError:
            raise ExperimentError(f'temporary port {port} is already in use') from None


class ManagedProcess:
    def __init__(self, command, env=None, log=None):
        self.log = log
        self.offloaded_layers = None
        self.fa_compute_mode = None
        self.proc = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, text=True,
                                     errors='replace', env=env)
        # Only explicit benchmark callers supply a private log. Stderr can contain text.
        self.reader = threading.Thread(target=self._drain, daemon=True)
        self.reader.start()

    def _drain(self):
        for line in self.proc.stderr:
            if self.log is not None:
                self.log.write(line)
            match = re.search(r'offloaded (\d+)/(\d+) layers to GPU', line)
            if match:
                self.offloaded_layers = [int(value) for value in match.groups()]
            match = re.search(r'\[fa\] compute mode: (cpu|gpu_encoder|gpu_decoder|gpu_both) \(', line)
            if match:
                self.fa_compute_mode = match.group(1)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                raise ExperimentError(f'process {self.proc.pid} did not exit after SIGTERM; no next mode will start') from None
        else:
            self.proc.wait()
        self.reader.join(timeout=2)


class MemoryGuard:
    def __init__(self, asr, pipeline):
        self.asr, self.pipeline = asr, pipeline
        self.stopped = threading.Event()
        self.failure = None
        self.min_available = available_bytes()
        self.peak_rss = 0
        self.peak_gpu_busy = 0
        self.steady = False
        self.history = collections.deque(maxlen=6)
        self.thread = threading.Thread(target=self._monitor, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def _monitor(self):
        gpu_paths = glob.glob('/sys/class/drm/card*/device/gpu_busy_percent')
        while not self.stopped.is_set():
            try:
                available = available_bytes()
                pids = descendant_ids(self.asr.proc.pid) | descendant_ids(self.pipeline.proc.pid)
                rss = rss_bytes(pids)
                self.min_available = min(self.min_available, available)
                self.peak_rss = max(self.peak_rss, rss)
                for path in gpu_paths:
                    try:
                        self.peak_gpu_busy = max(self.peak_gpu_busy, int(Path(path).read_text()))
                    except (OSError, ValueError):
                        pass
                if available < 8 * 1024**3:
                    self.failure = 'available memory fell below 8 GiB'
                if self.steady:
                    self.history.append(rss)
                    if (len(self.history) == 6
                            and all(b > a + 16 * 1024**2 for a, b in zip(self.history, list(self.history)[1:]))
                            and self.history[-1] - self.history[0] > 128 * 1024**2):
                        self.failure = 'sustained RSS growth after warmup'
                if self.failure:
                    if self.asr.proc.poll() is None:
                        self.asr.proc.terminate()
                    return
            except OSError:
                pass
            self.stopped.wait(1)

    def check(self):
        if self.failure:
            raise ExperimentError(self.failure)

    def stats(self):
        return {'min_available_gib': round(self.min_available / 1024**3, 3),
                'peak_process_rss_mib': round(self.peak_rss / 1024**2, 1),
                'peak_gpu_busy_percent': self.peak_gpu_busy}

    def __exit__(self, *exc):
        self.stopped.set()
        self.thread.join(timeout=3)


def wait_ready(url, process, guard, expected_asr=None):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        guard.check()
        if process.proc.poll() is not None:
            raise ExperimentError(f'child process exited with code {process.proc.returncode}')
        try:
            with urllib.request.urlopen(url + '/health', timeout=2) as response:
                payload = json.load(response)
            if (payload.get('status') == 'ok'
                    and (expected_asr is None or (payload.get('fa_ready')
                                                 and payload.get('asr_url') == expected_asr))):
                return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise ExperimentError('service readiness timed out')


def pipeline_request(path, url):
    boundary = '----PlacementAB' + uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; '
            'filename="sample.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += path.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
    request = urllib.request.Request(url + '/pipeline', data=body,
                                    headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=45) as response:
        payload = json.load(response)
    if not payload.get('success'):
        raise ExperimentError('pipeline returned success=false')
    if not payload.get('text') or not payload.get('words'):
        raise ExperimentError('pipeline returned an empty transcript or alignment')
    return payload, time.perf_counter() - start


def guarded_request(pool, path, url, guard):
    future = pool.submit(pipeline_request, path, url)
    while True:
        guard.check()
        try:
            return future.result(timeout=0.25)
        except concurrent.futures.TimeoutError:
            if future.done():
                raise


def canonical(payload):
    # Sensitive values stay in RAM only; callers persist aggregate counts only.
    return (payload.get('text', ''), payload.get('language', ''),
            tuple((word['word'], word['start'], word['end']) for word in payload.get('words', [])))


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    return values[lower] + (values[math.ceil(position)] - values[lower]) * (position - lower)


def summarize_pair(records, comparisons, mode_a='A', mode_b='B'):
    result = {'modes': {}, 'consistency': {}}
    for mode in (mode_a, mode_b):
        selected = [record for record in records if record['mode'] == mode]
        result['modes'][mode] = {'requests': len(selected)}
        for key in ('client_wall_s', 'total_s', 'asr_s', 'fa_encode_s', 'fa_decode_s'):
            values = [record[key] for record in selected]
            result['modes'][mode][key] = {
                'median': round(statistics.median(values), 4),
                'p95': round(percentile(values, 0.95), 4),
                'mean': round(statistics.mean(values), 4),
                'sum': round(sum(values), 4),
            }
    pairs = [(entry[mode_a], entry[mode_b]) for entry in comparisons.values()
             if mode_a in entry and mode_b in entry]
    equal_asr = [(a, b) for a, b in pairs if a[:2] == b[:2]]
    matching_words = [(a, b) for a, b in equal_asr if [x[0] for x in a[2]] == [x[0] for x in b[2]]]
    deltas = [max(abs(wa[1] - wb[1]), abs(wa[2] - wb[2])) * 1000
              for a, b in matching_words for wa, wb in zip(a[2], b[2])]
    result['consistency'] = {
        'paired_requests': len(pairs),
        'asr_exact_requests': len(equal_asr),
        'fa_exact_requests_given_same_asr': sum(a[2] == b[2] for a, b in equal_asr),
        'word_timestamp_pairs_compared': len(deltas),
        'word_timestamp_pairs_within_80ms': sum(value <= 80.0001 for value in deltas),
        'max_boundary_difference_ms_given_same_words': round(max(deltas), 3) if deltas else None,
        'note': 'A/B consistency only; no ground-truth accuracy was evaluated',
    }
    result['A_over_B_total_time_ratio'] = round(
        result['modes'][mode_a]['total_s']['sum'] / result['modes'][mode_b]['total_s']['sum'], 4)
    same_text_keys = {key for key, pair in comparisons.items()
                      if mode_a in pair and mode_b in pair and pair[mode_a][:2] == pair[mode_b][:2]}
    same_text_totals = {mode: sum(record['total_s'] for record in records
                                 if record['mode'] == mode and (record['round'] - 1, record['sample_id'] - 1) in same_text_keys)
                        for mode in (mode_a, mode_b)}
    result['same_asr_A_over_B_total_time_ratio'] = (
        round(same_text_totals[mode_a] / same_text_totals[mode_b], 4) if same_text_totals[mode_b] else None)
    result['within_mode_repeat_consistency'] = {}
    for mode in (mode_a, mode_b):
        groups = collections.defaultdict(list)
        for (_, sample_index), pair in comparisons.items():
            if mode in pair:
                groups[sample_index].append(pair[mode])
        repeated = [values for values in groups.values() if len(values) > 1]
        stable_asr = [values for values in repeated if len({value[:2] for value in values}) == 1]
        result['within_mode_repeat_consistency'][mode] = {
            'sample_groups_with_repeats': len(repeated),
            'asr_exact_across_all_repeats': len(stable_asr),
            'fa_exact_across_all_repeats_given_same_asr': sum(len(set(values)) == 1 for values in stable_asr),
        }
    return result


def summarize(records, comparisons):
    modes = list(dict.fromkeys(row['mode'] for row in records))
    if set(modes) == {'A', 'B'}:
        return summarize_pair(records, comparisons)
    result = {'modes': {}, 'within_mode_repeat_consistency': {}, 'pairwise_comparisons': []}
    for index, mode_a in enumerate(modes):
        for mode_b in modes[index + 1:]:
            pair = summarize_pair(records, comparisons, mode_a, mode_b)
            result['modes'].update(pair.pop('modes'))
            result['within_mode_repeat_consistency'].update(pair.pop('within_mode_repeat_consistency'))
            result['pairwise_comparisons'].append({'mode_a': mode_a, 'mode_b': mode_b, **pair})
    return result


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config')
    selected, _ = pre.parse_known_args()
    config = load_config(selected.config)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=config['_file'])
    parser.add_argument('--audio-dir', type=Path, default=asset(config, 'audio_dir'))
    parser.add_argument('--pattern', default='real_*_16k.wav')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--asr-port', type=int, default=config['network']['asr_port'])
    parser.add_argument('--pipeline-port', type=int, default=config['network']['pipeline_port'])
    parser.add_argument('--asr-ngl-a', type=int, default=0)
    parser.add_argument('--asr-ngl-b', type=int, default=99)
    parser.add_argument('--asr-ngl-scan',
                        help='comma-separated layer counts; scans all counts with FA fixed to both')
    fa_modes = ('cpu', 'gpu_encoder', 'gpu_decoder', 'both')
    parser.add_argument('--fa-mode-a', choices=fa_modes, default='both')
    parser.add_argument('--fa-mode-b', choices=fa_modes, default='both')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.samples, args.warmups, args.rounds) < 1:
        parser.error('samples, warmups, and rounds must be positive')
    if min(args.asr_ngl_a, args.asr_ngl_b) < 0:
        parser.error('ASR GPU layer counts must be non-negative')
    scan = None
    if args.asr_ngl_scan is not None:
        try:
            scan = [int(value.strip()) for value in args.asr_ngl_scan.split(',')]
        except ValueError:
            parser.error('scan requires comma-separated integer layer counts')
        if len(scan) < 2 or len(set(scan)) != len(scan) or min(scan) < 0:
            parser.error('scan requires at least two distinct non-negative layer counts')
        if args.fa_mode_a != 'both' or args.fa_mode_b != 'both':
            parser.error('ASR layer scans keep FA fixed to both')
    if (args.asr_port == args.pipeline_port
            or any(port < 8090 or port > 65535 or port in {8088, 8765}
                   for port in (args.asr_port, args.pipeline_port))):
        parser.error('use distinct temporary ports >=8090, excluding production ports')
    config['network']['asr_port'] = args.asr_port
    config['network']['pipeline_port'] = args.pipeline_port
    binary = asset(config, 'asr_binary')
    pipeline_script = asset(config, 'pipeline_script')
    model = asset(config, 'asr_model')
    projector = asset(config, 'asr_mmproj')
    asr_url = f"http://{config['network']['host']}:{args.asr_port}"
    pipeline_url = f"http://{config['network']['host']}:{args.pipeline_port}"
    shared = asr_command(config)
    ngl_index = shared.index('-ngl')
    del shared[ngl_index:ngl_index + 2]
    pipeline_command = [sys.executable, str(pipeline_script), '--config', config['_file'],
                        '--host', config['network']['host'], '--port', str(args.pipeline_port), '--asr-url', asr_url]
    layouts = {'A': {'asr_ngl': args.asr_ngl_a, 'fa_compute_mode': args.fa_mode_a},
               'B': {'asr_ngl': args.asr_ngl_b, 'fa_compute_mode': args.fa_mode_b}}
    if scan is not None:
        layouts = {f'ngl_{count}': {'asr_ngl': count, 'fa_compute_mode': 'both'} for count in scan}
    metadata = {'model': model.name, 'asr_url': asr_url, 'pipeline_url': pipeline_url,
                'samples': args.samples, 'warmups_per_mode': args.warmups, 'rounds': args.rounds,
                 'config': config['_file'], 'fa_binary': config['paths']['fa_binary'],
                'concurrency': 1, 'layouts': layouts, 'threads': config['runtime']['asr_threads'],
                'threads_batch': config['runtime']['asr_threads_batch'],
                'context': config['runtime']['context_per_slot'], 'cache_ram_mib': config['runtime']['cache_ram_mib'],
                'temperature': config['runtime']['temperature'], 'seed': config['runtime']['seed'],
                'max_tokens': config['runtime']['max_tokens'],
                'asr_commands': {mode: shared + ['-ngl', str(layout['asr_ngl'])]
                                 for mode, layout in layouts.items()},
                'pipeline_command': pipeline_command,
                'privacy': 'no audio/text/raw responses persisted; aggregate consistency only',
                'experiment': 'asr_layer_scan' if scan is not None else 'pairwise_ab'}
    if args.dry_run:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return
    clips = sorted(args.audio_dir.glob(args.pattern))
    if len(clips) < args.samples + args.warmups:
        raise ExperimentError('not enough disjoint measured and warmup clips')
    measured, warmups = clips[:args.samples], clips[args.samples:args.samples + args.warmups]
    for path in (binary, pipeline_script, model, projector):
        if not path.is_file():
            raise ExperimentError('an experiment executable/script/model is missing')
    records, comparisons, resources = [], {}, []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        for round_index in range(args.rounds):
            order = list(layouts)
            if round_index % 2:
                order.reverse()
            elif round_index > 0 and len(order) > 2:
                offset = round_index % len(order)
                order = order[offset:] + order[:offset]
            sample_order = list(range(args.samples))
            random.Random(1234 + round_index).shuffle(sample_order)
            for mode in order:
                if process_ids('llama-server') or process_ids('qwen3-asr-cli'):
                    raise ExperimentError('an ASR/FA model process already exists; refusing another instance')
                assert_ports_free((args.asr_port, args.pipeline_port))
                if available_bytes() < 8 * 1024**3:
                    raise ExperimentError('less than 8 GiB available before startup')
                asr = pipeline = None
                known_children = set()
                try:
                    layout = layouts[mode]
                    asr = ManagedProcess(shared + ['-ngl', str(layout['asr_ngl'])], env=runtime_env(config, component='asr'))
                    env = runtime_env(config, layout['fa_compute_mode'])
                    for name in ('FA_DEBUG_CLASSES', 'FA_DEBUG_MEL', 'FA_DEBUG_FEATURES'):
                        env.pop(name, None)
                    pipeline = ManagedProcess(pipeline_command, env=env)
                    with MemoryGuard(asr, pipeline) as guard:
                        wait_ready(asr_url, asr, guard)
                        wait_ready(pipeline_url, pipeline, guard, asr_url)
                        layers = asr.offloaded_layers
                        expected_fa = 'gpu_both' if layout['fa_compute_mode'] == 'both' else layout['fa_compute_mode']
                        if not layers or layers[0] != min(layout['asr_ngl'], layers[1]):
                            raise ExperimentError('ASR layer placement was not confirmed by startup metadata')
                        if pipeline.fa_compute_mode != expected_fa:
                            raise ExperimentError('FA compute mode was not confirmed by startup metadata')
                        known_children = descendant_ids(pipeline.proc.pid) - {pipeline.proc.pid}
                        for path in warmups:
                            guarded_request(executor, path, pipeline_url, guard)
                        guard.steady = True
                        for sample_index in sample_order:
                            payload, wall = guarded_request(executor, measured[sample_index], pipeline_url, guard)
                            record = {'round': round_index + 1, 'mode': mode, 'sample_id': sample_index + 1,
                                      'client_wall_s': round(wall, 6), **payload['timing']}
                            records.append(record)
                            comparisons.setdefault((round_index, sample_index), {})[mode] = canonical(payload)
                            print(json.dumps({'progress': len(records), 'round': round_index + 1,
                                              'mode': mode, 'sample_id': sample_index + 1,
                                              'total_s': record['total_s']}), flush=True)
                        guard.check()
                        resources.append({'round': round_index + 1, 'mode': mode,
                                          'offloaded_layers': asr.offloaded_layers,
                                          'fa_compute_mode': pipeline.fa_compute_mode, **guard.stats()})
                finally:
                    # Stop upstream first, so any pending HTTP request is unblocked.
                    errors = []
                    for child in (asr, pipeline):
                        if child is not None:
                            try:
                                child.stop()
                            except ExperimentError as exc:
                                errors.append(str(exc))
                    remaining = [pid for pid in known_children if Path(f'/proc/{pid}').exists()]
                    if remaining:
                        errors.append(f'owned child process(es) remain: {remaining}')
                    if errors:
                        raise ExperimentError('; '.join(errors))
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    result = {'metadata': metadata, 'summary': summarize(records, comparisons),
              'resources': resources, 'timing_records': records}
    prefix = 'placement-scan-' if scan is not None else 'placement-ab-'
    output = args.output or asset(config, 'results_dir') / 'placement' / (
        prefix + datetime.datetime.now().strftime('%Y%m%d-%H%M%S') + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'output': str(output), 'summary': result['summary'], 'resources': resources}), flush=True)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, 'SIGHUP'):
        signal.signal(signal.SIGHUP, stop)
    try:
        main()
    except Exception as exc:
        message = str(exc) if isinstance(exc, ExperimentError) else type(exc).__name__
        print(json.dumps({'error': message}), file=sys.stderr)
        sys.exit(1)
