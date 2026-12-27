#!/usr/bin/env python3
"""Build out-of-tree mtmd NPU async-prefetch engine and run controlled Gates A-E."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

from project_config import ROOT, asr_command, asset, load_config, runtime_env
from run_encoder_real_profile import PRIOR_SELECTION, available, durable, model_processes, native_signatures, sha
from run_encoder_pairfusion import read
from wide_gemm_probe import context

LOCK = ROOT / 'results/.experiment.lock'
BUILD_DIR = ROOT / 'results/build-mtmd-npu'
BENCH_SRC = ROOT / 'scripts/mtmd_async_bench'
BENCH_BUILD = BUILD_DIR / 'bench'
BENCH_BIN = BENCH_BUILD / 'mtmd-async-bench'
SERVER_BIN = BUILD_DIR / 'bin/llama-server'
RESULTS_ROOT = ROOT / 'results/encoder-async-prefetch'
BASELINE_BIN_DIR = ROOT / 'engines/llama.cpp/build/bin'
BASELINE_BUILD_REPORT = ROOT / 'results/build/build-report.json'
MID_DIR = ROOT / 'results/encoder-precision/20261213T123804Z-5df60a'
W2_DIR = ROOT / 'results/encoder-windows/w2-20261214T052532Z-889be9'
PLAN_BASE = ROOT / 'results/encoder-lite12-preempt/l12p-20261213T115909Z-f74af2/private/plan.json'
SERVER_PORT = 8092
MIN_FREE_BYTES = 14 * 1024**3


def baseline_bin_hashes():
    names = [
        'llama-server', 'libmtmd.so', 'libllama.so',
        'libggml.so', 'libggml-base.so', 'libggml-cpu.so', 'libggml-vulkan.so',
    ]
    out = {}
    for name in names:
        p = BASELINE_BIN_DIR / name
        if p.exists():
            out[f'engines/llama.cpp/build/bin/{name}'] = sha(p)
    return out


def check_port_free(port: int):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        if s.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'Port 127.0.0.1:{port} is already in use')


def build_out_of_tree():
    pre_native = native_signatures()
    pre_bins = baseline_bin_hashes()
    t0 = time.monotonic()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    cmake_cfg = [
        'cmake', '-S', str(ROOT / 'engines/llama.cpp'), '-B', str(BUILD_DIR),
        '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_SHARED_LIBS=ON',
        '-DGGML_VULKAN=ON',
        '-DGGML_CPU=ON',
        '-DGGML_NATIVE=ON',
        '-DGGML_CCACHE=OFF',
        '-DGGML_BUILD_TESTS=OFF',
        '-DGGML_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_TESTS=OFF',
        '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_SERVER=ON',
        '-DLLAMA_BUILD_UI=OFF',
        '-DLLAMA_USE_PREBUILT_UI=OFF',
    ]
    subprocess.run(cmake_cfg, check=True)
    subprocess.run(
        ['cmake', '--build', str(BUILD_DIR), '--target', 'mtmd', 'llama-server', 'llama-mtmd-cli', '-j', '8'],
        check=True,
    )

    BENCH_BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        'cmake', '-S', str(BENCH_SRC), '-B', str(BENCH_BUILD),
        '-DCMAKE_BUILD_TYPE=Release',
        f'-DNPU_ENGINE_BIN={BUILD_DIR / "bin"}',
    ], check=True)
    subprocess.run(['cmake', '--build', str(BENCH_BUILD), '-j', '4'], check=True)

    post_native = native_signatures()
    post_bins = baseline_bin_hashes()
    assert pre_native == post_native, 'Baseline native_signatures changed during out-of-tree build!'
    assert pre_bins == post_bins, 'Baseline engines/llama.cpp/build/bin changed during out-of-tree build!'

    if BASELINE_BUILD_REPORT.exists():
        rep = read(BASELINE_BUILD_REPORT)
        if 'artifacts' in rep and 'engines/llama.cpp/build/bin/llama-server' in rep['artifacts']:
            assert post_bins['engines/llama.cpp/build/bin/llama-server'] == rep['artifacts']['engines/llama.cpp/build/bin/llama-server']

    meta = {
        'built_at': datetime.now(timezone.utc).isoformat(),
        'elapsed_s': round(time.monotonic() - t0, 3),
        'out_of_tree_dir': str(BUILD_DIR),
        'binaries': {
            'libmtmd.so': sha(BUILD_DIR / 'bin/libmtmd.so'),
            'libllama.so': sha(BUILD_DIR / 'bin/libllama.so'),
            'llama-server': sha(SERVER_BIN),
            'llama-mtmd-cli': sha(BUILD_DIR / 'bin/llama-mtmd-cli'),
            'mtmd-async-bench': sha(BENCH_BIN),
        },
        'baseline_preserved': True,
        'baseline_native_signatures': post_native,
        'baseline_bin_hashes': post_bins,
    }
    durable(BUILD_DIR / 'build-meta.json', meta)
    print(f'[build] OK in {meta["elapsed_s"]}s; baseline build 100% preserved.', flush=True)
    return meta


def xrt_snapshot(directory: Path, name: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    cmd = [
        '/bin/bash', '-c',
        'set -e; source "$1" >/dev/null; exec xrt-smi examine --batch --device 0000:66:00.1 --report aie-partitions',
        '_', str(ROOT / 'npu/activate_npu.sh'),
    ]
    data = subprocess.check_output(cmd, text=True, timeout=20)
    (directory / f'{name}.txt').write_text(data)
    return data


class BridgeDaemon:
    def __init__(self, npu_runtime_root: Path, runtime_dir: Path, warmup: int = 4, *, variant='midpoint'):
        self.variant = variant
        self.npu_runtime_root = npu_runtime_root
        self.runtime_dir = runtime_dir
        self.warmup = warmup
        self.proc = None
        self.log_file = None
        self.manifest_path = runtime_dir / 'manifest.json'

    def __enter__(self):
        if self.manifest_path.exists() or (self.runtime_dir/'shutdown.json').exists():
            raise FileExistsError('Use a fresh bridge runtime directory')
        try:
            return self._start()
        except BaseException:
            self._shutdown()
            raise

    def _start(self):
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.runtime_dir / 'daemon.log').open('wb')
        py_bin = self.npu_runtime_root / 'ryzen-1.9.0-venv/bin/python'
        cmd = [
            '/bin/bash', '-c',
            'set -e; source "$1" >/dev/null; shift; exec "$@"',
            '_', str(ROOT / 'npu/activate_npu.sh'),
            str(py_bin), '-B',
            str(ROOT / 'scripts/midpoint_npu_bridge.py'),
            '--runtime-dir', str(self.runtime_dir),
            '--w2', str(W2_DIR), '--variant', self.variant,
            '--warmup', str(self.warmup),
        ]
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT / 'scripts') + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=subprocess.STDOUT, env=env)
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f'midpoint_npu_bridge exited early with code {self.proc.returncode}')
            if self.manifest_path.exists():
                try:
                    m = json.loads(self.manifest_path.read_text())
                    if (m.get('status') == 'ready' and m.get('protocol_version') == 2
                            and m.get('variant') == self.variant
                            and m.get('supervisor_pid') == self.proc.pid
                            and len(m.get('workers', {})) == 8):
                        return m
                except (json.JSONDecodeError, OSError):
                    pass
            time.sleep(0.2)
        raise TimeoutError('midpoint_npu_bridge did not become ready within 120s')

    def _shutdown(self):
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    self.proc.wait(timeout=15)
        finally:
            if self.log_file is not None:
                self.log_file.close()

    def __exit__(self, exc_type, exc, tb):
        self._shutdown()
        sd_path = self.runtime_dir / 'shutdown.json'
        if not sd_path.exists():
            raise RuntimeError(f'BridgeDaemon missing shutdown.json in {self.runtime_dir}')
        sd = read(sd_path)
        if (self.proc.returncode != 0 or len(sd.get('exits',{})) != 8
                or any(code!=0 for code in sd['exits'].values()) or not sd.get('after_context_clean')):
            raise RuntimeError(f'Bridge lifecycle check failed in {self.runtime_dir}: {sd}')


def bench_env(manifest_path=None, async_prefetch=None):
    env = dict(os.environ)
    env['GGML_BACKEND_DL_PATH'] = str(BUILD_DIR / 'bin')
    env['GGML_VK_VISIBLE_DEVICES'] = '0'
    env.pop('MTMD_AUDIO_NPU_MANIFEST', None)
    env.pop('MTMD_AUDIO_ASYNC_PREFETCH', None)
    if manifest_path is not None:
        env['MTMD_AUDIO_NPU_MANIFEST'] = str(manifest_path)
    if async_prefetch is not None:
        env['MTMD_AUDIO_ASYNC_PREFETCH'] = '1' if async_prefetch else '0'
    return env


def run_bench_proc(cfg_path: Path, log_path: Path, env: dict, timeout_s: int = 600):
    if available() < 8 * 1024**3:
        raise RuntimeError(f'Insufficient host available RAM before bench: {available() / 1024**3:.2f} GiB')
    t0 = time.monotonic()
    peak_rss = 0
    min_avail = available()
    with log_path.open('wb') as lf:
        p = subprocess.Popen([str(BENCH_BIN), str(cfg_path)], stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            while p.poll() is None:
                min_avail = min(min_avail, available())
                try:
                    for line in Path(f'/proc/{p.pid}/status').read_text().splitlines():
                        if line.startswith('VmRSS:'):
                            peak_rss = max(peak_rss, int(line.split()[1]) * 1024)
                            break
                except OSError:
                    pass
                if time.monotonic() - t0 > timeout_s:
                    raise TimeoutError(f'mtmd-async-bench timed out after {timeout_s}s')
                time.sleep(0.1)
            rc = p.returncode
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=15)
    if rc != 0:
        raise RuntimeError(f'mtmd-async-bench failed with exit code {rc}; see {log_path}')
    return {
        'elapsed_s': round(time.monotonic() - t0, 3),
        'peak_rss_bytes': peak_rss,
        'min_avail_bytes': min_avail,
    }


def http_transcribe(port: int, wav_path: Path):
    boundary = f'----FormBoundary{uuid.uuid4().hex}'
    audio = wav_path.read_bytes()
    parts = [
        f'--{boundary}'.encode(),
        b'Content-Disposition: form-data; name="file"; filename="audio.wav"',
        b'Content-Type: audio/wav',
        b'',
        audio,
        f'--{boundary}--'.encode(),
    ]
    body = b'\r\n'.join(parts)
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/audio/transcriptions',
        data=body,
        headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
    )
    t0 = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode('utf-8'))
    wall_ms = (time.perf_counter_ns() - t0) * 1e-6
    return payload, wall_ms


def run_server_mode(cfg: dict, mode_dir: Path, mode_name: str, dev_items: list, warmup_wav: Path,
                    manifest_path=None, async_prefetch=None, rounds: int = 2):
    mode_dir.mkdir(parents=True, exist_ok=True)
    check_port_free(SERVER_PORT)
    if model_processes():
        raise RuntimeError('Existing model process before llama-server launch')
    subprocess.run(['free', '-g'], check=True)
    if available() < 8 * 1024**3:
        raise RuntimeError('Insufficient available RAM before starting llama-server')

    srv_cfg = json.loads(json.dumps(cfg))
    srv_cfg['paths']['asr_binary'] = str(SERVER_BIN)
    srv_cfg['network']['asr_port'] = SERVER_PORT
    cmd = asr_command(srv_cfg, slots=1, binary=SERVER_BIN, no_cache_prompt=True)
    env = runtime_env(srv_cfg, component='asr')
    env['GGML_BACKEND_DL_PATH'] = str(BUILD_DIR / 'bin')
    env['GGML_VK_VISIBLE_DEVICES'] = '0'
    env.pop('MTMD_AUDIO_NPU_MANIFEST', None)
    env.pop('MTMD_AUDIO_ASYNC_PREFETCH', None)
    if manifest_path is not None:
        env['MTMD_AUDIO_NPU_MANIFEST'] = str(manifest_path)
    if async_prefetch is not None:
        env['MTMD_AUDIO_ASYNC_PREFETCH'] = '1' if async_prefetch else '0'

    log_path = mode_dir / 'llama-server.log'
    calls = []
    peak_rss = 0
    min_avail = available()
    t_start = time.monotonic()
    with log_path.open('wb') as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 90.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'llama-server exited early ({proc.returncode}); see {log_path}')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{SERVER_PORT}/health', timeout=2) as r:
                        if r.status == 200 and json.loads(r.read().decode()).get('status') == 'ok':
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.25)
            if not ready:
                raise TimeoutError('llama-server health timeout')
            startup_s = round(time.monotonic() - t_start, 3)

            # Warmup request (excluded from measured calls)
            http_transcribe(SERVER_PORT, warmup_wav)

            for r_idx in range(rounds):
                order = dev_items if r_idx % 2 == 0 else list(reversed(dev_items))
                for item in order:
                    payload, wall_ms = http_transcribe(SERVER_PORT, Path(item['wav_path']))
                    min_avail = min(min_avail, available())
                    if min_avail < 8 * 1024**3:
                        raise RuntimeError('Host memory reserve breached')
                    try:
                        for line in Path(f'/proc/{proc.pid}/status').read_text().splitlines():
                            if line.startswith('VmRSS:'):
                                peak_rss = max(peak_rss, int(line.split()[1]) * 1024)
                                break
                    except OSError:
                        pass
                    calls.append({
                        'round': r_idx,
                        'case_index': item['case_index'],
                        'id': item['id'],
                        'http_wall_ms': wall_ms,
                        'timings': payload.get('timings', {}),
                        'text': payload.get('text', ''),
                    })
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=10)

    # Parse NPU audio chunk lines from llama-server.log
    log_text = log_path.read_text(errors='replace')
    npu_lines = re.findall(
        r'audio processed in (\d+) ms \(wait=([0-9.]+) ms, npu=([0-9.]+) ms, prefetch_hit=(\d+)\)',
        log_text,
    )
    parsed_chunks = [
        {'chunk_ms': int(a), 'wait_ms': float(b), 'npu_ms': float(c), 'prefetch_hit': int(d)}
        for a, b, c, d in npu_lines
    ]
    res = {
        'mode': mode_name,
        'startup_s': startup_s,
        'peak_rss_bytes': peak_rss,
        'min_avail_bytes': min_avail,
        'rounds': rounds,
        'calls': calls,
        'server_log_npu_chunks_total': len(parsed_chunks),
        'server_log_npu_prefetch_hits_total': sum(c['prefetch_hit'] for c in parsed_chunks),
        'server_log_npu_chunks': parsed_chunks,
    }
    durable(mode_dir / 'server-results.json', res)
    return res


def load_dev_dataset():
    sel = read(PRIOR_SELECTION)
    plan = read(PLAN_BASE)
    reals = [c for c in plan['cases'] if c['cohort'] == 'real']
    selected = sel['selected']
    assert len(selected) == len(reals) == 6
    assert [s['id'] for s in selected] == [r['id'] for r in reals]

    dev_items = []
    for idx, (s, r) in enumerate(zip(selected, reals)):
        wav = Path(s['path'])
        assert sha(wav) == s['sha256'], f'WAV hash mismatch for case {idx}'
        ref_files = []
        win_frames = []
        for w in r['windows']:
            ref_p = MID_DIR / 'private/functional' / (w['key'] + '.candidate.f32')
            assert ref_p.exists(), f'Missing frozen midpoint reference {ref_p}'
            ref_files.append(str(ref_p))
            win_frames.append(w['frames'])
        ref_sha = hashlib.sha256(b''.join(Path(p).read_bytes() for p in ref_files)).hexdigest()
        dev_items.append({
            'case_index': idx,
            'id': s['id'],
            'wav_path': str(wav),
            'wav_sha256': s['sha256'],
            'duration_s': s['duration_s'],
            'window_frames': win_frames,
            'ref_midpoint_files': ref_files,
            'ref_midpoint_sha256': ref_sha,
        })

    warmup_wav = Path(sel['warmup']['path'])
    assert sha(warmup_wav) == sel['warmup']['sha256']
    return dev_items, warmup_wav


def run_all_gates(run_dir: Path, cfg: dict, dataset=None, *, pooled_parity=False):
    # The pooled entry point stops after Gate B. Other gates retain midpoint defaults.
    variant = 'pooled' if pooled_parity else 'midpoint'
    ref_key = f'ref_{variant}_sha256'
    if pooled_parity and dataset is None:
        raise ValueError('Explicit pooled reference dataset required')
    run_dir.mkdir(parents=True, exist_ok=True)
    npu_runtime_root = asset(cfg, 'npu_runtime_root')
    asr_model = str(asset(cfg, 'asr_model'))
    asr_mmproj = str(asset(cfg, 'asr_mmproj'))

    (run_dir / 'xrt').mkdir(parents=True, exist_ok=True)
    assert not model_processes(), f'Existing model processes found: {model_processes()}'
    assert available() >= MIN_FREE_BYTES, f'Available RAM {available()/1024**3:.2f} GiB < 14 GiB'
    assert 'No hardware contexts running' in xrt_snapshot(run_dir / 'xrt', 'initial')
    check_port_free(SERVER_PORT)

    pre_native = native_signatures()
    pre_bins = baseline_bin_hashes()
    dev_items, warmup_wav = load_dev_dataset() if dataset is None else dataset

    meta = {
        'run_id': run_dir.name,
        'started_at': datetime.now(timezone.utc).isoformat(),
        'host_initial_avail_bytes': available(),
        'asr_model': asr_model,
        'asr_mmproj': asr_mmproj,
        'bench_bin': str(BENCH_BIN),
        'bench_bin_sha256': sha(BENCH_BIN),
        'server_bin': str(SERVER_BIN),
        'server_bin_sha256': sha(SERVER_BIN),
        'libmtmd_sha256': sha(BUILD_DIR / 'bin/libmtmd.so'),
        'baseline_native_signatures_pre': pre_native,
        'baseline_bin_hashes_pre': pre_bins,
        'dev_cases_count': len(dev_items),
        'dev_durations_s': [d['duration_s'] for d in dev_items],
        'dev_window_frames': [d['window_frames'] for d in dev_items],
        f'dev_ref_{variant}_sha256s': [d[ref_key] for d in dev_items],
    }
    durable(run_dir / 'run-meta.json', meta)
    # Private mapping kept only inside server results/
    durable(run_dir / 'private-dataset.json', {'dev_items': dev_items, 'warmup_wav': str(warmup_wav)})

    # ------------------------------------------------------------------
    # Gate B: Direct C++ bridge parity vs frozen W5/midpoint references
    # ------------------------------------------------------------------
    print('[Gate B] Running direct C++ bridge parity check...', flush=True)
    gate_b_dir = run_dir / 'gate-b-parity'
    gate_b_dir.mkdir(parents=True, exist_ok=True)
    with BridgeDaemon(npu_runtime_root, gate_b_dir / 'bridge', warmup=4, variant=variant) as manifest:
        parity_cases = []
        for d in dev_items:
            parity_cases.append({
                'id': d['id'],
                'wav_path': d['wav_path'],
                'out_sync': str(gate_b_dir / f'case{d["case_index"]}-sync.f32'),
                'out_async': str(gate_b_dir / f'case{d["case_index"]}-async.f32'),
            })
        p_cfg = {
            'mode': 'parity',
            'model': asr_model,
            'mmproj': asr_mmproj,
            'n_threads': 8,
            'output_json': str(gate_b_dir / 'parity-bench.json'),
            'cases': parity_cases,
        }
        durable(gate_b_dir / 'parity-cfg.json', p_cfg)
        p_res = run_bench_proc(
            gate_b_dir / 'parity-cfg.json',
            gate_b_dir / 'parity-bench.log',
            bench_env(manifest_path=gate_b_dir / 'bridge/manifest.json', async_prefetch=True),
        )
        p_out = read(gate_b_dir / 'parity-bench.json')
        parity_checks = []
        assert len(p_out['results']) == len(dev_items)
        for d, row in zip(dev_items, p_out['results']):
            assert row['id'] == d['id']
            assert row['audio_windows'] == len(d['window_frames'])
            sync_p = Path(gate_b_dir / f'case{d["case_index"]}-sync.f32')
            async_p = Path(gate_b_dir / f'case{d["case_index"]}-async.f32')
            sync_sha = sha(sync_p)
            async_sha = sha(async_p)
            exact_ref = (sync_sha == d[ref_key])
            exact_async = (sync_sha == async_sha and row['async_byte_equal'])
            parity_checks.append({
                'case_index': d['case_index'],
                'audio_windows': row['audio_windows'],
                'window_tokens': row['window_tokens'],
                'async_hits': row['async_hits'],
                'sync_sha256': sync_sha,
                'async_sha256': async_sha,
                ref_key: d[ref_key],
                f'exact_match_frozen_{variant}': exact_ref,
                'exact_match_sync_vs_async': exact_async,
            })
            assert exact_ref, f'Parity mismatch vs frozen {variant} on case {d["case_index"]}'
            assert exact_async, f'Sync vs async mismatch on case {d["case_index"]}'
            assert row['async_hits'] == row['audio_windows'], f'Missing prefetch hits on case {d["case_index"]}'
        durable(gate_b_dir / 'parity-summary.json', {
            'bridge_startup_s': manifest['startup_s'],
            'proc': p_res,
            f'all_exact_frozen_{variant}': all(x[f'exact_match_frozen_{variant}'] for x in parity_checks),
            'all_exact_sync_vs_async': all(x['exact_match_sync_vs_async'] for x in parity_checks),
            'total_windows': sum(x['audio_windows'] for x in parity_checks),
            'total_async_hits': sum(x['async_hits'] for x in parity_checks),
            'checks': parity_checks,
        })
    print(f'[Gate B] PASS: {len(dev_items)} recordings, {sum(len(d["window_frames"]) for d in dev_items)} windows, byte-identical to frozen {variant} and sync==async', flush=True)
    if pooled_parity:
        assert pre_native == native_signatures() and pre_bins == baseline_bin_hashes()
        assert 'No hardware contexts running' in xrt_snapshot(run_dir/'xrt', 'final')
        return

    # ------------------------------------------------------------------
    # Gate C: 4-round counterbalanced 3-mode mtmd_helper_eval_chunks
    # ------------------------------------------------------------------
    print('[Gate C] Running 4-round 3-mode mtmd_helper_eval_chunks benchmark...', flush=True)
    gate_c_dir = run_dir / 'gate-c-mtmd-helper'
    gate_c_dir.mkdir(parents=True, exist_ok=True)

    def make_asr_cfg(out_json: Path, label: str, items: list, warmup_list: list,
                     max_tokens: int = 256, force_serial_sync: bool = False):
        return {
            'mode': 'asr',
            'label': label,
            'model': asr_model,
            'mmproj': asr_mmproj,
            'n_ctx': 4096,
            'n_batch': 2048,
            'n_threads': 8,
            'n_gpu_layers': 99,
            'max_tokens': max_tokens,
            'force_serial_sync': force_serial_sync,
            'output_json': str(out_json),
            'warmup_cases': warmup_list,
            'cases': items,
        }

    gate_c_meta = []
    for r_idx in range(4):
        r_dir = gate_c_dir / f'round-{r_idx}'
        r_dir.mkdir(parents=True, exist_ok=True)
        order = dev_items if r_idx % 2 == 0 else list(reversed(dev_items))
        case_specs = [
            {'id': d['id'], 'group': 'dev', 'repeat': r_idx, 'wav_path': d['wav_path'], 'max_tokens': 256}
            for d in order
        ]
        warmup_spec = [
            {'id': 'warmup-0', 'wav_path': str(warmup_wav), 'max_tokens': 32},
            {'id': 'warmup-1', 'wav_path': str(warmup_wav), 'max_tokens': 32},
        ]

        def run_gpu_round():
            cfg_p = r_dir / 'gpu-sync-cfg.json'
            out_p = r_dir / 'gpu-sync.json'
            durable(cfg_p, make_asr_cfg(out_p, f'r{r_idx}-gpu-sync', case_specs, warmup_spec))
            res = run_bench_proc(cfg_p, r_dir / 'gpu-sync.log', bench_env())
            return {'mode': 'gpu-sync', 'proc': res, 'output': str(out_p)}

        def run_npu_pair():
            pair_meta = []
            npu_order = ('npu-sync', 'npu-async') if r_idx % 2 == 0 else ('npu-async', 'npu-sync')
            with BridgeDaemon(npu_runtime_root, r_dir / 'bridge', warmup=4) as manifest:
                mpath = r_dir / 'bridge/manifest.json'
                for mname in npu_order:
                    cfg_p = r_dir / f'{mname}-cfg.json'
                    out_p = r_dir / f'{mname}.json'
                    durable(cfg_p, make_asr_cfg(out_p, f'r{r_idx}-{mname}', case_specs, warmup_spec))
                    res = run_bench_proc(
                        cfg_p,
                        r_dir / f'{mname}.log',
                        bench_env(manifest_path=mpath, async_prefetch=(mname == 'npu-async')),
                    )
                    pair_meta.append({'mode': mname, 'proc': res, 'output': str(out_p), 'bridge_startup_s': manifest['startup_s']})
            return pair_meta

        if r_idx % 2 == 0:
            gpu_m = run_gpu_round()
            npu_ms = run_npu_pair()
            exec_order = ['gpu-sync'] + [x['mode'] for x in npu_ms]
        else:
            npu_ms = run_npu_pair()
            gpu_m = run_gpu_round()
            exec_order = [x['mode'] for x in npu_ms] + ['gpu-sync']

        gate_c_meta.append({'round': r_idx, 'exec_order': exec_order, 'runs': [gpu_m] + npu_ms})
        print(f'[Gate C] Round {r_idx} complete ({exec_order})', flush=True)

    durable(gate_c_dir / 'gate-c-meta.json', gate_c_meta)

    # ------------------------------------------------------------------
    # Gate D: Synthetic 1/2/3/4 x 800-frame multi-window scaling sweep
    # ------------------------------------------------------------------
    print('[Gate D] Running synthetic 1/2/3/4-window scaling sweep...', flush=True)
    gate_d_dir = run_dir / 'gate-d-scaling'
    gate_d_dir.mkdir(parents=True, exist_ok=True)
    synth_cases = []
    for rep in range(4):
        ws = [1, 2, 3, 4] if rep % 2 == 0 else [4, 3, 2, 1]
        for w in ws:
            synth_cases.append({
                'id': f'synth-w{w}-rep{rep}',
                'group': f'w{w}',
                'repeat': rep,
                'synthetic_windows': w,
                'seed': 1000 + w * 31 + rep,
                'max_tokens': 1,
            })
    synth_warmup = [
        {'id': 'synth-warmup-0', 'synthetic_windows': 2, 'seed': 998, 'max_tokens': 1},
        {'id': 'synth-warmup-1', 'synthetic_windows': 2, 'seed': 999, 'max_tokens': 1},
    ]

    # GPU sync (bridge OFF)
    d_gpu_cfg = gate_d_dir / 'gpu-sync-cfg.json'
    durable(d_gpu_cfg, make_asr_cfg(gate_d_dir / 'gpu-sync.json', 'scaling-gpu-sync', synth_cases, synth_warmup, max_tokens=1))
    d_gpu_proc = run_bench_proc(d_gpu_cfg, gate_d_dir / 'gpu-sync.log', bench_env())

    # NPU serial (explicit per-chunk llama_synchronize), NPU sync, and NPU async (bridge ON)
    with BridgeDaemon(npu_runtime_root, gate_d_dir / 'bridge', warmup=4) as manifest:
        mpath = gate_d_dir / 'bridge/manifest.json'
        d_ser_cfg = gate_d_dir / 'npu-serial-cfg.json'
        durable(d_ser_cfg, make_asr_cfg(
            gate_d_dir / 'npu-serial.json', 'scaling-npu-serial', synth_cases, synth_warmup,
            max_tokens=1, force_serial_sync=True,
        ))
        d_ser_proc = run_bench_proc(d_ser_cfg, gate_d_dir / 'npu-serial.log', bench_env(manifest_path=mpath, async_prefetch=False))

        d_ns_cfg = gate_d_dir / 'npu-sync-cfg.json'
        durable(d_ns_cfg, make_asr_cfg(gate_d_dir / 'npu-sync.json', 'scaling-npu-sync', synth_cases, synth_warmup, max_tokens=1))
        d_ns_proc = run_bench_proc(d_ns_cfg, gate_d_dir / 'npu-sync.log', bench_env(manifest_path=mpath, async_prefetch=False))

        d_na_cfg = gate_d_dir / 'npu-async-cfg.json'
        durable(d_na_cfg, make_asr_cfg(gate_d_dir / 'npu-async.json', 'scaling-npu-async', synth_cases, synth_warmup, max_tokens=1))
        d_na_proc = run_bench_proc(d_na_cfg, gate_d_dir / 'npu-async.log', bench_env(manifest_path=mpath, async_prefetch=True))
    durable(gate_d_dir / 'gate-d-meta.json', {
        'gpu-sync': d_gpu_proc,
        'npu-serial': d_ser_proc,
        'npu-sync': d_ns_proc,
        'npu-async': d_na_proc,
    })
    print('[Gate D] Complete.', flush=True)

    # ------------------------------------------------------------------
    # Gate E: Live llama-server HTTP /v1/audio/transcriptions (2 rounds)
    # ------------------------------------------------------------------
    print('[Gate E] Running live llama-server HTTP verification (port 8092)...', flush=True)
    gate_e_dir = run_dir / 'gate-e-server'
    gate_e_dir.mkdir(parents=True, exist_ok=True)

    srv_gpu = run_server_mode(cfg, gate_e_dir / 'gpu-sync', 'gpu-sync', dev_items, warmup_wav, rounds=2)
    with BridgeDaemon(npu_runtime_root, gate_e_dir / 'bridge', warmup=4) as manifest:
        mpath = gate_e_dir / 'bridge/manifest.json'
        srv_ns = run_server_mode(
            cfg, gate_e_dir / 'npu-sync', 'npu-sync', dev_items, warmup_wav,
            manifest_path=mpath, async_prefetch=False, rounds=2,
        )
        srv_na = run_server_mode(
            cfg, gate_e_dir / 'npu-async', 'npu-async', dev_items, warmup_wav,
            manifest_path=mpath, async_prefetch=True, rounds=2,
        )
    durable(gate_e_dir / 'gate-e-meta.json', {
        'bridge_startup_s': manifest['startup_s'],
        'modes': ['gpu-sync', 'npu-sync', 'npu-async'],
        'server_log_hits': {
            'npu-sync': srv_ns['server_log_npu_prefetch_hits_total'],
            'npu-async': srv_na['server_log_npu_prefetch_hits_total'],
        },
    })
    print('[Gate E] Complete.', flush=True)

    # Final integrity & cleanup verification
    post_native = native_signatures()
    post_bins = baseline_bin_hashes()
    assert pre_native == post_native
    assert pre_bins == post_bins
    assert not model_processes()
    assert 'No hardware contexts running' in xrt_snapshot(run_dir / 'xrt', 'final')

    meta['finished_at'] = datetime.now(timezone.utc).isoformat()
    meta['host_final_avail_bytes'] = available()
    meta['baseline_preserved_after_run'] = True
    meta['status'] = 'completed'
    durable(run_dir / 'run-meta.json', meta)
    print(f'[ALL GATES DONE] run_dir={run_dir}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('build', 'run', 'all'), default='all')
    p.add_argument('--run-id', default=None)
    args = p.parse_args()
    os.umask(0o077)
    cfg = load_config()

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open('a') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage in ('build', 'all'):
            build_out_of_tree()
        if args.stage in ('run', 'all'):
            run_id = args.run_id or f'ap-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}-{uuid.uuid4().hex[:6]}'
            run_all_gates(RESULTS_ROOT / run_id, cfg)


if __name__ == '__main__':
    main()
