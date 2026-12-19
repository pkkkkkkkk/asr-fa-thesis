#!/usr/bin/env python3
"""Zero-model automated verification for concurrency & contention attribution tooling.

Tests stratified sampling, R1/R1-serial worker-thread timestamps, FA lock contention,
exception-path release_ns & /drop, session mismatch recovery, SIGTERM cleanup,
multislot launcher guard, MemoryGuard PID deduplication + 10 Hz gpu_busy + 1 s RSS tick,
generalized check_device(), XRT cumulative/delta audit, Stage 1 identity, and --resume tamper rejection.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from unittest.mock import patch
import wave

from audit_concurrency_attribution import (
    analyze_fa_lock_timeline,
    audit_block,
    scan_privacy_leakage,
    stage1_decomposition,
    verify_phase_timestamps,
)
from audit_mtmd_async_prefetch import EXPECTED_XRT
from project_config import ROOT, load_config, runtime_env
from run_concurrency_attribution import (
    SAMPLE_SEED,
    build_stage_plan,
    check_device,
    select_gate0_8,
    select_stratified_40,
    shapes_from_frames,
    should_skip_resumed_block,
)
from run_encoder_real_profile import sha
from run_pipeline import DRY_SETTINGS
import run_placement_ab as pab

sys.path.insert(0, str(ROOT / 'pipeline'))
import phase2_pipeline as pipe_mod


def make_wav_bytes(num_samples=1600):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b'\x00\x00' * num_samples)
    return buf.getvalue()


def make_multipart(wav_bytes, field_name='audio', boundary='checkconc'):
    return (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="{field_name}"; filename="synth.wav"\r\n'
        f'Content-Type: audio/wav\r\n\r\n'
    ).encode('utf-8') + wav_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')


def test_stratified_selector():
    # Mirror AISHELL-1 300 exact speaker & 1w/2w distribution (incl. S0766 & S0904 with 0 2w)
    spec_2w = {
        'S0764': 3, 'S0765': 2, 'S0766': 0, 'S0767': 3, 'S0768': 6,
        'S0769': 4, 'S0770': 6, 'S0901': 6, 'S0902': 3, 'S0903': 4,
        'S0904': 0, 'S0905': 4, 'S0906': 6, 'S0907': 3, 'S0908': 6,
        'S0912': 3, 'S0913': 6, 'S0914': 6, 'S0915': 6, 'S0916': 1,
    }
    rows = []
    bins_1w = ('lt4', '4to6', '6to8')
    for sp, n2 in sorted(spec_2w.items()):
        n1 = 15 - n2
        for i in range(n1):
            dbin = bins_1w[i % 3]
            frames = {'lt4': 48000, '4to6': 80000, '6to8': 112000}[dbin]
            sid = f'BAC009{sp}W{i:04d}'
            rows.append({
                'sample_id': sid,
                'speaker_id': sp,
                'audio_filepath': f'audio/{sid}.wav',
                'duration_s': frames / 16000.0,
                'duration_bin': dbin,
                'num_frames': frames,
                'sha256': '0' * 64,
                'reference_text': '测试',
            })
        for i in range(n2):
            frames = 144000 + i * 8000  # >8s -> 2 windows
            sid = f'BAC009{sp}W{100 + i:04d}'
            rows.append({
                'sample_id': sid,
                'speaker_id': sp,
                'audio_filepath': f'audio/{sid}.wav',
                'duration_s': frames / 16000.0,
                'duration_bin': '8to10' if frames < 160000 else 'ge10',
                'num_frames': frames,
                'sha256': '0' * 64,
                'reference_text': '测试二窗',
            })

    sel_a = select_stratified_40(rows, seed=SAMPLE_SEED)
    sel_b = select_stratified_40(list(reversed(rows)), seed=SAMPLE_SEED)
    assert [r['sample_id'] for r in sel_a] == [r['sample_id'] for r in sel_b], 'Non-deterministic selector'
    assert len(sel_a) == 40
    assert sum(len(r['windows']) == 1 for r in sel_a) == 20
    assert sum(len(r['windows']) == 2 for r in sel_a) == 20
    assert len({r['speaker_id'] for r in sel_a}) == 20
    # S0766 & S0904 each contribute exactly 1 single-window clip and 0 two-window clips
    for sp in ('S0766', 'S0904'):
        sp_rows = [r for r in sel_a if r['speaker_id'] == sp]
        assert len(sp_rows) == 1 and len(sp_rows[0]['windows']) == 1
    # All 3 single-window duration bins covered
    bins_seen = {r['duration_bin'] for r in sel_a if len(r['windows']) == 1}
    assert bins_seen == {'lt4', '4to6', '6to8'}, f'Missing 1w bins: {bins_seen}'

    g8 = select_gate0_8(sel_a)
    assert len(g8) == 8
    assert sum(len(r['windows']) == 1 for r in g8) == 4
    assert sum(len(r['windows']) == 2 for r in g8) == 4
    assert [len(r['windows']) for r in g8] == [1, 2, 1, 2, 1, 2, 1, 2]

    s1 = build_stage_plan('stage1', sel_a)
    g0 = build_stage_plan('gate0', g8, gate0_slots=4)
    s2 = build_stage_plan('stage2', sel_a)
    ab = build_stage_plan('c4-ablation', sel_a)
    fl = build_stage_plan('fa-lock-ab', sel_a)
    assert len(s1) == 16 and sum(b['expected_requests'] for b in s1) == 640
    assert len(g0) == 4 and sum(b['expected_requests'] for b in g0) == 32
    assert len(s2) == 24 and sum(b['expected_requests'] for b in s2) == 960
    assert len(ab) == 4 and sum(b['expected_requests'] for b in ab) == 160
    assert len(fl) == 16 and sum(b['expected_requests'] for b in fl) == 640
    assert Counter((b['encoder'], b['concurrency'], b['fa_lock_policy']) for b in fl) == Counter({
        (e, c, p): 2 for e in ('gpu', 'npu-sync') for c in (4, 6) for p in ('plain', 'decode_first')
    })
    return 'stratified 40-clip selector + gate0 8-clip + stage schedules (incl. fa-lock-ab)'


def _write_fake_fa(path: Path):
    path.write_text('''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
events = Path(__file__).with_name('fa_events.jsonl')
delay_file = Path(__file__).with_name('fa_delay.json')
seq = 0
sessions = set()
def log_ev(obj):
    with events.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj) + '\\n')
def get_delays():
    if delay_file.exists():
        return json.loads(delay_file.read_text(encoding='utf-8'))
    return {'encode_ms': 10, 'decode_ms': 10, 'mismatch': False}
print('Ready.', file=sys.stderr, flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    if not parts:
        continue
    cmd = parts[0]
    log_ev({'cmd': cmd, 'ts_ns': time.monotonic_ns()})
    if cmd == '/quit':
        break
    d = get_delays()
    if cmd == '/encode':
        time.sleep(d.get('encode_ms', 10) / 1000.0)
        seq += 1
        sid = f'enc_{seq}'
        sessions.add(sid)
        mel = round(d.get('encode_ms', 10) * 0.25, 4)
        enc = round(d.get('encode_ms', 10) * 0.75, 4)
        payload = {'success': True, 'session': sid, 't_mel_ms': mel, 't_encode_ms': enc}
    elif cmd == '/decode':
        time.sleep(d.get('decode_ms', 10) / 1000.0)
        sid = parts[1]
        ok = sid in sessions
        if ok:
            sessions.remove(sid)
        echo_sid = 'wrong_sid' if d.get('mismatch') else sid
        payload = {
            'success': ok,
            'session': echo_sid,
            'words': [{'word': '测', 'start': 0.0, 'end': 0.08}, {'word': '试', 'start': 0.08, 'end': 0.16}],
            't_decode_ms': d.get('decode_ms', 10),
        }
    elif cmd == '/drop':
        sid = parts[1]
        ok = sid in sessions
        sessions.discard(sid)
        payload = {'success': ok, 'session': sid}
    else:
        payload = {'success': False, 'error': 'unknown'}
    print(json.dumps(payload), flush=True)
''', encoding='utf-8')
    path.chmod(0o755)


def test_fa_process_exception_release_ts():
    with tempfile.TemporaryDirectory(prefix='conc-fa-exc-') as tmp:
        tdir = Path(tmp)
        stub = tdir / 'fake-fa'
        _write_fake_fa(stub)
        delay_file = tdir / 'fa_delay.json'
        delay_file.write_text(json.dumps({'encode_ms': 10, 'decode_ms': 10, 'mismatch': False}), encoding='utf-8')
        fa = pipe_mod.FAProcess()
        with patch.object(pipe_mod, 'FA_BIN', str(stub)):
            try:
                enc_ts = {}
                res = fa.encode('a.wav', ts_out=enc_ts)
                sess = res['session']
                assert enc_ts['submit_ns'] <= enc_ts['acquired_ns'] <= enc_ts['release_ns'] <= enc_ts['done_ns']

                # 1) Session mismatch exception -> child destroyed AND all 4 timestamps recorded
                delay_file.write_text(json.dumps({'encode_ms': 10, 'decode_ms': 10, 'mismatch': True}), encoding='utf-8')
                dec_ts = {}
                try:
                    fa.decode(sess, '测 试', 'zh', ts_out=dec_ts)
                    raise AssertionError('Expected session mismatch error')
                except RuntimeError as exc:
                    assert 'different session' in str(exc)
                assert fa.proc is None, 'Child process should be closed on session mismatch'
                assert dec_ts['submit_ns'] <= dec_ts['acquired_ns'] <= dec_ts['release_ns'] <= dec_ts['done_ns']

                # 2) Expired session exception -> all 4 timestamps recorded
                dec_ts2 = {}
                try:
                    fa.decode(sess, '测 试', 'zh', ts_out=dec_ts2)
                    raise AssertionError('Expected expired session error')
                except RuntimeError as exc:
                    assert 'expired' in str(exc)
                assert dec_ts2['submit_ns'] <= dec_ts2['acquired_ns'] <= dec_ts2['release_ns'] <= dec_ts2['done_ns']
            finally:
                fa.stop()
    return 'FAProcess exception-path 4-point release_ns + session mismatch destruction'


def test_pipeline_concurrency_and_timestamps():
    asr_state = {'delay_ms': 50, 'fail': False}

    class ASRStub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            time.sleep(asr_state['delay_ms'] / 1000.0)
            if asr_state['fail']:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"injected asr failure"}')
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({
                'text': 'language Chinese<asr_text>测试</asr_text>',
                'timings': {
                    'input_prepare_ms': 1.0,
                    'audio_preprocess_ms': 2.0,
                    'queue_ms': 0.5,
                    'audio_encode_ms': 15.0,
                    'text_prefill_wall_ms': 5.0,
                    'prompt_ms': 20.0,
                    'predicted_ms': 20.0,
                    'predicted_n': 4,
                    'cache_n': 0,
                    'prompt_n': 28,
                    'asr_repeat_period': 0,
                },
            }).encode('utf-8'))

    asr_srv = ThreadingHTTPServer(('127.0.0.1', 0), ASRStub)
    threading.Thread(target=asr_srv.serve_forever, daemon=True).start()
    wav_bytes = make_wav_bytes()

    def run_pipeline_instance(tdir, serial_flag, fn):
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            pipe_port = s.getsockname()[1]
        stub = tdir / 'fake-fa'
        _write_fake_fa(stub)
        dummy = tdir / 'dummy.bin'
        dummy.write_bytes(b'stub')
        cfg = load_config()
        cfg.pop('_file', None)
        cfg['paths']['asr_binary'] = str(stub)
        cfg['paths']['fa_binary'] = str(stub)
        for key in ('asr_model', 'asr_mmproj', 'fa_model', 'fa_mmproj'):
            if key in cfg['paths']:
                cfg['paths'][key] = str(dummy)
        for key in ('npu_runtime_root', 'npu_reference_model_dir', 'npu_seed_dir'):
            cfg['paths'][key] = str(tdir)
        cfg['network'].update(host='127.0.0.1', asr_port=asr_srv.server_port, pipeline_port=pipe_port)
        cfg_path = tdir / 'cfg.json'
        cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env.pop('FA_SERIAL_OVERLAP', None)
        cmd = [sys.executable, '-B', str(ROOT / 'pipeline/phase2_pipeline.py'), '--config', str(cfg_path)]
        if serial_flag:
            cmd.append('--fa-serial')
        proc = subprocess.Popen(cmd, cwd='/tmp', env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f'http://127.0.0.1:{pipe_port}'
        try:
            deadline = time.monotonic() + 15
            while True:
                assert proc.poll() is None, f'pipeline exited early with {proc.returncode}'
                try:
                    with urllib.request.urlopen(url + '/health', timeout=1) as resp:
                        health = json.load(resp)
                    if health.get('fa_ready'):
                        assert bool(health.get('serial_overlap')) == bool(serial_flag)
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('pipeline startup timeout')
                    time.sleep(0.05)
            fn(url, tdir)
        finally:
            proc.terminate()
            rc = proc.wait(timeout=10)
            assert rc == 0, f'Expected clean SIGTERM exit 0, got {rc}'
        evs = [json.loads(l) for l in (tdir / 'fa_events.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
        assert any(e['cmd'] == '/quit' for e in evs), 'FA stub did not receive /quit on SIGTERM'

    def post_req(url, req_id):
        body = make_multipart(wav_bytes)
        req = urllib.request.Request(
            url + '/pipeline',
            data=body,
            headers={'Content-Type': 'multipart/form-data; boundary=checkconc', 'X-Request-Id': req_id},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.load(resp)

    try:
        # 1) R1-serial: strict zero overlap
        with tempfile.TemporaryDirectory(prefix='conc-serial-') as d1:
            def check_serial(url, tdir):
                asr_state.update(delay_ms=70, fail=False)
                (tdir / 'fa_delay.json').write_text(json.dumps({'encode_ms': 60, 'decode_ms': 15}), encoding='utf-8')
                res = post_req(url, 'req-serial-01')
                assert res['request_id'] == 'req-serial-01'
                assert res['fa_meta']['serial_overlap'] is True
                ts = res['phase_ts_ns']
                assert ts['asr_end_ns'] <= ts['asr_join_ns'] <= ts['fa_enc_submit_ns']
                derived = verify_phase_timestamps(ts, res['timing'], serial_overlap=True)
                assert derived['true_overlap_ms'] == 0.0
            run_pipeline_instance(Path(d1), True, check_serial)

        # 2) R1 overlap: Case A (ASR faster), Case B (FA faster), C=2 lock contention, ASR 500 + /drop
        with tempfile.TemporaryDirectory(prefix='conc-overlap-') as d2:
            def check_overlap(url, tdir):
                # Case A: ASR (40 ms) finishes well BEFORE FA encode (180 ms)
                asr_state.update(delay_ms=40, fail=False)
                (tdir / 'fa_delay.json').write_text(json.dumps({'encode_ms': 180, 'decode_ms': 15}), encoding='utf-8')
                res_a = post_req(url, 'req-case-a')
                ts_a = res_a['phase_ts_ns']
                assert ts_a['asr_end_ns'] < ts_a['fa_enc_done_ns'], 'Case A failed: asr_end_ns was masked by FA encode!'
                assert ts_a['asr_join_ns'] >= ts_a['fa_enc_done_ns']
                derived_a = verify_phase_timestamps(ts_a, res_a['timing'], serial_overlap=False)
                assert derived_a['asr_branch_ms'] < 130.0, f'ASR branch bloated: {derived_a["asr_branch_ms"]}'

                # Case B: FA encode (40 ms) finishes well BEFORE ASR (180 ms)
                asr_state.update(delay_ms=180, fail=False)
                (tdir / 'fa_delay.json').write_text(json.dumps({'encode_ms': 40, 'decode_ms': 15}), encoding='utf-8')
                res_b = post_req(url, 'req-case-b')
                ts_b = res_b['phase_ts_ns']
                assert ts_b['fa_enc_done_ns'] < ts_b['asr_end_ns'] <= ts_b['asr_join_ns']
                verify_phase_timestamps(ts_b, res_b['timing'], serial_overlap=False)

                # C=2 concurrent lock contention
                asr_state.update(delay_ms=80, fail=False)
                (tdir / 'fa_delay.json').write_text(json.dumps({'encode_ms': 120, 'decode_ms': 20}), encoding='utf-8')
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(post_req, url, 'req-c2-1')
                    f2 = pool.submit(post_req, url, 'req-c2-2')
                    r1, r2 = f1.result(), f2.result()
                assert r1['request_id'] == 'req-c2-1' and r2['request_id'] == 'req-c2-2'
                assert r1['fa_meta']['session_id'] != r2['fa_meta']['session_id']
                d1_m = verify_phase_timestamps(r1['phase_ts_ns'], r1['timing'], serial_overlap=False)
                d2_m = verify_phase_timestamps(r2['phase_ts_ns'], r2['timing'], serial_overlap=False)
                waits = [d1_m['fa_enc_lock_wait_ms'], d2_m['fa_enc_lock_wait_ms']]
                assert max(waits) > 40.0, f'Expected FA lock contention > 40 ms, got {waits}'

                # ASR failure -> HTTP 500 includes release_ns AND FA receives /drop
                asr_state.update(delay_ms=30, fail=True)
                (tdir / 'fa_delay.json').write_text(json.dumps({'encode_ms': 10, 'decode_ms': 10}), encoding='utf-8')
                body = make_multipart(wav_bytes)
                req = urllib.request.Request(
                    url + '/pipeline',
                    data=body,
                    headers={'Content-Type': 'multipart/form-data; boundary=checkconc', 'X-Request-Id': 'req-asr-fail'},
                )
                try:
                    urllib.request.urlopen(req, timeout=10)
                    raise AssertionError('Expected HTTP 500 on ASR failure')
                except urllib.error.HTTPError as exc:
                    assert exc.code == 500
                    err_body = json.loads(exc.read().decode('utf-8'))
                    exc.close()
                assert err_body['request_id'] == 'req-asr-fail'
                pts = err_body['phase_ts_ns']
                assert pts['fa_enc_submit_ns'] <= pts['fa_enc_acquired_ns'] <= pts['fa_enc_release_ns'] <= pts['fa_enc_done_ns']
                deadline = time.monotonic() + 5
                while True:
                    evs = [json.loads(l) for l in (tdir / 'fa_events.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
                    if any(e['cmd'] == '/drop' for e in evs):
                        break
                    assert time.monotonic() < deadline, 'FA session not dropped after ASR failure'
                    time.sleep(0.02)

            run_pipeline_instance(Path(d2), False, check_overlap)
    finally:
        asr_srv.shutdown()
        asr_srv.server_close()

    return 'R1-serial zero-overlap, R1 Case A (ASR-first) & Case B (FA-first), C=2 FA lock wait, ASR failure /drop + release_ns, SIGTERM /quit'


def test_launcher_and_env():
    script = str(ROOT / 'scripts/run_pipeline.py')
    # 1) Default rejects npu-sync with slots=4
    res_reject = subprocess.run(
        [sys.executable, '-B', script, '--slots', '4', '--encoder', 'npu-sync', '--dry-run'],
        capture_output=True, text=True,
    )
    assert res_reject.returncode != 0, 'run_pipeline.py must reject npu-sync + slots=4 by default'

    # 2) Explicit opt-in succeeds
    res_allow = subprocess.run(
        [sys.executable, '-B', script, '--slots', '4', '--encoder', 'npu-sync',
         '--allow-experimental-multislot-npu', '--dry-run'],
        capture_output=True, text=True, check=True,
    )
    plan_multi = json.loads(res_allow.stdout)
    assert plan_multi['slots'] == 4 and plan_multi['allow_multislot_npu'] is True
    assert '-np' in plan_multi['asr_command']
    assert plan_multi['asr_command'][plan_multi['asr_command'].index('-np') + 1] == '4'
    assert plan_multi['asr_command'][plan_multi['asr_command'].index('-c') + 1] == str(4 * plan_multi['context_per_slot'])

    # 3) fa_mode, fa_serial & fa_lock_policy passthrough + NPU manifest never leaks into FA env
    res_fa = subprocess.run(
        [sys.executable, '-B', script, '--fa-mode', 'gpu_decoder', '--fa-serial',
         '--fa-lock-policy', 'decode_first', '--dry-run'],
        capture_output=True, text=True, check=True,
    )
    plan_fa = json.loads(res_fa.stdout)
    assert plan_fa['fa_mode'] == 'gpu_decoder' and plan_fa['fa_serial'] is True
    assert plan_fa['fa_lock_policy'] == 'decode_first'
    assert '--fa-serial' in plan_fa['pipeline_command']
    assert '--fa-lock-policy' in plan_fa['pipeline_command']
    assert plan_fa['pipeline_command'][plan_fa['pipeline_command'].index('--fa-lock-policy') + 1] == 'decode_first'

    cfg = load_config()
    with patch.dict(os.environ, {'MTMD_AUDIO_NPU_MANIFEST': '/tmp/should-be-stripped.json'}):
        fa_env = runtime_env(cfg, fa_mode='gpu_decoder', component='fa')
    assert fa_env['FA_COMPUTE_MODE'] == 'gpu_decoder'
    assert 'MTMD_AUDIO_NPU_MANIFEST' not in fa_env
    return 'launcher multislot guard, --fa-mode/--fa-serial passthrough, FA NPU-manifest isolation'


def test_memory_guard():
    class FakeProc:
        def __init__(self, pid):
            self.pid = pid
            self.terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    class FakeWrap:
        def __init__(self, pid):
            self.proc = FakeProc(pid)

    pid_map = {100: {100, 101}, 200: {200, 201}, 300: {300, 301, 101}}  # 101 overlaps!
    rss_per_pid = {
        100: 100 * 1024**2,
        101: 50 * 1024**2,
        200: 80 * 1024**2,
        201: 70 * 1024**2,
        300: 40 * 1024**2,
        301: 60 * 1024**2,
    }
    state = {'avail': 16 * 1024**3, 'busy': 95, 'now_ns': 10_000_000_000}

    def fake_desc(pid):
        return set(pid_map[pid])

    def fake_rss(pids):
        return sum(rss_per_pid[p] for p in pids)

    with patch.object(pab, 'available_bytes', side_effect=lambda: state['avail']), \
         patch.object(pab, 'descendant_ids', side_effect=fake_desc), \
         patch.object(pab, 'rss_bytes', side_effect=fake_rss), \
         patch.object(pab, 'read_gpu_busy_percent', side_effect=lambda *_: state['busy']), \
         patch.object(pab.time, 'monotonic_ns', side_effect=lambda: state['now_ns']):
        guard = pab.MemoryGuard(
            FakeWrap(100), FakeWrap(200),
            extra_roots={'bridge': FakeWrap(300)},
            rss_limit_bytes=8 * 1024**3,
            interval_s=0.1,
        )
        # Non-steady sample: busy=95 updates legacy peak_gpu_busy, excluded from steady gpu_busy_percent
        assert guard._sample_once() is None
        guard.steady = True
        for b in (20, 40, 60, 80):
            state['busy'] = b
            state['now_ns'] += 100_000_000  # +0.1 s
            assert guard._sample_once() is None
        st = guard.stats()
        # Deduplicated sum: 100+50+80+70+40+60 = 400 MiB (NOT 450 MiB!)
        assert st['simultaneous_peak_rss_mib'] == 400.0, st
        assert st['per_tree_peak_rss_mib'] == {'asr': 150.0, 'pipeline': 150.0, 'bridge': 150.0}, st
        assert st['peak_gpu_busy_percent'] == 95
        assert st['gpu_busy_percent'] == {'mean': 50.0, 'peak': 80, 'samples': 4, 'interval_s': 0.1}, st
        assert len(guard.steady_gpu_busy_series()) == 4

        # Rapid 10 Hz RSS growth within <0.8 s must NOT false-trigger 6-tick leak check
        for step in range(8):
            rss_per_pid[100] += 32 * 1024**2
            state['now_ns'] += 80_000_000  # +0.08 s (total 0.64 s < 1.0 s)
            assert guard._sample_once() is None, 'Wall-clock 1 s RSS tick false-triggered at 10 Hz!'

        # Now advance >= 1.0 s per step for 6 consecutive increases -> MUST trigger leak detection
        triggered = None
        for step in range(6):
            rss_per_pid[100] += 32 * 1024**2
            state['now_ns'] += 1_100_000_000  # +1.1 s
            triggered = guard._sample_once()
            if triggered:
                break
        assert triggered == 'sustained RSS growth after warmup', f'Expected leak trigger, got {triggered}'

        # Distinct self-imposed RSS limit trigger
        guard2 = pab.MemoryGuard(FakeWrap(100), FakeWrap(200), rss_limit_bytes=300 * 1024**2, interval_s=0.1)
        trig2 = guard2._sample_once()
        assert trig2 and 'self-imposed limit' in trig2

    return 'MemoryGuard PID deduplication, 10 Hz steady gpu_busy mean+peak, 1 s wall-clock RSS tick, rss_limit'


def test_check_device():
    with tempfile.TemporaryDirectory(prefix='conc-dev-') as tmp:
        root = Path(tmp)
        bin_dir = root / 'bin'
        bin_dir.mkdir()
        asr_bin = bin_dir / 'llama-server'
        fa_bin = bin_dir / 'llama-fa'
        lib_mtmd = bin_dir / 'libmtmd.so.0'
        lib_impl = bin_dir / 'libllama-server-impl.so'
        for f in (asr_bin, fa_bin, lib_mtmd, lib_impl):
            f.write_bytes(b'x')

        def mk_proc(pid, exe, maps_libs, env_dict):
            pdir = root / 'proc' / str(pid)
            pdir.mkdir(parents=True)
            (pdir / 'exe').symlink_to(exe)
            (pdir / 'maps').write_text(
                '\n'.join(f'0000-0001 r-xp 0000 00:00 1 {lib}' for lib in maps_libs) + '\n',
                encoding='utf-8',
            )
            (pdir / 'environ').write_text(
                '\0'.join(f'{k}={v}' for k, v in env_dict.items()) + '\0',
                encoding='utf-8',
            )

        proc_root = root / 'proc'
        mk_proc(101, asr_bin, [lib_mtmd, lib_impl], {'MTMD_AUDIO_NPU_MANIFEST': '/tmp/m.json'})
        mk_proc(102, fa_bin, [lib_mtmd], {'FA_COMPUTE_MODE': 'both'})
        mk_proc(103, fa_bin, [lib_mtmd], {'FA_COMPUTE_MODE': 'gpu_decoder'})
        mk_proc(104, fa_bin, [lib_mtmd], {'FA_COMPUTE_MODE': 'gpu_decoder', 'MTMD_AUDIO_NPU_MANIFEST': '/tmp/leak.json'})

        d_asr = check_device(101, asr_bin, expected_fa_mode='both', manifest='/tmp/m.json', proc_root=proc_root)
        assert d_asr['manifest'] is True
        d_fa1 = check_device(102, fa_bin, expected_fa_mode='both', manifest=None, proc_root=proc_root)
        assert d_fa1['fa_compute_mode'] == 'both' and d_fa1['manifest'] is False
        d_fa2 = check_device(103, fa_bin, expected_fa_mode='gpu_decoder', manifest=None, proc_root=proc_root)
        assert d_fa2['fa_compute_mode'] == 'gpu_decoder'

        for bad_call in (
            lambda: check_device(103, fa_bin, expected_fa_mode='both', proc_root=proc_root),
            lambda: check_device(104, fa_bin, expected_fa_mode='gpu_decoder', proc_root=proc_root),
        ):
            try:
                bad_call()
                raise AssertionError('Expected check_device assertion failure')
            except AssertionError:
                pass
    return 'generalized check_device() for both/gpu_decoder and NPU-manifest rejection'


def test_auditor_xrt_identity_and_resume():
    with tempfile.TemporaryDirectory(prefix='conc-audit-') as tmp:
        root = Path(tmp)
        asset_file = root / 'dummy_asset.bin'
        asset_file.write_bytes(b'frozen-asset')
        asset_sha = sha(asset_file)

        # Build valid NPU block with 2 warmups (100f, 200f) + 2 formal samples (400f, [800f, 200f])
        # Expected windows = [100, 200, 400, 800, 200]
        # Shape counts: 100:1, 200:2, 400:1, 800:1, others:0
        win_counts = Counter({'100': 1, '200': 2, '400': 1, '800': 1})
        setup_info = {
            'schema_version': 1,
            'stage': 'stage1',
            'slots': 1,
            'manifest_sha256': '0' * 64,
            'sample_seed': SAMPLE_SEED,
            'repeat_guard': True,
            'asr_dry': True,
            'config': {'runtime': {'context_per_slot': 4096}},
            'sha256': {str(asset_file): asset_sha},
            'warmup_files': [
                {'name': 'synth0.wav', 'windows': [100]},
                {'name': 'synth2.wav', 'windows': [200]},
            ],
            'selected_samples': [
                {'sample_id': 'SAMP_01', 'speaker_id': 'S0001', 'audio_filepath': 'audio/SAMP_01.wav',
                 'duration_s': 4.0, 'duration_bin': '4to6', 'num_frames': 64000, 'windows': [400]},
                {'sample_id': 'SAMP_02', 'speaker_id': 'S0002', 'audio_filepath': 'audio/SAMP_02.wav',
                 'duration_s': 10.0, 'duration_bin': 'ge10', 'num_frames': 160000, 'windows': [800, 200]},
            ],
        }
        spec = {
            'index': 0,
            'block_id': '00-r0-npu-sync-R1-fa-cpu-enc-c1',
            'stage': 'stage1',
            'round': 0,
            'encoder': 'npu-sync',
            'path_mode': 'R1-fa-cpu-enc',
            'fa_mode': 'gpu_decoder',
            'fa_serial': False,
            'concurrency': 1,
            'slots': 1,
            'reverse_samples': False,
            'sample_ids': ['SAMP_01', 'SAMP_02'],
            'expected_requests': 2,
        }
        bdir = root / spec['block_id']
        bdir.mkdir()
        (bdir / 'start.json').write_text(json.dumps({
            'block_spec': spec,
            'plan': {
                'encoder': 'npu-sync',
                'fa_mode': 'gpu_decoder',
                'fa_serial': False,
                'slots': 1,
                'repeat_guard': True,
                'asr_dry': True,
                'props_verified': {'total_slots': 1, 'slot_n_ctx': 4096},
                'dry_verified': DRY_SETTINGS,
            },
            'devices': [
                {'pid': 10, 'manifest': True, 'fa_compute_mode': None},
                {'pid': 11, 'manifest': False, 'fa_compute_mode': 'gpu_decoder'},
            ],
            'ready_s': 5.0,
        }), encoding='utf-8')

        def mk_req(req_id, sid, warm_name, is_warm, wins, base_ns):
            t = base_ns
            ts = {
                'req_start_ns': t,
                'recv_done_ns': t + 1_000_000,
                'norm_start_ns': t + 1_500_000,
                'norm_end_ns': t + 2_000_000,
                'asr_submit_ns': t + 2_500_000,
                'asr_start_ns': t + 3_000_000,
                'fa_enc_submit_ns': t + 3_000_000,
                'fa_enc_acquired_ns': t + 4_000_000,
                'fa_enc_release_ns': t + 54_000_000,
                'fa_enc_done_ns': t + 55_000_000,
                'asr_end_ns': t + 103_000_000,
                'asr_join_ns': t + 104_000_000,
                'fa_dec_submit_ns': t + 105_000_000,
                'fa_dec_acquired_ns': t + 106_000_000,
                'fa_dec_release_ns': t + 146_000_000,
                'fa_dec_done_ns': t + 147_000_000,
                'resp_ready_ns': t + 148_000_000,
            }
            prompt_n = 15 + sum(13 * (w // 100) for w in wins)
            return {
                'request_id': req_id,
                'sample_id': sid,
                'warmup_name': warm_name,
                'is_warmup': is_warm,
                'round': 0,
                'order_index': 0,
                'worker_id': 0,
                'windows': wins,
                'client_prep_start_ns': t - 1_000_000,
                'client_send_ns': t,
                'client_recv_ns': t + 150_000_000,
                'client_wall_ms': 150.0,
                'client_full_wall_ms': 151.0,
                'response': {
                    'success': True,
                    'request_id': req_id,
                    'text': '测试',
                    'language': 'zh',
                    'words': [{'word': '测', 'start': 0.0, 'end': 0.5}, {'word': '试', 'start': 0.5, 'end': 1.0}],
                    'asr_profile': {
                        'input_prepare_ms': 1.0,
                        'audio_preprocess_ms': 2.0,
                        'queue_ms': 20.0,
                        'audio_encode_ms': 30.0,
                        'text_prefill_wall_ms': 10.0,
                        'prompt_ms': 40.0,
                        'predicted_ms': 35.0,
                        'predicted_n': 5,
                        'cache_n': 0,
                        'prompt_n': prompt_n,
                        'asr_repeat_period': 0,
                    },
                    'fa_meta': {'session_id': 'enc_1', 'generation': 1, 'serial_overlap': False},
                    'timing': {
                        'asr_s': 0.100,
                        'fa_encode_s': 0.052,
                        'fa_decode_s': 0.042,
                        'fa_s': 0.094,
                        'total_s': 0.1455,
                        'overlap_s': 0.0485,
                        'fa_encode_lock_wait_s': 0.001,
                        'fa_decode_lock_wait_s': 0.001,
                        'fa_encode_compute_s': 0.045,
                        'fa_decode_compute_s': 0.035,
                        'fa_mel_ms': 10.0,
                        'fa_encode_only_ms': 35.0,
                    },
                    'phase_ts_ns': ts,
                },
            }

        reqs = [
            mk_req('w0', None, 'synth0.wav', True, [100], 1_000_000_000),
            mk_req('w1', None, 'synth2.wav', True, [200], 2_000_000_000),
            mk_req('f0', 'SAMP_01', None, False, [400], 3_000_000_000),
            mk_req('f1', 'SAMP_02', None, False, [800, 200], 4_000_000_000),
        ]
        (bdir / 'requests.jsonl').write_text('\n'.join(json.dumps(r) for r in reqs) + '\n', encoding='utf-8')
        (bdir / 'gpu_busy_steady.json').write_text(json.dumps({
            'interval_s': 0.1,
            'samples': [[3_100_000_000, 40], [3_200_000_000, 60]],
        }), encoding='utf-8')
        batch_wall_s = (4_150_000_000 - 3_000_000_000) / 1e9
        (bdir / 'finish.json').write_text(json.dumps({
            'block_id': spec['block_id'],
            'status': 'completed',
            'warmup_requests': 2,
            'formal_requests': 2,
            'failed_requests': 0,
            'timeout_requests': 0,
            'first_send_ns': 3_000_000_000,
            'last_recv_ns': 4_150_000_000,
            'batch_wall_s': round(batch_wall_s, 6),
            'throughput_req_per_s': round(2 / batch_wall_s, 6),
            'output_tokens_total': 10,
            'output_tokens_per_s': round(10 / batch_wall_s, 6),
            'resources': {
                'min_available_gib': 18.5,
                'simultaneous_peak_rss_mib': 2500.0,
                'per_tree_peak_rss_mib': {'asr': 1500.0, 'pipeline': 600.0, 'bridge': 400.0},
                'rss_dedup_note': 'dedup',
                'gpu_busy_percent': {'mean': 50.0, 'peak': 60, 'samples': 2, 'interval_s': 0.1},
                'stop_reason': None,
            },
            'exit_codes': [0, 0],
            'elapsed_s': 10.0,
        }), encoding='utf-8')

        all_wins = [100, 200, 400, 800, 200]
        asr_lines = ['offloaded 29/29 layers to GPU', 'NPU audio bridge ready (async_prefetch=off)']
        for w in all_wins:
            asr_lines.append(f'audio processed in 20 ms (wait=0.0 ms, npu=20.0 ms, prefetch_hit=0)')
            asr_lines.append(f'audio batch 1/1, n_tokens_batch = {13 * (w // 100)}')
        (bdir / 'asr.log').write_text('\n'.join(asr_lines) + '\n', encoding='utf-8')
        (bdir / 'pipeline.log').write_text(
            'offloaded 29/29 layers to GPU\nCLIP using CPU backend\nReady.\n', encoding='utf-8'
        )

        # Build valid synthetic bridge/ dir matching exact XRT cumulative & post-ready delta formulas
        bridge = bdir / 'bridge'
        bridge.mkdir()
        (bridge / 'before.txt').write_text('No hardware contexts running\n', encoding='utf-8')
        (bridge / 'after.txt').write_text('No hardware contexts running\n', encoding='utf-8')
        workers = {}
        ready_rows = []
        bs_rows = []
        exits = {}
        for idx, (shape_k, xrt_per_call) in enumerate(EXPECTED_XRT.items()):
            pid = 50000 + idx
            n_s = win_counts[shape_k]
            workers[shape_k] = {
                'pid': pid,
                'warmup_calls': 1,
                'sock': str(root / f'nonexistent-{shape_k}.sock'),
                'shm_v2': f'nonexistent_conc_test_{shape_k}_{os.getpid()}',
            }
            exits[shape_k] = 0
            (bridge / f'worker-{shape_k}-stats.json').write_text(json.dumps({
                'pid': pid,
                'total_calls': n_s + 1,
            }), encoding='utf-8')
            r_cmds = 1 * xrt_per_call
            b_cmds = (n_s + 1) * xrt_per_call
            ready_rows.append(f'| {pid} | ctx | {r_cmds} | extra\n| | | {r_cmds} |')
            bs_rows.append(f'| {pid} | ctx | {b_cmds} | extra\n| | | {b_cmds} |')
        (bridge / 'ready.txt').write_text('\n'.join(ready_rows) + '\n', encoding='utf-8')
        (bridge / 'before-shutdown.txt').write_text('\n'.join(bs_rows) + '\n', encoding='utf-8')
        (bridge / 'ready-snapshot.json').write_text(json.dumps({
            'status': 'ready',
            'protocol_version': 2,
            'startup_s': 4.5,
            'workers': workers,
        }), encoding='utf-8')
        (bridge / 'manifest.json').write_text(json.dumps({'status': 'stopped'}), encoding='utf-8')
        (bridge / 'shutdown.json').write_text(json.dumps({
            'after_context_clean': True,
            'exits': exits,
        }), encoding='utf-8')

        # 1) Valid block passes audit & --resume approves skip
        parsed, ev = audit_block(bdir, spec, setup_info, verify_assets=True, ref_texts={'SAMP_01': '测试', 'SAMP_02': '测试'})
        assert len(parsed) == 2
        assert ev['bridge']['xrt_delta_total'] == sum(win_counts[k] * v for k, v in EXPECTED_XRT.items())
        assert should_skip_resumed_block(bdir, spec, setup_info, verify_assets=True) is True

        # 2) Tamper requests.jsonl (drop 1 formal request) -> --resume MUST refuse to skip!
        orig_reqs = (bdir / 'requests.jsonl').read_text(encoding='utf-8')
        (bdir / 'requests.jsonl').write_text('\n'.join(orig_reqs.splitlines()[:-1]) + '\n', encoding='utf-8')
        try:
            should_skip_resumed_block(bdir, spec, setup_info, verify_assets=True)
            raise AssertionError('Expected --resume to reject block with missing request!')
        except pab.ExperimentError:
            pass
        (bdir / 'requests.jsonl').write_text(orig_reqs, encoding='utf-8')

        # 3) Tamper XRT count in before-shutdown.txt -> audit MUST reject!
        orig_bs = (bridge / 'before-shutdown.txt').read_text(encoding='utf-8')
        (bridge / 'before-shutdown.txt').write_text(orig_bs.replace('| 50000 | ctx | 8 |', '| 50000 | ctx | 4 |'), encoding='utf-8')
        try:
            should_skip_resumed_block(bdir, spec, setup_info, verify_assets=True)
            raise AssertionError('Expected --resume to reject tampered XRT count!')
        except pab.ExperimentError:
            pass
        (bridge / 'before-shutdown.txt').write_text(orig_bs, encoding='utf-8')

        # 4) Tamper pipeline.log with Vulkan0 on a gpu_decoder block -> audit MUST reject!
        orig_plog = (bdir / 'pipeline.log').read_text(encoding='utf-8')
        (bdir / 'pipeline.log').write_text(orig_plog + 'CLIP using Vulkan0 backend\n', encoding='utf-8')
        try:
            audit_block(bdir, spec, setup_info, verify_assets=True)
            raise AssertionError('Expected audit to reject Vulkan0 log on gpu_decoder block!')
        except AssertionError:
            pass
        (bdir / 'pipeline.log').write_text(orig_plog, encoding='utf-8')

        # 5) Stage 1 exact decomposition algebraic identity + privacy scan check
        def mk_s1_rec(sid, sp, n_win, rnd, asr_ms, enc_ms, pre_ms, pred_ms, fa_ms, wall_ms):
            return {
                'sample_id': sid, 'speaker_id': sp, 'n_windows': n_win, 'round': rnd,
                'text': '保密文本内容示例', 'hyp': '保密文本内容示例',
                'times': {
                    'asr_branch_ms': asr_ms, 'audio_encode_ms': enc_ms,
                    'text_prefill_wall_ms': pre_ms, 'predicted_ms': pred_ms,
                    'fa_enc_wall_ms': fa_ms, 'client_wall_ms': wall_ms,
                    'recv_parse_ms': 1.0, 'normalize_ms': 0.5, 'post_dec_resp_ms': 0.2,
                },
            }
        by_c = {
            ('gpu', 'R0'): [mk_s1_rec('S1', 'SP1', 1, 0, 200, 100, 20, 80, 0, 201), mk_s1_rec('S2', 'SP2', 2, 0, 350, 180, 30, 140, 0, 351)],
            ('gpu', 'R1-serial'): [mk_s1_rec('S1', 'SP1', 1, 0, 202, 100, 20, 82, 50, 310), mk_s1_rec('S2', 'SP2', 2, 0, 352, 180, 30, 142, 90, 500)],
            ('gpu', 'R1'): [mk_s1_rec('S1', 'SP1', 1, 0, 232, 120, 24, 88, 60, 290), mk_s1_rec('S2', 'SP2', 2, 0, 402, 210, 36, 156, 100, 470)],
            ('gpu', 'R1-fa-cpu-enc'): [mk_s1_rec('S1', 'SP1', 1, 0, 212, 105, 22, 85, 130, 295), mk_s1_rec('S2', 'SP2', 2, 0, 368, 188, 32, 148, 220, 480)],
            ('npu-sync', 'R0'): [mk_s1_rec('S1', 'SP1', 1, 0, 160, 60, 20, 80, 0, 161), mk_s1_rec('S2', 'SP2', 2, 0, 270, 100, 30, 140, 0, 271)],
            ('npu-sync', 'R1-serial'): [mk_s1_rec('S1', 'SP1', 1, 0, 162, 60, 20, 82, 50, 270), mk_s1_rec('S2', 'SP2', 2, 0, 272, 100, 30, 142, 90, 420)],
            ('npu-sync', 'R1'): [mk_s1_rec('S1', 'SP1', 1, 0, 170, 62, 22, 86, 55, 225), mk_s1_rec('S2', 'SP2', 2, 0, 286, 104, 34, 148, 95, 350)],
            ('npu-sync', 'R1-fa-cpu-enc'): [mk_s1_rec('S1', 'SP1', 1, 0, 168, 61, 22, 85, 130, 245), mk_s1_rec('S2', 'SP2', 2, 0, 282, 102, 33, 147, 220, 390)],
        }
        decomp = stage1_decomposition(by_c)
        m = decomp['exact_paired_decomposition']['all']['asr_branch_ms']
        assert abs(m['total_overlap_gain_ms']['estimate_mean'] - (
            m['base_migration_gain_ms']['estimate_mean'] + m['overlap_interference_change_gain_ms']['estimate_mean']
        )) < 1e-3

        # Privacy scanner rejects leaked sample_id
        try:
            scan_privacy_leakage({'leak': 'SAMP_01'}, setup_info, parsed)
            raise AssertionError('Privacy scan missed leaked sample_id')
        except AssertionError as exc:
            assert 'Privacy leakage' in str(exc)

    return 'offline auditor (exact XRT cumulative+delta, log fa_mode, Stage 1 identity, privacy scan) + --resume tamper rejection'


def test_priority_lock_unit():
    lock = pipe_mod._PriorityLock()
    acquired_order = []
    lock.acquire(pipe_mod.FA_LOCK_PRIORITY_CONTROL)

    specs = [
        ('encode_1', pipe_mod.FA_LOCK_PRIORITY_ENCODE),
        ('decode_1', pipe_mod.FA_LOCK_PRIORITY_DECODE),
        ('encode_2', pipe_mod.FA_LOCK_PRIORITY_ENCODE),
        ('drop_1', pipe_mod.FA_LOCK_PRIORITY_CONTROL),
        ('decode_2', pipe_mod.FA_LOCK_PRIORITY_DECODE),
    ]
    threads = []
    for idx, (label, prio) in enumerate(specs, 1):
        def worker(lbl=label, pr=prio):
            with lock.hold(pr):
                acquired_order.append(lbl)
                time.sleep(0.01)
        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)
        deadline = time.monotonic() + 2.0
        while True:
            with lock._cond:
                if len(lock._waiters) >= idx:
                    break
            assert time.monotonic() < deadline, f'Waiter {label} did not enqueue in time'
            time.sleep(0.002)

    lock.release()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    expected = ['drop_1', 'decode_1', 'decode_2', 'encode_1', 'encode_2']
    assert acquired_order == expected, f'Priority lock ordering mismatch: {acquired_order} vs {expected}'

    # Context-manager compatibility + unlocked release error
    with lock:
        assert lock._held is True
    assert lock._held is False
    try:
        lock.release()
        raise AssertionError('Expected RuntimeError on releasing unlocked _PriorityLock')
    except RuntimeError:
        pass
    return '_PriorityLock strict drop(0)>decode(1)>encode(2) + FIFO within priority + compat'


def test_pipeline_decode_first_live():
    # Per-request ASR delay keyed by X-Request-Id
    asr_delays_ms = {'prio-r1': 110, 'prio-r2': 10, 'prio-r3': 10}

    class ASRStub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            rid = self.headers.get('X-Request-Id', '')
            time.sleep(asr_delays_ms.get(rid, 10) / 1000.0)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({
                'text': 'language Chinese<asr_text>测试</asr_text>',
                'timings': {
                    'input_prepare_ms': 1.0,
                    'audio_preprocess_ms': 2.0,
                    'queue_ms': 0.5,
                    'audio_encode_ms': 15.0,
                    'text_prefill_wall_ms': 5.0,
                    'prompt_ms': 20.0,
                    'predicted_ms': 20.0,
                    'predicted_n': 4,
                    'cache_n': 0,
                    'prompt_n': 28,
                    'asr_repeat_period': 0,
                },
            }).encode('utf-8'))

    asr_srv = ThreadingHTTPServer(('127.0.0.1', 0), ASRStub)
    threading.Thread(target=asr_srv.serve_forever, daemon=True).start()
    wav_bytes = make_wav_bytes()

    try:
        with tempfile.TemporaryDirectory(prefix='conc-prio-live-') as tmp:
            tdir = Path(tmp)
            with socket.socket() as s:
                s.bind(('127.0.0.1', 0))
                pipe_port = s.getsockname()[1]
            # Custom FA stub: 1st /encode takes 30ms, 2nd /encode takes 220ms (holds lock while r3 queues & r1 finishes ASR),
            # 3rd /encode takes 30ms; /decode takes 30ms.
            stub = tdir / 'fake-fa-prio'
            stub.write_text('''#!/usr/bin/env python3
import json, sys, time
enc_n = 0
sessions = set()
print('Ready.', file=sys.stderr, flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    if not parts:
        continue
    cmd = parts[0]
    if cmd == '/quit':
        break
    if cmd == '/encode':
        enc_n += 1
        dur_ms = 220 if enc_n == 2 else 30
        time.sleep(dur_ms / 1000.0)
        sid = f'enc_{enc_n}'
        sessions.add(sid)
        print(json.dumps({'success': True, 'session': sid, 't_mel_ms': 5.0, 't_encode_ms': dur_ms - 5.0}), flush=True)
    elif cmd == '/decode':
        time.sleep(0.030)
        sid = parts[1]
        sessions.discard(sid)
        print(json.dumps({
            'success': True, 'session': sid,
            'words': [{'word': '测', 'start': 0.0, 'end': 0.08}, {'word': '试', 'start': 0.08, 'end': 0.16}],
            't_decode_ms': 30.0,
        }), flush=True)
    elif cmd == '/drop':
        sessions.discard(parts[1])
        print(json.dumps({'success': True, 'session': parts[1]}), flush=True)
''', encoding='utf-8')
            stub.chmod(0o755)
            dummy = tdir / 'dummy.bin'
            dummy.write_bytes(b'stub')
            cfg = load_config()
            cfg.pop('_file', None)
            cfg['paths']['asr_binary'] = str(stub)
            cfg['paths']['fa_binary'] = str(stub)
            for key in ('asr_model', 'asr_mmproj', 'fa_model', 'fa_mmproj'):
                if key in cfg['paths']:
                    cfg['paths'][key] = str(dummy)
            for key in ('npu_runtime_root', 'npu_reference_model_dir', 'npu_seed_dir'):
                cfg['paths'][key] = str(tdir)
            cfg['network'].update(host='127.0.0.1', asr_port=asr_srv.server_port, pipeline_port=pipe_port)
            cfg_path = tdir / 'cfg.json'
            cfg_path.write_text(json.dumps(cfg), encoding='utf-8')
            env = os.environ.copy()
            env['PYTHONDONTWRITEBYTECODE'] = '1'
            proc = subprocess.Popen(
                [sys.executable, '-B', str(ROOT / 'pipeline/phase2_pipeline.py'),
                 '--config', str(cfg_path), '--fa-lock-policy', 'decode_first'],
                cwd='/tmp', env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            url = f'http://127.0.0.1:{pipe_port}'
            try:
                deadline = time.monotonic() + 15
                while True:
                    assert proc.poll() is None
                    try:
                        with urllib.request.urlopen(url + '/health', timeout=1) as resp:
                            health = json.load(resp)
                        if health.get('fa_ready'):
                            assert health.get('fa_lock_policy') == 'decode_first'
                            break
                    except OSError:
                        assert time.monotonic() < deadline
                        time.sleep(0.05)

                def post(rid, start_delay_s):
                    if start_delay_s > 0:
                        time.sleep(start_delay_s)
                    req = urllib.request.Request(
                        url + '/pipeline',
                        data=make_multipart(wav_bytes),
                        headers={'Content-Type': 'multipart/form-data; boundary=checkconc', 'X-Request-Id': rid},
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return json.load(resp)

                with ThreadPoolExecutor(max_workers=3) as pool:
                    f1 = pool.submit(post, 'prio-r1', 0.00)
                    f2 = pool.submit(post, 'prio-r2', 0.05)
                    f3 = pool.submit(post, 'prio-r3', 0.08)
                    r1, r2, r3 = f1.result(), f2.result(), f3.result()

                for r in (r1, r2, r3):
                    assert r['fa_meta']['lock_policy'] == 'decode_first'
                    verify_phase_timestamps(r['phase_ts_ns'], r['timing'], serial_overlap=False)

                ts1, ts3 = r1['phase_ts_ns'], r3['phase_ts_ns']
                # Confirm r3 queued /encode BEFORE r1 queued /decode, yet r1's /decode ran BEFORE r3's /encode!
                assert ts3['fa_enc_submit_ns'] < ts1['fa_dec_submit_ns'], (
                    'Test timing setup did not enqueue r3 /encode before r1 /decode'
                )
                assert ts1['fa_dec_acquired_ns'] < ts3['fa_enc_acquired_ns'], (
                    'decode_first failed: queued /encode ran ahead of waiting /decode!'
                )
                fake_calls = [
                    {'request_id': r['request_id'], 'response': r}
                    for r in (r1, r2, r3)
                ]
                _, tl = analyze_fa_lock_timeline(fake_calls)
                assert tl['priority_inversion_requests'] == 0, tl
            finally:
                proc.terminate()
                assert proc.wait(timeout=10) == 0
    finally:
        asr_srv.shutdown()
        asr_srv.server_close()

    return 'live HTTP decode_first preemption: waiting /decode jumps strictly ahead of earlier-queued /encode (0 inversions)'


def main():
    if not __debug__:
        raise RuntimeError('requires Python assertions')
    checks = [
        test_stratified_selector(),
        test_priority_lock_unit(),
        test_fa_process_exception_release_ts(),
        test_pipeline_concurrency_and_timestamps(),
        test_pipeline_decode_first_live(),
        test_launcher_and_env(),
        test_memory_guard(),
        test_check_device(),
        test_auditor_xrt_identity_and_resume(),
    ]
    print(json.dumps({'status': 'passed', 'scope': 'zero-model stubs only', 'checks': checks}, indent=2))


if __name__ == '__main__':
    main()
