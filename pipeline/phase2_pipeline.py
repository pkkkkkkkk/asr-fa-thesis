#!/usr/bin/env python3
"""Concurrent ASR + FA encoder pipeline; paths and placement come from project config.

FA_COMPUTE_MODE selects cpu, gpu_encoder, gpu_decoder, or both.
The default is both FA encoder and decoder on GPU.
"""
import argparse
from contextlib import contextmanager
import heapq
import json
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.parse
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_config import load_config, runtime_env, validate

try:
    import audioop
except ImportError:
    audioop = None

CONFIG = load_config()
ASR_URL = f"http://{CONFIG['network']['host']}:{CONFIG['network']['asr_port']}"
FA_BIN = CONFIG['paths']['fa_binary']
FA_MODEL = CONFIG['paths']['fa_model']


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _merge_ts(phase_ts, prefix, ts):
    for key in ("submit_ns", "acquired_ns", "release_ns", "done_ns"):
        if key in ts:
            phase_ts[f"{prefix}_{key}"] = ts[key]


FA_SERIAL_OVERLAP = _env_flag("FA_SERIAL_OVERLAP")
FA_LOCK_POLICIES = ("plain", "decode_first")
FA_LOCK_PRIORITY_CONTROL = 0
FA_LOCK_PRIORITY_DECODE = 1
FA_LOCK_PRIORITY_ENCODE = 2


def _resolve_lock_policy(value=None):
    raw = (value if value is not None else os.environ.get("FA_LOCK_POLICY", "plain")).strip().lower()
    if raw not in FA_LOCK_POLICIES:
        raise ValueError(f"Unsupported FA_LOCK_POLICY: {raw!r}; expected one of {FA_LOCK_POLICIES}")
    return raw


FA_LOCK_POLICY = _resolve_lock_policy()


class _PlainLock:
    """Thin wrapper around threading.Lock matching _PriorityLock's interface."""

    def __init__(self):
        self._lock = threading.Lock()

    def acquire(self, priority=FA_LOCK_PRIORITY_ENCODE):
        self._lock.acquire()

    def release(self):
        self._lock.release()

    @contextmanager
    def hold(self, priority=FA_LOCK_PRIORITY_ENCODE):
        self._lock.acquire()
        try:
            yield
        finally:
            self._lock.release()

    def __enter__(self):
        self._lock.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._lock.release()
        return False


class _PriorityLock:
    """Non-preemptive priority mutex with strict FIFO ordering within each priority level.

    Lower priority value acquires first: 0=control/drop, 1=/decode, 2=/encode.
    """

    def __init__(self):
        self._cond = threading.Condition()
        self._held = False
        self._seq = 0
        self._waiters = []

    def acquire(self, priority=FA_LOCK_PRIORITY_ENCODE):
        with self._cond:
            if not self._held and not self._waiters:
                self._held = True
                return
            self._seq += 1
            ticket = (int(priority), self._seq)
            heapq.heappush(self._waiters, ticket)
            try:
                while self._held or self._waiters[0] != ticket:
                    self._cond.wait()
                heapq.heappop(self._waiters)
                self._held = True
            except BaseException:
                if ticket in self._waiters:
                    self._waiters.remove(ticket)
                    heapq.heapify(self._waiters)
                    self._cond.notify_all()
                raise

    def release(self):
        with self._cond:
            if not self._held:
                raise RuntimeError("release unlocked _PriorityLock")
            self._held = False
            self._cond.notify_all()

    @contextmanager
    def hold(self, priority=FA_LOCK_PRIORITY_ENCODE):
        self.acquire(priority)
        try:
            yield
        finally:
            self.release()

    def __enter__(self):
        self.acquire(FA_LOCK_PRIORITY_CONTROL)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


class FASession(NamedTuple):
    generation: int
    sid: str


class FAProcess:
    def __init__(self, lock_policy=None):
        self.proc = None
        self.lock_policy = _resolve_lock_policy(lock_policy if lock_policy is not None else FA_LOCK_POLICY)
        self.lock = _PriorityLock() if self.lock_policy == "decode_first" else _PlainLock()
        self.ready = False
        self.generation = 0
        self.stopping = threading.Event()

    def start(self):
        with self.lock.hold(FA_LOCK_PRIORITY_CONTROL):
            self._ensure_ready()

    def _ensure_ready(self):
        """Called under lock. Only a new /encode can start another generation."""
        if self.stopping.is_set():
            raise RuntimeError("FA is stopping")
        if self.ready and self.proc.poll() is None:
            return
        self._close_child()
        cmd = [FA_BIN, "-m", FA_MODEL]
        if CONFIG["runtime"].get("fa_backend") == "llama":
            cmd += ["-t", str(CONFIG["runtime"]["fa_threads"]), "--mmproj", CONFIG["paths"]["fa_mmproj"]]
        else:
            cmd += ["--align", "--server", "--no-timing", "-t", str(CONFIG["runtime"]["fa_threads"])]
        proc = self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
            env=runtime_env(CONFIG, os.environ.get("FA_COMPUTE_MODE"), component="fa"),
        )
        self.generation += 1
        ready = threading.Event()
        self.reader = threading.Thread(target=self._drain, args=(proc, ready), daemon=True)
        self.reader.start()
        deadline = time.monotonic() + 120
        try:
            while not ready.wait(0.2):
                if self.stopping.is_set() or proc.poll() is not None:
                    raise RuntimeError("FA stopped during startup")
                if time.monotonic() >= deadline:
                    raise TimeoutError("FA not ready")
            if self.stopping.is_set() or proc.poll() is not None:
                raise RuntimeError("FA died at startup")
            self.ready = True
        except BaseException:
            self._close_child()
            raise

    @staticmethod
    def _drain(proc, ready):
        for line in proc.stderr:
            if "Ready." in line:
                ready.set()
            sys.stderr.write(f"[FA] {line}")
            sys.stderr.flush()

    def _close_child(self, graceful=False):
        self.ready = False
        proc = self.proc
        if proc is None:
            return
        if graceful and proc.poll() is None:
            try:
                proc.stdin.write("/quit\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=5)
        self.reader.join(timeout=2)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass
        self.proc = None

    def _exchange(self, command, timeout=180):
        # No pipelining on this pipe. A partial, late or malformed response
        # invalidates the child before another command can use it.
        try:
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()
            deadline = time.monotonic() + timeout
            line = bytearray()
            while not self.stopping.is_set():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("FA timeout")
                if not select.select([self.proc.stdout], [], [], min(0.25, left))[0]:
                    continue
                data = os.read(self.proc.stdout.fileno(), 65536)
                if not data:
                    raise RuntimeError("FA no response")
                line.extend(data)
                if b"\n" in data:
                    result = json.loads(line)
                    if not isinstance(result, dict):
                        raise RuntimeError("Invalid FA response")
                    return result
            raise RuntimeError("FA is stopping")
        except Exception:
            self._close_child()
            raise

    def _owns(self, session):
        return (isinstance(session, FASession) and session.generation == self.generation
                and self.ready and not self.stopping.is_set() and self.proc.poll() is None)

    def encode(self, audio_path, ts_out=None):
        ts = ts_out if ts_out is not None else {}
        submit_ns = time.monotonic_ns()
        ts["submit_ns"] = submit_ns
        try:
            with self.lock.hold(FA_LOCK_PRIORITY_ENCODE):
                acquired_ns = time.monotonic_ns()
                ts["acquired_ns"] = acquired_ns
                lock_wait_ms = (acquired_ns - submit_ns) / 1e6
                try:
                    self._ensure_ready()
                    result = self._exchange(f"/encode {audio_path}")
                    if result.get('success'):
                        sid = result.get('session')
                        if not isinstance(sid, str) or not sid or any(c.isspace() for c in sid):
                            self._close_child()
                            raise RuntimeError("Missing or invalid FA session")
                        result['session'] = FASession(self.generation, sid)
                    result['lock_wait_ms'] = lock_wait_ms
                finally:
                    ts["release_ns"] = time.monotonic_ns()
        finally:
            ts["done_ns"] = time.monotonic_ns()
        result['lock_ts_ns'] = dict(ts)
        return result

    def decode(self, session, text, lang, ts_out=None):
        ts = ts_out if ts_out is not None else {}
        submit_ns = time.monotonic_ns()
        ts["submit_ns"] = submit_ns
        try:
            with self.lock.hold(FA_LOCK_PRIORITY_DECODE):
                acquired_ns = time.monotonic_ns()
                ts["acquired_ns"] = acquired_ns
                lock_wait_ms = (acquired_ns - submit_ns) / 1e6
                try:
                    if not self._owns(session):
                        raise RuntimeError("FA session expired after process exit or restart")
                    tmp = os.path.join(tempfile.gettempdir(), f"fa_text_{uuid.uuid4().hex}.txt")
                    try:
                        with open(tmp, "w", encoding="utf-8") as f:
                            f.write(text)
                        result = self._exchange(f"/decode {session.sid} @{tmp} {lang}")
                        if result.get("success") and result.get("session") != session.sid:
                            self._close_child()
                            raise RuntimeError("FA returned a different session")
                        result['lock_wait_ms'] = lock_wait_ms
                    finally:
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                finally:
                    ts["release_ns"] = time.monotonic_ns()
        finally:
            ts["done_ns"] = time.monotonic_ns()
        result['lock_ts_ns'] = dict(ts)
        return result

    def drop(self, session):
        """A stale handle may name an unrelated session in the new child."""
        try:
            with self.lock.hold(FA_LOCK_PRIORITY_CONTROL):
                if self._owns(session):
                    return self._exchange(f"/drop {session.sid}", timeout=30)
        except Exception:
            pass

    def stop(self):
        self.stopping.set()
        with self.lock.hold(FA_LOCK_PRIORITY_CONTROL):
            self._close_child(graceful=True)


def segment_chinese(text):
    parts = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            parts.append(f" {ch} ")
        else:
            parts.append(ch)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def llama_fa_text(text):
    # Qwen3ForceAlignProcessor.tokenize_space_lang. Preserve the original ASR response separately.
    cleaned = " ".join("".join(c for c in word if c.isalnum() or c == "'") for word in text.split())
    return " ".join(re.sub(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ceaf])",
                           r" \1 ", cleaned).split())


def extract_transcript(raw):
    m = re.search(r"<asr_text>(.*?)(?:</asr_text>|$)", raw, re.S)
    return (m.group(1).strip() if m else raw.strip())


def detect_language(raw):
    m = re.search(r"language\s+([A-Za-z]+)", raw)
    return m.group(1).lower() if m else "zh"


def normalize_to_16k(src_path):
    """Return (path, cleanup_path) for a 16kHz mono PCM16 WAV.

    Identical to production pipeline_server.py: if the input is already
    16k/mono/16-bit the original path is returned unchanged (bit-exact).
    Non-PCM-WAV inputs are passed through and FA will report a clear error.
    """
    if audioop is None:
        raise RuntimeError("audioop unavailable (Python 3.13+); install audioop-lts")

    try:
        with wave.open(src_path, "rb") as w:
            src_rate = w.getframerate()
            src_channels = w.getnchannels()
            src_width = w.getsampwidth()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError) as e:
        sys.stderr.write(f"[phase2] normalize: not a PCM WAV ({e}); pass through\n")
        sys.stderr.flush()
        return src_path, None

    if src_rate == 16000 and src_channels == 1 and src_width == 2:
        return src_path, None

    if src_width != 2:
        if src_width == 1:
            frames = audioop.bias(frames, 1, -128)  # unsigned 8-bit -> signed
        frames = audioop.lin2lin(frames, src_width, 2)
    if src_channels > 1:
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    if src_rate != 16000:
        frames, _ = audioop.ratecv(frames, 2, 1, src_rate, 16000, None)

    fd, out_path = tempfile.mkstemp(prefix="fa16k_", suffix=".wav")
    os.close(fd)
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(frames)

    sys.stderr.write(
        f"[phase2] normalize: {src_rate}Hz/{src_channels}ch/{src_width * 8}bit"
        f" -> 16000Hz/1ch/16bit ({len(frames)} bytes)\n")
    sys.stderr.flush()
    return out_path, out_path


def asr_transcribe(audio_path, lang=None, request_id=None):
    t0 = time.monotonic()
    boundary = f"----FormBoundary{uuid.uuid4().hex}"
    with open(audio_path, "rb") as f:
        audio = f.read()
    parts = [
        f"--{boundary}".encode(),
        b'Content-Disposition: form-data; name="file"; filename="audio.wav"',
        b"Content-Type: audio/wav",
        b"",
        audio,
    ]
    if lang:
        parts += [
            f"--{boundary}".encode(),
            b'Content-Disposition: form-data; name="language"',
            b"",
            lang.encode(),
        ]
    parts.append(f"--{boundary}--".encode())
    body = b"\r\n".join(parts)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if request_id:
        headers["X-Request-Id"] = request_id
    req = urllib.request.Request(
        f"{ASR_URL}/v1/audio/transcriptions", data=body, headers=headers,
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode())
    return result.get("text", ""), time.monotonic() - t0, result.get("timings", {})


def timed_asr(audio_path, lang=None, request_id=None):
    start_ns = time.monotonic_ns()
    raw_text, _elapsed, asr_profile = asr_transcribe(audio_path, lang, request_id=request_id)
    end_ns = time.monotonic_ns()
    return raw_text, (end_ns - start_ns) / 1e9, asr_profile, start_ns, end_ns


FA = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[http] " + (fmt % args) + "\n")

    def _json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {
                "status": "ok",
                "fa_ready": bool(FA and FA.ready and (child := FA.proc) and child.poll() is None),
                "asr_url": ASR_URL,
                "serial_overlap": FA_SERIAL_OVERLAP,
                "fa_lock_policy": FA.lock_policy if FA else FA_LOCK_POLICY,
            })
        else:
            self._json(200, {"service": "phase2 async ASR+FA", "endpoints": ["POST /pipeline"]})

    def do_POST(self):
        if self.path != "/pipeline":
            self._json(404, {"error": "not found"})
            return
        self._handle()

    def _handle(self):
        req_start_ns = time.monotonic_ns()
        req_id = (self.headers.get("X-Request-Id") or "").strip() or uuid.uuid4().hex
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            self._json(400, {"error": "multipart required", "request_id": req_id})
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        boundary = ctype.split("boundary=")[1].strip().strip('"')
        audio = None
        lang = ""
        for part in body.split(f"--{boundary}".encode()):
            if b"Content-Disposition" not in part:
                continue
            head, _, content = part.partition(b"\r\n\r\n")
            head = head.decode("utf-8", "replace")
            content = content.rstrip(b"\r\n").rstrip(b"--").rstrip(b"\r\n")
            if 'name="audio"' in head or 'name="file"' in head:
                audio = content
            elif 'name="language"' in head:
                lang = content.decode("utf-8", "replace").strip()
        if audio is None:
            self._json(400, {"error": "no audio", "request_id": req_id})
            return

        src = os.path.join(tempfile.gettempdir(), f"phase2_{uuid.uuid4().hex}.wav")
        with open(src, "wb") as f:
            f.write(audio)
        recv_done_ns = time.monotonic_ns()
        fa_audio = src
        cleanup = None
        session = None
        fa_session_id = None
        fa_generation = None
        serial_overlap = FA_SERIAL_OVERLAP
        enc_ts = {}
        dec_ts = {}
        phase_ts = {
            "req_start_ns": req_start_ns,
            "recv_done_ns": recv_done_ns,
        }
        try:
            phase_ts["norm_start_ns"] = time.monotonic_ns()
            fa_audio, cleanup = normalize_to_16k(src)
            phase_ts["norm_end_ns"] = time.monotonic_ns()

            # Both R1 (overlap) and R1-serial use the same worker pool; only join order differs.
            with ThreadPoolExecutor(max_workers=1) as ex:
                phase_ts["asr_submit_ns"] = time.monotonic_ns()
                asr_future = ex.submit(timed_asr, src, lang or None, req_id)
                if serial_overlap:
                    raw_text, asr_s, asr_profile, asr_start_ns, asr_end_ns = asr_future.result()
                    phase_ts["asr_start_ns"] = asr_start_ns
                    phase_ts["asr_end_ns"] = asr_end_ns
                    phase_ts["asr_join_ns"] = time.monotonic_ns()
                    try:
                        enc = FA.encode(fa_audio, ts_out=enc_ts)
                    finally:
                        _merge_ts(phase_ts, "fa_enc", enc_ts)
                    if not enc.get("success"):
                        self._json(500, {"error": "FA encode failed", "request_id": req_id,
                                         "detail": enc, "phase_ts_ns": phase_ts})
                        return
                    session = enc.get("session")
                    fa_session_id, fa_generation = session.sid, session.generation
                else:
                    try:
                        enc = FA.encode(fa_audio, ts_out=enc_ts)
                    finally:
                        _merge_ts(phase_ts, "fa_enc", enc_ts)
                    if not enc.get("success"):
                        self._json(500, {"error": "FA encode failed", "request_id": req_id,
                                         "detail": enc, "phase_ts_ns": phase_ts})
                        return
                    # Held until the decode below consumes it; the finally block
                    # releases it if anything in between fails.
                    session = enc.get("session")
                    fa_session_id, fa_generation = session.sid, session.generation

                    raw_text, asr_s, asr_profile, asr_start_ns, asr_end_ns = asr_future.result()
                    phase_ts["asr_start_ns"] = asr_start_ns
                    phase_ts["asr_end_ns"] = asr_end_ns
                    phase_ts["asr_join_ns"] = time.monotonic_ns()

            fa_meta = {
                "session_id": fa_session_id,
                "generation": fa_generation,
                "serial_overlap": serial_overlap,
                "lock_policy": FA.lock_policy if FA else FA_LOCK_POLICY,
            }
            if not raw_text:
                self._json(500, {"error": "ASR empty", "request_id": req_id,
                                 "fa_meta": fa_meta, "phase_ts_ns": phase_ts})
                return
            transcript = extract_transcript(raw_text)
            use_lang = lang or detect_language(raw_text)
            fa_text = (llama_fa_text(transcript) if CONFIG["runtime"].get("fa_backend") == "llama"
                       else segment_chinese(transcript))

            try:
                dec = FA.decode(session, fa_text, use_lang, ts_out=dec_ts)
            finally:
                _merge_ts(phase_ts, "fa_dec", dec_ts)
            if dec.get("session") == session.sid:
                session = None  # CLI confirms consumption; otherwise finally attempts /drop.
            if not dec.get("success"):
                self._json(500, {"error": "FA decode failed", "request_id": req_id,
                                 "fa_meta": fa_meta, "detail": dec, "phase_ts_ns": phase_ts})
                return

            fa_enc_s = (enc_ts["done_ns"] - enc_ts["submit_ns"]) / 1e9
            fa_dec_s = (dec_ts["done_ns"] - dec_ts["submit_ns"]) / 1e9
            total = (dec_ts["done_ns"] - phase_ts["norm_start_ns"]) / 1e9
            fa_mel_ms = float(enc.get("t_mel_ms", 0))
            fa_encode_only_ms = float(enc.get("t_encode_ms", 0))
            phase_ts["resp_ready_ns"] = time.monotonic_ns()
            self._json(200, {
                "success": True,
                "request_id": req_id,
                "text": transcript,
                "language": use_lang,
                "words": dec.get("words", []),
                "asr_profile": asr_profile,
                "fa_meta": fa_meta,
                "timing": {
                    "asr_s": round(asr_s, 3),
                    "fa_encode_s": round(fa_enc_s, 3),
                    "fa_decode_s": round(fa_dec_s, 3),
                    "fa_s": round(fa_enc_s + fa_dec_s, 3),
                    "total_s": round(total, 3),
                    "overlap_s": round(max(0.0, asr_s + fa_enc_s + fa_dec_s - total), 3),
                    "fa_encode_lock_wait_s": round(enc.get("lock_wait_ms", 0) / 1000, 6),
                    "fa_decode_lock_wait_s": round(dec.get("lock_wait_ms", 0) / 1000, 6),
                    "fa_encode_compute_s": round((fa_mel_ms + fa_encode_only_ms) / 1000, 6),
                    "fa_decode_compute_s": round(dec.get("t_decode_ms", 0) / 1000, 6),
                    "fa_mel_ms": round(fa_mel_ms, 4),
                    "fa_encode_only_ms": round(fa_encode_only_ms, 4),
                },
                "phase_ts_ns": phase_ts,
            })
        except Exception as e:
            self._json(500, {
                "error": str(e),
                "request_id": req_id,
                "fa_meta": {
                    "session_id": fa_session_id,
                    "generation": fa_generation,
                    "serial_overlap": serial_overlap,
                    "lock_policy": FA.lock_policy if FA else FA_LOCK_POLICY,
                },
                "phase_ts_ns": phase_ts,
            })
        finally:
            if session:
                FA.drop(session)
            for p in {src, cleanup}:
                if p and p != src:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            try:
                os.unlink(src)
            except OSError:
                pass


def asr_base_url(value):
    try:
        parts = urllib.parse.urlsplit(value)
        valid = (parts.scheme in {"http", "https"} and parts.hostname
                 and not parts.username and not parts.password
                 and not parts.query and not parts.fragment)
        _ = parts.port
    except ValueError:
        valid = False
    if not valid:
        raise argparse.ArgumentTypeError("expected an HTTP(S) ASR base URL without credentials/query/fragment")
    return value.rstrip("/")


def main():
    global FA, ASR_URL, CONFIG, FA_BIN, FA_MODEL, FA_SERIAL_OVERLAP, FA_LOCK_POLICY
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--asr-url", type=asr_base_url,
                    help="ASR base URL (default: %(default)s)")
    ap.add_argument("--fa-serial", action="store_true", default=False,
                    help="Run ASR before FA encode (disable overlap; or set FA_SERIAL_OVERLAP=1)")
    ap.add_argument("--fa-lock-policy", choices=FA_LOCK_POLICIES, default=None,
                    help="FAProcess lock scheduling policy (default: plain; or set FA_LOCK_POLICY)")
    args = ap.parse_args()
    CONFIG = load_config(args.config)
    validate(CONFIG)
    os.environ['THESIS_CONFIG'] = CONFIG['_file']
    FA_SERIAL_OVERLAP = bool(args.fa_serial or _env_flag("FA_SERIAL_OVERLAP"))
    if FA_SERIAL_OVERLAP:
        os.environ['FA_SERIAL_OVERLAP'] = '1'
    FA_LOCK_POLICY = _resolve_lock_policy(args.fa_lock_policy)
    os.environ['FA_LOCK_POLICY'] = FA_LOCK_POLICY
    args.host = args.host or CONFIG['network']['host']
    args.port = args.port if args.port is not None else CONFIG['network']['pipeline_port']
    if not 8090 <= args.port <= 65535 or args.port in (8088, 8765):
        ap.error('Use a temporary pipeline port >=8090')
    ASR_URL = args.asr_url or f"http://{CONFIG['network']['host']}:{CONFIG['network']['asr_port']}"
    FA_BIN = CONFIG['paths']['fa_binary']
    FA_MODEL = CONFIG['paths']['fa_model']

    def request_stop(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    FA = FAProcess(lock_policy=FA_LOCK_POLICY)
    srv = None
    try:
        FA.start()
        srv = ThreadingHTTPServer((args.host, args.port), Handler)
        srv.daemon_threads = True
        print(f"[phase2] FA ready; ASR={ASR_URL}; serial_overlap={FA_SERIAL_OVERLAP}; "
              f"fa_lock_policy={FA.lock_policy}; listening on {args.host}:{args.port}", flush=True)
        srv.serve_forever()
    finally:
        if srv is not None:
            srv.server_close()
        FA.stop()


if __name__ == "__main__":
    main()
