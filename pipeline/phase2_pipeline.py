#!/usr/bin/env python3
"""Concurrent ASR + FA encoder pipeline; paths and placement come from project config.

FA_COMPUTE_MODE selects cpu, gpu_encoder, gpu_decoder, or both.
The default is both FA encoder and decoder on GPU.
"""
import argparse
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


class FASession(NamedTuple):
    generation: int
    sid: str


class FAProcess:
    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()
        self.ready = False
        self.generation = 0
        self.stopping = threading.Event()

    def start(self):
        with self.lock:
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

    def encode(self, audio_path):
        queued_at = time.perf_counter()
        with self.lock:
            lock_wait_ms = (time.perf_counter() - queued_at) * 1000
            self._ensure_ready()
            result = self._exchange(f"/encode {audio_path}")
            if result.get('success'):
                sid = result.get('session')
                if not isinstance(sid, str) or not sid or any(c.isspace() for c in sid):
                    self._close_child()
                    raise RuntimeError("Missing or invalid FA session")
                result['session'] = FASession(self.generation, sid)
            result['lock_wait_ms'] = lock_wait_ms
            return result

    def decode(self, session, text, lang):
        queued_at = time.perf_counter()
        with self.lock:
            lock_wait_ms = (time.perf_counter() - queued_at) * 1000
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
                return result
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def drop(self, session):
        """A stale handle may name an unrelated session in the new child."""
        try:
            with self.lock:
                if self._owns(session):
                    return self._exchange(f"/drop {session.sid}", timeout=30)
        except Exception:
            pass

    def stop(self):
        self.stopping.set()
        with self.lock:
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


def asr_transcribe(audio_path, lang=None):
    t0 = time.time()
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
    req = urllib.request.Request(
        f"{ASR_URL}/v1/audio/transcriptions", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read().decode())
    return result.get("text", ""), time.time() - t0, result.get("timings", {})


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
            })
        else:
            self._json(200, {"service": "phase2 async ASR+FA", "endpoints": ["POST /pipeline"]})

    def do_POST(self):
        if self.path != "/pipeline":
            self._json(404, {"error": "not found"})
            return
        self._handle()

    def _handle(self):
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            self._json(400, {"error": "multipart required"})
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
            self._json(400, {"error": "no audio"})
            return

        src = os.path.join(tempfile.gettempdir(), f"phase2_{uuid.uuid4().hex}.wav")
        with open(src, "wb") as f:
            f.write(audio)
        fa_audio = src
        cleanup = None
        session = None
        try:
            t0 = time.time()
            fa_audio, cleanup = normalize_to_16k(src)

            # Start ASR and GPU FA encode at the same time.
            with ThreadPoolExecutor(max_workers=1) as ex:
                t_asr = time.time()
                asr_future = ex.submit(asr_transcribe, src, lang or None)
                t_enc = time.time()
                enc = FA.encode(fa_audio)
                t_enc_done = time.time()
                if not enc.get("success"):
                    self._json(500, {"error": "FA encode failed", "detail": enc})
                    return
                # Held until the decode below consumes it; the finally block
                # releases it if anything in between fails.
                session = enc.get("session")

                raw_text, asr_s, asr_profile = asr_future.result()
                t_asr_done = time.time()

            if not raw_text:
                self._json(500, {"error": "ASR empty"})
                return
            transcript = extract_transcript(raw_text)
            use_lang = lang or detect_language(raw_text)
            fa_text = (llama_fa_text(transcript) if CONFIG["runtime"].get("fa_backend") == "llama"
                       else segment_chinese(transcript))

            t_dec = time.time()
            dec = FA.decode(session, fa_text, use_lang)
            if dec.get("session") == session.sid:
                session = None  # CLI confirms consumption; otherwise finally attempts /drop.
            t_dec_done = time.time()
            if not dec.get("success"):
                self._json(500, {"error": "FA decode failed", "detail": dec})
                return

            total = t_dec_done - t0
            self._json(200, {
                "success": True,
                "text": transcript,
                "language": use_lang,
                "words": dec.get("words", []),
                "asr_profile": asr_profile,
                "timing": {
                    "asr_s": round(asr_s, 3),
                    "fa_encode_s": round(t_enc_done - t_enc, 3),
                    "fa_decode_s": round(t_dec_done - t_dec, 3),
                    "fa_s": round((t_enc_done - t_enc) + (t_dec_done - t_dec), 3),
                    "total_s": round(total, 3),
                    "overlap_s": round(max(0.0, asr_s + (t_enc_done - t_enc) + (t_dec_done - t_dec) - total), 3),
                    "fa_encode_lock_wait_s": round(enc.get("lock_wait_ms", 0) / 1000, 6),
                    "fa_decode_lock_wait_s": round(dec.get("lock_wait_ms", 0) / 1000, 6),
                    "fa_encode_compute_s": round((enc.get("t_mel_ms", 0) + enc.get("t_encode_ms", 0)) / 1000, 6),
                    "fa_decode_compute_s": round(dec.get("t_decode_ms", 0) / 1000, 6),
                },
            })
        except Exception as e:
            self._json(500, {"error": str(e)})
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
    global FA, ASR_URL, CONFIG, FA_BIN, FA_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--asr-url", type=asr_base_url,
                    help="ASR base URL (default: %(default)s)")
    args = ap.parse_args()
    CONFIG = load_config(args.config)
    validate(CONFIG)
    os.environ['THESIS_CONFIG'] = CONFIG['_file']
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
    FA = FAProcess()
    srv = None
    try:
        FA.start()
        srv = ThreadingHTTPServer((args.host, args.port), Handler)
        srv.daemon_threads = True
        print(f"[phase2] FA ready; ASR={ASR_URL}; listening on {args.host}:{args.port}", flush=True)
        srv.serve_forever()
    finally:
        if srv is not None:
            srv.server_close()
        FA.stop()


if __name__ == "__main__":
    main()
