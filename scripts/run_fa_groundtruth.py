#!/usr/bin/env python3
"""Human-annotated FA ground-truth benchmark on wordvoice-5a-human-zh (200 Mandarin utterances).

Supports three composable stages:
  1. official-ref    : Official PyTorch CPU FP32 Qwen3-ForcedAligner-0.6B with Oracle human text
                       (no llama-server / llama-fa started; safe alongside production if >=8 GiB RAM free).
  2. oracle-llama-fa : Unified llama-fa (FAProcess) with Oracle human text (requires idle model processes).
  3. e2e-paired      : Matched alternating AB/BA full pipeline (GPU B* vs NPU npu-sync, default dual
                       repetition controls, single slot; requires idle model processes).
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import wave

from fa_gt_metrics import block_layout, boundary_valid, norm_text
from project_config import ROOT, asset, load_config, runtime_env, validate
from run_aishell_pipeline import WARM, check_device, shapes
from run_encoder_real_profile import LOCK as WINDOW_LOCK, durable, sha
from run_mtmd_async_prefetch import LOCK
from run_pipeline import add_repetition_options, check_idle, plan_for, running
from run_placement_ab import available_bytes, descendant_ids, pipeline_request, process_ids, rss_bytes

DATA = ROOT / "results/datasets/wordvoice-5a-human-zh"
MANIFEST_SHA256 = "226c8eb4f8452ff03e44ebd6031e26ae2e78f18b33bd12a7c413986c440533a3"
OFFICIAL_PYTHON = Path.home() / "work/fa-ref/venv/bin/python"
OFFICIAL_MODEL_DIR = Path.home() / "work/fa-ref/Qwen3-ForcedAligner-0.6B"
SHUFFLE_SEED = 20261224
MIN_AVAIL_BYTES = 8 * 1024**3


def load_dataset(expected_manifest_sha: str | None = MANIFEST_SHA256):
    manifest = DATA / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest}")
    digest = sha(manifest)
    if expected_manifest_sha and digest != expected_manifest_sha:
        raise ValueError(f"Manifest SHA mismatch: {digest} != {expected_manifest_sha}")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 200, f"expected 200 utterances, got {len(rows)}"
    assert len({r["sample_id"] for r in rows}) == len(rows)
    for r in rows:
        wav_path = DATA / r["audio_filepath"]
        assert wav_path.is_file() and sha(wav_path) == r["sha256"], f"bad wav {r['sample_id']}"
        assert shapes(wav_path) == r["windows"], f"window mismatch {r['sample_id']}"
        assert r["gt_words"] and boundary_valid(r["gt_words"], r["duration_s"], slack_s=0.06)
    return rows, digest


def shuffled_rows(rows):
    out = list(rows)
    random.Random(SHUFFLE_SEED).shuffle(out)
    return out


def require_memory(min_bytes: int = MIN_AVAIL_BYTES):
    avail = available_bytes()
    if avail < min_bytes:
        raise RuntimeError(f"available memory too low: {avail / 2**30:.2f} GiB < {min_bytes / 2**30:.2f} GiB")
    return avail


def run_official_ref(run_dir: Path, rows, manifest_sha: str, threads: int = 4):
    """Run official PyTorch CPU FP32 Qwen3-ForcedAligner-0.6B via fa-ref venv."""
    if not OFFICIAL_PYTHON.is_file():
        raise FileNotFoundError(f"Missing official FA python: {OFFICIAL_PYTHON}")
    if not OFFICIAL_MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Missing official FA model dir: {OFFICIAL_MODEL_DIR}")
    require_memory()
    run_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = run_dir / "official_ref.jsonl"
    meta_path = run_dir / "official_ref_meta.json"
    if out_jsonl.exists() and meta_path.exists():
        existing = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(existing) == len(rows):
            print(f"[official-ref] already complete ({len(existing)} rows) in {out_jsonl}", flush=True)
            return

    worker_code = r"""
import json, os, sys, time
from pathlib import Path
import torch
from qwen_asr import Qwen3ForcedAligner

manifest_path = Path(sys.argv[1])
data_dir = Path(sys.argv[2])
model_dir = Path(sys.argv[3])
out_path = Path(sys.argv[4])
meta_path = Path(sys.argv[5])
threads = int(sys.argv[6])

def avail_bytes():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0

def self_rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    return 0

torch.set_num_threads(threads)
rows = [json.loads(l) for l in manifest_path.read_text(encoding='utf-8').splitlines() if l.strip()]
done_ids = set()
if out_path.exists():
    for l in out_path.read_text(encoding='utf-8').splitlines():
        if l.strip():
            done_ids.add(json.loads(l)['sample_id'])

t_load0 = time.monotonic()
model = Qwen3ForcedAligner.from_pretrained(str(model_dir), dtype=torch.float32, device_map="cpu")
load_s = time.monotonic() - t_load0
print(f"[official-ref] model loaded in {load_s:.2f}s, rss={self_rss_bytes()/2**20:.1f} MiB, avail={avail_bytes()/2**30:.2f} GiB", flush=True)

min_avail = avail_bytes()
peak_rss = self_rss_bytes()
t0 = time.monotonic()
with out_path.open('a', encoding='utf-8') as out:
    for idx, r in enumerate(rows, 1):
        if r['sample_id'] in done_ids:
            continue
        av = avail_bytes()
        min_avail = min(min_avail, av)
        if av < 8 * 1024**3:
            raise RuntimeError(f"available memory dropped below 8 GiB: {av/2**30:.2f}")
        wav = str(data_dir / r['audio_filepath'])
        ts0 = time.perf_counter()
        aligned = model.align(audio=wav, text=r['reference_text'], language='Chinese')[0]
        dt_ms = (time.perf_counter() - ts0) * 1000.0
        words = [{'word': w.text, 'start': round(float(w.start_time), 6), 'end': round(float(w.end_time), 6)} for w in aligned]
        expected_toks = r['fa_text'].split()
        actual_toks = [w['word'] for w in words]
        assert actual_toks == expected_toks, f"official token mismatch on {r['sample_id']}: {len(actual_toks)} vs {len(expected_toks)}"
        out.write(json.dumps({
            'sample_id': r['sample_id'],
            'wall_ms': round(dt_ms, 3),
            'words': words,
        }, ensure_ascii=False) + '\n')
        out.flush()
        peak_rss = max(peak_rss, self_rss_bytes())
        if idx % 20 == 0 or idx == len(rows):
            print(f"[official-ref] {idx}/{len(rows)} elapsed={time.monotonic()-t0:.1f}s rss={peak_rss/2**20:.1f}MiB min_avail={min_avail/2**30:.2f}GiB", flush=True)

meta = {
    'stage': 'official-ref',
    'model_dir': str(model_dir),
    'dtype': 'float32',
    'device': 'cpu',
    'torch_threads': threads,
    'torch_version': torch.__version__,
    'load_s': round(load_s, 3),
    'elapsed_s': round(time.monotonic() - t0, 3),
    'utterances': len(rows),
    'peak_rss_mib': round(peak_rss / 2**20, 1),
    'min_available_gib': round(min_avail / 2**30, 3),
}
meta_path.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
print("[official-ref] done", json.dumps(meta), flush=True)
"""
    cmd = [
        str(OFFICIAL_PYTHON), "-u", "-c", worker_code,
        str(DATA / "manifest.jsonl"), str(DATA), str(OFFICIAL_MODEL_DIR),
        str(out_jsonl), str(meta_path), str(threads),
    ]
    subprocess.run(cmd, check=True)
    # Attach manifest sha
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["manifest_sha256"] = manifest_sha
    durable(meta_path, meta)


def run_oracle_llama_fa(run_dir: Path, cfg, rows, manifest_sha: str, fa_mode: str = "both"):
    """Run unified llama-fa (FAProcess) with Oracle human text on all 200 utterances."""
    from contextlib import ExitStack
    sys.path.insert(0, str(ROOT / "pipeline"))
    os.environ["THESIS_CONFIG"] = str(cfg["_file"])
    os.environ["FA_COMPUTE_MODE"] = fa_mode
    import phase2_pipeline as pipeline

    run_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if fa_mode == "both" else f"_{fa_mode}"
    out_jsonl = run_dir / f"oracle_llama_fa{suffix}.jsonl"
    meta_path = run_dir / f"oracle_llama_fa{suffix}_meta.json"
    if out_jsonl.exists():
        raise FileExistsError(f"Output already exists (refusing overwrite): {out_jsonl}")

    with ExitStack() as stack:
        for lock_path in (LOCK, WINDOW_LOCK):
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fcntl.flock(stack.enter_context(lock_path.open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle(cfg["network"])
        fa = pipeline.FAProcess()
        min_avail = require_memory()
        peak_rss = 0
        t0 = time.monotonic()
        fa_pid = None
        try:
            fa.start()
            fa_pid = fa.proc.pid
            ready_s = time.monotonic() - t0
            print(f"[oracle-llama-fa:{fa_mode}] ready in {ready_s:.2f}s (pid={fa_pid})", flush=True)
            # Warmup using pinned synthetic clips
            for wpath, wtext in ((WARM[0], "今 天 我 们 一 起 测 试 语 音 识 别 和 时 间 对 齐"),
                                 (WARM[1], "今 天 我 们 一 起 测 试 语 音 识 别 和 时 间 对 齐 " * 3)):
                enc = fa.encode(str(wpath))
                assert enc.get("success"), f"warmup encode failed: {enc}"
                dec = fa.decode(enc["session"], wtext.strip(), "zh")
                assert dec.get("success"), f"warmup decode failed: {dec}"

            t_meas = time.monotonic()
            with out_jsonl.open("x", encoding="utf-8") as out:
                for idx, r in enumerate(rows, 1):
                    av = require_memory()
                    min_avail = min(min_avail, av)
                    wav = str(DATA / r["audio_filepath"])
                    ts0 = time.perf_counter()
                    enc = fa.encode(wav)
                    assert enc.get("success"), f"encode failed on {r['sample_id']}: {enc}"
                    dec = fa.decode(enc["session"], r["fa_text"], "zh")
                    wall_ms = (time.perf_counter() - ts0) * 1000.0
                    assert dec.get("success"), f"decode failed on {r['sample_id']}: {dec}"
                    words = dec["words"]
                    assert [w["word"] for w in words] == r["fa_text"].split(), f"token mismatch on {r['sample_id']}"
                    out.write(json.dumps({
                        "sample_id": r["sample_id"],
                        "wall_ms": round(wall_ms, 3),
                        "fa_mel_ms": round(float(enc.get("t_mel_ms", 0.0)), 3),
                        "fa_encode_ms": round(float(enc.get("t_encode_ms", 0.0)), 3),
                        "fa_decode_ms": round(float(dec.get("t_decode_ms", 0.0)), 3),
                        "n_audio_frames": enc.get("n_audio_frames"),
                        "words": words,
                    }, ensure_ascii=False) + "\n")
                    out.flush()
                    if idx % 20 == 0 or idx == len(rows):
                        peak_rss = max(peak_rss, rss_bytes(descendant_ids(fa_pid)))
                        print(f"[oracle-llama-fa:{fa_mode}] {idx}/{len(rows)} elapsed={time.monotonic()-t_meas:.1f}s "
                              f"rss={peak_rss/2**20:.1f}MiB min_avail={min_avail/2**30:.2f}GiB", flush=True)
            peak_rss = max(peak_rss, rss_bytes(descendant_ids(fa_pid)))
            elapsed_s = time.monotonic() - t_meas
        finally:
            fa.stop()
        rc = fa.proc.returncode if fa.proc is not None else 0
        check_idle(cfg["network"])

    assets = [asset(cfg, k) for k in ("fa_binary", "fa_model", "fa_mmproj", "pipeline_script")]
    meta = {
        "stage": "oracle-llama-fa",
        "fa_mode": fa_mode,
        "manifest_sha256": manifest_sha,
        "utterances": len(rows),
        "ready_s": round(ready_s, 3),
        "elapsed_s": round(elapsed_s, 3),
        "peak_rss_mib": round(peak_rss / 2**20, 1),
        "min_available_gib": round(min_avail / 2**30, 3),
        "exit_code": rc,
        "asset_sha256": {str(p): sha(p) for p in assets},
    }
    durable(meta_path, meta)
    print(f"[oracle-llama-fa:{fa_mode}] done", json.dumps({k: v for k, v in meta.items() if k != "asset_sha256"}), flush=True)


def run_e2e_block(cfg, directory: Path, mode: str, batch, repeat_guard: bool, asr_dry: bool, pause_s: float, *, pooled=False):
    directory.mkdir()
    plan = plan_for(cfg, 1, mode, repeat_guard, asr_dry)
    if pooled:
        assert mode == 'npu-sync' and repeat_guard and asr_dry
        plan['npu_variant'] = 'pooled'
    subprocess.run(["free", "-g"], check=True)
    start = time.monotonic()
    with running(cfg, plan, directory, guard_interval_s=0.1, rss_limit_bytes=8*1024**3 if pooled else None) as (asr, pipe, guard, daemon):
        ready_s = time.monotonic() - start
        fa_pid, = process_ids("llama-fa")
        assert fa_pid in descendant_ids(pipe.proc.pid)
        devices = [
            check_device(asr.proc.pid, asset(cfg, "asr_binary"), daemon.manifest_path if daemon else None),
            check_device(fa_pid, asset(cfg, "fa_binary")),
        ]
        durable(directory / "start.json", dict(plan=plan, devices=devices, ready_s=ready_s, pause_s=pause_s))
        print(f"[e2e] {directory.name} ready in {ready_s:.2f}s", flush=True)
        peak = 0
        with (directory / "requests.jsonl").open("x", encoding="utf-8") as out:
            for i, row in enumerate([None] * len(WARM) + batch):
                path = (DATA / row["audio_filepath"]) if row else WARM[i]
                guard.check()
                payload, wall = pipeline_request(path, plan["pipeline_url"])
                if ("asr_repeat_period" in payload["asr_profile"]) != repeat_guard:
                    raise RuntimeError("repeat guard mismatch")
                guard.check()
                if daemon and daemon.proc.poll() is not None:
                    raise RuntimeError("NPU bridge exited unexpectedly")
                if not Path(f"/proc/{fa_pid}").exists():
                    raise RuntimeError("FA child exited unexpectedly")
                item = dict(
                    id=row["sample_id"] if row else None,
                    wall_ms=round(wall * 1000.0, 4),
                    windows=shapes(path),
                    response=payload,
                )
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                out.flush()
                if pause_s:
                    os.fsync(out.fileno())
                    time.sleep(pause_s)
                n = i + 1 - len(WARM)
                if n == 0:
                    guard.steady = True
                if n >= 0 and (n % 10 == 0 or n == len(batch)):
                    pids = descendant_ids(asr.proc.pid) | descendant_ids(pipe.proc.pid)
                    if daemon:
                        pids |= descendant_ids(daemon.proc.pid)
                    peak = max(peak, rss_bytes(pids))
                    print(f"[e2e] {directory.name} {n}/{len(batch)} elapsed={time.monotonic()-start:.0f}s "
                          f"peak_MiB={peak/2**20:.0f} free_min_GiB={guard.stats()['min_available_gib']}", flush=True)
        guard.check()
        resources = guard.stats()
    check_idle(cfg["network"])
    durable(directory / "finish.json", dict(
        resources=resources,
        tree_peak_sampled_mib=round(peak / 2**20, 2),
        exit_codes=[asr.proc.returncode, pipe.proc.returncode],
        elapsed_s=round(time.monotonic() - start, 3),
    ))


def run_e2e_paired(run_dir: Path, cfg, rows, manifest_sha: str, *,
                   repeat_guard: bool, asr_dry: bool, block_size: int, pause_s: float):
    e2e_dir = run_dir / "e2e"
    e2e_dir.mkdir(parents=True, exist_ok=False)
    ordered = shuffled_rows(rows)
    assets = [asset(cfg, k) for k in ("asr_binary", "fa_binary", "asr_model", "asr_mmproj",
                                      "fa_model", "fa_mmproj", "pipeline_script")]
    assets += [asset(cfg, "asr_binary").parent / n for n in ("libmtmd.so.0", "libllama-server-impl.so")]
    assets += [ROOT / "scripts" / n for n in (
        "run_fa_groundtruth.py", "audit_fa_groundtruth.py", "fa_gt_metrics.py",
        "run_pipeline.py", "run_placement_ab.py", "run_aishell_pipeline.py", "midpoint_npu_bridge.py",
    )]
    assets += [Path(cfg["_file"]), *WARM]
    digests = {str(p): sha(p) for p in assets}
    durable(e2e_dir / "setup.json", dict(
        manifest_sha256=manifest_sha,
        dataset=str(DATA),
        utterances=len(ordered),
        shuffle_seed=SHUFFLE_SEED,
        block_size=block_size,
        pause_s=pause_s,
        repeat_guard=repeat_guard,
        asr_dry=asr_dry,
        config=cfg,
        sha256=digests,
    ))
    from audit_fa_groundtruth import audit_e2e_block
    counts = Counter()
    for name, mode, batch in block_layout(ordered, block_size=block_size):
        run_e2e_block(cfg, e2e_dir / name, mode, batch, repeat_guard, asr_dry, pause_s)
        calls, _ = audit_e2e_block(e2e_dir / name, mode, batch, DATA)
        counts[mode] += len(calls)
        durable(e2e_dir / "progress.json", dict(completed=dict(counts), last_block=name))
        print(f"[e2e] verified {name} completed={dict(counts)}", flush=True)
        time.sleep(1.5)
    assert all(sha(Path(p)) == d for p, d in digests.items()), "asset changed during run"
    print("[e2e] all blocks complete and verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Output directory under results/")
    parser.add_argument("--stage", choices=("preflight", "official-ref", "oracle-llama-fa", "e2e-paired", "all"),
                        required=True)
    parser.add_argument("--fa-mode", choices=("both", "cpu", "gpu_encoder", "gpu_decoder"), default="both")
    parser.add_argument("--official-threads", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=25)
    parser.add_argument("--pause-s", type=float, default=0.5)
    add_repetition_options(parser, default=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    os.umask(0o077)
    cfg = load_config(ROOT / "configs/llama-fa.json")
    validate(cfg)
    assert cfg["runtime"]["fa_backend"] == "llama" and cfg["runtime"]["fa_mode"] == "both"
    rows, manifest_sha = load_dataset()
    assert all(shapes(p) for p in WARM)

    if args.stage == "preflight":
        from midpoint_npu_bridge import DEFAULT_W2, load_midpoint_models
        assert len(load_midpoint_models(DEFAULT_W2)) == 8
        print(json.dumps({
            "status": "preflight_ok",
            "utterances": len(rows),
            "total_chars": sum(r["num_chars"] for r in rows),
            "manifest_sha256": manifest_sha,
            "official_ref_available": OFFICIAL_PYTHON.is_file() and OFFICIAL_MODEL_DIR.is_dir(),
            "mem_available_gib": round(available_bytes() / 2**30, 2),
        }, indent=2))
        return

    run_dir = args.run_dir.resolve()
    assert run_dir.is_relative_to(ROOT / "results"), f"run_dir must be under results/: {run_dir}"

    if args.stage in ("official-ref", "all"):
        run_official_ref(run_dir, rows, manifest_sha, threads=args.official_threads)
    if args.stage in ("oracle-llama-fa", "all"):
        run_oracle_llama_fa(run_dir, cfg, rows, manifest_sha, fa_mode=args.fa_mode)
    if args.stage in ("e2e-paired", "all"):
        run_e2e_paired(
            run_dir, cfg, rows, manifest_sha,
            repeat_guard=args.repeat_guard, asr_dry=args.asr_dry,
            block_size=args.block_size, pause_s=args.pause_s,
        )


if __name__ == "__main__":
    def stop(sig, frame):
        raise SystemExit(128 + sig)
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, stop)
    main()
