"""Independent CPU-only audit of Encoder diagnostic evidence; no inference imports.

Private arrays and per-recording findings stay under results/.  The public summary
contains only anonymous aggregate statistics and explicit evidence limitations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid

GIB = 1024**3
SOURCES = {
    "deployment": "results/encoder-deployment/20261210T165040Z-c966bf",
    "context": "results/encoder-context-full/20261211T084511Z-5c8e00",
    "tails": "results/encoder-tail-windows/20261211T094442Z-2648b0",
    "real": "results/encoder-real-mel/20261211T105235Z-03ba34",
    "cost": "results/encoder-call-cost/20261211T135540Z-758408",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def durable(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(a, b, label, atol=1e-10, rtol=1e-9):
    require(math.isfinite(float(a)) and math.isfinite(float(b)), label + ": nonfinite")
    require(math.isclose(float(a), float(b), abs_tol=atol, rel_tol=rtol), label + ": mismatch")


def array(path, shape, digest=None):
    import numpy as np
    path = Path(path)
    require(path.stat().st_size == math.prod(shape) * 4, "array size")
    if digest:
        require(sha(path) == digest, "array digest")
    value = np.fromfile(path, dtype="<f4").reshape(shape)
    require(np.isfinite(value).all(), "array nonfinite")
    return value


def distance(actual, reference):
    """Float64 reference-denominated metrics; no helper from diagnostic authors."""
    import numpy as np
    require(np.shape(actual) == np.shape(reference), "distance original shape")
    a = np.asarray(actual, dtype=np.float64).ravel()
    b = np.asarray(reference, dtype=np.float64).ravel()
    require(a.shape == b.shape and a.size > 0, "distance shape")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "distance finite")
    delta = a - b
    na, nb, nd = (float(np.sqrt(np.dot(v, v))) for v in (a, b, delta))
    missing_rows = missing_columns = 0
    if np.ndim(actual) == 2:
        aa, bb = np.asarray(actual), np.asarray(reference)
        missing_rows = int(np.count_nonzero(np.any(bb != 0, axis=1) & np.all(aa == 0, axis=1)))
        missing_columns = int(np.count_nonzero(np.any(bb != 0, axis=0) & np.all(aa == 0, axis=0)))
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "mean_abs": float(np.sum(np.abs(delta)) / a.size),
        "relative_l2": nd / max(nb, 1e-30),
        "cosine": float(np.dot(a, b)) / max(na * nb, 1e-30),
        "norm_ratio": na / max(nb, 1e-30),
        "reference_l2": nb,
        "delta_l2": nd,
        "elements": a.size,
        "missing_nonzero_rows": missing_rows,
        "missing_nonzero_columns": missing_columns,
    }


def distribution(rows, keys=("max_abs", "mean_abs", "relative_l2", "cosine", "norm_ratio")):
    require(bool(rows), "empty distribution")
    return {k: {"count": len(rows), "min": min(r[k] for r in rows),
                "mean": math.fsum(r[k] for r in rows) / len(rows),
                "max": max(r[k] for r in rows)} for k in keys}


def stats(values):
    values = sorted(float(v) for v in values)
    require(values and all(math.isfinite(v) for v in values), "statistics finite")
    def quantile(p):
        position = (len(values) - 1) * p
        low = int(position)
        return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (position - low)
    return {"count": len(values), "mean_ms": math.fsum(values) / len(values),
            "median_ms": quantile(0.5), "p95_ms": quantile(0.95),
            "min_ms": values[0], "max_ms": values[-1]}


def interval_union(intervals):
    """Return union duration in the input unit; overlapping spans are counted once."""
    spans = sorted((a, b) for a, b in intervals)
    require(all(math.isfinite(a) and math.isfinite(b) for a, b in spans), "nonfinite interval")
    require(all(b >= a for a, b in spans), "negative interval")
    if not spans:
        return 0
    start, stop = spans[0]
    total = 0
    for a, b in spans[1:]:
        if a > stop:
            total += stop - start
            start, stop = a, b
        else:
            stop = max(stop, b)
    return total + stop - start


def resource_evidence(path):
    item = read(path)
    require(item["exit_code"] == 0 and not item.get("remaining_processes"), "resource exit/cleanup")
    require(not any(item.get("memory_events", {}).get(k, 0) for k in ("oom", "oom_kill", "max")), "memory event")
    return {"peak_sampled_tree_rss_bytes": item["peak_sampled_bytes"],
            "minimum_host_available_bytes": item["min_host_available_bytes"]}


def audit_deployment(root, private):
    import numpy as np
    directory = root / SOURCES["deployment"]
    state = read(directory / "result.json")
    stages = ["frontend", *[f"block{i:02d}" for i in range(24)], "projection"]
    require(state["status"] == "completed_full_encoder_execution" and state["completed_stages"] == stages, "deployment state")
    records, resources, submitted = [], [], 0
    for stage in stages:
        folder = directory / stage if stage == "frontend" else directory / stage / "run"
        evidence = read(folder / "evidence.json")
        require(evidence["status"] == "measured" and evidence["all_npu"], "deployment execution")
        require(sha(folder / "model.onnx") == evidence["graph_sha256"], "graph digest")
        require(not evidence["assignment"].get("CPU", 0), "arithmetic fallback")
        require(evidence["xrt_submitted"] == evidence["xrt_completed"] == 3 * len(evidence["cases"]), "stage XRT")
        submitted += evidence["xrt_completed"]
        profiles = list(folder.glob("profile_*.json"))
        require(len(profiles) == 1, "stage profile count")
        providers = {event.get("args", {}).get("provider") for event in read(profiles[0])}
        require(providers - {None} == {"VitisAIExecutionProvider"}, "stage profile provider")
        resources.append(resource_evidence(folder / "resources.json"))
        shape = evidence["contract"]["output_shape"]
        for name, saved in evidence["cases"].items():
            for kind in ("input", "expected", "output"):
                require(sha(folder / f"{name}.{kind}.f32") == saved[kind + "_sha256"], "stage array SHA")
            expected = array(folder / f"{name}.expected.f32", shape)
            actual = array(folder / f"{name}.output.f32", shape)
            metric = distance(actual, expected)
            for key in ("max_abs", "mean_abs", "relative_l2"):
                close(metric[key], saved["vs_fp32"][key], "stage metric")
            require(saved["stable_runs"] == 3, "repeat record")
        for label in ("zero", "random"):
            if stage == "frontend":
                actual = np.concatenate([array(folder / f"{label}_block{i}.output.f32", [13, 1024]) for i in range(8)])
                ref = array(directory / "reference" / f"{label}.hidden0.f32", [104, 1024])
                require(actual.tobytes() == (directory / "block00/run" / f"{label}_chain.input.f32").read_bytes(), "frontend connection")
                records.append({"stage": stage, "case": label, "cumulative": distance(actual, ref)})
                continue
            actual = array(folder / f"{label}_chain.output.f32", shape)
            chain_cpu = array(folder / f"{label}_chain.expected.f32", shape)
            ref = array(folder / f"{label}_reference.expected.f32", shape)
            local_ref = array(folder / f"{label}_reference.output.f32", shape)
            propagation = chain_cpu.astype(np.float64) - ref.astype(np.float64)
            local = actual.astype(np.float64) - chain_cpu.astype(np.float64)
            cumulative = actual.astype(np.float64) - ref.astype(np.float64)
            require(float(np.max(np.abs(cumulative - (propagation + local)))) <= 1e-14, "error vector identity")
            prop2, local2, total2 = [float(np.sum(v * v)) for v in (propagation, local, cumulative)]
            cross = float(2 * np.sum(propagation * local))
            close(total2, prop2 + local2 + cross, "squared norm cross term", atol=1e-10)
            index = stages.index(stage)
            previous = stages[index - 1]
            previous_output = directory / f"{label}.front-hidden.f32" if previous == "frontend" else directory / previous / "run" / f"{label}_chain.output.f32"
            require(sha(previous_output) == sha(folder / f"{label}_chain.input.f32"), "chain byte connection")
            records.append({"stage": stage, "case": label, "cumulative": distance(actual, ref),
                            "local_actual_input": distance(actual, chain_cpu),
                            "local_reference_input": distance(local_ref, ref),
                            "propagation": distance(chain_cpu, ref),
                            "squared_norm": {"total": total2, "propagation": prop2, "local": local2, "twice_cross": cross}})
    require(submitted == 426, "deployment total XRT")
    durable(private / "deployment.json", {"records": records, "resources": resources})
    return {"stages": 26, "synthetic_chains": 2, "xrt_completed": submitted,
            "three_error_classes_and_vector_identity_verified": True,
            "repeat_evidence": "Only first outputs saved; three-run equality asserted during original execution",
            "arithmetic_cpu_fallback_recorded": False,
            "final_vs_m2_cpu": [row["cumulative"] for row in records if row["stage"] == "projection"]}


def audit_real(root, private):
    import numpy as np
    directory = root / SOURCES["real"]
    p = directory / "private"
    windows = read(p / "windows.json")["windows"]
    require(len(windows) == 12 and Counter(w["frames_padded"] for w in windows) == {800: 6, 400: 3, 500: 1, 700: 2}, "real window coverage")
    by_case, window_rows, execution = {}, [], []
    groups = ("cpu_vs_gpu", "npu_vs_cpu", "npu_vs_gpu")
    for frames in (400, 500, 700, 800):
        folder = p / f"full-{frames}"
        evidence = read(folder / "evidence.json")
        selected = [w for w in windows if w["frames_padded"] == frames]
        expected_npu, expected_cpu = len(selected) * 3 * (frames // 100 + 25), len(selected) * 6
        require(evidence["status"] == "completed_real_mel_execution" and not evidence["model_arithmetic_cpu_fallback"], "real execution status")
        require(evidence["xrt_submitted"] == evidence["xrt_completed"] == expected_npu, "real XRT")
        source = Path(evidence["source"])
        require(sha(source / "encoder.onnx") == evidence["model_sha256"] and sha(source / "encoder_contexts.bin") == evidence["context_sha256"], "real cache provenance")
        profiles = list(folder.glob("profile_*.json"))
        require(len(profiles) == 1, "real profile count")
        events = [event for event in read(profiles[0]) if event.get("args", {}).get("provider")]
        require(Counter(event["args"]["provider"] for event in events) == {"VitisAIExecutionProvider": expected_npu, "CPUExecutionProvider": expected_cpu}, "real profile counts")
        require({event["args"]["op_name"] for event in events if event["args"]["provider"] == "CPUExecutionProvider"} == {"Split", "Concat"}, "real CPU placement")
        execution.append({"frames": frames, "xrt_completed": expected_npu, "cpu_layout_events": expected_cpu, **resource_evidence(folder / "resources.json")})
    for w in windows:
        values = {"cpu": array(w["cpu"], w["output_shape"], w["cpu_sha256"]),
                  "gpu": array(w["gpu"], w["output_shape"], w["gpu_sha256"])}
        output = p / f"full-{w['frames_padded']}" / (w["key"] + ".0.f32")
        values["npu"] = array(output, w["output_shape"])
        for repeat in (1, 2):
            require(output.read_bytes() == (output.parent / (w["key"] + f".{repeat}.f32")).read_bytes(), "real repeat bytes")
        metrics = {key: distance(values[a], values[b]) for key, a, b in
                   (("cpu_vs_gpu", "cpu", "gpu"), ("npu_vs_cpu", "npu", "cpu"), ("npu_vs_gpu", "npu", "gpu"))}
        # Same GPU denominator makes the CPU-vs-GPU gap and NPU-vs-GPU total comparable.
        gpu_norm = metrics["cpu_vs_gpu"]["reference_l2"]
        common = {"cpu_minus_gpu": metrics["cpu_vs_gpu"]["delta_l2"] / max(gpu_norm, 1e-30),
                  "npu_minus_cpu": metrics["npu_vs_cpu"]["delta_l2"] / max(gpu_norm, 1e-30),
                  "npu_minus_gpu": metrics["npu_vs_gpu"]["delta_l2"] / max(gpu_norm, 1e-30)}
        window_rows.append({"metrics": metrics, "common_gpu_denominator": common})
        by_case.setdefault(w["case_id"], []).append((w["window_index"], values))
    recording_rows = []
    for rows in by_case.values():
        rows.sort(key=lambda row: row[0])
        require(len(rows) == 2 and len({r[0] for r in rows}) == 2, "real recording order")
        values = {key: np.concatenate([row[1][key] for row in rows]) for key in ("cpu", "gpu", "npu")}
        metrics = {key: distance(values[a], values[b]) for key, a, b in
                   (("cpu_vs_gpu", "cpu", "gpu"), ("npu_vs_cpu", "npu", "cpu"), ("npu_vs_gpu", "npu", "gpu"))}
        common_norm = metrics["cpu_vs_gpu"]["reference_l2"]
        common = {name: metrics[key]["delta_l2"] / max(common_norm, 1e-30)
                  for name, key in (("cpu_minus_gpu", "cpu_vs_gpu"), ("npu_minus_cpu", "npu_vs_cpu"), ("npu_minus_gpu", "npu_vs_gpu"))}
        recording_rows.append({"metrics": metrics, "common_gpu_denominator": common})
    require(len(recording_rows) == 6, "recording count")
    published = read(root / "experiments/encoder-real-mel/summary.json")
    for name, original in (("cpu_vs_gpu", "M2_cpu_vs_M4_gpu"), ("npu_vs_cpu", "npu_vs_M2_cpu"), ("npu_vs_gpu", "npu_vs_M4_gpu")):
        calculated = distribution([row["metrics"][name] for row in window_rows])
        for metric, saved in published["window_diagnostics"][original].items():
            for statistic, value in saved.items():
                close(calculated[metric][statistic], value, "original real-window aggregate")
    for name, original in (("npu_vs_cpu", "vs_cpu"), ("npu_vs_gpu", "vs_gpu")):
        calculated = distribution([row["metrics"][name] for row in recording_rows])
        for metric, saved in published["recording_concatenation_diagnostics"][original].items():
            for statistic, value in saved.items():
                close(calculated[metric][statistic], value, "original real-recording aggregate")
    durable(private / "real.json", {"window_rows": window_rows, "recording_rows": recording_rows, "execution": execution})
    return {"recordings": 6, "windows": 12,
            "window_equal_weight": {key: distribution([r["metrics"][key] for r in window_rows]) for key in groups},
            "recording_concatenation_equal_weight": {key: distribution([r["metrics"][key] for r in recording_rows]) for key in groups},
            "recording_errors_with_same_gpu_l2_denominator": distribution([r["common_gpu_denominator"] for r in recording_rows], ("cpu_minus_gpu", "npu_minus_cpu", "npu_minus_gpu")),
            "aggregation": "Concatenate two windows per recording first; six recordings weighted equally. Relative L2 denominator is named reference, except common GPU-denominator table.",
            "all_repeats_saved_and_byte_equal": True,
            "formal_xrt_completed": sum(row["xrt_completed"] for row in execution),
            "cpu_layout_events": sum(row["cpu_layout_events"] for row in execution),
            "model_arithmetic_cpu_fallback_recorded": False,
            "numerical_acceptance": "pending", "recognition_quality_evaluated": False}


def audit_original_cost(root, private):
    directory = root / SOURCES["cost"]
    p = directory / "private"
    plan, jobs = read(p / "plan.json"), read(p / "jobs.json")
    require(len(jobs) == 8 and len(plan["cases"]) == 6, "original cost coverage")
    pairs, values, resources = {}, {b: {k: [] for k in ("total_ms", "prepare_ms", "backend_ms", "join_ms", "residual_ms")} for b in ("gpu", "npu")}, []
    for job in jobs:
        backend, rnd = job["backend"], job["round"]
        folder = p / job["tag"]
        resources.append(resource_evidence(folder / "resources.json"))
        report_folder = folder / "output" if backend == "gpu" else folder
        report = read(report_folder / "native.json")
        require(report["status"] == "completed", "original cost report")
        require(len(report["calls"]) == 6 and len(report["first_by_shape"]) == 4 and len(report["warmup"]) == 12, "warmup/formal separation")
        if backend == "npu":
            require(report["profiling_enabled"] is False and report["formal_xrt_completed"] == report["formal_xrt_submitted"] == 379, "original NPU profile/XRT")
        order = plan["cases"] if rnd % 2 else list(reversed(plan["cases"]))
        require([r["id"] for r in report["calls"]] == [c["id"] for c in order], "original case order")
        for row, case in zip(report["calls"], order):
            target = "expected" if backend == "gpu" else "npu_expected"
            output = report_folder / row["output_file"]
            require(output.read_bytes() == b"".join(Path(w[target]).read_bytes() for w in case["windows"]), "original backend output equality")
            timing = row["timing"]
            require(all(timing[key] >= 0 for key in ("total_ms", "prepare_ms", "backend_ms", "join_ms")), "original negative timing")
            residual = timing["total_ms"] - math.fsum(timing[key] for key in ("prepare_ms", "backend_ms", "join_ms"))
            require(residual >= -1e-6, "original timing closure")
            for key in values[backend]:
                values[backend][key].append(residual if key == "residual_ms" else timing[key])
            pair = pairs.setdefault((rnd, case["id"]), {})
            require(backend not in pair, "duplicate original pair")
            pair[backend] = timing["total_ms"]
    require(len(pairs) == 24 and all(set(row) == {"gpu", "npu"} for row in pairs.values()), "original pairing")
    result = {backend: {key: stats(v) for key, v in measures.items()} for backend, measures in values.items()}
    public = read(root / "experiments/encoder-call-cost/summary.json")
    for backend in values:
        for key in values[backend]:
            for statistic, value in result[backend][key].items():
                close(value, public["steady_recording_call_ms"][backend][key][statistic], "original published timing")
    durable(private / "original-cost.json", {"resources": resources, "paired_count": len(pairs)})
    return {"steady_recording_call_ms": result,
            "paired_npu_minus_gpu_ms": stats([row["npu"] - row["gpu"] for row in pairs.values()]),
            "ratio_of_means": result["npu"]["total_ms"]["mean_ms"] / result["gpu"]["total_ms"]["mean_ms"],
            "paired_npu_faster": sum(row["npu"] < row["gpu"] for row in pairs.values()),
            "scope": "Original 2026-12-11 standalone boundary including IPC; empirical P95 over 24 calls on six recordings."}


def verify_metric(actual, reference, saved):
    import numpy as np
    metric = distance(actual, reference)
    for key in ("max_abs", "mean_abs", "relative_l2", "reference_l2", "cosine", "norm_ratio"):
        if key in saved and saved[key] is not None:
            close(metric[key], saved[key], "new error " + key)
    if "absolute_l2" in saved:
        close(metric["delta_l2"], saved["absolute_l2"], "new absolute L2")
    for key in ("missing_nonzero_rows", "missing_nonzero_columns"):
        if key in saved:
            require(metric[key] == len(saved[key]), "new missing data pattern")
    delta = np.asarray(actual, np.float64) - np.asarray(reference, np.float64)
    for key, value in saved.get("abs_error_quantiles", {}).items():
        close(float(np.quantile(np.abs(delta), float(key))), value, "new error quantile")
    for axis, name in ((1, "token"), (0, "channel")):
        for kind, vector in (("mean_abs", np.mean(np.abs(delta), axis=axis)),
                             ("l2", np.sqrt(np.sum(delta * delta, axis=axis)))):
            if name not in saved:
                continue
            for key, value in saved[name][kind]["quantiles"].items():
                close(float(np.quantile(vector, float(key))), value, "new axis quantile")
            # Compare reported index/value pairs without relying on tie order.
            for pair in saved[name][kind]["top8"]:
                close(vector[pair["index"]], pair["value"], "new axis top index")
    return metric


def bf16_rne(values):
    """Independent IEEE binary32 -> BF16 round-to-nearest-even -> binary32."""
    import numpy as np
    value = np.asarray(values, dtype="<f4")
    bits = value.view("<u4")
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    # Preserve infinities and retain a quiet NaN payload rather than overflowing.
    special = (bits & np.uint32(0x7f800000)) == np.uint32(0x7f800000)
    rounded = np.where(special, (bits & np.uint32(0xffff0000)) | np.where((bits & np.uint32(0x007fffff)) != 0, np.uint32(0x00400000), np.uint32(0)), rounded).astype("<u4")
    return rounded.view("<f4")


def audit_error(directory, root, private):
    import numpy as np
    report = read(directory / "analysis.json")
    require(report["schema_version"] == 1 and report["status"] == "completed_saved_array_analysis", "new error report")
    require(report["additional_model_inference"] is False and report["additional_device_inference"] is False, "saved-only error scope")
    require(report["historical_xrt_submitted"] == report["historical_xrt_completed"] == 426, "new error original XRT")
    require(sha(root / report["source_run"] / "result.json") == report["source_result_sha256"], "new error provenance")
    for path, entry in report["arrays"].items():
        require(entry["dtype"] == "<f4", "new error dtype")
        value = array(root / path, entry["shape"], entry["sha256"])
        require(value.nbytes == entry["bytes"], "new error byte size")
    rows, identities = [], []
    seen = set()
    for row in report["rows"]:
        require((row["case"], row["index"]) not in seen, "duplicate stage association")
        seen.add((row["case"], row["index"]))
        shape, sources = row["shape"], row["array_sources"]
        if row["stage"] == "frontend":
            actual, reference = (array(root / sources[key], shape) for key in ("actual", "reference"))
            for name in ("cumulative", "chain_local", "reference_local"):
                verify_metric(actual, reference, row[name])
            continue
        actual, stage_cpu, reference, reference_npu = (array(root / sources[key], shape) for key in
                       ("actual_chain_out", "cpu_of_actual_chain_in", "reference_output", "reference_input_npu_out"))
        for name, a, b in (("cumulative", actual, reference), ("chain_local", actual, stage_cpu),
                           ("reference_local", reference_npu, reference),
                           ("cpu_current_stage_counterfactual", stage_cpu, reference)):
            verify_metric(a, b, row[name])
        propagation = stage_cpu.astype(np.float64) - reference.astype(np.float64)
        local = actual.astype(np.float64) - stage_cpu.astype(np.float64)
        total = actual.astype(np.float64) - reference.astype(np.float64)
        prop2, loc2, total2 = [float(np.sum(v * v)) for v in (propagation, local, total)]
        dot = float(np.sum(propagation * local))
        values = {"propagated_l2": math.sqrt(prop2), "local_l2": math.sqrt(loc2), "total_l2": math.sqrt(total2),
                  "dot": dot, "cross_term": 2 * dot, "propagated_squared": prop2, "local_squared": loc2, "total_squared": total2,
                  "vector_closure_max_abs": float(np.max(np.abs(total - propagation - local))),
                  "squared_norm_closure_abs": abs(total2 - (prop2 + loc2 + 2 * dot))}
        close(total2, prop2 + loc2 + 2 * dot, "new norm identity")
        for key, value in values.items():
            close(value, row["decomposition"][key], "new decomposition " + key)
        identities.append(values)
        rows.append({"stage": row["stage"], "case": row["case"], "cumulative": distance(actual, reference), "decomposition": values})
    require(len(seen) == 52 and len(identities) == 50, "new error stage coverage")
    durable(private / "new-error.json", {"source_analysis_sha256": sha(directory / "analysis.json"), "rows": rows})
    return {"source_run": str(directory.relative_to(root)), "array_metadata_verified": len(report["arrays"]),
            "stage_rows_verified": len(seen), "three_error_classes_verified": True,
            "vector_and_squared_norm_cross_term_identities_verified": len(identities),
            "token_channel_quantiles_and_reported_top_indexes_verified": True,
            "attention_head_scope": "Stage output channel checks cannot establish per-head numerical correctness.",
            "counterfactuals": "Only saved CPU current-stage counterfactual here; suffix/BF16 audited separately when present."}


def audit_saved_profile(path, frames):
    events = read(path)
    runs = [event for event in events if event.get("name") == "model_run"]
    require(len(runs) == 1, "old profile model-run count")
    run = runs[0]
    bounds = (run["ts"], run["ts"] + run["dur"])
    groups, all_intervals, npus = {}, [], []
    for event in events:
        args = event.get("args", {})
        provider = args.get("provider")
        if not provider:
            continue
        span = (event["ts"], event["ts"] + event["dur"])
        require(bounds[0] <= span[0] <= span[1] <= bounds[1], "old profile event outside model-run")
        if provider == "CPUExecutionProvider":
            require(args["op_name"] in ("Split", "Concat"), "old CPU arithmetic")
            stage = "cpu_" + args["op_name"].lower()
        else:
            require(provider == "VitisAIExecutionProvider", "old profile provider")
            match = re.fullmatch(r"VitisAIExecutionProvider_vitis_ai_ep_\d+_(\d+)_kernel_time", event["name"])
            require(match is not None, "old profile node identity")
            index = int(match[1])
            npus.append(index)
            stage = "frontend" if index < frames // 100 else "transformer" if index < frames // 100 + 24 else "projection"
            shape = [13, 1024] if stage == "frontend" else [frames // 100 * 13, 1024 if stage == "transformer" else 2048]
            require(args["output_type_shape"] == [{"float": shape}], "old profile stage shape")
        groups.setdefault(stage, []).append(span)
        all_intervals.append(span)
    require(sorted(npus) == list(range(frames // 100 + 25)), "old profile complete NPU nodes")
    result = {stage: {"events": len(spans), "sum_ms": math.fsum(b - a for a, b in spans) / 1000,
                      "union_ms": interval_union(spans) / 1000,
                      "overlap_ms": (math.fsum(b - a for a, b in spans) - interval_union(spans)) / 1000}
              for stage, spans in groups.items()}
    union = interval_union(all_intervals)
    return {"model_run_ms": run["dur"] / 1000, "provider_groups": result,
            "provider_union_ms": union / 1000, "provider_sum_ms": math.fsum(b - a for a, b in all_intervals) / 1000,
            "model_run_outside_provider_union_ms": (run["dur"] - union) / 1000}


def audit_saved_latency(root):
    directory = root / "results/encoder-latency/saved-baseline-20261212"
    saved = read(directory / "summary.json")
    profiles = {}
    for frames in (400, 500, 700, 800):
        paths = list((root / SOURCES["cost"] / "private/diagnostic" / str(frames)).glob("profile_*.json"))
        require(len(paths) == 1, "old profile path count")
        actual = audit_saved_profile(paths[0], frames)
        target = saved["profile_diagnostics_by_shape"][str(frames)]
        for key in ("model_run_ms", "provider_union_ms", "provider_sum_ms", "model_run_outside_provider_union_ms"):
            close(actual[key], target[key], "B saved profile " + key)
        require(set(actual["provider_groups"]) == set(target["provider_groups"]), "B profile stage labels")
        for group, row in actual["provider_groups"].items():
            for key, value in row.items():
                close(value, target["provider_groups"][group][key], "B saved profile group")
        profiles[str(frames)] = actual
    return {"source_run": str(directory.relative_to(root)), "original_profile_groups_independently_recomputed": profiles,
            "profile_scope": "Original one first explicit forward per shape; EP intervals include host runtime and waits; no pure device duration."}


def audit_suffix(directory, root, private):
    report = read(directory / "suffix.json")
    require(report["schema_version"] == 1 and report["status"] == "completed_cpu_suffix_counterfactual", "suffix status")
    require(report["additional_device_inference"] is False and report["cuts"] == [0, 21, 23, 24], "suffix scope")
    require(report["model_placement"] == "CPUExecutionProvider only", "suffix placement")
    source = root / report["source_run"]
    seen, actual_rows, control_rows = set(), [], []
    for row in report["rows"]:
        key = (row["case"], row["cut_hidden"], row["input_kind"])
        require(key not in seen, "suffix association duplicate")
        seen.add(key)
        output = array(root / row["output_path"], row["shape"], row["output_sha256"])
        reference = array(source / "reference" / (row["case"] + ".embedding.f32"), [104, 2048])
        metric = verify_metric(output, reference, row["final_vs_complete_cpu"])
        if row["input_kind"] == "cpu_control_cut":
            require(metric["max_abs"] <= 1e-4 and metric["mean_abs"] <= 1e-5 and metric["relative_l2"] <= 1e-4, "suffix CPU control")
            control_rows.append(metric)
        else:
            require(row["input_kind"] == "actual_npu_cut", "suffix input kind")
            actual_rows.append({"cut_hidden": row["cut_hidden"], "case": row["case"], **metric})
    require(len(seen) == 16 and len(control_rows) == len(actual_rows) == 8, "suffix row coverage")
    for model in report["models"]:
        require(model["providers"] == ["CPUExecutionProvider"], "suffix model provider")
        require(sha(source / "models" / model["stage"] / "model.onnx") == model["model_sha256"], "suffix source model SHA")
    require(len(report["models"]) == 25, "suffix model count")
    resource = resource_evidence(directory / "resources.json")
    durable(private / "suffix.json", {"rows": actual_rows, "cpu_controls": control_rows, "resources": resource})
    return {"source_run": str(directory.relative_to(root)), "cuts": [0, 21, 23, 24],
            "outputs_recomputed": 16, "cpu_controls_within_fp32_representation_gate": True,
            "all_final_metrics_use_same_original_cpu_denominator": True,
            "scope": "CPU suffix on a saved NPU cut is a counterfactual, not an executed hybrid deployment or NPU root cause.",
            "additional_device_inference": False}


def audit_tap_negative(directory, root):
    state, prepared, diagnostic, launch = (read(directory / name) for name in ("result.json", "prepared.json", "diagnostic.json", "launch.json"))
    require(state["status"] == "failed" and state["production_unchanged"], "tap negative state")
    require(prepared["status"] == "passed_cpu_semantic_checks" and len(prepared["cases"]) == 4, "tap CPU preparation")
    source = root / launch["source_run"] / "models/block23/model.onnx"
    require(sha(source) == launch["source_model_sha256"] == prepared["source_model_sha256"], "tap source model SHA")
    require(sha(directory / "model.onnx") == prepared["graph_sha256"] == diagnostic["graph_sha256"], "tap diagnostic graph SHA")
    require(sha(directory / "runner.py") == launch["runner_sha256"] and sha(directory / "plan.json") == launch["plan_sha256"], "tap frozen sources")
    for case in prepared["cases"]:
        require(sha(root / case["source_input_path"]) == case["source_input_sha256"], "tap input source SHA")
        for item in [case["input"], case["original_npu_main"], *case["expected"].values()]:
            require(item["dtype"] == "<f4", "tap array dtype")
            array(root / item["path"], item["shape"], item["sha256"])
    require(not diagnostic["cases"] and not list(directory.rglob("*.output.f32")), "negative tap unexpectedly has outputs")
    assignment = read(directory / "compiled/operator_assignment.json")
    counts = {item["name"]: int(item["nodeNum"]) for item in assignment["deviceStat"]}
    require(counts.get("VAIML", 0) == 0, "negative tap unexpectedly assigned NPU")
    log = (directory / "npu/child.log").read_text(errors="replace")
    require(re.search(r"VAIML-BE-TPGEN[-\s]*9042", log) and re.search(r"VAIML-COMPILE[-\s]*1000", log), "tap compile failure classification")
    for profile in directory.glob("profile_*.json"):
        require(not any(e.get("name") == "model_run" or e.get("args", {}).get("provider") for e in read(profile)), "negative tap unexpectedly ran")
    cpu = resource_evidence(directory / "cpu/resources.json")
    npu = read(directory / "npu/resources.json")
    require(npu["exit_code"] == 1 and not npu["remaining_processes"], "tap failure exit/cleanup")
    return {"source_run": str(directory.relative_to(root)), "model_status": "failed_compilation_no_inference",
            "cpu_preparation_exit": 0, "npu_attempt_exit": 1, "assignment": counts,
            "error_codes": ["VAIML-BE-TPGEN 9042", "VAIML-COMPILE 1000"],
            "saved_inference_outputs": 0, "actual_npu_forwards": 0,
            "scope": "Adding three outputs changed the graph and failed compilation; no new per-head or original-deployment numerical conclusion.",
            "own_children_cleaned": True}


def audit_heads2d(directory, root, rounding_directory):
    import numpy as np
    import onnx
    from onnx import numpy_helper
    state, prepared, diagnostic, launch, proof = (read(directory / name) for name in
        ("result.json", "prepared.json", "diagnostic.json", "launch.json", "head-mapping-proof.json"))
    require(state["status"] == "completed" and state["production_unchanged"], "2D tap completion")
    require(diagnostic["status"] == "completed_independent_diagnostic_graph" and len(diagnostic["cases"]) == 4, "2D tap run state")
    source = root / launch["source_run"] / "models/block23/model.onnx"
    require(sha(source) == proof["source_model_sha256"] == launch["source_model_sha256"] == prepared["source_model_sha256"], "2D tap model lineage")
    require(sha(directory / "model.onnx") == prepared["graph_sha256"] == diagnostic["graph_sha256"], "2D tap graph digest")
    model = onnx.load(source)
    nodes = {node.output[0]: node for node in model.graph.node}
    transposed, reshaped = nodes["v687"], nodes["v688"]
    require(transposed.op_type == "Transpose" and list(transposed.input) == ["v686"], "2D tap original transpose")
    require(list(next(a for a in transposed.attribute if a.name == "perm").ints) == [1, 0, 2], "2D tap transpose axes")
    require(reshaped.op_type == "Reshape" and list(reshaped.input) == ["v687", "shape688"], "2D tap original reshape")
    initializer = next(item for item in model.graph.initializer if item.name == "shape688")
    require(numpy_helper.to_array(initializer).tolist() == proof["target_shape"] == [-1, 1024], "2D tap original shape")
    require(proof["mapped_shape"] == [16, 104, 64] and proof["head_axis"] == 0, "2D tap head mapping")
    tap_report = read(rounding_directory / "nodes-rounding.json")
    cpu_taps = {(a["case"], a["kind"], a["node"]): a for a in tap_report["arrays"] if a["stage"] == "block23"}
    proof_cases = {(row["case"], row["input_kind"]): row for row in proof["cpu_saved_tensor_checks"]}
    head_metrics, output_count = [], 0
    for case in prepared["cases"]:
        name, label, kind = case["name"], case["case"], case["input_kind"]
        require(proof_cases[(label, kind)]["bitwise_equal"], "2D tap CPU proof assertion")
        cpu = {}
        for node in ("v686", "v688"):
            item = cpu_taps[(label, kind, node)]
            cpu[node] = array(root / item["path"], item["shape"], item["sha256"])
        mapped_cpu = np.ascontiguousarray(cpu["v688"].reshape(104, 16, 64).transpose(1, 0, 2))
        require(mapped_cpu.tobytes() == cpu["v686"].tobytes(), "2D tap independent inverse mapping")
        require(sha(root / case["source_input_path"]) == case["source_input_sha256"] == case["input"]["sha256"], "2D tap input association")
        array(root / case["input"]["path"], case["input"]["shape"], case["input"]["sha256"])
        expected = {key: array(root / item["path"], item["shape"], item["sha256"]) for key, item in case["expected"].items()}
        require(expected["v688"].tobytes() == cpu["v688"].tobytes(), "2D tap CPU expected association")
        old = case["original_npu_main"]
        original = array(root / old["path"], old["shape"], old["sha256"])
        current = diagnostic["cases"][name]
        require(current["source_input_sha256"] == case["source_input_sha256"] and len(current["runs"]) == 3, "2D tap case/three repeats")
        first = {}
        for index, run in enumerate(current["runs"]):
            require(run["repeat"] == index and set(run["outputs"]) == {"v699", "v688"}, "2D tap outputs/repeat association")
            for key, item in run["outputs"].items():
                value = array(root / item["path"], item["shape"], item["sha256"])
                verify_metric(value, expected[key], item["vs_cpu_diagnostic_expected"])
                if index == 0:
                    first[key] = value.tobytes()
                require(value.tobytes() == first[key], "2D tap saved repeat bytes")
                if key == "v699":
                    require(value.tobytes() == original.tobytes() and item["same_bytes_as_original_untapped_npu_main"], "2D tap main output changed")
                    verify_metric(value, original, item["vs_original_untapped_npu_main"])
                else:
                    heads = value.reshape(104, 16, 64).transpose(1, 0, 2)
                    reference_heads = expected[key].reshape(104, 16, 64).transpose(1, 0, 2)
                    require(item["mapped_shape"] == [16, 104, 64] and len(item["heads"]) == 16, "2D tap declared head count")
                    for head, saved in enumerate(item["heads"]):
                        require(saved["head"] == head, "2D tap head index")
                        metric = verify_metric(heads[head], reference_heads[head], saved["vs_cpu"])
                        missing = bool(np.all(heads[head] == 0) and np.any(reference_heads[head] != 0))
                        require(missing == saved["all_zero_against_nonzero_cpu"] and not missing, "2D tap missing head")
                        if index == 0:
                            head_metrics.append(metric)
                output_count += 1
    counts = {row["name"]: int(row["nodeNum"]) for row in read(directory / "compiled/operator_assignment.json")["deviceStat"]}
    require(counts == diagnostic["assignment"] and counts.get("VAIML") == 298 and counts.get("CPU", 0) == 0, "2D tap assignment")
    profile = diagnostic["profile"]
    require(sha(root / profile["path"]) == profile["sha256"], "2D tap profile SHA")
    events = [event for event in read(root / profile["path"]) if event.get("args", {}).get("provider")]
    require(Counter(event["args"]["provider"] for event in events) == {"VitisAIExecutionProvider": 12}, "2D tap provider execution")
    require(diagnostic["xrt_submitted"] == diagnostic["xrt_completed"] == 12, "2D tap XRT total")
    raw = (directory / "contexts-after.txt").read_text()
    pid = diagnostic["process_pid"]
    pairs = [tuple(map(int, match)) for match in re.findall(r"\|\s*" + str(pid) + r"\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)", raw)]
    require(pairs and all(a == b for a, b in pairs) and sum(b for a, b in pairs) == 12, "2D tap raw PID XRT")
    resource_evidence(directory / "cpu/resources.json")
    resource_evidence(directory / "npu/resources.json")
    require(output_count == 24 and len(head_metrics) == 64, "2D tap output/head coverage")
    return {"source_run": str(directory.relative_to(root)), "model_status": "completed_independent_diagnostic_graph",
            "saved_outputs_verified": 24, "main_outputs_equal_original_untapped": 12,
            "repeated_outputs_byte_stable": True, "head_comparisons_first_repeat": 64,
            "head_metrics": distribution(head_metrics), "heads_missing_against_nonzero_cpu": 0,
            "assignment": counts, "vitisai_kernel_events": 12, "xrt_submitted_completed": 12,
            "inverse_mapping_verified_from_original_graph_and_saved_cpu_taps": True,
            "scope": "Separate synthetic diagnostic graph. Equal main bytes and mapped head coverage do not prove original hidden values, root cause, numerical acceptance or recognition quality."}


def audit_rounding(directory, root, private):
    import numpy as np
    import onnx
    from onnx import numpy_helper
    report = read(directory / "nodes-rounding.json")
    require(report["schema_version"] == 1 and report["status"] == "completed_cpu_node_and_rounding_counterfactuals", "rounding status")
    require(report["additional_device_inference"] is False, "rounding device scope")
    source = root / report["source_run"]
    examples = read(directory / "bf16-rne-tests.json")
    bits = np.array([int(value, 16) for value in examples["inputs_bits"]], dtype="<u4")
    rounded = bf16_rne(bits.view("<f4")).view("<u4")
    for index, value in enumerate(rounded):
        require(int(value) == int(examples["rounded_bits"][index], 16) == int(examples["expected_bits"][index], 16), "reported BF16 tie example")
    taps = {}
    for entry in report["arrays"]:
        require(entry["dtype"] == "<f4", "rounding tap dtype")
        value = array(root / entry["path"], entry["shape"], entry["sha256"])
        taps[(entry["stage"], entry["case"], entry["kind"], entry["node"])] = entry
        del value
    for row in report["node_rows"]:
        pair = []
        for kind in ("chain", "reference"):
            entry = taps[(row["stage"], row["case"], kind, row["node"])]
            pair.append(array(root / entry["path"], entry["shape"], entry["sha256"]))
        verify_metric(pair[0], pair[1], row["cpu_chain_input_vs_cpu_reference_input"])
    parameter_models = {}
    for stage in ("block18", "block23", "projection"):
        model_path = source / "models" / stage / "model.onnx"
        semantic = read(directory / (stage + "-semantic.json"))
        require(sha(model_path) == semantic["source_model_sha256"] and semantic["original_model_unchanged"], "rounding graph source SHA")
        require(semantic["providers"] == ["CPUExecutionProvider"], "rounding graph provider")
        model = onnx.load(model_path)
        parameter_models[stage] = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
        final_name = model.graph.output[0].name
        for check in semantic["checks"]:
            entry = taps[(stage, check["case"], check["kind"], final_name)]
            final = array(root / entry["path"], entry["shape"], entry["sha256"])
            expected = array(source / stage / "run" / (check["case"] + "_" + check["kind"] + ".expected.f32"), entry["shape"])
            metric = verify_metric(final, expected, check["tap_graph_final_vs_saved_cpu"])
            require(metric["max_abs"] <= 1e-4 and metric["mean_abs"] <= 1e-5 and metric["relative_l2"] <= 1e-4, "CPU tap representation gate")
        del model
    representability = report["bf16_representability"]
    representability_count = 0
    for entry in representability:
        if entry["kind"] == "parameter":
            values = np.asarray(parameter_models[entry["stage"]][entry["name"]], dtype="<f4")
        else:
            require(entry["kind"] == "input", "BF16 representability kind")
            values = array(source / entry["stage"] / "run" / (entry["case"] + "_" + entry["input_kind"] + ".input.f32"), [104, 1024])
        changed = int(np.count_nonzero(values.view("<u4") != bf16_rne(values).view("<u4")))
        require(values.size == entry["elements"] and changed == entry["changed_by_bf16_rne"], "BF16 changed count")
        close(changed / values.size, entry["non_bf16_fraction"], "BF16 changed fraction")
        representability_count += 1
    del parameter_models
    reviewed, seen = [], set()
    for row in report["rounding_rows"]:
        key = (row["stage"], row["case"], row["input_kind"], row["variant"])
        require(key not in seen, "rounding association duplicate")
        seen.add(key)
        shape = [104, 2048 if row["stage"] == "projection" else 1024]
        require(row["shape"] == shape and row.get("dtype", "<f4") == "<f4", "rounding output shape/dtype")
        simulated = array(root / row["output_path"], shape, row["output_sha256"])
        stem = row["case"] + "_" + row["input_kind"]
        folder = source / row["stage"] / "run"
        reference = array(folder / (stem + ".expected.f32"), shape)
        actual = array(folder / (stem + ".output.f32"), shape)
        for name, a, b in (("simulated_vs_cpu", simulated, reference),
                           ("real_npu_vs_same_cpu", actual, reference),
                           ("simulated_vs_real_npu", simulated, actual)):
            verify_metric(a, b, row[name])
        observed = actual.astype(np.float64) - reference.astype(np.float64)
        predicted = simulated.astype(np.float64) - reference.astype(np.float64)
        onorm, pnorm = float(np.sqrt(np.sum(observed * observed))), float(np.sqrt(np.sum(predicted * predicted)))
        direction = row["residual_direction"]
        if onorm:
            close(pnorm / onorm, direction["simulated_over_real_l2"], "rounding magnitude ratio")
            close(float(np.sqrt(np.sum((observed - predicted)**2))) / onorm, direction["unexplained_over_real_l2"], "rounding unexplained ratio")
        if onorm and pnorm:
            close(float(np.sum(observed * predicted)) / onorm / pnorm, direction["cosine"], "rounding residual direction")
        reviewed.append({"stage": row["stage"], "input_kind": row["input_kind"], "variant": row["variant"],
                         "same_reference_denominator": True, "simulated_metric": row["simulated_vs_cpu"]})
    require(len(reviewed) > 0, "no saved rounding variants")
    resource = resource_evidence(directory / "resources.json")
    durable(private / "rounding.json", {"variants": reviewed, "resources": resource})
    return {"source_run": str(directory.relative_to(root)), "saved_tap_arrays_verified": len(taps),
            "node_comparisons_recomputed": len(report["node_rows"]), "saved_variant_outputs_recomputed": len(reviewed),
            "bf16_tie_examples_recomputed": len(bits), "same_source_and_denominator_verified": True,
            "bf16_parameter_and_input_changed_counts_recomputed": representability_count,
            "scope": "Recomputes saved diagnostic outputs, not hardware arithmetic; FP32 BLAS reduction, CPU nonlinear fragments and extra-output graph optimization limit attribution.",
            "no_root_cause_or_numerical_acceptance_claim": True}


def duration(span):
    require(span["end_ns"] >= span["start_ns"] and span["process_cpu_ns"] >= 0, "invalid wall/CPU span")
    return span["end_ns"] - span["start_ns"]


def clipped_union(spans, boundary):
    start, stop = boundary["start_ns"], boundary["end_ns"]
    return interval_union([(max(start, span["start_ns"]), min(stop, span["end_ns"])) for span in spans
                           if span["end_ns"] >= start and span["start_ns"] <= stop])


def counter_record(folder, item, pid):
    require(item["pid"] == pid and item["submitted"] == item["completed"], "counter PID/completion")
    require(item["sample_end_ns"] >= item["sample_start_ns"], "counter sample span")
    text = (folder / item["snapshot"]).read_text()
    pattern = r"\|\s*" + str(pid) + r"\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)"
    pairs = [tuple(map(int, match)) for match in re.findall(pattern, text)]
    require(len(pairs) == item["contexts"] and all(a == b for a, b in pairs), "raw counter context")
    require(sum(a for a, b in pairs) == item["submitted"] and sum(b for a, b in pairs) == item["completed"], "raw counter sum")
    return item["completed"]


def audit_latency(directory, root, private, summary_path=None):
    import numpy as np
    plan = read(directory / "private/plan.json")
    launch = read(directory / "launch.json")
    require(len(plan["cases"]) == 6, "latency recording count")
    require(sha(root / SOURCES["real"] / "private/windows.json") == plan["source_windows_sha256"], "latency real source")
    require(sha(root / SOURCES["cost"] / "private/plan.json") == plan["source_plan_sha256"], "latency old source")
    for name, digest in launch["source_hashes"].items():
        require(sha(directory / "sources" / name) == digest, "latency source snapshot")
    windows = {w["key"]: w for case in plan["cases"] for w in case["windows"]}
    require(len(windows) == 12, "latency window count")
    for w in windows.values():
        require(sha(w["mel"]) == w["mel_sha256"] and sha(w["expected"]) == w["expected_sha256"], "latency input/output provenance")
        array(w["expected"], w["shape"], w["expected_sha256"])
    for frames, item in plan["models"].items():
        source = Path(item["source"])
        require(sha(source / "encoder.onnx") == item["model_sha256"] and sha(source / "encoder_contexts.bin") == item["context_sha256"], "latency model provenance")
        require([n["index"] for n in item["nodes"]] == list(range(int(frames) // 100 + 25)), "latency model node indexes")
    group_reports, all_profiles, worker_run_stats, profile_clock_rows = {}, [], {}, []
    public_nested = {}
    total_inferences, total_controls, xrt_total = 0, 0, 0
    private_groups = []
    for group in ("main", "diagnostic"):
        folder = directory / "private" / group
        evidence = read(folder / "events.json")
        require(evidence["status"] == "completed" and evidence["profiling_enabled"] == (group == "diagnostic"), "latency group state")
        exits = read(folder / "worker-exits.json")
        require(exits["all_zero"] and exits["group_reached_finish"] and len(exits["workers"]) == 4, "latency worker exit/finish")
        require(all(value["returncode"] == 0 for value in exits["workers"].values()), "latency worker exit code")
        require(all(exits["workers"][frame]["pid"] == evidence["ready"][frame]["pid"] for frame in exits["workers"]), "latency worker exit PID")
        manifest = plan["groups"][group]
        expected_requests = manifest["requests"]
        require(len(expected_requests) == (112 if group == "main" else 28), "latency request budget")
        requests = {r["request_id"]: r for r in expected_requests}
        require(len(requests) == len(expected_requests), "latency unique request IDs")
        require([r["request_id"] for r in evidence["requests"]] == [r["request_id"] for r in expected_requests], "latency parent request order")
        require([c["call_id"] for c in evidence["calls"]] == [c["call_id"] for c in manifest["calls"]], "latency call association")
        parent_events = {r["request_id"]: r for r in evidence["requests"]}
        worker_events = {}
        inference_count = control_count = 0
        for frames, returned in evidence["workers"].items():
            saved = read(folder / frames / "events.json")
            require(saved["events"] == returned["events"], "latency worker response/disk equality")
            metadata = saved["metadata"]
            schedule = [r for r in expected_requests if r["frames"] == int(frames)]
            require(metadata["registered_request_ids"] == [r["request_id"] for r in schedule], "latency worker registered schedule")
            require(metadata["profile_enabled"] == (group == "diagnostic"), "latency worker profile switch")
            require([r["request_id"] for r in saved["events"]] == [r["request_id"] for r in schedule], "latency worker sequence")
            ordinal = 0
            for index, event in enumerate(saved["events"]):
                planned = schedule[index]
                for key in ("request_id", "call_id", "phase", "mode", "round", "frames", "worker_seq", "window_index", "window_key", "case_id"):
                    require(event[key] == planned[key] == parent_events[event["request_id"]][key], "latency ID field association")
                require(event["pid"] == metadata["pid"] and event["worker_seq"] == index, "latency worker PID/sequence")
                require(event["response_shape"] == windows[event["window_key"]]["shape"], "latency worker response shape")
                if event["phase"] == "control":
                    require("session_run" not in event["trace"] and "ort_run_ordinal" not in event, "IPC control ran model")
                    control_count += 1
                else:
                    require(event["ort_run_ordinal"] == ordinal, "latency ORT run ordinal")
                    ordinal += 1
                    inference_count += 1
                worker_events[event["request_id"]] = event
            # Match profile model_run by ordinal; no absolute clock anchoring is assumed.
            if group == "diagnostic":
                path = Path(saved["profile"])
                profile = read(path)
                runs = sorted([e for e in profile if e.get("name") == "model_run"], key=lambda e: e["ts"])
                require(len(runs) == ordinal, "latency profile run count")
                profiled_events = [e for e in profile if e.get("args", {}).get("provider")]
                assigned = 0
                origin_lower, origin_upper = -math.inf, math.inf
                for event in saved["events"]:
                    run = runs[event["ort_run_ordinal"]]
                    start, stop = run["ts"], run["ts"] + run["dur"]
                    wall = event["trace"]["session_run"]
                    origin_lower = max(origin_lower, wall["start_ns"] - start * 1000)
                    origin_upper = min(origin_upper, wall["end_ns"] - stop * 1000)
                    nodes = [n for n in profiled_events if start <= n["ts"] and n["ts"] + n["dur"] <= stop]
                    npu = [n for n in nodes if n["args"]["provider"] == "VitisAIExecutionProvider"]
                    cpu = [n for n in nodes if n["args"]["provider"] == "CPUExecutionProvider"]
                    require(len(nodes) == len(npu) + len(cpu) and len(npu) == int(frames) // 100 + 25 and len(cpu) == 2, "latency per-run provider counts")
                    require({n["args"]["op_name"] for n in cpu} == {"Split", "Concat"}, "latency per-run CPU ops")
                    stages, indexes = {}, []
                    for node in npu:
                        match = re.fullmatch(r"VitisAIExecutionProvider_vitis_ai_ep_\d+_(\d+)_kernel_time", node["name"])
                        require(match is not None, "latency profile node name")
                        index = int(match[1])
                        indexes.append(index)
                        stage = "frontend" if index < int(frames) // 100 else "transformer" if index < int(frames) // 100 + 24 else "projection"
                        output_shape = [13, 1024] if stage == "frontend" else [int(frames) // 100 * 13, 1024 if stage == "transformer" else 2048]
                        require(node["args"]["output_type_shape"] == [{"float": output_shape}], "latency profile stage shape")
                        stages.setdefault(stage, []).append((node["ts"], node["ts"] + node["dur"]))
                    require(sorted(indexes) == list(range(int(frames) // 100 + 25)), "latency per-run node indexes")
                    for node in cpu:
                        stages.setdefault("cpu_" + node["args"]["op_name"].lower(), []).append((node["ts"], node["ts"] + node["dur"]))
                    spans = [(node["ts"], node["ts"] + node["dur"]) for node in nodes]
                    union = interval_union(spans)
                    assigned += len(nodes)
                    all_profiles.append({"frames": int(frames), "phase": event["phase"], "request_id": event["request_id"],
                                         "model_run_ms": run["dur"] / 1000, "provider_union_ms": union / 1000,
                                         "uncovered_ms": (run["dur"] - union) / 1000,
                                         "provider_sum_ms": math.fsum(b - a for a, b in spans) / 1000,
                                         "provider_overlap_ms": (math.fsum(b - a for a, b in spans) - union) / 1000,
                                         "stage_union_ms": {name: interval_union(v) / 1000 for name, v in stages.items()}})
                require(assigned == len(profiled_events), "latency unassociated profile kernel")
                require(origin_lower <= origin_upper, "infeasible ORT-to-worker origin interval")
                samples = metadata["clock_samples"]
                mapped = metadata["profiling_start_time_ns"] - samples["realtime_ns"] + samples["perf_ns"]
                profile_clock_rows.append({"frames": int(frames), "origin_lower_ns": origin_lower, "origin_upper_ns": origin_upper,
                                           "api_direct_in_perf_bounds": origin_lower <= metadata["profiling_start_time_ns"] <= origin_upper,
                                           "mapped_api_in_perf_bounds": origin_lower <= mapped <= origin_upper})
        require(inference_count == (64 if group == "main" else 28) and control_count == (48 if group == "main" else 0), "latency inference/control budget")
        total_inferences += inference_count
        total_controls += control_count
        for check in evidence["clock_checks"]:
            require(check["parent"]["start_ns"] <= check["worker_perf_ns"] <= check["parent"]["end_ns"], "cross-process clock check")
        measurements, pairs, requests_by_shape = {}, {}, {}
        for call, planned in zip(evidence["calls"], manifest["calls"]):
            require(call["requests"] == planned["requests"], "latency call request order")
            total = duration(call["total"])
            components = call["prepare"] + call["backend"] + [call["join"]]
            require(len(call["prepare"]) == len(call["backend"]) == len(call["requests"]), "latency call component count")
            for span in components:
                require(call["total"]["start_ns"] <= span["start_ns"] <= span["end_ns"] <= call["total"]["end_ns"], "latency component outside call")
                duration(span)
            component_sum = sum(duration(span) for span in components)
            covered = interval_union([(span["start_ns"], span["end_ns"]) for span in components])
            require(component_sum == covered and total >= covered, "latency outer components overlap/closure")
            gold = b"".join(Path(windows[requests[rid]["window_key"]]["expected"]).read_bytes() for rid in call["requests"])
            output = folder / call["output_file"]
            require(sha(output) == call["output_sha256"] and output.read_bytes() == gold, "latency A/B/P/control output equality")
            data = {"total_ms": total / 1e6, "prepare_ms": sum(duration(x) for x in call["prepare"]) / 1e6,
                    "backend_ms": sum(duration(x) for x in call["backend"]) / 1e6, "join_ms": duration(call["join"]) / 1e6,
                    "orchestration_residual_ms": (total - covered) / 1e6,
                    "parent_process_cpu_ms": call["total"]["process_cpu_ns"] / 1e6}
            phase_mode = call["phase"] + "/" + call["mode"]
            measurements.setdefault(phase_mode, []).append(data)
            if call["phase"] in ("formal", "control") and group == "main":
                pair = pairs.setdefault((call["phase"], call["round"], call["case_id"]), {})
                require(call["mode"] not in pair, "latency A/B pair duplicate")
                pair[call["mode"]] = data["total_ms"]
            body_ns = body_cpu_ns = prefix_ns = suffix_ns = 0
            call_nested = {}
            for index, rid in enumerate(call["requests"]):
                parent, child = parent_events[rid], worker_events[rid]
                boundary = parent["parent_backend"]
                require(boundary == call["backend"][index] and parent["parent_prepare"] == call["prepare"][index], "latency parent span association")
                traces = {side: {k: v for k, v in event["trace"].items() if isinstance(v, dict) and "start_ns" in v}
                          for side, event in (("parent", parent), ("worker", child))}
                for trace in traces.values():
                    for span in trace.values():
                        duration(span)
                if call["mode"] in ("B", "P"):
                    require({"request_serialize", "request_send", "response_receive", "response_deserialize"} <= set(traces["parent"]), "latency parent trace completeness")
                    require({"request_receive", "request_deserialize", "response_serialize", "response_send"} <= set(traces["worker"]), "latency worker trace completeness")
                    for payload in ("request_payload_bytes", "response_payload_bytes"):
                        require(parent["trace"][payload] == child["trace"][payload], "latency payload byte agreement")
                    body = traces["worker"]["cached_output_lookup" if call["phase"] == "control" else "session_run"]
                    require(boundary["start_ns"] <= body["start_ns"] <= body["end_ns"] <= boundary["end_ns"], "worker body outside parent envelope")
                    body_ns += duration(body)
                    body_cpu_ns += body["process_cpu_ns"]
                    prefix_ns += body["start_ns"] - boundary["start_ns"]
                    suffix_ns += boundary["end_ns"] - body["end_ns"]
                    for side, trace in traces.items():
                        for name, span in trace.items():
                            amount = max(0, min(span["end_ns"], boundary["end_ns"]) - max(span["start_ns"], boundary["start_ns"])) / 1e6
                            field = side + "_" + name + "_ms"
                            call_nested[field] = call_nested.get(field, 0) + amount
                    field = "worker_received_to_body_start_ms"
                    call_nested[field] = call_nested.get(field, 0) + (body["start_ns"] - traces["worker"]["request_deserialize"]["end_ns"]) / 1e6
                    worker_run = traces["worker"].get("session_run")
                    row = {"parent_backend_ms": duration(boundary) / 1e6,
                           "clipped_trace_union_ms": clipped_union(list(traces["parent"].values()) + list(traces["worker"].values()), boundary) / 1e6,
                           "parent_response_blocking_receive_ms": duration(traces["parent"]["response_receive"]) / 1e6,
                           "worker_request_receive_wall_ms": duration(traces["worker"]["request_receive"]) / 1e6}
                    if worker_run:
                        require(boundary["start_ns"] <= worker_run["start_ns"] <= worker_run["end_ns"] <= boundary["end_ns"], "latency session-run outside backend")
                        row["worker_session_run_ms"] = duration(worker_run) / 1e6
                        row["backend_outside_session_run_ms"] = (duration(boundary) - duration(worker_run)) / 1e6
                    requests_by_shape.setdefault((call["phase"], parent["frames"]), []).append(row)
            if call["mode"] in ("B", "P"):
                require(body_ns + prefix_ns + suffix_ns == sum(duration(x) for x in call["backend"]), "latency body/envelope exact closure")
                data.update(worker_body_ms=body_ns / 1e6, worker_body_process_cpu_ms=body_cpu_ns / 1e6,
                            external_envelope_ms=(prefix_ns + suffix_ns) / 1e6,
                            dispatch_to_body_ms=prefix_ns / 1e6, body_to_parent_return_ms=suffix_ns / 1e6)
                if call["phase"] in ("formal", "control"):
                    label = group + "_" + call["phase"] + "_" + call["mode"]
                    public_nested.setdefault(label, []).append(call_nested)
        snapshots = evidence["counters"]
        require(len({snapshot["file_label"] for snapshot in snapshots}) == len(snapshots), "latency snapshot file uniqueness")
        baseline = snapshots[0]
        counter_total = 0
        for snapshot in snapshots:
            completed_requests = expected_requests[:snapshot["completed_requests"]]
            for frames, item in snapshot["workers"].items():
                pid = evidence["ready"][frames]["pid"]
                count = counter_record(folder / frames, item, pid)
                start = baseline["workers"][frames]["completed"]
                expected = sum(r["frames"] // 100 + 25 for r in completed_requests if r["frames"] == int(frames) and r["phase"] != "control")
                require(count - start == expected, "latency phase XRT independent count")
                if snapshot is snapshots[-1]:
                    counter_total += count - start
        require(counter_total == (2012 if group == "main" else 875), "latency group XRT budget")
        xrt_total += counter_total
        if group == "diagnostic":
            for call in evidence["calls"]:
                if call["phase"] != "formal":
                    continue
                for rid, interval in call["xrt_request_intervals"].items():
                    planned = requests[rid]
                    frame, pid = str(planned["frames"]), worker_events[rid]["pid"]
                    before, after = interval["before"], interval["after"]
                    initial = counter_record(folder / frame, before, pid)
                    final = counter_record(folder / frame, after, pid)
                    require(final - initial == planned["frames"] // 100 + 25, "latency request XRT increment")
                    require(before["sample_end_ns"] <= call["total"]["start_ns"] and after["sample_start_ns"] >= call["total"]["end_ns"], "XRT sample intrudes measured call")
        aggregate = {key: {name: stats([row[name] for row in rows]) for name in rows[0]} for key, rows in measurements.items()}
        perturbation = {}
        for phase in ("formal", "control"):
            relevant = [row for key, row in pairs.items() if key[0] == phase]
            if relevant:
                require(len(relevant) == 12 and all(set(row) == {"A", "B"} for row in relevant), "latency probe pairing")
                perturbation[phase] = stats([row["B"] - row["A"] for row in relevant])
        private_groups.append({"group": group, "measurements": measurements, "requests_by_shape": [{"phase": key[0], "frames": key[1], "rows": rows} for key, rows in requests_by_shape.items()]})
        group_reports[group] = {"calls_by_phase_mode": aggregate, "paired_probe_B_minus_A_ms": perturbation,
                                "initialization_by_shape_ms": {frames: {name: duration(metadata[name]) / 1e6 for name in ("spawn_to_ready", "session_load", "library_and_control_import")} for frames, metadata in evidence["ready"].items()},
                                "inference_windows": inference_count, "control_windows_without_inference": control_count,
                                "xrt_completed": counter_total, "resources": resource_evidence(folder / "resources.json")}
        worker_run_stats[group] = {f"{phase}/{frames}": {key: stats([row[key] for row in rows]) for key in rows[0]}
                                   for (phase, frames), rows in requests_by_shape.items()}
    require(total_inferences == 92 and total_controls == 48 and xrt_total == 2887, "latency total inference/control/XRT budget")
    durable(private / "latency.json", {"groups": private_groups, "profiles": all_profiles, "profile_clocks": profile_clock_rows})
    profile_groups = {}
    for row in all_profiles:
        profile_groups.setdefault((row["phase"], row["frames"]), []).append(row)
    profile_summary = {f"{phase}/{frames}": {"model_run_ms": stats([r["model_run_ms"] for r in rows]),
                                            "provider_union_ms": stats([r["provider_union_ms"] for r in rows]),
                                            "uncovered_ms": stats([r["uncovered_ms"] for r in rows]),
                                            "stage_union_ms": {stage: stats([r["stage_union_ms"][stage] for r in rows]) for stage in rows[0]["stage_union_ms"]}}
                       for (phase, frames), rows in profile_groups.items()}
    published_path = summary_path or directory / "summary.json"
    published = read(published_path)
    require(published["status"] == "passed_saved_encoder_latency_audit", "B published summary state")
    for group, result in group_reports.items():
        for key, measures in result["calls_by_phase_mode"].items():
            original = published["measurements"][group + "_" + key.replace("/", "_")]
            for name, computed in measures.items():
                for statistic, value in computed.items():
                    close(value, original[name][statistic], "B published call statistic")
        for phase, computed in result["paired_probe_B_minus_A_ms"].items():
            for statistic, value in computed.items():
                close(value, published["probe_perturbation_AB_BA"][phase]["B_minus_A_ms"][statistic], "B probe perturbation statistic")
    nested_summary = {label: {field: stats([row[field] for row in rows]) for field in rows[0]} for label, rows in public_nested.items()}
    for label, measures in nested_summary.items():
        for field, computed in measures.items():
            for statistic, value in computed.items():
                close(value, published["nested_clipped_recording_interval_ms"][label][field][statistic], "B nested recording statistic")
    by_request = {row["request_id"]: row for row in all_profiles}
    recording_profiles = {}
    for call in evidence["calls"]:  # final group is diagnostic
        if call["phase"] != "formal":
            continue
        rows = [by_request[rid] for rid in call["requests"]]
        fields = {key: sum(row[key] for row in rows) for key in ("model_run_ms", "provider_union_ms", "provider_sum_ms", "provider_overlap_ms")}
        fields["outside_provider_union_ms"] = sum(row["uncovered_ms"] for row in rows)
        for stage in ("frontend", "transformer", "projection", "cpu_split", "cpu_concat"):
            fields[stage + "_union_ms"] = sum(row["stage_union_ms"][stage] for row in rows)
        for key, value in fields.items():
            recording_profiles.setdefault(key, []).append(value)
    recording_profile_summary = {key: stats(values) for key, values in recording_profiles.items()}
    for field, computed in recording_profile_summary.items():
        for statistic, value in computed.items():
            close(value, published["diagnostic_formal_recording_profile_ms"][field][statistic], "B profile recording statistic")
    require(all(row["mapped_api_in_perf_bounds"] for row in profile_clock_rows) == published["ort_profile_clock_mapping"]["all_mapped_api_starts_within_feasible_perf_offset_intervals"], "B profile clock mapping statement")
    return {"source_run": str(directory.relative_to(root)), "source_summary": str(published_path.relative_to(root)), "groups": group_reports,
            "request_components_by_phase_shape": worker_run_stats, "profile_by_phase_shape": profile_summary,
            "nested_clipped_recording_intervals": nested_summary, "diagnostic_formal_recording_profile_ms": recording_profile_summary,
            "all_mapped_ort_api_starts_in_independent_perf_bounds": all(row["mapped_api_in_perf_bounds"] for row in profile_clock_rows),
            "published_B_statistics_independently_recomputed": True,
            "total_npu_windows": 92, "total_control_windows_without_inference": 48, "total_xrt_completed": 2887,
            "probe_A_B_and_profile_outputs_equal_original_backend_reference": True,
            "control_scope": "Cached-output IPC echo; output bytes/shape verified, excluded from model correctness and inference counts.",
            "timing_scope": "Same-host monotonic spans; blocking receive includes wait; overlaps clipped to backend then unioned; session.run and EPContext are wall time, not pure device compute.",
            "original_baseline_preserved": True, "new_gpu_measurement": False,
            "hardware_inference_during_this_audit": False}


def audit_all(args):
    root, target = args.root, args.directory
    private = target / "private"
    private.mkdir(mode=0o700, exist_ok=True)
    summary = {"schema_version": 1, "status": "running", "additional_inference": False,
               "sources": SOURCES, "numerical_acceptance": "pending", "recognition_quality_evaluated": False,
               "audit_pass_is_not_model_performance_or_quality_pass": True}
    for name, function in (("deployment", audit_deployment), ("real", audit_real), ("original_cost", audit_original_cost)):
        summary[name] = function(root, private)
        durable(target / "summary.json", summary)
    if args.error_run:
        summary["error_diagnostics"] = audit_error(args.error_run, root, private)
    if args.suffix_run:
        summary["suffix_counterfactual"] = audit_suffix(args.suffix_run, root, private)
    if args.rounding_run:
        summary["rounding_counterfactual"] = audit_rounding(args.rounding_run, root, private)
    if args.tap_run:
        summary["three_tap_negative"] = audit_tap_negative(args.tap_run, root)
    if args.head_run:
        summary["two_dimensional_head_diagnostic"] = audit_heads2d(args.head_run, root, args.rounding_run)
    summary["saved_latency_diagnostics"] = audit_saved_latency(root)
    if args.latency_run:
        summary["latency_diagnostics"] = audit_latency(args.latency_run, root, private, args.latency_summary)
    summary["status"] = "passed_independent_saved_evidence_audit"
    summary["limitations"] = ["No ASR text, human truth, accuracy, end-to-end pipeline, or new hardware inference is evaluated.",
                              "Execution-time repeat assertions are distinguished from independently saved repeated outputs.",
                              "Native cache payload extraction proof is inherited from prior context/tail audits; this audit rechecks cache hashes and new outputs, not SDK payload extraction."]
    durable(target / "summary.json", summary)


def available():
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(fields["MemAvailable"].split()[0]) * 1024


def public_summary(report, resources):
    """Whitelist: six-recording aggregates, synthetic evidence and total counts only."""
    require(report["status"] == "passed_independent_saved_evidence_audit", "unfinished audit cannot be published")
    real = report["real"]
    result = {"schema_version": 1, "status": report["status"], "sources": report["sources"],
              "numerical_acceptance": "pending", "recognition_quality_evaluated": False,
              "audit_pass_is_not_model_performance_or_quality_pass": True,
              "additional_inference_during_audit": False,
              "synthetic_deployment": report["deployment"],
              "real_recording_aggregate": {"recordings": 6,
                   "recording_concatenation_equal_weight": real["recording_concatenation_equal_weight"],
                   "recording_errors_with_same_gpu_l2_denominator": real["recording_errors_with_same_gpu_l2_denominator"],
                   "aggregation": real["aggregation"]},
              "original_call_cost": report["original_cost"],
              "limitations": report["limitations"],
              "audit_resources": {"exit_code": resources["exit_code"],
                                  "peak_sampled_tree_rss_bytes": resources["peak_sampled_bytes"],
                                  "minimum_host_available_bytes": resources["min_host_available_bytes"],
                                  "own_children_remaining": len(resources["remaining_processes"])},
              "public_scope": "Only anonymous aggregates across all six recordings, synthetic results, sources and total counts; no per-window shape timing or private record hashes."}
    for name in ("error_diagnostics", "suffix_counterfactual", "rounding_counterfactual", "three_tap_negative", "two_dimensional_head_diagnostic"):
        if name in report:
            result[name] = report[name]
    if "latency_diagnostics" in report:
        source = report["latency_diagnostics"]
        groups = {}
        for name, accepted in (("main", ("formal/A", "formal/B", "control/A", "control/B")), ("diagnostic", ("formal/P",))):
            original = source["groups"][name]
            measures = {key: original["calls_by_phase_mode"][key] for key in accepted}
            expected_count = 12 if name == "main" else 6
            require(all(field["count"] == expected_count for call in measures.values() for field in call.values()), "public latency aggregation count")
            groups[name] = {"calls_by_phase_mode": measures,
                            "paired_probe_B_minus_A_ms": original["paired_probe_B_minus_A_ms"],
                            "inference_windows": original["inference_windows"],
                            "control_windows_without_inference": original["control_windows_without_inference"],
                            "xrt_completed": original["xrt_completed"]}
        result["latency_diagnostics"] = {"source_run": source["source_run"], "source_summary": source["source_summary"],
               "groups": groups, "diagnostic_formal_recording_profile_ms": source["diagnostic_formal_recording_profile_ms"],
               "nested_clipped_recording_intervals": source["nested_clipped_recording_intervals"],
               "total_npu_windows": 92, "total_control_windows_without_inference": 48, "total_xrt_completed": 2887,
               "timing_scope": source["timing_scope"], "control_scope": source["control_scope"],
               "published_B_statistics_independently_recomputed": True,
               "original_baseline_preserved": True, "new_gpu_measurement": False}
    return result


def process(pid):
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
        fields = data[data.rfind(")") + 2:].split()
        return {"ppid": int(fields[1]), "start": int(fields[19]), "rss": int(fields[21]) * os.sysconf("SC_PAGE_SIZE")}
    except (FileNotFoundError, ProcessLookupError):
        return None


def descendants(pid):
    processes = {int(p.name): process(int(p.name)) for p in Path("/proc").iterdir() if p.name.isdigit()}
    owned, pending = {}, [pid]
    while pending:
        current = pending.pop()
        if current in owned or not processes.get(current):
            continue
        owned[current] = processes[current]
        pending.extend(p for p, row in processes.items() if row and row["ppid"] == current)
    return owned


def still_owned(seen):
    result = []
    for pid, old in seen.items():
        now = process(pid)
        if now and now["start"] == old["start"]:
            result.append(pid)
    return result


def supervise(command, directory):
    started, seen, child = time.monotonic(), {}, None
    report = {"status": "running", "peak_sampled_bytes": 0,
              "min_host_available_bytes": available(), "logical_cpus": sorted(os.sched_getaffinity(0)),
              "limits": {"address_space_bytes": 6 * GIB, "sampled_tree_rss_stop_bytes": 4 * GIB,
                         "host_reserve_bytes": 8 * GIB, "child_deadline_s": 300}}
    try:
        with (directory / "child.log").open("wb") as log, (directory / "resources.jsonl").open("w") as trace:
            child = subprocess.Popen(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                tree = descendants(child.pid)
                seen.update(tree)
                rss, host = sum(row["rss"] for row in tree.values()), available()
                report["peak_sampled_bytes"] = max(report["peak_sampled_bytes"], rss)
                report["min_host_available_bytes"] = min(report["min_host_available_bytes"], host)
                report["elapsed_s"] = time.monotonic() - started
                trace.write(json.dumps({"elapsed_s": report["elapsed_s"], "rss": rss, "host_available": host, "processes": tree}) + "\n")
                trace.flush()
                os.fsync(trace.fileno())
                durable(directory / "resources.json", report)
                if child.poll() is not None:
                    break
                require(host >= 8 * GIB, "host reserve breached")
                require(rss < 4 * GIB, "sampled RSS stop")
                require(report["elapsed_s"] <= 300, "audit child deadline")
                time.sleep(0.25)
            require(child.returncode == 0, "CPU audit failed; private child.log retained")
            report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed", reason=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        # PID reuse is checked before every TERM; never signal unrelated processes.
        if child is not None:
            for pid in still_owned(seen):
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                report["cleanup_timeout"] = True
            deadline = time.monotonic() + 10
            while still_owned(seen) and time.monotonic() < deadline:
                time.sleep(0.1)
            report.update(exit_code=child.poll(), remaining_processes=still_owned(seen))
        report["elapsed_s"] = time.monotonic() - started
        durable(directory / "resources.json", report)
        require(not report.get("remaining_processes"), "own process cleanup incomplete")
    return report


def worker(args):
    import fcntl
    import resource
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS, (6 * GIB, 6 * GIB))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lock_path = args.root / "results/.asr-encoder-experiment.lock"
    # This is the project's exact shared lock, imported as data only.
    sys.path.insert(0, str(args.root / "scripts"))
    from run_encoder_real_profile import LOCK, model_processes
    lock_path = LOCK
    before = model_processes()
    result = {"status": "running", "additional_inference": False, "services_before": before}
    durable(args.directory / "result.json", result)
    try:
        with lock_path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            require(available() >= 16 * GIB, "startup host available below 16 GiB")
            require(not before, "other model process present")
            cpu_python = args.root.parent / "fa-npu/venv/bin/python"
            require(cpu_python.exists(), "configured CPU Python missing")
            command = [cpu_python, "-B", Path(__file__).resolve(), "compute", "--root", args.root, "--directory", args.directory]
            for name in ("error_run", "suffix_run", "rounding_run", "tap_run", "head_run", "latency_run", "latency_summary"):
                if getattr(args, name):
                    command += ["--" + name.replace("_", "-"), getattr(args, name)]
            resources = supervise(command, args.directory)
            result.update(status="completed", child_exit_code=resources["exit_code"])
            published = public_summary(read(args.directory / "summary.json"), resources)
            durable(args.directory / "public-summary.json", published)
    except BaseException as exc:
        result.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
    finally:
        after = model_processes()
        result.update(services_after=after, services_unchanged=before == after)
        durable(args.directory / "result.json", result)
    return 0 if result["status"] == "completed" and result["services_unchanged"] else 1


def main():
    os.umask(0o077)
    def interrupted(signum, frame):
        raise InterruptedError("TERM received")
    signal.signal(signal.SIGTERM, interrupted)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("launch", "worker", "compute"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--error-run", type=Path)
    parser.add_argument("--suffix-run", type=Path)
    parser.add_argument("--rounding-run", type=Path)
    parser.add_argument("--tap-run", type=Path)
    parser.add_argument("--head-run", type=Path)
    parser.add_argument("--latency-run", type=Path)
    parser.add_argument("--latency-summary", type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    for name in ("directory", "error_run", "suffix_run", "rounding_run", "tap_run", "head_run", "latency_run", "latency_summary"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    if args.action == "launch":
        require(available() >= 16 * GIB, "startup host available below 16 GiB")
        tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        target = args.root / "results/encoder-diagnostics" / tag
        target.mkdir(parents=True, mode=0o700)
        snapshot = target / "auditor.py"
        shutil.copyfile(__file__, snapshot)
        command = ["/usr/bin/timeout", "--signal=TERM", "600s", "/usr/bin/env", "PYTHONDONTWRITEBYTECODE=1",
                   "OPENBLAS_NUM_THREADS=2", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", sys.executable,
                   "-B", snapshot, "worker", "--root", args.root, "--directory", target]
        for name in ("error_run", "suffix_run", "rounding_run", "tap_run", "head_run", "latency_run", "latency_summary"):
            if getattr(args, name):
                command += ["--" + name.replace("_", "-"), getattr(args, name)]
        durable(target / "launch.json", {"schema_version": 1, "sources": SOURCES, "command": list(map(str, command)),
                                        "auditor_sha256": sha(snapshot), "additional_inference": False})
        shell = "cd " + shlex.quote(str(args.root)) + " && " + shlex.join(list(map(str, command))) + " >" + shlex.quote(str(target / "controller.log")) + " 2>&1"
        subprocess.run(["tmux", "-L", "asr-encoder-diagnostics", "-f", "/dev/null", "new-session", "-d", "-s", "audit-" + tag.lower(), shell], check=True)
        print(json.dumps({"status": "launched", "directory": str(target)}))
    elif args.action == "worker":
        return worker(args)
    else:
        import resource
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
        resource.setrlimit(resource.RLIMIT_AS, (6 * GIB, 6 * GIB))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        audit_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
