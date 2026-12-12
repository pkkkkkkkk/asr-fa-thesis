"""Publish only synthetic results and anonymous six-recording audit aggregates.

Reads small saved JSON reports only. No arrays, model runtime or experiment lock.
"""
import argparse
import copy
import json
from pathlib import Path

from project_config import ROOT
from audit_encoder_diagnostics import durable, require, sha
from encoder_optaudit_stats import distribution, paired_counts


def read(path):
    return json.loads(Path(path).read_text())


def publish(directory, output):
    report = read(directory / "summary.json")
    state, resources = read(directory / "result.json"), read(directory / "resources.json")
    require(report["status"] == "passed_independent_frontend_optimization_saved_evidence_audit", "unfinished audit")
    require(state["status"] == "completed" and state["services_unchanged"] and resources["exit_code"] == 0 and not resources["remaining_processes"], "audit exit and cleanup")
    result = copy.deepcopy(report)
    for candidate in result["complete_encoder_candidates"]:
        name = Path(candidate["source_run"]).name
        rows = read(directory / "private" / (name + "-numerical-recording-pairs.json"))["rows"]
        require(len(rows) == 6, "six original recording units")
        common = {"baseline_minus_cpu": [], "candidate_minus_cpu": [], "baseline_minus_gpu": [],
                  "candidate_minus_gpu": [], "candidate_minus_baseline": []}
        for row in rows:
            gpu_norm = row["baseline"]["gpu"]["reference_l2"]
            require(gpu_norm > 0, "positive common GPU norm")
            for backend in ("baseline", "candidate"):
                for reference in ("cpu", "gpu"):
                    common[backend + "_minus_" + reference].append(row[backend][reference]["delta_l2"] / gpu_norm)
            common["candidate_minus_baseline"].append(row["candidate_vs_baseline"]["delta_l2"] / gpu_norm)
        candidate["recording_errors_with_common_original_gpu_denominator"] = {key: distribution(values) for key, values in common.items()}
        if candidate["formal_measurement_performed"]:
            rounds = {}
            for rnd in (1, 2):
                values = {}
                for backend in ("baseline", "candidate"):
                    calls = read(directory / "private" / (name + f"-r{rnd}-{backend}.json"))["calls"]
                    values[backend] = {row["case_id"]: row["total_ms"] for row in calls if row["phase"] == "formal"}
                require(set(values["baseline"]) == set(values["candidate"]) and len(values["baseline"]) == 6, "round recording pairs")
                cases = list(values["baseline"])
                old, new = [values["baseline"][case] for case in cases], [values["candidate"][case] for case in cases]
                rounds[str(rnd)] = {"reporting_tolerance_counts": paired_counts(new, old),
                    "exact_direction_counts": {"improved": sum(a < b for a, b in zip(new, old)),
                                               "tied": sum(a == b for a, b in zip(new, old)),
                                               "worse": sum(a > b for a, b in zip(new, old))}}
            candidate["complete_call_latency"]["round_paired_direction_counts"] = rounds
    result["audit_run"] = str(directory.relative_to(ROOT))
    result["audit_resources"] = {"elapsed_s": resources["elapsed_s"], "peak_sampled_tree_rss_bytes": resources["peak_sampled_bytes"],
        "minimum_host_available_bytes": resources["min_host_available_bytes"], "exit_code": 0, "own_children_remaining": 0}
    result["first_audit_tool_error"] = {"run": "results/encoder-optaudit/20261212T141215Z-73c1fe",
        "classification": "Auditor assumed eight original names; actual model has three Conv W/b pairs and a bias-free conv_out, seven names. Corrected to seven explicit source hashes plus M2 position first13 bytes. No new model inference."}
    result["default_deployment_changed"] = False
    result["public_scope"] = "Only anonymous aggregates across all six recordings, synthetic cases, model provenance and execution counts. No real recording identifiers, individual timing/summary, private array hashes or logs."
    serialized = json.dumps(result, ensure_ascii=False)
    cases = read(ROOT / "results/encoder-real-mel/20261211T105235Z-03ba34/private/provenance.json")["cases"]
    require(not any(case["id"] in serialized for case in cases), "private recording identifier in public result")
    require(output.resolve().is_relative_to((ROOT / "experiments/encoder-optaudit").resolve()), "public output scope")
    durable(output, result)
    print(json.dumps({"status": result["status"], "public_output": str(output.relative_to(ROOT))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/encoder-optaudit/summary.json")
    args = parser.parse_args()
    publish(args.directory.resolve(), args.output.resolve())
