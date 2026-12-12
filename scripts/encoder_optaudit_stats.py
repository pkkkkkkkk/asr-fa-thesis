"""Frozen recording-unit statistics for same-semantics Encoder optimization."""
from itertools import product
import math

TIE_ABS = 1e-12
TIE_REL = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def linear_quantile(values, probability):
    values = sorted(float(value) for value in values)
    require(values and all(math.isfinite(value) for value in values), "finite nonempty quantile")
    require(0 <= probability <= 1, "quantile probability")
    position = (len(values) - 1) * probability
    low = int(position)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (position - low)


def distribution(values):
    values = [float(value) for value in values]
    require(values and all(math.isfinite(value) for value in values), "finite distribution")
    return {"count": len(values), "mean": math.fsum(values) / len(values),
            "median": linear_quantile(values, .5), "empirical_p95": linear_quantile(values, .95),
            "min": min(values), "max": max(values)}


def paired_counts(candidate, baseline):
    require(len(candidate) == len(baseline) == 6, "six recording pairs required")
    counts = {"improved": 0, "tied": 0, "worse": 0}
    for new, old in zip(candidate, baseline):
        require(math.isfinite(new) and math.isfinite(old), "finite pair")
        key = "tied" if math.isclose(new, old, rel_tol=TIE_REL, abs_tol=TIE_ABS) else "improved" if new < old else "worse"
        counts[key] += 1
    return counts


def exact_paired_bootstrap(deltas):
    """Percentile CI of mean paired differences; 6^6 equally likely samples."""
    values = tuple(float(value) for value in deltas)
    require(len(values) == 6 and all(math.isfinite(value) for value in values), "six finite recording differences required")
    means = [math.fsum(values[index] for index in draw) / 6 for draw in product(range(6), repeat=6)]
    require(len(means) == 46656, "exact bootstrap enumeration")
    return {"independent_units": 6, "resamples": len(means), "confidence": .95,
            "estimate": math.fsum(values) / 6, "lower": linear_quantile(means, .025),
            "upper": linear_quantile(means, .975),
            "method": "exact recording-paired percentile bootstrap with replacement; linear quantiles"}


def latency_summary(records, case_order):
    """Input records are private; return public aggregates and private paired rows."""
    require(len(case_order) == len(set(case_order)) == 6, "six frozen recordings")
    require(len(records) == 24, "two rounds by two backends by six recordings")
    indexed = {}
    for row in records:
        key = (row["round"], row["backend"], row["case_id"])
        require(key[0] in (1, 2) and key[1] in ("baseline", "candidate") and key[2] in case_order, "unknown latency association")
        require(key not in indexed, "duplicate latency association")
        value = float(row["total_ms"])
        require(math.isfinite(value) and value >= 0, "invalid latency")
        indexed[key] = value
    rounds, references = {}, []
    for round_id in (1, 2):
        current = {backend: [indexed[(round_id, backend, case)] for case in case_order] for backend in ("baseline", "candidate")}
        rounds[str(round_id)] = {backend: distribution(values) for backend, values in current.items()}
        old, new = rounds[str(round_id)]["baseline"]["mean"], rounds[str(round_id)]["candidate"]["mean"]
        require(old > 0, "positive baseline mean")
        references.append({"round": round_id, "candidate_over_baseline_mean": new / old,
                           "decreased_more_than_two_percent": new / old < .98})
    paired = [{"case_id": case, **{backend: math.fsum(indexed[(rnd, backend, case)] for rnd in (1, 2)) / 2
                                  for backend in ("baseline", "candidate")}} for case in case_order]
    values = {backend: [row[backend] for row in paired] for backend in ("baseline", "candidate")}
    differences = [row["candidate"] - row["baseline"] for row in paired]
    estimates = {backend: distribution(v) for backend, v in values.items()}
    return {"independent_recordings": 6, "repetitions_per_recording_per_backend": 2,
            "recording_two_round_means_ms": estimates, "round_recording_call_ms": rounds,
            "paired_candidate_minus_baseline_ms": distribution(differences),
            "paired_counts": paired_counts(values["candidate"], values["baseline"]),
            "mean_candidate_over_baseline": estimates["candidate"]["mean"] / estimates["baseline"]["mean"],
            "paired_95_percent_bootstrap_ms": exact_paired_bootstrap(differences),
            "round_improvement_reference": references,
            "both_rounds_decreased_more_than_two_percent": all(row["decreased_more_than_two_percent"] for row in references),
            "aggregation": "Average each recording's two runs per backend first, then give all six recordings equal weight; per-round P95 is empirical over six recordings."}, paired


def numerical_summary(records):
    require(len(records) == 6 and len({row["case_id"] for row in records}) == 6, "six numerical recording pairs")
    result, mean_changes = {}, []
    for reference in ("cpu", "gpu"):
        section = {}
        for metric in ("max_abs", "mean_abs", "relative_l2"):
            values = {backend: [float(row[backend][reference][metric]) for row in records] for backend in ("baseline", "candidate")}
            old, new = values["baseline"], values["candidate"]
            section[metric] = {backend: distribution(v) for backend, v in values.items()}
            section[metric]["paired_counts"] = paired_counts(new, old)
            section[metric]["paired_candidate_minus_baseline"] = distribution([a - b for a, b in zip(new, old)])
            if metric == "relative_l2":
                section[metric]["paired_95_percent_bootstrap"] = exact_paired_bootstrap([a - b for a, b in zip(new, old)])
                mean_changes.append(math.fsum(new) < math.fsum(old) and not math.isclose(math.fsum(new), math.fsum(old), rel_tol=TIE_REL, abs_tol=TIE_ABS))
        result["versus_" + reference] = section
    result["both_cpu_and_gpu_mean_relative_l2_decreased"] = all(mean_changes)
    result["primary_reference"] = "same-source M2 CPU FP32 final concatenated embedding"
    result["parallel_reference"] = "original GPU final concatenated embedding"
    result["tie_handling"] = {"absolute_tolerance": TIE_ABS, "relative_tolerance": TIE_REL,
                              "scope": "floating-point reporting ties only; not an acceptance tolerance"}
    result["scope"] = "Six fixed development recordings; aggregate error improvement is not numerical acceptance or recognition quality. All worsening recording counts are retained."
    return result
