"""No-model synthetic checks for predeclared optimization statistics."""
import math

from encoder_optaudit_stats import exact_paired_bootstrap, latency_summary, numerical_summary, paired_counts


def rejects(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("Invalid sampling unit accepted")


def main():
    result = exact_paired_bootstrap([-1] * 6)
    assert result["resamples"] == 46656 and result["lower"] == result["upper"] == -1
    result = exact_paired_bootstrap([0, 0, 0, 0, 0, 6])
    assert result["estimate"] == 1 and result["lower"] == 0 and result["upper"] == 3
    rejects(exact_paired_bootstrap, [-1] * 12)
    assert paired_counts([.9, 1, 1.1, 1, 1, 1], [1] * 6) == {"improved": 1, "tied": 4, "worse": 1}
    cases = list("abcdef")
    records = [{"round": rnd, "backend": backend, "case_id": case,
                "total_ms": (100 + 10 * i) * (.95 if backend == "candidate" else 1)}
               for rnd in (1, 2) for backend in ("baseline", "candidate") for i, case in enumerate(cases)]
    summary, private = latency_summary(records, cases)
    assert summary["both_rounds_decreased_more_than_two_percent"]
    assert math.isclose(summary["mean_candidate_over_baseline"], .95)
    assert summary["paired_counts"] == {"improved": 6, "tied": 0, "worse": 0}
    assert summary["paired_95_percent_bootstrap_ms"]["independent_units"] == 6
    assert summary["recording_two_round_means_ms"]["baseline"]["count"] == 6
    rejects(latency_summary, records[:-1], cases)
    rejects(latency_summary, records + records[:1], cases)
    metric = lambda value: {key: value for key in ("max_abs", "mean_abs", "relative_l2")}
    numerical = [{"case_id": case, "baseline": {ref: metric(.1) for ref in ("cpu", "gpu")},
                  "candidate": {ref: metric(.09) for ref in ("cpu", "gpu")}} for case in cases]
    assert numerical_summary(numerical)["both_cpu_and_gpu_mean_relative_l2_decreased"]
    numerical[-1]["candidate"]["gpu"] = metric(.2)
    result = numerical_summary(numerical)
    assert not result["both_cpu_and_gpu_mean_relative_l2_decreased"]
    assert result["versus_gpu"]["relative_l2"]["paired_counts"]["worse"] == 1
    print("passed: recording-unit pairing, exact 6^6 bootstrap, improvement references and worsening disclosure")


if __name__ == "__main__":
    main()
