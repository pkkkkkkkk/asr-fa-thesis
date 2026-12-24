#!/usr/bin/env python3
"""Zero-model unit tests for FA ground-truth metrics, alignment, and block layout."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fa_gt_metrics as m


def test_exact_aas_and_bias():
    ref = [
        {"word": "你", "start": 0.10, "end": 0.30},
        {"word": "好", "start": 0.30, "end": 0.60},
    ]
    # Shift start by +20ms, end by -40ms -> abs shifts [20, 40, 20, 40], mean=30ms, signed mean=-10ms
    pred = [
        {"word": "你", "start": 0.12, "end": 0.26},
        {"word": "好", "start": 0.32, "end": 0.56},
    ]
    res = m.evaluate_alignment_corpus(
        [{"sample_id": "u1", "pred_words": pred, "ref_words": ref, "duration_s": 1.0}],
        match_mode="exact",
        resamples=200,
    )
    assert res["matched_words"] == 2 and res["matched_boundaries"] == 4
    assert math.isclose(res["aas_ms"], 30.0, abs_tol=1e-4)
    assert math.isclose(res["start_aas_ms"], 20.0, abs_tol=1e-4)
    assert math.isclose(res["end_aas_ms"], 40.0, abs_tol=1e-4)
    assert math.isclose(res["signed_bias_ms"]["all"], -10.0, abs_tol=1e-4)
    assert math.isclose(res["signed_bias_ms"]["start"], 20.0, abs_tol=1e-4)
    assert math.isclose(res["signed_bias_ms"]["end"], -40.0, abs_tol=1e-4)
    assert res["tolerance_hit_rates"]["le_40ms_pct"] == 100.0
    assert res["tolerance_hit_rates"]["gt_50ms_err_pct"] == 0.0
    assert res["valid_monotonic_utterances"] == 1


def test_levenshtein_alignment_with_edits():
    ref = [
        {"word": "今", "start": 0.0, "end": 0.2},
        {"word": "天", "start": 0.2, "end": 0.4},
        {"word": "天", "start": 0.4, "end": 0.6},
        {"word": "气", "start": 0.6, "end": 0.8},
        {"word": "好", "start": 0.8, "end": 1.0},
    ]
    # 1 substitution ("天"->"地") + 1 insertion ("真") -> 4 matched chars, edits = 2
    pred = [
        {"word": "今", "start": 0.0, "end": 0.24},
        {"word": "地", "start": 0.24, "end": 0.40},
        {"word": "天", "start": 0.40, "end": 0.60},
        {"word": "气", "start": 0.60, "end": 0.80},
        {"word": "真", "start": 0.80, "end": 0.90},
        {"word": "好", "start": 0.90, "end": 1.00},
    ]
    pairs, edits = m.align_word_lists(pred, ref)
    assert edits == 2
    assert pairs == [(0, 0), (2, 2), (3, 3), (5, 4)]
    res = m.evaluate_alignment_corpus(
        [{"sample_id": "u2", "pred_words": pred, "ref_words": ref, "duration_s": 1.1}],
        match_mode="levenshtein",
        resamples=200,
    )
    assert res["matched_words"] == 4 and res["token_edits"] == 2
    assert res["exact_token_seq_utterances"] == 0
    # Matched shifts: (0,0)->[0,40], (2,2)->[0,0], (3,3)->[0,0], (5,4)->[100,0] => sum=140 / 8 = 17.5ms
    assert math.isclose(res["aas_ms"], 17.5, abs_tol=1e-4)
    assert res["tolerance_hit_rates"]["le_80ms_pct"] == 87.5  # 7/8
    assert res["tolerance_hit_rates"]["le_100ms_pct"] == 100.0


def test_boundary_validity():
    ok = [{"word": "a", "start": 0.0, "end": 0.5}, {"word": "b", "start": 0.5, "end": 1.0}]
    bad_order = [{"word": "a", "start": 0.0, "end": 0.6}, {"word": "b", "start": 0.5, "end": 1.0}]
    bad_dur = [{"word": "a", "start": 0.0, "end": 1.05}]
    assert m.boundary_valid(ok, 1.0)
    assert not m.boundary_valid(bad_order, 1.0)
    assert not m.boundary_valid(bad_dur, 1.0)
    assert not m.boundary_valid([], 1.0)


def test_block_layout():
    rows = [{"sample_id": f"s{i}"} for i in range(200)]
    blocks = list(m.block_layout(rows, block_size=25))
    assert len(blocks) == 16
    gpu_ids = [r["sample_id"] for _, mode, b in blocks if mode == "gpu" for r in b]
    npu_ids = [r["sample_id"] for _, mode, b in blocks if mode == "npu-sync" for r in b]
    assert len(gpu_ids) == 200 and len(set(gpu_ids)) == 200
    assert gpu_ids == npu_ids
    # Alternating AB / BA
    assert [mode for _, mode, _ in blocks[:4]] == ["gpu", "npu-sync", "npu-sync", "gpu"]


def test_paired_bootstrap_determinism():
    recs = [
        {"chars": 20, "gpu_edits": 2, "npu_edits": 2, "gpu_wall_ms": 500.0, "npu_wall_ms": 440.0,
         "gpu_b_cnt": 36, "gpu_b_sum": 1080.0, "npu_b_cnt": 36, "npu_b_sum": 1080.0}
        for _ in range(10)
    ]
    a = m.paired_utterance_bootstrap(recs, resamples=500)
    b = m.paired_utterance_bootstrap(recs, resamples=500)
    assert a == b
    assert a["wall_delta_ms"] == [-60.0, -60.0]
    assert a["cer_delta_pp"] == [0.0, 0.0]
    assert a["matched_aas_delta_ms"] == [0.0, 0.0]


if __name__ == "__main__":
    test_exact_aas_and_bias()
    test_levenshtein_alignment_with_edits()
    test_boundary_validity()
    test_block_layout()
    test_paired_bootstrap_determinism()
    print("ALL_FA_GT_METRICS_TESTS_PASSED")
