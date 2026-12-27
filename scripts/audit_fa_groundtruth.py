#!/usr/bin/env python3
"""Offline zero-inference auditor for wordvoice-5a-human-zh FA ground-truth benchmark.

Verifies all saved artifacts, device execution evidence, XRT counts, and exports
strictly anonymized aggregate JSON (zero raw transcripts or CJK text).
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

from audit_mtmd_async_prefetch import EXPECTED_XRT, verify_bridge_dir
from check_midpoint_p5 import check_log
from fa_gt_metrics import (
    align_word_lists,
    block_layout,
    boundary_valid,
    describe,
    edit_distance,
    evaluate_alignment_corpus,
    norm_text,
    paired_utterance_bootstrap,
)
from project_config import ROOT
from run_aishell_pipeline import WARM, shapes
from run_encoder_real_profile import durable
from run_fa_groundtruth import DATA, load_dataset, shuffled_rows

sys.path.insert(0, str(ROOT / "pipeline"))
from phase2_pipeline import llama_fa_text


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def assert_no_cjk(obj, path="root"):
    """Privacy guard: ensure exported summary contains zero raw transcript text."""
    if isinstance(obj, str):
        if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", obj):
            raise AssertionError(f"Unexpected CJK string in anonymized summary at {path}: {obj[:40]!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_cjk(k, f"{path}.{k}")
            assert_no_cjk(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_cjk(v, f"{path}[{i}]")


def audit_e2e_block(path: Path, mode: str, batch, data_dir: Path, *, pooled=False):
    start, finish = read_json(path / "start.json"), read_json(path / "finish.json")
    npu = (mode == "npu-sync")
    assert start["plan"]["encoder"] == mode and start["plan"]["fa_mode"] == "both"
    assert [x["manifest"] for x in start["devices"]] == [npu, False]
    if start["plan"].get("asr_dry"):
        from run_pipeline import DRY_SETTINGS
        assert start["plan"]["dry_verified"] == DRY_SETTINGS
    assert finish["exit_codes"] == [0, 0]
    calls = read_jsonl(path / "requests.jsonl")
    assert [x["id"] for x in calls] == [None] * len(WARM) + [x["sample_id"] for x in batch]
    inputs = list(WARM) + [data_dir / x["audio_filepath"] for x in batch]
    expected = []
    for item, audio in zip(calls, inputs):
        assert item["windows"] == shapes(audio)
        expected.extend(item["windows"])
        res = item["response"]
        prof = res["asr_profile"]
        assert ("asr_repeat_period" in prof) == start["plan"].get("repeat_guard", False)
        assert 0 <= prof.get("asr_repeat_period", 0) <= 16
        assert res["success"] and res["words"] and res["text"] and item["wall_ms"] > 0
        assert [w["word"] for w in res["words"]] == llama_fa_text(res["text"]).split()
        assert prof["audio_encode_ms"] > 0 and prof["cache_n"] == 0
        assert prof["prompt_n"] == 15 + sum(13 * (w // 100) for w in item["windows"])
        assert prof["predicted_n"] > 0
        assert all(res["timing"][k] > 0 for k in ("asr_s", "fa_encode_s", "fa_decode_s"))
    check_log(path / "asr.log", "sync" if npu else "gpu", expected)
    for name in ("asr.log", "pipeline.log"):
        log = (path / name).read_text(errors="replace")
        assert "offloaded 29/29 layers to GPU" in log
        if name == "pipeline.log":
            assert "CLIP using Vulkan0 backend" in log and "NPU audio bridge ready" not in log
    result = dict(
        block=path.name,
        mode=mode,
        count=len(batch),
        ready_s=round(start["ready_s"], 3),
        windows_with_warmup=len(expected),
        **finish,
    )
    if pooled:
        from audit_concurrency_attribution import verify_npu_bridge_xrt
        plan = start['plan']
        assert npu and plan['npu_variant'] == 'pooled' and plan['repeat_guard'] and plan['asr_dry']
        assert plan['pooled_kv_sha256'] == 'd52041412b182d293df94c1ed3c11082e586f2dd27fee2931eb1a22deeff5ce5'
        assert plan['props_verified'] == {'total_slots': 1, 'slot_n_ctx': 4096}
        assert '--no-kv-unified' in plan['asr_command'] and '--no-cache-prompt' in plan['asr_command']
        assert finish['resources']['min_available_gib'] >= 8 and not finish['resources'].get('stop_reason')
        result['kv_clears'] = (path/'asr.log').read_text(errors='replace').count('[asr-kv] cleared stream 0 ')
        assert result['kv_clears'] == len(calls)-1
        result['bridge'] = verify_npu_bridge_xrt(path/'bridge', expected, variant='pooled')
    elif npu:
        bridge = path / "bridge"
        info = verify_bridge_dir(bridge)
        ready = read_json(bridge / "ready-snapshot.json")
        assert ready["protocol_version"] == 2 and read_json(bridge / "manifest.json")["status"] == "stopped"
        counts = Counter(map(str, expected))
        assert info["xrt_cmds_by_shape"] == {k: (counts[k] + 1) * v for k, v in EXPECTED_XRT.items()}
        assert info["worker_calls_total"] == len(expected) + 8
        assert all(
            not Path(w["sock"]).exists() and not (Path("/dev/shm") / w["shm_v2"]).exists()
            for w in ready["workers"].values()
        )
        result["bridge"] = info
    return calls[len(WARM):], result


def slice_alignment(items, row_map):
    out = {"overall": evaluate_alignment_corpus(items, match_mode="exact")}
    out["by_windows"] = {
        str(n): evaluate_alignment_corpus(
            [it for it in items if len(row_map[it["sample_id"]]["windows"]) == n],
            match_mode="exact",
        )
        for n in sorted({len(r["windows"]) for r in row_map.values()})
    }
    out["by_duration"] = {
        b: evaluate_alignment_corpus(
            [it for it in items if row_map[it["sample_id"]]["duration_bin"] == b],
            match_mode="exact",
        )
        for b in ("lt4", "4to6", "6to8", "8to10", "ge10")
        if any(row_map[it["sample_id"]]["duration_bin"] == b for it in items)
    }
    return out


def make_e2e_record(item, row):
    res = item["response"]
    ref_norm = norm_text(row["reference_text"])
    hyp_norm = norm_text(res["text"])
    timings = {
        k: res["asr_profile"][k]
        for k in ("audio_preprocess_ms", "audio_encode_ms", "text_prefill_wall_ms",
                  "prompt_ms", "predicted_ms", "predicted_n", "queue_ms")
    }
    timings.update({
        k[:-2] + "_ms": 1000.0 * res["timing"][k]
        for k in ("asr_s", "fa_encode_s", "fa_decode_s", "overlap_s", "total_s")
    })
    timings["wall_ms"] = item["wall_ms"]
    words = res["words"]
    pairs_gt, edits_tok = align_word_lists(words, row["gt_words"])
    shifts_gt = [
        abs(float(words[pi][k]) - float(row["gt_words"][ri][k])) * 1000.0
        for pi, ri in pairs_gt
        for k in ("start", "end")
    ]
    return {
        "sample_id": row["sample_id"],
        "times": timings,
        "text": res["text"],
        "hyp": hyp_norm,
        "ref": ref_norm,
        "chars": len(ref_norm),
        "errors": edit_distance(ref_norm, hyp_norm),
        "repeat_stop": res["asr_profile"].get("asr_repeat_period", 0) > 0,
        "words": words,
        "gt_words": row["gt_words"],
        "duration": row["duration_s"],
        "duration_bin": row["duration_bin"],
        "windows": item["windows"],
        "valid": boundary_valid(words, row["duration_s"]),
        "gt_matched_b_cnt": len(shifts_gt),
        "gt_matched_b_sum_ms": sum(shifts_gt),
    }


def summarize_e2e_group(group):
    chars = sum(x["chars"] for x in group)
    errors = sum(x["errors"] for x in group)
    wall = sum(x["times"]["wall_ms"] for x in group)
    duration = sum(x["duration"] for x in group)
    return {
        "n": len(group),
        "reference_chars": chars,
        "edits": errors,
        "cer_pct": round(100.0 * errors / chars, 5) if chars else None,
        "exact_ref_match": sum(x["errors"] == 0 for x in group),
        "valid_boundaries": sum(x["valid"] for x in group),
        "words": sum(len(x["words"]) for x in group),
        "audio_s": round(duration, 4),
        "wall_s": round(wall / 1000.0, 4),
        "rtf": round((wall / 1000.0) / duration, 6) if duration else None,
        "capped": sum(x["times"]["predicted_n"] >= 256 for x in group),
        "repeat_stops": sum(x["repeat_stop"] for x in group),
        "times": {k: describe([x["times"][k] for x in group]) for k in group[0]["times"]},
    }


def summarize_e2e_pairs(pairs):
    delta_wall = [b["times"]["wall_ms"] - a["times"]["wall_ms"] for a, b in pairs]
    same = [(a, b) for a, b in pairs if a["hyp"] == b["hyp"]]
    diff = [(a, b) for a, b in pairs if a["hyp"] != b["hyp"]]
    both_exact_ref = [(a, b) for a, b in pairs if a["errors"] == 0 and b["errors"] == 0]

    # Same-hyp FA exactness check
    same_max_diff_ms = 0.0
    same_ident = 0
    for a, b in same:
        if a["words"] == b["words"]:
            same_ident += 1
        elif len(a["words"]) == len(b["words"]):
            for wa, wb in zip(a["words"], b["words"]):
                same_max_diff_ms = max(
                    same_max_diff_ms,
                    abs(wa["start"] - wb["start"]) * 1000.0,
                    abs(wa["end"] - wb["end"]) * 1000.0,
                )

    def fa_eval(pair_list, side, mode):
        items = [
            {
                "sample_id": p[side]["sample_id"],
                "pred_words": p[side]["words"],
                "ref_words": p[side]["gt_words"],
                "duration_s": p[side]["duration"],
            }
            for p in pair_list
        ]
        return evaluate_alignment_corpus(items, match_mode=mode) if items else None

    # Diff-subset GPU vs NPU direct matched-character comparison
    diff_gpu_vs_npu = None
    if diff:
        diff_items = [
            {
                "sample_id": a["sample_id"],
                "pred_words": b["words"],
                "ref_words": a["words"],
                "duration_s": a["duration"],
            }
            for a, b in diff
        ]
        diff_gpu_vs_npu = evaluate_alignment_corpus(diff_items, match_mode="levenshtein")

    boot_input = [
        {
            "chars": a["chars"],
            "gpu_edits": a["errors"],
            "npu_edits": b["errors"],
            "gpu_wall_ms": a["times"]["wall_ms"],
            "npu_wall_ms": b["times"]["wall_ms"],
            "gpu_b_cnt": a["gt_matched_b_cnt"],
            "gpu_b_sum": a["gt_matched_b_sum_ms"],
            "npu_b_cnt": b["gt_matched_b_cnt"],
            "npu_b_sum": b["gt_matched_b_sum_ms"],
        }
        for a, b in pairs
    ]

    return {
        "gpu": summarize_e2e_group([a for a, _ in pairs]),
        "npu": summarize_e2e_group([b for _, b in pairs]),
        "delta_wall_ms": describe(delta_wall),
        "npu_faster": sum(v < 0 for v in delta_wall),
        "raw_equal": sum(a["text"] == b["text"] for a, b in pairs),
        "normalized_equal": len(same),
        "normalized_diff": len(diff),
        "same_hyp_identical_fa": same_ident,
        "same_hyp_max_boundary_diff_ms": round(same_max_diff_ms, 4),
        "fewer_edits_npu": sum(b["errors"] < a["errors"] for a, b in pairs),
        "more_edits_npu": sum(b["errors"] > a["errors"] for a, b in pairs),
        "utterance_bootstrap_95_npu_minus_gpu": paired_utterance_bootstrap(boot_input),
        "fa_vs_human_gt": {
            "all_utterances_levenshtein": {
                "gpu": fa_eval(pairs, 0, "levenshtein"),
                "npu": fa_eval(pairs, 1, "levenshtein"),
            },
            "both_exact_ref_utterances": {
                "count": len(both_exact_ref),
                "gpu": fa_eval(both_exact_ref, 0, "exact"),
                "npu": fa_eval(both_exact_ref, 1, "exact"),
            },
            "same_asr_norm_utterances": {
                "count": len(same),
                "gpu": fa_eval(same, 0, "levenshtein"),
                "npu": fa_eval(same, 1, "levenshtein"),
            },
            "diff_asr_norm_utterances": {
                "count": len(diff),
                "gpu_vs_gt": fa_eval(diff, 0, "levenshtein"),
                "npu_vs_gt": fa_eval(diff, 1, "levenshtein"),
                "npu_vs_gpu": diff_gpu_vs_npu,
            },
        },
    }


def audit_run(run_dir: Path, publish_path: Path | None = None):
    rows, manifest_sha = load_dataset()
    row_map = {r["sample_id"]: r for r in rows}
    ds_summary = read_json(DATA / "summary.json")

    report = {
        "status": "passed_offline_audit",
        "run": run_dir.name,
        "dataset": {
            "name": "XXH333/WordVoice-5A (wordvoice-5a-human, Chinese subset)",
            "license": ds_summary["license"],
            "source_commit": ds_summary["source_commit"],
            "manifest_sha256": manifest_sha,
            "utterances": ds_summary["utterances"],
            "total_chars": ds_summary["total_chars"],
            "total_boundaries": ds_summary["total_boundaries"],
            "total_duration_s": ds_summary["total_duration_s"],
            "by_window_count": ds_summary["by_window_count"],
            "by_duration_bin": ds_summary["by_duration_bin"],
        },
    }

    # 1. Official CPU FP32 reference
    official_map = None
    off_jsonl = run_dir / "official_ref.jsonl"
    off_meta_p = run_dir / "official_ref_meta.json"
    if off_jsonl.is_file() and off_meta_p.is_file():
        off_meta = read_json(off_meta_p)
        assert off_meta.get("manifest_sha256") == manifest_sha
        off_rows = read_jsonl(off_jsonl)
        assert len(off_rows) == len(rows)
        official_map = {x["sample_id"]: x for x in off_rows}
        assert set(official_map) == set(row_map)
        items_off = [
            {
                "sample_id": r["sample_id"],
                "pred_words": official_map[r["sample_id"]]["words"],
                "ref_words": r["gt_words"],
                "duration_s": r["duration_s"],
            }
            for r in rows
        ]
        report["official_ref_vs_human_gt"] = {
            "meta": {k: v for k, v in off_meta.items() if k != "model_dir"},
            "wall_ms": describe([official_map[r["sample_id"]]["wall_ms"] for r in rows]),
            **slice_alignment(items_off, row_map),
        }

    # 2. Oracle llama-fa (GPU F16, and optional CPU F16)
    for fa_mode, suffix in (("both", ""), ("cpu", "_cpu")):
        lf_jsonl = run_dir / f"oracle_llama_fa{suffix}.jsonl"
        lf_meta_p = run_dir / f"oracle_llama_fa{suffix}_meta.json"
        if not (lf_jsonl.is_file() and lf_meta_p.is_file()):
            continue
        lf_meta = read_json(lf_meta_p)
        assert lf_meta["manifest_sha256"] == manifest_sha and lf_meta["exit_code"] == 0
        lf_rows = read_jsonl(lf_jsonl)
        assert len(lf_rows) == len(rows)
        lf_map = {x["sample_id"]: x for x in lf_rows}
        assert set(lf_map) == set(row_map)
        items_gt = [
            {
                "sample_id": r["sample_id"],
                "pred_words": lf_map[r["sample_id"]]["words"],
                "ref_words": r["gt_words"],
                "duration_s": r["duration_s"],
            }
            for r in rows
        ]
        section_key = "oracle_llama_fa_gpu" if fa_mode == "both" else f"oracle_llama_fa_{fa_mode}"
        section = {
            "meta": {k: v for k, v in lf_meta.items() if k != "asset_sha256"},
            "wall_ms": describe([lf_map[r["sample_id"]]["wall_ms"] for r in rows]),
            "fa_encode_ms": describe([lf_map[r["sample_id"]]["fa_encode_ms"] for r in rows]),
            "fa_decode_ms": describe([lf_map[r["sample_id"]]["fa_decode_ms"] for r in rows]),
            "vs_human_gt": slice_alignment(items_gt, row_map),
        }
        if official_map is not None:
            items_off_cmp = [
                {
                    "sample_id": r["sample_id"],
                    "pred_words": lf_map[r["sample_id"]]["words"],
                    "ref_words": official_map[r["sample_id"]]["words"],
                    "duration_s": r["duration_s"],
                }
                for r in rows
            ]
            section["vs_official_cpu_fp32"] = evaluate_alignment_corpus(items_off_cmp, match_mode="exact")
        report[section_key] = section

    # 3. End-to-End paired GPU vs NPU
    e2e_dir = run_dir / "e2e"
    if (e2e_dir / "setup.json").is_file():
        setup = read_json(e2e_dir / "setup.json")
        assert setup["manifest_sha256"] == manifest_sha
        ordered = shuffled_rows(rows)
        records = {}
        evidence = []
        ref_plan = None
        for name, mode, batch in block_layout(ordered, block_size=setup["block_size"]):
            bdir = e2e_dir / name
            start = read_json(bdir / "start.json")
            plan = {k: v for k, v in start["plan"].items() if k != "encoder"}
            assert plan["repeat_guard"] == setup["repeat_guard"]
            assert plan["asr_dry"] == setup["asr_dry"]
            ref_plan = ref_plan or plan
            assert plan == ref_plan
            calls, info = audit_e2e_block(bdir, mode, batch, DATA)
            evidence.append(info)
            for item, row in zip(calls, batch):
                key = (mode, row["sample_id"])
                assert key not in records
                records[key] = make_e2e_record(item, row)
        assert len(records) == 2 * len(ordered)
        pairs = [(records["gpu", r["sample_id"]], records["npu-sync", r["sample_id"]]) for r in ordered]
        assert all(a["windows"] == b["windows"] for a, b in pairs)

        npu_blocks = [b for b in evidence if b["mode"] == "npu-sync"]
        gpu_blocks = [b for b in evidence if b["mode"] == "gpu"]
        e2e_summary = {
            "repeat_guard": setup["repeat_guard"],
            "asr_dry": setup["asr_dry"],
            "block_size": setup["block_size"],
            "pause_s": setup["pause_s"],
            "total_blocks": len(evidence),
            "total_requests": len(records),
            "total_npu_xrt_cmds": sum(b["bridge"]["xrt_cmds_total"] for b in npu_blocks),
            "total_npu_worker_calls": sum(b["bridge"]["worker_calls_total"] for b in npu_blocks),
            "resources": {
                "gpu_peak_tree_rss_mib": max(b["tree_peak_sampled_mib"] for b in gpu_blocks),
                "npu_peak_tree_rss_mib": max(b["tree_peak_sampled_mib"] for b in npu_blocks),
                "min_host_available_gib": min(b["resources"]["min_available_gib"] for b in evidence),
                "gpu_steady_busy_mean_pct": round(
                    sum(b["resources"]["gpu_busy_percent"]["mean"] for b in gpu_blocks) / len(gpu_blocks), 2
                ) if all(b["resources"]["gpu_busy_percent"]["mean"] is not None for b in gpu_blocks) else None,
                "npu_steady_busy_mean_pct": round(
                    sum(b["resources"]["gpu_busy_percent"]["mean"] for b in npu_blocks) / len(npu_blocks), 2
                ) if all(b["resources"]["gpu_busy_percent"]["mean"] is not None for b in npu_blocks) else None,
            },
            "overall": summarize_e2e_pairs(pairs),
            "by_windows": {
                str(n): summarize_e2e_pairs([(a, b) for a, b in pairs if len(a["windows"]) == n])
                for n in sorted({len(a["windows"]) for a, _ in pairs})
            },
            "by_order": {
                "gpu_first_blocks": summarize_e2e_pairs([
                    p for i, p in enumerate(pairs) if (i // setup["block_size"]) % 2 == 0
                ]),
                "npu_first_blocks": summarize_e2e_pairs([
                    p for i, p in enumerate(pairs) if (i // setup["block_size"]) % 2 == 1
                ]),
            },
        }
        report["e2e_paired"] = e2e_summary

    assert_no_cjk(report)
    durable(run_dir / "summary.json", report)
    if publish_path is not None:
        publish_path.parent.mkdir(parents=True, exist_ok=True)
        durable(publish_path, report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--publish", type=Path, default=None)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    audit_run(args.run_dir.resolve(), args.publish.resolve() if args.publish else None)


if __name__ == "__main__":
    main()
