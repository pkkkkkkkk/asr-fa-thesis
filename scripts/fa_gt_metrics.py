#!/usr/bin/env python3
"""Pure-stdlib metrics and deterministic alignment utilities for FA ground-truth evaluation.

Computes Qwen3-ASR Technical Report §4 Accumulated Averaging Shift (AAS, ms),
boundary tolerance hit rates, signed bias, monotonicity validity, and paired
utterance-level bootstrap confidence intervals.
"""
import math
import random
import statistics as stats
import unicodedata


TOLERANCES_MS = (40.0, 50.0, 80.0, 100.0, 150.0, 200.0)


def norm_text(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def align_word_lists(pred_words, ref_words):
    """Align normalized word/character sequences via deterministic Levenshtein DP.

    Returns (matched_pairs, edit_dist) where matched_pairs is a sorted list of
    (pred_idx, ref_idx) for exact normalized token matches along an optimal edit path.
    """
    a = [norm_text(w["word"]) for w in pred_words]
    b = [norm_text(w["word"]) for w in ref_words]
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        dpi = dp[i]
        dpp = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            dpi[j] = min(dpp[j] + 1, dpi[j - 1] + 1, dpp[j - 1] + cost)

    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs, dp[n][m]


def boundary_valid(words, duration_s: float, slack_s: float = 0.001) -> bool:
    if not words:
        return False
    edges = [float(w[k]) for w in words for k in ("start", "end")]
    if not all(math.isfinite(v) for v in edges):
        return False
    return edges == sorted(edges) and 0.0 <= edges[0] and edges[-1] <= duration_s + slack_s


def describe(values):
    if not values:
        return None
    vals = sorted(float(v) for v in values)
    assert all(math.isfinite(v) for v in vals)
    n = len(vals)
    return {
        "n": n,
        "mean": round(stats.mean(vals), 4),
        "p50": round(stats.median(vals), 4),
        "p90": round(vals[math.ceil(0.90 * n) - 1], 4),
        "p95": round(vals[math.ceil(0.95 * n) - 1], 4),
        "p99": round(vals[math.ceil(0.99 * n) - 1], 4),
        "min": round(vals[0], 4),
        "max": round(vals[-1], 4),
    }


def evaluate_alignment_corpus(items, *, match_mode: str = "exact", seed: int = 20261224, resamples: int = 10000):
    """Evaluate predicted word timestamps against reference timestamps.

    items: sequence of dicts with keys:
      - 'sample_id': str
      - 'pred_words': list[{'word', 'start', 'end'}]
      - 'ref_words': list[{'word', 'start', 'end'}]
      - 'duration_s': float

    match_mode:
      - 'exact': requires normalized word sequence to match identically
      - 'levenshtein': aligns normalized tokens via Levenshtein DP and evaluates matched pairs
    """
    assert match_mode in ("exact", "levenshtein")
    all_abs = []
    start_abs = []
    end_abs = []
    all_signed = []
    start_signed = []
    end_signed = []
    utt_aas = []
    utt_stats = []
    total_ref_words = 0
    total_pred_words = 0
    total_matched_words = 0
    total_edits = 0
    valid_count = 0
    exact_token_seq = 0

    for item in items:
        pw = item["pred_words"]
        rw = item["ref_words"]
        dur = float(item["duration_s"])
        total_ref_words += len(rw)
        total_pred_words += len(pw)
        if boundary_valid(pw, dur):
            valid_count += 1

        ptoks = [norm_text(w["word"]) for w in pw]
        rtoks = [norm_text(w["word"]) for w in rw]
        is_exact = (ptoks == rtoks)
        if is_exact:
            exact_token_seq += 1

        if match_mode == "exact":
            if not is_exact:
                raise ValueError(f"Token mismatch in exact mode for {item['sample_id']}: {len(ptoks)} vs {len(rtoks)}")
            pairs = list(zip(range(len(pw)), range(len(rw))))
            edits = 0
        else:
            pairs, edits = align_word_lists(pw, rw)

        total_edits += edits
        total_matched_words += len(pairs)
        u_abs = []
        for pi, ri in pairs:
            ds = (float(pw[pi]["start"]) - float(rw[ri]["start"])) * 1000.0
            de = (float(pw[pi]["end"]) - float(rw[ri]["end"])) * 1000.0
            ads, ade = abs(ds), abs(de)
            start_signed.append(ds)
            end_signed.append(de)
            all_signed.extend((ds, de))
            start_abs.append(ads)
            end_abs.append(ade)
            all_abs.extend((ads, ade))
            u_abs.extend((ads, ade))
        if u_abs:
            utt_aas.append(stats.mean(u_abs))
        utt_stats.append((len(u_abs), sum(u_abs)))

    n_b = len(all_abs)
    hit_rates = {}
    if n_b:
        hit_rates["exact_0ms_pct"] = round(100.0 * sum(v < 1e-3 for v in all_abs) / n_b, 4)
        for tol in TOLERANCES_MS:
            key = f"le_{int(tol)}ms_pct"
            hit_rates[key] = round(100.0 * sum(v <= tol + 1e-6 for v in all_abs) / n_b, 4)
        hit_rates["gt_50ms_err_pct"] = round(100.0 * sum(v > 50.0 + 1e-6 for v in all_abs) / n_b, 4)

    # Utterance-clustered bootstrap 95% CI on corpus AAS (weighted by boundary count per utterance)
    aas_ci = None
    if utt_stats and n_b:
        rng = random.Random(seed)
        k = len(utt_stats)
        boot = []
        for _ in range(resamples):
            picked = rng.choices(utt_stats, k=k)
            cnt = sum(c for c, _ in picked)
            if cnt > 0:
                boot.append(sum(s for _, s in picked) / cnt)
        boot.sort()
        lo_i = max(0, int(0.025 * len(boot)) - 1)
        hi_i = min(len(boot) - 1, int(0.975 * len(boot)) - 1)
        aas_ci = [round(boot[lo_i], 4), round(boot[hi_i], 4)]

    return {
        "utterances": len(items),
        "valid_monotonic_utterances": valid_count,
        "exact_token_seq_utterances": exact_token_seq,
        "ref_words": total_ref_words,
        "pred_words": total_pred_words,
        "matched_words": total_matched_words,
        "matched_word_recall_pct": round(100.0 * total_matched_words / total_ref_words, 4) if total_ref_words else None,
        "token_edits": total_edits,
        "matched_boundaries": n_b,
        "aas_ms": round(stats.mean(all_abs), 4) if n_b else None,
        "aas_utterance_bootstrap_95_ms": aas_ci,
        "start_aas_ms": round(stats.mean(start_abs), 4) if start_abs else None,
        "end_aas_ms": round(stats.mean(end_abs), 4) if end_abs else None,
        "signed_bias_ms": {
            "all": round(stats.mean(all_signed), 4) if all_signed else None,
            "start": round(stats.mean(start_signed), 4) if start_signed else None,
            "end": round(stats.mean(end_signed), 4) if end_signed else None,
        },
        "boundary_abs_shift_ms": describe(all_abs),
        "start_abs_shift_ms": describe(start_abs),
        "end_abs_shift_ms": describe(end_abs),
        "utterance_aas_ms": describe(utt_aas),
        "tolerance_hit_rates": hit_rates,
    }


def paired_utterance_bootstrap(paired_records, *, seed: int = 20261224, resamples: int = 10000):
    """Utterance-paired bootstrap 95% CI for NPU - GPU differences.

    paired_records: list of dicts with:
      - 'chars': int (ref chars)
      - 'gpu_edits': int, 'npu_edits': int
      - 'gpu_wall_ms': float, 'npu_wall_ms': float
      - 'gpu_b_cnt': int, 'gpu_b_sum': float (matched boundary count & abs shift sum ms)
      - 'npu_b_cnt': int, 'npu_b_sum': float
    """
    rng = random.Random(seed)
    n = len(paired_records)
    if n == 0:
        return None
    cer_d, wall_d, aas_d = [], [], []
    for _ in range(resamples):
        picked = rng.choices(paired_records, k=n)
        chars = sum(r["chars"] for r in picked)
        ed = sum(r["npu_edits"] - r["gpu_edits"] for r in picked)
        wd = sum(r["npu_wall_ms"] - r["gpu_wall_ms"] for r in picked)
        cer_d.append(100.0 * ed / chars)
        wall_d.append(wd / n)
        gc = sum(r["gpu_b_cnt"] for r in picked)
        nc = sum(r["npu_b_cnt"] for r in picked)
        if gc > 0 and nc > 0:
            aas_d.append(sum(r["npu_b_sum"] for r in picked) / nc - sum(r["gpu_b_sum"] for r in picked) / gc)

    def ci95(vals):
        s = sorted(vals)
        lo = max(0, int(0.025 * len(s)) - 1)
        hi = min(len(s) - 1, int(0.975 * len(s)) - 1)
        return [round(s[lo], 5), round(s[hi], 5)]

    return {
        "utterances": n,
        "resamples": resamples,
        "cer_delta_pp": ci95(cer_d),
        "wall_delta_ms": ci95(wall_d),
        "matched_aas_delta_ms": ci95(aas_d) if aas_d else None,
    }


def block_layout(rows, block_size: int = 25):
    """Deterministic AB/BA alternating block layout covering all rows once per backend."""
    for i, offset in enumerate(range(0, len(rows), block_size)):
        batch = rows[offset:offset + block_size]
        modes = ("gpu", "npu-sync") if i % 2 == 0 else ("npu-sync", "gpu")
        for mode in modes:
            yield f"{i:02d}-{mode}", mode, batch
