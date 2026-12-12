"""Small no-model checks for independent diagnostics audit arithmetic."""
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from audit_encoder_diagnostics import array, bf16_rne, clipped_union, distance, interval_union, stats, verify_metric


def rejects(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("Invalid evidence accepted")


def main():
    actual = np.array([[2, 0], [0, 0]], dtype=np.float32)
    reference = np.array([[1, 2], [3, 4]], dtype=np.float32)
    result = distance(actual, reference)
    assert result["max_abs"] == 4 and result["mean_abs"] == 2.5
    assert np.isclose(result["relative_l2"], 1)
    assert result["missing_nonzero_rows"] == 1 and result["missing_nonzero_columns"] == 1
    assert distance(np.zeros((1, 1)), np.zeros((1, 1)))["relative_l2"] == 0
    rejects(distance, np.ones((2, 2)), np.ones((3, 2)))
    rejects(distance, np.ones((2, 2)), np.ones((4,)))
    rejects(distance, np.array([np.nan]), np.array([0]))
    bad = dict(result, mean_abs=2.0)
    rejects(verify_metric, actual, reference, bad)
    assert interval_union([(0, 10), (3, 7), (8, 12), (20, 25)]) == 17
    assert interval_union([(0.25, 1.5), (1, 2)]) == 1.75
    assert interval_union([]) == 0
    rejects(interval_union, [(3, 1)])
    rejects(interval_union, [(float("nan"), 1)])
    assert clipped_union([{"start_ns": -20, "end_ns": 40}, {"start_ns": 20, "end_ns": 90}, {"start_ns": 110, "end_ns": 120}], {"start_ns": 0, "end_ns": 100}) == 90
    assert stats([1, 2, 3, 4])["p95_ms"] == 3.8499999999999996
    # BF16 RNE: even and odd half ties, positive/negative, subnormal carry,
    # signed zero, infinity and a nonzero NaN payload.
    original = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000,
                         0x00008000, 0x00018000, 0x007fffff, 0x80000000,
                         0x7f800000, 0xff800000, 0x7f800001], dtype="<u4")
    expected = np.array([0x3f800000, 0x3f820000, 0xbf800000, 0xbf820000,
                         0x00000000, 0x00020000, 0x00800000, 0x80000000,
                         0x7f800000, 0xff800000, 0x7fc00000], dtype="<u4")
    np.testing.assert_array_equal(bf16_rne(original.view("<f4")).view("<u4"), expected)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.f32"
        reference.astype("<f4").tofile(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        np.testing.assert_array_equal(array(path, [2, 2], digest), reference)
        rejects(array, path, [1, 2], digest)
        rejects(array, path, [2, 2], "0" * 64)
    print("passed: independent metrics, evidence rejection, interval union and BF16 RNE")


if __name__ == "__main__":
    main()
