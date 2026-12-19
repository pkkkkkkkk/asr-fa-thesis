"""No-model regression tests for decode-probe time accounting."""
import unittest

from audit_decode_probe import decode_stats, parse_events
from build_decode_probe import SOURCE, instrument


class ProbeTests(unittest.TestCase):
    # First two samples warm up. Two interleaved tasks follow. Task 3 samples
    # its first token in the same batch as task 2's second token.
    trace = """I 0 2 1 0 0
D 2 4 0 2 1
Y 4 6 0 2 0
S 6 7 1 1 1
I 10 12 2 1 0
D 12 18 0 6 1
Y 18 19 0 6 0
S 19 20 2 1 5
I 21 26 3 2 0
A 26 36 3 2 0
D 36 45 1 7 1
Y 45 48 1 7 0
S 48 50 2 2 0
S 51 52 3 1 6
D 54 59 2 2 0
Y 59 65 2 2 0
S 65 67 3 2 1
S 68 70 2 3 0""".splitlines()
    expected = [(2, 15), (3, 50)]

    def test_mixed_and_shared_steps(self):
        data = decode_stats([parse_events(self.trace, self.expected, 1)])
        self.assertEqual(data['width_histogram'], {1: 1, 2: 1})
        self.assertEqual(data['generation_rows'], 3)
        self.assertEqual(data['mixed_steps'], 1)
        self.assertAlmostEqual(data['mean_generation_ms'], .0325)
        self.assertAlmostEqual(data['mean_inclusive_ms']['pure_sync'], .006)
        self.assertAlmostEqual(data['mean_inclusive_ms']['media_chunk'], .005)
        self.assertAlmostEqual(sum(data['inclusive_pct'].values()), 100)
        gaps = data['consecutive_sample_gaps_ms']
        self.assertEqual(gaps['generation_only']['n'], 2)
        self.assertEqual(gaps['with_other_prompt_or_init']['n'], 1)

    def test_wrong_http_duration(self):
        with self.assertRaises(AssertionError):
            parse_events(self.trace, [(2, 16), (3, 50)], 1)

    def test_bad_index(self):
        with self.assertRaises(AssertionError):
            parse_events(self.trace[:-1]+['S 68 70 2 3 1'], self.expected, 1)

    def test_missing_sync(self):
        with self.assertRaises(AssertionError):
            parse_events([x for x in self.trace if not x.startswith('Y 59')], self.expected, 1)

    def test_overlapping_events(self):
        with self.assertRaises(AssertionError):
            parse_events(self.trace[:-1]+['S 66 70 2 3 0'], self.expected, 1)

    def test_source_anchors(self):
        output = instrument(SOURCE.read_text())
        for tag in 'IADYS':
            self.assertEqual(output.count(f"trace_event('{tag}'"), 1)


if __name__ == '__main__':
    unittest.main()
