"""Offline checks for the isolated timing build and ASR/FA interval attribution."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_fa_stagger import FA, MTMD, PIPE, SOURCE, transform
from run_fa_stagger import timeline


class StaggerChecks(unittest.TestCase):
    def test_source_anchors(self):
        for source, marker in [(SOURCE, 'stagger::first('), (MTMD, "stagger::event('N'"),
                               (FA, 'encoder_start_ns = stagger::now()'), (PIPE, 'trigger.recv(')]:
            rendered = transform(source)
            self.assertEqual(rendered.count(marker), 1)
            if source == PIPE:
                compile(rendered, str(source), 'exec')

    def replay(self, policy='0', early=False, duplicate=False):
        # Two ASR requests have overlapping prompts but serialized NPU calls.
        # FA intervals [3,8) and [9,13) intersect both prompts and generation.
        unit = 1_000_000
        events = [('P', 'a', 1, 0), ('A', 'a', 2, 0), ('N', '-', 2, 4),
                  ('P', 'b', 4, 0), ('A', 'b', 5, 0), ('N', '-', 5, 6),
                  ('A', 'a', 7, 0), ('N', '-', 7, 9), ('F', 'a', 10, 0),
                  ('F', 'b', 12, 0)]
        if duplicate:
            events.append(events[-1])
        rows, calls = [], []
        for key, start, first, npu, s, e in [('a', 1, 10, 4, 3, 8), ('b', 4, 12, 1, 9, 13)]:
            if policy == 'first':
                s, e = (11, 14) if key == 'a' else (15, 18)
            times = dict(stagger_key=key, asr_submit_ns=0, asr_start_ns=start*unit,
                         asr_end_ns=(first+12)*unit, fa_enc_acquired_ns=s*unit,
                         encoder_start_ns=s*unit, fa_enc_release_ns=e*unit, fa_enc_done_ns=e*unit,
                         fa_enc_submit_ns=0 if early else s*unit)
            p = dict(prompt_ms=first-start, text_prefill_wall_ms=first-start-npu, predicted_ms=10)
            calls.append(dict(request_id=key, is_warmup=False, windows=[0]*(2 if key=='a' else 1),
                              response=dict(phase_ts_ns=times, asr_profile=p,
                                            timing=dict(fa_encode_only_ms=e-s))))
            rows.append(dict(request_id=key, times={}))
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'events.txt').write_text(''.join(f'{k} {x} {a*unit} {b*unit}\n'
                                                for k, x, a, b in events))
            (d/'requests.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in reversed(calls)))
            timeline(d, policy, rows)
        return [r['times'] for r in rows]

    def test_excludes_both_npu_windows(self):
        a, b = self.replay()
        self.assertEqual((a['prefill_own_ms'], a['prefill_any_ms']), (3, 4))
        self.assertEqual((a['decode_own_ms'], a['decode_any_ms']), (0, 3))
        self.assertEqual((b['prefill_own_ms'], b['prefill_any_ms']), (3, 6))
        self.assertEqual(b['decode_own_ms'], 1)

    def test_first_token_does_not_exclude_other_requests(self):
        a, b = self.replay('first')
        self.assertEqual((a['prefill_own_ms'], b['prefill_own_ms']), (0, 0))
        self.assertEqual(b['prefill_any_ms'], 1)
        self.assertEqual(a['decode_any_ms'], 6)

    def test_bad_events_rejected(self):
        with self.assertRaises(AssertionError):
            self.replay('first', early=True)
        with self.assertRaises(AssertionError):
            self.replay('3', early=True)
        with self.assertRaises(AssertionError):
            self.replay(duplicate=True)


if __name__ == '__main__':
    unittest.main()
