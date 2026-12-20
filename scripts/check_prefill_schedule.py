"""No audio or model needed. Exercise the actual scheduler helpers and offline checks."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from build_prefill_schedule import HEADER, SOURCE, transform
from run_prefill_schedule import schedule, inspect_events


CPP = r'''
#include <cassert>
#include <atomic>
#include <memory>
#include <stdexcept>
struct llama_model {};
struct common_params_sampling {int value;};
using common_sampler_ptr = std::unique_ptr<int>;
static std::atomic<int> ran(0);
int * common_sampler_init(const llama_model *, common_params_sampling & p) {
    ++ran;
    if (p.value == -1) throw std::runtime_error("init");
    return new int(p.value);
}
#include "prefill_schedule.h"
int main() {
    asr_schedule::admission a;
    assert(!a.defer(0, 1, 0) && !a.defer(1, 1, 0));
    assert(!a.defer(2, 2, 0) && !a.defer(2, 0, 0));
    assert(a.defer(2, 1, 1000) && a.defer(2, 1, 2000) && a.defer(3, 1, 3000));
    assert(!a.defer(2, 1, 4000));
    a = {};
    assert(a.defer(2, 1, 100));
    assert(!a.defer(2, 1, 60100));
    a = {};
    assert(a.defer(2, 1, 10) && !a.defer(3, 2, 11));
    asr_schedule::preparation p, q;
    common_params_sampling params{19};
    p.start(nullptr, params);
    params.value = 7;
    q.start(nullptr, params);
    assert(*q.job.get() == 7 && *p.job.get() == 19);
    p.start(nullptr, {-1});
    try {p.job.get(); assert(false);} catch(const std::runtime_error &) {}
    q.start(nullptr, {1});
    q.clear();
    assert(!q.job.valid() && ran.load() == 4);
    q.start(nullptr, {99});
    assert(*q.job.get() == 99);
}
'''


class SchedulingTests(unittest.TestCase):
    events = [
        'policy combined',
        'J 1 0 7',
        'B 0 9 10',
        'S 1 1 11',
        'B 1 1 12',
        'S 1 2 13',
        'W 2 2 15',
        'J 2 0 4',
        'J 3 1 5',
        'B 0 6 20',
        'S 2 1 21',
        'B 1 7 24',
        'S 2 2 26',
        'S 3 1 27',
        'B 2 2 29',
        'S 3 2 30',
        'S 2 3 32',
    ]

    def test_native_helpers(self):
        with TemporaryDirectory() as d:
            binary = Path(d) / 'test'
            subprocess.run(
                ['c++', '-std=c++17', '-pthread', '-I', HEADER.parent, '-x', 'c++', '-', '-o', binary],
                input=CPP,
                text=True,
                check=True,
            )
            subprocess.run(
                [binary],
                env={k: v for k, v in os.environ.items() if not k.startswith('THESIS_')},
                check=True,
                timeout=10,
            )

    def test_balanced_order(self):
        specs = schedule([dict(sample_id=str(i)) for i in range(40)])
        self.assertEqual(len(specs), 18)
        self.assertEqual(len(set(s['block_id'] for s in specs)), 18)
        for left, right in zip(specs[:9], reversed(specs[9:])):
            for key in ('encoder', 'path_mode', 'concurrency', 'policy', 'slots', 'fa_lock_policy'):
                self.assertEqual(left[key], right[key])
            self.assertEqual(left['sample_ids'], right['sample_ids'][::-1])

    def test_source(self):
        self.assertIn('slot.preparation.job.get()', transform(SOURCE.read_text()))
        with self.assertRaises(ValueError):
            transform('incompatible')

    def test_timeline(self):
        t = inspect_events(self.events, 'combined', [(2, 3), (3, 11)], warm=1)
        self.assertEqual(t['width'], [1, 2])
        self.assertEqual(t['mixed'], 1)
        self.assertEqual(t['deferred'], [1, 0])
        self.assertEqual(t['join_ms'], [0.004, 0.005])

    def test_malformed(self):
        for lines in (
            self.events[:-1],
            self.events + ['W 2 2 33'] * 3,
            [line for line in self.events if not line.startswith('J 2 ')],
            self.events + ['B 1 1 45'],
            self.events + ['S 2 5 35'],
        ):
            with self.assertRaises(AssertionError):
                inspect_events(lines, 'combined', [(2, 3), (3, 11)], warm=1)


if __name__ == '__main__':
    unittest.main()
