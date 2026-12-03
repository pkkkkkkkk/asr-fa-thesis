#!/usr/bin/env python3
"""Plan A: parallelize mel spectrogram frame loop (algorithm unchanged).

- log_mel_spectrogram main loop: n_threads<=1 keeps original serial path;
  n_threads>1 splits frames across std::threads (same per-frame math,
  bit-for-bit identical output).
- forced_aligner.cpp: wire mel n_threads to aligner's n_threads_ (was hardcoded 4).

Run from the qwen3-asr-cpp source root:
    python3 apply_mel_parallel.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

def patch_file(relpath, replacements):
    path = os.path.join(ROOT, relpath)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        src = f.read()
    for old, new in replacements:
        n = src.count(old)
        if n < 1:
            print(f"[FAIL] {relpath}: pattern not found (count={n}):")
            print(f"  {old[:120]!r}")
            sys.exit(1)
        src = src.replace(old, new)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] patched {relpath} ({len(replacements)} replacements)")

# ---------------- mel_spectrogram.cpp ----------------
serial_loop = '''    for (int i = 0; i < compute_frames; i++) {
        const int offset = i * frame_step;

        std::vector<double> fft_in_d(frame_size, 0.0);
        for (int j = 0; j < frame_size; j++) {
            fft_in_d[j] = hann[j] * static_cast<double>(samples_padded[offset + j]);
        }

        std::vector<double> power(n_fft);
        for (int k = 0; k < n_fft; k++) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < frame_size; n++) {
                double angle = 2.0 * M_PI * k * n / frame_size;
                re += fft_in_d[n] * cos(angle);
                im -= fft_in_d[n] * sin(angle);
            }
            power[k] = re * re + im * im;
        }

        for (int j = 0; j < mel.n_mel; j++) {
            double sum = 0.0;
            for (int k = 0; k < n_fft; k++) {
                sum += power[k] * static_cast<double>(filters.data[j * n_fft + k]);
            }
            temp_data[j * compute_frames + i] = log10(std::max(sum, 1e-10));
        }
    }
'''

new_loop = '''    // Parallel frame processing (n_threads > 1): frames are independent, so
    // each thread handles frames i = ith, ith + n_threads, ... with the exact
    // same per-frame math as the serial path (bit-for-bit identical output).
    if (n_threads <= 1) {
''' + serial_loop + '''    } else {
        const int n_t = std::min(n_threads, compute_frames);
        std::vector<std::thread> threads;
        threads.reserve(n_t);
        for (int th = 0; th < n_t; ++th) {
            threads.emplace_back([&, th]() {
                for (int i = th; i < compute_frames; i += n_t) {
                    const int offset = i * frame_step;

                    std::vector<double> fft_in_d(frame_size, 0.0);
                    for (int j = 0; j < frame_size; j++) {
                        fft_in_d[j] = hann[j] * static_cast<double>(samples_padded[offset + j]);
                    }

                    std::vector<double> power(n_fft);
                    for (int k = 0; k < n_fft; k++) {
                        double re = 0.0, im = 0.0;
                        for (int n = 0; n < frame_size; n++) {
                            double angle = 2.0 * M_PI * k * n / frame_size;
                            re += fft_in_d[n] * cos(angle);
                            im -= fft_in_d[n] * sin(angle);
                        }
                        power[k] = re * re + im * im;
                    }

                    for (int j = 0; j < mel.n_mel; j++) {
                        double sum = 0.0;
                        for (int k = 0; k < n_fft; k++) {
                            sum += power[k] * static_cast<double>(filters.data[j * n_fft + k]);
                        }
                        temp_data[j * compute_frames + i] = log10(std::max(sum, 1e-10));
                    }
                }
            });
        }
        for (auto & th : threads) {
            th.join();
        }
    }
'''

patch_file("src/mel_spectrogram.cpp", [
    (serial_loop, new_loop),
])

# ---------------- forced_aligner.cpp: wire mel threads ----------------
patch_file("src/forced_aligner.cpp", [
    (
        "    if (!log_mel_spectrogram(samples, n_samples, mel_filters, mel, 4)) {\n",
        "    if (!log_mel_spectrogram(samples, n_samples, mel_filters, mel, n_threads_)) {\n",
    ),
])

print("\nPlan A (mel parallelization) applied successfully.")
