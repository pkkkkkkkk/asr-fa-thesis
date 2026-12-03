#!/usr/bin/env python3
"""Plan B: replace naive O(N^2) DFT with Cooley-Tukey FFT in mel frame loop.

Builds on Plan A (parallel frame loop). The per-frame DFT:
    for k { for n { cos/sin(2*pi*k*n/N) ... } }     (live trig calls, double)
becomes a call to the existing fft() (Cooley-Tukey, precomputed twiddles,
float). Output power spectrum is then fed into the same mel filterbank, so
only the DFT stage changes. Serial (n_threads<=1) and parallel paths both
switch to fft() — numerical output may differ slightly (float vs double),
verified via compare_mel against the backup of the original implementation.

Run from the qwen3-asr-cpp source root:
    python3 apply_mel_fft.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

def patch_file(relpath, replacements, expect_all_occurrences=False):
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
        if n > 1:
            print(f"  [note] replaced {n} occurrences in {relpath}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] patched {relpath} ({len(replacements)} replacements)")

# ---------------- mel_spectrogram.cpp ----------------
# The per-frame DFT block appears in BOTH the serial and parallel branches.
# Replace all occurrences with the Cooley-Tukey FFT version.
old_dft = '''        std::vector<double> fft_in_d(frame_size, 0.0);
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
'''

new_fft = '''        // Cooley-Tukey FFT (precomputed twiddles, float) — see fft() above
        std::vector<float> fft_in_f(frame_size * 2, 0.0f);
        std::vector<float> fft_out_f(frame_size * 2 * 2 * 2, 0.0f);
        for (int j = 0; j < frame_size; j++) {
            fft_in_f[j] = static_cast<float>(hann[j] * samples_padded[offset + j]);
        }
        fft(fft_in_f.data(), frame_size, fft_out_f.data());

        std::vector<double> power(n_fft);
        for (int k = 0; k < n_fft; k++) {
            const double re = fft_out_f[2 * k + 0];
            const double im = fft_out_f[2 * k + 1];
            power[k] = re * re + im * im;
        }
'''

patch_file("src/mel_spectrogram.cpp", [
    (old_dft, new_fft),
])

print("\nPlan B (Cooley-Tukey FFT) applied successfully.")
print("NOTE: both serial and parallel branches now use fft(); verify with mel_test against backup.")
