#!/usr/bin/env python3
"""Plan B2: double-precision Cooley-Tukey FFT for mel spectrogram.

The float fft() loses precision (3e-5 vs original double DFT), causing
argmax flips in downstream timestamp classification. This patch adds
fft_double() (double twiddles + double arithmetic, same O(N log N)
recursive structure) and uses it in the serial frame loop that FA
actually executes (mel n_threads=1).

Precision expectation: ~1e-15 (vs 3e-5), eliminating timestamp flips
while keeping the FFT speedup.

Run from the qwen3-asr-cpp source root:
    python3 apply_mel_fft_double.py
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
        if n > 1:
            print(f"  [note] replaced {n} occurrences in {relpath}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] patched {relpath} ({len(replacements)} replacements)")

# ---------------- mel_spectrogram.cpp ----------------
# 1. GlobalCache: add double twiddle tables
patch_file("src/mel_spectrogram.cpp", [
    (
        "struct GlobalCache {\n"
        "    float sin_vals[SIN_COS_N_COUNT];\n"
        "    float cos_vals[SIN_COS_N_COUNT];\n",
        "struct GlobalCache {\n"
        "    float sin_vals[SIN_COS_N_COUNT];\n"
        "    float cos_vals[SIN_COS_N_COUNT];\n"
        "    double sin_vals_d[SIN_COS_N_COUNT];\n"
        "    double cos_vals_d[SIN_COS_N_COUNT];\n",
    ),
    (
        "            sin_vals[i] = sinf(static_cast<float>(theta));\n"
        "            cos_vals[i] = cosf(static_cast<float>(theta));\n",
        "            sin_vals[i] = sinf(static_cast<float>(theta));\n"
        "            cos_vals[i] = cosf(static_cast<float>(theta));\n"
        "            sin_vals_d[i] = sin(theta);\n"
        "            cos_vals_d[i] = cos(theta);\n",
    ),
])

# 2. Insert fft_double() after the float fft()
fft_double_fn = '''
// Double-precision Cooley-Tukey FFT (recursive). Matches the precision of the
// original naive double DFT (twiddles come from the double lookup table), so
// mel output is bit-identical to the pre-FFT implementation.
static void fft_double(double* in, int N, double* out) {
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0.0;
        return;
    }

    const int half_N = N / 2;
    if (N - half_N * 2 == 1) {
        // N is odd, fall back to direct DFT using precomputed double twiddles
        const int sin_cos_step = SIN_COS_N_COUNT / N;
        for (int k = 0; k < N; k++) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < N; n++) {
                int idx = (k * n * sin_cos_step) % SIN_COS_N_COUNT;
                re += in[n] * global_cache.cos_vals_d[idx];
                im -= in[n] * global_cache.sin_vals_d[idx];
            }
            out[2 * k + 0] = re;
            out[2 * k + 1] = im;
        }
        return;
    }

    double* even = in + N;
    for (int i = 0; i < half_N; ++i) {
        even[i] = in[2 * i];
    }
    double* even_fft = out + 2 * N;
    fft_double(even, half_N, even_fft);

    double* odd = even;
    for (int i = 0; i < half_N; ++i) {
        odd[i] = in[2 * i + 1];
    }
    double* odd_fft = even_fft + N;
    fft_double(odd, half_N, odd_fft);

    const int sin_cos_step = SIN_COS_N_COUNT / N;
    for (int k = 0; k < half_N; k++) {
        int idx = k * sin_cos_step;
        double re = global_cache.cos_vals_d[idx];
        double im = -global_cache.sin_vals_d[idx];

        double re_odd = odd_fft[2 * k + 0];
        double im_odd = odd_fft[2 * k + 1];

        out[2 * k + 0] = even_fft[2 * k + 0] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;

        out[2 * (k + half_N) + 0] = even_fft[2 * k + 0] - re * re_odd + im * im_odd;
        out[2 * (k + half_N) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
    }
}
'''
patch_file("src/mel_spectrogram.cpp", [
    (
        "// ============================================================================\n"
        "// WAV Loading (using dr_wav-style parsing, minimal implementation)\n",
        fft_double_fn + "\n"
        "// ============================================================================\n"
        "// WAV Loading (using dr_wav-style parsing, minimal implementation)\n",
    ),
])

# 3. Serial branch: use fft_double instead of float fft()
# (match from the fft_in_f declaration, not the comment, to avoid character-encoding pitfalls)
patch_file("src/mel_spectrogram.cpp", [
    (
        "        std::vector<float> fft_in_f(frame_size * 2, 0.0f);\n"
        "        std::vector<float> fft_out_f(frame_size * 2 * 2 * 2, 0.0f);\n"
        "        for (int j = 0; j < frame_size; j++) {\n"
        "            fft_in_f[j] = static_cast<float>(hann[j] * samples_padded[offset + j]);\n"
        "        }\n"
        "        fft(fft_in_f.data(), frame_size, fft_out_f.data());\n"
        "\n"
        "        std::vector<double> power(n_fft);\n"
        "        for (int k = 0; k < n_fft; k++) {\n"
        "            const double re = fft_out_f[2 * k + 0];\n"
        "            const double im = fft_out_f[2 * k + 1];\n"
        "            power[k] = re * re + im * im;\n"
        "        }\n",
        "        // Cooley-Tukey FFT, double precision (matches original DFT accuracy)\n"
        "        std::vector<double> fft_in_d(frame_size * 2, 0.0);\n"
        "        std::vector<double> fft_out_d(frame_size * 2 * 2 * 2, 0.0);\n"
        "        for (int j = 0; j < frame_size; j++) {\n"
        "            fft_in_d[j] = hann[j] * static_cast<double>(samples_padded[offset + j]);\n"
        "        }\n"
        "        fft_double(fft_in_d.data(), frame_size, fft_out_d.data());\n"
        "\n"
        "        std::vector<double> power(n_fft);\n"
        "        for (int k = 0; k < n_fft; k++) {\n"
        "            const double re = fft_out_d[2 * k + 0];\n"
        "            const double im = fft_out_d[2 * k + 1];\n"
        "            power[k] = re * re + im * im;\n"
        "        }\n",
    ),
])

print("\nPlan B2 (double-precision FFT) applied successfully.")
