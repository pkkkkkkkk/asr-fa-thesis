// mel_test.cpp — verify mel spectrogram outputs.
// Modes:
//   mel_test <wav>                 : serial(1) vs parallel(12) vs parallel(24) equivalence
//   mel_test <wav> --save <npy>    : compute mel (12 threads), save to npy
//   mel_test <wav> --load <npy>    : compute mel (12 threads), compare with saved npy
// Build (in qwen3-asr-cpp src dir):
//   g++ -O2 -std=c++17 -pthread -I. -o mel_test mel_test.cpp mel_spectrogram.cpp
#include "mel_spectrogram.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: mel_test <audio.wav> [--save <npy> | --load <npy>]\n");
        return 1;
    }
    std::vector<float> samples;
    int sr = 0;
    if (!load_wav(argv[1], samples, sr)) {
        fprintf(stderr, "load_wav failed: %s\n", argv[1]);
        return 1;
    }
    MelFilters filters;
    generate_mel_filters(filters);

    if (argc == 4 && strcmp(argv[2], "--save") == 0) {
        MelSpectrogram mel;
        if (!log_mel_spectrogram(samples.data(), (int) samples.size(), filters, mel, 12)) return 1;
        if (!save_mel_npy(argv[3], mel)) { fprintf(stderr, "save failed\n"); return 1; }
        printf("saved %d frames to %s\n", mel.n_len, argv[3]);
        return 0;
    }
    if (argc == 4 && strcmp(argv[2], "--load") == 0) {
        MelSpectrogram mel, ref;
        if (!log_mel_spectrogram(samples.data(), (int) samples.size(), filters, mel, 12)) return 1;
        if (!load_mel_npy(argv[3], ref)) { fprintf(stderr, "load failed: %s\n", argv[3]); return 1; }
        float d = compare_mel(mel, ref);
        printf("frames=%d maxdiff(vs ref) = %.9g\n", mel.n_len, d);
        printf("%s\n", d < 1e-3f ? "PASS: within tolerance" : "FAIL: exceeds tolerance");
        return d < 1e-3f ? 0 : 1;
    }

    // default: serial vs parallel equivalence
    MelSpectrogram mel_s, mel_p, mel_b;
    if (!log_mel_spectrogram(samples.data(), (int) samples.size(), filters, mel_s, 1)) return 1;
    if (!log_mel_spectrogram(samples.data(), (int) samples.size(), filters, mel_p, 12)) return 1;
    if (!log_mel_spectrogram(samples.data(), (int) samples.size(), filters, mel_b, 24)) return 1;
    float d12 = compare_mel(mel_s, mel_p);
    float d24 = compare_mel(mel_s, mel_b);
    printf("samples=%zu frames=%d\n", samples.size(), mel_s.n_len);
    printf("maxdiff(serial vs 12-thread) = %.9g\n", d12);
    printf("maxdiff(serial vs 24-thread) = %.9g\n", d24);
    int ok = (d12 == 0.0f) && (d24 == 0.0f);
    printf("%s\n", ok ? "PASS: bit-identical" : "FAIL: outputs differ");
    return ok ? 0 : 1;
}
