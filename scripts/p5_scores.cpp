// Record pre-sampling top-two logits on a synthetic waveform only.
// This library is loaded only into the isolated single-slot diagnostic process.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <dlfcn.h>

extern "C" float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    static auto get = reinterpret_cast<decltype(&llama_get_logits_ith)>(
        dlsym(RTLD_NEXT, "llama_get_logits_ith"));
    if (!get) std::abort();
    float * values = get(ctx, i);
    const char * path = std::getenv("P5_SYNTHETIC_SCORES");
    if (!values || !path) return values;
    int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    int a = 0, b = 1;
    if (values[a] < values[b]) { a = 1; b = 0; }
    int finite = 0;
    for (int k = 0; k < n; k++) {
        finite += std::isfinite(values[k]);
        if (k < 2) continue;
        if (values[k] > values[a]) { b = a; a = k; }
        else if (values[k] > values[b]) b = k;
    }
    FILE * out = std::fopen(path, "a");
    if (!out) std::abort();
    std::fprintf(out, "%d %.9g %d %.9g %d\n", a, values[a], b, values[b], n-finite);
    std::fclose(out);
    return values;
}

// Diagnostic control for a single sequence, used only with a synthetic WAV.
// Compare logical removal against zeroing the entire one-slot KV allocation.
extern "C" bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq,
                                    llama_pos begin, llama_pos end) {
    static auto remove_seq = reinterpret_cast<decltype(&llama_memory_seq_rm)>(
        dlsym(RTLD_NEXT, "llama_memory_seq_rm"));
    if (!remove_seq) std::abort();
    bool ok = remove_seq(mem, seq, begin, end);
    if (ok && seq == 0 && begin == 0 && end < 0 &&
        std::getenv("P5_SYNTHETIC_SCORES") && std::getenv("P5_ZERO_SINGLE_SLOT_KV")) {
        llama_memory_clear(mem, true);
        std::fprintf(stderr, "[p5] cleared single-slot KV data\n");
    }
    return ok;
}
