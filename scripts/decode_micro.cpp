// Device-only workload shape control. Synthetic token IDs, no sampling or speech.
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 16384;
    cp.n_seq_max = 4;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.kv_unified = false;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    auto batch = llama_batch_init(1024, 0, 1);
    const bool perf = std::getenv("GGML_VK_PERF_LOGGER") != nullptr;
    using clock = std::chrono::steady_clock;
    for (int round = 0; round < 2; ++round) {
        for (int q = 0; q < 8; ++q) {
            const int shape = round ? 7-q : q;
            const int prefix = shape < 4 ? 80 : 210;
            const int b = shape % 4 + 1;
            llama_memory_clear(llama_get_memory(ctx), true);
            for (int step = -1; step < (perf ? 8 : 36); ++step) {
                const int n = step == -1 ? prefix : 1;
                batch.n_tokens = n*b;
                for (int j = 0; j < n*b; ++j) {
                    const int pos = step == -1 ? j % n : prefix + step;
                    batch.token[j] = 100 + pos + j/n;
                    batch.pos[j] = pos;
                    batch.n_seq_id[j] = 1;
                    batch.seq_id[j][0] = j/n;
                    batch.logits[j] = (j % n == n-1);
                }
                if (perf) std::fprintf(stderr, "PROBE %d %d %d %d\n", round, prefix, b, step);
                auto begin = clock::now();
                if (llama_decode(ctx, batch) != 0) return 5;
                llama_synchronize(ctx);
                auto end = clock::now();
                if (perf) std::fprintf(stderr, "END_PROBE\n");
                if (step >= 4) std::printf("%d %d %d %d %.6f\n", round, prefix, b, step,
                    std::chrono::duration<double, std::milli>(end-begin).count());
            }
        }
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
