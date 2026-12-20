// ASR-only helpers for the thesis build. No backend or slot state is shared
// with the worker: it sees the immutable model and a private parameter copy.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <future>
#include <string>

namespace asr_schedule {
struct policy {
    bool overlap = false;
    bool coalesce = false;
    bool drain = false;
    FILE * trace = nullptr;

    policy() {
        const auto * env = std::getenv("THESIS_ASR_SCHEDULE");
        const std::string mode = env ? env : "continuous";
        overlap = mode == "overlap" || mode == "combined";
        coalesce = mode == "bounded" || mode == "combined";
        drain = mode == "drain";
        if (!overlap && !coalesce && !drain && mode != "continuous") {
            throw std::invalid_argument("unknown THESIS_ASR_SCHEDULE");
        }
        if (const auto * path = std::getenv("THESIS_SCHEDULE_TRACE")) {
            trace = std::fopen(path, "wx");
            if (!trace) throw std::runtime_error("cannot create ASR schedule trace");
            std::fprintf(trace, "policy %s\n", mode.c_str());
        }
    }
    ~policy() { if (trace) std::fclose(trace); }
    void event(char type, int a, int b, int64_t us) const {
        if (trace) std::fprintf(trace, "%c %d %d %lld\n", type, a, b, (long long) us);
    }
};

static const policy & get() {
    static const policy p;
    return p;
}

// Defer only a lone arrival. Recheck at every step. Never pause a prompt
// already in progress or leave the scheduler without a runnable batch.
struct admission {
    int steps = 0;
    int64_t first = 0;
    bool defer(int generating, int pending, int64_t now) {
        if (generating < 2 || pending != 1 || steps >= 3) return false;
        if (!steps) first = now;
        if (now - first >= 60000) return false;
        ++steps;
        return true;
    }
};

struct preparation {
    std::future<common_sampler_ptr> job;
    void start(const llama_model * model, common_params_sampling params) {
        job = std::async(std::launch::async, [model, params = std::move(params)]() mutable {
            return common_sampler_ptr(common_sampler_init(model, params));
        });
    }
    void clear() {
        // Dropping the last async future waits before model teardown or reuse.
        job = {};
    }
};
} // namespace asr_schedule
