// Standalone, pinned-version consumer of mtmd's internal clip.h API.
// Uses only synthetic Mel and the audio tower; no text model/server/FA is loaded.
#include "clip.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/prctl.h>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr size_t MEL_BINS = 128, FRAMES = 800, TOKENS = 104, WIDTH = 2048;

struct Options {
    std::string model;
    fs::path output;
    int threads = 2, repeats = 3, warmups = 1;
    uint32_t seed = 20261204;
    bool generate_only = false;
};

static int integer(const std::string & value, int low, int high) {
    size_t used = 0;
    long result = std::stol(value, &used);
    if (used != value.size() || result < low || result > high) throw std::runtime_error("integer argument out of range");
    return static_cast<int>(result);
}

static Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "ASR single-window CPU reference\n"
                "  --model MMProj.gguf --output DIRECTORY [--threads 1|2]\n"
                "  [--frames 800] [--repeats 2..5] [--warmups 0..2] [--seed UINT32]\n"
                "  --generate-only --output DIRECTORY  (synthetic inputs only; no model load)\n";
            std::exit(0);
        }
        if (key == "--generate-only") { o.generate_only = true; continue; }
        if (++i >= argc) throw std::runtime_error("missing option value");
        std::string value = argv[i];
        if (key == "--model") o.model = value;
        else if (key == "--output") o.output = value;
        else if (key == "--threads") o.threads = integer(value, 1, 2);
        else if (key == "--frames") (void)integer(value, 800, 800);
        else if (key == "--repeats") o.repeats = integer(value, 2, 5);
        else if (key == "--warmups") o.warmups = integer(value, 0, 2);
        else if (key == "--seed") {
            size_t used = 0;
            auto seed = std::stoull(value, &used);
            if (used != value.size() || seed == 0 || seed > UINT32_MAX) throw std::runtime_error("seed must be a nonzero uint32");
            o.seed = static_cast<uint32_t>(seed);
        } else throw std::runtime_error("unknown option: " + key);
    }
    if (o.output.empty()) throw std::runtime_error("--output is required");
    if (!o.generate_only && (o.model.empty() || !fs::is_regular_file(o.model))) throw std::runtime_error("--model must name an existing mmproj");
    return o;
}

static std::vector<float> synthetic(bool random, uint32_t seed) {
    std::vector<float> data(MEL_BINS * FRAMES, 0.0f);
    if (random) for (float & value : data) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        int32_t signed24 = static_cast<int32_t>(seed >> 8) - 8388608;
        value = static_cast<float>(signed24) * (1.0f / 67108864.0f);
    }
    return data;
}

static void binary(const fs::path & path, const std::vector<float> & values) {
    if (fs::exists(path)) throw std::runtime_error("refusing to overwrite an array");
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!stream) throw std::runtime_error("array write failed");
}

static json statistics(const std::vector<float> & values) {
    size_t bad = 0;
    double sum = 0, squares = 0;
    float low = std::numeric_limits<float>::infinity(), high = -low;
    for (float value : values) {
        if (!std::isfinite(value)) { ++bad; continue; }
        low = std::min(low, value); high = std::max(high, value);
        sum += value; squares += static_cast<double>(value) * value;
    }
    return {{"elements", values.size()}, {"nonfinite", bad}, {"min", low}, {"max", high},
            {"mean", sum / values.size()}, {"rms", std::sqrt(squares / values.size())}};
}

static json difference(const std::vector<float> & a, const std::vector<float> & b) {
    double max_abs = 0, sum_abs = 0, diff_square = 0, ref_square = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - b[i];
        max_abs = std::max(max_abs, std::abs(d)); sum_abs += std::abs(d);
        diff_square += d * d; ref_square += static_cast<double>(b[i]) * b[i];
    }
    return {{"bitwise_equal", std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0},
            {"max_abs", max_abs}, {"mean_abs", sum_abs / a.size()},
            {"relative_l2", std::sqrt(diff_square / std::max(ref_square, 1e-300))}};
}

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Context {
    clip_init_result value{nullptr, nullptr};
    ~Context() { if (value.ctx_a) clip_free(value.ctx_a); if (value.ctx_v) clip_free(value.ctx_v); }
};

static json placement(clip_ctx * ctx) {
    json devices = json::array();
    for (const auto & entry : clip_get_mem_usage(ctx)) {
        auto type = ggml_backend_dev_type(entry.first);
        devices.push_back({{"name", ggml_backend_dev_name(entry.first)}, {"type", static_cast<int>(type)},
                           {"model_and_compute_bytes", entry.second}, {"is_cpu", type == GGML_BACKEND_DEVICE_TYPE_CPU}});
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU && entry.second > 0) throw std::runtime_error("unexpected non-CPU allocation");
    }
    if (devices.empty()) throw std::runtime_error("missing device allocation evidence");
    return devices;
}

int main(int argc, char ** argv) {
    json report{{"status", "failed"}, {"scope", "synthetic single-window audio encoder only"},
                {"loads_text_model", false}, {"loads_fa", false}, {"starts_server", false}};
    fs::path output;
    std::string stage = "arguments";
    int code = 1;
    try {
        Options o = parse(argc, argv);
        output = o.output;
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        uint16_t endian = 1;
        if (*reinterpret_cast<unsigned char *>(&endian) != 1) throw std::runtime_error("little-endian host required");
        if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0) throw std::runtime_error("cannot disable dumps for this process");
        fs::create_directories(output);
        if (fs::exists(output / "native.json")) throw std::runtime_error("output directory already contains a result");
        report["input_shape"] = {1, MEL_BINS, FRAMES};
        report["output_shape_expected"] = {TOKENS, WIDTH};
        report["dtype"] = "float32"; report["endianness"] = "little";
        report["input_layout"] = "C [1,mel_bin,frame]; offset=bin*800+frame";
        report["generator"] = "xorshift32; signed24=(state>>8)-2^23; value=signed24*2^-26";
        report["seed"] = o.seed; report["threads"] = o.threads;
        report["warmups_per_case"] = o.warmups; report["measured_repeats_per_case"] = o.repeats;
        report["generate_only"] = o.generate_only;
        report["cases"] = json::array();
        std::vector<std::vector<float>> inputs{synthetic(false, o.seed), synthetic(true, o.seed)};
        const std::vector<std::string> names{"zero", "random"};
        for (size_t i = 0; i < names.size(); ++i) {
            binary(output / (names[i] + ".input.f32"), inputs[i]);
            report["cases"].push_back({{"name", names[i]}, {"input_file", names[i] + ".input.f32"},
                                        {"input_stats", statistics(inputs[i])}});
        }
        if (!o.generate_only) {
            stage = "load_audio_model";
            ggml_backend_load_all();
            clip_context_params params{false, CLIP_FLASH_ATTN_TYPE_AUTO, -1, -1, false, nullptr, nullptr, false};
            Context model;
            auto started = Clock::now();
            model.value = clip_init(o.model.c_str(), params);
            report["model_load_s"] = seconds(started);
            if (!model.value.ctx_a || model.value.ctx_v) throw std::runtime_error("expected an audio-only mmproj context");
            report["model"] = o.model;
            report["use_gpu"] = false;
            report["flash_attention_request"] = "auto (same engine default)";
            report["placement_before_forward"] = placement(model.value.ctx_a);
            bool stable = true;
            for (size_t c = 0; c < names.size(); ++c) {
                auto & item = report["cases"][c];
                stage = names[c] + "_prepare_batch";
                std::unique_ptr<clip_image_f32_batch, decltype(&clip_image_f32_batch_free)> batch(
                    clip_image_f32_batch_init(), clip_image_f32_batch_free);
                clip_image_f32_batch_add_mel(batch.get(), MEL_BINS, FRAMES, inputs[c].data());
                auto * image = clip_image_f32_get_img(batch.get(), 0);
                int tokens = clip_n_output_tokens(model.value.ctx_a, image);
                int width = clip_n_mmproj_embd(model.value.ctx_a);
                if (tokens != TOKENS || width != WIDTH) throw std::runtime_error("unexpected encoder output shape");
                item["output_shape"] = {tokens, width};
                std::vector<float> values(static_cast<size_t>(tokens) * width), reference;
                item["warmup_s"] = json::array(); item["runs"] = json::array();
                for (int iteration = 0; iteration < o.warmups + o.repeats; ++iteration) {
                    stage = names[c] + (iteration < o.warmups ? "_warmup" : "_forward");
                    started = Clock::now();
                    if (!clip_image_batch_encode(model.value.ctx_a, o.threads, batch.get(), values.data()))
                        throw std::runtime_error("audio encoder forward failed");
                    double elapsed = seconds(started);
                    auto stats = statistics(values);
                    if (stats["nonfinite"].get<size_t>() != 0) throw std::runtime_error("nonfinite encoder output");
                    if (iteration < o.warmups) { item["warmup_s"].push_back(elapsed); continue; }
                    if (reference.empty()) {
                        reference = values;
                        binary(output / (names[c] + ".output.f32"), reference);
                        item["output_file"] = names[c] + ".output.f32";
                        item["output_stats"] = stats;
                    }
                    auto diff = difference(values, reference);
                    stable = stable && diff["bitwise_equal"].get<bool>();
                    item["runs"].push_back({{"iteration", iteration - o.warmups + 1},
                        {"forward_wall_s", elapsed}, {"vs_first_measured", diff}});
                }
            }
            report["placement_after_forward"] = placement(model.value.ctx_a);
            report["repeat_bitwise_stable"] = stable;
            report["status"] = stable ? "passed" : "unstable";
            code = stable ? 0 : 2;
        } else { report["status"] = "generated"; code = 0; }
    } catch (const std::exception & error) {
        report["error_stage"] = stage; report["error"] = error.what();
    }
    if (!output.empty() && fs::exists(output) && !fs::exists(output / "native.json")) {
        std::ofstream stream(output / "native.json");
        stream << report.dump(2) << '\n';
        if (!stream) { std::cerr << "result write failed\n"; return 1; }
    }
    std::cout << report.dump(2) << '\n';
    return code;
}
