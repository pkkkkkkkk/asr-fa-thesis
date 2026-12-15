// Two-stage Qwen3-ForcedAligner worker for phase2_pipeline.py.
// The prompt is <audio_start> features <audio_end> (word <timestamp> <timestamp>)*.
#include "llama-cpp.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;
using tokens = std::vector<llama_token>;
static constexpr int classes = 5000;
static constexpr int batch_size = 128;

static double ms(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}

static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

// Same longest non-decreasing subsequence and first-tie policy as
// ForcedAligner::fix_timestamp_classes in the project's qwen3-asr-cpp baseline.
static void repair(std::vector<int> & values) {
    const int n = int(values.size());
    std::vector<int> length(n, 1), parent(n, -1);
    int best = 0;
    for (int i = 1; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            if (values[j] <= values[i] && length[j] + 1 > length[i]) {
                length[i] = length[j] + 1;
                parent[i] = j;
            }
        }
        if (length[i] > length[best]) best = i;
    }
    std::fill(values.begin() + best + 1, values.end(), values[best]);
    for (int right = best; right >= 0; right = parent[right]) {
        const int left = parent[right];
        for (int i = left + 1; i < right; ++i) {
            if (left < 0) {
                values[i] = values[right];
            } else if (right - left <= 3) {
                values[i] = i - left <= right - i ? values[left] : values[right];
            } else {
                const float step = float(values[right] - values[left]) / (right - left);
                values[i] = int(values[left] + step * (i - left));
            }
        }
    }
}

struct session {
    mtmd::input_chunks_ptr prompt{mtmd_input_chunks_init()};
    std::vector<std::vector<float>> features;
    size_t frames = 0;
    double duration = 0;
    double mel_ms = 0;
    double encode_ms = 0;
};

struct aligner {
    llama_model_ptr model;
    llama_context_ptr ctx;
    mtmd::context_ptr audio;
    const llama_vocab * vocab;
    llama_token timestamp;
    int offset;

    aligner(const char * path, const char * projector, int threads, const std::string & mode) {
        check(mode == "both" || mode == "cpu" || mode == "gpu_encoder" || mode == "gpu_decoder", "bad FA mode");
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = mode == "both" || mode == "gpu_decoder" ? 99 : 0;
        static ggml_backend_dev_t cpu_only[] = {nullptr};
        if (!mp.n_gpu_layers) mp.devices = cpu_only;
        model.reset(llama_model_load_from_file(path, mp));
        check(bool(model), "cannot load FA model");
        vocab = llama_model_get_vocab(model.get());
        offset = llama_vocab_n_tokens(vocab) - classes;
        check(offset > 0 && llama_model_n_embd_inp(model.get()) == 1024 &&
              llama_model_n_cls_out(model.get()) == 1, "expected Qwen3-ForcedAligner-0.6B");
        constexpr char marker[] = "<timestamp>";
        check(llama_tokenize(vocab, marker, sizeof(marker) - 1, &timestamp, 1, false, true) == 1 &&
              timestamp == 151705, "invalid timestamp token");
        auto cp = llama_context_default_params();
        cp.op_offload = cp.offload_kqv = mp.n_gpu_layers > 0;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_ctx = 4096;
        cp.n_batch = cp.n_ubatch = batch_size;
        ctx.reset(llama_init_from_model(model.get(), cp));
        check(bool(ctx), "cannot create FA context");
        auto ap = mtmd_context_params_default();
        ap.n_threads = threads;
        ap.use_gpu = mode == "both" || mode == "gpu_encoder";
        ap.warmup = false;
        audio.reset(mtmd_init_from_file(projector, model.get(), ap));
        check(audio && mtmd_get_audio_sample_rate(audio.get()) == 16000, "invalid FA audio projector");
    }

    session encode(const std::string & path) {
        session s;
        mtmd::bitmap_ptr wav(mtmd_helper_bitmap_init_from_file(audio.get(), path.c_str()));
        check(wav && mtmd_bitmap_is_audio(wav.get()), "cannot read audio");
        s.duration = mtmd_bitmap_get_nx(wav.get()) / 16000.0;
        check(s.duration > 0 && s.duration < 400, "invalid audio duration");
        const mtmd_bitmap * bitmap = wav.get();
        const mtmd_input_text marker{mtmd_default_marker(), false, true};
        auto start = clock_type::now();
        check(mtmd_tokenize(audio.get(), s.prompt.get(), &marker, &bitmap, 1) == 0, "audio preprocessing failed");
        s.mel_ms = ms(start);
        start = clock_type::now();
        for (size_t i = 0; i < mtmd_input_chunks_size(s.prompt.get()); ++i) {
            const auto * chunk = mtmd_input_chunks_get(s.prompt.get(), i);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_AUDIO) continue;
            const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
            s.frames += count;
            check(count && s.frames < llama_n_ctx(ctx.get()), "invalid audio token count");
            check(mtmd_encode_chunk(audio.get(), chunk) == 0, "FA encoder failed");
            const float * data = mtmd_get_output_embd(audio.get());
            check(data != nullptr, "missing audio embeddings");
            s.features.emplace_back(data, data + count * llama_model_n_embd_inp(model.get()));
        }
        check(s.frames > 0, "no audio features");
        s.encode_ms = ms(start);
        return s;
    }

    void evaluate(tokens & ids, llama_pos & pos, std::vector<int> & bins) {
        for (size_t base = 0; base < ids.size(); base += batch_size) {
            const int n = int(std::min<size_t>(batch_size, ids.size() - base));
            auto batch = llama_batch_get_one(ids.data() + base, n);
            std::vector<int8_t> flags(n);
            std::vector<llama_pos> positions(n);
            for (int i = 0; i < n; ++i) {
                flags[i] = batch.token[i] == timestamp;
                positions[i] = pos++;
            }
            batch.logits = flags.data();
            batch.pos = positions.data();
            check(llama_decode(ctx.get(), batch) == 0, "FA text decode failed");
            // Positive indices refer to input rows of this batch, not packed output ordinals.
            for (int i = 0; i < n; ++i) {
                if (!flags[i]) continue;
                const float * row = llama_get_logits_ith(ctx.get(), i);
                check(row && row[offset - 1] == -INFINITY, "expected left-padded 5000-class head");
                const float * head = row + offset;
                check(std::all_of(head, head + classes, [](float x) { return std::isfinite(x); }), "invalid FA logits");
                bins.push_back(int(std::max_element(head, head + classes) - head));
            }
        }
    }

    json decode(session & s, std::istream & text) {
        const auto start = clock_type::now();
        tokens ids;
        std::vector<std::string> words;
        for (std::string word; text >> word;) {
            check(word.size() <= 16384, "word too long");
            tokens pieces(word.size() + 1);
            const int n = llama_tokenize(vocab, word.data(), int(word.size()), pieces.data(), int(pieces.size()), false, false);
            check(n > 0, "word tokenization failed");
            ids.insert(ids.end(), pieces.begin(), pieces.begin() + n);
            ids.insert(ids.end(), 2, timestamp);
            words.push_back(word);
            check(ids.size() + s.frames + 2 <= llama_n_ctx(ctx.get()), "FA context exceeded");
        }
        check(!words.empty(), "empty transcript");
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        llama_pos pos = 0;
        size_t window = 0;
        std::vector<int> bins;
        for (size_t i = 0; i < mtmd_input_chunks_size(s.prompt.get()); ++i) {
            const auto * chunk = mtmd_input_chunks_get(s.prompt.get(), i);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
                check(mtmd_helper_decode_image_chunk(audio.get(), ctx.get(), chunk,
                        s.features.at(window++).data(), pos, 0, batch_size, &pos) == 0, "FA audio decode failed");
            } else {
                size_t count;
                const auto * p = mtmd_input_chunk_get_tokens_text(chunk, &count);
                tokens marker(p, p + count);
                evaluate(marker, pos, bins);
            }
        }
        evaluate(ids, pos, bins);
        check(bins.size() == 2 * words.size(), "timestamp count mismatch");
        repair(bins);
        auto seconds = [&](size_t i) { return std::min(s.duration, bins[i] * 0.080); };
        json output = json::array();
        for (size_t i = 0; i < words.size(); ++i) {
            output.push_back({{"word", words[i]}, {"start", seconds(2*i)}, {"end", seconds(2*i+1)}});
        }
        const double elapsed = ms(start);
        return {{"words", std::move(output)}, {"t_mel_ms", s.mel_ms}, {"t_encode_ms", s.encode_ms},
                {"t_decode_ms", elapsed}, {"t_total_ms", s.mel_ms + s.encode_ms + elapsed}};
    }
};

static void serve(aligner & fa) {
    std::map<std::string, session> sessions;
    uint64_t seq = 0;
    std::cerr << "Ready." << std::endl;
    for (std::string line; std::getline(std::cin, line);) {
        std::istringstream request(line);
        std::string op, id, file;
        request >> op;
        if (op == "/quit") break;
        json result;
        try {
            if (op == "/encode") {
                check(sessions.size() < 8, "FA session limit reached");
                std::getline(request >> std::ws, file);
                id = "enc_" + std::to_string(++seq);
                auto & s = sessions.emplace(id, fa.encode(file)).first->second;
                result = {{"n_audio_frames", s.frames}, {"audio_duration", s.duration},
                          {"t_mel_ms", s.mel_ms}, {"t_encode_ms", s.encode_ms}};
            } else {
                check(op == "/decode" || op == "/drop", "unknown command");
                request >> id;
                auto entry = sessions.extract(id);
                check(!entry.empty(), "unknown session");
                if (op == "/decode") {
                    request >> file;
                    check(file.size() > 1 && file[0] == '@', "expected @transcript file");
                    std::ifstream text(file.substr(1));
                    check(bool(text), "cannot read transcript");
                    result = fa.decode(entry.mapped(), text);
                }
            }
            result["session"] = id;
            result["success"] = true;
        } catch (const std::exception & e) {
            result = {{"success", false}, {"error", e.what()}};
        }
        result["type"] = op.empty() ? "" : op.substr(1);
        std::cout << result.dump() << std::endl;
    }
}

int main(int argc, char ** argv) {
    if (argc != 7 || std::string(argv[1]) != "-m" || std::string(argv[3]) != "-t" || std::string(argv[5]) != "--mmproj") {
        std::cerr << "usage: llama-fa -m text.gguf -t THREADS --mmproj audio.gguf\n";
        return 2;
    }
    llama_backend_init();
    try {
        const char * mode = std::getenv("FA_COMPUTE_MODE");
        const int threads = std::stoi(argv[4]);
        check(threads > 0 && threads <= 256, "invalid thread count");
        aligner fa(argv[2], argv[6], threads, mode ? mode : "both");
        serve(fa);
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
}
