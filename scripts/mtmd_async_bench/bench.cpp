#include "ggml.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void quiet_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
        std::fflush(stderr);
    } else if (text != nullptr && std::strstr(text, "NPU audio bridge ready") != nullptr) {
        std::fputs(text, stderr);
        std::fflush(stderr);
    }
}

static std::string apply_asr_prompt(const llama_model * model, const std::string & user_text) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl != nullptr) {
        llama_chat_message msg{ "user", user_text.c_str() };
        std::vector<char> buf(user_text.size() * 4 + 256);
        int32_t n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t)buf.size());
        if (n > (int32_t)buf.size()) {
            buf.resize((size_t)n + 1);
            n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t)buf.size());
        }
        if (n > 0) {
            return std::string(buf.data(), (size_t)n);
        }
    }
    return "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
}

static mtmd_bitmap * make_synthetic_audio(int windows, uint32_t seed) {
    // 800 frames per window at 16 kHz, hop=160 => n_eff = windows * 800 => n_samples = (windows * 800 - 1) * 160.
    const size_t n_samples = static_cast<size_t>(windows * 800 - 1) * 160;
    std::vector<float> pcm(n_samples);
    uint64_t s = seed ? seed : 123456789ULL;
    for (size_t i = 0; i < n_samples; ++i) {
        // Deterministic multi-tone + tiny LCG dither in [-0.35, 0.35]
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const float noise = ((static_cast<int32_t>(s >> 33) & 0xFFFF) / 32768.0f - 1.0f) * 0.02f;
        const double t = static_cast<double>(i) / 16000.0;
        const double f0 = 220.0 + 40.0 * std::sin(2.0 * 3.141592653589793 * 0.5 * t);
        pcm[i] = static_cast<float>(0.25 * std::sin(2.0 * 3.141592653589793 * f0 * t)
                                  + 0.10 * std::sin(2.0 * 3.141592653589793 * 880.0 * t)) + noise;
    }
    return mtmd_bitmap_init_from_audio(pcm.size(), pcm.data());
}

static bool write_f32_file(const std::string & path, const std::vector<float> & data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(out);
}

static int run_parity(const json & cfg) {
    const std::string model_path  = cfg.at("model").get<std::string>();
    const std::string mmproj_path = cfg.at("mmproj").get<std::string>();
    const std::string out_json    = cfg.at("output_json").get<std::string>();
    const int n_threads           = cfg.value("n_threads", 8);

    llama_log_set(quiet_log_cb, nullptr);
    mtmd_helper_log_set(quiet_log_cb, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only   = true;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load vocab from %s\n", model_path.c_str());
        return 1;
    }

    mtmd_context_params mtmd_params = mtmd_context_params_default();
    mtmd_params.use_gpu       = true;
    mtmd_params.print_timings = false;
    mtmd_params.n_threads     = n_threads;
    mtmd_params.warmup        = false;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mtmd_params);
    if (!mctx) {
        std::fprintf(stderr, "failed to init mtmd from %s\n", mmproj_path.c_str());
        llama_model_free(model);
        return 1;
    }

    const int n_embd = 2048;
    const std::string prompt = apply_asr_prompt(model, std::string("Transcribe audio to text") + mtmd_default_marker());
    json results = json::array();

    for (const auto & item : cfg.at("cases")) {
        const std::string id         = item.at("id").get<std::string>();
        const std::string wav_path   = item.at("wav_path").get<std::string>();
        const std::string out_sync   = item.at("out_sync").get<std::string>();
        const std::string out_async  = item.value("out_async", std::string());

        mtmd_bitmap * bmp = mtmd_helper_bitmap_init_from_file(mctx, wav_path.c_str());
        if (!bmp) {
            std::fprintf(stderr, "failed to load audio %s\n", wav_path.c_str());
            return 2;
        }
        mtmd_input_text inp_text{ prompt.c_str(), true, true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bmps[1] = { bmp };
        if (mtmd_tokenize(mctx, chunks, &inp_text, bmps, 1) != 0) {
            std::fprintf(stderr, "mtmd_tokenize failed for %s\n", id.c_str());
            return 3;
        }
        const double preproc_ms = mtmd_get_last_audio_preprocess_ms();

        std::vector<const mtmd_input_chunk *> audio_chunks;
        std::vector<size_t> win_tokens;
        const size_t n_chunks = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
                audio_chunks.push_back(ch);
                win_tokens.push_back(mtmd_input_chunk_get_n_tokens(ch));
            }
        }

        // 1) Synchronous path via mtmd_encode_chunk()
        std::vector<float> sync_embd;
        double sync_ms = 0.0;
        for (const mtmd_input_chunk * ch : audio_chunks) {
            if (mtmd_encode_chunk(mctx, ch) != 0) {
                std::fprintf(stderr, "sync encode failed for %s\n", id.c_str());
                return 4;
            }
            sync_ms += mtmd_get_last_audio_encode_ms();
            const size_t n_floats = mtmd_input_chunk_get_n_tokens(ch) * static_cast<size_t>(n_embd);
            const float * ptr = mtmd_get_output_embd(mctx);
            sync_embd.insert(sync_embd.end(), ptr, ptr + n_floats);
        }
        if (!write_f32_file(out_sync, sync_embd)) {
            std::fprintf(stderr, "failed writing %s\n", out_sync.c_str());
            return 5;
        }

        // 2) Asynchronous submit/finish path (when async prefetch is enabled)
        bool async_checked = false;
        bool async_byte_equal = false;
        int async_hits = 0;
        double async_wait_ms = 0.0;
        double async_npu_ms = 0.0;
        if (!out_async.empty() && mtmd_audio_async_prefetch_enabled(mctx)) {
            std::vector<float> async_embd;
            if (!audio_chunks.empty()) {
                if (mtmd_audio_prefetch_submit(mctx, audio_chunks[0]) != 0) {
                    std::fprintf(stderr, "prefetch submit[0] failed for %s\n", id.c_str());
                    return 6;
                }
            }
            for (size_t wi = 0; wi < audio_chunks.size(); ++wi) {
                if (mtmd_audio_prefetch_finish(mctx, audio_chunks[wi]) != 0) {
                    std::fprintf(stderr, "prefetch finish[%zu] failed for %s\n", wi, id.c_str());
                    return 7;
                }
                async_hits    += mtmd_get_last_audio_prefetch_hit();
                async_wait_ms += mtmd_get_last_audio_encode_wait_ms();
                async_npu_ms  += mtmd_get_last_audio_encode_npu_ms();

                const size_t n_floats = mtmd_input_chunk_get_n_tokens(audio_chunks[wi]) * static_cast<size_t>(n_embd);
                const float * ptr = mtmd_get_output_embd(mctx);
                async_embd.insert(async_embd.end(), ptr, ptr + n_floats);

                if (wi + 1 < audio_chunks.size()) {
                    if (mtmd_audio_prefetch_submit(mctx, audio_chunks[wi + 1]) != 0) {
                        std::fprintf(stderr, "prefetch submit[%zu] failed for %s\n", wi + 1, id.c_str());
                        return 8;
                    }
                }
            }
            mtmd_audio_prefetch_cancel(mctx);
            if (!write_f32_file(out_async, async_embd)) {
                std::fprintf(stderr, "failed writing %s\n", out_async.c_str());
                return 9;
            }
            async_checked = true;
            async_byte_equal = (async_embd.size() == sync_embd.size()
                                && std::memcmp(async_embd.data(), sync_embd.data(), sync_embd.size() * sizeof(float)) == 0);
        }

        results.push_back({
            {"id", id},
            {"audio_windows", audio_chunks.size()},
            {"window_tokens", win_tokens},
            {"total_floats", sync_embd.size()},
            {"preprocess_ms", preproc_ms},
            {"sync_encode_ms", sync_ms},
            {"async_checked", async_checked},
            {"async_byte_equal", async_byte_equal},
            {"async_hits", async_hits},
            {"async_wait_ms", async_wait_ms},
            {"async_npu_ms", async_npu_ms},
        });

        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
    }

    json report = {
        {"mode", "parity"},
        {"npu_enabled", mtmd_audio_npu_enabled(mctx)},
        {"async_prefetch_enabled", mtmd_audio_async_prefetch_enabled(mctx)},
        {"results", results},
    };
    std::ofstream jf(out_json);
    jf << report.dump(2) << "\n";

    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

struct asr_run_record {
    std::string id;
    int         audio_windows = 0;
    std::vector<size_t> window_tokens;
    int         prefetch_hits = 0;
    double      load_audio_ms = 0.0;
    double      tokenize_wall_ms = 0.0;
    double      audio_preprocess_ms = 0.0;
    double      prompt_eval_wall_ms = 0.0;
    double      audio_encode_wait_ms = 0.0;
    double      audio_encode_npu_ms = 0.0;
    double      llm_prefill_ms = 0.0;
    double      overlap_hidden_ms = 0.0;
    double      decode_wall_ms = 0.0;
    double      total_asr_wall_ms = 0.0;
    int         n_prompt_tokens = 0;
    int         n_decoded = 0;
    std::vector<int32_t> token_ids;
    std::string text;
};

static bool eval_one_asr(mtmd_context * mctx,
                         llama_context * lctx,
                         const llama_vocab * vocab,
                         const std::string & prompt,
                         const json & item,
                         int n_batch,
                         int default_max_tokens,
                         bool force_serial_sync,
                         asr_run_record & rec) {
    rec = asr_run_record{};
    rec.id = item.at("id").get<std::string>();
    const int max_tokens = item.value("max_tokens", default_max_tokens);

    const auto t_load0 = Clock::now();
    mtmd_bitmap * bmp = nullptr;
    if (item.contains("synthetic_windows")) {
        const int w = item.at("synthetic_windows").get<int>();
        const uint32_t seed = item.value("seed", 12345u);
        bmp = make_synthetic_audio(w, seed);
    } else {
        const std::string wav_path = item.at("wav_path").get<std::string>();
        bmp = mtmd_helper_bitmap_init_from_file(mctx, wav_path.c_str());
    }
    rec.load_audio_ms = ms_since(t_load0);
    if (!bmp) {
        std::fprintf(stderr, "failed to load audio for case %s\n", rec.id.c_str());
        return false;
    }

    llama_memory_clear(llama_get_memory(lctx), true);

    const auto t_tok0 = Clock::now();
    mtmd_input_text inp_text{ prompt.c_str(), true, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bmps[1] = { bmp };
    if (mtmd_tokenize(mctx, chunks, &inp_text, bmps, 1) != 0) {
        std::fprintf(stderr, "mtmd_tokenize failed for %s\n", rec.id.c_str());
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        return false;
    }
    rec.tokenize_wall_ms    = ms_since(t_tok0);
    rec.audio_preprocess_ms = mtmd_get_last_audio_preprocess_ms();

    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            rec.window_tokens.push_back(mtmd_input_chunk_get_n_tokens(ch));
        }
    }

    llama_pos n_past = 0;
    const auto t_eval0 = Clock::now();
    if (force_serial_sync) {
        // Explicit per-chunk llama_synchronize() control: eliminates even implicit GPU/NPU async overlap.
        double wait_sum = 0.0;
        double npu_sum  = 0.0;
        double prefill_sum = 0.0;
        int aud_wins = 0;
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
            const bool is_last = (i == n_chunks - 1);
            const auto ctype = mtmd_input_chunk_get_type(ch);
            if (ctype == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
                if (mtmd_encode_chunk(mctx, ch) != 0) {
                    std::fprintf(stderr, "serial mtmd_encode_chunk failed for %s\n", rec.id.c_str());
                    mtmd_input_chunks_free(chunks);
                    mtmd_bitmap_free(bmp);
                    return false;
                }
                aud_wins += 1;
                wait_sum += mtmd_get_last_audio_encode_wait_ms();
                npu_sum  += mtmd_get_last_audio_encode_npu_ms();
                const auto t_d0 = Clock::now();
                if (mtmd_helper_decode_image_chunk(mctx, lctx, ch, mtmd_get_output_embd(mctx), n_past, 0, n_batch, &n_past) != 0) {
                    std::fprintf(stderr, "serial decode audio failed for %s\n", rec.id.c_str());
                    mtmd_input_chunks_free(chunks);
                    mtmd_bitmap_free(bmp);
                    return false;
                }
                llama_synchronize(lctx);
                prefill_sum += ms_since(t_d0);
            } else {
                const auto t_d0 = Clock::now();
                if (mtmd_helper_eval_chunk_single(mctx, lctx, ch, n_past, 0, n_batch, is_last, &n_past) != 0) {
                    std::fprintf(stderr, "serial decode text failed for %s\n", rec.id.c_str());
                    mtmd_input_chunks_free(chunks);
                    mtmd_bitmap_free(bmp);
                    return false;
                }
                llama_synchronize(lctx);
                prefill_sum += ms_since(t_d0);
            }
        }
        rec.prompt_eval_wall_ms  = ms_since(t_eval0);
        rec.audio_windows        = aud_wins;
        rec.prefetch_hits        = 0;
        rec.audio_encode_wait_ms = wait_sum;
        rec.audio_encode_npu_ms  = npu_sum;
        rec.llm_prefill_ms       = prefill_sum;
        rec.overlap_hidden_ms    = 0.0;
    } else {
        if (mtmd_helper_eval_chunks(mctx, lctx, chunks, 0, 0, n_batch, true, &n_past) != 0) {
            std::fprintf(stderr, "mtmd_helper_eval_chunks failed for %s\n", rec.id.c_str());
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            return false;
        }
        rec.prompt_eval_wall_ms  = ms_since(t_eval0);
        rec.audio_windows        = mtmd_helper_get_last_eval_audio_windows();
        rec.prefetch_hits        = mtmd_helper_get_last_eval_audio_prefetch_hits();
        rec.audio_encode_wait_ms = mtmd_helper_get_last_eval_audio_encode_wait_ms();
        rec.audio_encode_npu_ms  = mtmd_helper_get_last_eval_audio_encode_npu_ms();
        rec.llm_prefill_ms       = mtmd_helper_get_last_eval_llm_prefill_ms();
        rec.overlap_hidden_ms    = mtmd_audio_npu_enabled(mctx)
                                   ? (rec.audio_encode_npu_ms - rec.audio_encode_wait_ms) : 0.0;
    }
    rec.n_prompt_tokens      = static_cast<int>(n_past);

    // Greedy autoregressive decode
    llama_sampler * smpl = llama_sampler_init_greedy();
    llama_batch dec_batch = llama_batch_init(1, 0, 1);

    const auto t_dec0 = Clock::now();
    for (int step = 0; step < max_tokens; ++step) {
        const llama_token tok = llama_sampler_sample(smpl, lctx, -1);
        llama_sampler_accept(smpl, tok);
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        rec.token_ids.push_back(static_cast<int32_t>(tok));
        char piece[256];
        const int32_t n = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
        if (n > 0) {
            rec.text.append(piece, static_cast<size_t>(n));
        }

        if (step + 1 < max_tokens) {
            dec_batch.n_tokens     = 1;
            dec_batch.token[0]     = tok;
            dec_batch.pos[0]       = n_past++;
            dec_batch.n_seq_id[0]  = 1;
            dec_batch.seq_id[0][0] = 0;
            dec_batch.logits[0]    = true;
            if (llama_decode(lctx, dec_batch) != 0) {
                std::fprintf(stderr, "llama_decode failed during generation for %s\n", rec.id.c_str());
                llama_batch_free(dec_batch);
                llama_sampler_free(smpl);
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bmp);
                return false;
            }
        }
    }
    rec.decode_wall_ms    = ms_since(t_dec0);
    rec.n_decoded         = static_cast<int>(rec.token_ids.size());
    rec.total_asr_wall_ms = rec.tokenize_wall_ms + rec.prompt_eval_wall_ms + rec.decode_wall_ms;

    llama_batch_free(dec_batch);
    llama_sampler_free(smpl);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    return true;
}

static int run_asr(const json & cfg) {
    const std::string model_path  = cfg.at("model").get<std::string>();
    const std::string mmproj_path = cfg.at("mmproj").get<std::string>();
    const std::string out_json    = cfg.at("output_json").get<std::string>();
    const int n_ctx               = cfg.value("n_ctx", 4096);
    const int n_batch             = cfg.value("n_batch", 2048);
    const int n_threads           = cfg.value("n_threads", 8);
    const int n_gpu_layers        = cfg.value("n_gpu_layers", 99);
    const int max_tokens          = cfg.value("max_tokens", 256);
    const bool force_serial_sync  = cfg.value("force_serial_sync", false);

    llama_log_set(quiet_log_cb, nullptr);
    mtmd_helper_log_set(quiet_log_cb, nullptr);
    llama_backend_init();

    const auto t_init0 = Clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "failed to load model %s\n", model_path.c_str());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = static_cast<uint32_t>(n_ctx);
    cparams.n_batch         = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch        = static_cast<uint32_t>(std::min(n_batch, 512));
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        std::fprintf(stderr, "failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }

    mtmd_context_params mtmd_params = mtmd_context_params_default();
    mtmd_params.use_gpu       = true;
    mtmd_params.print_timings = false;
    mtmd_params.n_threads     = n_threads;
    mtmd_params.warmup        = true;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mtmd_params);
    if (!mctx) {
        std::fprintf(stderr, "failed to init mtmd from %s\n", mmproj_path.c_str());
        llama_free(lctx);
        llama_model_free(model);
        return 1;
    }
    const double init_ms = ms_since(t_init0);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string prompt = apply_asr_prompt(model, std::string("Transcribe audio to text") + mtmd_default_marker());

    // Warmup calls (not counted in measured results)
    json warmup_records = json::array();
    if (cfg.contains("warmup_cases")) {
        for (const auto & item : cfg.at("warmup_cases")) {
            asr_run_record rec;
            if (!eval_one_asr(mctx, lctx, vocab, prompt, item, n_batch, max_tokens, force_serial_sync, rec)) {
                return 2;
            }
            warmup_records.push_back({
                {"id", rec.id},
                {"audio_windows", rec.audio_windows},
                {"prefetch_hits", rec.prefetch_hits},
                {"prompt_eval_wall_ms", rec.prompt_eval_wall_ms},
                {"decode_wall_ms", rec.decode_wall_ms},
                {"total_asr_wall_ms", rec.total_asr_wall_ms},
            });
        }
    }

    json case_records = json::array();
    for (const auto & item : cfg.at("cases")) {
        asr_run_record rec;
        if (!eval_one_asr(mctx, lctx, vocab, prompt, item, n_batch, max_tokens, force_serial_sync, rec)) {
            return 3;
        }
        case_records.push_back({
            {"id", rec.id},
            {"group", item.value("group", std::string("dev"))},
            {"repeat", item.value("repeat", 0)},
            {"audio_windows", rec.audio_windows},
            {"window_tokens", rec.window_tokens},
            {"prefetch_hits", rec.prefetch_hits},
            {"load_audio_ms", rec.load_audio_ms},
            {"tokenize_wall_ms", rec.tokenize_wall_ms},
            {"audio_preprocess_ms", rec.audio_preprocess_ms},
            {"prompt_eval_wall_ms", rec.prompt_eval_wall_ms},
            {"audio_encode_wait_ms", rec.audio_encode_wait_ms},
            {"audio_encode_npu_ms", rec.audio_encode_npu_ms},
            {"llm_prefill_ms", rec.llm_prefill_ms},
            {"overlap_hidden_ms", rec.overlap_hidden_ms},
            {"decode_wall_ms", rec.decode_wall_ms},
            {"total_asr_wall_ms", rec.total_asr_wall_ms},
            {"n_prompt_tokens", rec.n_prompt_tokens},
            {"n_decoded", rec.n_decoded},
            {"token_ids", rec.token_ids},
            {"text", rec.text},
        });
    }

    json report = {
        {"mode", "asr"},
        {"label", cfg.value("label", std::string())},
        {"npu_enabled", mtmd_audio_npu_enabled(mctx)},
        {"async_prefetch_enabled", mtmd_audio_async_prefetch_enabled(mctx)},
        {"init_ms", init_ms},
        {"prompt_template_len", prompt.size()},
        {"n_ctx", n_ctx},
        {"n_batch", n_batch},
        {"n_threads", n_threads},
        {"n_gpu_layers", n_gpu_layers},
        {"max_tokens", max_tokens},
        {"warmup", warmup_records},
        {"cases", case_records},
    };
    std::ofstream jf(out_json);
    jf << report.dump(2) << "\n";

    mtmd_free(mctx);
    llama_free(lctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s <config.json>\n", argv[0]);
        return 1;
    }
    std::ifstream f(argv[1]);
    if (!f) {
        std::fprintf(stderr, "failed to open config %s\n", argv[1]);
        return 1;
    }
    json cfg;
    try {
        f >> cfg;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "failed to parse config JSON: %s\n", e.what());
        return 1;
    }
    const std::string mode = cfg.value("mode", std::string("asr"));
    if (mode == "parity") {
        return run_parity(cfg);
    }
    if (mode == "asr") {
        return run_asr(cfg);
    }
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
}
