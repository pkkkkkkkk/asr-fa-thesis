#include "qwen3_asr.h"
#include "forced_aligner.h"
#include "timing.h"
#include "ggml.h"
#include <ggml-backend.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <string>
#include <fstream>
#include <iostream>
#include <map>

struct cli_params {
    std::string model_path = "models/qwen3-asr-0.6b-f16.gguf";
    std::string aligner_model_path = "";
    std::string audio_path = "";
    std::string output_path = "";
    std::string language = "";
    std::string align_text = "";
    int32_t max_tokens = 1024;
    int32_t n_threads = 4;
    bool print_progress = false;
    bool print_timing = true;
    bool print_tokens = false;
    bool align_mode = false;
    bool transcribe_align_mode = false;
    bool profile = false;
    bool server_mode = false;
    std::string server_text = "";  // text for alignment in server mode (one-shot)
};

static void print_usage(const char * prog) {
    fprintf(stderr, "Usage: %s [options]\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -m, --model <path>     Path to GGUF model (default: models/qwen3-asr-0.6b-f16.gguf)\n");
    fprintf(stderr, "  -f, --audio <path>     Path to audio file (WAV, 16kHz mono) [required]\n");
    fprintf(stderr, "  -o, --output <path>    Output file path (default: stdout)\n");
    fprintf(stderr, "  -l, --language <code>  Language code (optional, e.g. 'korean' for Korean word splitting)\n");
    fprintf(stderr, "  -t, --threads <n>      Number of threads (default: 4)\n");
    fprintf(stderr, "  --max-tokens <n>       Maximum tokens to generate (default: 1024)\n");
    fprintf(stderr, "  --progress             Print progress during transcription\n");
    fprintf(stderr, "  --no-timing            Don't print timing information\n");
    fprintf(stderr, "  --tokens               Print token IDs\n");
    fprintf(stderr, "  --profile              Print detailed timing profile (requires QWEN3_ASR_TIMING build)\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Forced Alignment:\n");
    fprintf(stderr, "  --align                Enable forced alignment mode\n");
    fprintf(stderr, "  --text <text>          Reference transcript for alignment\n");
    fprintf(stderr, "  --text-file <path>     Read reference transcript from file (UTF-8)\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Transcribe + Align:\n");
    fprintf(stderr, "  -a, --transcribe-align Run ASR then forced alignment\n");
    fprintf(stderr, "  --aligner-model <path> Path to forced aligner GGUF model (required with --transcribe-align)\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "  --server               Keep model loaded in memory, accept commands via stdin\n");
    fprintf(stderr, "  -h, --help             Show this help message\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Server mode commands (with --server):\n");
    fprintf(stderr, "  /transcribe <audio> [lang]                    Run ASR on audio file\n");
    fprintf(stderr, "  /align <audio> <text> [lang]                  Run FA with literal text\n");
    fprintf(stderr, "  /align <audio> @<text-file> [lang]            Run FA with text from file\n");
    fprintf(stderr, "  /align <audio> <text> | <asr-audio>           FA: align text to audio (text comes from ASR on asr-audio)\n");
    fprintf(stderr, "  /encode <audio>                                FA: encode audio only (GPU stage), returns a session id\n");
    fprintf(stderr, "  /decode <session> @<text-file> [lang]          FA: decode an encoded session (configured backend; GPU by default)\n");
    fprintf(stderr, "  /drop <session>                                Release an encoded session without decoding\n");
    fprintf(stderr, "  /pipeline <audio> [lang]                      ASR then FA in one step\n");
    fprintf(stderr, "  /quit                                          Exit server\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Examples:\n");
    fprintf(stderr, "  Transcription:\n");
    fprintf(stderr, "    %s -m models/qwen3-asr-0.6b-f16.gguf -f sample.wav\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "  Forced Alignment:\n");
    fprintf(stderr, "    %s -m models/qwen3-forced-aligner-0.6b-f16.gguf -f sample.wav --align --text \"Hello world\"\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "  Transcribe + Align:\n");
    fprintf(stderr, "    %s -m models/qwen3-asr-0.6b-f16.gguf --aligner-model models/qwen3-forced-aligner-0.6b-f16.gguf -f sample.wav --transcribe-align\n", prog);
}

static bool parse_args(int argc, char ** argv, cli_params & params) {
    for (int i = 1; i < argc; ++i) {
        const char * arg = argv[i];
        
        if (strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.model_path = argv[++i];
        } else if (strcmp(arg, "-f") == 0 || strcmp(arg, "--audio") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.audio_path = argv[++i];
        } else if (strcmp(arg, "-o") == 0 || strcmp(arg, "--output") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.output_path = argv[++i];
        } else if (strcmp(arg, "-l") == 0 || strcmp(arg, "--language") == 0 || strcmp(arg, "--lang") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.language = argv[++i];
        } else if (strcmp(arg, "-t") == 0 || strcmp(arg, "--threads") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.n_threads = std::atoi(argv[++i]);
        } else if (strcmp(arg, "--max-tokens") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.max_tokens = std::atoi(argv[++i]);
        } else if (strcmp(arg, "--progress") == 0) {
            params.print_progress = true;
        } else if (strcmp(arg, "--no-timing") == 0) {
            params.print_timing = false;
        } else if (strcmp(arg, "--tokens") == 0) {
            params.print_tokens = true;
        } else if (strcmp(arg, "--profile") == 0) {
            params.profile = true;
        } else if (strcmp(arg, "--server") == 0) {
            params.server_mode = true;
        } else if (strcmp(arg, "--align") == 0) {
            params.align_mode = true;
        } else if (strcmp(arg, "-a") == 0 || strcmp(arg, "--transcribe-align") == 0) {
            params.transcribe_align_mode = true;
        } else if (strcmp(arg, "--aligner-model") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.aligner_model_path = argv[++i];
        } else if (strcmp(arg, "--text") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.align_text = argv[++i];
        } else if (strcmp(arg, "--text-file") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            {
                std::ifstream tf(argv[++i]);
                if (!tf) {
                    fprintf(stderr, "Error: Cannot open text file: %s\n", argv[i]);
                    return false;
                }
                params.align_text.assign(
                    std::istreambuf_iterator<char>(tf),
                    std::istreambuf_iterator<char>());
                while (!params.align_text.empty() &&
                       (params.align_text.back() == '\n' || params.align_text.back() == '\r'))
                    params.align_text.pop_back();
            }
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            exit(0);
        } else {
            fprintf(stderr, "Error: Unknown argument: %s\n", arg);
            return false;
        }
    }
    
    if (!params.server_mode && params.audio_path.empty()) {
        fprintf(stderr, "Error: Audio file path is required (-f/--audio)\n");
        return false;
    }

    if (params.server_mode && params.audio_path.empty() && params.transcribe_align_mode) {
        // server pipeline mode: audio is provided per-request, no initial audio needed
    }
    
    if (params.align_mode && params.align_text.empty() && !params.server_mode) {
        fprintf(stderr, "Error: Reference text is required for alignment mode (--text)\n");
        return false;
    }

    if (params.align_mode && params.transcribe_align_mode) {
        fprintf(stderr, "Error: --align and --transcribe-align cannot be used together\n");
        return false;
    }

    if (params.transcribe_align_mode && params.aligner_model_path.empty()) {
        fprintf(stderr, "Error: --aligner-model is required for --transcribe-align\n");
        return false;
    }
    
    return true;
}

static std::string detect_language(const std::string & asr_text) {
    const std::string prefix = "language ";
    if (asr_text.size() < prefix.size() || asr_text.compare(0, prefix.size(), prefix) != 0) {
        return "";
    }

    size_t pos = prefix.size();
    if (pos >= asr_text.size()) {
        return "";
    }

    unsigned char first = static_cast<unsigned char>(asr_text[pos]);
    if (!std::isupper(first)) {
        return "";
    }

    ++pos;
    while (pos < asr_text.size()) {
        unsigned char c = static_cast<unsigned char>(asr_text[pos]);
        if (!std::islower(c)) {
            break;
        }
        ++pos;
    }

    std::string lang = asr_text.substr(prefix.size(), pos - prefix.size());
    std::transform(lang.begin(), lang.end(), lang.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lang;
}

static std::string extract_transcript(const std::string & asr_text) {
    const std::string prefix = "language ";
    if (asr_text.size() < prefix.size() || asr_text.compare(0, prefix.size(), prefix) != 0) {
        return asr_text;
    }

    size_t pos = prefix.size();
    if (pos >= asr_text.size()) {
        return "";
    }

    unsigned char first = static_cast<unsigned char>(asr_text[pos]);
    if (!std::isupper(first)) {
        return asr_text;
    }

    ++pos;
    while (pos < asr_text.size()) {
        unsigned char c = static_cast<unsigned char>(asr_text[pos]);
        if (!std::islower(c)) {
            break;
        }
        ++pos;
    }

    while (pos < asr_text.size()) {
        unsigned char c = static_cast<unsigned char>(asr_text[pos]);
        if (c >= 0x80 || !std::isspace(c)) {
            break;
        }
        ++pos;
    }

    return asr_text.substr(pos);
}

static std::string escape_json_string(const std::string & s) {
    std::string result;
    result.reserve(s.size() + 10);
    for (char c : s) {
        switch (c) {
            case '"':  result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    result += buf;
                } else {
                    result += c;
                }
        }
    }
    return result;
}

static std::string alignment_to_json(const qwen3_asr::alignment_result & result) {
    std::string json = "{\n  \"words\": [\n";
    
    for (size_t i = 0; i < result.words.size(); ++i) {
        const auto & w = result.words[i];
        char buf[256];
        snprintf(buf, sizeof(buf), 
                 "    {\"word\": \"%s\", \"start\": %.3f, \"end\": %.3f}",
                 escape_json_string(w.word).c_str(), w.start, w.end);
        json += buf;
        if (i + 1 < result.words.size()) {
            json += ",";
        }
        json += "\n";
    }
    
    json += "  ]\n}";
    return json;
}

static std::string find_korean_dict(const std::string & model_path) {
    auto dir_of = [](const std::string & path) -> std::string {
        size_t pos = path.find_last_of("/\\");
        return (pos != std::string::npos) ? path.substr(0, pos) : ".";
    };

    std::vector<std::string> candidates = {
        dir_of(model_path) + "/../assets/korean_dict_jieba.dict",
        dir_of(model_path) + "/assets/korean_dict_jieba.dict",
        "assets/korean_dict_jieba.dict",
    };

    for (const auto & p : candidates) {
        std::ifstream f(p);
        if (f.good()) return p;
    }
    return "";
}

static int run_alignment(const cli_params & params) {
    fprintf(stderr, "qwen3-asr-cli (Forced Alignment Mode)\n");
    fprintf(stderr, "  Model: %s\n", params.model_path.c_str());
    fprintf(stderr, "  Audio: %s\n", params.audio_path.c_str());
    fprintf(stderr, "  Text: %s\n", params.align_text.c_str());
    if (!params.language.empty()) {
        fprintf(stderr, "  Language: %s\n", params.language.c_str());
    }
    fprintf(stderr, "\n");
    
    qwen3_asr::ForcedAligner aligner;
    aligner.set_n_threads(params.n_threads);
    
    if (!aligner.load_model(params.model_path)) {
        fprintf(stderr, "Error: %s\n", aligner.get_error().c_str());
        return 1;
    }
    
    if (params.language == "korean") {
        std::string dict_path = find_korean_dict(params.model_path);
        if (dict_path.empty()) {
            fprintf(stderr, "Warning: Korean dictionary not found. Falling back to whitespace splitting.\n");
        } else {
            if (!aligner.load_korean_dict(dict_path)) {
                fprintf(stderr, "Warning: Failed to load Korean dictionary from %s\n", dict_path.c_str());
            }
        }
    }
    
    fprintf(stderr, "Model loaded. Running alignment...\n");
    
    auto result = aligner.align(params.audio_path, params.align_text, params.language);
    
    if (!result.success) {
        fprintf(stderr, "Error: %s\n", result.error_msg.c_str());
        return 1;
    }
    
    if (params.print_timing) {
        fprintf(stderr, "\nTiming:\n");
        fprintf(stderr, "  Mel spectrogram: %lld ms\n", (long long)result.t_mel_ms);
        fprintf(stderr, "  Audio encoding:  %lld ms\n", (long long)result.t_encode_ms);
        fprintf(stderr, "  Text decoding:   %lld ms\n", (long long)result.t_decode_ms);
        fprintf(stderr, "  Total:           %lld ms\n", (long long)result.t_total_ms);
        fprintf(stderr, "  Words aligned:   %zu\n", result.words.size());
    }
    
    std::string json_output = alignment_to_json(result);
    
    if (params.output_path.empty()) {
        printf("%s\n", json_output.c_str());
    } else {
        std::ofstream out(params.output_path);
        if (!out) {
            fprintf(stderr, "Error: Failed to open output file: %s\n", params.output_path.c_str());
            return 1;
        }
        out << json_output << "\n";
        fprintf(stderr, "Output written to: %s\n", params.output_path.c_str());
    }
    
    if (params.profile) {
        QWEN3_TIMER_REPORT();
    }
    
    return 0;
}

static int run_transcription(const cli_params & params) {
    fprintf(stderr, "qwen3-asr-cli\n");
    fprintf(stderr, "  Model: %s\n", params.model_path.c_str());
    fprintf(stderr, "  Audio: %s\n", params.audio_path.c_str());
    fprintf(stderr, "  Threads: %d\n", params.n_threads);
    fprintf(stderr, "\n");
    
    qwen3_asr::Qwen3ASR asr;
    
    if (!asr.load_model(params.model_path)) {
        fprintf(stderr, "Error: %s\n", asr.get_error().c_str());
        return 1;
    }
    
    qwen3_asr::transcribe_params tp;
    tp.max_tokens = params.max_tokens;
    tp.language = params.language;
    tp.n_threads = params.n_threads;
    tp.print_progress = params.print_progress;
    tp.print_timing = params.print_timing;
    
    auto result = asr.transcribe(params.audio_path, tp);
    
    if (!result.success) {
        fprintf(stderr, "Error: %s\n", result.error_msg.c_str());
        return 1;
    }
    
    if (params.print_tokens) {
        fprintf(stderr, "\nTokens (%zu):\n", result.tokens.size());
        for (size_t i = 0; i < result.tokens.size(); ++i) {
            fprintf(stderr, "  [%zu] %d\n", i, result.tokens[i]);
        }
        fprintf(stderr, "\n");
    }
    
    if (params.output_path.empty()) {
        printf("%s\n", result.text.c_str());
    } else {
        std::ofstream out(params.output_path);
        if (!out) {
            fprintf(stderr, "Error: Failed to open output file: %s\n", params.output_path.c_str());
            return 1;
        }
        out << result.text << "\n";
        fprintf(stderr, "Output written to: %s\n", params.output_path.c_str());
    }
    
    if (params.profile) {
        QWEN3_TIMER_REPORT();
    }
    
    return 0;
}

static int run_transcribe_and_align(const cli_params & params) {
    fprintf(stderr, "qwen3-asr-cli (Transcribe + Align Mode)\n");
    fprintf(stderr, "  ASR Model: %s\n", params.model_path.c_str());
    fprintf(stderr, "  Aligner Model: %s\n", params.aligner_model_path.c_str());
    fprintf(stderr, "  Audio: %s\n", params.audio_path.c_str());
    fprintf(stderr, "  Threads: %d\n", params.n_threads);
    fprintf(stderr, "\n");

    fprintf(stderr, "--- Phase 1: Transcription ---\n");
    qwen3_asr::Qwen3ASR asr;
    if (!asr.load_model(params.model_path)) {
        fprintf(stderr, "Error (ASR): %s\n", asr.get_error().c_str());
        return 1;
    }

    qwen3_asr::transcribe_params tp;
    tp.max_tokens = params.max_tokens;
    tp.language = params.language;
    tp.n_threads = params.n_threads;
    tp.print_progress = params.print_progress;
    tp.print_timing = params.print_timing;

    auto asr_result = asr.transcribe(params.audio_path, tp);
    if (!asr_result.success) {
        fprintf(stderr, "Error (ASR): %s\n", asr_result.error_msg.c_str());
        return 1;
    }

    std::string detected_lang = detect_language(asr_result.text);
    std::string align_lang = params.language.empty() ? detected_lang : params.language;
    std::string transcript = extract_transcript(asr_result.text);

    fprintf(stderr, "  Detected language: %s\n", detected_lang.empty() ? "(none)" : detected_lang.c_str());
    if (!params.language.empty()) {
        fprintf(stderr, "  Language override: %s\n", params.language.c_str());
    }
    fprintf(stderr, "  Alignment language: %s\n", align_lang.empty() ? "(none)" : align_lang.c_str());
    fprintf(stderr, "  Transcript: %s\n", transcript.c_str());

    fprintf(stderr, "\n--- Phase 2: Forced Alignment ---\n");
    qwen3_asr::ForcedAligner aligner;
    aligner.set_n_threads(params.n_threads);
    if (!aligner.load_model(params.aligner_model_path)) {
        fprintf(stderr, "Error (Aligner): %s\n", aligner.get_error().c_str());
        return 1;
    }

    if (align_lang == "korean") {
        std::string dict_path = find_korean_dict(params.aligner_model_path);
        if (dict_path.empty()) {
            fprintf(stderr, "Warning: Korean dictionary not found. Falling back to whitespace splitting.\n");
        } else if (!aligner.load_korean_dict(dict_path)) {
            fprintf(stderr, "Warning: Failed to load Korean dictionary from %s\n", dict_path.c_str());
        }
    }

    auto align_result = aligner.align(params.audio_path, transcript, align_lang);
    if (!align_result.success) {
        fprintf(stderr, "Error (Aligner): %s\n", align_result.error_msg.c_str());
        return 1;
    }

    if (params.print_timing) {
        fprintf(stderr, "\nCombined Timing:\n");
        fprintf(stderr, "  ASR:           %lld ms\n", (long long) asr_result.t_total_ms);
        fprintf(stderr, "  Alignment:     %lld ms\n", (long long) align_result.t_total_ms);
        fprintf(stderr, "  Total:         %lld ms\n", (long long) (asr_result.t_total_ms + align_result.t_total_ms));
        fprintf(stderr, "  Words aligned: %zu\n", align_result.words.size());
    }

    std::string json_output = alignment_to_json(align_result);

    if (params.output_path.empty()) {
        printf("%s\n", json_output.c_str());
    } else {
        std::ofstream out(params.output_path);
        if (!out) {
            fprintf(stderr, "Error: Failed to open output file: %s\n", params.output_path.c_str());
            return 1;
        }
        out << json_output << "\n";
        fprintf(stderr, "Output written to: %s\n", params.output_path.c_str());
    }

    if (params.profile) {
        QWEN3_TIMER_REPORT();
    }

    return 0;
}

// ============================================================
// Server mode — keep models loaded between requests
// ============================================================
static int run_server(const cli_params & params) {
    // Force unbuffered I/O so the Python wrapper can read progress in real-time.
    setbuf(stderr, NULL);
    setbuf(stdout, NULL);

    fprintf(stderr, "qwen3-asr-cli (Server Mode)\n");
    fprintf(stderr, "  Model: %s\n", params.model_path.c_str());
    if (!params.aligner_model_path.empty()) {
        fprintf(stderr, "  Aligner: %s\n", params.aligner_model_path.c_str());
    }
    fprintf(stderr, "  Mode: %s\n", params.transcribe_align_mode ? "pipeline" :
                                    params.align_mode ? "align" : "transcribe");
    fprintf(stderr, "\n");

    // Load models
    qwen3_asr::Qwen3ASR asr;
    qwen3_asr::ForcedAligner aligner;
    aligner.set_n_threads(params.n_threads);
    bool have_asr = false;
    bool have_aligner = false;

    if (params.transcribe_align_mode) {
        fprintf(stderr, "Loading ASR model...\n");
        if (!asr.load_model(params.model_path)) {
            fprintf(stderr, "Error (ASR): %s\n", asr.get_error().c_str());
            return 1;
        }
        have_asr = true;
        fprintf(stderr, "Loading Aligner model...\n");
        if (!aligner.load_model(params.aligner_model_path)) {
            fprintf(stderr, "Error (Aligner): %s\n", aligner.get_error().c_str());
            return 1;
        }
        have_aligner = true;
        // Load Korean dict if available
        {
            std::string dict_path = find_korean_dict(params.aligner_model_path);
            if (!dict_path.empty()) aligner.load_korean_dict(dict_path);
        }
    } else if (params.align_mode) {
        fprintf(stderr, "Loading Aligner model...\n");
        if (!aligner.load_model(params.model_path)) {
            fprintf(stderr, "Error: %s\n", aligner.get_error().c_str());
            return 1;
        }
        have_aligner = true;
        {
            std::string dict_path = find_korean_dict(params.model_path);
            if (!dict_path.empty()) aligner.load_korean_dict(dict_path);
        }
    } else {
        fprintf(stderr, "Loading ASR model...\n");
        if (!asr.load_model(params.model_path)) {
            fprintf(stderr, "Error: %s\n", asr.get_error().c_str());
            return 1;
        }
        have_asr = true;
    }

    fprintf(stderr, "Ready. Commands:\n");
    if (have_asr)  fprintf(stderr, "  /transcribe <audio> [lang]\n");
    if (have_aligner) fprintf(stderr, "  /align <audio> <text-or-@file> [lang]\n");
    if (have_aligner) fprintf(stderr, "  /encode <audio>\n");
    if (have_aligner) fprintf(stderr, "  /decode <session> <text-or-@file> [lang]\n");
    if (have_aligner) fprintf(stderr, "  /drop <session>\n");
    if (have_asr && have_aligner) fprintf(stderr, "  /pipeline <audio> [lang]\n");
    fprintf(stderr, "  /quit\n\n");

    // Encoded-audio sessions: bounded cache with a TTL. A client that never
    // decodes (ASR failure, timeout, dropped connection) must not be able to
    // grow this map without limit.
    struct encoded_session {
        qwen3_asr::fa_encoded_audio audio;
        std::chrono::steady_clock::time_point created;
    };
    constexpr size_t kMaxEncodedSessions = 64;
    constexpr double kEncodedSessionTtlSec = 300.0;
    std::map<std::string, encoded_session> encoded_sessions;
    int session_seq = 0;

    auto evict_encoded_sessions = [&](bool enforce_cap) {
        const auto now = std::chrono::steady_clock::now();
        size_t evicted = 0;
        for (auto it = encoded_sessions.begin(); it != encoded_sessions.end(); ) {
            const double age = std::chrono::duration<double>(now - it->second.created).count();
            if (age > kEncodedSessionTtlSec) {
                it = encoded_sessions.erase(it);
                ++evicted;
            } else {
                ++it;
            }
        }
        // Only make room when a new session is about to be inserted; doing this
        // on every command would shrink an idle cache for no reason.
        while (enforce_cap && encoded_sessions.size() >= kMaxEncodedSessions) {
            auto oldest = encoded_sessions.begin();
            for (auto it = encoded_sessions.begin(); it != encoded_sessions.end(); ++it) {
                if (it->second.created < oldest->second.created) oldest = it;
            }
            encoded_sessions.erase(oldest);
            ++evicted;
        }
        if (evicted > 0) {
            fprintf(stderr, "[fa] evicted %zu encoded session(s), %zu left\n",
                evicted, encoded_sessions.size());
        }
    };

    std::string line;
    while (true) {
        fprintf(stderr, "> ");
        if (!std::getline(std::cin, line)) break; // EOF
        if (line.empty()) continue;

        // Parse command
        size_t sp = line.find(' ');
        std::string cmd = (sp != std::string::npos) ? line.substr(0, sp) : line;
        std::string args = (sp != std::string::npos) ? line.substr(sp + 1) : "";

        // Trim
        while (!args.empty() && args.front() == ' ') args.erase(0, 1);

        // Drop stale encoded sessions even when no new /encode arrives.
        evict_encoded_sessions(false);

        if (cmd == "/quit" || cmd == "/exit") {
            fprintf(stderr, "Shutting down.\n");
            break;
        }

        if (cmd == "/transcribe" && have_asr) {
            // /transcribe <audio> [lang]
            size_t p = args.find(' ');
            std::string audio = (p != std::string::npos) ? args.substr(0, p) : args;
            std::string lang = (p != std::string::npos) ? args.substr(p + 1) : "";

            qwen3_asr::transcribe_params tp;
            tp.max_tokens = params.max_tokens;
            tp.n_threads = params.n_threads;
            if (!lang.empty()) tp.language = lang;
            tp.print_timing = params.print_timing;

            auto r = asr.transcribe(audio, tp);

            // Output JSON line
            fprintf(stdout, "{\"type\":\"transcribe\",\"success\":%s,\"text\":\"%s\",\"t_mel_ms\":%lld,\"t_encode_ms\":%lld,\"t_decode_ms\":%lld,\"t_total_ms\":%lld}\n",
                r.success ? "true" : "false",
                escape_json_string(r.text).c_str(),
                (long long)r.t_mel_ms, (long long)r.t_encode_ms,
                (long long)r.t_decode_ms, (long long)r.t_total_ms);
            fflush(stdout);

        } else if (cmd == "/align" && have_aligner) {
            // /align <audio> <text-or-@file> [lang]
            size_t p1 = args.find(' ');
            if (p1 == std::string::npos) {
                fprintf(stderr, "Error: /align requires <audio> and <text>\n");
                continue;
            }
            std::string audio = args.substr(0, p1);
            std::string rest = args.substr(p1 + 1);
            size_t p2 = rest.find(' ');
            std::string text_arg = (p2 != std::string::npos) ? rest.substr(0, p2) : rest;
            std::string lang = (p2 != std::string::npos) ? rest.substr(p2 + 1) : "";

            // Resolve text: literal or @file
            std::string text;
            if (!text_arg.empty() && text_arg[0] == '@') {
                std::string fpath = text_arg.substr(1);
                std::ifstream tf(fpath);
                if (!tf) {
                    fprintf(stderr, "Error: Cannot open text file: %s\n", fpath.c_str());
                    continue;
                }
                text.assign(std::istreambuf_iterator<char>(tf),
                            std::istreambuf_iterator<char>());
                while (!text.empty() && (text.back() == '\n' || text.back() == '\r'))
                    text.pop_back();
            } else {
                text = text_arg;
            }

            auto r = aligner.align(audio, text, lang);

            fprintf(stdout, "{\"type\":\"align\",\"success\":%s,\"words\":[",
                r.success ? "true" : "false");
            for (size_t i = 0; i < r.words.size(); ++i) {
                if (i > 0) fprintf(stdout, ",");
                fprintf(stdout, "{\"word\":\"%s\",\"start\":%.3f,\"end\":%.3f}",
                    escape_json_string(r.words[i].word).c_str(),
                    r.words[i].start, r.words[i].end);
            }
            fprintf(stdout, "],\"t_mel_ms\":%lld,\"t_encode_ms\":%lld,\"t_decode_ms\":%lld,\"t_total_ms\":%lld}\n",
                (long long)r.t_mel_ms, (long long)r.t_encode_ms,
                (long long)r.t_decode_ms, (long long)r.t_total_ms);
            fflush(stdout);
            if (have_aligner) aligner.clear_kv_cache();

        } else if (cmd == "/encode" && have_aligner) {
            std::string audio = args;
            while (!audio.empty() && audio.back() == ' ') audio.pop_back();

            qwen3_asr::fa_encoded_audio enc;
            if (!aligner.encode_file(audio, enc)) {
                fprintf(stdout, "{\"type\":\"encode\",\"success\":false,\"error\":\"%s\"}\n",
                    escape_json_string(aligner.get_error()).c_str());
                fflush(stdout);
                continue;
            }

            std::string sid = "enc_" + std::to_string(++session_seq);
            int32_t n_audio_frames = enc.n_audio_frames;
            int32_t n_mel_frames = enc.n_mel_frames;
            float audio_duration = enc.audio_duration;
            int64_t t_mel_ms = enc.t_mel_ms;
            int64_t t_encode_ms = enc.t_encode_ms;

            evict_encoded_sessions(true);
            encoded_sessions[sid] = encoded_session{std::move(enc), std::chrono::steady_clock::now()};
            fprintf(stdout, "{\"type\":\"encode\",\"success\":true,\"session\":\"%s\",\"n_audio_frames\":%d,\"n_mel_frames\":%d,\"audio_duration\":%.3f,\"t_mel_ms\":%lld,\"t_encode_ms\":%lld}\n",
                sid.c_str(), n_audio_frames, n_mel_frames, audio_duration,
                (long long) t_mel_ms, (long long) t_encode_ms);
            fflush(stdout);

        } else if (cmd == "/decode" && have_aligner) {
            size_t p1 = args.find(' ');
            if (p1 == std::string::npos) {
                fprintf(stdout, "{\"type\":\"decode\",\"success\":false,\"error\":\"missing session/text\"}\n");
                fflush(stdout);
                continue;
            }
            std::string sid = args.substr(0, p1);
            std::string rest = args.substr(p1 + 1);
            size_t p2 = rest.find(' ');
            std::string text_arg = (p2 != std::string::npos) ? rest.substr(0, p2) : rest;
            std::string lang = (p2 != std::string::npos) ? rest.substr(p2 + 1) : "";

            auto it = encoded_sessions.find(sid);
            if (it == encoded_sessions.end()) {
                fprintf(stdout, "{\"type\":\"decode\",\"success\":false,\"error\":\"unknown session\"}\n");
                fflush(stdout);
                continue;
            }

            std::string text;
            if (!text_arg.empty() && text_arg[0] == '@') {
                std::string fpath = text_arg.substr(1);
                std::ifstream tf(fpath);
                if (!tf) {
                    fprintf(stdout, "{\"type\":\"decode\",\"success\":false,\"error\":\"cannot open text file\"}\n");
                    fflush(stdout);
                    continue;
                }
                text.assign(std::istreambuf_iterator<char>(tf), std::istreambuf_iterator<char>());
                while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
            } else {
                text = text_arg;
            }

            qwen3_asr::alignment_result r;
            aligner.decode_features(it->second.audio, text, lang, r);
            encoded_sessions.erase(it);

            fprintf(stdout, "{\"type\":\"decode\",\"success\":%s,\"session\":\"%s\",\"words\":[",
                r.success ? "true" : "false", sid.c_str());
            for (size_t i = 0; i < r.words.size(); ++i) {
                if (i > 0) fprintf(stdout, ",");
                fprintf(stdout, "{\"word\":\"%s\",\"start\":%.3f,\"end\":%.3f}",
                    escape_json_string(r.words[i].word).c_str(), r.words[i].start, r.words[i].end);
            }
            fprintf(stdout, "],\"t_mel_ms\":%lld,\"t_encode_ms\":%lld,\"t_decode_ms\":%lld,\"t_total_ms\":%lld}\n",
                (long long) r.t_mel_ms, (long long) r.t_encode_ms,
                (long long) r.t_decode_ms, (long long) r.t_total_ms);
            fflush(stdout);
            aligner.clear_kv_cache();

        } else if (cmd == "/drop" && have_aligner) {
            // /drop <session> - release an encoded session that will not be decoded
            std::string sid = args;
            while (!sid.empty() && sid.back() == ' ') sid.pop_back();

            auto it = encoded_sessions.find(sid);
            const bool found = (it != encoded_sessions.end());
            if (found) encoded_sessions.erase(it);

            fprintf(stdout, "{\"type\":\"drop\",\"success\":%s,\"session\":\"%s\"}\n",
                found ? "true" : "false", escape_json_string(sid).c_str());
            fflush(stdout);

        } else if (cmd == "/pipeline" && have_asr && have_aligner) {
            // /pipeline <audio> [lang]
            size_t p = args.find(' ');
            std::string audio = (p != std::string::npos) ? args.substr(0, p) : args;
            std::string lang = (p != std::string::npos) ? args.substr(p + 1) : "";

            // Step 1: ASR
            qwen3_asr::transcribe_params tp;
            tp.max_tokens = params.max_tokens;
            tp.n_threads = params.n_threads;
            if (!lang.empty()) tp.language = lang;
            auto asr_r = asr.transcribe(audio, tp);
            if (!asr_r.success) {
                fprintf(stdout, "{\"type\":\"pipeline\",\"success\":false,\"error\":\"%s\"}\n",
                    escape_json_string(asr_r.error_msg).c_str());
                fflush(stdout);
                if (have_aligner) aligner.clear_kv_cache();
                continue;
            }

            // Step 2: Extract transcript + detect language
            std::string detected_lang = detect_language(asr_r.text);
            std::string align_lang = lang.empty() ? detected_lang : lang;
            std::string transcript = extract_transcript(asr_r.text);

            // Step 3: FA
            auto fa_r = aligner.align(audio, transcript, align_lang);

            // Output combined JSON
            fprintf(stdout, "{\"type\":\"pipeline\",\"success\":%s,\"asr_text\":\"%s\",\"language\":\"%s\",\"words\":[",
                fa_r.success ? "true" : "false",
                escape_json_string(transcript).c_str(),
                escape_json_string(align_lang).c_str());
            for (size_t i = 0; i < fa_r.words.size(); ++i) {
                if (i > 0) fprintf(stdout, ",");
                fprintf(stdout, "{\"word\":\"%s\",\"start\":%.3f,\"end\":%.3f}",
                    escape_json_string(fa_r.words[i].word).c_str(),
                    fa_r.words[i].start, fa_r.words[i].end);
            }
            fprintf(stdout, "],\"asr_t_ms\":%lld,\"fa_t_ms\":%lld,\"total_t_ms\":%lld}\n",
                (long long)asr_r.t_total_ms, (long long)fa_r.t_total_ms,
                (long long)(asr_r.t_total_ms + fa_r.t_total_ms));
            fflush(stdout);
            if (have_aligner) aligner.clear_kv_cache();

        } else {
            fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        }
    }

    return 0;
}

static void ggml_log_callback_quiet(enum ggml_log_level level, const char * text, void * user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    ggml_log_set(ggml_log_callback_quiet, nullptr);

    cli_params params;
    
    if (!parse_args(argc, argv, params)) {
        fprintf(stderr, "\n");
        print_usage(argv[0]);
        return 1;
    }
    
    if (params.server_mode) {
        return run_server(params);
    }

    if (params.transcribe_align_mode) {
        return run_transcribe_and_align(params);
    }

    if (params.align_mode) {
        return run_alignment(params);
    } else {
        return run_transcription(params);
    }
}
