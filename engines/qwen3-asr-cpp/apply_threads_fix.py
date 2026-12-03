#!/usr/bin/env python3
"""Enable multithreading for ForcedAligner (qwen3-asr-cpp).

Problem: forced_aligner.cpp never sets CPU thread count on the ggml backend,
so all graph computes use the default 4 threads regardless of -t.

Fix: add set_n_threads() to ForcedAligner, call ggml_backend_cpu_set_n_threads
in init_backend, and wire params.n_threads from main.cpp (all 3 creation sites).

Run from the qwen3-asr-cpp source root:
    python3 apply_threads_fix.py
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
            print(f"  {old[:100]!r}")
            sys.exit(1)
        src = src.replace(old, new)
        if n > 1:
            print(f"  [note] replaced {n} occurrences of: {old[:60]!r}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] patched {relpath} ({len(replacements)} replacements)")

# ---------- forced_aligner.h ----------
patch_file("src/forced_aligner.h", [
    # public: setter before load_model
    (
        "    // Load model from GGUF file\n"
        "    bool load_model(const std::string & model_path);\n",
        "    // Set CPU threads for ggml backend (must be called before load_model)\n"
        "    void set_n_threads(int32_t n) { n_threads_ = n; }\n"
        "    \n"
        "    // Load model from GGUF file\n"
        "    bool load_model(const std::string & model_path);\n",
    ),
    # private: member
    (
        "    bool model_loaded_ = false;\n"
        "    std::string error_msg_;\n",
        "    int32_t n_threads_ = 4;\n"
        "    bool model_loaded_ = false;\n"
        "    std::string error_msg_;\n",
    ),
])

# ---------- forced_aligner.cpp ----------
patch_file("src/forced_aligner.cpp", [
    # include ggml-cpu.h for ggml_backend_cpu_set_n_threads
    (
        '#include "forced_aligner.h"\n'
        '#include "mel_spectrogram.h"\n',
        '#include "forced_aligner.h"\n'
        '#include "mel_spectrogram.h"\n'
        '#include "ggml-cpu.h"\n',
    ),
    (
        "    state_.backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);\n"
        "    if (!state_.backend_cpu) {\n"
        "        error_msg_ = \"Failed to initialize CPU backend\";\n"
        "        return false;\n"
        "    }\n"
        "\n"
        "    state_.backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);\n",
        "    state_.backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);\n"
        "    if (!state_.backend_cpu) {\n"
        "        error_msg_ = \"Failed to initialize CPU backend\";\n"
        "        return false;\n"
        "    }\n"
        "\n"
        "    // Enable multithreading on the CPU backend (default was 4 threads)\n"
        "    ggml_backend_cpu_set_n_threads(state_.backend_cpu, n_threads_);\n"
        "\n"
        "    state_.backend_gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);\n",
    ),
])

# ---------- main.cpp (3 creation sites) ----------
patch_file("src/main.cpp", [
    # Site 1: --align mode
    (
        "    qwen3_asr::ForcedAligner aligner;\n"
        "    \n"
        "    if (!aligner.load_model(params.model_path)) {\n",
        "    qwen3_asr::ForcedAligner aligner;\n"
        "    aligner.set_n_threads(params.n_threads);\n"
        "    \n"
        "    if (!aligner.load_model(params.model_path)) {\n",
    ),
    # Site 2: --transcribe-align mode
    (
        "    qwen3_asr::ForcedAligner aligner;\n"
        "    if (!aligner.load_model(params.aligner_model_path)) {\n",
        "    qwen3_asr::ForcedAligner aligner;\n"
        "    aligner.set_n_threads(params.n_threads);\n"
        "    if (!aligner.load_model(params.aligner_model_path)) {\n",
    ),
    # Site 3: --server mode
    (
        "    qwen3_asr::Qwen3ASR asr;\n"
        "    qwen3_asr::ForcedAligner aligner;\n"
        "    bool have_asr = false;\n",
        "    qwen3_asr::Qwen3ASR asr;\n"
        "    qwen3_asr::ForcedAligner aligner;\n"
        "    aligner.set_n_threads(params.n_threads);\n"
        "    bool have_asr = false;\n",
    ),
])

print("\nAll thread patches applied successfully.")
