#!/usr/bin/env python3
"""Temporary profiler instrumentation for FA encode/decode (FA_PROFILE env).

Measures build (graph construction) / alloc (sched alloc + input fill) /
compute (sched compute) split. Prints to stderr when FA_PROFILE=1.
Run from qwen3-asr-cpp source root, build to a SEPARATE dir, then restore.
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
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] patched {relpath} ({len(replacements)} replacements)")

PROF = r'''
// ==== temporary profiler (FA_PROFILE=1 to enable) ====
#include <chrono>
static thread_local int    prof_stage = 0;    // 0=build 1=alloc 2=compute
static thread_local uint64_t prof_phase_t = 0;
static thread_local uint64_t prof_build_us = 0;
static thread_local uint64_t prof_alloc_us = 0;
static thread_local uint64_t prof_compute_us = 0;
static inline uint64_t prof_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline void prof_start() {
    prof_stage = 0; prof_phase_t = prof_now_us();
    prof_build_us = prof_alloc_us = prof_compute_us = 0;
}
static inline void prof_switch(int stage) {
    uint64_t now = prof_now_us();
    if (prof_stage == 0) prof_build_us += now - prof_phase_t;
    else if (prof_stage == 1) prof_alloc_us += now - prof_phase_t;
    else prof_compute_us += now - prof_phase_t;
    prof_stage = stage; prof_phase_t = now;
}
static inline void prof_report(const char * tag) {
    if (!getenv("FA_PROFILE")) return;
    uint64_t now = prof_now_us();
    if (prof_stage == 1) prof_alloc_us += now - prof_phase_t;
    else prof_compute_us += now - prof_phase_t;
    fprintf(stderr, "[FA_PROF] %s build=%lluus alloc=%lluus compute=%lluus total=%lluus\n",
            tag, (unsigned long long)prof_build_us, (unsigned long long)prof_alloc_us,
            (unsigned long long)prof_compute_us,
            (unsigned long long)(prof_build_us + prof_alloc_us + prof_compute_us));
}
'''

patch_file("src/forced_aligner.cpp", [
    # 1. includes
    (
        "#include <cstdio>\n"
        "#include <cstring>\n",
        "#include <cstdio>\n"
        "#include <cstring>\n"
        "#include <cstdlib>\n",
    ),
    # 2. profiler helpers after get_time_ms
    (
        "static int64_t get_time_ms() {\n"
        "    return std::chrono::duration_cast<std::chrono::milliseconds>(\n"
        "        std::chrono::steady_clock::now().time_since_epoch()).count();\n"
        "}\n",
        "static int64_t get_time_ms() {\n"
        "    return std::chrono::duration_cast<std::chrono::milliseconds>(\n"
        "        std::chrono::steady_clock::now().time_since_epoch()).count();\n"
        "}\n"
        + PROF,
    ),
    # 3. encode_audio entry
    (
        "bool ForcedAligner::encode_audio(const float * mel_data, int n_mel, int n_frames,\n"
        "                                  std::vector<float> & output) {\n"
        "    const auto & hp = model_.hparams;\n",
        "bool ForcedAligner::encode_audio(const float * mel_data, int n_mel, int n_frames,\n"
        "                                  std::vector<float> & output) {\n"
        "    prof_start();\n"
        "    const auto & hp = model_.hparams;\n",
    ),
    # 4. encode graph1 alloc
    (
        "    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {\n"
        "        error_msg_ = \"Failed to allocate conv graph\";\n",
        "    prof_switch(1);\n"
        "    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {\n"
        "        error_msg_ = \"Failed to allocate conv graph\";\n",
    ),
    # 5. encode graph1 compute
    (
        "    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {\n"
        "        error_msg_ = \"Failed to compute conv graph\";\n",
        "    prof_switch(2);\n"
        "    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {\n"
        "        error_msg_ = \"Failed to compute conv graph\";\n",
    ),
    # 6. encode graph2 build start (after graph1 teardown)
    (
        "    ggml_backend_sched_reset(state_.sched);\n"
        "    ggml_free(ctx0);\n"
        "\n"
        "    std::vector<float> pos_emb_data(max_out_w * n_state);\n",
        "    ggml_backend_sched_reset(state_.sched);\n"
        "    ggml_free(ctx0);\n"
        "    prof_switch(0);\n"
        "    std::vector<float> pos_emb_data(max_out_w * n_state);\n",
    ),
    # 7. encode graph2 alloc
    (
        "    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {\n"
        "        error_msg_ = \"Failed to allocate transformer graph\";\n",
        "    prof_switch(1);\n"
        "    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {\n"
        "        error_msg_ = \"Failed to allocate transformer graph\";\n",
    ),
    # 8. encode graph2 compute
    (
        "    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {\n"
        "        error_msg_ = \"Failed to compute transformer graph\";\n",
        "    prof_switch(2);\n"
        "    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {\n"
        "        error_msg_ = \"Failed to compute transformer graph\";\n",
    ),
    # 9. encode tail report
    (
        "    ggml_backend_tensor_get(audio_out, output.data(), 0, out_n_ctx * out_n_state * sizeof(float));\n"
        "\n"
        "    ggml_backend_sched_reset(state_.sched);\n"
        "    ggml_free(ctx0);\n"
        "\n"
        "    return true;\n"
        "}\n",
        "    ggml_backend_tensor_get(audio_out, output.data(), 0, out_n_ctx * out_n_state * sizeof(float));\n"
        "\n"
        "    ggml_backend_sched_reset(state_.sched);\n"
        "    ggml_free(ctx0);\n"
        "    prof_report(\"encode\");\n"
        "    return true;\n"
        "}\n",
    ),
    # 10. forward_decoder entry
    (
        "bool ForcedAligner::forward_decoder(\n"
        "    const int32_t * tokens, int32_t n_tokens,\n"
        "    const float * audio_embd, int32_t n_audio,\n"
        "    int32_t audio_start_pos,\n"
        "    std::vector<float> & output) {\n"
        "    \n"
        "    if (!model_.ctx) {\n",
        "bool ForcedAligner::forward_decoder(\n"
        "    const int32_t * tokens, int32_t n_tokens,\n"
        "    const float * audio_embd, int32_t n_audio,\n"
        "    int32_t audio_start_pos,\n"
        "    std::vector<float> & output) {\n"
        "    \n"
        "    prof_start();\n"
        "    if (!model_.ctx) {\n",
    ),
    # 11. decode alloc
    (
        "    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {\n"
        "        error_msg_ = \"Failed to allocate graph\";\n",
        "    prof_switch(1);\n"
        "    if (!ggml_backend_sched_alloc_graph(state_.sched, gf)) {\n"
        "        error_msg_ = \"Failed to allocate graph\";\n",
    ),
    # 12. decode compute
    (
        "    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {\n"
        "        error_msg_ = \"Failed to compute graph\";\n",
        "    prof_switch(2);\n"
        "    if (ggml_backend_sched_graph_compute(state_.sched, gf) != GGML_STATUS_SUCCESS) {\n"
        "        error_msg_ = \"Failed to compute graph\";\n",
    ),
    # 13. decode tail report
    (
        "    ggml_backend_tensor_get(logits, output.data(), 0, output.size() * sizeof(float));\n"
        "    \n"
        "    ggml_backend_sched_reset(state_.sched);\n"
        "    \n"
        "    return true;\n"
        "}\n",
        "    ggml_backend_tensor_get(logits, output.data(), 0, output.size() * sizeof(float));\n"
        "    \n"
        "    ggml_backend_sched_reset(state_.sched);\n"
        "    \n"
        "    prof_report(\"decode\");\n"
        "    return true;\n"
        "}\n",
    ),
])

print("\nProfiler instrumentation applied (temporary). Build to a SEPARATE dir, then restore src.")
