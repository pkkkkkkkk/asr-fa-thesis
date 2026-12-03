#!/usr/bin/env python3
"""Apply Linux 32-byte alignment fix to qwen3-asr-cpp.

Problem: ggml_backend_cpu_buffer_from_ptr requires 32-byte aligned pointers
(TENSOR_ALIGNMENT=32), but glibc malloc only guarantees 16-byte alignment.
Windows MSVC/MinGW new[] happens to return 32-byte aligned memory, so this
bug only manifests on Linux (SIGABRT at startup).

Fix: new uint8_t[file_size] -> aligned_alloc(64, file_size)
     delete[] -> free()
     std::vector<uint8_t> compute_meta -> uint8_t* + aligned_alloc

Run from the qwen3-asr-cpp source root:
    python3 apply_linux_fix.py
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

def patch_file(relpath, replacements):
    """Apply exact-string replacements with assertion that each one hits."""
    path = os.path.join(ROOT, relpath)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        src = f.read()
    for old, new in replacements:
        if src.count(old) < 1:
            print(f"[FAIL] {relpath}: pattern not found (count={src.count(old)}):")
            print(f"  {old[:100]!r}")
            sys.exit(1)
        n = src.count(old)
        src = src.replace(old, new)
        if n > 1:
            print(f"  [note] replaced {n} occurrences of: {old[:60]!r}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] patched {relpath} ({len(replacements)} replacements)")


# ---------- forced_aligner.h ----------
patch_file("src/forced_aligner.h", [
    (
        "    std::vector<uint8_t> compute_meta;\n",
        "    uint8_t * compute_meta = nullptr;\n"
        "    size_t compute_meta_size = 0;\n",
    ),
])

# ---------- text_decoder.h ----------
patch_file("src/text_decoder.h", [
    (
        "    std::vector<uint8_t> compute_meta;\n",
        "    uint8_t * compute_meta = nullptr;\n"
        "    size_t compute_meta_size = 0;\n",
    ),
])

# ---------- forced_aligner.cpp ----------
patch_file("src/forced_aligner.cpp", [
    # destructor: free compute_meta
    (
        "ForcedAligner::~ForcedAligner() {\n"
        "    free_kv_cache();\n",
        "ForcedAligner::~ForcedAligner() {\n"
        "    free(state_.compute_meta);\n"
        "    free_kv_cache();\n",
    ),
    # compute_meta allocation (in init_backend / load path)
    (
        "    state_.compute_meta.resize(ggml_tensor_overhead() * QWEN3_FA_MAX_NODES + ggml_graph_overhead());\n",
        "    state_.compute_meta_size = ggml_tensor_overhead() * QWEN3_FA_MAX_NODES + ggml_graph_overhead();\n"
        "    state_.compute_meta = (uint8_t *) aligned_alloc(64, state_.compute_meta_size);\n",
    ),
    # file read allocation
    (
        "    uint8_t * file_data = new uint8_t[file_size];\n",
        "    uint8_t * file_data = (uint8_t *) aligned_alloc(64, file_size);\n",
    ),
    # error-path frees (two occurrences, exact strings)
    (
        "        delete[] file_data;\n"
        "        return false;\n"
        "    }\n"
        "    file.close();\n",
        "        free(file_data);\n"
        "        return false;\n"
        "    }\n"
        "    file.close();\n",
    ),
    (
        "        error_msg_ = \"Failed to create buffer from file data\";\n"
        "        delete[] file_data;\n",
        "        error_msg_ = \"Failed to create buffer from file data\";\n"
        "        free(file_data);\n",
    ),
    # ggml_init_params usage (two occurrences)
    (
        "        /*.mem_size   =*/ state_.compute_meta.size(),\n"
        "        /*.mem_buffer =*/ state_.compute_meta.data(),\n",
        "        /*.mem_size   =*/ state_.compute_meta_size,\n"
        "        /*.mem_buffer =*/ state_.compute_meta,\n",
    ),
    # model free (mmap_addr is aligned_alloc'd file_data)
    (
        "        delete[] (uint8_t *)model.mmap_addr;\n",
        "        free(model.mmap_addr);\n",
    ),
])

# ---------- text_decoder.cpp ----------
patch_file("src/text_decoder.cpp", [
    (
        "TextDecoder::~TextDecoder() {\n"
        "    free_kv_cache(state_.cache);\n",
        "TextDecoder::~TextDecoder() {\n"
        "    free(state_.compute_meta);\n"
        "    free_kv_cache(state_.cache);\n",
    ),
    (
        "    state_.compute_meta.resize(ggml_tensor_overhead() * QWEN3_ASR_MAX_NODES + ggml_graph_overhead());\n",
        "    state_.compute_meta_size = ggml_tensor_overhead() * QWEN3_ASR_MAX_NODES + ggml_graph_overhead();\n"
        "    state_.compute_meta = (uint8_t *) aligned_alloc(64, state_.compute_meta_size);\n",
    ),
    (
        "    uint8_t * file_data = new uint8_t[file_size];\n",
        "    uint8_t * file_data = (uint8_t *) aligned_alloc(64, file_size);\n",
    ),
    (
        "        delete[] file_data;\n"
        "        return false;\n"
        "    }\n"
        "    file.close();\n",
        "        free(file_data);\n"
        "        return false;\n"
        "    }\n"
        "    file.close();\n",
    ),
    (
        "        error_msg_ = \"Failed to create buffer from file data\";\n"
        "        delete[] file_data;\n",
        "        error_msg_ = \"Failed to create buffer from file data\";\n"
        "        free(file_data);\n",
    ),
    (
        "        /*.mem_size   =*/ state_.compute_meta.size(),\n"
        "        /*.mem_buffer =*/ state_.compute_meta.data(),\n",
        "        /*.mem_size   =*/ state_.compute_meta_size,\n"
        "        /*.mem_buffer =*/ state_.compute_meta,\n",
    ),
    (
        "        delete[] (uint8_t *)model.mmap_addr;\n",
        "        free(model.mmap_addr);\n",
    ),
])

# ---------- gguf_loader.cpp ----------
patch_file("src/gguf_loader.cpp", [
    (
        "    uint8_t * file_data = new uint8_t[file_size];\n",
        "    uint8_t * file_data = (uint8_t *) aligned_alloc(64, file_size);\n",
    ),
    (
        "        delete[] file_data;\n"
        "        return false;\n"
        "    }\n"
        "    file.close();\n",
        "        free(file_data);\n"
        "        return false;\n"
        "    }\n"
        "    file.close();\n",
    ),
    (
        "        error_msg_ = \"Failed to create buffer from file data\";\n"
        "        delete[] file_data;\n",
        "        error_msg_ = \"Failed to create buffer from file data\";\n"
        "        free(file_data);\n",
    ),
    (
        "        delete[] (uint8_t *)model.mmap_addr;\n",
        "        free(model.mmap_addr);\n",
    ),
])

print("\nAll patches applied successfully.")
print("NOTE: these changes are Linux-only (server-side). Local Windows sources untouched.")
