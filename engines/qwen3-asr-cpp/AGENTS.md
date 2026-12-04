# AGENTS.md

## Project Overview

qwen3-asr.cpp is a C++ GGML implementation of Qwen3-ASR and Qwen3-ForcedAligner.
It performs speech recognition and forced alignment with word-level timestamps.

In this thesis, this directory supplies the FA engine on Linux with CPU/Vulkan
backends. ASR is served by the sibling `engines/llama.cpp` engine. The standalone
ASR and combined modes below are inherited library capabilities, not the active
thesis pipeline. Chinese alignment units are currently characters inserted by
the Python pipeline's `segment_chinese()`.

The top-level repository tracks this engine and its vendored GGML source as
ordinary files. Do not initialize nested Git repositories or submodules here.

## Architecture

### Core Components

- `src/main.cpp` — CLI entry point, mode dispatch (transcription, alignment, combined)
- `src/qwen3_asr.cpp/h` — High-level ASR orchestration (mel → encoder → decoder)
- `src/forced_aligner.cpp/h` — Forced aligner (separate encoder + decoder, chunked convolution, BPE tokenizer, Korean word splitting)
- `src/text_decoder.cpp/h` — Standalone ASR text decoder with KV cache, flash attention and RoPE
- `src/audio_encoder.cpp/h` — GGML audio encoder for standalone ASR; active FA encoding is in `forced_aligner.cpp`
- `src/mel_spectrogram.cpp/h` — Platform-specific mel computation; Linux FA currently uses single-thread double FFT
- `src/audio_injection.cpp/h` — Audio embedding injection into token sequence
- `src/gguf_loader.cpp/h` — GGUF model file loading with mmap

### Model Architecture

**Standalone ASR**: Convolutional audio encoder and text decoder. Read the actual
GGUF metadata and implementation for model dimensions; this is separate from
the thesis's Qwen3-ASR 1.7B model running in llama.cpp.

**Forced aligner encoder**: 3x Conv2d stride=2 -> 480 channels -> linear 1024,
followed by a 24-layer transformer for the deployed 0.6B model. Convolution
uses 100-mel-frame chunks and resets positional embeddings within each chunk;
the transformer attention spans the whole valid audio to match the CPU eager
reference. Convolution chunk boundaries are not attention-window boundaries.

**Forced aligner classification forward**: Qwen-based text blocks with CAUSAL
attention and a separate 5000-class timestamp head (80 ms per class). All input
tokens are known; FA computes the timestamp logits in one forward pass rather
than generating text autoregressively. Dimensions and token IDs come from the
loaded GGUF and `forced_aligner_hparams`.

### Key Design Decisions

- **GGML tensor library** for the C++ FA path; ONNX/NPU experiments are separate project tools
- **CPU/Vulkan placement** controlled by `FA_COMPUTE_MODE=cpu|gpu_encoder|gpu_decoder|both`; default `both` places the encoder and classification forward on GPU
- **Backend buffer ownership** must follow the loader and schedulers; the Vulkan path includes explicit uploads/readbacks, so do not assume GPU zero-copy from field names or shared physical memory
- **Precision gates** on the classification-head matrix multiplication and attention must be preserved unless a deliberate, validated change requires otherwise
- **Flash attention** (`ggml_flash_attn_ext`) is used in the FA classification forward; preserve its layout, mask-type and precision requirements
- **Separate timestamp head** in FA; do not replace it with ASR vocabulary projection or assume standalone ASR weight tying applies to it
- **Korean word splitting** ported from soynlp LTokenizer with bundled dictionary

### Build System

- CMake and C++17; use the project's configured Linux/Vulkan toolchain
- GGML is vendored at `./ggml` and tracked by the top-level repository; no submodule initialization is needed
- Metal/Accelerate remain Apple-specific code paths, not the current server configuration
- From the thesis repository root, use `bash scripts/build.sh --dry-run` to inspect the command and `bash scripts/build.sh` for a bounded build
- Do not replace the bounded build entrypoint with an unrestricted `-j$(nproc)` or a macOS `sysctl` command; current budgets are defined by the build script

### Testing

- **Documentation-only changes**: check the relevant source and diff; do not load models or run benchmarks
- **Path/protocol/session changes**: use the project's synthetic stub check, `python3 scripts/check_migration.py`, from the repository root when applicable
- **FA inference changes**: compare fixed audio, transcript and segmentation against the established reference; distinguish device consistency from human-reference boundary accuracy
- **Real recordings/transcripts**: use only the current authorized server-local scope; return only permitted timing, resources and aggregate consistency data
- **Runtime entrypoints**: use project configuration and launch/experiment scripts; inherited standalone ASR/combined CLI modes are not default pipeline tests
- **Audio format**: FA expects 16kHz mono WAV; the pipeline normalizes supported PCM WAV inputs before FA

### Conventions

- **Namespace**: `qwen3_asr::`
- **Error handling**: bool return + error_msg_ member
- **Timing**: `QWEN3_TIMER_SCOPED("name")` macros from `src/timing.h`
- **Memory**: RAII with explicit cleanup in destructors; preserve CPU/GPU buffer ownership and match cleanup to the actual allocator/loader
- **Tensor naming**: follows HuggingFace naming convention for weight mapping

### Important Caveats

- The forced aligner decoder MUST use causal attention (model was trained with `self_attn.is_causal: True`)
- The FA encoder uses full-audio transformer attention to match the CPU eager reference; do not restore the old 104-frame block-diagonal mask
- FA `align()` / `encode_file()` call mel with `n_threads=1` and use double FFT on Linux; `-t` controls GGML CPU backend threads, not mel threads
- Preserve official Slaney filter selection, floor-based feature-length calculation and the audio-pad/frame consistency guards
- `encode_file()` / `decode_features()` and CLI `/encode` / `/decode` / `/drop` support overlap with ASR; `/decode` consumes the session and failures must release unused sessions
- Korean word splitting requires `assets/korean_dict_jieba.dict` — auto-discovered relative to model/executable
- The ASR output text starts with "language <Name>" prefix (e.g. "language Korean...") which must be stripped before alignment
- Read special token IDs from the loaded model's hparams/token mapping instead of assuming another checkpoint's constants

## Performance Notes

The following is an inherited upstream historical benchmark on 92-second Korean
audio, Apple M2 Pro. It is not a measurement of this Linux/Vulkan thesis build
and must not be used to claim current latency, memory use or speedup:
- Mel spectrogram: 98 ms
- Audio encoding: 715 ms
- Text decoding: 4,194 ms (323 tokens)
- Total ASR: 5,007 ms
- Forced alignment: 12,998 ms (183 words)
- Combined: 18,005 ms

Memory: ~247 MB RSS, ~294 MB Metal

## Development Guidelines

### When Adding Features

1. **Maintain compatibility** with the vendored GGML API
2. **Profile before optimizing** using `QWEN3_ASR_TIMING` build flag
3. **Follow existing patterns** for error handling and memory management
4. **Choose validation for the affected behavior**; real-audio validation follows the authorization and reference rules above
5. **Measure affected hot paths when needed**, including end-to-end latency and resources; synthetic stub success does not prove model accuracy or performance

### Common Pitfalls

- Preserve GGUF tensor offsets, data-buffer lifetimes and backend-specific ownership; do not infer the allocation strategy from a `mmap`-named field
- Don't change tensor layout without updating GGUF conversion script
- Flash attention requires contiguous memory layout
- Korean dictionary must be UTF-8 encoded
- Audio must be 16kHz mono PCM (conversion required otherwise)

### File Organization

- Headers (`.h`) contain public API and documentation
- Implementation (`.cpp`) contains internal logic
- Test files (`test_*.cpp`) demonstrate usage and verify correctness
- Timing macros only active when `QWEN3_ASR_TIMING` defined

## Contributing

When making changes:
1. Run checks appropriate to the change; documentation-only edits do not require model execution
2. Add targeted checks for new behavior when needed
3. Update AGENTS.md if architecture changes
4. Document any new conventions or caveats
5. Measure relevant performance changes on the Linux CPU/Vulkan target under the project's resource and single-instance rules

## Resources

- [GGML Documentation](https://github.com/ggerganov/ggml)
- [Qwen3-ASR HuggingFace](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)
- [Qwen3-ForcedAligner HuggingFace](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)
- Korean dictionary: 17,968 words from soynlp corpus
