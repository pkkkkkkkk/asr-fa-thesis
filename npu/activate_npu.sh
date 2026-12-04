#!/usr/bin/env bash
# Source this file. Reuse the existing userspace runtime, without global edits.
THESIS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export THESIS_ROOT
export GGUF_PY_PATH="$THESIS_ROOT/engines/llama.cpp/gguf-py"
NPU_RUNTIME_ROOT="$(python3 "$THESIS_ROOT/scripts/project_config.py" --path npu_runtime_root)"
THESIS_NPU_WORK_DIR="$(python3 "$THESIS_ROOT/scripts/project_config.py" --path npu_work_dir)"
export NPU_RUNTIME_ROOT THESIS_NPU_WORK_DIR
if [ ! -f "$NPU_RUNTIME_ROOT/ryzen-1.9.0-venv/bin/activate" ]; then
    printf 'Configured NPU runtime is unavailable: %s\n' "$NPU_RUNTIME_ROOT" >&2
    return 1 2>/dev/null || exit 1
fi
source "$NPU_RUNTIME_ROOT/ryzen-1.9.0-venv/bin/activate"
export RYZEN_AI_INSTALLATION_PATH="$NPU_RUNTIME_ROOT/ryzen-1.9.0-venv"
export SITE_PACKAGES="$VIRTUAL_ENV/lib/python3.12/site-packages"
export XILINX_VITIS="$SITE_PACKAGES"
export XILINX_VITIS_AIETOOLS="$SITE_PACKAGES"
export XILINX_XRT="$NPU_RUNTIME_ROOT/xrt-root/opt/xilinx/xrt"
export PATH="$XILINX_XRT/bin/unwrapped:$PATH"
# Prefer the matching, locally unpacked XRT over the SDK's coreutil shim.
# Otherwise xrt-smi searches voe/lib for a libxrt_core.so.2 that is not there.
export LD_LIBRARY_PATH="$XILINX_XRT/lib:$NPU_RUNTIME_ROOT/xrt-root/usr/lib/x86_64-linux-gnu:$SITE_PACKAGES/flexml/flexml_extras/lib:$SITE_PACKAGES/onnxruntime/capi:$SITE_PACKAGES/voe/lib:$RYZEN_AI_INSTALLATION_PATH/deployment/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$THESIS_NPU_WORK_DIR/tmp"
mkdir -p "$TMPDIR"
