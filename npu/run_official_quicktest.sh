#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/activate_npu.sh"
unset XLNX_ONNX_EP_REPORT_FILE
cd "$RYZEN_AI_INSTALLATION_PATH/quicktest"
exec python quicktest.py "$@"
