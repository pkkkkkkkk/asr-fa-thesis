#!/usr/bin/env python3
"""Inspect the reused runtime; does not compile or run an ONNX model."""
import json
import os
from pathlib import Path
import sys
import onnxruntime as ort
from project_config import load_config, asset

config = load_config()
expected = asset(config, 'npu_work_dir')
assert Path(os.environ['TMPDIR']).resolve() == expected / 'tmp'
assert 'VitisAIExecutionProvider' in ort.get_available_providers()
report = {'scope': 'runtime import only; no NPU execution', 'python': sys.executable,
          'onnxruntime': ort.__version__, 'providers': ort.get_available_providers(),
          'tmpdir': os.environ['TMPDIR'], 'runtime_root': config['paths']['npu_runtime_root']}
output = asset(config, 'results_dir') / 'npu-environment-check.json'
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
