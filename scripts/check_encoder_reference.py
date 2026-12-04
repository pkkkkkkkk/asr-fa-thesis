#!/usr/bin/env python3
"""Check native CLI and the exact synthetic input contract without a model."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from project_config import ROOT

binary = ROOT / 'results/encoder-reference/build/asr-encoder-reference'
subprocess.run([str(binary), '--help'], check=True, stdout=subprocess.DEVNULL)
with tempfile.TemporaryDirectory(prefix='m1-input-check-') as folder:
    directory = Path(folder)
    for name in ('a', 'b'):
        result = subprocess.run([str(binary), '--generate-only', '--output', str(directory / name),
                                 '--seed', '20261204'], cwd='/tmp', check=True, capture_output=True, text=True)
        metadata = json.loads(result.stdout)
        assert metadata['status'] == 'generated' and metadata['generate_only']
        assert not metadata['loads_text_model'] and not metadata['loads_fa'] and 'model' not in metadata
    assert (directory / 'a/zero.input.f32').read_bytes() == bytes(128 * 800 * 4)
    expected = bytearray()
    seed = 20261204
    for _ in range(128 * 800):
        seed = (seed ^ (seed << 13)) & 0xffffffff
        seed = (seed ^ (seed >> 17)) & 0xffffffff
        seed = (seed ^ (seed << 5)) & 0xffffffff
        # Integer -> F32 and scaling by a power of two are exact for this range.
        expected += struct.pack('<f', ((seed >> 8) - 2**23) * 2**-26)
    actual = (directory / 'a/random.input.f32').read_bytes()
    assert actual == expected == (directory / 'b/random.input.f32').read_bytes()
    invalid = subprocess.run([str(binary), '--generate-only', '--frames', '799',
                              '--output', str(directory / 'invalid')], capture_output=True, text=True)
    assert invalid.returncode != 0 and not (directory / 'invalid').exists()
    plan = json.loads(subprocess.check_output([sys.executable, '-B', str(ROOT / 'scripts/run_encoder_reference.py'),
                                              '--dry-run'], cwd='/tmp', text=True))
    assert plan['input'] == [1,128,800] and plan['expected_output'] == [104,2048]
    assert not plan['starts_llama_server'] and not plan['loads_text_model']
    assert 'MemoryMax=4G' in plan['command'] and 'CPUQuota=200%' in plan['command']
    report = {'status': 'passed', 'scope': 'no model initialization/inference',
              'checks': ['CLI help', 'zero input bytes', 'independent xorshift32/FP32 byte agreement',
                         'seed reproducibility', 'unsupported shape rejected before initialization',
                         'runner paths and resource plan from outside the project'],
              'random_input_sha256': hashlib.sha256(actual).hexdigest()}
    (ROOT / 'results/encoder-reference/no-model-check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
