#!/usr/bin/env python3
"""No inference: exercise provenance rejection, report schemas and numeric gates."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from project_config import ROOT
from run_encoder_reference import sha, write
from run_encoder_npu import validate_m2

spec = importlib.util.spec_from_file_location('npu_worker', ROOT / 'npu/check_asr_encoder_npu.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def rejected(callback):
    try:
        callback()
    except (AssertionError, RuntimeError):
        return
    raise AssertionError('Expected rejection')


def main():
    import numpy as np
    checks = []
    sys.path.insert(0, str(ROOT / 'npu'))
    from asr_encoder.boundary_probes import bf16_rne
    bits = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000, 0x00008000, 0x00018000], dtype=np.uint32)
    expected_bits = np.array([0x3f800000, 0x3f820000, 0xbf800000, 0xbf820000, 0x00000000, 0x00020000], dtype=np.uint32)
    assert np.array_equal(bf16_rne(bits.view(np.float32)).view(np.uint32), expected_bits)
    checks.append('BF16 RNE halfway rounding, negative values and subnormal ties')
    with tempfile.TemporaryDirectory(prefix='asr-m3-no-model-') as temporary:
        directory = Path(temporary)
        fixture = directory / 'report.json'
        write(fixture, {'deviceStat': [{'name': 'all', 'nodeNum': 27}, {'name': 'VAIML', 'nodeNum': 27}]})
        assert worker.assignment_counts([fixture]) == {'all': 27, 'VAIML': 27}
        write(fixture, {'deviceStat': [{'name': 'all', 'nodeNum': 400}, {'name': 'NPU', 'nodeNum': 398}, {'name': 'CPU', 'nodeNum': 2}]})
        assert worker.assignment_counts([fixture])['NPU'] == 398
        checks.append('BF16 VAIML and INT8 NPU assignment schemas retain raw labels')
        values = worker.metric(np.array([1., 2.]), np.array([1., 4.]))
        assert values['max_abs'] == 2 and values['mean_abs'] == 1
        assert abs(values['relative_l2'] - 2 / np.sqrt(17)) < 1e-12
        rejected(lambda: worker.metric(np.array([np.nan]), np.array([0.])))
        rejected(lambda: worker.metric(np.zeros((1,2)), np.zeros((2,1))))
        checks.append('independent metric values, shape mismatch and nonfinite rejection')
        # A small fake M2 package must be accepted initially, then rejected when
        # its saved input or model changes. No real GGUF/ONNX is loaded here.
        reference = directory / 'm1'
        (reference / 'native').mkdir(parents=True)
        (reference / 'result.json').write_text('{}')
        array = reference / 'native/input.f32'
        array.write_bytes(b'synthetic fixture')
        for name in ('encoder_800.onnx', 'weights.f32', 'source.gguf'):
            (directory / name).write_bytes(name.encode())
        write(directory / 'result.json', {'status': 'passed'})
        write(directory / 'verification.json', {'status': 'passed'})
        write(directory / 'export.json', {'artifacts': {name: sha(directory / name) for name in ('encoder_800.onnx', 'weights.f32')}})
        write(directory / 'manifest.json', {'model': {'sha256': sha(directory / 'source.gguf')},
              'm1_reference': str(reference), 'm1_result_sha256': sha(reference / 'result.json'),
              'm1_arrays': {'input.f32': sha(array)}, 'sources': {}})
        config = {'paths': {'asr_mmproj': str(directory / 'source.gguf')}}
        validate_m2(directory, config)
        array.write_bytes(b'changed')
        rejected(lambda: validate_m2(directory, config))
        array.write_bytes(b'synthetic fixture')
        (directory / 'weights.f32').write_bytes(b'changed')
        rejected(lambda: validate_m2(directory, config))
        checks.append('changed M1 input and M2 external weights rejected before SDK use')
        dry = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/run_encoder_npu.py'), 'compile', '--study', 'no-model-fixture', '--dry-run'],
                             cwd=directory, capture_output=True, text=True, check=True)
        plan = json.loads(dry.stdout)
        assert plan['memory_gib'] == 6 and plan['cpu_quota_percent'] == 200
        assert plan['runtime_max_s'] == 600 and plan['host_reserve_gib'] == 4 and plan['synthetic_only']
        assert plan['study'] == 'no-model-fixture'
        assert Path(plan['result_dir']).parent == ROOT / 'results/encoder-npu'
        assert not Path(plan['result_dir']).exists()
        checks.append('out-of-project dry run keeps limits and creates no result directory')
    print(json.dumps({'status': 'passed', 'checks': checks, 'model_inference': False}, indent=2))


if __name__ == '__main__':
    main()
