"""Externalize weight storage, verify exact tensors/nodes, then CPU check."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from project_config import load_config, asset
CONFIG = load_config()
import resource
import time

import numpy as np
import onnx
import onnxruntime as ort

def fingerprint(model):
    tensors = hashlib.sha256()
    for tensor in model.graph.initializer:
        tensors.update(json.dumps([tensor.name, tensor.data_type, list(tensor.dims)]).encode())
        tensors.update(tensor.raw_data)
    nodes = hashlib.sha256()
    for node in model.graph.node:
        nodes.update(node.SerializeToString())
    return {'initializers_sha256': tensors.hexdigest(), 'nodes_sha256': nodes.hexdigest(),
            'initializers': len(model.graph.initializer), 'nodes': len(model.graph.node)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = asset(CONFIG, 'npu_work_dir')
    if not (default_input / 'fa_encoder_1600.onnx').exists():
        default_input = asset(CONFIG, 'npu_seed_dir')
    parser.add_argument('--input-dir', type=Path, default=default_input)
    parser.add_argument('--output-dir', type=Path, default=asset(CONFIG, 'npu_work_dir') / 'fa_encoder_1600_external')
    args = parser.parse_args()
    source, target = args.input_dir.resolve(), args.output_dir.resolve()
    target.mkdir(parents=True, exist_ok=False)
    report = {'scope': 'same FP32 graph; storage conversion and synthetic CPU validation only', 'source': str(source)}
    started = time.monotonic()
    model = onnx.load(source / 'fa_encoder_1600.onnx')
    before = fingerprint(model)
    onnx.save_model(model, target / 'encoder.onnx', save_as_external_data=True,
                    all_tensors_to_one_file=True, location='encoder.weights', size_threshold=1024)
    del model
    gc.collect()
    model = onnx.load(target / 'encoder.onnx')
    after = fingerprint(model)
    assert before == after, 'Storage conversion changed tensors or nodes'
    report['exact_fingerprint'] = after
    del model
    gc.collect()
    onnx.checker.check_model(str(target / 'encoder.onnx'), full_check=True)
    report['onnx_checker'] = 'passed, full_check=True'
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(target / 'encoder.onnx'), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    report['ort'] = ort.__version__
    report['cpu_checks'] = []
    for frames in (1500, 1520):
        with np.load(source / f'synthetic_{frames}.npz') as case:
            output = session.run(None, {'mel': case['mel'], 'attention_bias': case['attention_bias']})[0]
            reference = case['expected']
            actual = output[:len(reference)]
            np.testing.assert_allclose(actual, reference, atol=2e-3, rtol=2e-3)
            report['cpu_checks'].append({'mel_frames': frames,
                'max_abs': float(np.max(np.abs(actual-reference))),
                'relative_l2': float(np.linalg.norm(actual-reference)/np.linalg.norm(reference)),
                'finite': bool(np.isfinite(actual).all())})
    report['graph_bytes'] = (target / 'encoder.onnx').stat().st_size
    report['weights_bytes'] = (target / 'encoder.weights').stat().st_size
    report['elapsed_s'] = time.monotonic()-started
    report['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    report['status'] = 'exact tensors and nodes preserved; CPU checks passed'
    (target / 'storage_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
