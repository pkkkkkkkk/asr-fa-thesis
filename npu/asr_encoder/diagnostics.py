"""Derive a small continuous prefix from the exact M2 graph after a blocker.

The sole variant changes rank-zero broadcast constants to length-one tensors.
Both CPU outputs must be bitwise equal before either is sent to the compiler.
"""
import copy
import json
from pathlib import Path

from run_encoder_reference import sha, write


def embedded_tensors(model, nodes, export_dir):
    from onnx import TensorProto
    used = {name for node in nodes for name in node.input}
    tensors = [copy.deepcopy(x) for x in model.graph.initializer if x.name in used]
    for tensor in tensors:
        if tensor.data_location == TensorProto.EXTERNAL:
            info = {x.key: x.value for x in tensor.external_data}
            with (export_dir / info['location']).open('rb') as stream:
                stream.seek(int(info.get('offset', 0)))
                tensor.raw_data = stream.read(int(info['length']))
            tensor.ClearField('external_data')
            tensor.data_location = TensorProto.DEFAULT
    return tensors


def prepare(export_dir, directory):
    import numpy as np
    import onnx
    from onnx import helper, TensorProto
    import onnxruntime as ort
    source = export_dir / 'encoder_800.onnx'
    model = onnx.load(str(source), load_external_data=False)
    prefix = []
    for node in model.graph.node:
        prefix.append(copy.deepcopy(node))
        if 'v8' in node.output:
            break
    assert len(prefix) == 9 and prefix[3].op_type == 'Conv'
    # Embed only this prefix's small weights. ONNX rejects external weight files
    # with multiple hard links; never link or rewrite the immutable M2 payload.
    tensors = embedded_tensors(model, prefix, export_dir)
    assert {x.name for x in tensors if x.data_type == TensorProto.FLOAT and not x.dims} == {'one', 'half', 'sqrt2'}
    output_shape = [8, 480, 64, 50]
    reference = Path(json.loads((export_dir / 'manifest.json').read_text())['m1_reference']) / 'native'
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    paths = []
    baseline = {}
    summary = []
    for variant in ('scalar0', 'scalar1'):
        target = directory / ('conv1-gelu-' + variant)
        target.mkdir()
        weights = copy.deepcopy(tensors)
        changed = []
        if variant == 'scalar1':
            for tensor in weights:
                if tensor.data_type == TensorProto.FLOAT and not tensor.dims:
                    tensor.dims.append(1)
                    changed.append(tensor.name)
        graph = helper.make_graph(prefix, 'M3_same_weight_conv1_gelu_prefix',
                  [helper.make_tensor_value_info('mel', TensorProto.FLOAT, [1,128,800])],
                  [helper.make_tensor_value_info('v8', TensorProto.FLOAT, output_shape)], weights)
        candidate = helper.make_model(graph, producer_name='M3 diagnostic prefix', opset_imports=[helper.make_opsetid('',17)])
        candidate.ir_version = 9
        path = target / 'model.onnx'
        onnx.save_model(candidate, path)
        onnx.checker.check_model(str(path), full_check=True)
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        assert session.get_providers() == ['CPUExecutionProvider']
        contract = {'source_model': str(source), 'source_sha256': sha(source), 'model_sha256': sha(path),
                    'nodes': [node.name for node in prefix], 'variant': variant, 'changed_constant_shapes': changed,
                    'input_shape': [1,128,800], 'output_shape': output_shape, 'cases': [],
                    'scope': 'continuous first Conv+Erf GELU prefix only; no Transformer or projection',
                    'cpu_variant_bitwise_equal': True}
        for name in ('zero', 'random'):
            input_path = reference / (name + '.input.f32')
            data = np.fromfile(input_path, dtype='<f4').reshape(1,128,800)
            output = session.run(None, {'mel': data})[0]
            assert list(output.shape) == output_shape and np.isfinite(output).all()
            if variant == 'scalar0':
                expected = target / (name + '.reference.f32')
                output.astype('<f4').tofile(expected)
                baseline[name] = expected
            else:
                expected = baseline[name]
                assert np.array_equal(output, np.fromfile(expected, dtype='<f4').reshape(output_shape)), 'Broadcast rewrite changed CPU outputs'
            contract['cases'].append({'name': name, 'input': str(input_path), 'input_sha256': sha(input_path),
                                      'expected': str(expected), 'expected_sha256': sha(expected)})
        write(target / 'diagnostic.json', contract)
        paths.append(str(path))
        summary.append({'model': str(path), 'sha256': sha(path), 'variant': variant,
                        'nodes': len(prefix), 'changed': changed, 'cpu_status': 'passed bitwise equal'})
        del session
    return summary


def prepare_blocks(export_dir, directory):
    """Isolate one exact Transformer block, fed by same-weight CPU frontend."""
    import numpy as np
    import onnx
    from onnx import helper as h, TensorProto as TP
    import onnxruntime as ort
    source = export_dir / 'encoder_800.onnx'
    model = onnx.load(str(source), load_external_data=False)
    starts = [i for i, n in enumerate(model.graph.node) if 'a.blk.0.ln1.weight' in n.input or 'a.blk.1.ln1.weight' in n.input]
    assert len(starts) == 2
    start, end = starts
    block = copy.deepcopy(list(model.graph.node[start:end]))
    block_input = block[0].input[0]
    block_output = block[-1].output[0]
    assert block[0].op_type == 'LayerNormalization' and block[-1].op_type == 'Add'
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    def save_graph(nodes, inputs, output, path, vector=False):
        tensors = embedded_tensors(model, nodes, export_dir)
        changed = []
        if vector:
            for tensor in tensors:
                if tensor.data_type == TP.FLOAT and not tensor.dims:
                    tensor.dims.append(1); changed.append(tensor.name)
        graph = h.make_graph(nodes, 'M3_exact_first_block', inputs,
                            [h.make_tensor_value_info(output, TP.FLOAT, [104,1024])], tensors)
        proto = h.make_model(graph, producer_name='M3 contiguous block diagnostic', opset_imports=[h.make_opsetid('',17)])
        proto.ir_version = 9
        onnx.save_model(proto, path)
        onnx.checker.check_model(str(path), full_check=True)
        return changed

    frontend_dir = directory / 'frontend'
    frontend_dir.mkdir()
    frontend = frontend_dir / 'model.onnx'
    save_graph(list(model.graph.node[:start]), [h.make_tensor_value_info('mel', TP.FLOAT, [1,128,800])], block_input, frontend)
    session = ort.InferenceSession(str(frontend), sess_options=options, providers=['CPUExecutionProvider'])
    reference = Path(json.loads((export_dir / 'manifest.json').read_text())['m1_reference']) / 'native'
    inputs = {}
    for name in ('zero', 'random'):
        mel = np.fromfile(reference / (name + '.input.f32'), dtype='<f4').reshape(1,128,800)
        hidden = session.run(None, {'mel': mel})[0]
        assert hidden.shape == (104,1024) and np.isfinite(hidden).all()
        inputs[name] = directory / (name + '.hidden.f32')
        hidden.astype('<f4').tofile(inputs[name])
    del session
    expected_paths = {}
    contract = {'source_model': str(source), 'source_sha256': sha(source), 'model_sha256': sha(frontend),
                'variant': 'original-frontend', 'input_shape': [1,128,800], 'output_shape': [104,1024],
                'nodes': [n.name for n in model.graph.node[:start]],
                'scope': 'exact continuous M2 frontend through conv_out and position add; before first LayerNorm',
                'cases': [{'name': name, 'input': str(reference / (name + '.input.f32')),
                           'input_sha256': sha(reference / (name + '.input.f32')),
                           'expected': str(inputs[name]), 'expected_sha256': sha(inputs[name])} for name in ('zero', 'random')]}
    write(frontend_dir / 'diagnostic.json', contract)
    summary = [{'model': str(frontend), 'sha256': sha(frontend), 'nodes': start, 'cpu_status': 'passed'}]
    for variant in ('scalar0', 'scalar1'):
        target = directory / ('block0-' + variant)
        target.mkdir()
        path = target / 'model.onnx'
        changed = save_graph(block, [h.make_tensor_value_info(block_input, TP.FLOAT, [104,1024])], block_output, path, variant == 'scalar1')
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        contract = {'source_model': str(source), 'source_sha256': sha(source), 'model_sha256': sha(path),
                    'frontend_model_sha256': sha(frontend), 'variant': variant, 'changed_constant_shapes': changed,
                    'nodes': [n.name for n in block], 'input_shape': [104,1024], 'output_shape': [104,1024],
                    'scope': 'first exact Transformer block; hidden input from same-weight CPU frontend on M1 Mel',
                    'cases': [], 'cpu_variant_bitwise_equal': True}
        for name in ('zero', 'random'):
            data = np.fromfile(inputs[name], dtype='<f4').reshape(104,1024)
            output = session.run(None, {block_input: data})[0]
            assert output.shape == (104,1024) and np.isfinite(output).all()
            if variant == 'scalar0':
                expected_paths[name] = target / (name + '.reference.f32')
                output.astype('<f4').tofile(expected_paths[name])
            else:
                assert np.array_equal(output, np.fromfile(expected_paths[name], dtype='<f4').reshape(104,1024))
            contract['cases'].append({'name': name, 'input': str(inputs[name]), 'input_sha256': sha(inputs[name]),
                                      'expected': str(expected_paths[name]), 'expected_sha256': sha(expected_paths[name])})
        write(target / 'diagnostic.json', contract)
        summary.append({'model': str(path), 'sha256': sha(path), 'variant': variant, 'nodes': len(block),
                        'changed': changed, 'cpu_status': 'passed bitwise equal'})
        del session
    return summary
