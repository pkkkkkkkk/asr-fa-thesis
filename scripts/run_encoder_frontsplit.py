"""Stage 2 (encoder-frontsplit): unrolled Batch=1 Conv1-3 (noflat, c3in240) + whole-window 4D-input conv_out (K=1920, N=512) reusing b972337 Transformer+Projection payloads."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import traceback
import uuid
from multiprocessing.connection import Connection

from project_config import ROOT, load_config, asset
from run_encoder_c1 import guarded
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha
from run_encoder_pairfusion import GIB, limits, metric, read, save
from run_encoder_latency import stamp, span, counter as lat_counter, accel_fdinfo
from run_encoder_optcall import manifest
from run_encoder_opt3 import (
    FRAMES, CELLS, VAIML_CFG, PROV_EXTRA,
    vaiml_tool, xrt_own_pid, npu_compile_session, decode_bin,
    shape_worker_opt3,
)

BASE = ROOT / 'results/encoder-frontsplit'
PLAN = ROOT / 'experiments/encoder-frontsplit/plan.json'
PREV_OPT3 = ROOT / 'results/encoder-opt3/opt3-20261213T034753Z-89c78e'
ORIG_FRONT_DIR = ROOT / 'results/encoder-frontopt/20261212T090940Z-ae19e5'
ORIG_FRONT = ORIG_FRONT_DIR / 'original/model.onnx'
PREP_FRONT = ORIG_FRONT_DIR / 'prepared.json'

C3IN240 = [
    {'in_tile': 1, 'out_tile': 120},
    {'in_tile': 120, 'out_tile': 480},
    {'in_tile': 240, 'out_tile': 480},
]
CONVOUT_KTILE = 1920
CONVOUT_NTILE = 512

# Per-window frontend plan: convonly block chunks -> whole-window convout4d
WINDOW_PLAN = {
    400: {'conv_chunks': [4], 'convout_b': 4},
    500: {'conv_chunks': [4, 1], 'convout_b': 5},
    700: {'conv_chunks': [4, 3], 'convout_b': 7},
    800: {'conv_chunks': [4, 4], 'convout_b': 8},
}


def tile_conv_layerwise(original, layer_cfg, share_weights=False):
    import numpy as np
    from onnx import helper as h, numpy_helper as nh

    revised = copy.deepcopy(original)
    graph = revised.graph
    parameters = {v.name: v for v in graph.initializer}
    old_nodes = list(graph.node)
    nodes = []
    removed = set()
    added = set()

    def constant(name, array):
        if name not in added:
            graph.initializer.append(nh.from_array(np.ascontiguousarray(array), name))
            added.add(name)
        return name

    conv_idx = 0
    cursor = 0
    while cursor < len(old_nodes):
        conv = old_nodes[cursor]
        if conv.op_type != 'Conv':
            nodes.append(conv)
            cursor += 1
            continue
        cfg = layer_cfg[conv_idx]
        conv_idx += 1
        in_tile, out_tile = cfg['in_tile'], cfg['out_tile']
        activation = old_nodes[cursor + 1:cursor + 6]
        assert [n.op_type for n in activation] == ['Mul', 'Div', 'Erf', 'Add', 'Mul']
        x, weight, bias = conv.input
        weights, biases = nh.to_array(parameters[weight]), nh.to_array(parameters[bias])
        attrs = {a.name: h.get_attribute_value(a) for a in conv.attribute}
        output = activation[-1].output[0]

        inputs = []
        for start in range(0, weights.shape[1], in_tile):
            stop = min(start + in_tile, weights.shape[1])
            part = x
            if start or stop != weights.shape[1]:
                part = output + f'_channels{start}'
                args = [x]
                for label, value in [('start', start), ('end', stop), ('axis', 1)]:
                    args.append(constant(part + '_' + label, np.array([value], np.int64)))
                nodes.append(h.make_node('Slice', args, [part], name=part))
            inputs.append((part, start, stop))

        outputs = []
        for row in range(0, weights.shape[0], out_tile):
            stop_r = min(row + out_tile, weights.shape[0])
            prefix = output + f'_out{row}'
            products = []
            for part, start, stop in inputs:
                value = prefix + f'_in{start}'
                wname = weight + f'_n{row}_k{start}' if share_weights else value + '_w'
                args = [part, constant(wname, weights[row:stop_r, start:stop])]
                if start == 0:
                    bname = bias + f'_n{row}' if share_weights else value + '_b'
                    args.append(constant(bname, biases[row:stop_r]))
                nodes.append(h.make_node('Conv', args, [value], name=value, **attrs))
                products.append(value)
            val = products[0]
            for i, partial in enumerate(products[1:]):
                comb = prefix + f'_sum{i}'
                nodes.append(h.make_node('Add', [val, partial], [comb], name=comb))
                val = comb
            if len(range(0, weights.shape[0], out_tile)) == 1:
                rename = {conv.output[0]: val}
                for orig_act in activation:
                    copied = copy.deepcopy(orig_act)
                    for i, name in enumerate(copied.input):
                        copied.input[i] = rename.get(name, name)
                    if orig_act is not activation[-1]:
                        renamed = prefix + '_' + copied.output[0]
                        rename[copied.output[0]] = renamed
                        copied.output[0] = renamed
                        copied.name = renamed
                    else:
                        rename[output] = output
                    nodes.append(copied)
                outputs = [output]
            else:
                rename = {conv.output[0]: val}
                for orig_act in activation:
                    copied = copy.deepcopy(orig_act)
                    for i, name in enumerate(copied.input):
                        copied.input[i] = rename.get(name, name)
                    renamed = prefix + '_' + copied.output[0]
                    rename[copied.output[0]] = renamed
                    copied.output[0] = renamed
                    copied.name = renamed
                    nodes.append(copied)
                outputs.append(rename[output])

        if len(outputs) > 1:
            nodes.append(h.make_node('Concat', outputs, [output], name=output + '_join', axis=1))
        removed.update([weight, bias])
        cursor += 6

    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    kept = [p for p in graph.initializer if p.name not in removed - used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return revised


def tile_gemm_kn(model, k_tile=1920, n_tile=512):
    import numpy as np
    from onnx import helper as h, numpy_helper as nh

    revised = copy.deepcopy(model)
    graph = revised.graph
    tensors = {t.name: t for t in graph.initializer}
    nodes = []
    removed = set()
    added = set()
    for node in graph.node:
        if node.op_type != 'Gemm':
            nodes.append(node)
            continue
        x, weight, *bias = node.input
        w = nh.to_array(tensors[weight])
        if w.shape[0] <= n_tile and w.shape[1] <= k_tile:
            nodes.append(node)
            continue
        y, = node.output
        chunks = []
        for start in range(0, w.shape[1], k_tile):
            stop = min(start + k_tile, w.shape[1])
            if start == 0 and stop == w.shape[1]:
                chunks.append((x, start, stop))
            else:
                chunk = f'{y}_input{start}'
                si = [x]
                for lbl, val in [('start', start), ('stop', stop), ('axis', 1)]:
                    key = f'{chunk}_{lbl}'
                    if key not in added:
                        graph.initializer.append(nh.from_array(np.array([val], np.int64), key))
                        added.add(key)
                    si.append(key)
                nodes.append(h.make_node('Slice', si, [chunk], name=chunk))
                chunks.append((chunk, start, stop))
        parts = []
        for i in range(0, w.shape[0], n_tile):
            stop_n = min(i + n_tile, w.shape[0])
            part = f'{y}_part{i}'
            prods = []
            for chunk, start, stop in chunks:
                prod = f'{part}_k{start}'
                key = prod + '_weight'
                if key not in added:
                    graph.initializer.append(nh.from_array(np.ascontiguousarray(w[i:stop_n, start:stop]), key))
                    added.add(key)
                ins = [chunk, key]
                if bias and start == 0:
                    ba = nh.to_array(tensors[bias[0]])
                    bkey = part + '_bias'
                    if bkey not in added:
                        graph.initializer.append(nh.from_array(np.ascontiguousarray(ba[i:stop_n]), bkey))
                        added.add(bkey)
                    ins.append(bkey)
                nodes.append(h.make_node('Gemm', ins, [prod], name=prod, transB=1))
                prods.append(prod)
            total = prods[0]
            for j, prod in enumerate(prods[1:], 1):
                comb = f'{part}_sum{j}'
                nodes.append(h.make_node('Add', [total, prod], [comb], name=comb))
                total = comb
            parts.append(total)
        removed.update([weight, *bias])
        if len(parts) == 1:
            nodes[-1].output[0] = y
        else:
            nodes.append(h.make_node('Concat', parts, [y], name=y + '_join', axis=1))
    del graph.node[:]
    graph.node.extend(nodes)
    used = {arg for n in graph.node for arg in n.input}
    keep = [v for v in graph.initializer if v.name not in removed - used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    return revised


def build_convonly_u(original, B, layer_cfg=C3IN240):
    """Build [1, 128, B*100] -> [B, 480, 16, 13] using B weight-shared Batch=1 Conv1-3 branches (noflat)."""
    import numpy as np
    from onnx import helper as h, numpy_helper as nh, TensorProto as T

    m = copy.deepcopy(original)
    old_nodes = list(m.graph.node)
    new_inits = {v.name: v for v in m.graph.initializer}
    single_nodes = copy.deepcopy(old_nodes[:21])  # prefix + Conv1-3 + GELUs -> v20 [1,480,16,13]
    used = {x for n in single_nodes for x in n.input}
    kept_inits = [v for k, v in new_inits.items() if k in used]
    g_single = h.make_graph(
        single_nodes, 'conv_only_b1',
        [h.make_tensor_value_info('mel', T.FLOAT, [1, 128, 100])],
        [h.make_tensor_value_info('v20', T.FLOAT, [1, 480, 16, 13])],
        kept_inits,
    )
    m_single = h.make_model(g_single, opset_imports=list(m.opset_import))
    m_single.ir_version = 9
    base = tile_conv_layerwise(m_single, layer_cfg, share_weights=True)
    if B == 1:
        return base

    inits = list(base.graph.initializer)
    added = {v.name for v in inits}
    outputs_set = {name for n in base.graph.node for name in n.output}

    def add_c(name, arr):
        if name not in added:
            inits.append(nh.from_array(np.ascontiguousarray(arr), name))
            added.add(name)
        return name

    nodes = []
    ax2 = add_c('u_axis2', np.array([2], np.int64))
    branch_outs = []
    for i in range(B):
        s_name = add_c(f'u_s{i}', np.array([i * 100], np.int64))
        e_name = add_c(f'u_e{i}', np.array([(i + 1) * 100], np.int64))
        chunk = f'u_mel_{i}'
        nodes.append(h.make_node('Slice', ['mel', s_name, e_name, ax2], [chunk], name=f'u_sl_{i}'))
        pref = f'b{i}_'
        for n in base.graph.node:
            cp = copy.deepcopy(n)
            for idx, inp in enumerate(cp.input):
                if inp == 'mel':
                    cp.input[idx] = chunk
                elif inp in outputs_set:
                    cp.input[idx] = pref + inp
            for idx, out in enumerate(cp.output):
                cp.output[idx] = pref + out
            cp.name = pref + n.name
            nodes.append(cp)
        branch_outs.append(pref + 'v20')
    nodes.append(h.make_node('Concat', branch_outs, ['v20'], name='u_join', axis=0))
    graph = h.make_graph(
        nodes, f'convonly_u{B}',
        [h.make_tensor_value_info('mel', T.FLOAT, [1, 128, B * 100])],
        [h.make_tensor_value_info('v20', T.FLOAT, [B, 480, 16, 13])],
        inits,
    )
    model = h.make_model(graph, opset_imports=list(base.opset_import))
    model.ir_version = 9
    return model


def build_convout4d(original, B, k_tile=CONVOUT_KTILE, n_tile=CONVOUT_NTILE):
    """Build [B, 480, 16, 13] -> [B*13, 1024]: 3D Transpose + conv_out(K=1920, N=512) + tiled position100."""
    import numpy as np
    from onnx import helper as h, numpy_helper as nh, TensorProto as T

    params = {v.name: nh.to_array(v) for v in original.graph.initializer}
    pos_b = np.tile(params['position100'], (B, 1))
    inits = [
        nh.from_array(np.array([B, 7680, 13], np.int64), 'sh_cf'),
        nh.from_array(np.array([B * 13, 7680], np.int64), 'sh_flat'),
        nh.from_array(np.ascontiguousarray(params['a.conv_out.weight']), 'a.conv_out.weight'),
        nh.from_array(np.ascontiguousarray(pos_b), 'position_b'),
    ]
    nodes = [
        h.make_node('Reshape', ['v20', 'sh_cf'], ['cf'], name='cf'),
        h.make_node('Transpose', ['cf'], ['tm'], name='tm', perm=[0, 2, 1]),
        h.make_node('Reshape', ['tm', 'sh_flat'], ['v22'], name='flat'),
        h.make_node('Gemm', ['v22', 'a.conv_out.weight'], ['v23'], name='v23', transB=1),
        h.make_node('Add', ['v23', 'position_b'], ['positioned'], name='positioned'),
    ]
    graph = h.make_graph(
        nodes, f'convout4d_b{B}',
        [h.make_tensor_value_info('v20', T.FLOAT, [B, 480, 16, 13])],
        [h.make_tensor_value_info('positioned', T.FLOAT, [B * 13, 1024])],
        inits,
    )
    model = h.make_model(graph, opset_imports=list(original.opset_import))
    model.ir_version = 9
    return tile_gemm_kn(model, k_tile=k_tile, n_tile=n_tile)


def prepare_components(d):
    """Build the 7 new frontend ONNX components, run CPU semantic gates against M2 frontend, and save test cases."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    limits(6)
    orig = onnx.load(ORIG_FRONT)
    prep = read(PREP_FRONT)
    rand_bs = [b for b in prep['blocks'] if b['cohort'] == 'synthetic' and b['group'] == 'random']
    zero_bs = [b for b in prep['blocks'] if b['cohort'] == 'synthetic' and b['group'] == 'zero']
    assert len(rand_bs) == 8 and len(zero_bs) == 8

    def load_seq(bs, start, count):
        xs = [np.fromfile(b['input']['path'], '<f4').reshape(1, 128, 100) for b in bs[start:start + count]]
        ys = [np.fromfile(b['expected']['path'], '<f4').reshape(13, 1024) for b in bs[start:start + count]]
        return np.ascontiguousarray(np.concatenate(xs, axis=2)), np.ascontiguousarray(np.concatenate(ys, axis=0))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    croot = d / 'prepared'
    croot.mkdir(parents=True, exist_ok=True)
    items = []
    conv_sessions = {}
    conv_outputs = {}  # (B, tag) -> np.ndarray [B, 480, 16, 13]

    # 1. Build convonly_u1, convonly_u3, convonly_u4
    for B in (1, 3, 4):
        cid = f'convonly_u{B}'
        cdir = croot / cid
        cdir.mkdir(parents=True, exist_ok=True)
        model = build_convonly_u(orig, B, C3IN240)
        mp = cdir / 'model.onnx'
        onnx.save_model(model, mp)
        onnx.checker.check_model(str(mp), full_check=True)
        sess = ort.InferenceSession(str(mp), opts, providers=['CPUExecutionProvider'])
        conv_sessions[B] = sess

        cases = []
        for label, bs, offset in [
            ('zero_0', zero_bs, 0),
            ('random_0', rand_bs, 0),
            ('random_end', rand_bs, 8 - B),
        ]:
            x, _ = load_seq(bs, offset, B)
            y = sess.run(None, {'mel': x})[0]
            assert y.shape == (B, 480, 16, 13) and np.isfinite(y).all()
            cases.append({
                'name': label,
                'input': save(cdir / f'{label}.input.f32', x),
                'expected': save(cdir / f'{label}.expected.f32', y),
            })
            if offset == 0:
                conv_outputs[(B, label.split('_')[0])] = y
            elif label == 'random_end':
                conv_outputs[(B, 'random_end')] = y
        items.append({
            'id': cid, 'kind': 'convonly', 'blocks': B, 'frames': B * 100,
            'model': str(mp), 'model_sha256': sha(mp), 'input_name': 'mel',
            'onnx_nodes': len(model.graph.node), 'cases': cases,
        })

    # 2. Build convout4d_b4, convout4d_b5, convout4d_b7, convout4d_b8 AND verify end-to-end CPU equivalence against M2!
    composed_checks = {}
    for f in FRAMES:
        wp = WINDOW_PLAN[f]
        B = wp['convout_b']
        cid = f'convout4d_b{B}'
        cdir = croot / cid
        cdir.mkdir(parents=True, exist_ok=True)
        model = build_convout4d(orig, B, CONVOUT_KTILE, CONVOUT_NTILE)
        mp = cdir / 'model.onnx'
        onnx.save_model(model, mp)
        onnx.checker.check_model(str(mp), full_check=True)
        sess_out = ort.InferenceSession(str(mp), opts, providers=['CPUExecutionProvider'])

        cases = []
        win_checks = {}
        for tag, bs in [('zero', zero_bs), ('random', rand_bs)]:
            # Compose exact window chunks through convonly_u* -> Concat -> convout4d_b*
            mel_full, exp_m2 = load_seq(bs, 0, B)
            pos = 0
            v20_parts = []
            for ch in wp['conv_chunks']:
                chunk_mel = np.ascontiguousarray(mel_full[:, :, pos * 100:(pos + ch) * 100])
                v20_parts.append(conv_sessions[ch].run(None, {'mel': chunk_mel})[0])
                pos += ch
            assert pos == B
            v20_full = np.ascontiguousarray(np.concatenate(v20_parts, axis=0))
            got = sess_out.run(None, {'v20': v20_full})[0]
            cm = metric(got, exp_m2)
            assert cm['max_abs'] <= 1e-4 and cm['mean_abs'] <= 1e-5 and cm['relative_l2'] <= 1e-4, f'CPU gate failed {f} {tag}: {cm}'
            win_checks[tag] = cm
            cases.append({
                'name': tag,
                'input': save(cdir / f'{tag}.input.f32', v20_full),
                'expected': save(cdir / f'{tag}.expected.f32', exp_m2),
            })
        composed_checks[str(f)] = win_checks
        items.append({
            'id': cid, 'kind': 'convout4d', 'blocks': B, 'frames': f,
            'model': str(mp), 'model_sha256': sha(mp), 'input_name': 'v20',
            'onnx_nodes': len(model.graph.node), 'cases': cases,
        })

    del conv_sessions
    gc.collect()
    durable(d / 'components.json', {
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': PROV_EXTRA,
        'orig_front': str(ORIG_FRONT),
        'orig_front_sha256': sha(ORIG_FRONT),
        'c3in240': C3IN240,
        'convout_k_tile': CONVOUT_KTILE,
        'convout_n_tile': CONVOUT_NTILE,
        'composed_cpu_checks': composed_checks,
        'items': items,
    })
    print('PREPARED 7 FRONTEND COMPONENTS, CPU CHECKS:', json.dumps(composed_checks))


def compile_one(d, comp_id):
    import numpy as np
    from wide_gemm_probe import context

    limits(12)
    comps = {x['id']: x for x in read(d / 'components.json')['items']}
    spec = comps[comp_id]
    folder = d / 'components' / comp_id
    folder.mkdir(parents=True, exist_ok=True)
    mpath = Path(spec['model'])
    assert sha(mpath) == spec['model_sha256']
    assert 'No hardware contexts running' in context(folder, 'before')
    ep_cfg = {
        'passes': [
            {'name': 'init', 'plugin': 'vaip-pass_init'},
            {'name': 'vaiml_partition', 'plugin': 'vaip-pass_vaiml_partition', 'vaiml_config': VAIML_CFG},
        ],
        'target': 'VAIML',
        'targets': [{'name': 'VAIML', 'pass': ['init', 'vaiml_partition']}],
    }
    durable(folder / 'ep-config.json', ep_cfg)
    os.environ['XLNX_ONNX_EP_REPORT_FILE'] = 'operator_assignment.json'
    t0 = time.perf_counter()
    s = npu_compile_session(mpath, folder, folder / 'ep-config.json')
    compile_s = time.perf_counter() - t0
    counts = Counter()
    for f in folder.glob('compiled/**/operator_assignment.json'):
        counts.update({x['name']: int(x['nodeNum']) for x in read(f)['deviceStat']})
    assert counts.get('VAIML', 0) > 0 and counts.get('CPU', 0) == 0, f'Bad assignment: {dict(counts)}'
    iname = spec['input_name']
    case_reports = {}
    for c in spec['cases']:
        assert sha(c['input']['path']) == c['input']['sha256']
        assert sha(c['expected']['path']) == c['expected']['sha256']
        x = np.fromfile(c['input']['path'], '<f4').reshape(c['input']['shape'])
        exp = np.fromfile(c['expected']['path'], '<f4').reshape(c['expected']['shape'])
        runs = []
        for rep in range(3):
            y = s.run(None, {iname: x})[0]
            assert y.shape == exp.shape and np.isfinite(y).all()
            if y.ndim == 2:
                assert not np.any(np.all(y == 0, axis=1) & np.any(exp != 0, axis=1))
                assert not np.any(np.all(y == 0, axis=0) & np.any(exp != 0, axis=0))
            if runs:
                assert y.tobytes() == Path(runs[0]['path']).read_bytes(), 'Repeat mismatch'
            runs.append(save(folder / f"{c['name']}.{rep}.output.f32", y))
        case_reports[c['name']] = {'runs': runs, 'vs_cpu': metric(y, exp)}
    expected_calls = 3 * len(spec['cases'])
    prof = Path(s.end_profiling())
    events = read(prof)
    providers = Counter(e['args']['provider'] for e in events if e.get('args', {}).get('provider'))
    assert providers == {'VitisAIExecutionProvider': expected_calls}, providers
    xrt = xrt_own_pid(folder, 'after')
    assert xrt == {'submitted': expected_calls, 'completed': expected_calls}, xrt
    del s
    gc.collect()
    assert 'No hardware contexts running' in context(folder, 'cleanup')
    assert (folder / 'context.onnx_VITISAI.bin').is_file()
    durable(folder / 'evidence.json', {
        'status': 'compiled_and_verified',
        'id': comp_id,
        'kind': spec['kind'],
        'blocks': spec['blocks'],
        'frames': spec['frames'],
        'source_model': spec['model'],
        'source_model_sha256': spec['model_sha256'],
        'compile_s': round(compile_s, 3),
        'assignment': dict(counts),
        'all_npu': True,
        'providers': dict(providers),
        'xrt': xrt,
        'profile': str(prof),
        'rai_sha256': sha(folder / 'compiled/compiled.rai'),
        'context_bin_sha256': sha(folder / 'context.onnx_VITISAI.bin'),
        'ep_config_sha256': sha(folder / 'ep-config.json'),
        'cases': case_reports,
    })


def pack_all(d):
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T

    limits(6)
    out = d / 'packed'
    out.mkdir(parents=True, exist_ok=True)

    def rename_obj(val, oldname, newname):
        if isinstance(val, str):
            return newname + val[len(oldname):] if val == oldname or val.startswith(oldname + '/') else val
        if isinstance(val, list):
            return [rename_obj(x, oldname, newname) for x in val]
        if isinstance(val, dict):
            return {k: rename_obj(v, oldname, newname) for k, v in val.items()}
        return val

    # Pre-decode our 7 newly compiled frontend components
    new_comps = {}
    for spec in read(d / 'components.json')['items']:
        cid = spec['id']
        csrc = d / 'components' / cid
        ev = read(csrc / 'evidence.json')
        assert ev['all_npu'] and ev['status'] == 'compiled_and_verified'
        cdec = out / 'extracted_new' / cid
        cpkg = decode_bin(csrc, cdec)
        assert len(cpkg['metaDef']) == 1
        new_comps[cid] = (csrc, cdec, cpkg, cpkg['metaDef'][0]['vaimlParam']['subgraphName'])

    models_map = {'baseline': {}, 'candidate': {}}
    for f in FRAMES:
        base_dir = PREV_OPT3 / 'packed/models' / str(f)
        base_ev = read(base_dir / 'evidence.json')
        assert sha(base_dir / 'encoder.onnx') == base_ev['model_sha256']
        assert sha(base_dir / 'encoder_contexts.bin') == base_ev['context_sha256']
        models_map['baseline'][str(f)] = {
            'source': str(base_dir),
            'model_sha256': base_ev['model_sha256'],
            'context_sha256': base_ev['context_sha256'],
        }

        target = out / 'models' / str(f)
        target.mkdir(parents=True)
        native = target / 'compiled'
        native.mkdir()

        wp = WINDOW_PLAN[f]
        blocks = f // 100
        tokens = blocks * 13
        conv_chunks = wp['conv_chunks']
        convout_id = f"convout4d_b{wp['convout_b']}"

        # Gather unique components needed for this window: convonly_u* + convout4d_b* + reused b972337 groups & projection
        comp_dirs = {}
        for ch in conv_chunks:
            cid = f'convonly_u{ch}'
            comp_dirs[cid] = new_comps[cid]
        comp_dirs[convout_id] = new_comps[convout_id]

        # Reused Transformer groups + projection from PREV_OPT3
        for s in range(0, 24, 4):
            gname = f'group{s:02d}'
            gsrc = PREV_OPT3 / 'components' / f'f{f}_{gname}'
            ge = read(gsrc / 'evidence.json')
            assert ge['all_npu'] and ge['status'] == 'compiled_and_verified'
            gdec = target / 'extracted' / gname
            gpkg = decode_bin(gsrc, gdec)
            assert len(gpkg['metaDef']) == 1
            comp_dirs[gname] = (gsrc, gdec, gpkg, gpkg['metaDef'][0]['vaimlParam']['subgraphName'])
        psrc = PREV_OPT3 / 'components' / f'f{f}_projection'
        pe = read(psrc / 'evidence.json')
        assert pe['all_npu'] and pe['status'] == 'compiled_and_verified'
        pdec = target / 'extracted/projection'
        ppkg = decode_bin(psrc, pdec)
        assert len(ppkg['metaDef']) == 1
        comp_dirs['projection'] = (psrc, pdec, ppkg, ppkg['metaDef'][0]['vaimlParam']['subgraphName'])

        all_subgraphs, all_binaries, all_shapes, all_gops = [], [], {}, []
        gops_header = None
        comp_records = {}
        for cname, (csrc, cdec, cpkg, oldname) in comp_dirs.items():
            shutil.copytree(cdec / oldname, native / cname)
            part = read(native / cname / 'partition-info.json')
            assert part.get('enable_preemption') == 0, f'{cname} preemption not 0: {part}'
            part['modelname'] = cname
            durable(native / cname / 'partition-info.json', part)
            shutil.copyfile(csrc / 'ep-config.json', target / f'{cname}-ep-config.json')
            info = rename_obj(read(cdec / 'flexml_info.json'), oldname, cname)
            all_subgraphs += info['subgraphs']
            all_binaries += info['binaries']
            sh = rename_obj(read(cdec / 'partition_io_shapes.json'), oldname, cname)
            for k, v in sh.items():
                all_shapes.setdefault(k, {}).update(v)
            glines = (cdec / 'gops.csv').read_text().splitlines()
            gops_header = gops_header or glines[0]
            all_gops += [rename_obj(x, oldname, cname) for x in glines[1:] if x]
            comp_records[cname] = {
                'source': str(csrc),
                'native_name': oldname,
                'rai_sha256': sha(csrc / 'compiled/compiled.rai'),
                'source_model_sha256': read(csrc / 'evidence.json')['source_model_sha256'],
                'enable_preemption': 0,
                'reused_from_opt3': cname.startswith('group') or cname == 'projection',
            }

        # Build outer encoder.onnx from base_dir template
        orig_model = onnx.load(base_dir / 'encoder.onnx', load_external_data=False)
        with tarfile.open(base_dir / 'encoder_contexts.bin') as archive:
            base_pkg = json.load(archive.extractfile('context.json'))
        orig_ep_nodes = [n for n in orig_model.graph.node if n.op_type == 'EPContext']
        ep_template = copy.deepcopy(orig_ep_nodes[0])
        # Extract Transformer + projection tensor chain from orig_ep_nodes[blocks:]
        body_eps = orig_ep_nodes[blocks:]  # 6 groups + 1 projection = 7
        assert len(body_eps) == 7

        def make_ep(idx, inputs, outputs, onnx_src_path):
            node = copy.deepcopy(ep_template)
            del node.input[:]
            node.input.extend(inputs)
            del node.output[:]
            node.output.extend(outputs)
            node.name = f'encoder_context_{idx}'
            for a in node.attribute:
                if a.name == 'index':
                    a.i = idx
                elif a.name == 'main_context':
                    a.i = 1 if idx == 0 else 0
                elif a.name == 'partition_name':
                    a.s = f'encoder_context_{idx}'.encode()
                elif a.name == 'log_dir':
                    a.s = str(native).encode()
                elif a.name == 'ep_cache_context':
                    a.s = b'encoder_contexts.bin'
                elif a.name == 'onnx_model_filename':
                    a.s = str(onnx_src_path).encode()
            return node

        new_nodes = []
        new_inits = []
        new_vis = []
        ep_specs = []  # list of (cname, inputs, outputs)

        if len(conv_chunks) == 1:
            # 400f: mel [1,128,400] -> convonly_u4 -> v20 [4,480,16,13] -> convout4d_b4 -> v27 [52,1024]
            cid = f'convonly_u{conv_chunks[0]}'
            ep_idx = len(ep_specs)
            new_nodes.append(make_ep(ep_idx, ['mel'], ['v20'], read(comp_dirs[cid][0] / 'evidence.json')['source_model']))
            ep_specs.append((cid, ['mel'], ['v20']))
            new_vis.append(h.make_tensor_value_info('v20', T.FLOAT, [blocks, 480, 16, 13]))
        else:
            # 500/700/800f: Slice mel -> convonly_u* -> Concat(axis=0) -> v20
            pos = 0
            conv_outs = []
            for ci, ch in enumerate(conv_chunks):
                cid = f'convonly_u{ch}'
                m_chunk = f'mel_chunk{ci}'
                s_k = f'{m_chunk}_start'
                e_k = f'{m_chunk}_end'
                a_k = f'{m_chunk}_axis'
                new_inits.append(nh.from_array(np.array([pos * 100], np.int64), s_k))
                new_inits.append(nh.from_array(np.array([(pos + ch) * 100], np.int64), e_k))
                new_inits.append(nh.from_array(np.array([2], np.int64), a_k))
                new_nodes.append(h.make_node('Slice', ['mel', s_k, e_k, a_k], [m_chunk], name=m_chunk))
                new_vis.append(h.make_tensor_value_info(m_chunk, T.FLOAT, [1, 128, ch * 100]))
                c_out = f'conv_chunk{ci}'
                ep_idx = len(ep_specs)
                new_nodes.append(make_ep(ep_idx, [m_chunk], [c_out], read(comp_dirs[cid][0] / 'evidence.json')['source_model']))
                ep_specs.append((cid, [m_chunk], [c_out]))
                new_vis.append(h.make_tensor_value_info(c_out, T.FLOAT, [ch, 480, 16, 13]))
                conv_outs.append(c_out)
                pos += ch
            assert pos == blocks
            new_nodes.append(h.make_node('Concat', conv_outs, ['v20'], name='conv_concat', axis=0))
            new_vis.append(h.make_tensor_value_info('v20', T.FLOAT, [blocks, 480, 16, 13]))

        # Whole-window convout4d -> v27
        v27_name = body_eps[0].input[0]
        ep_idx = len(ep_specs)
        new_nodes.append(make_ep(ep_idx, ['v20'], [v27_name], read(comp_dirs[convout_id][0] / 'evidence.json')['source_model']))
        ep_specs.append((convout_id, ['v20'], [v27_name]))
        new_vis.append(h.make_tensor_value_info(v27_name, T.FLOAT, [tokens, 1024]))

        # 6 Transformer groups + projection
        body_names = [f'group{s:02d}' for s in range(0, 24, 4)] + ['projection']
        for bname, orig_bep in zip(body_names, body_eps):
            ep_idx = len(ep_specs)
            ins, outs = list(orig_bep.input), list(orig_bep.output)
            new_nodes.append(make_ep(ep_idx, ins, outs, read(comp_dirs[bname][0] / 'evidence.json')['source_model']))
            ep_specs.append((bname, ins, outs))
            if bname != 'projection':
                new_vis.append(h.make_tensor_value_info(outs[0], T.FLOAT, [tokens, 1024]))

        new_graph = h.make_graph(
            new_nodes, orig_model.graph.name,
            list(orig_model.graph.input), list(orig_model.graph.output),
            new_inits, value_info=new_vis,
        )
        new_model = h.make_model(new_graph, opset_imports=list(orig_model.opset_import))
        new_model.ir_version = orig_model.ir_version
        onnx.save_model(new_model, target / 'encoder.onnx')
        onnx.checker.check_model(str(target / 'encoder.onnx'))

        # Build context.json metaDef list + maxSpillBufferSize + full flexml_info.json
        max_spill = max(int(cpkg['metaDef'][0]['vaimlParam'].get('maxSpillBufferSize', 0))
                        for _, _, cpkg, _ in comp_dirs.values())
        new_defs = []
        for idx, (cname, ins, outs) in enumerate(ep_specs):
            _, _, cpkg, _ = comp_dirs[cname]
            m = copy.deepcopy(cpkg['metaDef'][0])
            m.update(id=f'vaiml_par_{idx}', inputs=ins, outputs=outs)
            m['vaimlParam'].update(
                vaimlModelPath=str(native / cname),
                vaimlUnarchivePath=str(native),
                subgraphName=cname,
                configJson=str(target / f'{cname}-ep-config.json'),
                maxSpillBufferSize=str(max_spill),
            )
            new_defs.append(m)

        first_cname = ep_specs[0][0]
        new_pkg = copy.deepcopy(base_pkg)
        new_pkg['metaDef'] = new_defs
        new_pkg['config']['cacheDir'] = str(target)
        new_pkg['config']['cacheKey'] = 'compiled'
        new_pkg['cacheFiles'] = ['context.json', 'compiled.rai']
        new_pkg['config']['sessionOptions'].update(
            cache_dir=str(target), cache_key='compiled', config_file=str(target / f'{first_cname}-ep-config.json'))
        base_info = copy.deepcopy(read(base_dir / 'compiled/flexml_info.json'))
        base_info.update(
            num_subgraphs=len(all_subgraphs),
            num_device_binaries=len(all_binaries),
            subgraphs=all_subgraphs,
            binaries=all_binaries,
        )
        durable(native / 'flexml_info.json', base_info)
        durable(native / 'partition_io_shapes.json', all_shapes)
        (native / 'gops.csv').write_text(gops_header + '\n' + '\n'.join(all_gops) + '\n')
        (native / 'original-model-signature.txt').write_text(hashlib.md5((target / 'encoder.onnx').read_bytes()).hexdigest())
        (native / 'original-info-signature.txt').write_text(hashlib.md5(f'float32:1,128,{f}->{tokens},2048'.encode()).hexdigest())
        durable(native / 'subgraphs_cache.json', new_pkg)
        subprocess.run([str(vaiml_tool()), '-m', str(native), '-c', str(native / 'compiled.rai'), '-d', '0'], check=True)
        payload = json.dumps(new_pkg).encode()
        with tarfile.open(target / 'encoder_contexts.bin', 'w') as arc:
            ti = tarfile.TarInfo('context.json')
            ti.size = len(payload)
            arc.addfile(ti, io.BytesIO(payload))
            arc.add(native / 'compiled.rai', arcname='compiled.rai', recursive=False)

        ev = {
            'status': 'packaged_not_executed',
            'frames': f,
            'conv_chunks': conv_chunks,
            'convout_id': convout_id,
            'ep_sequence': [c for c, _, _ in ep_specs],
            'context_count': len(ep_specs),
            'model_sha256': sha(target / 'encoder.onnx'),
            'context_sha256': sha(target / 'encoder_contexts.bin'),
            'rai_sha256': sha(native / 'compiled.rai'),
            'components': comp_records,
            'vaiml_config': VAIML_CFG,
            'max_spill_buffer_size': max_spill,
        }
        durable(target / 'evidence.json', ev)
        models_map['candidate'][str(f)] = {
            'source': str(target),
            'model_sha256': ev['model_sha256'],
            'context_sha256': ev['context_sha256'],
        }

    # Build evaluation plan pointing baseline references to PREV_OPT3 functional candidate outputs!
    prev_plan = read(PREV_OPT3 / 'private/plan.json')
    cases = copy.deepcopy(prev_plan['cases'])
    for c in cases:
        for w in c['windows']:
            ref_path = PREV_OPT3 / 'private/functional' / (w['key'] + '.candidate.f32')
            assert ref_path.is_file()
            w['references']['baseline'] = {'path': str(ref_path), 'sha256': sha(ref_path)}
    groups = {g: manifest(cases, g) for g in ('functional', *CELLS)}
    assert all(len(g['requests']) == (36 if k == 'functional' else 28) for k, g in groups.items())
    p = d / 'private/plan.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    durable(p, {
        'baseline_run': str(PREV_OPT3),
        'count': 4,
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': PROV_EXTRA,
        'models': models_map,
        'cases': cases,
        'groups': groups,
        'candidate_contexts': {str(f): len(WINDOW_PLAN[f]['conv_chunks']) + 8 for f in FRAMES},
        'baseline_contexts': {str(f): f // 100 + 7 for f in FRAMES},
    })
    durable(out / 'packed.json', {'status': 'packed', 'models': models_map, 'plan_sha256': sha(p)})


def shape_worker_frontsplit(directory, group, frames, fd):
    """Both baseline (b972337) and candidate (frontsplit) run with enable_preemption=0."""
    import numpy as np
    start = stamp()
    import onnxruntime as ort
    plan = read(directory / 'private/plan.json')
    backend = 'candidate' if group == 'functional' or group.endswith('candidate') else 'baseline'
    model = plan['models'][backend][str(frames)]
    folder = directory / 'private' / group / str(frames)
    folder.mkdir(parents=True, exist_ok=True)
    registered = [r for r in plan['groups'][group]['requests'] if r['frames'] == frames]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_profiling = group == 'functional'
    opts.profile_file_prefix = str(folder / 'profile')

    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers, provider_options)

    p_opts = {'cache_dir': str(folder / 'runtime'), **PROV_EXTRA}
    load = stamp()
    session = StrictSession(str(Path(model['source']) / 'encoder.onnx'), sess_options=opts,
                            providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
                            provider_options=[p_opts, {}])
    session.disable_fallback()
    loaded = stamp()
    c = Connection(fd)
    events = []
    seq = 0
    metadata = {
        'pid': os.getpid(), 'backend': backend, 'frames': frames, 'profile_enabled': opts.enable_profiling,
        'import_ms': (load[0] - start[0]) / 1e6, 'session_load': span(load, loaded),
        'registered_request_ids': [r['request_id'] for r in registered],
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'clock': vars(time.get_clock_info('perf_counter')),
        'profiling_start_time_ns': session.get_profiling_start_time_ns() if opts.enable_profiling else None,
        'clock_samples': {'perf_ns': time.perf_counter_ns(), 'realtime_ns': time.time_ns()},
        'accel_fdinfo': accel_fdinfo(),
        'provider_options_extra': PROV_EXTRA,
    }
    c.send(metadata)
    try:
        while True:
            msg = c.recv()
            if msg[0] == 'counter':
                c.send(lat_counter(folder, msg[1]))
                continue
            if msg[0] == 'clock':
                c.send(stamp())
                continue
            if msg[0] == 'finish':
                assert seq == len(registered)
                prof = session.end_profiling() if opts.enable_profiling else None
                report = {'metadata': metadata, 'events': events, 'profile': prof}
                durable(folder / 'events.json', report)
                c.send(report)
                break
            assert msg[0] == 'run' and seq < len(registered)
            r = registered[seq]
            x = msg[1]
            assert x.shape == (1, 128, frames) and x.dtype == np.float32
            a = stamp()
            y = session.run(None, {'mel': x})[0]
            b = stamp()
            c.send(y)
            events.append(dict(r, pid=os.getpid(), ort_run_ordinal=seq, session_run=span(a, b), response_shape=list(y.shape)))
            seq += 1
    finally:
        c.close()


def validate(d, phase):
    limits(6)
    plan = read(d / 'private/plan.json')
    for b in ('baseline', 'candidate'):
        for f in FRAMES:
            m = plan['models'][b][str(f)]
            s = Path(m['source'])
            assert sha(s / 'encoder.onnx') == m['model_sha256']
            assert sha(s / 'encoder_contexts.bin') == m['context_sha256']
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(w['mel']) == w['mel_sha256']
            for ref in w['references'].values():
                assert sha(ref['path']) == ref['sha256']
    assert available() >= 16 * GIB


def run_child(d, control, action, args, space, rss_stop, timeout_s, tag, use_npu_env=True):
    folder = control / tag
    folder.mkdir(parents=True, exist_ok=True)
    if use_npu_env:
        runtime = asset(load_config(), 'npu_runtime_root') / 'ryzen-1.9.0-venv/bin/python'
        cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
               str(ROOT / 'npu/activate_npu.sh'), str(runtime), '-B', str(control / 'runner.py'),
               'child', '--control', str(control), '--action', action, str(d), *args]
    else:
        py = asset(load_config(), 'npu_export_python')
        cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
               str(ROOT / 'npu/activate_npu.sh'), str(py), '-B', str(control / 'runner.py'),
               'child', '--control', str(control), '--action', action, str(d), *args]
    r = guarded(['prlimit', '--as=' + str(space * GIB), '--core=0', *cmd], folder, {
        'memory_enforcement': f'{space}GiB AS, {rss_stop}GiB RSS stop',
        'host_reserve_gib': 8, 'rss_stop_gib': rss_stop, 'child_timeout_s': timeout_s})
    assert r['exit_code'] == 0 and not r['remaining_processes'], f'{tag} failed: {r}'
    return r


def controller(d, stage, control):
    limits(12)
    before = model_processes()
    assert not before, f'Model processes present: {before}'
    assert available() >= 16 * GIB
    state = {'status': 'running', 'stage': stage, 'completed': [], 'services_before': before}
    durable(control / 'result.json', state)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage in ('prepare', 'all'):
            if not (d / 'components.json').exists():
                state['phase'] = 'prepare'
                durable(control / 'result.json', state)
                run_child(d, control, 'prepare', [], 6, 4, 240, 'prepare', use_npu_env=True)
                state['completed'].append('prepare')
        if stage in ('compile', 'all'):
            comps = read(d / 'components.json')['items']
            for spec in comps:
                cid = spec['id']
                cdir = d / 'components' / cid
                if (cdir / 'evidence.json').exists() and read(cdir / 'evidence.json').get('status') == 'compiled_and_verified':
                    continue
                state['phase'] = f'compile:{cid}'
                durable(control / 'result.json', state)
                run_child(d, control, 'compile-one', [cid], 12, 8, 300, f'compile-{cid}', use_npu_env=True)
                shutil.copyfile(control / f'compile-{cid}/resources.json', cdir / 'exec/resources.json') if (cdir / 'exec').exists() else None
                (cdir / 'exec').mkdir(parents=True, exist_ok=True)
                shutil.copyfile(control / f'compile-{cid}/resources.json', cdir / 'exec/resources.json')
                state['completed'].append(cid)
        if stage in ('pack', 'all'):
            if not (d / 'packed/packed.json').exists():
                state['phase'] = 'pack'
                durable(control / 'result.json', state)
                run_child(d, control, 'pack', [], 6, 4, 240, 'pack', use_npu_env=True)
                state['completed'].append('pack')
        if stage in ('functional', 'all'):
            if not (d / 'private/functional/events.json').exists():
                state['phase'] = 'functional'
                durable(control / 'result.json', state)
                run_child(d, control, 'validate', ['functional'], 6, 4, 180, 'validate-functional', use_npu_env=True)
                run_child(d, control, 'group', ['functional'], 12, 8, 300, 'group-functional', use_npu_env=True)
                shutil.copyfile(control / 'group-functional/resources.json', d / 'private/functional/resources.json')
                state['completed'].append('functional')
        if stage in ('measure', 'all'):
            run_child(d, control, 'validate', ['measure'], 6, 4, 180, 'validate-measure', use_npu_env=True)
            for cell in CELLS:
                if (d / 'private' / cell / 'events.json').exists():
                    continue
                state['phase'] = f'measure:{cell}'
                durable(control / 'result.json', state)
                run_child(d, control, 'group', [cell], 12, 8, 300, f'group-{cell}', use_npu_env=True)
                shutil.copyfile(control / f'group-{cell}/resources.json', d / 'private' / cell / 'resources.json')
                state['completed'].append(cell)
        if stage in ('audit', 'all'):
            state['phase'] = 'audit'
            durable(control / 'result.json', state)
            run_child(d, control, 'audit', [], 6, 4, 300, 'audit', use_npu_env=True)
            state['completed'].append('audit')
    assert model_processes() == before
    state['status'] = 'completed'
    state['services_unchanged'] = True
    durable(control / 'result.json', state)
    return 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    lp = sub.add_parser('launch')
    lp.add_argument('directory', nargs='?', type=Path)
    lp.add_argument('--stage', default='all', choices=['prepare', 'compile', 'pack', 'functional', 'measure', 'audit', 'all'])
    cp = sub.add_parser('controller')
    cp.add_argument('directory', type=Path)
    cp.add_argument('--stage', required=True)
    cp.add_argument('--control', type=Path, required=True)
    ch = sub.add_parser('child')
    ch.add_argument('directory', type=Path)
    ch.add_argument('--control', type=Path, required=True)
    ch.add_argument('--action', required=True)
    ch.add_argument('arg', nargs='*')
    sw = sub.add_parser('shape-worker')
    sw.add_argument('directory', type=Path)
    sw.add_argument('--group', required=True)
    sw.add_argument('--frames', type=int, required=True)
    sw.add_argument('--fd', type=int, required=True)
    a = p.parse_args()

    if a.mode == 'launch':
        assert PLAN.is_file()
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]
        if a.directory is None:
            d = BASE / ('frontsplit-' + tag)
            d.mkdir(parents=True)
            durable(d / 'launch.json', {
                'created_utc': tag,
                'plan_sha256': sha(PLAN),
                'vaiml_config': VAIML_CFG,
                'runtime_provider_extra': PROV_EXTRA,
                'baseline_run': str(PREV_OPT3),
                'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            })
        else:
            d = a.directory.resolve()
            assert d.is_relative_to(BASE) and (d / 'launch.json').exists()
        control = d / 'controllers' / (a.stage + '-' + tag)
        control.mkdir(parents=True)
        shutil.copyfile(__file__, control / 'runner.py')
        sources = ['run_encoder_frontsplit.py', 'audit_encoder_frontsplit.py', 'run_encoder_opt3.py',
                   'run_encoder_optcall.py', 'run_encoder_pairfusion.py', 'run_encoder_c1.py',
                   'run_encoder_real_profile.py', 'run_encoder_latency.py', 'encoder_optaudit_stats.py',
                   'audit_encoder_diagnostics.py', 'audit_encoder_optaudit.py', 'audit_encoder_pairfusion.py',
                   'wide_gemm_probe.py']
        for name in sources:
            shutil.copyfile(ROOT / 'scripts' / name, control / name)
        durable(control / 'launch.json', {
            'stage': a.stage,
            'code': {k: sha(control / k) for k in sources},
            'plan_sha256': sha(PLAN),
            'startup_bytes': available(),
            'timeout_s': 3600,
        })
        cmd = ['env', 'PYTHONPATH=' + str(ROOT / 'scripts'), 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2',
               'MKL_NUM_THREADS=2', 'timeout', '--signal=TERM', '3600s', 'python3', '-B',
               control / 'runner.py', 'controller', d, '--stage', a.stage, '--control', control]
        shell = ('cd ' + shlex.quote(str(d)) + ' && ' + shlex.join(list(map(str, cmd)))
                 + ' >' + shlex.quote(str(control / 'controller.log'))
                 + ' 2>&1; tmux -L encoder-frontsplit wait-for -S ' + shlex.quote('fs-' + tag + '-done'))
        subprocess.run(['tmux', '-L', 'encoder-frontsplit', '-f', '/dev/null', 'new-session', '-d', '-s', 'fs-' + tag, shell], check=True)
        print(json.dumps({'run': str(d), 'control': str(control), 'signal': 'fs-' + tag + '-done'}))
        return 0
    if a.mode == 'controller':
        return controller(a.directory.resolve(), a.stage, a.control.resolve())
    if a.mode == 'shape-worker':
        assert a.directory.resolve().is_relative_to(BASE)
        shape_worker_frontsplit(a.directory.resolve(), a.group, a.frames, a.fd)
        return 0
    d = a.directory.resolve()
    assert d.is_relative_to(BASE)
    if a.action == 'prepare':
        prepare_components(d)
    elif a.action == 'compile-one':
        compile_one(d, a.arg[0])
    elif a.action == 'pack':
        pack_all(d)
    elif a.action == 'validate':
        validate(d, a.arg[0])
    elif a.action == 'group':
        from run_encoder_optcall import group_run
        (d / 'private' / a.arg[0]).mkdir(parents=True, exist_ok=True)
        group_run(d, a.arg[0], Path(__file__))
    elif a.action == 'audit':
        from audit_encoder_frontsplit import audit
        audit(d, a.control.resolve())
    else:
        raise ValueError(a.action)
    return 0


if __name__ == '__main__':
    sys.exit(main())
