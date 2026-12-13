"""Stage 3 (encoder-lite12): Untiled O3 use_lite=True tp_size=2 Transformer + fused conv_out (co_t12) + fused projection (t12_proj), reusing Stage 2 convonly_u{1,3,4} payloads."""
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
import tempfile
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
)
from run_encoder_frontsplit import ORIG_FRONT, WINDOW_PLAN, shape_worker_frontsplit

BASE = ROOT / 'results/encoder-lite12'
PLAN = ROOT / 'experiments/encoder-lite12/plan.json'
PREV_FS = ROOT / 'results/encoder-frontsplit/frontsplit-20261213T055500Z-18d6a6'
DEPLOY800 = ROOT / 'results/encoder-deployment/20261210T165040Z-c966bf'
TAIL_ROOT = ROOT / 'results/encoder-tail-windows/20261211T094442Z-2648b0'


def get_untiled_block_path(frames, name):
    if frames == 800:
        return DEPLOY800 / 'models' / name / 'model.onnx'
    return TAIL_ROOT / str(frames) / 'models' / name / 'model.onnx'


def _trim_mem():
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


def build_untiled_stack(frames, start, count, include_proj=False):
    import onnx
    from onnx import helper as h

    names = [f'block{n:02d}' for n in range(start, start + count)]
    if include_proj:
        names.append('projection')
    src_paths = [get_untiled_block_path(frames, n) for n in names]
    all_nodes, tensors, sources = [], {}, []
    first_input, last_output, prev_output, opsets = None, None, None, None
    for n, p in zip(names, src_paths):
        sources.append({'name': n, 'path': str(p), 'sha256': sha(p)})
        m = onnx.load(p)
        if first_input is None:
            first_input = copy.deepcopy(m.graph.input[0])
            opsets = list(m.opset_import)
        else:
            assert prev_output == m.graph.input[0].name
        prev_output = m.graph.output[0].name
        last_output = copy.deepcopy(m.graph.output[0])
        all_nodes.extend(list(m.graph.node))
        for t in m.graph.initializer:
            if t.name not in tensors:
                tensors[t.name] = t
        del m
    graph = h.make_graph(
        all_nodes,
        f'untiled_f{frames}_{start}_{count}_{int(include_proj)}',
        [first_input],
        [last_output],
        list(tensors.values()),
    )
    model = h.make_model(graph, opset_imports=opsets)
    model.ir_version = 9
    del all_nodes, tensors
    return model, sources


def build_untiled_convout_plus_t12(frames):
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T

    B = frames // 100
    orig_f = onnx.load(ORIG_FRONT)
    params = {v.name: nh.to_array(v) for v in orig_f.graph.initializer if v.name in ('position100', 'a.conv_out.weight')}
    del orig_f
    pos_b = np.tile(params['position100'], (B, 1))
    st, block_sources = build_untiled_stack(frames, 0, 12, include_proj=False)
    st_in = st.graph.input[0].name
    co_inits = [
        nh.from_array(np.array([B, 7680, 13], np.int64), 'sh_cf'),
        nh.from_array(np.array([B * 13, 7680], np.int64), 'sh_flat'),
        nh.from_array(np.ascontiguousarray(params['a.conv_out.weight']), 'a.conv_out.weight'),
        nh.from_array(np.ascontiguousarray(pos_b), 'position_b'),
    ]
    del params, pos_b
    co_nodes = [
        h.make_node('Reshape', ['v20', 'sh_cf'], ['cf'], name='cf'),
        h.make_node('Transpose', ['cf'], ['tm'], name='tm', perm=[0, 2, 1]),
        h.make_node('Reshape', ['tm', 'sh_flat'], ['v22'], name='flat'),
        h.make_node('Gemm', ['v22', 'a.conv_out.weight'], ['v23'], name='v23', transB=1),
        h.make_node('Add', ['v23', 'position_b'], [st_in], name='positioned'),
    ]
    inits = co_inits + list(st.graph.initializer)
    nodes = co_nodes + list(st.graph.node)
    out0 = copy.deepcopy(st.graph.output[0])
    opsets = list(st.opset_import)
    del st
    graph = h.make_graph(
        nodes,
        f'co_t12_f{frames}',
        [h.make_tensor_value_info('v20', T.FLOAT, [B, 480, 16, 13])],
        [out0],
        inits,
    )
    model = h.make_model(graph, opset_imports=opsets)
    model.ir_version = 9
    del nodes, inits
    return model, block_sources


def extract_pinfo_from_rai(compiled_rai):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([str(vaiml_tool()), '-m', td, '-c', str(compiled_rai), '-d', '1'],
                       check=True, stdout=subprocess.DEVNULL)
        for p in sorted(Path(td).rglob('partition-info.json')):
            return read(p)
    raise RuntimeError(f'No partition-info.json in {compiled_rai}')


def prepare_components(d):
    """Build 2 isolation proofs + 8 untiled window body components (co_t12 & t12_proj), verify full composed CPU semantic gate against M2."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper as nh

    limits(6)
    prev_plan = read(PREV_FS / 'private/plan.json')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    croot = d / 'prepared'
    croot.mkdir(parents=True, exist_ok=True)
    items = []

    # 1. Two isolation controls on untiled 1-layer block00 (800f)
    xr0 = np.fromfile(DEPLOY800 / 'block00/run/random_chain.input.f32', '<f4').reshape(104, 1024)
    xz0 = np.fromfile(DEPLOY800 / 'block00/run/zero_chain.input.f32', '<f4').reshape(104, 1024)
    for iso_id in ('iso_heads8_15', 'iso_ffn_hi2048'):
        cdir = croot / iso_id
        cdir.mkdir(parents=True, exist_ok=True)
        m, srcs = build_untiled_stack(800, 0, 1, include_proj=False)
        for t in m.graph.initializer:
            if iso_id == 'iso_heads8_15':
                if 'attn_out.weight' in t.name:
                    w = nh.to_array(t).copy()
                    w[:, :512] = 0.0
                    t.CopyFrom(nh.from_array(np.ascontiguousarray(w), t.name))
                elif any(k in t.name for k in ('ffn_up.', 'ffn_down.')):
                    t.CopyFrom(nh.from_array(np.zeros_like(nh.to_array(t)), t.name))
            else:
                if 'ffn_down.weight' in t.name:
                    w = nh.to_array(t).copy()
                    w[:, :2048] = 0.0
                    t.CopyFrom(nh.from_array(np.ascontiguousarray(w), t.name))
                elif 'attn_out.' in t.name:
                    t.CopyFrom(nh.from_array(np.zeros_like(nh.to_array(t)), t.name))
        mp = cdir / 'model.onnx'
        onnx.save_model(m, mp)
        onnx.checker.check_model(str(mp), full_check=True)
        iname = m.graph.input[0].name
        cs = ort.InferenceSession(str(mp), opts, providers=['CPUExecutionProvider'])
        cases = []
        for tag, x in [('random', xr0), ('zero', xz0)]:
            y = cs.run(None, {iname: x})[0]
            assert y.shape == (104, 1024) and np.isfinite(y).all()
            cases.append({
                'name': tag,
                'input': save(cdir / f'{tag}.input.f32', x),
                'expected': save(cdir / f'{tag}.expected.f32', y),
            })
        del cs
        items.append({
            'id': iso_id, 'kind': 'isolation', 'frames': 800,
            'model': str(mp), 'model_sha256': sha(mp), 'input_name': iname,
            'onnx_nodes': len(m.graph.node), 'sources': srcs, 'cases': cases,
        })

    # 2. First compute v20 via Stage 2 convonly_u{1,3,4} CPU sessions, then release conv sessions before loading Transformer!
    synth_by_f = {}
    for c in prev_plan['cases']:
        if c['cohort'] == 'synthetic':
            w = c['windows'][0]
            tag = 'zero' if c['id'].endswith('zero') else 'random'
            synth_by_f.setdefault(w['frames'], {})[tag] = w

    v20_cache = {}
    conv_sessions = {}
    for B in (1, 3, 4):
        cp = PREV_FS / 'prepared' / f'convonly_u{B}' / 'model.onnx'
        conv_sessions[B] = ort.InferenceSession(str(cp), opts, providers=['CPUExecutionProvider'])
    for f in FRAMES:
        wp = WINDOW_PLAN[f]
        for tag in ('zero', 'random'):
            w = synth_by_f[f][tag]
            mel = np.fromfile(w['mel'], '<f4').reshape(1, 128, f)
            pos = 0
            parts = []
            for ch in wp['conv_chunks']:
                chunk_mel = np.ascontiguousarray(mel[:, :, pos * 100:(pos + ch) * 100])
                parts.append(conv_sessions[ch].run(None, {'mel': chunk_mel})[0])
                pos += ch
            v20_cache[(f, tag)] = np.ascontiguousarray(np.concatenate(parts, axis=0))
    del conv_sessions
    _trim_mem()

    full_cpu_checks = {}
    for f in FRAMES:
        wp = WINDOW_PLAN[f]
        B = wp['convout_b']
        tokens = B * 13

        # Step A: build & run co_t12 alone, then release before building t12_proj (keeps RSS < 2 GiB!)
        co_m, co_srcs = build_untiled_convout_plus_t12(f)
        mid_name = co_m.graph.output[0].name
        co_nodes_n = len(co_m.graph.node)
        co_dir = croot / f'f{f}_co_t12'
        co_dir.mkdir(parents=True, exist_ok=True)
        co_mp = co_dir / 'model.onnx'
        onnx.save_model(co_m, co_mp)
        del co_m
        _trim_mem()
        onnx.shape_inference.infer_shapes_path(str(co_mp), str(co_mp), strict_mode=True)
        onnx.checker.check_model(str(co_mp), full_check=True)
        s_co = ort.InferenceSession(str(co_mp), opts, providers=['CPUExecutionProvider'])
        co_cases = []
        mids = {}
        for tag in ('zero', 'random'):
            v20 = v20_cache.pop((f, tag))
            mid = s_co.run(None, {'v20': v20})[0]
            mids[tag] = mid
            co_cases.append({
                'name': tag,
                'input': save(co_dir / f'{tag}.input.f32', v20),
                'expected': save(co_dir / f'{tag}.expected.f32', mid),
            })
        del s_co
        _trim_mem()

        # Step B: build & run t12_proj alone and verify full-Encoder CPU semantic gate against M2!
        tp_m, tp_srcs = build_untiled_stack(f, 12, 12, include_proj=True)
        assert mid_name == tp_m.graph.input[0].name
        tp_out_name = tp_m.graph.output[0].name
        tp_nodes_n = len(tp_m.graph.node)
        tp_dir = croot / f'f{f}_t12_proj'
        tp_dir.mkdir(parents=True, exist_ok=True)
        tp_mp = tp_dir / 'model.onnx'
        onnx.save_model(tp_m, tp_mp)
        del tp_m
        _trim_mem()
        onnx.shape_inference.infer_shapes_path(str(tp_mp), str(tp_mp), strict_mode=True)
        onnx.checker.check_model(str(tp_mp), full_check=True)
        s_tp = ort.InferenceSession(str(tp_mp), opts, providers=['CPUExecutionProvider'])
        tp_cases = []
        win_checks = {}
        for tag in ('zero', 'random'):
            w = synth_by_f[f][tag]
            exp_m2 = np.fromfile(w['references']['cpu']['path'], '<f4').reshape(tokens, 2048)
            mid = mids[tag]
            got = s_tp.run(None, {mid_name: mid})[0]
            cm = metric(got, exp_m2)
            assert cm['max_abs'] <= 1e-4 and cm['mean_abs'] <= 1e-5 and cm['relative_l2'] <= 1e-4, f'Full CPU gate failed {f} {tag}: {cm}'
            win_checks[tag] = cm
            tp_cases.append({
                'name': tag,
                'input': save(tp_dir / f'{tag}.input.f32', mid),
                'expected': save(tp_dir / f'{tag}.expected.f32', exp_m2),
            })
        del s_tp, mids
        _trim_mem()
        full_cpu_checks[str(f)] = win_checks
        items.append({
            'id': f'f{f}_co_t12', 'kind': 'co_t12', 'frames': f,
            'model': str(co_mp), 'model_sha256': sha(co_mp), 'input_name': 'v20',
            'output_name': mid_name, 'onnx_nodes': co_nodes_n,
            'sources': co_srcs, 'cases': co_cases,
        })
        items.append({
            'id': f'f{f}_t12_proj', 'kind': 't12_proj', 'frames': f,
            'model': str(tp_mp), 'model_sha256': sha(tp_mp), 'input_name': mid_name,
            'output_name': tp_out_name, 'onnx_nodes': tp_nodes_n,
            'sources': tp_srcs, 'cases': tp_cases,
        })

    gc.collect()
    durable(d / 'components.json', {
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': PROV_EXTRA,
        'orig_front': str(ORIG_FRONT),
        'orig_front_sha256': sha(ORIG_FRONT),
        'full_encoder_cpu_semantic_checks': full_cpu_checks,
        'items': items,
    })
    print('PREPARED 10 COMPONENTS (2 ISO + 8 BODY), FULL ENCODER CPU CHECKS:', json.dumps(full_cpu_checks))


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
    pinfo = extract_pinfo_from_rai(folder / 'compiled/compiled.rai')
    assert pinfo.get('use_lite') is True, f'Expected use_lite=True, got {pinfo}'
    assert pinfo.get('tp_size') == 2 and pinfo.get('enable_preemption') == 0, pinfo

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
        entry = {'runs': runs, 'vs_cpu': metric(y, exp)}
        if spec['kind'] == 'isolation':
            delta_npu = y - x
            delta_cpu = exp - x
            dm = metric(delta_npu, delta_cpu)
            N = delta_npu.shape[1]
            q_rel = [metric(delta_npu[:, q*(N//4):(q+1)*(N//4)], delta_cpu[:, q*(N//4):(q+1)*(N//4)])['relative_l2'] for q in range(4)]
            assert dm['relative_l2'] < 0.05 and all(v < 0.05 for v in q_rel), (dm, q_rel)
            entry['isolated_delta_vs_cpu'] = dm
            entry['quarter_col_rel_l2'] = q_rel
        case_reports[c['name']] = entry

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
        'frames': spec['frames'],
        'source_model': spec['model'],
        'source_model_sha256': spec['model_sha256'],
        'compile_s': round(compile_s, 3),
        'assignment': dict(counts),
        'partition_info': {k: pinfo.get(k) for k in ('overlay', 'tp_size', 'dp_size', 'enable_preemption', 'data_movement', 'aiecompiler_time_ms', 'use_lite', 'egops')},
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

    # Pre-decode reused Stage 2 convonly_u{1,3,4}
    reused_conv = {}
    for B in (1, 3, 4):
        cid = f'convonly_u{B}'
        csrc = PREV_FS / 'components' / cid
        ev = read(csrc / 'evidence.json')
        assert ev['all_npu'] and ev['status'] == 'compiled_and_verified'
        cdec = out / 'extracted_conv' / cid
        cpkg = decode_bin(csrc, cdec)
        assert len(cpkg['metaDef']) == 1
        reused_conv[cid] = (csrc, cdec, cpkg, cpkg['metaDef'][0]['vaimlParam']['subgraphName'])

    comps_by_id = {x['id']: x for x in read(d / 'components.json')['items']}
    models_map = {'baseline': {}, 'candidate': {}}

    for f in FRAMES:
        base_dir = PREV_FS / 'packed/models' / str(f)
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

        comp_dirs = {}
        for ch in conv_chunks:
            cid = f'convonly_u{ch}'
            comp_dirs[cid] = reused_conv[cid]

        for bkey in ('co_t12', 't12_proj'):
            full_id = f'f{f}_{bkey}'
            bsrc = d / 'components' / full_id
            bev = read(bsrc / 'evidence.json')
            assert bev['all_npu'] and bev['status'] == 'compiled_and_verified'
            bdec = target / 'extracted' / bkey
            bpkg = decode_bin(bsrc, bdec)
            assert len(bpkg['metaDef']) == 1
            comp_dirs[bkey] = (bsrc, bdec, bpkg, bpkg['metaDef'][0]['vaimlParam']['subgraphName'])

        all_subgraphs, all_binaries, all_shapes, all_gops = [], [], {}, []
        gops_header = None
        comp_records = {}
        for cname, (csrc, cdec, cpkg, oldname) in comp_dirs.items():
            shutil.copytree(cdec / oldname, native / cname)
            part = read(native / cname / 'partition-info.json')
            assert part.get('enable_preemption') == 0, f'{cname} preemption not 0'
            if cname in ('co_t12', 't12_proj'):
                assert part.get('use_lite') is True and part.get('tp_size') == 2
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
                'use_lite': bool(part.get('use_lite', False)),
                'reused_from_frontsplit': cname.startswith('convonly_u'),
            }

        # Outer encoder.onnx: 3 EPContexts for 400f (0 CPU ops!), 4 EPContexts for 500/700/800f!
        orig_model = onnx.load(base_dir / 'encoder.onnx', load_external_data=False)
        with tarfile.open(base_dir / 'encoder_contexts.bin') as archive:
            base_pkg = json.load(archive.extractfile('context.json'))
        ep_template = copy.deepcopy(next(n for n in orig_model.graph.node if n.op_type == 'EPContext'))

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

        new_nodes, new_inits, new_vis, ep_specs = [], [], [], []
        if len(conv_chunks) == 1:
            cid = f'convonly_u{conv_chunks[0]}'
            new_nodes.append(make_ep(0, ['mel'], ['v20'], read(comp_dirs[cid][0] / 'evidence.json')['source_model']))
            ep_specs.append((cid, ['mel'], ['v20']))
            new_vis.append(h.make_tensor_value_info('v20', T.FLOAT, [blocks, 480, 16, 13]))
        else:
            pos = 0
            conv_outs = []
            for ci, ch in enumerate(conv_chunks):
                cid = f'convonly_u{ch}'
                m_chunk = f'mel_chunk{ci}'
                new_inits.append(nh.from_array(np.array([pos * 100], np.int64), f'{m_chunk}_start'))
                new_inits.append(nh.from_array(np.array([(pos + ch) * 100], np.int64), f'{m_chunk}_end'))
                new_inits.append(nh.from_array(np.array([2], np.int64), f'{m_chunk}_axis'))
                new_nodes.append(h.make_node('Slice', ['mel', f'{m_chunk}_start', f'{m_chunk}_end', f'{m_chunk}_axis'], [m_chunk], name=m_chunk))
                new_vis.append(h.make_tensor_value_info(m_chunk, T.FLOAT, [1, 128, ch * 100]))
                c_out = f'conv_chunk{ci}'
                new_nodes.append(make_ep(len(ep_specs), [m_chunk], [c_out], read(comp_dirs[cid][0] / 'evidence.json')['source_model']))
                ep_specs.append((cid, [m_chunk], [c_out]))
                new_vis.append(h.make_tensor_value_info(c_out, T.FLOAT, [ch, 480, 16, 13]))
                conv_outs.append(c_out)
                pos += ch
            assert pos == blocks
            new_nodes.append(h.make_node('Concat', conv_outs, ['v20'], name='conv_concat', axis=0))
            new_vis.append(h.make_tensor_value_info('v20', T.FLOAT, [blocks, 480, 16, 13]))

        mid_name = comps_by_id[f'f{f}_co_t12']['output_name']
        out_name = orig_model.graph.output[0].name
        assert out_name == comps_by_id[f'f{f}_t12_proj']['output_name']

        new_nodes.append(make_ep(len(ep_specs), ['v20'], [mid_name], read(comp_dirs['co_t12'][0] / 'evidence.json')['source_model']))
        ep_specs.append(('co_t12', ['v20'], [mid_name]))
        new_vis.append(h.make_tensor_value_info(mid_name, T.FLOAT, [tokens, 1024]))

        new_nodes.append(make_ep(len(ep_specs), [mid_name], [out_name], read(comp_dirs['t12_proj'][0] / 'evidence.json')['source_model']))
        ep_specs.append(('t12_proj', [mid_name], [out_name]))

        new_graph = h.make_graph(
            new_nodes, orig_model.graph.name,
            list(orig_model.graph.input), list(orig_model.graph.output),
            new_inits, value_info=new_vis,
        )
        new_model = h.make_model(new_graph, opset_imports=list(orig_model.opset_import))
        new_model.ir_version = orig_model.ir_version
        onnx.save_model(new_model, target / 'encoder.onnx')
        onnx.checker.check_model(str(target / 'encoder.onnx'))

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

    # Build evaluation plan pointing baseline references to Stage 2 (c1e78e2) functional outputs!
    prev_plan = read(PREV_FS / 'private/plan.json')
    cases = copy.deepcopy(prev_plan['cases'])
    for c in cases:
        for w in c['windows']:
            ref_path = PREV_FS / 'private/functional' / (w['key'] + '.candidate.f32')
            assert ref_path.is_file()
            w['references']['baseline'] = {'path': str(ref_path), 'sha256': sha(ref_path)}
    groups = {g: manifest(cases, g) for g in ('functional', *CELLS)}
    assert all(len(g['requests']) == (36 if k == 'functional' else 28) for k, g in groups.items())
    p = d / 'private/plan.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    durable(p, {
        'baseline_run': str(PREV_FS),
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': PROV_EXTRA,
        'models': models_map,
        'cases': cases,
        'groups': groups,
        'candidate_contexts': {str(f): len(WINDOW_PLAN[f]['conv_chunks']) + 2 for f in FRAMES},
        'baseline_contexts': {str(f): len(WINDOW_PLAN[f]['conv_chunks']) + 8 for f in FRAMES},
    })
    durable(out / 'packed.json', {'status': 'packed', 'models': models_map, 'plan_sha256': sha(p)})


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


def run_child(d, control, action, args, space, rss_stop, timeout_s, tag):
    folder = control / tag
    folder.mkdir(parents=True, exist_ok=True)
    runtime = asset(load_config(), 'npu_runtime_root') / 'ryzen-1.9.0-venv/bin/python'
    cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
           str(ROOT / 'npu/activate_npu.sh'), str(runtime), '-B', str(control / 'runner.py'),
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
                run_child(d, control, 'prepare', [], 6, 4, 240, 'prepare')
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
                run_child(d, control, 'compile-one', [cid], 12, 8, 360, f'compile-{cid}')
                (cdir / 'exec').mkdir(parents=True, exist_ok=True)
                shutil.copyfile(control / f'compile-{cid}/resources.json', cdir / 'exec/resources.json')
                state['completed'].append(cid)
        if stage in ('pack', 'all'):
            if not (d / 'packed/packed.json').exists():
                state['phase'] = 'pack'
                durable(control / 'result.json', state)
                run_child(d, control, 'pack', [], 6, 4, 240, 'pack')
                state['completed'].append('pack')
        if stage in ('functional', 'all'):
            if not (d / 'private/functional/events.json').exists():
                state['phase'] = 'functional'
                durable(control / 'result.json', state)
                run_child(d, control, 'validate', ['functional'], 6, 4, 180, 'validate-functional')
                run_child(d, control, 'group', ['functional'], 12, 8, 300, 'group-functional')
                shutil.copyfile(control / 'group-functional/resources.json', d / 'private/functional/resources.json')
                state['completed'].append('functional')
        if stage in ('measure', 'all'):
            run_child(d, control, 'validate', ['measure'], 6, 4, 180, 'validate-measure')
            for cell in CELLS:
                if (d / 'private' / cell / 'events.json').exists():
                    continue
                state['phase'] = f'measure:{cell}'
                durable(control / 'result.json', state)
                run_child(d, control, 'group', [cell], 12, 8, 300, f'group-{cell}')
                shutil.copyfile(control / f'group-{cell}/resources.json', d / 'private' / cell / 'resources.json')
                state['completed'].append(cell)
        if stage in ('audit', 'all'):
            state['phase'] = 'audit'
            durable(control / 'result.json', state)
            run_child(d, control, 'audit', [], 6, 4, 300, 'audit')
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
    ch.add_argument('--control', type=Path, required=True)
    ch.add_argument('--action', required=True)
    ch.add_argument('directory', type=Path)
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
            d = BASE / ('lite12-' + tag)
            d.mkdir(parents=True)
            durable(d / 'launch.json', {
                'created_utc': tag,
                'plan_sha256': sha(PLAN),
                'vaiml_config': VAIML_CFG,
                'runtime_provider_extra': PROV_EXTRA,
                'baseline_run': str(PREV_FS),
                'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            })
        else:
            d = a.directory.resolve()
            assert d.is_relative_to(BASE) and (d / 'launch.json').exists()
        control = d / 'controllers' / (a.stage + '-' + tag)
        control.mkdir(parents=True)
        shutil.copyfile(__file__, control / 'runner.py')
        sources = ['run_encoder_lite12.py', 'audit_encoder_lite12.py', 'run_encoder_frontsplit.py',
                   'run_encoder_opt3.py', 'run_encoder_optcall.py', 'run_encoder_pairfusion.py',
                   'run_encoder_c1.py', 'run_encoder_real_profile.py', 'run_encoder_latency.py',
                   'encoder_optaudit_stats.py', 'audit_encoder_diagnostics.py',
                   'audit_encoder_optaudit.py', 'audit_encoder_pairfusion.py', 'wide_gemm_probe.py']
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
                 + ' 2>&1; tmux -L encoder-lite12 wait-for -S ' + shlex.quote('l12-' + tag + '-done'))
        subprocess.run(['tmux', '-L', 'encoder-lite12', '-f', '/dev/null', 'new-session', '-d', '-s', 'l12-' + tag, shell], check=True)
        print(json.dumps({'run': str(d), 'control': str(control), 'signal': 'l12-' + tag + '-done'}))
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
        from audit_encoder_lite12 import audit
        audit(d, a.control.resolve())
    else:
        raise ValueError(a.action)
    return 0


if __name__ == '__main__':
    sys.exit(main())
