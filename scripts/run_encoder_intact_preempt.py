"""Stage 5 (encoder-intact-preempt): Remove frontsplit (v20 split + Conv3 in_tile=240) and hardware preemption disablement.

Architecture:
- Intact 100-frame 5ab2861 frontend_100 (Conv1=120/Conv2=480/Conv3=480 + Transpose + Reshape + conv_out + pos_emb)
- Untiled M2 Transformer + projection in two segments (t12_a: layers 0..11; t12_proj: layers 12..23 + post_norm + projection)
- VAIML optimize_level=3, preferred_data_storage="auto", default hardware preemption ENABLED (enable_preemption=1)
- Zero-copy POSIX SharedMemory IPC + pre-bound ORT IOBinding + intra_op_num_threads=1
Evaluates BOTH:
1) 2-round AB/BA ablation vs 05bd819 (67bc8a7 lite12 + frontsplit + nopreempt, also with SHM+IOBinding+intra=1)
2) 4-round contemporaneous Native Vulkan GPU vs clean NPU (exact 0e142b1 / 1121d50 protocol)
"""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import io
import json
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_c1 import guarded, descendants, still_owned
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha, gpu_memory, native_signatures
from run_encoder_pairfusion import GIB, limits, metric, read, save
from run_encoder_latency import stamp, span, counter as lat_counter, accel_fdinfo
from run_encoder_optcall import manifest
from run_encoder_opt3 import (
    FRAMES, CELLS, PREV_WIDER, DEPLOY800,
    vaiml_tool, xrt_own_pid, decode_bin,
)
from run_encoder_lite12 import build_untiled_stack, extract_pinfo_from_rai, _trim_mem

BASE = ROOT / 'results/encoder-intact-preempt'
PLAN = ROOT / 'experiments/encoder-intact-preempt/plan.json'
REAL = ROOT / 'results/encoder-real-mel/20261211T105235Z-03ba34'
PREV_LITE12 = ROOT / 'results/encoder-lite12/lite12-20261213T083242Z-7de96c'

VAIML_CFG = {'optimize_level': 3, 'preferred_data_storage': 'auto'}
PROV_EXTRA_CAND = {}
PROV_EXTRA_BASE = {'enable_preemption': '0'}
CAND_CONTEXTS = {400: 6, 500: 7, 700: 9, 800: 10}
BASE_CONTEXTS = {400: 3, 500: 4, 700: 4, 800: 4}


def npu_compile_session_preempt(model_path, folder, ep_cfg_path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_profiling = True
    opts.profile_file_prefix = str(folder / 'profile')
    opts.add_session_config_entry('ep.context_enable', '1')
    opts.add_session_config_entry('ep.context_file_path', str(folder / 'context.onnx'))
    opts.add_session_config_entry('ep.context_embed_mode', '0')
    p_opts = {
        'config_file': str(ep_cfg_path),
        'cache_dir': str(folder),
        'cache_key': 'compiled',
        'enable_cache_file_io_in_mem': '0',
    }

    class Strict(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            assert providers and 'VitisAIExecutionProvider' in providers, 'CPU retry refused'
            return super().set_providers(providers, provider_options)

    s = Strict(
        str(model_path), sess_options=opts,
        providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
        provider_options=[p_opts, {}],
    )
    s.disable_fallback()
    return s


def prepare_components(d):
    """Build 1 intact frontend ref + 2 isolation controls + 8 untiled body components (t12_a, t12_proj); verify full-Encoder CPU semantic gate."""
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    import onnxruntime as ort

    limits(6)
    prev_plan = read(PREV_LITE12 / 'private/plan.json')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1

    croot = d / 'prepared'
    croot.mkdir(parents=True, exist_ok=True)
    items = []

    # 1. Exact unchanged intact 100-frame frontend from 5ab2861 (NO v20 split, NO Conv3 in_tile=240)
    f_prep = read(PREV_WIDER / 'prepared.json')
    f_model = PREV_WIDER / 'candidate/model.onnx'
    assert sha(f_model) == f_prep['graph_sha256']
    f_blocks = f_prep['blocks']
    picked = [
        next(b for b in f_blocks if b['cohort'] == 'synthetic' and b['group'] == 'zero' and b['block'] == 0),
        next(b for b in f_blocks if b['cohort'] == 'synthetic' and b['group'] == 'zero' and b['block'] == 1),
        next(b for b in f_blocks if b['cohort'] == 'synthetic' and b['group'] == 'random' and b['block'] == 0),
        next(b for b in f_blocks if b['cohort'] == 'synthetic' and b['group'] == 'random' and b['block'] == 1),
        next(b for b in f_blocks if b['cohort'] == 'synthetic' and b['group'] == 'random' and b['block'] == 2),
    ]
    items.append({
        'id': 'frontend',
        'kind': 'frontend',
        'frames': 100,
        'model': str(f_model),
        'model_sha256': f_prep['graph_sha256'],
        'input_name': 'mel',
        'cases': [{'name': f"{b['group']}_b{b['block']}", 'input': b['input'], 'expected': b['expected']} for b in picked],
    })

    # 2. Two isolation controls on untiled 1-layer block00 (800f) to re-prove zero missing heads/neurons with enable_preemption=1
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
        del cs, m
        items.append({
            'id': iso_id, 'kind': 'isolation', 'frames': 800,
            'model': str(mp), 'model_sha256': sha(mp), 'input_name': iname,
            'sources': srcs, 'cases': cases,
        })
    _trim_mem()

    # 3. Compute intact frontend CPU outputs for all 4 shapes x (zero, random), then release frontend session
    synth_by_f = {}
    for c in prev_plan['cases']:
        if c['cohort'] == 'synthetic':
            w = c['windows'][0]
            tag = 'zero' if c['id'].endswith('zero') else 'random'
            synth_by_f.setdefault(w['frames'], {})[tag] = w

    front_out_cache = {}
    fsess = ort.InferenceSession(str(f_model), opts, providers=['CPUExecutionProvider'])
    for f in FRAMES:
        blocks = f // 100
        for tag in ('zero', 'random'):
            w = synth_by_f[f][tag]
            mel = np.fromfile(w['mel'], '<f4').reshape(1, 128, f)
            parts = []
            for bi in range(blocks):
                chunk = np.ascontiguousarray(mel[:, :, bi * 100:(bi + 1) * 100])
                out_b = fsess.run(None, {'mel': chunk})[0]
                assert out_b.shape == (13, 1024), out_b.shape
                parts.append(out_b)
            front_out_cache[(f, tag)] = np.ascontiguousarray(np.concatenate(parts, axis=0))
    del fsess
    _trim_mem()

    # 4. Stream-build t12_a (layers 0..11) and t12_proj (layers 12..23 + proj), checking full composed CPU semantic gate vs M2!
    full_cpu_checks = {}
    for f in FRAMES:
        tokens = f // 100 * 13

        # Step A: t12_a (layers 0..11)
        ta_m, ta_srcs = build_untiled_stack(f, 0, 12, include_proj=False)
        ta_in_name = ta_m.graph.input[0].name
        ta_out_name = ta_m.graph.output[0].name
        ta_nodes_n = len(ta_m.graph.node)
        ta_dir = croot / f'f{f}_t12_a'
        ta_dir.mkdir(parents=True, exist_ok=True)
        ta_mp = ta_dir / 'model.onnx'
        onnx.save_model(ta_m, ta_mp)
        del ta_m
        _trim_mem()
        onnx.shape_inference.infer_shapes_path(str(ta_mp), str(ta_mp), strict_mode=True)
        onnx.checker.check_model(str(ta_mp), full_check=True)
        s_ta = ort.InferenceSession(str(ta_mp), opts, providers=['CPUExecutionProvider'])
        ta_cases, mids = [], {}
        for tag in ('zero', 'random'):
            fin = front_out_cache.pop((f, tag))
            mid = s_ta.run(None, {ta_in_name: fin})[0]
            assert mid.shape == (tokens, 1024)
            mids[tag] = mid
            ta_cases.append({
                'name': tag,
                'input': save(ta_dir / f'{tag}.input.f32', fin),
                'expected': save(ta_dir / f'{tag}.expected.f32', mid),
            })
        del s_ta
        _trim_mem()

        # Step B: t12_proj (layers 12..23 + projection)
        tp_m, tp_srcs = build_untiled_stack(f, 12, 12, include_proj=True)
        assert ta_out_name == tp_m.graph.input[0].name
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
        tp_cases, win_checks = [], {}
        for tag in ('zero', 'random'):
            w = synth_by_f[f][tag]
            exp_m2 = np.fromfile(w['references']['cpu']['path'], '<f4').reshape(tokens, 2048)
            mid = mids[tag]
            got = s_tp.run(None, {ta_out_name: mid})[0]
            cm = metric(got, exp_m2)
            assert cm['max_abs'] <= 1e-4 and cm['mean_abs'] <= 1e-5 and cm['relative_l2'] <= 1e-4, f'CPU gate failed {f} {tag}: {cm}'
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
            'id': f'f{f}_t12_a', 'kind': 't12_a', 'frames': f,
            'model': str(ta_mp), 'model_sha256': sha(ta_mp),
            'input_name': ta_in_name, 'output_name': ta_out_name,
            'onnx_nodes': ta_nodes_n, 'sources': ta_srcs, 'cases': ta_cases,
        })
        items.append({
            'id': f'f{f}_t12_proj', 'kind': 't12_proj', 'frames': f,
            'model': str(tp_mp), 'model_sha256': sha(tp_mp),
            'input_name': ta_out_name, 'output_name': tp_out_name,
            'onnx_nodes': tp_nodes_n, 'sources': tp_srcs, 'cases': tp_cases,
        })

    assert len(items) == 11
    durable(d / 'components.json', {
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra_candidate': PROV_EXTRA_CAND,
        'runtime_provider_extra_baseline': PROV_EXTRA_BASE,
        'frontend_source': str(f_model),
        'frontend_source_sha256': f_prep['graph_sha256'],
        'full_encoder_cpu_semantic_checks': full_cpu_checks,
        'items': items,
    })
    print('PREPARED 11 COMPONENTS (1 FRONT + 2 ISO + 8 BODY), FULL CPU CHECKS:', json.dumps(full_cpu_checks))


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
    s = npu_compile_session_preempt(mpath, folder, folder / 'ep-config.json')
    compile_s = time.perf_counter() - t0
    counts = Counter()
    for f in folder.glob('compiled/**/operator_assignment.json'):
        counts.update({x['name']: int(x['nodeNum']) for x in read(f)['deviceStat']})
    assert counts.get('VAIML', 0) > 0 and counts.get('CPU', 0) == 0, f'Bad assignment: {dict(counts)}'
    pinfo = extract_pinfo_from_rai(folder / 'compiled/compiled.rai')
    assert pinfo.get('use_lite') is True, f'Expected use_lite=True, got {pinfo}'
    assert pinfo.get('tp_size') == 2, f'Expected tp_size=2, got {pinfo}'
    assert pinfo.get('enable_preemption') == 1, f'Expected enable_preemption=1, got {pinfo}'

    iname = spec['input_name'] or s.get_inputs()[0].name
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
            q_rel = [metric(delta_npu[:, q * (N // 4):(q + 1) * (N // 4)],
                            delta_cpu[:, q * (N // 4):(q + 1) * (N // 4)])['relative_l2'] for q in range(4)]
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

    # Decode shared intact frontend_100
    front_src = d / 'components/frontend'
    fev = read(front_src / 'evidence.json')
    assert fev['all_npu'] and fev['status'] == 'compiled_and_verified'
    front_dec = out / 'extracted_frontend'
    front_pkg = decode_bin(front_src, front_dec)
    assert len(front_pkg['metaDef']) == 1
    front_oldname = front_pkg['metaDef'][0]['vaimlParam']['subgraphName']

    comps_by_id = {x['id']: x for x in read(d / 'components.json')['items']}
    prev_lite_plan = read(PREV_LITE12 / 'private/plan.json')
    models_map = {'baseline': {}, 'candidate': {}}

    for f in FRAMES:
        # Baseline for ablation: 67bc8a7 (lite12) models (run with 05bd819 SHM+IOBinding+intra=1, enable_preemption=0)
        bm = prev_lite_plan['models']['candidate'][str(f)]
        bdir = Path(bm['source'])
        assert sha(bdir / 'encoder.onnx') == bm['model_sha256']
        assert sha(bdir / 'encoder_contexts.bin') == bm['context_sha256']
        models_map['baseline'][str(f)] = {
            'source': str(bdir),
            'model_sha256': bm['model_sha256'],
            'context_sha256': bm['context_sha256'],
        }

        # Template base from PREV_WIDER (pre-opt3, clean preemption-enabled template)
        tmpl_dir = PREV_WIDER / 'packed/models' / str(f)
        orig_model = onnx.load(tmpl_dir / 'encoder.onnx', load_external_data=False)
        with tarfile.open(tmpl_dir / 'encoder_contexts.bin') as archive:
            base_pkg = json.load(archive.extractfile('context.json'))
        ep_template = copy.deepcopy(next(n for n in orig_model.graph.node if n.op_type == 'EPContext'))

        target = out / 'models' / str(f)
        target.mkdir(parents=True)
        native = target / 'compiled'
        native.mkdir()

        blocks = f // 100
        tokens = blocks * 13

        comp_dirs = {'frontend': (front_src, front_dec, front_pkg, front_oldname)}
        for bkey in ('t12_a', 't12_proj'):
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
            assert part.get('enable_preemption') == 1, f'{cname} preemption not 1: {part}'
            assert part.get('use_lite') is True and part.get('tp_size') == 2, f'{cname} not use_lite/tp2: {part}'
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
                'enable_preemption': 1,
                'use_lite': True,
                'tp_size': 2,
            }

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

        # Outer encoder.onnx: Split(B x 100f) -> B x EPContext(frontend) -> Concat(axis=0) -> EPContext(t12_a) -> EPContext(t12_proj)
        new_nodes, new_inits, new_vis, ep_specs = [], [], [], []
        new_inits.append(nh.from_array(np.array([100] * blocks, np.int64), 'split_sizes'))
        mel_chunks = [f'mel_b{bi}' for bi in range(blocks)]
        new_nodes.append(h.make_node('Split', ['mel', 'split_sizes'], mel_chunks, name='mel_split', axis=2))
        front_outs = []
        front_src_model = fev['source_model']
        for bi in range(blocks):
            new_vis.append(h.make_tensor_value_info(mel_chunks[bi], T.FLOAT, [1, 128, 100]))
            fout = f'front_b{bi}'
            new_nodes.append(make_ep(bi, [mel_chunks[bi]], [fout], front_src_model))
            ep_specs.append(('frontend', [mel_chunks[bi]], [fout]))
            new_vis.append(h.make_tensor_value_info(fout, T.FLOAT, [13, 1024]))
            front_outs.append(fout)

        t12a_in = comps_by_id[f'f{f}_t12_a']['input_name']
        mid_name = comps_by_id[f'f{f}_t12_a']['output_name']
        out_name = orig_model.graph.output[0].name
        assert out_name == comps_by_id[f'f{f}_t12_proj']['output_name']

        new_nodes.append(h.make_node('Concat', front_outs, [t12a_in], name='front_concat', axis=0))
        new_vis.append(h.make_tensor_value_info(t12a_in, T.FLOAT, [tokens, 1024]))

        new_nodes.append(make_ep(blocks, [t12a_in], [mid_name], read(comp_dirs['t12_a'][0] / 'evidence.json')['source_model']))
        ep_specs.append(('t12_a', [t12a_in], [mid_name]))
        new_vis.append(h.make_tensor_value_info(mid_name, T.FLOAT, [tokens, 1024]))

        new_nodes.append(make_ep(blocks + 1, [mid_name], [out_name], read(comp_dirs['t12_proj'][0] / 'evidence.json')['source_model']))
        ep_specs.append(('t12_proj', [mid_name], [out_name]))

        assert len(ep_specs) == CAND_CONTEXTS[f]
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

        new_pkg = copy.deepcopy(base_pkg)
        new_pkg['metaDef'] = new_defs
        new_pkg['config']['cacheDir'] = str(target)
        new_pkg['config']['cacheKey'] = 'compiled'
        new_pkg['cacheFiles'] = ['context.json', 'compiled.rai']
        new_pkg['config']['sessionOptions'].pop('enable_preemption', None)
        new_pkg['config']['sessionOptions'].update(
            cache_dir=str(target), cache_key='compiled', config_file=str(target / 'frontend-ep-config.json'))
        base_info = copy.deepcopy(read(tmpl_dir / 'compiled/flexml_info.json'))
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
            'blocks': blocks,
            'ep_sequence': [c for c, _, _ in ep_specs],
            'context_count': len(ep_specs),
            'model_sha256': sha(target / 'encoder.onnx'),
            'context_sha256': sha(target / 'encoder_contexts.bin'),
            'rai_sha256': sha(native / 'compiled.rai'),
            'components': comp_records,
            'vaiml_config': VAIML_CFG,
            'enable_preemption': 1,
            'max_spill_buffer_size': max_spill,
        }
        durable(target / 'evidence.json', ev)
        models_map['candidate'][str(f)] = {
            'source': str(target),
            'model_sha256': ev['model_sha256'],
            'context_sha256': ev['context_sha256'],
            'ep_sequence': ev['ep_sequence'],
            'context_count': ev['context_count'],
        }

    # Build ablation evaluation plan (same 6 real + 8 synthetic cases; baseline = 67bc8a7/05bd819)
    cases = copy.deepcopy(prev_lite_plan['cases'])
    for c in cases:
        for w in c['windows']:
            ref_path = PREV_LITE12 / 'private/functional' / (w['key'] + '.candidate.f32')
            assert ref_path.is_file()
            w['references']['baseline'] = {'path': str(ref_path), 'sha256': sha(ref_path)}
    groups = {g: manifest(cases, g) for g in ('functional', *CELLS)}
    assert all(len(g['requests']) == (36 if k == 'functional' else 28) for k, g in groups.items())
    p = d / 'private/plan.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    durable(p, {
        'baseline_run': str(PREV_LITE12),
        'baseline_commit': '05bd819',
        'runtime_provider_extra': {'baseline': PROV_EXTRA_BASE, 'candidate': PROV_EXTRA_CAND},
        'models': models_map,
        'cases': cases,
        'groups': groups,
        'candidate_contexts': {str(f): CAND_CONTEXTS[f] for f in FRAMES},
        'baseline_contexts': {str(f): BASE_CONTEXTS[f] for f in FRAMES},
    })
    durable(out / 'pack.json', {'status': 'packed', 'models': models_map, 'plan_sha256': sha(p)})


def shape_worker_shm(directory, group, frames, fd, shm_in_name, shm_out_name):
    import numpy as np
    start = stamp()
    import onnxruntime as ort

    plan = read(directory / 'private/plan.json')
    backend = 'baseline' if group.endswith('baseline') else 'candidate'
    model = plan['models'][backend][str(frames)]
    prov_extra = plan['runtime_provider_extra'][backend]
    folder = directory / 'private' / group / str(frames)
    folder.mkdir(parents=True, exist_ok=True)
    registered = [r for r in plan['groups'][group]['requests'] if r['frames'] == frames]
    tokens = frames // 100 * 13

    shm_in = shared_memory.SharedMemory(name=shm_in_name)
    shm_out = shared_memory.SharedMemory(name=shm_out_name)
    in_buf = np.ndarray((1, 128, frames), dtype=np.float32, buffer=shm_in.buf)
    out_buf = np.ndarray((tokens, 2048), dtype=np.float32, buffer=shm_out.buf)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_profiling = group == 'functional'
    opts.profile_file_prefix = str(folder / 'profile')

    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers, provider_options)

    p_opts = {'cache_dir': str(folder / 'runtime'), **prov_extra}
    load = stamp()
    session = StrictSession(
        str(Path(model['source']) / 'encoder.onnx'),
        sess_options=opts,
        providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
        provider_options=[p_opts, {}],
    )
    session.disable_fallback()
    io_binding = session.io_binding()
    in_ov = ort.OrtValue.ortvalue_from_numpy(in_buf)
    out_ov = ort.OrtValue.ortvalue_from_numpy(out_buf)
    io_binding.bind_ortvalue_input('mel', in_ov)
    io_binding.bind_ortvalue_output('audio_embeddings', out_ov)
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
        'provider_options_extra': prov_extra,
        'ipc_mode': 'posix_shared_memory_iobinding',
        'intra_op_num_threads': 1,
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
            assert msg[0] == 'run_shm' and seq < len(registered)
            r = registered[seq]
            a = stamp()
            session.run_with_iobinding(io_binding)
            b = stamp()
            c.send(('ok', [tokens, 2048]))
            events.append(dict(r, pid=os.getpid(), ort_run_ordinal=seq, session_run=span(a, b), response_shape=[tokens, 2048]))
            seq += 1
    finally:
        c.close()
        del io_binding, in_ov, out_ov, session
        gc.collect()
        shm_in.close()
        shm_out.close()


def group_run_shm(directory, group, runner):
    """Run functional or AB/BA cell with zero-copy POSIX SharedMemory + IOBinding + intra=1 for BOTH baseline and candidate."""
    import numpy as np
    from wide_gemm_probe import context

    plan = read(directory / 'private/plan.json')
    manifest_ = plan['groups'][group]
    folder = directory / 'private' / group
    folder.mkdir(parents=True, exist_ok=True)
    backend = 'baseline' if group.endswith('baseline') else 'candidate'
    windows = {w['key']: w for c in plan['cases'] for w in c['windows']}
    requests = {r['request_id']: r for r in manifest_['requests']}
    arrays = {k: np.fromfile(w['mel'], '<f4').reshape(1, 128, w['frames']) for k, w in windows.items()}
    assert 'No hardware contexts running' in context(folder, 'contexts-before-load')

    connections, processes, logs, ready = {}, {}, [], {}
    shms, in_arrs, out_arrs = [], {}, {}
    snapshots, clock, calls, rows, worker, exits = [], [], [], [], {}, {}
    success = False

    def counters(label):
        values = {}
        label = f's{len(snapshots):03d}-' + label
        for f, c in connections.items():
            c.send(('counter', label))
            values[str(f)] = c.recv()
        snapshots.append({'label': label, 'completed_requests': len(rows), 'workers': values})
        return values

    try:
        for f in FRAMES:
            tokens = f // 100 * 13
            si = shared_memory.SharedMemory(create=True, size=1 * 128 * f * 4)
            so = shared_memory.SharedMemory(create=True, size=tokens * 2048 * 4)
            shms.extend([si, so])
            in_arrs[f] = np.ndarray((1, 128, f), dtype=np.float32, buffer=si.buf)
            out_arrs[f] = np.ndarray((tokens, 2048), dtype=np.float32, buffer=so.buf)
            parent, child = socket.socketpair()
            log = (folder / f'worker-{f}.log').open('wb')
            logs.append(log)
            a = stamp()
            cmd = [sys.executable, '-B', runner, 'shape-worker-shm', directory,
                   '--group', group, '--frames', f, '--fd', child.fileno(),
                   '--shm-in', si.name, '--shm-out', so.name]
            p = subprocess.Popen(list(map(str, cmd)), pass_fds=(child.fileno(),),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes[f] = p
            child.close()
            c = Connection(parent.detach())
            connections[f] = c
            meta = c.recv()
            meta['spawn_to_ready'] = span(a, stamp())
            ready[str(f)] = meta
            assert meta['registered_request_ids'] == [r['request_id'] for r in manifest_['requests'] if r['frames'] == f]
            assert meta['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            for _ in range(3):
                a = stamp()
                c.send(('clock',))
                w = c.recv()
                b = stamp()
                assert a[0] <= w[0] <= b[0]
                clock.append({'frames': f, 'parent': span(a, b), 'worker_perf_ns': w[0]})
        counters('before-all')
        phase = None
        for call in manifest_['calls']:
            if call['phase'] != phase:
                if phase is not None:
                    counters('after-' + phase)
                phase = call['phase']
                counters('before-' + phase)
            result = dict(call)
            out, parent_rows, prep, back = [], [], [], []
            a = stamp()
            for rid in call['requests']:
                r = requests[rid]
                f = r['frames']
                c = connections[f]
                t = stamp()
                x = np.require(arrays[r['window_key']], dtype=np.float32, requirements=['C'])
                u = stamp()
                prep.append(span(t, u))
                t = stamp()
                np.copyto(in_arrs[f], x)
                c.send(('run_shm',))
                ok, shape = c.recv()
                assert ok == 'ok'
                y = out_arrs[f].copy()
                u = stamp()
                back.append(span(t, u))
                out.append(y)
                parent_rows.append(dict(r, parent_prepare=prep[-1], parent_backend=back[-1], output_shape=list(y.shape)))
            t = stamp()
            joined = np.concatenate(out, axis=0)
            u = stamp()
            end = stamp()
            result.update(total=span(a, end), prepare=prep, backend=back, join=span(t, u))
            for r, y in zip(parent_rows, out):
                w = windows[r['window_key']]
                assert list(y.shape) == w['shape'] and np.isfinite(y).all()
                cpu = np.fromfile(w['references']['cpu']['path'], '<f4').reshape(w['shape'])
                assert not np.any(np.all(y == 0, axis=1) & np.any(cpu != 0, axis=1))
                assert not np.any(np.all(y == 0, axis=0) & np.any(cpu != 0, axis=0))
                if backend == 'baseline':
                    expected = Path(w['references']['baseline']['path'])
                    assert y.tobytes() == expected.read_bytes(), 'Baseline output changed from 67bc8a7'
                else:
                    expected = directory / 'private/functional' / (w['key'] + '.candidate.f32')
                    if group == 'functional':
                        if expected.exists():
                            assert y.tobytes() == expected.read_bytes(), 'Candidate repeat changed'
                        else:
                            y.tofile(expected)
                    else:
                        assert y.tobytes() == expected.read_bytes(), 'Candidate output changed from functional'
                r.update(output_file=str(expected), output_sha256=sha(expected))
                rows.append(r)
            target = folder / (call['call_id'] + '.joined.f32')
            joined.tofile(target)
            result.update(output_file=target.name, output_sha256=sha(target))
            calls.append(result)
            durable(folder / 'progress.json', {'phase': phase, 'completed_calls': len(calls),
                                               'completed_requests': len(rows), 'backend': backend})
        counters('after-' + phase)
        counters('after-all')
        for f, c in connections.items():
            c.send(('finish',))
            worker[str(f)] = c.recv()
        durable(folder / 'events.json', {
            'status': 'completed', 'backend': backend, 'group': group,
            'profile_enabled': group == 'functional', 'ready': ready,
            'calls': calls, 'requests': rows, 'workers': worker,
            'counters': snapshots, 'clock_checks': clock,
        })
        success = True
    finally:
        for c in connections.values():
            try:
                c.close()
            except OSError:
                pass
        for f, p in processes.items():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.terminate()
                p.wait(timeout=10)
            exits[str(f)] = p.returncode
        for log in logs:
            log.close()
        in_arrs.clear()
        out_arrs.clear()
        gc.collect()
        for s in shms:
            try:
                s.close()
            except OSError:
                pass
            try:
                s.unlink()
            except (FileNotFoundError, OSError):
                pass
        durable(folder / 'worker-exits.json', exits)
        assert not success or all(v == 0 for v in exits.values())
    assert 'No hardware contexts running' in context(folder, 'contexts-after-close')


# ---------- Contemporaneous 4-round GPU vs clean-NPU sub-runner ----------

def prepare_gvn(directory):
    windows = read(REAL / 'private/windows.json')['windows']
    provenance = read(REAL / 'private/provenance.json')
    assert provenance['native_signatures'] == native_signatures()
    main_plan = read(directory / 'private/plan.json')
    npu_models = {}
    for f in FRAMES:
        m = main_plan['models']['candidate'][str(f)]
        src = Path(m['source'])
        assert sha(src / 'encoder.onnx') == m['model_sha256']
        assert sha(src / 'encoder_contexts.bin') == m['context_sha256']
        npu_models[str(f)] = {
            'source': str(src),
            'model_sha256': m['model_sha256'],
            'context_sha256': m['context_sha256'],
            'expected_contexts': CAND_CONTEXTS[f],
        }
    cases = []
    for c in provenance['cases']:
        assert sha(Path(c['wav'])) == c['wav_sha256'] and sha(Path(c['pcm'])) == c['pcm_sha256']
        rows = []
        for w in windows:
            if w['case_id'] != c['id']:
                continue
            assert sha(Path(w['mel'])) == w['mel_sha256'] and sha(Path(w['gpu'])) == w['gpu_sha256']
            expected_npu = directory / 'private/functional' / (w['key'] + '.candidate.f32')
            assert expected_npu.is_file()
            rows.append({
                'key': w['key'], 'frames': w['frames_padded'],
                'mel': w['mel'], 'mel_sha256': w['mel_sha256'],
                'expected': w['gpu'], 'gpu_sha256': w['gpu_sha256'],
                'npu_expected': str(expected_npu), 'npu_sha256': sha(expected_npu),
                'shape': w['output_shape'],
            })
        assert len(rows) == 2 and rows[0]['frames'] == 800
        cases.append({'id': c['id'], 'duration_s': c['n_samples'] / 16000, 'windows': rows})
    assert len(cases) == 6 and Counter(w['frames'] for c in cases for w in c['windows']) == {800: 6, 400: 3, 500: 1, 700: 2}
    gvn_priv = directory / 'gvn/private'
    gvn_priv.mkdir(parents=True, exist_ok=True)
    durable(gvn_priv / 'plan.json', {
        'cases': cases,
        'model': str(asset(load_config(), 'asr_mmproj')),
        'npu_models': npu_models,
        'runtime_provider_extra': PROV_EXTRA_CAND,
        'native_signatures': provenance['native_signatures'],
        'windows_source_sha256': sha(REAL / 'private/windows.json'),
    })


def gvn_shape_worker(directory, round_id, frames, fd, diagnostic, shm_in_name, shm_out_name):
    begin = time.perf_counter()
    import numpy as np
    import onnxruntime as ort
    import_ms = (time.perf_counter() - begin) * 1000

    plan = read(directory / 'gvn/private/plan.json')
    model_src = Path(plan['npu_models'][str(frames)]['source'])
    folder = directory / 'gvn/private' / ('diagnostic' if diagnostic else f'r{round_id}-npu') / str(frames)
    folder.mkdir(parents=True, exist_ok=True)
    tokens = frames // 100 * 13

    shm_in = shared_memory.SharedMemory(name=shm_in_name)
    shm_out = shared_memory.SharedMemory(name=shm_out_name)
    in_buf = np.ndarray((1, 128, frames), dtype=np.float32, buffer=shm_in.buf)
    out_buf = np.ndarray((tokens, 2048), dtype=np.float32, buffer=shm_out.buf)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_profiling = diagnostic
    opts.profile_file_prefix = str(folder / 'profile')

    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers, provider_options)

    p_opts = {'cache_dir': str(folder / 'runtime')}
    start = time.perf_counter()
    session = StrictSession(
        str(model_src / 'encoder.onnx'),
        sess_options=opts,
        providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
        provider_options=[p_opts, {}],
    )
    session.disable_fallback()
    io_binding = session.io_binding()
    in_ov = ort.OrtValue.ortvalue_from_numpy(in_buf)
    out_ov = ort.OrtValue.ortvalue_from_numpy(out_buf)
    io_binding.bind_ortvalue_input('mel', in_ov)
    io_binding.bind_ortvalue_output('audio_embeddings', out_ov)
    session_load_ms = (time.perf_counter() - start) * 1000

    connection = Connection(fd)
    connection.send({
        'pid': os.getpid(), 'session_load_ms': session_load_ms, 'library_import_ms': import_ms,
        'intra_op_num_threads': 1, 'ipc_mode': 'posix_shared_memory_iobinding', 'provider_options_extra': {},
    })
    try:
        while True:
            msg = connection.recv()
            cmd = msg[0]
            if cmd == 'close':
                break
            if cmd == 'run_shm':
                session.run_with_iobinding(io_binding)
                connection.send('ok')
            elif cmd == 'counters':
                connection.send(lat_counter(folder, msg[1]))
            elif cmd == 'profile':
                events = read(Path(session.end_profiling()))
                counts = Counter(e['args']['provider'] for e in events if e.get('args', {}).get('provider'))
                expected_counts = {'VitisAIExecutionProvider': CAND_CONTEXTS[frames], 'CPUExecutionProvider': 2}
                assert dict(counts) == expected_counts, f'{frames}: got {dict(counts)} expected {expected_counts}'
                cpu_ops = {e['args']['op_name'] for e in events if e.get('args', {}).get('provider') == 'CPUExecutionProvider'}
                assert cpu_ops == {'Split', 'Concat'}, f'{frames}: {cpu_ops}'
                connection.send({'providers': dict(counts), 'cpu_ops': sorted(cpu_ops)})
            else:
                raise RuntimeError('Unknown worker command')
    finally:
        connection.close()
        del io_binding, in_ov, out_ov, session
        gc.collect()
        shm_in.close()
        shm_out.close()


def gvn_npu(directory, round_id, runner, diagnostic=False):
    begin = time.perf_counter()
    import numpy as np
    from wide_gemm_probe import context
    import_ms = (time.perf_counter() - begin) * 1000

    plan = read(directory / 'gvn/private/plan.json')
    cases = plan['cases'] if round_id % 2 else list(reversed(plan['cases']))
    folder = directory / 'gvn/private' / ('diagnostic' if diagnostic else f'r{round_id}-npu')
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {c['id']: [(w, np.fromfile(w['mel'], '<f4').reshape(1, 128, w['frames'])) for w in c['windows']] for c in cases}
    expected = {c['id']: b''.join(Path(w['npu_expected']).read_bytes() for w in c['windows']) for c in cases}
    assert 'No hardware contexts running' in context(folder, 'contexts-before-load')

    connections, processes, logs = {}, {}, []
    shms, in_arrs, out_arrs = [], {}, {}
    loads, ready_times, worker_imports, worker_pids = {}, {}, {}, {}
    try:
        for f in FRAMES:
            tokens = f // 100 * 13
            si = shared_memory.SharedMemory(create=True, size=1 * 128 * f * 4)
            so = shared_memory.SharedMemory(create=True, size=tokens * 2048 * 4)
            shms.extend([si, so])
            in_arrs[f] = np.ndarray((1, 128, f), dtype=np.float32, buffer=si.buf)
            out_arrs[f] = np.ndarray((tokens, 2048), dtype=np.float32, buffer=so.buf)
            parent, child = socket.socketpair()
            log = (folder / f'worker-{f}.log').open('wb')
            logs.append(log)
            command = [
                sys.executable, '-B', runner, 'gvn-shape-worker', directory,
                '--round', str(round_id), '--frames', str(f), '--fd', str(child.fileno()),
                '--shm-in', si.name, '--shm-out', so.name,
            ]
            if diagnostic:
                command += ['--profile']
            clock = time.perf_counter()
            process = subprocess.Popen(
                list(map(str, command)), pass_fds=(child.fileno(),),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            child.close()
            connection = Connection(parent.detach())
            connections[f] = connection
            processes[f] = process
            metadata = connection.recv()
            ready_times[str(f)] = (time.perf_counter() - clock) * 1000
            loads[str(f)] = metadata['session_load_ms']
            worker_imports[str(f)] = metadata['library_import_ms']
            worker_pids[str(f)] = metadata['pid']

        def call(rows):
            start = time.perf_counter()
            prepare_ms, backend_ms, parts = 0.0, 0.0, []
            for w, x in rows:
                f = w['frames']
                clock = time.perf_counter()
                value = np.require(x, dtype=np.float32, requirements=['C'])
                prepare_ms += (time.perf_counter() - clock) * 1000
                clock = time.perf_counter()
                np.copyto(in_arrs[f], value)
                connections[f].send(('run_shm',))
                assert connections[f].recv() == 'ok'
                y = out_arrs[f].copy()
                backend_ms += (time.perf_counter() - clock) * 1000
                parts.append(y)
            clock = time.perf_counter()
            joined = np.concatenate(parts, axis=0)
            join_ms = (time.perf_counter() - clock) * 1000
            total_ms = (time.perf_counter() - start) * 1000
            assert np.isfinite(joined).all()
            return {'total_ms': total_ms, 'prepare_ms': prepare_ms, 'backend_ms': backend_ms, 'join_ms': join_ms}, joined

        def counters(label):
            per_shape = {}
            for f, connection in connections.items():
                connection.send(('counters', label))
                per_shape[str(f)] = connection.recv()
            return per_shape

        before_all = counters('contexts-before-all')
        first, warm = [], []
        representatives = {f: next(row for c in cases for row in arrays[c['id']] if row[0]['frames'] == f) for f in FRAMES}
        if not diagnostic:
            for f in FRAMES:
                row = representatives[f]
                v, y = call([row])
                assert y.tobytes() == Path(row[0]['npu_expected']).read_bytes()
                first.append({'frames': f, 'timing': v})
                for _ in range(3):
                    v, y = call([row])
                    assert y.tobytes() == Path(row[0]['npu_expected']).read_bytes()
                    warm.append({'frames': f, 'timing': v})
        before_formal = counters('contexts-before-formal')
        records, providers, cpu_ops_by_shape = [], Counter(), {}
        if diagnostic:
            for f in FRAMES:
                v, y = call([representatives[f]])
                assert y.tobytes() == Path(representatives[f][0]['npu_expected']).read_bytes()
                connections[f].send(('profile',))
                prof = connections[f].recv()
                providers.update(prof['providers'])
                cpu_ops_by_shape[str(f)] = prof['cpu_ops']
        else:
            for i, c in enumerate(cases):
                timing, y = call(arrays[c['id']])
                assert y.tobytes() == expected[c['id']]
                path = folder / (str(i) + '.f32')
                y.tofile(path)
                records.append({
                    'id': c['id'], 'timing': timing,
                    'output_file': path.name, 'sha256': sha(path), 'elements': int(y.size),
                })
        after_formal = counters('contexts-after-formal')

        sum_before_all = sum(v['completed'] for v in before_all.values())
        sum_before_formal = sum(v['completed'] for v in before_formal.values())
        sum_after_formal = sum(v['completed'] for v in after_formal.values())
        expected_formal = 32 if diagnostic else 103
        expected_warmup = 0 if diagnostic else 128
        assert sum_before_formal - sum_before_all == expected_warmup, (sum_before_formal - sum_before_all, expected_warmup)
        assert sum_after_formal - sum_before_formal == expected_formal, (sum_after_formal - sum_before_formal, expected_formal)

        durable(folder / 'native.json', {
            'status': 'completed', 'backend': 'npu', 'round': round_id,
            'library_init_ms': import_ms, 'session_load_ms': loads,
            'worker_start_to_ready_ms': ready_times, 'worker_library_import_ms': worker_imports,
            'worker_pids': worker_pids, 'model_load_ms': sum(ready_times.values()),
            'first_by_shape': first, 'warmup': warm, 'calls': records,
            'profiling_enabled': diagnostic, 'diagnostic_providers': dict(providers),
            'diagnostic_cpu_ops_by_shape': cpu_ops_by_shape,
            'warmup_xrt_completed': sum_before_formal - sum_before_all,
            'formal_xrt_submitted': expected_formal,
            'formal_xrt_completed': sum_after_formal - sum_before_formal,
            'total_round_xrt_completed': sum_after_formal - sum_before_all,
            'resident_shape_sessions': 4, 'resident_shape_processes': 4,
            'ipc_mode': 'posix_shared_memory_iobinding', 'intra_op_num_threads': 1,
            'runtime_provider_extra': {}, 'ipc_included_in_backend_ms': True,
        })
    finally:
        for connection in connections.values():
            try:
                connection.send(('close',))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in processes.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
        for connection in connections.values():
            connection.close()
        for log in logs:
            log.close()
        in_arrs.clear()
        out_arrs.clear()
        gc.collect()
        for s in shms:
            try:
                s.close()
            except OSError:
                pass
            try:
                s.unlink()
            except (FileNotFoundError, OSError):
                pass


# ---------- Controller ----------

def controller(d, stage, control):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    limits(12)
    os.environ.update(
        THESIS_C1_SUPERVISED='1', THESIS_EXPERIMENT_AS_GIB='12',
        OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
    )
    before = model_processes()
    state = {'status': 'waiting_for_lock', 'stage': stage, 'directory': str(d)}
    durable(control / 'result.json', state)
    cpu = asset(load_config(), 'npu_runtime_root') / 'venv/bin/python'
    npu = asset(load_config(), 'npu_runtime_root') / 'ryzen-1.9.0-venv/bin/python'
    runner = control / 'runner.py'

    def run_py(name, cmd, space=6, rss=4, timeout=300, use_npu=False, watch_gpu=False):
        folder = control / name
        folder.mkdir(parents=True, exist_ok=True)
        state['phase'] = name
        durable(control / 'result.json', state)
        if use_npu:
            cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_',
                   ROOT / 'npu/activate_npu.sh', npu, '-B', *cmd]
        stop = threading.Event()
        gpu = {'initial_bytes': gpu_memory(), 'peak_bytes': 0, 'reserve_breached': False}

        def monitor():
            while not stop.wait(.25):
                value = gpu_memory()
                if value is not None:
                    gpu['peak_bytes'] = max(gpu['peak_bytes'], value)
                if watch_gpu and value is not None and gpu['initial_bytes'] is not None and value - gpu['initial_bytes'] > 3 * GIB:
                    gpu['reserve_breached'] = True
                    for pid, row in still_owned(descendants(os.getpid())).items():
                        if pid != os.getpid() and row['ppid'] == os.getpid():
                            try:
                                os.kill(pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            r = guarded(
                ['prlimit', '--as=' + str(space * GIB), '--core=0', *cmd], folder,
                {'memory_enforcement': f'{space}GiB AS, {rss}GiB RSS stop',
                 'host_reserve_gib': 8, 'rss_stop_gib': rss, 'child_timeout_s': timeout},
            )
            assert r['exit_code'] == 0 and not r['remaining_processes'] and not gpu['reserve_breached'], (name, r, gpu)
            return r
        finally:
            stop.set()
            thread.join()
            durable(folder / 'gpu-memory.json', gpu)

    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert available() >= 16 * GIB and not before

            if stage in ('all', 'compile'):
                if not (d / 'components.json').is_file():
                    run_py('prepare', [cpu, '-B', runner, 'child', d, '--control', control, '--action', 'prepare'],
                           space=6, rss=4, timeout=300, use_npu=False)
                items = read(d / 'components.json')['items']
                for spec in items:
                    cid = spec['id']
                    ev_path = d / 'components' / cid / 'evidence.json'
                    if ev_path.is_file() and read(ev_path).get('status') == 'compiled_and_verified':
                        continue
                    run_py(f'compile-{cid}', [runner, 'child', d, cid, '--control', control, '--action', 'compile'],
                           space=12, rss=8, timeout=300, use_npu=True)

            if stage in ('all', 'pack', 'eval'):
                if not (d / 'packed/pack.json').is_file():
                    run_py('pack', [cpu, '-B', runner, 'child', d, '--control', control, '--action', 'pack'],
                           space=6, rss=4, timeout=300, use_npu=False)

            if stage in ('all', 'eval'):
                for g in ('functional', *CELLS):
                    if (d / 'private' / g / 'events.json').is_file():
                        continue
                    run_py(f'group-{g}', [runner, 'child', d, g, '--control', control, '--action', 'group'],
                           space=12, rss=8, timeout=300, use_npu=True)

            if stage in ('all', 'eval', 'gvn'):
                build = d / 'gvn/build'
                if not (build / 'encoder-gpu-call-cost').is_file():
                    run_py('gvn-configure', ['cmake', '-S', ROOT / 'scripts/encoder_call_cost', '-B', build, '-DCMAKE_BUILD_TYPE=Release'],
                           space=6, rss=4, timeout=180)
                    run_py('gvn-build', ['cmake', '--build', build, '-j', '2'], space=6, rss=4, timeout=180)
                if not (d / 'gvn/private/plan.json').is_file():
                    run_py('gvn-prepare', [cpu, '-B', runner, 'child', d, '--control', control, '--action', 'gvn-prepare'],
                           space=6, rss=4, timeout=180)
                gvn_plan = read(d / 'gvn/private/plan.json')
                jobs = []
                for round_id in range(1, 5):
                    for backend in (('gpu', 'npu') if round_id % 2 else ('npu', 'gpu')):
                        tag = f'r{round_id}-{backend}'
                        if backend == 'gpu':
                            cases = gvn_plan['cases'] if round_id % 2 else list(reversed(gvn_plan['cases']))
                            out_dir = d / 'gvn/private' / tag / 'output'
                            req_path = d / 'gvn/private' / (tag + '-request.json')
                            durable(req_path, {'model': gvn_plan['model'], 'cases': cases, 'output': str(out_dir)})
                            env = ['env', 'GGML_BACKEND_DL_PATH=' + str(ROOT / 'engines/llama.cpp/build/bin'), 'GGML_VK_VISIBLE_DEVICES=0']
                            if not (out_dir / 'native.json').is_file():
                                run_py(f'gvn-{tag}', [*env, build / 'encoder-gpu-call-cost', req_path],
                                       space=12, rss=4, timeout=180, watch_gpu=True)
                        else:
                            if not (d / 'gvn/private' / tag / 'native.json').is_file():
                                run_py(f'gvn-{tag}', [runner, 'child', d, str(round_id), '--control', control, '--action', 'gvn-npu'],
                                       space=12, rss=8, timeout=300, use_npu=True)
                        jobs.append({'round': round_id, 'backend': backend, 'tag': tag})
                        durable(d / 'gvn/private/jobs.json', jobs)
                if not (d / 'gvn/private/diagnostic/native.json').is_file():
                    run_py('gvn-diagnostic', [runner, 'child', d, '--control', control, '--action', 'gvn-diagnostic'],
                           space=12, rss=8, timeout=300, use_npu=True)

            if stage in ('all', 'eval', 'gvn', 'audit'):
                run_py('audit', [cpu, '-B', runner, 'child', d, '--control', control, '--action', 'audit'],
                       space=6, rss=4, timeout=180, use_npu=False)

            state['status'] = 'completed_' + stage
    except BaseException as exc:
        traceback.print_exc()
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        state['services_unchanged'] = model_processes() == before
        durable(control / 'result.json', state)
    return 0 if state['status'].startswith('completed_') else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('launch', 'controller', 'child', 'shape-worker-shm', 'gvn-shape-worker'))
    p.add_argument('directory', nargs='?', type=Path)
    p.add_argument('arg', nargs='?')
    p.add_argument('--stage', default='all', choices=('all', 'compile', 'pack', 'eval', 'gvn', 'audit'))
    p.add_argument('--control', type=Path)
    p.add_argument('--action')
    p.add_argument('--group', type=str)
    p.add_argument('--round', type=int, default=1)
    p.add_argument('--frames', type=int)
    p.add_argument('--fd', type=int)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--shm-in', type=str)
    p.add_argument('--shm-out', type=str)
    a = p.parse_args()
    os.umask(0o077)

    if a.mode == 'launch':
        assert available() >= 16 * GIB and not model_processes()
        d = a.directory or (BASE / ('intact-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]))
        d.mkdir(parents=True, exist_ok=True)
        control = d / 'controllers' / (a.stage + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6])
        control.mkdir(parents=True)
        shutil.copyfile(__file__, control / 'runner.py')
        shutil.copyfile(ROOT / 'scripts/audit_encoder_intact_preempt.py', control / 'auditor.py')
        shutil.copyfile(PLAN, control / 'plan.json')
        durable(control / 'launch.json', {
            'stage': a.stage, 'directory': str(d), 'control': str(control),
            'plan_sha256': sha(PLAN), 'vaiml_config': VAIML_CFG,
            'runtime_provider_extra_candidate': PROV_EXTRA_CAND,
            'runtime_provider_extra_baseline': PROV_EXTRA_BASE,
            'source_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        })
        cmd = ['env', 'PYTHONPATH=' + str(ROOT / 'scripts'), 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2',
               'timeout', '--signal=TERM', '2400s', 'python3', '-B', control / 'runner.py',
               'controller', d, '--stage', a.stage, '--control', control]
        shell = 'cd ' + shlex.quote(str(control)) + ' && exec ' + shlex.join(list(map(str, cmd))) + ' >controller.log 2>&1'
        subprocess.run(['tmux', '-L', 'asr-intact-preempt', '-f', '/dev/null', 'new-session', '-d', '-s', 'ip-' + uuid.uuid4().hex[:6], shell], check=True)
        print(json.dumps({'directory': str(d), 'control': str(control)}))
        return 0
    if a.mode == 'controller':
        return controller(a.directory, a.stage, a.control)
    if a.mode == 'shape-worker-shm':
        shape_worker_shm(a.directory, a.group, a.frames, a.fd, a.shm_in, a.shm_out)
        return 0
    if a.mode == 'gvn-shape-worker':
        gvn_shape_worker(a.directory, a.round, a.frames, a.fd, a.profile, a.shm_in, a.shm_out)
        return 0
    if a.action == 'prepare':
        prepare_components(a.directory)
    elif a.action == 'compile':
        compile_one(a.directory, a.arg)
    elif a.action == 'pack':
        pack_all(a.directory)
    elif a.action == 'group':
        group_run_shm(a.directory, a.arg, a.control / 'runner.py')
    elif a.action == 'gvn-prepare':
        prepare_gvn(a.directory)
    elif a.action == 'gvn-npu':
        gvn_npu(a.directory, int(a.arg), a.control / 'runner.py', diagnostic=False)
    elif a.action == 'gvn-diagnostic':
        gvn_npu(a.directory, 0, a.control / 'runner.py', diagnostic=True)
    elif a.action == 'audit':
        sys.path.insert(0, str(a.control))
        import auditor
        auditor.audit(a.directory, a.control)
    else:
        raise ValueError(a.action)
    return 0


if __name__ == '__main__':
    sys.exit(main())
