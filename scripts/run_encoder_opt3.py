"""Recompile exact 5ab2861 Encoder components with VAIML optimize_level=3 + enable_preemption=false, repack, evaluate, and audit."""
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
from run_encoder_real_mel import ENCODERS
from run_encoder_pairfusion import GIB, limits, metric, read, save
from run_encoder_latency import stamp, span, counter as lat_counter, accel_fdinfo
from run_encoder_optcall import manifest

BASE = ROOT / 'results/encoder-opt3'
PLAN = ROOT / 'experiments/encoder-opt3/plan.json'
PREV_WIDER = ROOT / 'results/encoder-wider/late480-20261213T004514Z-23b205'
PREV_FUSED = ROOT / 'results/encoder-pairfusion/build-20261212T144307Z-f8a6bf'
DEPLOY800 = ROOT / 'results/encoder-deployment/20261210T165040Z-c966bf'
FRAMES = (800, 400, 500, 700)
CELLS = ('r1-baseline', 'r1-candidate', 'r2-candidate', 'r2-baseline')
VAIML_CFG = {'optimize_level': 3, 'preferred_data_storage': 'auto', 'enable_preemption': False}
PROV_EXTRA = {'enable_preemption': '0'}


def vaiml_tool():
    return asset(load_config(), 'npu_runtime_root') / 'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'


def xrt_own_pid(directory, label):
    from wide_gemm_probe import context
    data = context(directory, label)
    rows = [tuple(map(int, x)) for x in re.findall(
        r'\|\s*' + str(os.getpid()) + r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)', data)]
    assert rows and all(a == b for a, b in rows), f'XRT mismatch: {rows}'
    return {'submitted': sum(a for a, b in rows), 'completed': sum(b for a, b in rows)}


def npu_compile_session(model_path, folder, ep_cfg_path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_profiling = True
    opts.profile_file_prefix = str(folder / 'profile')
    opts.add_session_config_entry('ep.context_enable', '1')
    opts.add_session_config_entry('ep.context_file_path', str(folder / 'context.onnx'))
    opts.add_session_config_entry('ep.context_embed_mode', '0')
    p_opts = {'config_file': str(ep_cfg_path), 'cache_dir': str(folder),
              'cache_key': 'compiled', 'enable_cache_file_io_in_mem': '0', **PROV_EXTRA}

    class Strict(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            assert providers and 'VitisAIExecutionProvider' in providers, 'CPU retry refused'
            return super().set_providers(providers, provider_options)

    s = Strict(str(model_path), sess_options=opts,
               providers=['VitisAIExecutionProvider', 'CPUExecutionProvider'],
               provider_options=[p_opts, {}])
    s.disable_fallback()
    return s


def component_sources():
    """Return exact source ONNX and test cases for all 29 unchanged 5ab2861 components."""
    items = []
    # 1. Frontend (late480 100-frame)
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

    # 2. 24 four-layer Transformer groups
    pb = read(PREV_FUSED / 'build.json')
    for f in FRAMES:
        for s in range(0, 24, 4):
            gdir = Path(pb['groups'][str(f)][str(s)])
            gp = read(gdir / 'prepared.json')
            mpath = gdir / 'model.onnx'
            assert sha(mpath) == gp['model_sha256']
            items.append({
                'id': f'f{f}_group{s:02d}',
                'kind': 'group',
                'frames': f,
                'start': s,
                'model': str(mpath),
                'model_sha256': gp['model_sha256'],
                'input_name': gp['input'],
                'cases': [{'name': c['name'], 'input': c['input'], 'expected': c['expected']} for c in gp['cases']],
            })

    # 3. 4 Projections
    for f in FRAMES:
        enc_e = read(ENCODERS[f] / 'evidence.json')
        src = Path(enc_e.get('source_directory', str(DEPLOY800)))
        prun = src / 'projection/run'
        pe = read(prun / 'evidence.json')
        mpath = prun / 'model.onnx'
        assert sha(mpath) == pe['graph_sha256']
        tokens = f // 100 * 13
        pcases = []
        for cname, cinfo in pe['cases'].items():
            ip = prun / f'{cname}.input.f32'
            ep = prun / f'{cname}.expected.f32'
            assert sha(ip) == cinfo['input_sha256'] and sha(ep) == cinfo['expected_sha256']
            pcases.append({
                'name': cname,
                'input': {'path': str(ip), 'sha256': cinfo['input_sha256'], 'shape': [tokens, 1024]},
                'expected': {'path': str(ep), 'sha256': cinfo['expected_sha256'], 'shape': [tokens, 2048]},
            })
        items.append({
            'id': f'f{f}_projection',
            'kind': 'projection',
            'frames': f,
            'model': str(mpath),
            'model_sha256': pe['graph_sha256'],
            'input_name': None,
            'cases': pcases,
        })
    assert len(items) == 29
    return items


def compile_one(d, comp_id):
    import numpy as np
    from wide_gemm_probe import context
    limits(12)
    specs = {x['id']: x for x in read(d / 'components.json')['items']}
    spec = specs[comp_id]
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


def decode_bin(src_dir, target_dir):
    target_dir.mkdir(parents=True)
    with tarfile.open(src_dir / 'context.onnx_VITISAI.bin') as archive:
        pkg = json.load(archive.extractfile('context.json'))
        with (target_dir / 'source.rai').open('wb') as out:
            shutil.copyfileobj(archive.extractfile('compiled.rai'), out)
    assert sha(target_dir / 'source.rai') == sha(src_dir / 'compiled/compiled.rai')
    subprocess.run([str(vaiml_tool()), '-m', str(target_dir), '-c', str(target_dir / 'source.rai'), '-d', '1'], check=True)
    return pkg


def pack_all(d):
    import onnx
    limits(6)
    out = d / 'packed'
    out.mkdir(parents=True, exist_ok=True)
    front_src = d / 'components/frontend'
    fe = read(front_src / 'evidence.json')
    assert fe['all_npu'] and fe['status'] == 'compiled_and_verified'
    front_dec = out / 'extracted_frontend'
    front_pkg = decode_bin(front_src, front_dec)
    assert len(front_pkg['metaDef']) == 1
    front_oldname = front_pkg['metaDef'][0]['vaimlParam']['subgraphName']
    shutil.copyfile(front_src / 'ep-config.json', out / 'frontend-ep-config.json')

    def rename_obj(val, oldname, newname):
        if isinstance(val, str):
            return newname + val[len(oldname):] if val == oldname or val.startswith(oldname + '/') else val
        if isinstance(val, list):
            return [rename_obj(x, oldname, newname) for x in val]
        if isinstance(val, dict):
            return {k: rename_obj(v, oldname, newname) for k, v in val.items()}
        return val

    models_map = {'baseline': {}, 'candidate': {}}
    for f in FRAMES:
        base_dir = PREV_WIDER / 'packed/models' / str(f)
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

        comp_dirs = {'frontend': (front_src, front_dec, front_pkg, front_oldname)}
        for s in range(0, 24, 4):
            gname = f'group{s:02d}'
            gsrc = d / 'components' / f'f{f}_{gname}'
            ge = read(gsrc / 'evidence.json')
            assert ge['all_npu'] and ge['status'] == 'compiled_and_verified'
            gdec = target / 'extracted' / gname
            gpkg = decode_bin(gsrc, gdec)
            assert len(gpkg['metaDef']) == 1
            comp_dirs[gname] = (gsrc, gdec, gpkg, gpkg['metaDef'][0]['vaimlParam']['subgraphName'])
        psrc = d / 'components' / f'f{f}_projection'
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
            }

        orig_model = onnx.load(base_dir / 'encoder.onnx', load_external_data=False)
        with tarfile.open(base_dir / 'encoder_contexts.bin') as archive:
            base_pkg = json.load(archive.extractfile('context.json'))

        blocks = f // 100
        expected_names = ['frontend'] * blocks + [f'group{s:02d}' for s in range(0, 24, 4)] + ['projection']
        ep_nodes = [n for n in orig_model.graph.node if n.op_type == 'EPContext']
        assert len(ep_nodes) == len(expected_names) == len(base_pkg['metaDef'])

        for node in ep_nodes:
            for a in node.attribute:
                if a.name == 'log_dir':
                    a.s = str(native).encode()
        onnx.save_model(orig_model, target / 'encoder.onnx')
        onnx.checker.check_model(str(target / 'encoder.onnx'))

        new_defs = []
        max_spill = max(int(cpkg['metaDef'][0]['vaimlParam'].get('maxSpillBufferSize', 0))
                        for _, _, cpkg, _ in comp_dirs.values())
        for idx, (old_meta, cname) in enumerate(zip(base_pkg['metaDef'], expected_names)):
            _, _, cpkg, _ = comp_dirs[cname]
            m = copy.deepcopy(cpkg['metaDef'][0])
            m.update(id=old_meta['id'], inputs=old_meta['inputs'], outputs=old_meta['outputs'])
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
        new_pkg['config']['sessionOptions'].update(
            cache_dir=str(target), cache_key='compiled', config_file=str(target / 'frontend-ep-config.json'))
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
        (native / 'original-info-signature.txt').write_text(hashlib.md5(f'float32:1,128,{f}->{blocks * 13},2048'.encode()).hexdigest())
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
            'group_count': 6,
            'context_count': len(expected_names),
            'model_sha256': sha(target / 'encoder.onnx'),
            'context_sha256': sha(target / 'encoder_contexts.bin'),
            'rai_sha256': sha(native / 'compiled.rai'),
            'components': comp_records,
            'vaiml_config': VAIML_CFG,
        }
        durable(target / 'evidence.json', ev)
        models_map['candidate'][str(f)] = {
            'source': str(target),
            'model_sha256': ev['model_sha256'],
            'context_sha256': ev['context_sha256'],
        }

    prev_plan = read(PREV_WIDER / 'private/plan.json')
    cases = copy.deepcopy(prev_plan['cases'])
    for c in cases:
        for w in c['windows']:
            ref_path = PREV_WIDER / 'private/functional' / (w['key'] + '.candidate.f32')
            assert ref_path.is_file()
            w['references']['baseline'] = {'path': str(ref_path), 'sha256': sha(ref_path)}
    groups = {g: manifest(cases, g) for g in ('functional', *CELLS)}
    assert all(len(g['requests']) == (36 if k == 'functional' else 28) for k, g in groups.items())
    p = d / 'private/plan.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    durable(p, {
        'models': models_map,
        'cases': cases,
        'count': 4,
        'groups': groups,
        'baseline_run': str(PREV_WIDER),
        'prior_plan_sha256': sha(PREV_WIDER / 'private/plan.json'),
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': PROV_EXTRA,
    })
    durable(out / 'ready.json', {'plan_sha256': sha(p), 'model_count': 4, 'new_inference': 0})


def shape_worker_opt3(directory, group, frames, fd):
    import numpy as np
    start = stamp()
    import onnxruntime as ort
    plan = read(directory / 'private/plan.json')
    backend = 'candidate' if group == 'functional' or group.endswith('candidate') else 'baseline'
    model = plan['models'][backend][str(frames)]
    folder = directory / 'private' / group / str(frames)
    folder.mkdir()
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

    p_opts = {'cache_dir': str(folder / 'runtime')}
    if backend == 'candidate':
        p_opts.update(PROV_EXTRA)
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
        'provider_options_extra': PROV_EXTRA if backend == 'candidate' else {},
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


def validate(d, stage):
    p = d / 'private/plan.json'
    assert sha(p) == read(d / 'packed/ready.json')['plan_sha256']
    plan = read(p)
    for models in plan['models'].values():
        for m in models.values():
            path = Path(m['source'])
            assert sha(path / 'encoder.onnx') == m['model_sha256']
            assert sha(path / 'encoder_contexts.bin') == m['context_sha256']
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(w['mel']) == w['mel_sha256']
            for r in w['references'].values():
                assert sha(r['path']) == r['sha256']
            if stage == 'measure':
                cand_f = d / 'private/functional' / (w['key'] + '.candidate.f32')
                assert cand_f.is_file()
    if stage == 'measure':
        assert read(d / 'private/functional/resources.json')['exit_code'] == 0
        assert read(d / 'private/functional/worker-exits.json')['all_zero']


def controller(d, stage, control):
    limits(12)
    before = model_processes()
    result = {'status': 'starting', 'stage': stage, 'completed': [], 'services_before': before}
    runtime = asset(load_config(), 'npu_runtime_root')
    cpu, npu = [runtime / name / 'bin/python' for name in ('venv', 'ryzen-1.9.0-venv')]

    def run(action, device=False, extra=None, target=None, timeout_s=None):
        tag = action if not extra else f'{action}-{"-".join(extra)}'
        tgt = target or (control / tag)
        tgt.mkdir(parents=True, exist_ok=False)
        result.update(status='running', phase=tag)
        durable(control / 'result.json', result)
        cmd = [npu if device else cpu, '-B', control / 'runner.py', 'child', d, '--control', control, '--action', action]
        if extra:
            cmd += ['--arg', *extra]
        if device or action in ('pack', 'audit'):
            cmd = ['/bin/bash', '-c', 'set -e; source "$1"; shift; exec "$@"', '_', ROOT / 'npu/activate_npu.sh', *cmd]
        space = 12 if device else 6
        z = guarded(['prlimit', '--as=' + str(space * GIB), '--core=0', *cmd], tgt, {
            'memory_enforcement': 'per-process AS, sampled descendant RSS, no cgroup cap',
            'host_reserve_gib': 8, 'rss_stop_gib': 8 if device else 4,
            'child_timeout_s': timeout_s or (360 if device else 300),
        })
        if z['exit_code'] or z['remaining_processes']:
            raise RuntimeError(f'{tag} failed, exit {z["exit_code"]}')
        result['completed'].append(tag)
        durable(control / 'result.json', result)

    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not before and available() >= 16 * GIB
            assert read(d / 'launch.json')['plan_sha256'] == sha(PLAN)
            stages = ('compile', 'pack', 'functional', 'measure', 'audit') if stage == 'all' else (stage,)
            for st in stages:
                if st == 'compile':
                    if not (d / 'components.json').exists():
                        items = component_sources()
                        durable(d / 'components.json', {'items': items, 'vaiml_config': VAIML_CFG})
                    items = read(d / 'components.json')['items']
                    for item in items:
                        cid = item['id']
                        ev_p = d / 'components' / cid / 'evidence.json'
                        if ev_p.exists() and read(ev_p).get('status') == 'compiled_and_verified':
                            continue
                        run('compile-one', True, extra=[cid], target=d / 'components' / cid / 'exec', timeout_s=360)
                elif st == 'pack':
                    if not (d / 'packed/ready.json').exists():
                        run('pack', False, timeout_s=240)
                elif st == 'functional':
                    if not (d / 'private/functional/events.json').exists():
                        run('validate', False, extra=['functional'], timeout_s=180)
                        run('group', True, extra=['functional'], target=d / 'private/functional', timeout_s=360)
                elif st == 'measure':
                    run('validate', False, extra=['measure'], timeout_s=180)
                    for cell in CELLS:
                        if not (d / 'private' / cell / 'events.json').exists():
                            run('group', True, extra=[cell], target=d / 'private' / cell, timeout_s=360)
                elif st == 'audit':
                    run('audit', False, timeout_s=300)
            result['status'] = 'completed'
    except BaseException as exc:
        traceback.print_exc()
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        result.update(services_unchanged=model_processes() == before)
        durable(control / 'result.json', result)
    return int(result['status'] != 'completed' or not result['services_unchanged'])


def main():
    if not __debug__:
        raise RuntimeError('Validation assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['launch', 'controller', 'child', 'shape-worker'])
    p.add_argument('directory', type=Path, nargs='?')
    p.add_argument('--stage', choices=['all', 'compile', 'pack', 'functional', 'measure', 'audit'], default='all')
    p.add_argument('--control', type=Path)
    p.add_argument('--action')
    p.add_argument('--arg', nargs='*')
    p.add_argument('--group')
    p.add_argument('--frames', type=int, choices=FRAMES)
    p.add_argument('--fd', type=int)
    a = p.parse_args()
    os.umask(0o077)

    def interrupt(sig, frame):
        raise InterruptedError(sig)
    signal.signal(signal.SIGTERM, interrupt)

    if a.mode == 'launch':
        assert available() >= 16 * GIB and not model_processes()
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:6]
        if a.directory is None:
            d = BASE / ('opt3-' + tag)
            d.mkdir(parents=True)
            shutil.copyfile(PLAN, d / 'plan.json')
            durable(d / 'launch.json', {
                'plan_sha256': sha(PLAN),
                'vaiml_config': VAIML_CFG,
                'runtime_provider_extra': PROV_EXTRA,
                'baseline_run': str(PREV_WIDER),
                'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            })
        else:
            d = a.directory.resolve()
            assert d.is_relative_to(BASE) and (d / 'launch.json').exists()
        control = d / 'controllers' / (a.stage + '-' + tag)
        control.mkdir(parents=True)
        shutil.copyfile(__file__, control / 'runner.py')
        sources = ['run_encoder_opt3.py', 'audit_encoder_opt3.py', 'run_encoder_optcall.py',
                   'run_encoder_pairfusion.py', 'run_encoder_c1.py', 'run_encoder_real_profile.py',
                   'run_encoder_latency.py', 'encoder_optaudit_stats.py', 'audit_encoder_diagnostics.py',
                   'audit_encoder_optaudit.py', 'audit_encoder_pairfusion.py', 'wide_gemm_probe.py']
        for name in sources:
            shutil.copyfile(ROOT / 'scripts' / name, control / name)
        durable(control / 'launch.json', {
            'stage': a.stage,
            'code': {k: sha(control / k) for k in sources},
            'plan_sha256': sha(PLAN),
            'startup_bytes': available(),
            'timeout_s': 7200,
        })
        cmd = ['env', 'PYTHONPATH=' + str(ROOT / 'scripts'), 'OPENBLAS_NUM_THREADS=2', 'OMP_NUM_THREADS=2',
               'MKL_NUM_THREADS=2', 'timeout', '--signal=TERM', '7200s', 'python3', '-B',
               control / 'runner.py', 'controller', d, '--stage', a.stage, '--control', control]
        shell = ('cd ' + shlex.quote(str(d)) + ' && ' + shlex.join(list(map(str, cmd)))
                 + ' >' + shlex.quote(str(control / 'controller.log'))
                 + ' 2>&1; tmux -L encoder-opt3 wait-for -S ' + shlex.quote('opt3-' + tag + '-done'))
        subprocess.run(['tmux', '-L', 'encoder-opt3', '-f', '/dev/null', 'new-session', '-d', '-s', 'opt3-' + tag, shell], check=True)
        print(json.dumps({'run': str(d), 'control': str(control), 'signal': 'opt3-' + tag + '-done'}))
        return 0
    if a.mode == 'controller':
        return controller(a.directory.resolve(), a.stage, a.control.resolve())
    if a.mode == 'shape-worker':
        assert a.directory.resolve().is_relative_to(BASE)
        shape_worker_opt3(a.directory.resolve(), a.group, a.frames, a.fd)
        return 0
    d = a.directory.resolve()
    assert d.is_relative_to(BASE)
    if a.action == 'compile-one':
        compile_one(d, a.arg[0])
    elif a.action == 'pack':
        pack_all(d)
    elif a.action == 'validate':
        validate(d, a.arg[0])
    elif a.action == 'group':
        from run_encoder_optcall import group_run
        group_run(d, a.arg[0], Path(__file__))
    elif a.action == 'audit':
        from audit_encoder_opt3 import audit
        audit(d, a.control.resolve())
    else:
        raise ValueError(a.action)
    return 0


if __name__ == '__main__':
    sys.exit(main())
