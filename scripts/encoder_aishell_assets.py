"""Read-only inventory for historical Encoder packages; never load an inference session."""
import json
from pathlib import Path
import os
import tarfile

from prepare_encoder_aishell import ROOT, require
from project_config import asset, load_config
from run_encoder_real_profile import BINARY, LIBS, sha

RESULTS = ROOT/'results'
M2 = RESULTS/'encoder-export/run-20261204T050328Z-ca71b5a4'
W5 = RESULTS/'encoder-windows/w5-20261214T053411Z-2cb346'
GPU = W5/'build/encoder-gpu-call-cost'
MEL = RESULTS/'encoder-aishell-build/encoder-real-mel'
STAGES = {
    'front-a': 'optcall/20261212T091614Z-66510e/prepared',
    'front-b': 'optcall/20261212T092015Z-66f1d7/prepared',
    'fusion': 'pairfusion/build-20261212T144307Z-f8a6bf',
    'wide': 'wider/late480-20261213T004514Z-23b205/packed',
    'o3': 'opt3/opt3-20261213T034753Z-89c78e/packed',
    'split': 'frontsplit/frontsplit-20261213T055500Z-18d6a6/packed',
    'lite': 'lite12/lite12-20261213T083242Z-7de96c/packed',
    'intact': 'intact-preempt/intact-20261213T113816Z-dc3197/packed',
    'balanced': 'lite12-preempt/l12p-20261213T115909Z-f74af2/packed',
    'mix': 'precision/20261213T122208Z-06590a',
    'global': 'precision/20261213T122951Z-85d35e',
    'dual': 'precision/20261213T123241Z-a497a2',
    'midpoint': 'precision/20261213T123804Z-5df60a',
    'extra': 'windows/w2-20261214T052532Z-889be9',
}
FOUR = (400, 500, 700, 800)
MODELS = {'initial': {
    800: RESULTS/'encoder-context-full/20261211T084511Z-5c8e00',
    **{f: RESULTS/f'encoder-tail-windows/20261211T094442Z-2648b0/{f}/single-session'
       for f in FOUR[:-1]}}}
for stage, base in STAGES.items():
    MODELS[stage] = {f: RESULTS/f'encoder-{base}/models/{f}'
                     for f in ((100,200,300,600) if stage == 'extra' else FOUR)}
MODELS['w5'] = {**MODELS['midpoint'], **MODELS.pop('extra')}


def package(folder, full=False):
    model = folder/'encoder.onnx'
    cache = folder/'encoder_contexts.bin'
    require(model.stat().st_size > 0, str(model))
    with tarfile.open(cache, 'r:') as archive:
        meta = json.load(archive.extractfile('context.json'))['metaDef']
        rai = archive.getmember('compiled.rai')
        require(rai.size > 0 and rai.offset_data + rai.size <= cache.stat().st_size, str(cache))
    paths = {Path(node['vaimlParam'][key]) for node in meta
             for key in ('vaimlModelPath', 'vaimlUnarchivePath', 'configJson') if node['vaimlParam'].get(key)}
    require(meta and paths, 'Empty Vitis package')
    missing = [str(p) for p in sorted(paths) if not p.exists()]
    row = dict(path=str(folder.relative_to(ROOT)), model_sha256=sha(model), commands=len(meta),
               archive_bytes=cache.stat().st_size, paths=len(paths), missing=missing)
    if (folder/'evidence.json').exists():
        evidence = json.loads((folder/'evidence.json').read_text())
    elif folder.parent.parent.parent.name == 'encoder-precision':
        evidence = json.loads((folder.parent.parent/'private/plan.json').read_text())['models']['candidate'][folder.name]
    else:
        extra = json.loads((folder.parent.parent/'summary.json').read_text())['results'][folder.name]['package']
        evidence = dict(model_sha256=extra['encoder.onnx'],context_sha256=extra['encoder_contexts.bin'])
    require(row['model_sha256']==evidence['model_sha256'], f'Model digest changed: {folder}')
    if full:
        row['context_sha256'] = sha(cache)
        require(row['context_sha256']==evidence['context_sha256'], f'Context digest changed: {folder}')
    return row


def inventory(full=False):
    cfg = load_config()
    runtime = asset(cfg, 'npu_runtime_root')
    files = {
        'profile': BINARY, 'gpu': GPU, 'mel_rebuild': MEL, 'cpu': M2/'encoder_dynamic.onnx',
        'weights': M2/'weights.f32', 'cpu_python': runtime/'venv/bin/python',
        'npu_python': runtime/'ryzen-1.9.0-venv/bin/python',
        'xrt': runtime/'xrt-root/opt/xilinx/xrt/bin/xrt-smi',
        'bench': RESULTS/'build-mtmd-npu/bench/mtmd-async-bench',
        'server': asset(cfg,'asr_binary'), 'asr': asset(cfg,'asr_model'), 'mmproj': asset(cfg,'asr_mmproj'),
        'bridge_lib': RESULTS/'build-mtmd-npu/bin/libmtmd.so',
        **{name: LIBS/name for name in ('libmtmd.so','libggml.so','libggml-vulkan.so','libggml-base.so','libggml-cpu.so')}}
    executables = {'profile','gpu','mel_rebuild','cpu_python','npu_python','xrt','bench','server'}
    available = {k: p.is_file() and p.stat().st_size > 0 and
                 os.access(p, os.X_OK if k in executables else os.R_OK) for k,p in files.items()}
    packages = {}
    for stage, folders in MODELS.items():
        if stage == 'w5':
            folders = {k:v for k,v in folders.items() if k not in FOUR}
        packages[stage] = {}
        for f, folder in folders.items():
            try:
                packages[stage][str(f)] = package(folder, full)
            except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
                packages[stage][str(f)] = {'error': str(exc)}
    return dict(available=available, gpu_source_matches=sha(W5/'gpu.cpp') == sha(ROOT/'scripts/encoder_call_cost/gpu.cpp'),
                packages=packages)
