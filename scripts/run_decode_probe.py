"""Controlled paired decode profiling. Requires idle host, never stops production."""
import argparse
import json
import os
from pathlib import Path
import time

import run_concurrency_attribution as runner
from audit_concurrency_attribution import audit_block, load_reference_texts
from build_decode_probe import OUT, SOURCE, instrument
from run_encoder_real_profile import durable, sha
from project_config import ROOT, load_config


def setup():
    cfg = load_config(ROOT/'configs/llama-fa.json')
    trace = OUT/'trace-bin'
    assert (trace/SOURCE.name).read_text() == instrument(SOURCE.read_text())
    for path, digest in json.loads((trace/'build.json').read_text()).items():
        assert sha(Path(path)) == digest, path
    rows, digest = runner.load_verified_manifest()
    selected = runner.select_stratified_40(rows)
    controls = runner.build_stage_plan('stage2', selected)
    schedule = []
    for spec in controls:
        key = (spec['encoder'], spec['path_mode'], spec['concurrency'])
        if key not in [('npu-sync', 'R1', i) for i in (1, 2, 4)] + [
                ('npu-sync', 'R0', 4), ('gpu', 'R1', 4)]:
            continue
        modes = ['trace']
        if key in [('npu-sync', 'R1', 1), ('npu-sync', 'R1', 4)]:
            modes = ['control', 'trace'] if spec['round'] == 0 else ['trace', 'control']
        for mode in modes:
            schedule.append(dict(spec, mode=mode, block_id=spec['block_id']+'-'+mode))
    assert len(schedule) == 14
    hashes = runner.collect_asset_hashes(cfg)
    for p in (Path(__file__), trace/'llama-server', trace/'libllama-server-impl.so',
              SOURCE, trace/SOURCE.name, trace/'build.json', Path(runner.__file__)):
        hashes[str(p)] = sha(p)
    meta = dict(config=cfg, sha256=hashes, manifest_sha256=digest,
                selected_samples=[{k: s[k] for k in ('sample_id', 'speaker_id', 'audio_filepath',
                                  'sha256', 'duration_s', 'duration_bin', 'num_frames', 'windows')}
                                  for s in selected],
                warmup_files=[dict(name=p.name, windows=runner.shapes(p)) for p in runner.WARM],
                repeat_guard=True, asr_dry=True, blocks=schedule)
    return meta, {r['sample_id']: r for r in selected}


def run(folder):
    if not __debug__:
        raise RuntimeError('Requires assertions')
    os.umask(0o077)
    meta, rows = setup()
    print('Verified inputs, 14 blocks, 560 formal requests', flush=True)
    if folder is None:
        return
    assert folder.resolve().parent == OUT.resolve()
    runner.check_idle(meta['config']['network'])
    folder.mkdir(exist_ok=False)
    durable(folder/'setup.json', meta)
    refs = load_reference_texts()
    for spec in meta['blocks']:
        cfg = load_config(ROOT/'configs/llama-fa.json')
        block = folder/spec['block_id']
        os.environ.pop('ASR_DECODE_TRACE', None)
        if spec['mode'] == 'trace':
            cfg['paths']['asr_binary'] = str(OUT/'trace-bin/llama-server')
            os.environ['ASR_DECODE_TRACE'] = str(block/'trace.txt')
        try:
            runner.run_block(cfg, block, spec, rows, meta)
        finally:
            os.environ.pop('ASR_DECODE_TRACE', None)
        records, _ = audit_block(block, spec, meta, verify_assets=False, ref_texts=refs)
        if spec['mode'] == 'trace':
            lines = (block/'trace.txt').read_text().splitlines()
            assert sum(x.startswith('I ') for x in lines) == len(records)+len(runner.WARM)
            assert sum(x.startswith('Y ') for x in lines) > 0
        print('AUDIT OK', block.name, flush=True)
        time.sleep(3)
    for p, h in meta['sha256'].items():
        assert sha(Path(p)) == h
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', help='new directory name within results/decode-probe (default dry run)')
    args = parser.parse_args()
    run(OUT/args.run if args.run else None)
