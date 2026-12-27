"""FA priority ablation reusing the exact four-client Stage 2 baseline."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

import run_concurrency_attribution as runner
from audit_concurrency_attribution import audit_run, audit_block, load_reference_texts
from pooled_controls import Controls
from project_config import ROOT, load_config
from run_encoder_real_profile import durable, sha


def run(source, folder):
    assert folder.resolve().is_relative_to(ROOT/'results')
    cfg = load_config()
    rows, digest = runner.load_verified_manifest()
    selected = runner.select_stratified_40(rows)
    hashes = runner.collect_asset_hashes(cfg)
    specs = runner.pooled_setup(runner.build_stage_plan('fa-lock-ab', selected), hashes)
    controls = Controls(source, hashes)
    assert digest == controls.meta['manifest_sha256']
    assert cfg == controls.meta['config']
    hashes[str(Path(__file__).resolve())] = sha(Path(__file__))
    folder.mkdir(exist_ok=False)
    for s in specs:
        if s['concurrency'] == 4 and s['fa_lock_policy'] == 'plain':
            controls.link(folder, s)
    assert sum((folder/s['block_id']).is_symlink() for s in specs) == 2
    meta = dict(controls.meta, stage='fa-lock-ab', blocks=specs, sha256=hashes,
                reused_stage2=controls.root.name)
    meta.pop('created_at', None)
    durable(folder/'setup.json', meta)
    refs = load_reference_texts()
    by_id = {r['sample_id']: r for r in selected}
    for s in specs:
        block = folder/s['block_id']
        if not block.is_symlink():
            runner.run_block(cfg, block, s, by_id, meta)
            from run_prefill_schedule import flush_block
            flush_block(block)
            time.sleep(9)
        rows, _ = audit_block(block, s, meta, verify_assets=False, ref_texts=refs)
        assert all(r['valid_boundaries'] for r in rows)
        print('AUDIT OK', block.name, flush=True)
    report = audit_run(folder)
    report.update(new_requests=240, reused_requests=80, reused_stage2=controls.root.name)
    durable(folder/'pooled-summary.json', report)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    def stop(sig, frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pooled-controls', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    args = p.parse_args()
    run(args.pooled_controls, args.run_dir.resolve())
