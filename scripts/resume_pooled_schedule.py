"""Continue an interrupted pooled admission study, retaining only complete audited blocks."""
import argparse
import json
import os
import signal
import time
from pathlib import Path

from audit_prefill_schedule import validate_steps
from run_prefill_schedule import (OUT, check_block, check_idle, flush_block, get_config,
                                  load_reference_texts, runner, schedule, sha)


def resume(folder):
    assert folder.resolve().parent == OUT.resolve()
    cfg = get_config()
    check_idle(cfg['network'])
    meta = json.loads((folder/'setup.json').read_text())
    raw, digest = runner.load_verified_manifest()
    rows = runner.select_stratified_40(raw)
    assert meta['manifest_sha256'] == digest and meta['selected_samples'] == rows
    assert meta['config'] == cfg and meta['repeat_guard'] and meta['asr_dry']
    assert meta['blocks'] == runner.pooled_setup(schedule(rows), {})
    for p,h in meta['sha256'].items():
        assert sha(Path(p)) == h, p
    refs = load_reference_texts()
    todo = []
    for spec in meta['blocks']:
        block = folder/spec['block_id']
        if block.exists():
            validate_steps(block, spec['policy'])
            recs, _, _ = check_block(block, spec, meta, refs)
            assert len(recs) == 40
            print('RETAIN', block.name, flush=True)
        else:
            todo.append(spec)
    for spec in todo:
        block = folder/spec['block_id']
        os.environ.update(THESIS_ASR_SCHEDULE=spec['policy'], THESIS_SCHEDULE_TRACE=str(block/'schedule.txt'))
        try:
            runner.run_block(cfg, block, spec, {r['sample_id']:r for r in rows}, meta)
        finally:
            os.environ.pop('THESIS_ASR_SCHEDULE')
            os.environ.pop('THESIS_SCHEDULE_TRACE')
        flush_block(block)
        validate_steps(block, spec['policy'])
        check_block(block, spec, meta, refs)
        print('AUDIT OK', block.name, flush=True)
        time.sleep(15)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    def stop(sig, frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', required=True)
    resume(OUT/parser.parse_args().resume)
