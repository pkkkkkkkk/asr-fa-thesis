#!/usr/bin/env python3
"""Run one foreground ASR/FA pair; refuse existing model processes."""
import argparse
import json
import signal
import sys
import time
from project_config import load_config, validate, runtime_env, asr_command
from run_placement_ab import (ManagedProcess, MemoryGuard, ExperimentError, process_ids,
                              available_bytes, assert_ports_free, wait_ready, descendant_ids)
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--slots', type=int, choices=(1, 4), default=1)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    network = config['network']
    asr_url = f"http://{network['host']}:{network['asr_port']}"
    pipe_url = f"http://{network['host']}:{network['pipeline_port']}"
    asr = asr_command(config, slots=args.slots, no_cache_prompt=True)
    pipeline = [sys.executable, config['paths']['pipeline_script'], '--config', config['_file']]
    plan = {'asr_command': asr, 'pipeline_command': pipeline, 'pipeline_url': pipe_url,
            'fa_binary': config['paths']['fa_binary'], 'fa_mode': config['runtime']['fa_mode']}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    validate(config)
    if process_ids('llama-server') or process_ids('qwen3-asr-cli') or process_ids('llama-fa'):
        raise ExperimentError('existing model process; refusing another instance')
    if available_bytes() < 8 * 1024**3:
        raise ExperimentError('less than 8 GiB available before startup')
    assert_ports_free((network['asr_port'], network['pipeline_port']))
    upstream = worker = None
    children = set()
    try:
        env = runtime_env(config)
        upstream = ManagedProcess(asr, env=runtime_env(config, component='asr'))
        worker = ManagedProcess(pipeline, env=env)
        with MemoryGuard(upstream, worker) as guard:
            wait_ready(asr_url, upstream, guard)
            wait_ready(pipe_url, worker, guard, asr_url)
            children = descendant_ids(worker.proc.pid) - {worker.proc.pid}
            print(json.dumps({'status': 'ready', **plan}), flush=True)
            while True:
                guard.check()
                if upstream.proc.poll() is not None or worker.proc.poll() is not None:
                    raise ExperimentError('a model service exited')
                time.sleep(0.5)
    finally:
        errors = []
        for process in (upstream, worker):
            if process:
                try:
                    process.stop()
                except ExperimentError as exc:
                    errors.append(str(exc))
        remaining = [pid for pid in children if Path(f'/proc/{pid}').exists()]
        if remaining:
            errors.append(f'owned children remain: {remaining}')
        if errors:
            raise ExperimentError('; '.join(errors))


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        main()
    except ExperimentError as exc:
        print(json.dumps({'error': str(exc)}), file=sys.stderr)
        sys.exit(1)
