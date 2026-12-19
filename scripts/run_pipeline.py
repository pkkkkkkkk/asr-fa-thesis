#!/usr/bin/env python3
"""Run one foreground ASR/FA pair; refuse existing model processes."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
import signal
import sys
import time
import urllib.request
from project_config import load_config, validate, runtime_env, asr_command
from run_placement_ab import (ManagedProcess, MemoryGuard, ExperimentError, process_ids,
                              available_bytes, assert_ports_free, wait_ready, descendant_ids)
from pathlib import Path

DRY_SETTINGS = dict(dry_multiplier=1.0, dry_base=1.75,
                    dry_allowed_length=4, dry_penalty_last_n=64)


def add_repetition_options(parser, default=True):
    parser.add_argument('--repeat-guard', action=argparse.BooleanOptionalAction, default=default,
                        help='Stop long repeated ASR suffixes (enabled for llama-fa by default)')
    parser.add_argument('--asr-dry', action=argparse.BooleanOptionalAction, default=default,
                        help='Penalize repeated ASR sequences (enabled for llama-fa by default)')


def plan_for(config, slots, encoder, repeat_guard=None, asr_dry=None):
    # The legacy baseline uses a different binary without the thesis guard.
    enabled = config['runtime'].get('fa_backend') == 'llama'
    if repeat_guard is None:
        repeat_guard = enabled
    if asr_dry is None:
        asr_dry = enabled
    if repeat_guard and config['runtime'].get('fa_backend') != 'llama':
        raise ExperimentError('repeat guard requires the updated thesis server build')
    if encoder == 'npu-sync' and (slots != 1 or config['runtime'].get('fa_backend') != 'llama'):
        raise ExperimentError('npu-sync requires the single-slot llama-fa configuration')
    network = config['network']
    asr_url = f"http://{network['host']}:{network['asr_port']}"
    pipe_url = f"http://{network['host']}:{network['pipeline_port']}"
    asr = asr_command(config, slots=slots, no_cache_prompt=True)
    if asr_dry:
        # Penalize continuing a repeated token sequence before greedy selection.
        for key, value in DRY_SETTINGS.items():
            asr.extend(['--' + key.replace('_','-'), str(value)])
        asr.extend(['--dry-sequence-breaker', 'none'])
    pipeline = [sys.executable, config['paths']['pipeline_script'], '--config', config['_file']]
    return {'asr_command': asr, 'pipeline_command': pipeline, 'pipeline_url': pipe_url,
            'asr_url': asr_url, 'encoder': encoder, 'repeat_guard': repeat_guard, 'asr_dry': asr_dry,
            'fa_binary': config['paths']['fa_binary'], 'fa_mode': config['runtime']['fa_mode']}


@contextmanager
def running(config, plan, directory=None):
    """Own the NPU bridge for the full ASR lifetime. Keep its manifest out of FA."""
    import fcntl
    from run_encoder_real_profile import LOCK as window_lock
    from run_mtmd_async_prefetch import BridgeDaemon, LOCK
    validate(config)
    network = config['network']
    with ExitStack() as stack:
        for path in (LOCK, window_lock):
            path.parent.mkdir(parents=True, exist_ok=True)
            fcntl.flock(stack.enter_context(path.open('a')), fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle(network)
        env = runtime_env(config)
        asr_env = runtime_env(config, component='asr')
        for e in (env, asr_env):
            e.pop('MTMD_AUDIO_NPU_MANIFEST', None)
            e.pop('MTMD_AUDIO_ASYNC_PREFETCH', None)
            e.pop('LLAMA_ASR_REPEAT_GUARD', None)
        if plan['repeat_guard']:
            asr_env['LLAMA_ASR_REPEAT_GUARD'] = '1'
        daemon = None
        if plan['encoder'] == 'npu-sync':
            run_dir = directory or Path(config['paths']['results_dir']) / 'pipeline' / str(time.time_ns())
            daemon = BridgeDaemon(Path(config['paths']['npu_runtime_root']), run_dir / 'bridge', warmup=1)
            stack.enter_context(daemon)
            asr_env['MTMD_AUDIO_NPU_MANIFEST'] = str(daemon.manifest_path)
            check_idle(network)

        def launch(cmd, env, name):
            log = stack.enter_context((directory / name).open('x')) if directory else None
            process = ManagedProcess(cmd, env=env, log=log)
            stack.callback(process.stop)
            return process

        upstream = launch(plan['asr_command'], asr_env, 'asr.log')
        worker = launch(plan['pipeline_command'], env, 'pipeline.log')
        guard = stack.enter_context(MemoryGuard(upstream, worker))
        wait_ready(plan['asr_url'], upstream, guard)
        if plan.get('asr_dry'):
            with urllib.request.urlopen(plan['asr_url'] + '/props', timeout=5) as response:
                params = json.load(response)['default_generation_settings']['params']
            if 'dry' not in params['samplers'] or any(params.get(k) != v for k,v in DRY_SETTINGS.items()):
                raise ExperimentError('ASR server did not activate the requested DRY settings')
            plan['dry_verified'] = {k:params[k] for k in DRY_SETTINGS}
        wait_ready(plan['pipeline_url'], worker, guard, plan['asr_url'])
        children = descendant_ids(worker.proc.pid) - {worker.proc.pid}
        yield upstream, worker, guard, daemon
    remaining = [pid for pid in children if Path(f'/proc/{pid}').exists()]
    if remaining:
        raise ExperimentError(f'owned children remain: {remaining}')


def check_idle(network):
    if process_ids('llama-server') or process_ids('qwen3-asr-cli') or process_ids('llama-fa'):
        raise ExperimentError('existing model process; refusing another instance')
    if available_bytes() < 8 * 1024**3:
        raise ExperimentError('less than 8 GiB available before startup')
    assert_ports_free((network['asr_port'], network['pipeline_port']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--slots', type=int, choices=(1, 4), default=1)
    parser.add_argument('--encoder', choices=('gpu', 'npu-sync'), default='gpu')
    add_repetition_options(parser, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    plan = plan_for(config, args.slots, args.encoder, args.repeat_guard, args.asr_dry)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    os.umask(0o077)
    with running(config, plan) as (upstream, worker, guard, daemon):
        print(json.dumps({'status': 'ready', **plan}), flush=True)
        while True:
            guard.check()
            if any(p and p.proc.poll() is not None for p in (upstream, worker, daemon)):
                raise ExperimentError('a model service exited')
            time.sleep(0.5)


if __name__ == '__main__':
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGHUP', None)):
        if sig is None:
            continue
        signal.signal(sig, stop)
    try:
        main()
    except ExperimentError as exc:
        print(json.dumps({'error': str(exc)}), file=sys.stderr)
        sys.exit(1)
