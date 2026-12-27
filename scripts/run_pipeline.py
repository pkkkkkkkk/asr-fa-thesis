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


FA_MODES = ('cpu', 'gpu_encoder', 'gpu_decoder', 'both')
FA_LOCK_POLICIES = ('plain', 'decode_first')


def plan_for(config, slots, encoder, repeat_guard=None, asr_dry=None, *,
             fa_mode=None, fa_serial=False, fa_lock_policy='plain', allow_multislot_npu=False):
    # The legacy baseline uses a different binary without the thesis guard.
    enabled = config['runtime'].get('fa_backend') == 'llama'
    if repeat_guard is None:
        repeat_guard = enabled
    if asr_dry is None:
        asr_dry = enabled
    if repeat_guard and config['runtime'].get('fa_backend') != 'llama':
        raise ExperimentError('repeat guard requires the updated thesis server build')
    if slots not in (1, 2, 4):
        raise ExperimentError(f'unsupported slot count: {slots}')
    if encoder == 'npu-sync':
        if config['runtime'].get('fa_backend') != 'llama':
            raise ExperimentError('npu-sync requires the llama-fa configuration')
        if slots != 1 and not allow_multislot_npu:
            raise ExperimentError(
                'npu-sync requires the single-slot llama-fa configuration by default; '
                'pass --allow-experimental-multislot-npu for Gate 0 / gated multi-slot runs'
            )
    resolved_fa_mode = fa_mode or config['runtime']['fa_mode']
    if resolved_fa_mode not in FA_MODES:
        raise ExperimentError(f'unsupported FA compute mode: {resolved_fa_mode}')
    if fa_lock_policy not in FA_LOCK_POLICIES:
        raise ExperimentError(f'unsupported FA lock policy: {fa_lock_policy}')
    network = config['network']
    asr_url = f"http://{network['host']}:{network['asr_port']}"
    pipe_url = f"http://{network['host']}:{network['pipeline_port']}"
    asr = asr_command(config, slots=slots, no_cache_prompt=True)
    if encoder == 'cpu-asr':
        # Only the ASR process moves to CPU. Keep the GPU FA child unchanged.
        asr[asr.index('-ngl') + 1] = '0'
        asr[asr.index('--mmproj-offload')] = '--no-mmproj-offload'
        asr.extend(['--device', 'none', '--no-kv-offload', '--no-op-offload'])
    if asr_dry:
        # Penalize continuing a repeated token sequence before greedy selection.
        for key, value in DRY_SETTINGS.items():
            asr.extend(['--' + key.replace('_','-'), str(value)])
        asr.extend(['--dry-sequence-breaker', 'none'])
    pipeline = [sys.executable, config['paths']['pipeline_script'], '--config', config['_file']]
    if fa_serial:
        pipeline.append('--fa-serial')
    if fa_lock_policy != 'plain':
        pipeline.extend(['--fa-lock-policy', fa_lock_policy])
    return {'asr_command': asr, 'pipeline_command': pipeline, 'pipeline_url': pipe_url,
            'asr_url': asr_url, 'encoder': encoder, 'slots': slots,
            'context_per_slot': config['runtime']['context_per_slot'],
            'repeat_guard': repeat_guard, 'asr_dry': asr_dry,
            'fa_binary': config['paths']['fa_binary'], 'fa_mode': resolved_fa_mode,
            'fa_serial': bool(fa_serial), 'fa_lock_policy': fa_lock_policy,
            'allow_multislot_npu': bool(allow_multislot_npu)}


@contextmanager
def running(config, plan, directory=None, *, guard_interval_s=1.0, rss_limit_bytes=None):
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
        env = runtime_env(config, fa_mode=plan.get('fa_mode'))
        asr_env = runtime_env(config, component='asr')
        for e in (env, asr_env):
            e.pop('MTMD_AUDIO_NPU_MANIFEST', None)
            e.pop('MTMD_AUDIO_ASYNC_PREFETCH', None)
            e.pop('LLAMA_ASR_REPEAT_GUARD', None)
            e.pop('FA_SERIAL_OVERLAP', None)
            e.pop('FA_LOCK_POLICY', None)
        if plan.get('fa_serial'):
            env['FA_SERIAL_OVERLAP'] = '1'
        env['FA_LOCK_POLICY'] = plan.get('fa_lock_policy', 'plain')
        assert 'MTMD_AUDIO_NPU_MANIFEST' not in env
        if plan['repeat_guard']:
            asr_env['LLAMA_ASR_REPEAT_GUARD'] = '1'
        daemon = None
        fixed_lib = None
        if plan.get('npu_variant') == 'pooled':
            from build_pooled_kv import fixed_server
            from run_encoder_real_profile import sha
            if plan['encoder'] != 'npu-sync' or '--no-cache-prompt' not in plan['asr_command']:
                raise ExperimentError('Pooled KV cleanup requires uncached NPU ASR')
            fixed_lib = fixed_server().parent/'libllama.so.0'
            # Keep the selected trace/scheduling implementation ahead of the
            # stock server libraries. Only the KV library is interposed.
            asr_env['LD_PRELOAD'] = str(fixed_lib)
            plan['asr_command'].append('--no-kv-unified')
            plan['pooled_kv_sha256'] = sha(fixed_lib)
        if plan['encoder'] == 'npu-sync':
            run_dir = directory or Path(config['paths']['results_dir']) / 'pipeline' / str(time.time_ns())
            daemon = BridgeDaemon(Path(config['paths']['npu_runtime_root']), run_dir / 'bridge', warmup=1,
                                  variant=plan.get('npu_variant', 'midpoint'))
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
        extra_roots = {'bridge': daemon} if daemon is not None else None
        guard = stack.enter_context(MemoryGuard(
            upstream, worker, extra_roots=extra_roots,
            rss_limit_bytes=rss_limit_bytes, interval_s=guard_interval_s,
        ))
        wait_ready(plan['asr_url'], upstream, guard)
        if fixed_lib is not None:
            libs = {Path(line.split()[-1]).resolve()
                    for line in Path(f'/proc/{upstream.proc.pid}/maps').read_text().splitlines()
                    if '/libllama.so.' in line}
            if libs != {fixed_lib.resolve()}:
                raise ExperimentError('Pooled ASR loaded the wrong KV library')
        with urllib.request.urlopen(plan['asr_url'] + '/props', timeout=5) as response:
            props = json.load(response)
        expected_slots = plan.get('slots', 1)
        expected_slot_ctx = plan.get('context_per_slot', config['runtime']['context_per_slot'])
        actual_slots = props.get('total_slots')
        actual_slot_ctx = props.get('default_generation_settings', {}).get('n_ctx')
        if actual_slots != expected_slots or actual_slot_ctx != expected_slot_ctx:
            raise ExperimentError(
                f'ASR /props mismatch: got total_slots={actual_slots}, n_ctx={actual_slot_ctx}; '
                f'expected slots={expected_slots}, n_ctx={expected_slot_ctx}'
            )
        plan['props_verified'] = {'total_slots': actual_slots, 'slot_n_ctx': actual_slot_ctx}
        if plan.get('asr_dry'):
            params = props['default_generation_settings']['params']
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
    parser.add_argument('--slots', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--encoder', choices=('gpu', 'npu-sync'), default='gpu')
    parser.add_argument('--fa-mode', choices=FA_MODES, default=None,
                        help='Override FA_COMPUTE_MODE for the pipeline')
    parser.add_argument('--fa-serial', action='store_true',
                        help='Run ASR before FA encode (disable overlap)')
    parser.add_argument('--fa-lock-policy', choices=FA_LOCK_POLICIES, default='plain',
                        help='FAProcess lock scheduling policy (default: plain)')
    parser.add_argument('--allow-experimental-multislot-npu', action='store_true',
                        help='Allow npu-sync with --slots > 1 (for Gate 0 / gated multi-slot runs only)')
    add_repetition_options(parser, default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    plan = plan_for(
        config, args.slots, args.encoder, args.repeat_guard, args.asr_dry,
        fa_mode=args.fa_mode, fa_serial=args.fa_serial,
        fa_lock_policy=args.fa_lock_policy,
        allow_multislot_npu=args.allow_experimental_multislot_npu,
    )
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
