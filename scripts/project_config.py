"""Resolve project-local programs and explicitly shared, read-only assets."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'configs/baseline-gpu.json'


def load_config(filename=None):
    source = Path(filename or os.environ.get('THESIS_CONFIG', DEFAULT_CONFIG)).expanduser().resolve()
    config = json.loads(source.read_text(encoding='utf-8'))
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported configuration schema')
    config['_file'] = str(source)
    for key, value in config['paths'].items():
        p = Path(os.path.expandvars(value)).expanduser()
        config['paths'][key] = str((ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    ports = [config['network'][key] for key in ('asr_port', 'pipeline_port')]
    if len(set(ports)) != 2 or any(not 8090 <= p <= 65535 or p in (8088, 8765) for p in ports):
        raise ValueError('Use distinct temporary ports >=8090, excluding production ports')
    return config


def asset(config, key):
    return Path(config['paths'][key])


def runtime_env(config, fa_mode=None, component=None):
    env = os.environ.copy()
    env['THESIS_CONFIG'] = config['_file']
    if 'fa_filters' in config['paths']:
        env['FA_MEL_FILTERS'] = config['paths']['fa_filters']
    env['FA_COMPUTE_MODE'] = fa_mode or config['runtime']['fa_mode']
    if component == 'fa' and config['runtime'].get('fa_backend') == 'llama':
        # The ASR NPU graph and its calibration are specific to the 1.7B tower.
        env.pop('MTMD_AUDIO_NPU_MANIFEST', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['GGUF_PY_PATH'] = str(ROOT / 'engines/llama.cpp/gguf-py')
    for key in ('FA_DEBUG_CLASSES', 'FA_DEBUG_MEL', 'FA_DEBUG_FEATURES'):
        env.pop(key, None)
    if component:
        directory = asset(config, component + '_binary').parent
        libraries = [directory, directory / 'ggml/src', directory / 'ggml/src/ggml-cpu',
                     directory / 'ggml/src/ggml-vulkan']
        env['LD_LIBRARY_PATH'] = ':'.join(map(str, libraries)) + ':' + env.get('LD_LIBRARY_PATH', '')
    return env


def asr_command(config, slots=1, ngl=None, binary=None, no_cache_prompt=False):
    r, n, p = config['runtime'], config['network'], config['paths']
    command = [str(binary or p['asr_binary']), '-m', p['asr_model'], '--mmproj', p['asr_mmproj'],
        '--host', n['host'], '--port', str(n['asr_port']), '-t', str(r['asr_threads']),
        '-tb', str(r['asr_threads_batch']), '-c', str(r['context_per_slot'] * slots), '-np', str(slots),
        '-ngl', str(r['asr_ngl'] if ngl is None else ngl), '--mmproj-offload', '--no-warmup',
        '--no-jinja', '--verbosity', '4', '--cache-ram', str(r['cache_ram_mib']),
        '--temp', str(r['temperature']), '--seed', str(r['seed']), '-n', str(r['max_tokens']),
        '--no-context-shift']
    if no_cache_prompt:
        command.append('--no-cache-prompt')
    return command


def validate(config, require_binaries=True):
    keys = ['pipeline_script', 'asr_model', 'asr_mmproj', 'fa_model',
            'npu_runtime_root', 'npu_export_python', 'npu_reference_model_dir', 'npu_seed_dir']
    if require_binaries:
        keys += ['asr_binary', 'fa_binary']
    keys.append('fa_mmproj' if config['runtime'].get('fa_backend') == 'llama' else 'fa_filters')
    missing = [key for key in keys if not asset(config, key).exists()]
    if missing:
        raise FileNotFoundError('Missing configured assets: ' + ', '.join(missing))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--path', help='Print one resolved asset path')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.check:
        validate(config)
    print(config['paths'][args.path] if args.path else json.dumps(config, indent=2))
