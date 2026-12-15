#!/usr/bin/env python3
"""Build the migrated engines with bounded parallelism; never loads a model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from project_config import ROOT, load_config
from source_versions import engine_version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=1, choices=(1, 2))
    parser.add_argument('--config')
    args = parser.parse_args()
    config = load_config(args.config)
    llama_fa = config['runtime'].get('fa_backend') == 'llama'
    output = ROOT / ('results/build-mtmd-npu' if llama_fa else 'results/build')
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'scope': 'independent project build; no model execution', 'engines': {}}
    common = ['-DCMAKE_BUILD_TYPE=Release', '-DGGML_VULKAN=ON', '-DGGML_LLAMAFILE=ON',
              '-DGGML_BLAS=OFF', '-DGGML_NATIVE=ON', '-DGGML_CCACHE=OFF',
              '-DGGML_BUILD_TESTS=OFF', '-DGGML_BUILD_EXAMPLES=OFF']
    targets = ['llama-server', 'llama-bench']
    engines = []
    if llama_fa:
        targets.extend(['llama-fa', 'llama-mtmd-cli'])
    else:
        engines.append(('qwen3-asr-cpp', ['-DQWEN3_ASR_TIMING=OFF'], ['qwen3-asr-cli']))
    engines.append(('llama.cpp', ['-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
                                  '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_UI=OFF',
                                  '-DLLAMA_USE_PREBUILT_UI=OFF'], targets))
    start = time.monotonic()
    try:
        for name, flags, targets in engines:
            source = ROOT / 'engines' / name
            build_dir = output if llama_fa else source / 'build'
            configure = ['cmake', '-S', str(source), '-B', str(build_dir), *common, *flags]
            build = ['cmake', '--build', str(build_dir), '--parallel', str(args.jobs), '--target', *targets]
            item = report['engines'][name] = {**engine_version(name),
                'configure': configure, 'build': build, 'status': 'running'}
            (output / 'build-report.json').write_text(json.dumps(report, indent=2) + '\n')
            for command in (configure, build):
                subprocess.run(command, check=True)
            item['status'] = 'built'
        report['binaries'] = {key: {'path': config['paths'][key],
            'sha256': hashlib.sha256(Path(config['paths'][key]).read_bytes()).hexdigest()}
            for key in ('asr_binary', 'fa_binary')}
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - start
        (output / 'build-report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
