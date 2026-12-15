#!/usr/bin/env python3
"""Final read-only provenance, linkage and production-preservation check."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
from project_config import ROOT, load_config, validate
from source_versions import engine_version


def run(*command):
    return subprocess.check_output(command, text=True).strip()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    # The migration inventory and original build report describe the two-engine baseline.
    config = load_config(ROOT / 'configs/baseline-gpu.json')
    validate(config)
    inventory = json.loads((ROOT / 'docs/baseline-inventory.json').read_text())
    build = json.loads((ROOT / 'results/build/build-report.json').read_text())
    assert build['status'] == 'passed', 'Clean build has not completed'
    checks = json.loads((ROOT / 'results/migration-check.json').read_text())
    assert checks['status'] == 'passed'
    report = {'scope': 'build/linkage/stub/environment checks; no actual model inference',
              'root': str(ROOT), 'engines': {}, 'shared_source_files_unchanged': True,
              'production_files_unchanged': True, 'production_health': {}}
    for name, original in inventory['engines'].items():
        target = ROOT / 'engines' / name
        assert not (target / '.git').exists(), 'Unexpected nested Git metadata'
        assert Path(run('git', '-C', str(target), 'rev-parse', '--show-toplevel')).resolve() == ROOT
        version = engine_version(name)
        assert version['inherited_engine_commit'] == original['commit']
        assert run('git', '-C', original['source'], 'rev-parse', 'HEAD') == original['commit']
        assert run('git', '-C', original['source'], 'status', '--porcelain') == original['source_status']
        assert sha(original['baseline_binary']) == original['baseline_binary_sha256']
        report['engines'][name] = {**version, 'original_experiment_unchanged': True}
    for original in inventory['files']:
        assert sha(original['source']) == original['source_sha256']
    for path, digest in inventory['production_files_before'].items():
        assert sha(path) == digest
    for key in ('asr_binary', 'fa_binary'):
        binary = config['paths'][key]
        assert sha(binary) == build['binaries'][key]['sha256']
        result = subprocess.run([binary, '--help'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=20)
        assert result.returncode == 0, f'{key} help failed'
        libraries = run('ldd', binary)
        assert 'not found' not in libraries
        for line in libraries.splitlines():
            if 'libggml' in line or 'libllama' in line or 'libmtmd' in line:
                assert str(ROOT / 'engines') in line, 'Linked an external engine library'
    report['binary_help_and_linkage'] = 'passed'
    for url in ('http://127.0.0.1:8088/health', 'http://127.0.0.1:8765/health'):
        with urllib.request.urlopen(url, timeout=5) as response:
            report['production_health'][url] = json.load(response)
        assert report['production_health'][url]['status'] == 'ok'
    expected = [int(line.strip().split()[0]) for line in inventory['production_processes_before']]
    assert all(Path(f'/proc/{pid}').exists() for pid in expected)
    for line in inventory['production_processes_before']:
        pid, _, command = line.strip().split(maxsplit=2)
        current = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode().strip()
        assert current == command
    refusal = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/run_pipeline.py')],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
    assert refusal.returncode == 1 and 'existing model process' in refusal.stderr
    report['existing_model_guard'] = 'refused without starting a model'
    report['production_pids_preserved'] = expected
    report['stub_checks'] = checks['checks']
    report['build_resources'] = json.loads((ROOT / 'results/build/resources-final.json').read_text())
    assert report['build_resources']['status'] == 'finished' and report['build_resources']['exit_code'] == 0
    cold_build = ROOT / 'results/build/resources-pre-ui-fix.json'
    if cold_build.exists():
        report['first_complete_build_resources'] = json.loads(cold_build.read_text())
    report['migrated_file_sha256'] = {str(path.relative_to(ROOT)): sha(path)
        for folder in ('scripts', 'pipeline', 'npu', 'configs', 'docs')
        for path in (ROOT / folder).iterdir() if path.is_file()}
    report['status'] = 'passed'
    (ROOT / 'results/migration-final.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('root', 'status', 'binary_help_and_linkage',
                                                 'existing_model_guard', 'production_pids_preserved')}, indent=2))


if __name__ == '__main__':
    main()
