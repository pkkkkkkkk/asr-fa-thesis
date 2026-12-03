"""Record monorepo revisions and engine fingerprints without nested Git metadata."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from project_config import ROOT


def git(*arguments):
    return subprocess.check_output(['git', '-C', str(ROOT), *arguments], stderr=subprocess.DEVNULL)


def source_entries(name):
    prefix = 'engines/' + name + '/'
    paths = git('ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', prefix)
    entries = []
    for raw_path in sorted(set(paths.split(b'\0')) - {b''}):
        relative = raw_path.decode('utf-8')
        path = ROOT / relative
        if not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink():
            content = os.readlink(path).encode('utf-8')
            mode = '120000'
        else:
            content = path.read_bytes()
            mode = '100755' if path.stat().st_mode & 0o111 else '100644'
        entries.append({'path': relative[len(prefix):], 'mode': mode,
            'sha256': hashlib.sha256(content).hexdigest(),
            'git_blob': hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()})
    return entries


def fingerprint(entries):
    return hashlib.sha256(json.dumps(entries, ensure_ascii=True, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def engine_version(name):
    origins = json.loads((ROOT / 'docs/engine-origins.json').read_text())
    inherited = origins['engines'][name]
    entries = source_entries(name)
    try:
        revision = git('rev-parse', '--verify', 'HEAD').decode().strip()
    except subprocess.CalledProcessError:
        revision = None
    current = fingerprint(entries)
    return {'version_control': 'single_repository', 'project_commit': revision,
            'inherited_engine_commit': inherited['base_commit'],
            'source_sha256': current, 'source_files': len(entries),
            'matches_initial_source': current == inherited.get('initial_source_sha256'),
            'engine_dirty': bool(git('status', '--porcelain', '--', 'engines/' + name).strip())}


def freeze_baseline():
    path = ROOT / 'docs/engine-origins.json'
    origins = json.loads(path.read_text())
    history = json.loads((Path(origins['git_history_backup']) / 'manifest.json').read_text())
    for name, original in origins['engines'].items():
        if 'initial_source_sha256' in original:
            raise RuntimeError('Initial source fingerprints already exist; refusing to replace provenance')
        entries = source_entries(name)
        baseline = {row['path']: row for row in history['engines'][name]['entries']}
        for row in entries:
            assert row['path'] in baseline, f'Unexpected engine source: {name}/{row["path"]}'
            old = baseline[row['path']]
            assert row['git_blob'] == old['blob'] and row['mode'] == old['mode'], f'Engine file changed: {name}/{row["path"]}'
        original['initial_source_sha256'] = fingerprint(entries)
        original['initial_source_file_count'] = len(entries)
        original['excluded_from_public_snapshot'] = sorted(set(baseline) - {row['path'] for row in entries})
    path.write_text(json.dumps(origins, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-baseline', action='store_true')
    args = parser.parse_args()
    if args.freeze_baseline:
        freeze_baseline()
    print(json.dumps({name: engine_version(name) for name in ('llama.cpp', 'qwen3-asr-cpp')}, indent=2))
