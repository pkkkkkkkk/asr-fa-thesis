"""Freeze server-local, zero-copy AISHELL-1 Encoder manifests. No model imports."""
import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/datasets/aishell1-test-300'
OUT = SOURCE.parent / 'aishell1-encoder-v1'
EXPECTED = 'd43c93e46628706b104f67a5d0ecc2f483536bd8a07f948fcc5a18ec2250328a'
SEED = '20261226'
CORE = (4, 5, 7, 8)
EXTRA = (6, 9, 10, 11)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def rank(*keys):
    return digest('|'.join(map(str, (SEED, *keys))).encode())


def layout(samples):
    n = samples // 160 + 1
    return [100 * ((min(800, n-i) + 99) // 100) for i in range(0, n, 800)]


def candidates():
    src = (SOURCE / 'manifest.jsonl').read_bytes()
    require(digest(src) == EXPECTED, 'Unexpected source manifest')
    rows = []
    for raw in src.splitlines():
        row = json.loads(raw)
        p = (SOURCE / row['audio_filepath']).resolve(strict=True)
        require(p.parent == SOURCE / 'audio' and digest(p.read_bytes()) == row['sha256'], 'WAV mismatch')
        with wave.open(str(p)) as w:
            require(w.getparams()[:3] == (1, 2, 16000) and w.getcomptype() == 'NONE', 'WAV format')
            n = w.getnframes()
            data = w.readframes(n)
        require(n == row['num_frames'] and len(data) == 2*n and digest(data) == row['pcm_sha256'], 'PCM mismatch')
        k = (n + 15999) // 16000
        if (k-1)*16000 + 800 <= n <= k*16000 - 800:
            rows.append(dict(sample_id=row['sample_id'], speaker_id=row['speaker_id'],
                             wav=str(p.relative_to(ROOT)), sha256=row['sha256'], pcm_sha256=row['pcm_sha256'],
                             n_samples=n, seconds_bin=k, frames=layout(n)))
    return rows


def select(rows, bins, per_bin, per_speaker):
    """Integer flow. Capacity 1 on a (shape, speaker) pair forbids duplicates."""
    groups = defaultdict(list)
    for row in rows:
        if row['seconds_bin'] in bins:
            groups[row['seconds_bin'], row['speaker_id']].append(row)
    cap = defaultdict(dict)

    def edge(u, v, n):
        cap[u][v], cap[v][u] = n, 0

    for k in bins:
        edge('start', k, per_bin)
    for k, sp in sorted(groups, key=lambda pair: rank(*pair)):
        edge(k, sp, 1)
        edge(sp, 'end', per_speaker)
    for _ in range(len(bins)*per_bin):
        prev = {'start': None}
        queue = deque(['start'])
        while queue and 'end' not in prev:
            u = queue.popleft()
            for v, room in cap[u].items():
                if room and v not in prev:
                    prev[v] = u
                    queue.append(v)
        require('end' in prev, 'Infeasible shape/speaker quotas')
        v = 'end'
        while v != 'start':
            u = prev[v]
            cap[u][v] -= 1
            cap[v][u] += 1
            v = u
    result = [min(items, key=lambda r: rank(r['sample_id']))
              for (k, sp), items in groups.items() if cap[sp][k]]
    return sorted(result, key=lambda r: rank('order', r['sample_id']))


def make():
    rows = candidates()
    core = select(rows, CORE, 10, 2)
    extra = select(rows, EXTRA, 5, 1)
    full = core + extra
    used = {r['sample_id'] for r in full}
    # One held-out warmup per shape group plus a separate old four-shape join check.
    warm = [min((r for r in rows if r['seconds_bin'] == k and r['sample_id'] not in used),
                key=lambda r: rank('warm', r['sample_id'])) for k in CORE + EXTRA + (12,)]
    for i, r in enumerate(full + warm):
        r['id'] = f'A{i:03d}' if i < 60 else f'W{i-60:03d}'
    for key in ('sample_id', 'sha256', 'pcm_sha256'):
        require(len({r[key] for r in full+warm}) == 69, 'Duplicate audio or ID')
    files = {}
    stats = dict(source_sha256=EXPECTED, seed=SEED, guard_ms=50, frame_check='PCM length, native check pending')
    for name, subset in [('core40', core), ('extended60', full), ('warmup8', warm[:8]), ('join1', warm[8:])]:
        data = ''.join(json.dumps(r, sort_keys=True)+'\n' for r in subset).encode()
        files[name+'.jsonl'] = data
        counts = Counter(r['speaker_id'] for r in subset)
        frames = Counter(f for r in subset for f in r['frames'])
        stats[name] = dict(sha256=digest(data), recordings=len(subset), speakers=len(counts),
                           per_speaker_range=[min(counts.values()), max(counts.values())],
                           windows=sum(frames.values()), shapes=dict(sorted(frames.items())),
                           seconds=sum(r['n_samples'] for r in subset)/16000)
    for name, size, n in [('core40', 40, 2), ('extended60', 60, 3)]:
        s = stats[name]
        require((s['recordings'], s['speakers'], s['per_speaker_range']) == (size,20,[n,n]), name)
    require(stats['core40']['shapes'] == {400:10,500:10,700:10,800:10}, 'core layout')
    require(stats['extended60']['shapes'] == {100:5,200:5,300:5,400:10,500:10,600:5,700:10,800:25}, 'extended layout')
    require(warm[-1]['frames'] == [800,400], 'join check')
    files['summary.json'] = (json.dumps(stats, indent=2)+'\n').encode()
    return files


def verify():
    files = make()
    for name, blob in files.items():
        require((OUT/name).read_bytes() == blob, f'Frozen file changed: {name}')
    return files


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='publish new manifests once, never replace')
    args = parser.parse_args()
    os.umask(0o077)
    if args.write and not OUT.exists():
        files = make()
        tmp = Path(tempfile.mkdtemp(dir=OUT.parent, prefix='.aishell-encoder-'))
        try:
            for name, blob in files.items():
                (tmp/name).write_bytes(blob)
            tmp.rename(OUT)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
    print(verify()['summary.json'].decode())
