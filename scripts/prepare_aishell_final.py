"""Select and acquire the fixed AISHELL-1 thesis evaluation split. No model imports."""

import argparse
import hashlib
import json
import random
import threading
import time
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'results/datasets/aishell1-test-300'
TARGET = ROOT / 'results/datasets/aishell1-final-v1'
REV = '2724409d538167445e43ebf846990319f12a1cbf'
BASE = f'https://huggingface.co/datasets/shenyunhang/AISHELL-1/resolve/{REV}/'
CAT = '9a54d6da368f4c088d03efd666e7d30e6a96d98905982ec4d8bf6dd9a3f3559e'
OLD_SHA = 'd43c93e46628706b104f67a5d0ecc2f483536bd8a07f948fcc5a18ec2250328a'
TRANS = 'b5f33b9e0b47548e20a5ea4e504297f80df41d559133924c4e5b7b544c15b5c4'
EXCL = 'f63bfc0fc568d1800d305b074cdeaa09051ca09b8b59e3621a866f0afbfd02b4'
BINS = ['lt4', '4to6', '6to8', '8to10', 'ge10']
QUOTA = {1000: [308, 462, 182, 42, 6], 200: [62, 92, 36, 9, 1]}
SEED = 20261226
THREAD = threading.local()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixed(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f'hash mismatch: {path.name}')
    return data


def save(path, data):
    if path.exists():
        require(path.read_bytes() == data, f'refuse to replace {path}')
    else:
        with path.open('xb') as f:
            f.write(data)


def lines(data):
    return list(map(json.loads, data.splitlines()))


def exclusion(old=OLD):
    rows = lines(fixed(old / 'manifest.jsonl', OLD_SHA))
    return (
        json.dumps([[r['sample_id'], r['sha256'], r['pcm_sha256']] for r in rows]) + '\n'
    ).encode()


def choose(pool, n):
    """Integer cell counts close to within-speaker proportions, exact margins."""
    import numpy as np
    from scipy.optimize import milp, Bounds, LinearConstraint

    speakers = sorted(set(r['speaker_id'] for r in pool))
    require(len(speakers) == 20, 'speaker coverage')
    cells = [(s, b) for s in speakers for b in BINS]
    groups = {(s, b): [] for s, b in cells}
    for r in sorted(pool, key=lambda x: x['sample_id']):
        groups[r['speaker_id'], r['duration_bin']].append(r)
    size = np.array([len(groups[k]) for k in cells])
    per = n // 20
    ideal = per * size / np.repeat(size.reshape(20, 5).sum(axis=1), 5)
    # Minimize total absolute deviation with small deterministic tie breaks.
    margins = np.vstack([np.repeat(np.eye(20), 5, axis=1), np.tile(np.eye(5), 20)])
    totals = np.array([per] * 20 + QUOTA[n])
    eye = np.eye(len(cells))
    result = milp(
        np.r_[np.random.default_rng(SEED + n).random(100) * 1e-7, np.ones(100)],
        integrality=np.r_[np.ones(100), np.zeros(100)],
        bounds=Bounds(0, np.r_[size, np.full(100, np.inf)]),
        constraints=[
            LinearConstraint(np.c_[margins, np.zeros_like(margins)], totals, totals),
            LinearConstraint(np.block([[eye, -eye], [-eye, -eye]]), -np.inf, np.r_[ideal, -ideal]),
        ],
        options={'mip_rel_gap': 0.0},
    )
    require(result.success, 'allocation')
    picks = []
    for (s, b), k in zip(cells, np.rint(result.x[:100]).astype(int)):
        picks.extend(random.Random(f'{SEED}:{n}:{s}:{b}').sample(groups[s, b], int(k)))
    check_counts(picks, n)
    return sorted(picks, key=lambda x: x['sample_id'])


def check_counts(rows, n):
    require(len(rows) == len({r['sample_id'] for r in rows}) == n, 'ID count')
    sp = Counter(r['speaker_id'] for r in rows)
    require(len(sp) == 20 and set(sp.values()) == {n // 20}, 'speaker counts')
    require(Counter(r['duration_bin'] for r in rows) == dict(zip(BINS, QUOTA[n])), 'bin counts')


def select(cache):
    cat = lines(fixed(cache / 'candidates.jsonl', CAT))
    ids, files, _ = map(set, zip(*json.loads(fixed(cache / 'exclude.json', EXCL))))
    pool = [r for r in cat if r['sample_id'] not in ids and r['lfs']['oid'] not in files]
    require(len(cat) == 7176 and len(pool) == len({r['sample_id'] for r in pool}) == 6876, 'pool')
    require(
        Counter(r['duration_bin'] for r in pool) == dict(zip(BINS, [2117, 3173, 1254, 288, 44])),
        'pool bins',
    )
    main = choose(pool, 1000)
    load = choose(main, 200)
    for n, rows in [(1000, main), (200, load)]:
        data = ''.join(r['sample_id'] + '\n' for r in rows).encode()
        require(digest(data) == ID_HASH[n], 'selection changed, verify solver and seed')
        save(cache / f'ids{n}.txt', data)
        print(n, digest(data), flush=True)
    return main, load


def download(dest, path, expected):
    import requests

    if dest.exists():
        return fixed(dest, expected)
    if not hasattr(THREAD, 'session'):
        THREAD.session = requests.Session()
    for attempt in range(7):
        try:
            with THREAD.session.get(BASE + path, timeout=(12, 45)) as res:
                if res.status_code == 429:
                    time.sleep(min(120, int(res.headers.get('Retry-After', '30'))))
                    continue
                res.raise_for_status()
                data = res.content
            require(digest(data) == expected, 'source mismatch')
            temp = dest.with_suffix('.part')
            temp.write_bytes(data)
            temp.replace(dest)
            return data
        except (requests.RequestException, ValueError) as e:
            if attempt == 6:
                raise RuntimeError(f'fetch failed {dest.name}: {type(e).__name__}') from None
            time.sleep(2**attempt)
    raise RuntimeError('rate limited')


def acquire(cache, dest, workers):
    from concurrent.futures import as_completed

    rows, _ = select(cache)
    audio = dest / 'audio'
    audio.mkdir(parents=True, exist_ok=True)
    download(cache / 'transcript.txt', 'data_aishell/transcript/aishell_transcript_v0.8.txt', TRANS)

    def get(r):
        download(audio / (r['sample_id'] + '.wav'), r['path'], r['lfs']['oid'])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(get, r) for r in rows]
        for i, j in enumerate(as_completed(jobs), 1):
            j.result()
            if i % 50 == 0:
                print('verified', i, flush=True)


ID_HASH = {
    1000: '36f54c3202d5cbb3cbe705a87c711efd9fc102344d759ee3af1fbcf9a6b56417',
    200: '09a09f938875c8b14254209abc515da3669bc8918a4fb574d23e1b5d3899b7eb',
}


def metadata(cache, old):
    cache.mkdir(parents=True, exist_ok=True)
    save(cache / 'candidates.jsonl', fixed(old / 'provenance/candidates.jsonl', CAT))
    save(cache / 'exclude.json', exclusion(old))
    fixed(cache / 'exclude.json', EXCL)


def report(rows):
    durations = [r['duration_s'] for r in rows]
    return dict(
        recordings=len(rows),
        speakers=len({r['speaker_id'] for r in rows}),
        seconds=round(sum(durations), 7),
        shortest_s=min(durations),
        longest_s=max(durations),
        duration_bins=dict(Counter(r['duration_bin'] for r in rows)),
        windows_per_recording=dict(Counter(str(len(r['windows'])) for r in rows)),
        shapes=dict(Counter(str(w) for r in rows for w in r['windows'])),
    )


def verify(dest, old=OLD):
    """Validate the actual WAVs, both manifests and the excluded split, without inference."""
    dev = lines(fixed(old / 'manifest.jsonl', OLD_SHA))
    rows = lines((dest / 'manifest.jsonl').read_bytes())
    subset = lines((dest / 'load200.jsonl').read_bytes())
    by_id = {r['sample_id']: r for r in rows}
    for n, group in [(1000, rows), (200, subset)]:
        check_counts(group, n)
        ids = fixed(dest / f'ids{n}.txt', ID_HASH[n]).decode().splitlines()
        require([by_id[k] for k in ids] == group, 'manifest order or subset mismatch')
    for key in ['sample_id', 'sha256', 'pcm_sha256']:
        require(len({r[key] for r in dev + rows}) == 1300, 'duplicate ' + key)
    require(
        {f.name for f in (dest / 'audio').iterdir()} == {r['sample_id'] + '.wav' for r in rows},
        'unexpected audio inventory',
    )
    for r in rows:
        sid = r['sample_id']
        require(
            r['audio_filepath'] == f'audio/{sid}.wav' and r['speaker_id'] == sid[6:11], 'identity'
        )
        path = dest / r['audio_filepath']
        data = fixed(path, r['sha256'])
        require(len(data) == r['size_bytes'] and r['sha256'] == r['source_lfs_sha256'], 'source')
        with wave.open(str(path), 'rb') as wav:
            require(
                (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
                == (16000, 1, 2, 'NONE'),
                'WAV encoding',
            )
            n = wav.getnframes()
            pcm = wav.readframes(n)
        require(
            n == r['num_frames'] and len(pcm) == 2 * n and digest(pcm) == r['pcm_sha256'], 'PCM'
        )
        require(
            r['duration_s'] == n / 16000
            and r['duration_bin'] == BINS[sum(n >= 16000 * k for k in (4, 6, 8, 10))],
            'duration',
        )
        require(
            r['windows'] == windows(n)
            and r['reference_text_compact']
            and ''.join(r['reference_text'].split()) == r['reference_text_compact'],
            'text or shape',
        )
    return rows, subset


def windows(n):
    full, tail = divmod(1 + n // 160, 800)
    return [800] * full + ([100 * ((tail + 99) // 100)] if tail else [])


def materialize(cache, dest):
    cat = {r['sample_id']: r for r in lines(fixed(cache / 'candidates.jsonl', CAT))}
    picked = {}
    for n, h in ID_HASH.items():
        data = fixed(cache / f'ids{n}.txt', h)
        picked[n] = data.decode().splitlines()
        save(dest / f'ids{n}.txt', data)
    refs = {}
    wanted = set(picked[1000])
    for line in fixed(cache / 'transcript.txt', TRANS).decode('utf8').splitlines():
        fields = line.split(maxsplit=1)
        if fields and fields[0] in wanted:
            require(len(fields) == 2 and fields[0] not in refs, 'transcript coverage')
            refs[fields[0]] = fields[1].strip()
    require(set(refs) == wanted, 'missing references')
    encoded = {}
    for sid in picked[1000]:
        src = cat[sid]
        path = dest / 'audio' / f'{sid}.wav'
        sha = src['lfs']['oid']
        fixed(path, sha)
        with wave.open(str(path), 'rb') as wav:
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
        row = dict(
            sample_id=sid,
            speaker_id=src['speaker_id'],
            audio_filepath=f'audio/{sid}.wav',
            reference_text=refs[sid],
            reference_text_compact=''.join(refs[sid].split()),
            duration_s=frames / 16000,
            duration_bin=src['duration_bin'],
            num_frames=frames,
            sample_rate_hz=16000,
            channels=1,
            sample_width_bytes=2,
            size_bytes=src['size'],
            sha256=sha,
            pcm_sha256=digest(pcm),
            source_lfs_sha256=sha,
            source_url=BASE + src['path'],
            windows=windows(frames),
        )
        encoded[sid] = (json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n').encode()
    for name, n in [('manifest.jsonl', 1000), ('load200.jsonl', 200)]:
        save(dest / name, b''.join(encoded[k] for k in picked[n]))


def summary(dest, old):
    rows, subset = verify(dest, old)
    result = dict(
        source_revision=REV,
        seed=SEED,
        catalog_sha256=CAT,
        transcript_sha256=TRANS,
        excluded_manifest_sha256=OLD_SHA,
        eligible=6876,
        main=report(rows),
        load=report(subset),
        files={
            k: digest((dest / k).read_bytes())
            for k in ['manifest.jsonl', 'load200.jsonl', 'ids1000.txt', 'ids200.txt']
        },
    )
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    save(dest / 'summary.json', text.encode())
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['metadata', 'acquire', 'finalize', 'verify'])
    parser.add_argument('--cache', type=Path, default=ROOT / 'results/aishell-final-acquisition')
    parser.add_argument('--dest', type=Path, default=TARGET)
    parser.add_argument('--old', type=Path, default=OLD)
    parser.add_argument('--workers', type=int, default=6, choices=range(1, 13))
    args = parser.parse_args()
    if args.action == 'metadata':
        metadata(args.cache, args.old)
    elif args.action == 'acquire':
        acquire(args.cache, args.dest, args.workers)
    elif args.action == 'finalize':
        materialize(args.cache, args.dest)
    else:
        summary(args.dest, args.old)
