#!/usr/bin/env python3
"""Read saved real-M4 evidence independently; never loads an inference backend."""
import argparse
import array
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import wave


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024*1024), b''): h.update(part)
    return h.hexdigest()


def audit(directory):
    private = directory/'private'
    manifest = json.loads((private/'manifest.json').read_text())
    root = Path(__file__).resolve().parents[1]
    for relative, expected in manifest['native_signatures'].items():
        assert digest(root/relative) == expected, 'Native code/library changed'
    assert digest(root/'scripts/run_encoder_real_profile.py') == manifest['runner_sha256']
    selection = json.loads((private/'selection.json').read_text())
    assert len(selection['selected']) == 6
    for row in [dict(selection['warmup'], id='WARMUP')]+selection['selected']:
        wav_path = Path(row['path'])
        assert digest(wav_path) == row['sha256']
        with wave.open(str(wav_path)) as f:
            assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000,1,2)
            expected_pcm = array.array('f', (v/32768 for v in array.array('h', f.readframes(f.getnframes())))).tobytes()
        assert (private/(row['id']+'.pcm.f32')).read_bytes() == expected_pcm, 'PCM conversion differs'
    jobs = json.loads((private/'jobs.json').read_text())
    assert [(j['round'],j['mode']) for j in jobs] == [(1,'plain'),(1,'coarse'),(1,'transfer'),(2,'transfer'),(2,'coarse'),(2,'plain')]
    all_hashes = defaultdict(list); measured = warmups = 0
    coarse_rows = defaultdict(list); full = defaultdict(list); shape_counts = Counter()
    for job in jobs:
        tag = f"r{job['round']}-{job['mode']}"
        resources = json.loads((private/(tag+'-resources.json')).read_text())
        assert resources['status'] == 'finished' and resources['exit_code'] == 0
        assert resources['min_host_available_bytes'] >= 8*1024**3
        events = dict(line.split() for line in resources['memory_events'].splitlines())
        assert all(int(events[key]) == 0 for key in ('max','oom','oom_kill'))
        native = json.loads((Path(job['output'])/'native.json').read_text())
        assert native['status'] == 'completed' and len(native['cases']) == 7
        assert sum(bool(c['warmup']) for c in native['cases']) == 1
        for case in native['cases']:
            assert len(case['windows']) == 2
            assert sum(w['frames_effective'] for w in case['windows']) == case['n_samples']//160+1
            if not case['warmup']:
                full[job['mode']].append(sum(w['wall_ms'] for w in case['windows']))
            per_case = Counter()
            for w in case['windows']:
                assert w['frames_padded'] == math.ceil(w['frames_effective']/100)*100
                if case['warmup']:
                    warmups += 1
                    continue
                measured += 1
                output = Path(job['output'])/w['output_file']
                assert output.stat().st_size == 13*(w['frames_padded']//100)*2048*4
                a = array.array('f', output.read_bytes())
                assert all(math.isfinite(x) for x in a), 'Nonfinite saved embedding'
                all_hashes[(case['id'], w['window_index'])].append(digest(output))
                if job['mode']=='plain' and job['round']==1: shape_counts[w['frames_padded']]+=1
                if job['mode']=='coarse':
                    e = w['checkpoints']; times = [0]+[x['since_call_start_ms'] for x in e]+[w['wall_ms']]
                    assert all(x['tensor']['device'].startswith('Vulkan') for x in e)
                    assert all(a<=b for a,b in zip(times,times[1:]))
                    names = [x['name'] for x in e]+['final_readback_and_tail']
                    for name,a,b in zip(names,times,times[1:]): per_case[name] += b-a
            if job['mode']=='coarse' and not case['warmup']:
                for name,value in per_case.items(): coarse_rows[name].append(value)
    assert measured == 72 and warmups == 12
    assert all(len(values)==6 and len(set(values))==1 for values in all_hashes.values())
    assert shape_counts == {800:6,400:3,500:1,700:2}
    summary = json.loads((directory/'summary.json').read_text())
    for mode,values in full.items():
        assert len(values)==12
        assert math.isclose(statistics.mean(values),summary['encoder_ms_per_recording'][mode]['mean_ms'],abs_tol=1e-10)
    for name,values in coarse_rows.items():
        assert math.isclose(statistics.mean(values),summary['coarse_stages_ms_per_recording'][name]['mean_ms'],abs_tol=1e-10)
    assert math.isclose(sum(statistics.mean(v) for v in coarse_rows.values()), statistics.mean(full['coarse']), abs_tol=1e-9)
    return {'status':'passed_saved_evidence_audit','measured_windows':measured,'warmup_windows':warmups,
            'distinct_recordings':6,'rounds':2,'output_arrays_checked':measured,
            'pcm_source_bytes_checked':True,'output_finite_shapes_and_hashes_checked':True,
            'independent_stage_sums_checked':True,'source_and_resource_checks_passed':True,
            'quality_evaluated':False,'summary_sha256':digest(directory/'summary.json')}


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    result=audit(args.directory.resolve())
    target=args.directory/'verification.json'
    temporary=target.with_name(target.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(result,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,target)
    descriptor=os.open(target.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(descriptor)
    finally: os.close(descriptor)
    print(json.dumps(result))
