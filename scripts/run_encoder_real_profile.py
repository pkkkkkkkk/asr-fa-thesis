#!/usr/bin/env python3
"""Detached, bounded real-recording GPU audio-tower profiling; no text model."""
import argparse
import array
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback
import uuid
import wave

from project_config import ROOT, load_config, asset

BASE = ROOT / 'results/encoder-real-profile'
SOURCE = ROOT / 'scripts/encoder_real_profile'
BUILD = BASE / 'build'
BINARY = BUILD / 'asr-encoder-real-profile'
LIBS = ROOT / 'engines/llama.cpp/build/bin'
POLICY = ROOT / 'configs/encoder-real-profile-policy.json'
PRIOR_SELECTION = ROOT / 'results/m4-real/prepare-20261204T134345Z-fa1540e0/private/selection.json'
LOCK = ROOT / 'results/encoder-reference/job.lock'
CHECKPOINTS = ['inp_chunks', 'after_conv_blocks', 'after_conv_out', 'after_transformer', 'projected']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def durable(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def available():
    return int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                    if s.startswith('MemAvailable:'))) * 1024


def model_processes():
    found = []
    for d in Path('/proc').glob('[0-9]*'):
        try:
            if (d/'stat').read_text().split()[2] == 'Z': continue
            name = (d/'comm').read_text().strip()
            cmd = (d/'cmdline').read_bytes()
            if name in ('llama-server', 'qwen3-asr-cli') or name.startswith('asr-encoder-') or b'/asr-fa-server/pipeline_server.py' in cmd:
                found.append({'pid': int(d.name), 'name': name})
        except (OSError, ProcessLookupError): pass
    return found


def native_signatures():
    paths = [SOURCE/'profile.cpp', SOURCE/'CMakeLists.txt']
    paths += [ROOT/'engines/llama.cpp'/p for p in (
        'tools/mtmd/clip.h', 'tools/mtmd/mtmd-audio.h', 'tools/mtmd/mtmd-audio.cpp',
        'tools/mtmd/models/qwen3a.cpp', 'ggml/include/ggml-backend.h')]
    paths += [LIBS/p for p in ('libmtmd.so', 'libggml.so', 'libggml-base.so', 'libggml-cpu.so', 'libggml-vulkan.so')]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def gpu_memory():
    rows = []
    for p in Path('/sys/class/drm').glob('card[0-9]*/device'):
        try:
            if (p/'vendor').read_text().strip() != '0x1002': continue
            rows.append({k: int((p/k).read_text()) for k in ('mem_info_vram_used', 'mem_info_gtt_used')})
        except (OSError, ValueError): pass
    return sum(sum(r.values()) for r in rows) if rows else None


def cgroup():
    rel = next(s.split(':', 2)[2] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    p = Path('/sys/fs/cgroup') / rel.lstrip('/')
    assert int((p/'memory.max').read_text()) == 4 * 1024**3
    assert (p/'memory.swap.max').read_text().strip() == '0'
    quota, period = map(int, (p/'cpu.max').read_text().split())
    assert quota <= 2 * period
    return p


def guarded(command, directory, tag, timeout_s):
    if available() < 10 * 1024**3: raise RuntimeError('Insufficient host startup reserve')
    group = cgroup(); start = time.monotonic(); child = None
    initial_gpu = gpu_memory()
    report = {'status': 'running', 'command': list(map(str, command)), 'min_host_available_bytes': available(),
              'peak_cgroup_bytes': 0, 'peak_child_rss_bytes': 0, 'peak_gpu_used_bytes': initial_gpu,
              'gpu_initial_used_bytes': initial_gpu, 'samples': 0}
    log_path = directory/'private'/(tag+'.log')
    try:
        with log_path.open('wb') as log, (directory/'private'/(tag+'-trace.jsonl')).open('w') as trace:
            child = subprocess.Popen(list(map(str, command)), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                current = int((group/'memory.current').read_text())
                avail = available(); gpu = gpu_memory()
                rss = 0
                try:
                    rss = 1024 * int(next(s.split()[1] for s in Path(f'/proc/{child.pid}/status').read_text().splitlines() if s.startswith('VmRSS:')))
                except (OSError, StopIteration): pass
                report.update(elapsed_s=time.monotonic()-start, samples=report['samples']+1,
                              min_host_available_bytes=min(report['min_host_available_bytes'], avail),
                              peak_cgroup_bytes=max(report['peak_cgroup_bytes'], current),
                              peak_child_rss_bytes=max(report['peak_child_rss_bytes'], rss),
                              memory_events=(group/'memory.events').read_text())
                if gpu is not None: report['peak_gpu_used_bytes'] = max(report['peak_gpu_used_bytes'] or 0, gpu)
                trace.write(json.dumps({'elapsed_s': report['elapsed_s'], 'host_available_bytes': avail,
                                        'cgroup_bytes': current, 'child_rss_bytes': rss, 'gpu_used_bytes': gpu})+'\n')
                trace.flush(); os.fsync(trace.fileno()); log.flush(); os.fsync(log.fileno())
                durable(directory/'private'/(tag+'-resources.json'), report)
                if child.poll() is not None: break
                if avail < 8 * 1024**3: raise RuntimeError('Host reserve below 8 GiB')
                if current > 3.5 * 1024**3 or rss > 3 * 1024**3: raise RuntimeError('Native memory reserve reached')
                if gpu is not None and initial_gpu is not None and gpu-initial_gpu > 3 * 1024**3:
                    raise RuntimeError('GPU allocation growth reserve reached')
                if report['elapsed_s'] > timeout_s: raise TimeoutError('Native job deadline reached')
                time.sleep(.25)
            report.update(exit_code=child.returncode, status='finished')
            assert child.returncode == 0, 'Native command failed; inspect private log'
            events = dict(line.split() for line in report['memory_events'].splitlines())
            assert all(int(events[k]) == 0 for k in ('max', 'oom', 'oom_kill')), 'Resource limit event'
            return report
    except BaseException:
        report['status'] = 'failed'
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                report['manual_attention_required'] = True
                durable(directory/'private'/(tag+'-resources.json'), report)
                raise RuntimeError('Exact experiment process group did not exit; no SIGKILL issued')
        report['elapsed_s'] = time.monotonic()-start
        report['kernel_memory_peak_bytes'] = int((group/'memory.peak').read_text())
        durable(directory/'private'/(tag+'-resources.json'), report)


def recordings(directory):
    prior = json.loads(PRIOR_SELECTION.read_text())
    assert len(prior['selected']) == 6
    selected = [dict(prior['warmup'], id='WARMUP', warmup=True)] + [dict(row, warmup=False) for row in prior['selected']]
    cases = []
    assert sys.byteorder == 'little'
    for row in selected:
        path = Path(row['path']); assert sha(path) == row['sha256'], 'Recording changed'
        with wave.open(str(path)) as wav:
            assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) == (16000, 1, 2, 'NONE')
            n = wav.getnframes(); assert 400 <= n <= 16 * 16000
            values = array.array('h', wav.readframes(n)); assert len(values) == n
        pcm = array.array('f', (v/32768.0 for v in values))
        target = directory/'private'/(row['id']+'.pcm.f32')
        with target.open('wb') as f: pcm.tofile(f); f.flush(); os.fsync(f.fileno())
        cases.append({'id': row['id'], 'warmup': row['warmup'], 'pcm': str(target), 'n_samples': n})
    durable(directory/'private/selection.json', prior)
    return cases


def stats(values, allow_signed=False):
    assert values and all(math.isfinite(v) and (allow_signed or v >= 0) for v in values)
    return {'n': len(values), 'mean_ms': statistics.mean(values), 'median_ms': statistics.median(values),
            'min_ms': min(values), 'max_ms': max(values)}


def analyze(directory, jobs):
    calls = defaultdict(list); stages = defaultdict(list); preprocessing = defaultdict(list)
    by_frames = defaultdict(lambda: defaultdict(list)); transfers = {}; hashes = defaultdict(set)
    conv_by_case = {}; upload_by_case = {}; blocks_by_case = {}; shapes = Counter(); resources = []
    for job in jobs:
        native = json.loads((Path(job['output'])/'native.json').read_text()); mode = job['mode']; round_id = job['round']
        assert native['status'] == 'completed'
        resources.append(job['resources'])
        for case in native['cases']:
            if case['warmup']: continue
            calls[mode].append(sum(w['wall_ms'] for w in case['windows']))
            preprocessing[mode].append(case['preprocess_ms'])
            totals = defaultdict(float); uploads = 0
            blocks_by_case[(round_id, case['id'])] = sum(w['frames_padded']//100 for w in case['windows'])
            for w in case['windows']:
                hashes[(case['id'], w['window_index'])].add(sha(Path(job['output'])/w['output_file']))
                if mode == 'plain' and round_id == 1: shapes[str(w['frames_padded'])] += 1
                if mode == 'coarse':
                    assert [e['name'] for e in w['checkpoints']] == CHECKPOINTS
                    previous = 0
                    for e in w['checkpoints']:
                        assert e['tensor']['device'].startswith('Vulkan'), 'Checkpoint not on GPU'
                        delta = e['since_call_start_ms']-previous; assert delta >= 0
                        totals[e['name']] += delta
                        by_frames[str(w['frames_padded'])][e['name']].append(delta)
                        previous = e['since_call_start_ms']
                    tail = w['wall_ms']-previous; assert tail >= 0
                    totals['final_readback_and_tail'] += tail
                    assert abs(sum(e['since_call_start_ms']-(w['checkpoints'][i-1]['since_call_start_ms'] if i else 0)
                                   for i,e in enumerate(w['checkpoints']))+tail-w['wall_ms']) < 1e-6
                if mode == 'transfer':
                    for t in w['transfers']:
                        key = str(w['frames_padded'])+':'+t['name']
                        item = transfers.setdefault(key, {'frames': w['frames_padded'], 'name': t['name'],
                                                         'bytes': t['bytes'], 'get': [], 'set': []})
                        assert item['bytes'] == t['bytes']
                        item['get'] += t['get_ms']; item['set'] += t['set_ms']
                        if t['name'] == 'after_conv_blocks': uploads += statistics.median(t['set_ms'])
            for key,value in totals.items(): stages[key].append(value)
            if mode == 'coarse': conv_by_case[(round_id,case['id'])] = totals['after_conv_blocks']
            if mode == 'transfer': upload_by_case[(round_id,case['id'])] = uploads
    assert len(jobs) == 6 and len(hashes) == 12
    assert all(len(s) == 1 for s in hashes.values()), 'GPU instrumentation or repeat output bytes changed'
    assert all(len(calls[m]) == 12 for m in ('plain','coarse','transfer'))
    budgets = [(value-upload_by_case[k])/blocks_by_case[k] for k,value in conv_by_case.items()]
    summary = {'status': 'completed_measurement_and_screening', 'samples': 6, 'rounds': 2,
        'measured_recording_calls': 36, 'measured_window_calls': 72, 'warmup_recording_calls': 6,
        'window_shapes_per_round': dict(shapes), 'scope': 'standalone GPU audio tower; CPU quota 200%; no text model/FA/NPU',
        'quality_evaluated': False, 'cpu_gpu_transcription_comparison': False,
        'verification': {'all_gpu_mode_and_repeat_outputs_bitwise_equal': True, 'finite_shapes_checked': True,
                         'native_frame_coverage_checked': True, 'coarse_stage_closure_checked': True},
        'encoder_ms_per_recording': {k: stats(v) for k,v in calls.items()},
        'preprocessing_ms_per_recording': {k: stats(v) for k,v in preprocessing.items()},
        'coarse_stages_ms_per_recording': {k: stats(v) for k,v in stages.items()},
        'coarse_stages_ms_by_window_frames': {f: {k: stats(v) for k,v in rows.items()} for f,rows in by_frames.items()},
        'transfers': {k: {**{x:y for x,y in v.items() if x not in ('get','set')},
                         'get': stats(v['get']), 'set': stats(v['set'])} for k,v in transfers.items()},
        'min_host_available_gib': min(r['min_host_available_bytes'] for r in resources)/1024**3,
        'max_sampled_cgroup_mib': max(r['peak_cgroup_bytes'] for r in resources)/1024**2,
        'optimistic_single_100frame_call_budget_ms': stats(budgets, allow_signed=True),
        'budget_limitation': 'arithmetic using synchronized convolution wall minus ready Vulkan buffer set; excludes packing, conversion, dispatch and new graph interface; not NPU timing or proven speedup',
        'conditional_candidate': 'C1: one 100-frame three-Conv plus Erf GELU frontend, excluding conv_out',
        'deployable_npu_candidates': 0,
        'timing_limitation': 'coarse checkpoints force synchronization and include CPU submission/wait; transfer probes measure ready Vulkan get/set, not real NPU handoff'}
    durable(directory/'summary.json', summary)
    return summary


def worker(phase, directory, smoke_directory):
    policy = json.loads(POLICY.read_text()); result = {'status': 'running', 'phase': phase}
    durable(directory/'result.json', result)
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not model_processes(), 'Another model or production process is active'
            cgroup(); config = load_config()
            signatures = native_signatures()
            durable(directory/'private/manifest.json', {'native_signatures': signatures,
                'runner_sha256': sha(__file__), 'policy': policy,
                'commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()})
            if phase == 'build':
                guarded(['cmake','-S',SOURCE,'-B',BUILD,'-DCMAKE_BUILD_TYPE=Release'],directory,'configure',60)
                guarded(['cmake','--build',BUILD,'--parallel','1'],directory,'compile',120)
                durable(BUILD/'build-info.json', {'native_signatures': signatures, 'binary_sha256': sha(BINARY)})
            else:
                build = json.loads((BUILD/'build-info.json').read_text())
                assert build['native_signatures'] == signatures and build['binary_sha256'] == sha(BINARY), 'Native provenance changed'
                if phase == 'measure':
                    assert smoke_directory and smoke_directory.resolve().is_relative_to(BASE)
                    assert json.loads((smoke_directory/'result.json').read_text())['status'] == 'completed'
                model = asset(config,'asr_mmproj')
                assert sha(model) == 'c2e26cd81b3801b2538d69a0e9efe652e4f889ceb399fb1297a9ba9856432671', 'SFT weights changed'
                cases = recordings(directory); jobs = []
                rounds = [(1,['plain'])] if phase == 'smoke' else [(1,policy['modes']), (2,list(reversed(policy['modes'])))]
                for round_id,modes in rounds:
                    for mode in modes:
                        assert not model_processes(), 'Previous model process remains'
                        selected = cases[:2] if phase == 'smoke' else cases[:1]+(cases[1:] if round_id == 1 else list(reversed(cases[1:])))
                        tag = f'r{round_id}-{mode}'; output = directory/'private'/tag
                        request = {'model': str(model), 'mode': mode, 'threads': policy['threads'], 'cases': selected, 'output': str(output)}
                        request_path = directory/'private'/(tag+'-request.json'); durable(request_path,request)
                        res = guarded([BINARY,request_path],directory,tag,policy['native_timeout_s'])
                        assert json.loads((output/'native.json').read_text())['status'] == 'completed'
                        jobs.append({'round': round_id, 'mode': mode, 'output': str(output), 'resources': res})
                        durable(directory/'private/jobs.json',jobs)
                if phase == 'measure': analyze(directory,jobs)
            assert not model_processes(), 'Experiment process remains'
            result['status'] = 'completed'
    except BaseException as e:
        traceback.print_exc()
        result.update(status='failed', error_type=type(e).__name__, error='See server-private controller and native logs')
    finally:
        durable(directory/'result.json',result)
    return 0 if result['status'] == 'completed' else 1


def launch(phase, smoke_directory):
    assert available() >= 10 * 1024**3 and not model_processes(), 'Need clean host and >=10 GiB available'
    if phase == 'measure':
        assert smoke_directory and json.loads((smoke_directory/'result.json').read_text())['status'] == 'completed'
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    directory = BASE/(phase+'-'+tag); (directory/'private').mkdir(parents=True,mode=0o700)
    unit = 'asr-encoder-real-'+uuid.uuid4().hex[:8]
    command = ['systemd-run','--user','--no-block','--quiet','--collect','--unit',unit,
        '-p','MemoryMax=4G','-p','MemorySwapMax=0','-p','CPUQuota=200%','-p','RuntimeMaxSec=300',
        '-p','KillMode=control-group','-p','SendSIGKILL=no','-p','TimeoutStopSec=15','-p','LimitCORE=0',
        '-p','WorkingDirectory='+str(ROOT),'-p','UMask=0077',
        '-p','StandardOutput=append:'+str(directory/'private/controller.log'),
        '-p','StandardError=append:'+str(directory/'private/controller.log')]
    environment = {'LD_LIBRARY_PATH': str(LIBS),'GGML_BACKEND_DL_PATH': str(LIBS),'GGML_VK_VISIBLE_DEVICES': '0',
                   'PYTHONDONTWRITEBYTECODE': '1','OMP_NUM_THREADS': '2','OPENBLAS_NUM_THREADS': '2','MKL_NUM_THREADS': '2',
                   'LD_PRELOAD': ''}
    for k,v in environment.items(): command += ['--setenv', k+'='+v]
    command += ['/usr/bin/python3','-B',str(Path(__file__).resolve()),'_worker','--phase',phase,'--directory',str(directory)]
    if smoke_directory: command += ['--smoke-directory',str(smoke_directory.resolve())]
    durable(directory/'launch.json', {'status': 'launching','unit': unit,'phase': phase,'policy_sha256': sha(POLICY)})
    subprocess.run(command,check=True)
    print(json.dumps({'status':'launched','directory':str(directory),'unit':unit}))


if __name__ == '__main__':
    os.umask(0o077)
    def interrupted(signum,frame): raise InterruptedError('Experiment received signal '+str(signum))
    for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(s,interrupted)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('build','smoke','measure','_worker'))
    parser.add_argument('--phase',choices=('build','smoke','measure'))
    parser.add_argument('--directory',type=Path)
    parser.add_argument('--smoke-directory',type=Path)
    args=parser.parse_args()
    if args.action == '_worker':
        assert args.directory and args.directory.resolve().is_relative_to(BASE) and args.phase
        sys.exit(worker(args.phase,args.directory,args.smoke_directory))
    launch(args.action,args.smoke_directory)
