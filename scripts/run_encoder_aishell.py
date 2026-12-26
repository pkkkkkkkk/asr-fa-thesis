"""AISHELL Encoder retest. The default path reads metadata only. No build or service control."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import resource
import shutil
import statistics
import subprocess
import sys
import time
import uuid
import wave
from array import array
from collections import defaultdict

from encoder_aishell_assets import BINARY, FOUR, GPU, LIBS, M2, MEL, MODELS, RESULTS, inventory, package
from prepare_encoder_aishell import OUT, ROOT, digest, require, verify
from project_config import asset, load_config
from run_encoder_real_profile import CHECKPOINTS, LOCK, available, durable, model_processes, sha
from run_encoder_c1 import guarded
from encoder_aishell_worker import read

BASE = RESULTS/'encoder-aishell'
WORKER = ROOT/'scripts/encoder_aishell_worker.py'
# lite-shm is the independent runtime ablation on exactly the lite model.
VARIANTS = {**MODELS, 'lite-shm': MODELS['lite']}
PIPE = {'initial','front-a','front-b','fusion','wide','o3','split','lite'}
GIB = 1024**3


def data(name):
    return [json.loads(line) for line in (OUT/(name+'.jsonl')).read_text().splitlines()]


def launch(d, cmd, timeout=360, rss=6):
    require(available() >= 12*GIB and shutil.disk_usage(d).free >= 4*GIB, 'Insufficient RAM/disk')
    result = guarded(cmd, d, dict(memory_enforcement='sampled process tree',
                                host_reserve_gib=8, rss_stop_gib=rss, child_timeout_s=timeout))
    require(result['exit_code']==0, f'Child failed. Inspect {d}/child.log')


def child(d, action, plan):
    d.mkdir()
    durable(d/'request.json', plan)
    runtime = asset(load_config(),'npu_runtime_root')
    cmd = [runtime/'venv/bin/python','-B',WORKER,action,d]
    if action == 'npu' or (action == 'component' and not plan['cpu']):
        cmd = ['/bin/bash','-c','set -e; source "$1" >/dev/null; shift; exec "$@"','_',
               ROOT/'npu/activate_npu.sh',runtime/'ryzen-1.9.0-venv/bin/python','-B',WORKER,action,d]
    launch(d,cmd,timeout=900, rss=8)


def native(d, binary, cases, **extra):
    d.mkdir()
    request = dict(model=str(asset(load_config(),'asr_mmproj')),cases=cases,output=str(d/'out'),**extra)
    durable(d/'input.json',request)
    launch(d,[binary,d/'input.json'])
    return read(d/'out/native.json')


def pcm(d,rows):
    dest = d/'pcm'
    dest.mkdir()
    result = []
    require(sys.byteorder=='little' and array('f').itemsize==4, 'Unsupported PCM layout')
    for r in rows:
        with wave.open(str(ROOT/r['wav'])) as w:
            raw = w.readframes(r['n_samples'])
        require(digest(raw)==r['pcm_sha256'], 'Source PCM changed')
        p = dest/(r['id']+'.f32')
        p.write_bytes(array('f',(s/32768 for s in array('h',raw))).tobytes())
        result.append(dict(id=r['id'],pcm=str(p),n_samples=r['n_samples'],warmup=r['id'].startswith('W'),
                           expected_windows=len(r['frames']),frames=r['frames']))
    return result


def check_windows(r, result):
    require((r['id'],r['n_samples'])==(result['id'],result['n_samples']), 'Recording mismatch')
    require([w['frames_padded'] for w in result['windows']]==r['frames'], 'Window mismatch')
    remain = r['n_samples']//160+1
    for i,w in enumerate(result['windows']):
        require(w['window_index']==i and w['frames_effective']==min(remain,800) and
                w['output_shape']==[13*(w['frames_padded']//100),2048], 'Effective frame mismatch')
        remain -= w['frames_effective']
    require(remain==0,'Incomplete audio')


def batches(rows, size=5):
    return [rows[i:i+size] for i in range(0,len(rows),size)]


def profile(d):
    rows = pcm(d,data('core40')+data('warmup8')[:4])
    warm = {r['frames'][0]:r for r in rows if r['warmup']}
    hashes, times = {},defaultdict(list)
    for i in range(2):
        modes = ['plain','coarse','transfer']
        for mode in (modes if not i else reversed(modes)):
            for f in FOUR:
                group = [r for r in rows if not r['warmup'] and r['frames']==[f]]
                for j,batch in enumerate(batches(group if not i else group[::-1])):
                    selected = [warm[f],*batch]
                    folder = d/f'{mode}-{i}-{f}-{j}'
                    res = native(folder,BINARY,selected,mode=mode,threads=8)
                    require(res['status']=='completed' and len(res['cases'])==len(selected), 'Incomplete M4')
                    for r,c in zip(selected,res['cases']):
                        check_windows(r,c)
                        require(r['warmup']==c['warmup'],'Wrong warmup flag')
                        if r['warmup']:
                            continue
                        w = c['windows'][0]
                        if mode=='coarse':
                            require([e['name'] for e in w['checkpoints']]==CHECKPOINTS,'Checkpoint order')
                            require(all(e['tensor']['device'].startswith('Vulkan') for e in w['checkpoints']),
                                    'Unexpected operator placement')
                        if mode=='transfer':
                            require(w['transfers'],'Missing transfer measurements')
                            for t in w['transfers']:
                                for key in ('get_ms','set_ms'):
                                    times[f"{mode}-{f}-{t['name']}-{key}"].extend(t[key])
                        h = sha(folder/'out'/w['output_file'])
                        require(hashes.setdefault(r['id'],h)==h,'M4 output drift')
                        times[f'{mode}-{f}'].append(w['wall_ms'])
                        times[f'preprocess-{mode}-{f}'].append(c['preprocess_ms'])
                        prev = 0
                        for e in w['checkpoints']:
                            ms = e['since_call_start_ms']
                            times[f"{mode}-{f}-{e['name']}"].append(ms-prev)
                            prev = ms
                        if w['checkpoints']:
                            times[f'{mode}-{f}-tail'].append(w['wall_ms']-prev)
    require(len(hashes)==40 and all(len(times[f'{m}-{f}'])==20 for m in modes for f in FOUR),'M4 coverage')
    return dict(formal_calls=240, mean_ms={k:statistics.mean(v) for k,v in times.items()}, gpu_hashes=hashes)


def reference(d):
    require(MEL.is_file(), 'Build isolated Mel exporter before reference')
    rows = pcm(d,data('extended60')+data('join1')+data('warmup8'))
    passes = [native(d/name,MEL,rows) for name in ('mel','repeat')]
    for p in passes:
        require(p['status']=='completed_native_mel_export' and len(p['cases'])==len(rows),'Mel coverage')
    require(passes[0]['cases']==passes[1]['cases'],'Native window drift')
    cases = []
    for r,c in zip(rows,passes[0]['cases']):
        check_windows(r,c)
        windows = []
        for w in c['windows']:
            path = d/'mel/out'/w['mel_file']
            h = sha(path)
            require(h==sha(d/'repeat/out'/w['mel_file']),'Mel bytes drift')
            windows.append(dict(frames=w['frames_padded'],effective=w['frames_effective'],mel=str(path),sha256=h))
        cases.append(dict(id=r['id'], windows=windows))
    child(d/'cpu','cpu',dict(cases=cases))
    for r in cases:
        r['cpu'] = str(d/'cpu'/(r['id']+'.f32'))
        r['cpu_sha256'] = sha(r['cpu'])
    return dict(cases=cases)


def source(path, kind):
    require(path is not None,'Specify --source run directory')
    p = path.resolve(strict=True)
    require(p.parent==BASE and not path.is_symlink(),'Not an AISHELL retest directory')
    info = read(p/'complete.json')
    require(info['action']==kind and info['manifest']==sha(OUT/'extended60.jsonl'),'Source mismatch')
    require(info['mmproj']==sha(asset(load_config(),'asr_mmproj')),'Model mismatch')
    return info


def gpu_round(d,rows):
    result = native(d,GPU,rows,capture_windows=True)
    require(result['status']=='completed' and len(result['calls'])==len(rows),'Missing GPU rows')
    out = {}
    for row,c in zip(rows,result['calls']):
        require(c['id']==row['id'],'GPU order')
        out[row['id']] = (str(d/'out'/c['output_file']), c['timing']['total_ms'])
    return out


def aggregate(records):
    groups = defaultdict(list)
    for r in records:
        if r['id'].startswith('W'):
            continue
        cohort = 'core40' if r['shape'] in ('400','500','700','800') else 'extra20'
        for group in ('all',cohort,r['shape']):
            groups[group].append(r)
    summary = {}
    for label,rows in groups.items():
        means = {k:statistics.mean(r[k] for r in rows) for k in ('gpu_ms','npu_ms','session_ms')}
        summary[label] = dict(**means, speedup=means['gpu_ms']/means['npu_ms'],pairs=len(rows),
                              npu_faster=sum(r['npu_ms']<r['gpu_ms'] for r in rows),
                              recordings=len({r['id'] for r in rows}),
                              **{k+'_l2':statistics.mean(r[k]['relative_l2'] for r in rows)
                                 for k in ('npu_cpu','npu_gpu','gpu_cpu')})
    return summary


def pair(d,args):
    stage = args.variant
    models = {}
    for f,folder in VARIANTS[stage].items():
        m = package(folder,full=True)
        require(not m['missing'], 'Broken context reference')
        models[f] = dict(m,model=str(folder/'encoder.onnx'))
    ref = source(args.source,'reference')['cases']
    index = {c['id']:c for c in ref}
    expected = data('extended60' if len(models)==8 else 'core40')
    cases = [index[r['id']] for r in expected]
    checks = [index[r['id']] for r in data('warmup8') if set(r['frames'])<=set(models)]
    if len(models)!=8:
        checks += [index[data('join1')[0]['id']]]
    for r in expected:
        require([w['frames'] for w in index[r['id']]['windows']]==r['frames'],'Stale plan')
    for r in cases+checks:
        require(sha(r['cpu'])==r['cpu_sha256'] and
                all(sha(w['mel'])==w['sha256'] for w in r['windows']), 'Changed CPU/Mel')
    diagnostic = args.action=='diagnostic'
    hashes,outputs,records = {},{},[]
    for i in range(1 if diagnostic else args.rounds):
        # Warm representatives are disjoint from all reported recordings.
        rows = checks + (cases if (i==0 or (args.rounds==4 and i==3)) else cases[::-1])
        nd,gd = d/f'npu-{i}',d/f'gpu-{i}'
        if not i%2:
            gpu = gpu_round(gd,rows)
        child(nd,'npu',dict(cases=rows,models=models,shm=stage not in PIPE,diagnostic=diagnostic))
        if i%2:
            gpu = gpu_round(gd,rows)
        timings = read(nd/'timing.json')['calls']
        require([t['id'] for t in timings]==[r['id'] for r in rows], 'NPU order')
        comparison = []
        for r in rows:
            cid = r['id']
            item = dict(r,gpu=gpu[cid][0],npu=str(nd/(cid+'.f32')))
            for key in ('gpu','npu'):
                h = sha(item[key])
                require(hashes.setdefault((cid,key),h)==h,'Repeated output changed')
            outputs[cid] = dict(path=item['npu'],sha256=hashes[cid,'npu'],
                                gpu=item['gpu'],gpu_sha256=hashes[cid,'gpu'])
            comparison.append(item)
        child(d/f'compare-{i}','compare',dict(cases=comparison))
        metrics = read(d/f'compare-{i}/metrics.json')
        require([m['id'] for m in metrics]==[r['id'] for r in rows], 'Comparison coverage')
        for r,t,m in zip(rows,timings,metrics):
            shape = '+'.join(str(w['frames']) for w in r['windows'])
            records.append(dict(m,round=i,shape=shape,gpu_ms=gpu[r['id']][1],
                                npu_ms=t['total_ms'],session_ms=t['session_ms']))
    durable(d/'records.json',records)
    return dict(variant=stage,models=models,outputs=outputs,summary=None if diagnostic else aggregate(records))


def core_outputs(args,variant):
    pair_result = source(args.source,'pair')
    require(pair_result['variant']==variant, f'Requires {variant} pair')
    ref = source(Path(pair_result['source']),'reference')
    index = {r['id']:r for r in ref['cases']}
    rows = []
    for r in data('core40'):
        c = index[r['id']]
        y = pair_result['outputs'][r['id']]
        w, = c['windows']
        f = w['frames']
        require([f]==r['frames'] and sha(w['mel'])==w['sha256'], 'Core window mismatch')
        references = dict(cpu=dict(path=c['cpu'],sha256=c['cpu_sha256']),
                          gpu=dict(path=y['gpu'],sha256=y['gpu_sha256']),
                          baseline=dict(path=y['path'],sha256=y['sha256']))
        require(all(sha(t['path'])==t['sha256'] for t in references.values()), 'Changed reference')
        window = dict(w,key=c['id'],shape=[13*(f//100),2048],mel_sha256=w['sha256'],
                      references=references,expected=y['path'],expected_sha256=y['sha256'],
                      cpu=c['cpu'],cpu_sha256=c['cpu_sha256'])
        rows.append(dict(id=c['id'],cohort='real',windows=[window]))
    return rows


def latency(d,args):
    from run_encoder_latency import BASE as latency_base, event_manifest
    rows = core_outputs(args,'initial')
    target = latency_base/('aishell-'+d.name)
    private = target/'private'
    private.mkdir(parents=True)
    shutil.copyfile(ROOT/'scripts/run_encoder_latency.py',target/'runner.py')
    plans = {g:event_manifest(d.name,rows,g) for g in ('main','diagnostic')}
    durable(private/'plan.json',dict(cases=rows,groups=plans))
    runtime = asset(load_config(),'npu_runtime_root')
    for g,plan in plans.items():
        folder = private/g
        folder.mkdir()
        cmd = ['env','PYTHONPATH='+str(ROOT/'scripts'),'/bin/bash','-c',
               'set -e; source "$1" >/dev/null; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',
               runtime/'ryzen-1.9.0-venv/bin/python','-B',target/'runner.py','group',target,'--group',g]
        launch(folder,cmd,timeout=900,rss=8)
        events = read(folder/'events.json')
        require(events['status']=='completed' and len(events['requests'])==len(plan['requests']),
                'Incomplete probe')
    return dict(events_dir=str(private),requests={g:len(p['requests']) for g,p in plans.items()})


def screen(d,args):
    rows = core_outputs(args,'balanced')
    coeffs = RESULTS/'encoder-precision'
    files = {}
    for rel in ('20261213T122018Z-182d61','20261213T122825Z-684ca7','20261213T122925Z-7ae0eb'):
        for path in sorted((coeffs/rel).glob('*.npz')):
            require(path.name not in files, 'Duplicate calibration')
            files[path.name] = sha(path)
            shutil.copyfile(path,d/path.name)
    durable(d/'coefficients.json',files)

    def job(cid,variants,cpu=False):
        child(d/(('cpu-' if cpu else 'npu-')+cid),'component',
              dict(cpu=cpu,cid=cid,cases=rows,variants=variants))

    for size in (4,3,1):
        job(f'convonly_u{size}',['base'])
        job(f'convonly_u{size}',['fpconv'],True)
    inputs = ['base','fpconv','gain','white','smooth','mix','white-offset','smooth-offset','mix-offset',
              'global','pixel','pooled','blend']
    finals = inputs + ['midpoint','local-affine','local-offset','chain-affine','chain-offset']
    for f in FOUR:
        job(f'f{f}_co_t12',inputs)
        job(f'f{f}_t12_proj',finals)
    job('summary',finals,True)
    return dict(variants=finals,recordings=len(rows),summary=read(d/'screen.json'))


def bridge(d,args):
    from run_mtmd_async_prefetch import run_all_gates
    result = source(args.source,'pair')
    require(result['variant']=='w5','Requires complete extended60 W5 pair')
    items = []
    for i,r in enumerate(data('extended60')):
        ref = result['outputs'][r['id']]
        require(sha(ref['path'])==ref['sha256'],'Changed midpoint output')
        items.append(dict(case_index=i,id=r['id'],wav_path=str(ROOT/r['wav']),wav_sha256=r['sha256'],
                          duration_s=r['n_samples']/16000,window_frames=r['frames'],
                          ref_midpoint_files=[ref['path']],ref_midpoint_sha256=ref['sha256']))
    run_all_gates(d/'gates',load_config(),(items,ROOT/data('warmup8')[0]['wav']))
    return dict(cases=len(items))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',choices=('check','profile','reference','pair','diagnostic','bridge',
                                                  'latency','screen'),default='check')
    parser.add_argument('--variant',choices=sorted(VARIANTS))
    parser.add_argument('--source',type=Path)
    parser.add_argument('--rounds',type=int,choices=(2,4),default=4)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--full-hash',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    require(__debug__ and not os.environ.get('THESIS_CONFIG'),'Use default config without -O')
    require(bool(args.variant)==(args.action in ('pair','diagnostic')), 'Supply --variant only for pair/diagnostic')
    verify()
    report = inventory(args.full_hash)
    issues = [(s,f) for s,group in report['packages'].items() for f,r in group.items() if r.get('error') or r.get('missing')]
    missing = [k for k,v in report['available'].items() if not v]
    print(json.dumps(dict(action=args.action, variant=args.variant, packages=sum(map(len,report['packages'].values())),
                          issues=issues,missing=missing,gpu_source_matches=report['gpu_source_matches'],
                          dataset=read(OUT/'summary.json')['extended60'],execute=args.execute),indent=2))
    if args.action=='check' or not args.execute:
        return
    require(not issues and report['gpu_source_matches'] and not (set(missing)-{'mel_rebuild'}), 'Incomplete inventory')
    require(not model_processes() and available()>=14*GIB, 'Existing service or insufficient memory')
    require(shutil.disk_usage(RESULTS).free>=6*GIB,'Insufficient storage')
    cfg = load_config()
    with ExitStack() as stack:
        for path in (LOCK,RESULTS/'.experiment.lock'):
            lock = stack.enter_context(path.open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not model_processes(), 'Model already running')
        subprocess.run(['free','-g'],check=True)
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
        d = BASE/tag
        d.mkdir(parents=True)
        print(d, flush=True)
        info = dict(action=args.action,manifest=sha(OUT/'extended60.jsonl'),mmproj=sha(asset(cfg,'asr_mmproj')),
                    source=str(args.source.resolve()) if args.source else None, variant=args.variant,
                    rounds=args.rounds if args.action=='pair' else None,
                    git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
        durable(d/'launch.json',info)
        if args.action=='bridge':
            value = bridge(d,args)
        else:
            os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
            resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB))
            resource.setrlimit(resource.RLIMIT_CORE,(0,0))
            os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',AISHELL_RETEST_CHILD='1',
                              PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',
                              MKL_NUM_THREADS='2',GGML_BACKEND_DL_PATH=str(LIBS),GGML_VK_VISIBLE_DEVICES='0')
            if args.action=='reference':
                exports = read(M2/'export.json')['artifacts']
                for name in ('encoder_dynamic.onnx','weights.f32'):
                    require(sha(M2/name)==exports[name], 'M2 file changed')
                require(info['mmproj']==read(M2/'manifest.json')['model']['sha256'],'M2 origin mismatch')
                value = reference(d)
            elif args.action=='profile':
                value = profile(d)
            elif args.action=='latency':
                value = latency(d,args)
            elif args.action=='screen':
                value = screen(d,args)
            else:
                value = pair(d,args)
        durable(d/'complete.json',dict(info,**value))


if __name__=='__main__':
    main()
