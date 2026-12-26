"""Chapter 5 supplement. No ASR, FA or final evaluation recordings."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from types import SimpleNamespace

import run_encoder_aishell as bench
from audit_encoder_aishell import memory, verify_pair
from encoder_aishell_assets import FOUR, MODELS, RESULTS, LIBS, package
from prepare_encoder_aishell import ROOT, OUT, require, verify
from project_config import asset, load_config
from run_encoder_real_profile import LOCK, durable, sha, model_processes, available
from run_encoder_precision import PLAN, PLAN_SHA
from run_encoder_pairfusion import read, metric

HERE = Path(__file__).resolve()
CANDIDATES = ('pooled', 'pixel')
FIT = RESULTS/'encoder-precision/20261213T122925Z-7ae0eb'
REF = bench.BASE/'20261226T073708Z-762fa36b'
SCREEN = bench.BASE/'20261226T082957Z-5d20a84b'
BASELINE = bench.BASE/'20261226T075250Z-3094808e'
GIB = 2**30


def pack_core(root):
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    for key in CANDIDATES:
        coeff = FIT/(key+'.npz')
        require(sha(coeff)==read(SCREEN/'coefficients.json')[coeff.name], 'Changed fit')
        with np.load(coeff) as weights:
            for f in FOUR:
                # Same single branch as global. Preserve the entire compiled archive.
                old = MODELS['global'][f]
                evidence = package(old, full=True)
                folder = root/key/'models'/str(f)
                folder.mkdir(parents=True)
                graph = onnx.load(old/'encoder.onnx')
                params = {x.name:x for x in graph.graph.initializer}
                for name in ('gain','bias'):
                    a = weights[name]
                    require(a.shape==(480,16,13) and a.dtype==np.float32 and np.isfinite(a).all(), name)
                    params[name].CopyFrom(nh.from_array(a,name))
                onnx.checker.check_model(graph)
                model = folder/'encoder.onnx'
                onnx.save(graph,model)
                check = {x.name:nh.to_array(x) for x in onnx.load(model).graph.initializer}
                require(all(check[n].tobytes()==weights[n].tobytes() for n in ('gain','bias')), 'coefficients')
                cache = folder/'encoder_contexts.bin'
                shutil.copyfile(old/cache.name,cache)
                durable(folder/'evidence.json',dict(model_sha256=sha(model),
                        context_sha256=evidence['context_sha256'],coeff_sha256=sha(coeff)))
                require(not package(folder,full=True)['missing'], 'context references')


def cpu_job(root,name):
    job=root/name
    job.mkdir()
    bench.launch(job,[asset(load_config(),'npu_runtime_root')/'venv/bin/python',
                      '-B',HERE,'--worker',name,'--directory',root])


def models(root,key,frames=FOUR):
    result={}
    for f in frames:
        folder=root/key/'models'/str(f)
        row=package(folder,full=True)
        require(not row['missing'] and row['commands']==3+int(f not in (100,300,400)), 'package')
        result[f]=dict(row,model=str(folder/'encoder.onnx'))
    return result


def synthetic_cases():
    require(sha(PLAN)==PLAN_SHA,'original plan')
    return [c['windows'][0] for c in read(PLAN)['cases'] if c['cohort']=='synthetic']


def original(root,key):
    import numpy as np
    cases=[]
    ws=synthetic_cases()
    require(len(ws)==8,'synthetic coverage')
    for w in ws:
        cases.append(dict(id='A'+w['key'],windows=[dict(w,sha256=w['mel_sha256'],effective=w['frames'])]))
    path=root/key/'original'
    bench.child(path,'npu',dict(cases=cases,models=models(root,key),shm=True,diagnostic=True))
    scores={}
    for w in ws:
        ref=w['references']['cpu']
        require(sha(ref['path'])==ref['sha256'],'synthetic reference')
        y=np.fromfile(path/('A'+w['key']+'.f32'),'<f4').reshape(w['shape'])
        expected=np.load(FIT/(key+'-'+w['key']+'-final.npy'))
        require(y.tobytes()==expected.tobytes(),'synthetic replay')
        scores[w['key']]=metric(y,np.fromfile(ref['path'],'<f4').reshape(w['shape']))
    return dict(vs_cpu=scores,xrt=sum(read(path/'timing.json')['formal_xrt'].values()),
                ops={str(f):read(path/str(f)/'operators.json') for f in FOUR})


def paired(root,key,folders,extended=False):
    import numpy as np
    path=root/key/'pair'
    path.mkdir(parents=True)
    variant=key+'-eight' if extended else key
    bench.VARIANTS[variant]=folders
    args=SimpleNamespace(variant=variant,source=REF,rounds=4,action='pair')
    info=dict(action='pair',source=str(REF),manifest=sha(OUT/'extended60.jsonl'),rounds=4,
              mmproj=sha(asset(load_config(),'asr_mmproj')))
    print('paired',variant,flush=True)
    data=bench.pair(path,args)
    durable(path/'complete.json',dict(info,**data))
    stats=verify_pair(path)
    records=read(path/'records.json')
    base=read(BASELINE/'records.json')
    def core(rows):
        return {r['id']:r for r in rows if r['round']==0 and r['id'].startswith('A') and int(r['id'][1:])<40}
    current,old=core(records),core(base)
    require(len(current)==40 and current.keys()==old.keys(),'core coverage')
    for sid in current:
        expected=np.load(SCREEN/f'{key}-{sid}-final.npy')
        require(Path(data['outputs'][sid]['path']).read_bytes()==expected.tobytes(),'screen mismatch')
    stats['improved_vs_balanced_core40']={k:sum(current[s][k]['relative_l2']<old[s][k]['relative_l2']
                                              for s in current) for k in ('npu_cpu','npu_gpu')}
    for k,ref in [('npu_cpu','cpu'),('npu_gpu','gpu')]:
        require(abs(stats['groups']['core40'][k][0]-read(SCREEN/'screen.json')[key]['real'][ref]['relative_l2'])<1e-8,'reference drift')
    return stats


def core_stage(root):
    cpu_job(root,'pack-core')
    results={}
    for key in CANDIDATES:
        results[key]=dict(original=original(root,key))
    for key in ('pooled','midpoint','pixel'):
        folders=MODELS[key] if key=='midpoint' else {f:root/key/'models'/str(f) for f in FOUR}
        results.setdefault(key,{})['pair']=paired(root,key,folders)
        print(key,results[key]['pair']['groups']['all'],flush=True)
        durable(root/(key+'.json'),results[key])
    return results


def validate64(root,core):
    import numpy as np
    from audit_encoder_lite12_preempt import summary_stats
    frozen=RESULTS/'encoder-precision/20261213T123634Z-40340a'
    mid=RESULTS/'encoder-precision/20261213T123936Z-0de700'
    archive=read(RESULTS/'encoder-precision/20261213T124026Z-f81083/summary.json')
    inputs=root/'inputs'
    inputs.mkdir()
    cases,refs=[],[]
    for row in read(frozen/'synthetic.json'):
        f=row['frames']
        src=frozen/f'inputs-{f}.npy'
        require(sha(src)==row['inputs'],'synthetic input drift')
        for i,x in enumerate(np.load(src)):
            p=frozen/f'cpu-{f}-{i}.npy'
            require(sha(p)==row['refs'][i],'synthetic CPU reference drift')
            refs.append(np.load(p))
            name=f'A{f}-{i}'
            mel=inputs/(name+'.f32')
            x.tofile(mel)
            cases.append(dict(id=name,windows=[dict(frames=f,effective=f,mel=str(mel),sha256=sha(mel))]))
    require(len(cases)==64,'64 cases')
    values,report={},{}
    for k in ('base','midpoint',*CANDIDATES):
        stats={}
        if k in CANDIDATES:
            plan=models(core,k)
            path=root/k
            bench.child(path,'npu',dict(cases=cases,models=plan,shm=True,diagnostic=True))
            stats['xrt']=sum(read(path/'timing.json')['formal_xrt'].values())
            require(stats['xrt']==240,'formal commands')
            stats['ops']={str(f):read(path/str(f)/'operators.json') for f in FOUR}
        errors=[]
        for j,(case,ref) in enumerate(zip(cases,refs)):
            f=case['windows'][0]['frames']
            if k in CANDIDATES:
                y=np.fromfile(path/(case['id']+'.f32'),'<f4').reshape(ref.shape)
                require(not any(np.all(y==0,axis=a).any() for a in (0,1)), 'empty output')
            else:
                folder=(mid if k=='midpoint' else frozen)/f'{k}-{f}'
                p=folder/f'{j%16}.npy'
                require(sha(p)==read(folder/'check.json')['hashes'][j%16],'frozen output drift')
                y=np.load(p)
            errors.append(metric(y,ref))
        values[k]=v=np.array([r['relative_l2'] for r in errors])
        stats.update({name:summary_stats([r[name] for r in errors]) for name in ('relative_l2','max_abs','mean_abs','cosine')})
        stats['by_shape']={str(f):summary_stats(v[[c['windows'][0]['frames']==f for c in cases]]) for f in FOUR}
        stats['by_field']={field:summary_stats(v.reshape(4,16)[:,ids].ravel())
                           for field,ids in zip(('white','quiet','smooth','padded','harmonic'),
                                                [range(i,12,4) for i in range(4)]+[range(12,16)])}
        stats['vs_base']=[int(sum(v<values['base'])),int(sum(v>values['base']))]
        if k in CANDIDATES:
            stats['vs_midpoint']=[int(sum(v<values['midpoint'])),int(sum(v>values['midpoint']))]
        else:
            require(abs(archive['models'][k]['relative_l2']['mean']-v.mean())<1e-10,'historical mismatch')
        report[k]=stats
        print(k,stats['relative_l2'],flush=True)
    return dict(models=report,core=core.name,source=frozen.name,seed=851043,reference_midpoint=mid.name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',choices=['core','validation'])
    parser.add_argument('--core',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--worker',choices=['pack-core'])
    parser.add_argument('--directory',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    require(__debug__ and not os.environ.get('THESIS_CONFIG'),'default environment only')
    if args.worker:
        require(os.environ.get('CALIBRATION_PARENT')==str(os.getppid()),'supervised jobs only')
        pack_core(args.directory)
        return
    require(args.execute and args.stage and not args.directory,'explicit --execute required')
    verify()
    with ExitStack() as locks:
        for path in (LOCK,RESULTS/'.experiment.lock'):
            lock=locks.enter_context(path.open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(['free','-g'],check=True)
        require(not model_processes() and available()>=14*GIB,'model in use or insufficient memory')
        require(shutil.disk_usage(RESULTS).free>=8*GIB,'disk')
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
        resource.setrlimit(resource.RLIMIT_AS,(12*GIB,12*GIB))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB='12',AISHELL_RETEST_CHILD='1',
                          PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',
                          MKL_NUM_THREADS='2',GGML_BACKEND_DL_PATH=str(LIBS),GGML_VK_VISIBLE_DEVICES='0',
                          CALIBRATION_PARENT=str(os.getpid()))
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        root=RESULTS/'encoder-calibration'/(args.stage+'-'+stamp)
        root.mkdir(parents=True)
        print(root,flush=True)
        meta=dict(run=root.name,stage=args.stage,script=sha(HERE),manifest=sha(OUT/'extended60.jsonl'),
                  coeffs={k:sha(FIT/(k+'.npz')) for k in CANDIDATES})
        durable(root/'launch.json',meta)
        if args.stage=='core':
            result=core_stage(root)
        else:
            core=args.core.resolve(strict=True)
            require(core.parent==root.parent and read(core/'summary.json')['stage']=='core','core source')
            result=validate64(root,core)
        durable(root/'summary.json',dict(**meta,results=result,resources=memory(root)))
        print('complete',root.name,flush=True)


if __name__=='__main__':
    main()
