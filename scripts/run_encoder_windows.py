"""Bounded W1-W5 jobs for the isolated eight-shape midpoint Encoder."""
import fcntl
import gc
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from project_config import ROOT, asset, load_config
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha
from run_encoder_c1 import guarded
from run_encoder_pairfusion import limits, read, save, metric, GIB, cpu_session
from run_encoder_npu import DEFAULT_EXPORT
from run_encoder_precision import OUT, spec
from run_encoder_lite12_preempt import compile_one

ROOT_W = ROOT/'results/encoder-windows'
NEW = {100:[1], 200:[1,1], 300:[3], 600:[3,3]}
ALL = tuple(range(100,801,100))
MID = OUT/'20261213T123804Z-5df60a'
BLOCKS = ('co_t12','t12_proj')


def reference():
    exports = read(DEFAULT_EXPORT/'export.json')['artifacts']
    for k in ('encoder_dynamic.onnx','weights.f32'):
        assert sha(DEFAULT_EXPORT/k) == exports[k]
    return cpu_session(DEFAULT_EXPORT/'encoder_dynamic.onnx')


def specialize(folder, f, kind):
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    _, info = spec('f400_'+kind)
    assert sha(info['source_model']) == info['source_model_sha256']
    m = onnx.load(info['source_model'])
    g = m.graph
    blocks, n = f//100, 13*(f//100)
    del g.value_info[:]
    g.input[0].type.tensor_type.shape.dim[0].dim_value = blocks if kind==BLOCKS[0] else n
    g.output[0].type.tensor_type.shape.dim[0].dim_value = n
    for t in g.initializer:
        if t.name in ('sh_cf','sh_flat','position_b'):
            arr = nh.to_array(t)
            if t.name == 'position_b':
                assert np.array_equal(arr,np.tile(arr[:13],(4,1)))
                val = np.tile(arr[:13],(blocks,1))
            else:
                val = arr.copy()
                val[0] = blocks if t.name=='sh_cf' else n
            t.CopyFrom(nh.from_array(val,t.name))
    path = folder/(kind+'.onnx')
    onnx.save(m,path)
    del g,m
    gc.collect()
    onnx.shape_inference.infer_shapes_path(str(path),str(path),strict_mode=True)
    onnx.checker.check_model(str(path),full_check=True)
    g = onnx.load(path).graph
    dims = {t.name:[x.dim_value for x in t.type.tensor_type.shape.dim] for t in g.value_info}
    assert [dims[node.output[0]] for node in g.node if node.op_type=='MatMul']==[[16,n,n],[16,n,64]]*12
    return path, info['source_model_sha256']


def prepare(d,f):
    import numpy as np
    folder = d/f'cpu-{f}'
    manifest = read(DEFAULT_EXPORT/'manifest.json')
    assert sha(asset(load_config(),'asr_mmproj')) == manifest['model']['sha256']
    arrays, refs = {}, {}
    s = reference()
    for label in ('zero','random'):
        p = Path(manifest['m1_reference'])/'native'/(label+'.input.f32')
        assert sha(p)==manifest['m1_arrays'][p.name]
        arrays[label] = np.ascontiguousarray(np.fromfile(p,'<f4').reshape(1,128,800)[:,:,:f])
        refs[label] = s.run(None,{'mel':arrays[label]})[0]
        np.save(folder/(label+'.npy'),arrays[label])
        np.save(folder/(label+'.ref.npy'),refs[label])
    del s
    _, ev = spec('convonly_u'+str(NEW[f][0]))
    assert sha(ev['source_model'])==ev['source_model_sha256']
    s = cpu_session(ev['source_model'])
    for label,x in arrays.items():
        arrays[label] = np.concatenate([s.run(None,{'mel':np.ascontiguousarray(z)})[0]
                                        for z in np.split(x,len(NEW[f]),axis=2)])
    del s
    items = []
    for kind in BLOCKS:
        path, upstream = specialize(folder,f,kind)
        s = cpu_session(path)
        cases = []
        for label,x in arrays.items():
            y = s.run(None,{s.get_inputs()[0].name:x})[0]
            cases.append(dict(name=label,input=save(folder/f'{kind}-{label}.x',x),
                              expected=save(folder/f'{kind}-{label}.y',y)))
            arrays[label] = y
        items.append(dict(id=f'f{f}_{kind}',kind=kind,frames=f,model=str(path),model_sha256=sha(path),
                          parent_sha256=upstream,input_name=s.get_inputs()[0].name,cases=cases))
        del s
    checks = {k:metric(v,refs[k]) for k,v in arrays.items()}
    for v in checks.values():
        assert v['max_abs']<=1e-4 and v['mean_abs']<=1e-5 and v['relative_l2']<=1e-4
    durable(folder/'checked.json',dict(items=items,cpu=checks))


def w1(d,job,source):
    items, rows = [], {}
    for f in NEW:
        if source and (source/f'cpu-{f}/checked.json').is_file():
            (d/f'cpu-{f}').symlink_to(source/f'cpu-{f}')
        else:
            job(f'cpu-{f}','prepare',f,cpu=True)
        a = read(d/f'cpu-{f}/checked.json')
        items.extend(a['items'])
        rows[f] = dict(tokens=f//100*13, cpu=a['cpu'], components={})
        durable(d/'components.json',dict(items=items))
        for it in a['items']:
            name = it['id']
            dest = d/'components'/name
            if source and (source/'components'/name/'evidence.json').is_file():
                dest.parent.mkdir(exist_ok=True)
                dest.symlink_to(source/'components'/name)
            else:
                job(name,'compile',name)
            e = read(dest/'evidence.json')
            assert sha(it['model'])==it['model_sha256']==e['source_model_sha256']
            assert e['all_npu'] and e['xrt']['completed']==6
            for c in e['cases'].values():
                assert len({sha(r['path']) for r in c['runs']})==1
            rows[f]['components'][name] = dict(sha256=e['source_model_sha256'],xrt=e['xrt'],time_s=e['compile_s'],
                assignment=e['assignment'], partition=e['partition_info'],
                local={k:c['vs_cpu'] for k,c in e['cases'].items()})
    return rows


def controller(d):
    limits(12)
    root = asset(load_config(),'npu_runtime_root')
    cfg = read(d/'launch.json')
    stage = cfg['stage']
    stats = {}
    def job(tag,*args,cpu=False,deadline=360):
        folder = d/tag
        folder.mkdir()
        cmd = [d/'windows.py','child',d,*args]
        if cpu:
            cmd = [root/'venv/bin/python','-B',*cmd]
        else:
            cmd = ['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',
                   ROOT/'npu/activate_npu.sh',root/'ryzen-1.9.0-venv/bin/python','-B',*cmd]
        durable(d/'state.json',dict(current=tag,done=list(stats)))
        space = 6 if cpu and args[0]!='gpu' else 12
        r = guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],folder,
                    dict(memory_enforcement='AS + sampled tree RSS',host_reserve_gib=8,
                         rss_stop_gib=4 if cpu else 8,child_timeout_s=deadline))
        assert r['exit_code']==0 and not r['remaining_processes'],tag
        stats[tag] = {k:r[k] for k in ('peak_sampled_bytes','min_host_available_bytes','elapsed_s','exit_code')}
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert available()>=16*GIB and not model_processes()
        source = ROOT_W/cfg['source'] if cfg['source'] else None
        if stage=='w1':
            result = w1(d,job,source)
        else:
            from window_stages import run
            result = run(d,job,stage,source)
        durable(d/'summary.json',dict(run=d.name,**cfg,results=result,resources=stats))
        durable(d/'state.json',dict(current='complete',done=list(stats)))


def main():
    os.umask(0o077)
    action,*args = sys.argv[1:]
    if action=='launch':
        stage = args[0]
        source = args[1] if len(args)>1 else None
        assert not source or ((ROOT_W/source).resolve().parent==ROOT_W and (ROOT_W/source).is_dir())
        d = ROOT_W/(stage+'-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+uuid.uuid4().hex[:6])
        d.mkdir(parents=True)
        shutil.copyfile(__file__,d/'windows.py')
        if stage!='w1':
            shutil.copyfile(ROOT/'scripts/window_stages.py',d/'window_stages.py')
        if stage=='w5':
            shutil.copyfile(ROOT/'scripts/encoder_call_cost/gpu.cpp',d/'gpu.cpp')
        durable(d/'launch.json',dict(stage=stage,source=source,code={x.name:sha(x) for x in d.iterdir() if x.is_file()},
                head=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()))
        subprocess.run(['tmux','-L','asr-windows','-f','/dev/null','new-session','-d','-s',d.name,
                        '-c',str(d),'env','PYTHONPATH='+str(ROOT/'scripts'),'python3','-B',
                        str(d/'windows.py'),'control',str(d)],check=True)
        print(d.name)
    elif action=='control':
        d = Path(args[0])
        with (d/'controller.log').open('w') as log:
            os.dup2(log.fileno(),1)
            os.dup2(log.fileno(),2)
            controller(d)
    elif action=='child':
        d = Path(args[0])
        if args[1]=='prepare':
            prepare(d,int(args[2]))
        elif args[1]=='compile':
            compile_one(d,args[2])
        else:
            from window_stages import child
            child(d,*args[1:])
    else:
        raise ValueError(action)


if __name__=='__main__':
    main()
