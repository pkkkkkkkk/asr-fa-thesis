"""Full midpoint package and independent component-level checks for new windows."""
from collections import Counter
import copy
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

from windows import MID, NEW, ALL, BLOCKS, ROOT_W, spec, read, durable, sha, metric
from run_encoder_opt3 import decode_bin, vaiml_tool, xrt_own_pid
from run_encoder_pairfusion import npu_session
from wide_gemm_probe import context


def rename(obj, old, new):
    if isinstance(obj,str):
        return new+obj[len(old):] if obj==old or obj.startswith(old+'/') else obj
    if isinstance(obj,list):
        return [rename(x,old,new) for x in obj]
    if isinstance(obj,dict):
        return {k:rename(v,old,new) for k,v in obj.items()}
    return obj


def components(source,f):
    conv = 'convonly_u'+str(NEW[f][0])
    return {conv:spec(conv)[0], **{k:source/'components'/f'f{f}_{k}' for k in BLOCKS}}


def pack(d,source,f):
    import onnx
    import numpy as np
    from onnx import numpy_helper as nh
    target = d/'models'/str(f)
    native = target/'compiled'
    native.mkdir(parents=True)
    count = len(NEW[f])
    template = MID/'models'/str(count*400)
    frozen = read(MID/'private/plan.json')['models']['candidate'][str(count*400)]
    assert sha(template/'encoder.onnx')==frozen['model_sha256']
    assert sha(template/'encoder_contexts.bin')==frozen['context_sha256']
    m = onnx.load(template/'encoder.onnx')
    g = m.graph
    for v in [*g.input,*g.output,*g.value_info]:
        shape = v.type.tensor_type.shape.dim
        if v.name=='mel':
            shape[2].dim_value=f
        elif v.name.startswith('mel_chunk'):
            shape[2].dim_value=f//count
        elif v.name.startswith('conv_chunk'):
            shape[0].dim_value=NEW[f][0]
        elif len(shape)==4:
            shape[0].dim_value=f//100
        else:
            assert len(shape)==2
            shape[0].dim_value=f//100*13
    for t in g.initializer:
        if t.name.startswith('mel_chunk') and not t.name.endswith('axis'):
            value = int(nh.to_array(t)[0])//400*(f//count)
            t.CopyFrom(nh.from_array(np.array([value],np.int64),t.name))
    ep = [n for n in g.node if n.op_type=='EPContext']
    assert len(ep)==count+3
    for n in ep:
        for a in n.attribute:
            if a.name=='log_dir':
                a.s=str(native).encode()
    onnx.checker.check_model(m)
    onnx.save(m,target/'encoder.onnx')
    with tarfile.open(template/'encoder_contexts.bin') as arc:
        pkg=json.load(arc.extractfile('context.json'))
    info, shapes, lines, definitions = None, {}, [], {}
    parts = components(source,f)
    for key,src in parts.items():
        dec = target/'decoded'/key
        ev = read(src/'evidence.json')
        assert ev['all_npu'] and ev['context_bin_sha256']==sha(src/'context.onnx_VITISAI.bin')
        meta = decode_bin(src,dec)['metaDef']
        assert len(meta)==1
        definitions[key] = meta[0]
        orig = meta[0]['vaimlParam']['subgraphName']
        shutil.copytree(dec/orig,native/key)
        q = read(native/key/'partition-info.json')
        assert q['enable_preemption']==1 and q['tp_size']==2 and q['use_lite']
        q['modelname']=key
        durable(native/key/'partition-info.json',q)
        shutil.copyfile(src/'ep-config.json',target/(key+'.json'))
        sub = rename(read(dec/'flexml_info.json'),orig,key)
        if info is None:
            info = sub
        else:
            for field in ('subgraphs','binaries'):
                info[field].extend(sub[field])
        for k,v in rename(read(dec/'partition_io_shapes.json'),orig,key).items():
            shapes.setdefault(k,{}).update(v)
        csv = (dec/'gops.csv').read_text().splitlines()
        if not lines:
            lines.append(csv[0])
        lines.extend(rename(x,orig,key) for x in csv[1:] if x)
    seq = [next(iter(parts))]*count+['co_t12','co_t12','t12_proj']
    spill = max(int(x['vaimlParam'].get('maxSpillBufferSize',0)) for x in definitions.values())
    for i,(key,node) in enumerate(zip(seq,ep)):
        meta = copy.deepcopy(definitions[key])
        meta.update(id=pkg['metaDef'][i]['id'],inputs=list(node.input),outputs=list(node.output))
        meta['vaimlParam'].update(vaimlModelPath=str(native/key),vaimlUnarchivePath=str(native),
            subgraphName=key,configJson=str(target/(key+'.json')),maxSpillBufferSize=str(spill))
        pkg['metaDef'][i]=meta
    pkg['config']['cacheDir']=str(target)
    pkg['config']['sessionOptions'].update(cache_dir=str(target),config_file=str(target/(seq[0]+'.json')))
    info.update(num_subgraphs=len(info['subgraphs']),num_device_binaries=len(info['binaries']))
    durable(native/'flexml_info.json',info)
    durable(native/'partition_io_shapes.json',shapes)
    (native/'gops.csv').write_text('\n'.join(lines)+'\n')
    (native/'original-model-signature.txt').write_text(hashlib.md5((target/'encoder.onnx').read_bytes()).hexdigest())
    (native/'original-info-signature.txt').write_text(hashlib.md5(f'float32:1,128,{f}->{f//100*13},2048'.encode()).hexdigest())
    durable(native/'subgraphs_cache.json',pkg)
    subprocess.run([vaiml_tool(),'-m',native,'-c',native/'compiled.rai','-d','0'],check=True)
    with tarfile.open(target/'encoder_contexts.bin','w') as arc:
        header = tarfile.TarInfo('context.json')
        blob=json.dumps(pkg).encode()
        header.size=len(blob)
        arc.addfile(header,io.BytesIO(blob))
        arc.add(native/'compiled.rai',arcname='compiled.rai')
    # Verify packaged payloads independently against each source.
    temp = target/'verify'
    temp.mkdir()
    with tarfile.open(target/'encoder_contexts.bin') as arc:
        with (temp/'package.rai').open('wb') as out:
            shutil.copyfileobj(arc.extractfile('compiled.rai'),out)
    subprocess.run([vaiml_tool(),'-m',temp,'-c',temp/'package.rai','-d','1'],check=True)
    for key in parts:
        assert all(sha(p)==sha(temp/key/p.relative_to(native/key)) for p in (native/key).rglob('*') if p.is_file())


def check_session(d,source,f,mode):
    import numpy as np
    p = d/f'{mode}-{f}'
    parts = components(source,f)
    template = MID/'models'/str(400*len(NEW[f]))
    folder = d/'models'/str(f) if mode=='full' else list(parts.values())[int(mode)]
    assert 'No hardware contexts running' in context(p,'before')
    s = npu_session(folder/('encoder.onnx' if mode=='full' else 'context.onnx'),p,profile=True)
    calls = 0
    def forward(x):
        nonlocal calls
        calls+=1
        y=s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x)})[0]
        assert np.isfinite(y).all()
        return y
    scores = {}
    for tag in ('zero','random'):
        x=np.load(source/f'cpu-{f}'/(tag+'.npy'))
        if mode=='0':
            y=np.concatenate([forward(z) for z in np.split(x,len(NEW[f]),axis=2)])
        elif mode=='1':
            import onnx
            z=np.load(d/f'0-{f}'/(tag+'.npy'))
            params={a.name:onnx.numpy_helper.to_array(a) for a in onnx.load(template/'encoder.onnx').graph.initializer}
            a,b=[forward(z*params[k+'gain']+params[k+'bias']) for k in ('','extra_')]
            y=(a+b)*np.float32(0.5)
        elif mode=='2':
            y=forward(np.load(d/f'1-{f}'/(tag+'.npy')))
        else:
            expected=np.load(d/f'2-{f}'/(tag+'.npy'))
            for _ in range(3):
                y=forward(x)
                assert y.shape==(f//100*13,2048) and expected.tobytes()==y.tobytes()
                assert not any(np.all(y==0,axis=a).any() for a in (0,1))
            scores[tag]=metric(y,np.load(source/f'cpu-{f}'/(tag+'.ref.npy')))
        np.save(p/(tag+'.npy'),y)
    prof=read(s.end_profiling())
    events=[e['args'] for e in prof if e.get('args',{}).get('provider')]
    expected_cpu=Counter()
    if mode=='full':
        expected_cpu.update({'Mul':3*calls,'Add':3*calls})
        if len(NEW[f])==2:
            expected_cpu.update({'Split':calls,'Concat':calls})
    assert Counter(e['op_name'] for e in events if e['provider']=='CPUExecutionProvider')==expected_cpu
    n=calls*(len(NEW[f])+3 if mode=='full' else 1)
    assert sum(e['provider']=='VitisAIExecutionProvider' for e in events)==n
    assert xrt_own_pid(p,'after')==dict(submitted=n,completed=n)
    del s
    gc.collect()
    assert 'No hardware contexts running' in context(p,'cleanup')
    durable(p/'evidence.json',dict(calls=calls,xrt=n,cpu_ops=expected_cpu,vs_m2=scores))


def package_row(folder):
    return {k:sha(folder/k) for k in ('encoder.onnx','encoder_contexts.bin')}


def run(d,job,stage,source):
    if stage=='w2':
        assert read(source/'summary.json')['stage']=='w1'
        rows={}
        for f in NEW:
            job(f'pack-{f}','pack',source,f,cpu=True)
            for mode in ('0','1','2','full'):
                job(f'{mode}-{f}','check',source,f,mode)
            rows[f]=dict(package=package_row(d/'models'/str(f)),conv_chunks=NEW[f],
                         checks={k:read(d/f'{k}-{f}/evidence.json') for k in ('0','1','2','full')})
        return rows
    raise ValueError(stage)


def child(d,action,source,f,*options):
    if action=='pack':
        pack(d,Path(source),int(f))
    elif action=='check':
        check_session(d,Path(source),int(f),*options)
    else:
        raise ValueError(action)
