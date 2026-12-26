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

if Path(__file__).with_name('windows.py').exists():
    from windows import MID, NEW, ALL, BLOCKS, ROOT_W, spec, read, durable, sha, metric, reference, ROOT
else:
    from run_encoder_windows import MID, NEW, ALL, BLOCKS, ROOT_W, spec, read, durable, sha, metric, reference, ROOT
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


def check_session(d,source,f,mode,coeff=None):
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
            if coeff is not None:
                with np.load(coeff) as params:
                    y=forward(z*params['gain']+params['bias'])
            else:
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
        count=calls if coeff is not None else 3*calls
        expected_cpu.update({'Mul':count,'Add':count})
        if len(NEW[f])==2:
            expected_cpu.update({'Split':calls,'Concat':calls})
    assert Counter(e['op_name'] for e in events if e['provider']=='CPUExecutionProvider')==expected_cpu
    n=calls*(len(NEW[f])+(2 if coeff is not None else 3) if mode=='full' else 1)
    assert sum(e['provider']=='VitisAIExecutionProvider' for e in events)==n
    assert xrt_own_pid(p,'after')==dict(submitted=n,completed=n)
    del s
    gc.collect()
    assert 'No hardware contexts running' in context(p,'cleanup')
    durable(p/'evidence.json',dict(calls=calls,xrt=n,cpu_ops=expected_cpu,vs_m2=scores))


def package_row(folder):
    return {k:sha(folder/k) for k in ('encoder.onnx','encoder_contexts.bin')}


def model_map(w2,single=None):
    if single is not None:
        from encoder_aishell_assets import package
        models={}
        for f in ALL:
            path=(w2 if f in NEW else single)/'models'/str(f)
            row=package(path,full=True)
            assert not row['missing'] and row['commands']==(3 if f in (100,300,400) else 4)
            models[f]=path/'encoder.onnx'
        return models
    m = read(MID/'private/plan.json')['models']['candidate']
    extra = read(w2/'summary.json')
    assert extra['stage']=='w2'
    models = {}
    for f in ALL:
        if f in NEW:
            path = w2/'models'/str(f)
            expected = extra['results'][str(f)]['package']
        else:
            path = MID/'models'/str(f)
            expected = {'encoder.onnx':m[str(f)]['model_sha256'],
                        'encoder_contexts.bin':m[str(f)]['context_sha256']}
        assert package_row(path)==expected
        models[f] = path/'encoder.onnx'
    return models


def worker(conn,model,f,shared,cache):
    import numpy as np
    import onnxruntime as ort
    from multiprocessing import shared_memory
    class Strict(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            assert providers and 'VitisAIExecutionProvider' in providers
            return super().set_providers(providers,provider_options)
    shm=shared_memory.SharedMemory(name=shared)
    try:
        x,y=views(shm,f)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        s=Strict(str(model),sess_options=opts,providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
                 provider_options=[{'cache_dir':str(cache)},{}])
        s.disable_fallback()
        assert s.get_inputs()[0].shape==list(x.shape) and s.get_outputs()[0].shape==list(y.shape)
        io_bind=s.io_binding()
        a,b=ort.OrtValue.ortvalue_from_numpy(x),ort.OrtValue.ortvalue_from_numpy(y)
        io_bind.bind_ortvalue_input('mel',a)
        io_bind.bind_ortvalue_output('audio_embeddings',b)
        seq=0
        conn.send((os.getpid(),f))
        while True:
            msg=conn.recv()
            if msg is None:
                break
            seq+=1
            assert msg==seq
            s.run_with_iobinding(io_bind)
            conn.send(seq)
        del io_bind,a,b,s,x,y
    finally:
        conn.close()
        shm.close()


def views(shm,f):
    import numpy as np
    return (np.ndarray((1,128,f),dtype='<f4',buffer=shm.buf),
            np.ndarray((13*(f//100),2048),dtype='<f4',buffer=shm.buf,offset=f*128*4))


class Resident:
    """A single synchronous dispatcher. One worker and split shared buffer per length."""
    def __init__(self,folder,w2,shapes=ALL,single=None):
        self.folder=folder
        self.models=model_map(w2,single)
        self.branches=1 if single is not None else 2
        self.shapes=shapes
        self.procs={}
        self.conn={}
        self.buffers={}
        self.shm={}
        self.calls=Counter()
        self.stats={}

    def __enter__(self):
        import multiprocessing as mp
        from multiprocessing import shared_memory
        assert 'No hardware contexts running' in context(self.folder,'before')
        ctx=mp.get_context('spawn')
        started=time.monotonic()
        try:
            for f in self.shapes:
                size=(128*f+13*(f//100)*2048)*4
                mem=shared_memory.SharedMemory(create=True,size=size)
                self.shm[f]=mem
                self.buffers[f]=views(mem,f)
                parent,child_end=ctx.Pipe()
                self.conn[f]=parent
                p=ctx.Process(target=worker,args=(child_end,self.models[f],f,mem.name,self.folder/f'cache-{f}'))
                p.start()
                self.procs[f]=p
                child_end.close()
                assert parent.poll(60) and parent.recv()==(p.pid,f),f
            self.stats['startup_s']=time.monotonic()-started
            self.counts('ready')
            return self
        except BaseException:
            self.close()
            raise

    def counts(self,tag):
        from audit_encoder_lite12_preempt import parse_worker_xrt
        context(self.folder,tag)
        snap={f:parse_worker_xrt(self.folder/(tag+'.txt'),p.pid) for f,p in self.procs.items()}
        if tag=='ready':
            self.first=snap
        else:
            for f in self.shapes:
                assert snap[f]-self.first[f]==self.calls[f]*(self.branches+(2 if f in (100,300,400) else 3)),(f,snap,self.calls)
        self.stats['xrt']={f:snap[f]-self.first[f] for f in self.shapes}
        self.stats['calls']=dict(self.calls)

    def encode(self,x):
        import numpy as np
        if x.ndim!=3 or x.shape[:2]!=(1,128) or x.shape[2] not in self.buffers or x.dtype!=np.float32:
            raise ValueError('invalid Mel interface')
        f=x.shape[2]
        a,b=self.buffers[f]
        np.copyto(a,x)
        self.calls[f]+=1
        c=self.conn[f]
        c.send(self.calls[f])
        if not c.poll(30) or c.recv()!=self.calls[f]:
            raise RuntimeError('window response mismatch')
        return b.copy()

    def close(self):
        for c in self.conn.values():
            try:
                c.send(None)
            except OSError:
                pass
            c.close()
        for p in self.procs.values():
            p.join(10)
            if p.is_alive():
                p.terminate()
                p.join(10)
        self.buffers.clear()
        for mem in self.shm.values():
            mem.close()
            mem.unlink()
        self.stats['exits']={f:p.exitcode for f,p in self.procs.items()}
        durable(self.folder/'workers.json',self.stats)

    def __exit__(self,t,exc,tb):
        try:
            if exc is None:
                self.counts('end')
        finally:
            self.close()
        assert not any(self.stats['exits'].values())
        assert 'No hardware contexts running' in context(self.folder,'after')


def resident_check(d,w2,single=None):
    import numpy as np
    from run_encoder_real_profile import available
    from run_encoder_c1 import descendants
    folder=d/'resident'
    w1=ROOT_W/read(w2/'launch.json')['source']
    original=read(MID/'private/plan.json')['cases']
    tests={}
    for f in ALL:
        for key in ('zero','random'):
            if f in NEW:
                x=np.load(w1/f'cpu-{f}'/(key+'.npy'))
                y=np.load(w2/f'full-{f}'/(key+'.npy'))
            else:
                w=next(c['windows'][0] for c in original if c['id']==f'synthetic-{f}-{key}')
                assert sha(w['mel'])==w['mel_sha256']
                x=np.fromfile(w['mel'],'<f4').reshape(1,128,f)
                path=(MID/'private/functional'/(w['key']+'.candidate.f32') if single is None else
                      single/'original'/('A'+w['key']+'.f32'))
                y=np.fromfile(path,'<f4')
            tests[f,key]=x,y.tobytes()
    samples=[]
    with Resident(folder,w2,single=single) as pool:
        for i in range(24):
            order=np.random.default_rng(6548+i).permutation(ALL)
            for f in order:
                x,expected=tests[int(f),('zero','random')[i%2]]
                assert pool.encode(x).tobytes()==expected
            if i==1:
                pool.counts('warm')
            if i==11:
                time.sleep(10)
            samples.append(sum(p['rss'] for p in descendants(os.getpid()).values()))
            assert available()>=8*2**30
        assert len(set(p.pid for p in pool.procs.values() if p.is_alive()))==8
    growth=max(samples[-4:])-max(samples[2:6])
    assert growth<256*2**20
    durable(d/'resident.json',dict(**pool.stats,rss_samples=samples,growth_bytes=growth,
            pause_s=10,identical_calls=192,shm_bytes=sum(x.size for x in pool.shm.values())))


def split_mel(x):
    """Input is a complete normalized mel, before per-window zero padding."""
    import numpy as np
    if x.ndim!=3 or x.shape[:2]!=(1,128) or not x.shape[2] or x.dtype!=np.float32:
        raise ValueError('expected non-empty [1,128,T] FP32')
    for start in range(0,x.shape[2],800):
        piece=x[:,:,start:start+800]
        valid=piece.shape[2]
        padded=np.zeros((1,128,100*((valid+99)//100)),dtype=np.float32)
        padded[:,:,:valid]=piece
        yield valid,padded


def boundary_inputs():
    import numpy as np
    # Each bin and frame is distinct. Also test a fourth window after three full windows.
    for n in [1]+[b+j for b in range(100,1601,100) for j in (-1,0,1)]+[2401]:
        gen=np.random.default_rng(684530+n)
        yield n,gen.uniform(-0.6,0.7,(1,128,n)).astype('f')


def boundaries(d,w2,single=None):
    import numpy as np
    cases={}
    counts=Counter()
    rejected=0
    with Resident(d/'route',w2,single=single) as pool:
        for bad in (np.zeros((1,128,0),'f'),np.zeros((1,127,100),'f'),np.zeros((1,128,1),'d')):
            try:
                list(split_mel(bad))
            except ValueError:
                rejected+=1
        for f in (0,99,101,900):
            try:
                pool.encode(np.zeros((1,128,f),'f'))
            except ValueError:
                rejected+=1
        assert rejected==7 and not pool.calls
        for rev in (False,True):
            for n,x in sorted(boundary_inputs(),key=lambda pair:pair[0],reverse=rev):
                lengths=[]
                labels=[]
                embeds=[]
                for i,(valid,z) in enumerate(split_mel(x)):
                    f=z.shape[-1]
                    lengths.append(f)
                    labels.append(valid)
                    assert valid==min(800,n-800*i)
                    assert np.array_equal(z[:,:,:valid],x[:,:,800*i:800*i+valid])
                    assert not np.count_nonzero(z[:,:,valid:])
                    embeds.append(pool.encode(z))
                    counts[f]+=1
                blocks=(n+99)//100
                assert lengths==[800]*(blocks//8)+([100*(blocks%8)] if blocks%8 else [])
                full=np.concatenate(embeds)
                assert full.shape==(blocks*13,2048) and np.isfinite(full).all()
                path=d/f'{n}.npy'
                if not rev:
                    np.save(path,full)
                    cases[n]=dict(padded=lengths,valid=labels,tokens=len(full))
                else:
                    assert full.tobytes()==np.load(path).tobytes()
    assert set(counts)==set(ALL)
    durable(d/'route.json',dict(**pool.stats,cases=cases,invalid_rejected=rejected))


def boundary_oracle(d,w2):
    """Independent length/block calculation and original CPU dynamic graph."""
    import numpy as np
    s=reference()
    result=read(d/'route.json')
    for n,x in boundary_inputs():
        blocks,rem=divmod(n,100)
        blocks+=int(rem>0)
        padded=np.zeros((128,blocks*100),dtype='f')
        padded[:,:n]=x[0]
        parts=[]
        for start in range(0,blocks,8):
            mel=np.ascontiguousarray(padded[:,100*start:100*(start+8)][None])
            parts.append(s.run(None,{'mel':mel})[0])
        result['cases'][str(n)]['vs_cpu']=metric(np.load(d/f'{n}.npy'),np.concatenate(parts))
    durable(d/'boundary.json',result)


def data5(d):
    from run_encoder_precision import cases
    from project_config import load_config,asset
    from run_encoder_npu import DEFAULT_EXPORT
    import numpy as np
    cpu=reference()
    model=asset(load_config(),'asr_mmproj')
    assert sha(model)==read(DEFAULT_EXPORT/'manifest.json')['model']['sha256']
    rows=[]
    def add(group,windows):
        i=len(rows)
        record={'id':i,'windows':[],'group':group}
        for j,x in enumerate(windows):
            f=x.shape[-1]
            assert f in ALL and x.shape==(1,128,f)
            p=d/f'm{i}-{j}.f32'
            x.tofile(p)
            record['windows'].append(dict(frames=f,mel=str(p),sha256=sha(p)))
        rows.append(record)
    gen=np.random.default_rng(121418)
    for f in ALL:
        for j in range(6):
            x=gen.normal(0,0.15,(1,128,f)).astype('f')
            if j%2:
                x[:,:, -int(gen.integers(1,100)):]=0
            add(f'single-{f}',[x])
            add(f'pair-{f}',[gen.normal(0,0.15,(1,128,800)).astype('f'),x])
    for c in cases():
        if c['cohort']=='real':
            xs=[np.fromfile(w['mel'],'<f4').reshape(1,128,w['frames']) for w in c['windows']]
            add('development',xs)
            for f in ALL:
                add(f'crop-{f}',[np.ascontiguousarray(xs[0][:,:,:f])])
    assert len(rows)==150
    for r in rows:
        y=np.concatenate([cpu.run(None,{'mel':np.fromfile(w['mel'],'<f4').reshape(1,128,w['frames'])})[0]
                          for w in r['windows']])
        np.save(d/('cpu-%d.npy'%r['id']),y)
    for i in range(4):
        durable(d/f'gpu-{i}.json',dict(cases=rows if i%2==0 else rows[::-1],
                model=str(model),output=str(d/f'vulkan-{i}'),capture_windows=True))


def timed(d,w2,i):
    import numpy as np
    rows=read(d/f'gpu-{i}.json')['cases']
    prepared=[]
    for r in rows:
        windows=[]
        for w in r['windows']:
            assert sha(w['mel'])==w['sha256']
            windows.append(np.fromfile(w['mel'],'<f4').reshape(1,128,w['frames']))
        prepared.append(windows)
    folder=d/f'npu-{i}'
    costs=[]
    with Resident(folder,w2) as pool:
        for f in (800,400,500,700,100,200,300,600):
            x=next(z for xs in prepared for z in xs if z.shape[-1]==f)
            y=pool.encode(x)
            for _ in range(3):
                assert pool.encode(x).tobytes()==y.tobytes()
        pool.counts('warm')
        for r,windows in zip(rows,prepared):
            start=time.perf_counter_ns()
            y=np.concatenate([pool.encode(x) for x in windows])
            ms=(time.perf_counter_ns()-start)*1e-6
            assert np.isfinite(y).all()
            np.save(folder/('%d.npy'%r['id']),y)
            costs.append(dict(id=r['id'],total_ms=ms))
    durable(folder/'timing.json',costs)


def report5(d,destination):
    import numpy as np
    from audit_encoder_lite12_preempt import exact_bootstrap_mean
    groups={}
    starts=[]
    for i in range(4):
        rows=read(d/f'gpu-{i}.json')['cases']
        vulkan=d/f'vulkan-{i}'
        gpu=read(vulkan/'native.json')
        npu=d/f'npu-{i}'
        times=read(npu/'timing.json')
        assert gpu['status']=='completed' and len(gpu['calls'])==len(times)==len(rows)==150
        assert len(gpu['first_by_shape'])==8 and len(gpu['warmup'])==24
        workers=read(npu/'workers.json')
        starts.append(dict(npu_s=workers['startup_s'],gpu_load_ms=gpu['model_load_ms'],
                           xrt=sum(workers['xrt'].values()),placement=gpu['placement'],
                           gpu_growth_bytes=read(d/f'gpu-{i}/memory.json')['growth_bytes']))
        assert sum(workers['calls'].values())==236 and not any(workers['exits'].values())
        for row,v,t in zip(rows,gpu['calls'],times):
            k=row['id']
            assert k==v['id']==t['id']
            x=np.load(npu/f'{k}.npy')
            y=np.fromfile(vulkan/v['output_file'],'<f4').reshape(x.shape)
            z=np.load(d/f'cpu-{k}.npy')
            group=groups.setdefault(row['group'],{})
            if not i:
                group[k]=dict(npu=[],gpu=[],npu_cpu=metric(x,z),npu_gpu=metric(x,y),gpu_cpu=metric(y,z),
                              x=hashlib.sha256(x.tobytes()).hexdigest(),y=sha(vulkan/v['output_file']))
            item=group[k]
            assert item['x']==hashlib.sha256(x.tobytes()).hexdigest() and item['y']==sha(vulkan/v['output_file'])
            item['npu'].append(t['total_ms'])
            item['gpu'].append(v['timing']['total_ms'])
    output={}
    for name,items in groups.items():
        assert len(items)==6
        a,b=[np.array([q[label] for q in items.values()]) for label in ('npu','gpu')]
        result={}
        for tag,values in [('npu',a),('gpu',b)]:
            avg=values.mean(1)
            result[tag]=dict(mean_ms=float(avg.mean()),median_ms=float(np.median(avg)),
                p95_ms=float(np.quantile(avg,0.95)),round_means_ms=values.mean(0).tolist())
        result.update(npu_faster_pairs=int((a<b).sum()),gpu_over_npu=float(b.mean()/a.mean()),
                      paired_delta_ms=exact_bootstrap_mean((a-b).mean(1)))
        for k in ('npu_cpu','npu_gpu','gpu_cpu'):
            result[k]={}
            for m in ('relative_l2','max_abs','mean_abs','cosine'):
                vals=[q[k][m] for q in items.values()]
                result[k][m]=dict(mean=float(np.mean(vals)),min=min(vals),max=max(vals))
        output[name]=result
    assert len(output)==25
    from run_encoder_precision import cases
    originals=[c for c in cases() if c['cohort']=='real']
    for c,item in zip(originals,groups['development'].values()):
        for key in ('x','y'):
            files=[MID/'private/functional'/(w['key']+'.candidate.f32') if key=='x' else
                   Path(w['references']['gpu']['path']) for w in c['windows']]
            assert hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()==item[key]
    durable(destination/'paired.json',dict(groups=output,rounds=starts,cases_per_group=6,
            recording_calls_per_backend=600,windows_per_backend=816,repeated_bytes_equal=True))


def build_gpu(d):
    subprocess.run(['cmake','-S',ROOT/'scripts/encoder_call_cost','-B',d/'build',
                    '-DCMAKE_BUILD_TYPE=Release'],check=True)
    subprocess.run(['cmake','--build',d/'build','-j','2'],check=True)


def costs(d,job,w2):
    job('prepare-data','prepare-data',w2,0,cpu=True)
    job('build','build',w2,0,cpu=True)
    for i in range(4):
        for dev in (('gpu','npu') if i%2==0 else ('npu','gpu')):
            job(f'{dev}-{i}',dev,w2,i,cpu=dev=='gpu')
    job('paired','paired',w2,0,cpu=True)
    return read(d/'paired.json')


def gpu_call(d,i):
    from run_encoder_real_profile import gpu_memory
    env=dict(os.environ,GGML_BACKEND_DL_PATH=str(ROOT/'engines/llama.cpp/build/bin'),GGML_VK_VISIBLE_DEVICES='0')
    start=gpu_memory()
    peak=start
    proc=subprocess.Popen([d/'build/encoder-gpu-call-cost',d/f'gpu-{i}.json'],env=env)
    try:
        while proc.poll() is None:
            peak=max(peak,gpu_memory())
            if peak-start>3*2**30:
                raise RuntimeError('GPU budget exceeded')
            time.sleep(.1)
        assert proc.returncode==0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
        durable(d/f'gpu-{i}/memory.json',dict(growth_bytes=peak-start))


def run(d,job,stage,source):
    if stage=='w5-audit':
        cfg=read(source/'launch.json')
        assert cfg['stage']=='w5'
        assert all(sha(source/k)==v for k,v in cfg['code'].items())
        stats={}
        for phase in ['prepare-data','build']+[f'{dev}-{i}' for i in range(4) for dev in ('gpu','npu')]:
            r=read(source/phase/'resources.json')
            assert r['exit_code']==0 and not r['remaining_processes']
            stats[phase]={k:r[k] for k in ('peak_sampled_bytes','min_host_available_bytes','elapsed_s','exit_code')}
        job('paired','paired',source,0,cpu=True)
        return dict(**read(d/'paired.json'),measurement=cfg,measurement_resources=stats)
    if stage=='w5':
        return costs(d,job,source)
    if stage=='w4':
        job('route','route',source,0)
        job('oracle','oracle',source,0,cpu=True)
        return read(d/'boundary.json')
    if stage=='w3':
        job('resident','resident',source,0)
        return read(d/'resident.json')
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
    if action=='prepare-data':
        data5(d)
    elif action=='build':
        build_gpu(d)
    elif action=='gpu':
        gpu_call(d,int(f))
    elif action=='npu':
        timed(d,Path(source),int(f))
    elif action=='paired':
        report5(Path(source) if read(d/'launch.json')['stage']=='w5-audit' else d,d)
    elif action=='route':
        boundaries(d,Path(source))
    elif action=='oracle':
        boundary_oracle(d,Path(source))
    elif action=='resident':
        resident_check(d,Path(source))
    elif action=='pack':
        pack(d,Path(source),int(f))
    elif action=='check':
        check_session(d,Path(source),int(f),*options)
    else:
        raise ValueError(action)
