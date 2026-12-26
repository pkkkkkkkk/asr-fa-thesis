"""Private child phases of run_encoder_aishell.py. Never start implicitly."""
from collections import Counter
from contextlib import ExitStack
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

from encoder_aishell_assets import M2
from prepare_encoder_aishell import require
from run_encoder_real_profile import durable, sha


def read(p):
    return json.loads(Path(p).read_text())


def tensor(window):
    import numpy as np
    p = Path(window['mel'])
    require(sha(p) == window['sha256'], 'Changed input')
    x = np.fromfile(p, '<f4').reshape(1, 128, window['frames'])
    require(np.isfinite(x).all() and not x[:, :, window['effective']:].any(), 'Mel/padding')
    return x


def cpu(plan, d):
    import numpy as np
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads, opt.inter_op_num_threads = 2, 1
    session = ort.InferenceSession(str(M2/'encoder_dynamic.onnx'), opt, providers=['CPUExecutionProvider'])
    for row in plan['cases']:
        outputs = []
        for w in row['windows']:
            y = session.run(None, {'mel': tensor(w)})[0]
            require(y.shape == (w['frames']//100*13,2048) and np.isfinite(y).all(), 'CPU output')
            outputs.append(y)
        np.concatenate(outputs).tofile(d/(row['id']+'.f32'))


def shape_worker(conn, folder, f, model, mem_name, diagnostic):
    import numpy as np
    import onnxruntime as ort
    from multiprocessing.shared_memory import SharedMemory

    class Strict(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            require(providers and 'VitisAIExecutionProvider' in providers, 'CPU retry refused')
            return super().set_providers(providers, provider_options)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if mem_name else 2
    opts.inter_op_num_threads = 1
    opts.enable_profiling = diagnostic
    opts.profile_file_prefix = str(folder/'profile')
    s = Strict(str(model), sess_options=opts, providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
               provider_options=[{'cache_dir': str(folder/'cache')}, {}])
    s.disable_fallback()
    require('VitisAIExecutionProvider' in s.get_providers(), 'Missing Vitis AI provider')
    require(s.get_inputs()[0].shape == [1,128,f] and s.get_outputs()[0].shape == [13*(f//100),2048], 'Model interface')
    if mem_name:
        mem = SharedMemory(name=mem_name)
        x,y = views(mem,f)
        a,b = ort.OrtValue.ortvalue_from_numpy(x), ort.OrtValue.ortvalue_from_numpy(y)
        io = s.io_binding()
        io.bind_ortvalue_input('mel',a)
        io.bind_ortvalue_output('audio_embeddings',b)
    conn.send((os.getpid(),f))
    seq = 0
    while True:
        req = conn.recv()
        if req is None:
            break
        seq += 1
        start = time.perf_counter_ns()
        if mem_name:
            require(seq == req, 'Sequence mismatch')
            s.run_with_iobinding(io)
            reply = seq
        else:
            reply = s.run(None, {'mel': req})[0]
        conn.send((reply,(time.perf_counter_ns()-start)*1e-6))
    if diagnostic:
        events = [e['args'] for e in read(s.end_profiling()) if e.get('args',{}).get('provider')]
        counts = Counter(e['op_name'] for e in events if e['provider']=='CPUExecutionProvider')
        require(any(e['provider']=='VitisAIExecutionProvider' for e in events), 'No NPU profile events')
        require(not set(counts)-{'Split','Concat','Mul','Add','Sub','Div','Slice','Reshape','Transpose'}, 'Unexpected CPU graph')
        durable(folder/'operators.json', dict(cpu=counts, providers=Counter(e['provider'] for e in events)))
    if mem_name:
        del io,a,b,s,x,y
        mem.close()
    conn.close()


def views(mem,f):
    import numpy as np
    return (np.ndarray((1,128,f),'<f4',mem.buf),
            np.ndarray((13*(f//100),2048),'<f4',mem.buf,offset=128*f*4))


def finish(proc,c):
    try:
        c.send(None)
    except OSError:
        pass
    c.close()
    proc.join(15)
    if proc.is_alive():
        proc.terminate()
        proc.join(15)
    require(proc.exitcode == 0, f'Worker {proc.pid} failed: {proc.exitcode}')


def npu(plan,d):
    import numpy as np
    from multiprocessing.shared_memory import SharedMemory
    from wide_gemm_probe import context
    from audit_encoder_lite12_preempt import parse_worker_xrt

    ctx = mp.get_context('spawn')
    models = {int(k): v for k,v in plan['models'].items()}
    inputs = {r['id']: [tensor(w) for w in r['windows']] for r in plan['cases']}
    calls, handles, buffers = Counter(), {}, {}

    def snapshot(label):
        context(d,label)
        return {f:parse_worker_xrt(d/(label+'.txt'), p.pid) for f,(p,c) in handles.items()}

    def check(label):
        current = snapshot(label)
        for f in models:
            require(current[f]-ready[f] == calls[f]*models[f]['commands'], f'XRT count mismatch {f}')
        return current

    def encode(x):
        f = x.shape[-1]
        calls[f] += 1
        c = handles[f][1]
        if f in buffers:
            np.copyto(buffers[f][0],x)
            c.send(calls[f])
        else:
            c.send(x)
        require(c.poll(60), 'NPU timeout')
        y,run_ms = c.recv()
        if f in buffers:
            require(y == calls[f], 'Mismatched reply')
            y = buffers[f][1].copy()
        return y,run_ms

    require('No hardware contexts running' in context(d,'before'), 'NPU busy')
    with ExitStack() as stack:
        start = time.perf_counter()
        for f,m in models.items():
            folder = d/str(f)
            folder.mkdir()
            mem = None
            if plan['shm']:
                mem = SharedMemory(create=True,size=(128*f+13*(f//100)*2048)*4)
                stack.callback(mem.unlink)
                stack.callback(mem.close)
                buffers[f] = views(mem,f)
                stack.callback(buffers.pop,f)
            c,other = ctx.Pipe()
            model = Path(m['model'])
            p = ctx.Process(target=shape_worker,args=(other,folder,f,model,mem.name if mem else None,plan['diagnostic']))
            p.start()
            stack.callback(finish,p,c)
            other.close()
            handles[f] = (p,c)
            require(c.poll(100) and c.recv()==(p.pid,f), 'NPU not ready')
        startup = time.perf_counter()-start
        ready = snapshot('ready')
        for f in models:
            x = next(x for xs in inputs.values() for x in xs if x.shape[-1]==f)
            warm = encode(x)[0]
            for _ in range(3):
                require(np.array_equal(warm,encode(x)[0]), 'NPU warmup drift')
        after_warm = check('warm')
        records = []
        before_formal = None
        for cid, windows in inputs.items():
            if before_formal is None and cid.startswith('A'):
                before_formal = check('before-formal')
            t = time.perf_counter_ns()
            parts = [encode(x) for x in windows]
            y = np.concatenate([part[0] for part in parts])
            ms = (time.perf_counter_ns()-t)*1e-6
            require(np.isfinite(y).all() and y.dtype==np.float32, 'Invalid NPU output')
            y.tofile(d/(cid+'.f32'))
            records.append(dict(id=cid,total_ms=ms,session_ms=sum(part[1] for part in parts)))
        end = check('end')
    require('No hardware contexts running' in context(d,'released'), 'Residual NPU context')
    durable(d/'timing.json',dict(calls=records,startup_s=startup,
                                 check_xrt={f:before_formal[f]-after_warm[f] for f in end},
                                 formal_xrt={f:end[f]-before_formal[f] for f in end}))


def metrics(y,ref):
    import numpy as np
    a,b = y.astype('float64'),ref.astype('float64')
    require(np.isfinite(a).all() and np.isfinite(b).all() and np.linalg.norm(b)>0, 'Invalid reference')
    return dict(relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                cosine=float(a@b/max(1e-300,np.linalg.norm(a)*np.linalg.norm(b))),
                max_abs=float(np.abs(a-b).max()))


def compare(plan,d):
    import numpy as np
    rows = []
    for r in plan['cases']:
        cid = r['id']
        data = {k:np.fromfile(r[k],'<f4') for k in ('cpu','gpu','npu')}
        require(all(a.size==sum(w['frames']//100*13*2048 for w in r['windows']) for a in data.values()), 'Length')
        rows.append(dict(id=cid, npu_cpu=metrics(data['npu'],data['cpu']),
                         npu_gpu=metrics(data['npu'],data['gpu']), gpu_cpu=metrics(data['gpu'],data['cpu'])))
    durable(d/'metrics.json',rows)


def component(plan,d):
    from run_encoder_precision import run_component, summarize
    selected = plan['cases']
    if plan['cid']=='summary':
        summarize(d.parent,plan['variants'],selected=selected)
    else:
        run_component(d.parent,d,plan['cid'],plan['variants'],cpu=plan['cpu'],selected=selected)


if __name__ == '__main__':
    if not __debug__ or os.environ.get('AISHELL_RETEST_CHILD') != '1':
        sys.exit('Use run_encoder_aishell.py')
    folder = Path(sys.argv[2])
    {'npu':npu,'cpu':cpu,'compare':compare,'component':component}[sys.argv[1]](read(folder/'request.json'),folder)
