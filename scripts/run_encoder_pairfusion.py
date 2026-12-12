"""Bounded adjacent-block compilation and saved-input screening on the NPU."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha
from run_encoder_c1 import guarded
from run_encoder_real_mel import ENCODERS

GIB = 1024**3
BASE = ROOT / 'results/encoder-pairfusion'
PLAN = ROOT / 'experiments/encoder-pairfusion/plan.json'
IMPROVED = ROOT / 'results/encoder-optcall/20261212T091614Z-66510e'


def read(path):
    return json.loads(Path(path).read_text())


def limits(space):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS, (space*GIB, space*GIB))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.update(THESIS_C1_SUPERVISED='1', THESIS_EXPERIMENT_AS_GIB=str(space),
                     OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                     PYTHONPATH=str(ROOT/'scripts'))


def metric(a, b):
    import numpy as np
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    x, y = a.astype('float64'), b.astype('float64')
    delta = x-y
    return dict(max_abs=float(abs(delta).max()), mean_abs=float(abs(delta).mean()),
                relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(y), 1e-30)),
                absolute_l2=float(np.linalg.norm(delta)), reference_l2=float(np.linalg.norm(y)),
                actual_l2=float(np.linalg.norm(x)),
                cosine=float((x.ravel()@y.ravel())/max(np.linalg.norm(x)*np.linalg.norm(y), 1e-30)))


def save(path, value):
    value.astype('<f4').tofile(path)
    return {'path': str(path), 'sha256': sha(path), 'shape': list(value.shape)}


def cpu_session(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def prepare(directory):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper
    from wide_gemm_probe import make_model
    limits(6)
    run = read(directory/'launch.json')
    frames, start, count = run['frames'], run['start'], run.get('count',2)
    tokens = frames//100*13
    source = ENCODERS[frames]
    e = read(source/'evidence.json')
    stage = Path(e.get('source_directory', ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'))
    names = [f'block{n:02d}' for n in range(start,start+count)]
    models = [onnx.load(stage/'models'/name/'model.onnx') for name in names]
    assert all(a.graph.output[0].name==b.graph.input[0].name for a,b in zip(models,models[1:]))
    tensors, digest = {}, {}
    for model in models:
        for tensor in model.graph.initializer:
            data = tensor.SerializeToString()
            if tensor.name in tensors:
                assert data == tensors[tensor.name].SerializeToString()
            tensors[tensor.name] = tensor
            if tensor.name.startswith('a.blk.'):
                digest[tensor.name] = hashlib.sha256(numpy_helper.to_array(tensor).tobytes()).hexdigest()
    graph = helper.make_graph([n for model in models for n in model.graph.node], 'adjacent_blocks',
        [models[0].graph.input[0]], [models[-1].graph.output[0]], list(tensors.values()))
    original = helper.make_model(graph, opset_imports=list(models[0].opset_import))
    original.ir_version = 9
    original = onnx.shape_inference.infer_shapes(original, strict_mode=True)
    onnx.save_model(original, directory/'original.onnx')
    revised = make_model(original, 'tile1024x512-heads3d')
    onnx.save_model(revised, directory/'model.onnx')
    onnx.checker.check_model(str(directory/'model.onnx'), full_check=True)
    # Verify each parameter tile and compare only after preserving both complete attentions.
    parts = [cpu_session(stage/'models'/n/'model.onnx') for n in names]
    fused, lower = cpu_session(directory/'original.onnx'), cpu_session(directory/'model.onnx')
    cases = []
    for label in ('zero', 'random'):
        for kind in ('reference', 'chain'):
            p = stage/names[0]/'run'/(label+'_'+kind+'.input.f32')
            cases.append((label+'_'+kind, np.fromfile(p, '<f4').reshape(tokens,1024), str(p)))
    rng = np.random.default_rng(72115)
    cases.append(('independent', rng.integers(-63,64,(tokens,1024)).astype('float32')/64, None))
    rows = []
    for name, x, source_path in cases:
        y = x
        for session in parts:
            y = session.run(None, {session.get_inputs()[0].name:y})[0]
        a = fused.run(None, {fused.get_inputs()[0].name:x})[0]
        b = lower.run(None, {lower.get_inputs()[0].name:x})[0]
        checks = [metric(a,y), metric(b,y)]
        assert all(v['max_abs']<=1e-4 and v['mean_abs']<=1e-5 and v['relative_l2']<=1e-4 for v in checks)
        rows.append({'name':name,'input':save(directory/(name+'.input.f32'),x),
                     'expected':save(directory/(name+'.expected.f32'),y), 'source':source_path,
                     'cpu_checks':checks})
    del parts, fused, lower
    values = {v.name:[x.dim_value for x in v.type.tensor_type.shape.dim]
              for v in list(original.graph.value_info)+list(original.graph.input)+list(original.graph.output)}
    attention = [dict(op=n.op_type, inputs=[values.get(k) for k in n.input], output=values[n.output[0]])
                 for n in original.graph.node if n.op_type in ('MatMul','Softmax')]
    assert len(attention)==3*count and all(v['output'][0]==16 for v in attention)
    durable(directory/'prepared.json', {'status':'passed_cpu_semantics','frames':frames,'start':start,'count':count,
        'tokens':tokens, 'source_stages':str(stage), 'original_models':[{ 'path':str(stage/'models'/n/'model.onnx'),
        'sha256':sha(stage/'models'/n/'model.onnx')} for n in names], 'parameters':digest,
        'attention':attention, 'model_sha256':sha(directory/'model.onnx'),
        'original_sha256':sha(directory/'original.onnx'), 'input':original.graph.input[0].name,
        'output':original.graph.output[0].name, 'cases':rows,
        'graph_nodes':len(revised.graph.node), 'source_parts':[str(source/'parts'/n/'context.onnx') for n in names]})


def npu_session(path, folder, config=None, export=False, profile=False):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    options.enable_profiling=profile
    options.profile_file_prefix=str(folder/'profile')
    if export:
        options.add_session_config_entry('ep.context_enable','1')
        options.add_session_config_entry('ep.context_file_path',str(folder/'context.onnx'))
        options.add_session_config_entry('ep.context_embed_mode','0')
    provider={'cache_dir':str(folder)}
    if config:
        provider.update(config_file=str(config), cache_key='compiled',enable_cache_file_io_in_mem='0')
    class Strict(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            assert providers and 'VitisAIExecutionProvider' in providers, 'CPU retry refused'
            return super().set_providers(providers, provider_options)
    session=Strict(str(path),sess_options=options,providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
                   provider_options=[provider,{}])
    session.disable_fallback()
    return session


def counter(directory, label):
    from wide_gemm_probe import context
    data=context(directory,label)
    values=[tuple(map(int,x)) for x in re.findall(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',data)]
    assert values and all(a==b for a,b in values)
    return {'submitted':sum(a for a,b in values),'completed':sum(b for a,b in values)}


def execute(directory):
    import numpy as np
    limits(12)
    from wide_gemm_probe import context
    p=read(directory/'prepared.json')
    assert p['status']=='passed_cpu_semantics' and sha(directory/'model.onnx')==p['model_sha256']
    assert 'No hardware contexts running' in context(directory,'before')
    conf={'passes':[{'name':'init','plugin':'vaip-pass_init'}, {'name':'vaiml_partition','plugin':'vaip-pass_vaiml_partition',
        'vaiml_config':{'optimize_level':1,'preferred_data_storage':'auto'}}],
        'target':'VAIML','targets':[{'name':'VAIML','pass':['init','vaiml_partition']}]}
    durable(directory/'ep-config.json',conf)
    os.environ['XLNX_ONNX_EP_REPORT_FILE']='operator_assignment.json'
    report={'status':'compiling','cases':{},'frames':p['frames'],'start':p['start']}
    durable(directory/'evidence.json',report)
    s=npu_session(directory/'model.onnx',directory,directory/'ep-config.json',export=True,profile=True)
    counts=Counter()
    for f in directory.glob('compiled/**/operator_assignment.json'):
        counts.update({x['name']:int(x['nodeNum']) for x in read(f)['deviceStat']})
    report['assignment']=dict(counts)
    durable(directory/'evidence.json',report)
    assert counts['VAIML']>0 and counts['CPU']==0, 'Model arithmetic assigned to CPU'
    for c in p['cases']:
        x=np.fromfile(c['input']['path'],'<f4').reshape(c['input']['shape'])
        expected=np.fromfile(c['expected']['path'],'<f4').reshape(c['expected']['shape'])
        assert sha(c['input']['path'])==c['input']['sha256']
        runs=[]
        for i in range(3):
            value=s.run(None,{p['input']:x})[0]
            assert np.isfinite(value).all() and value.shape==expected.shape
            assert not np.any(np.all(value==0,1)&np.any(expected!=0,1))
            assert not np.any(np.all(value==0,0)&np.any(expected!=0,0))
            if runs: assert value.tobytes()==Path(runs[0]['path']).read_bytes()
            runs.append(save(directory/(c['name']+f'.{i}.output.f32'),value))
        report['cases'][c['name']]={'runs':runs,'vs_cpu':metric(value,expected)}
        durable(directory/'evidence.json',report)
    profile=Path(s.end_profiling())
    events=read(profile)
    providers=Counter(e['args']['provider'] for e in events if e.get('args',{}).get('provider'))
    assert providers=={'VitisAIExecutionProvider':15}
    report.update(xrt=counter(directory,'after'),profile=str(profile),providers=dict(providers))
    assert report['xrt']['completed']==15
    report.update(status='executed_pair_numeric_checks', model_sha256=sha(directory/'model.onnx'), all_npu=True)
    durable(directory/'evidence.json',report)
    del s
    gc.collect()
    if read(directory/'launch.json').get('skip_screen'):
        assert 'No hardware contexts running' in context(directory,'cleanup')
        return
    return screen(directory)


def baseline_pair(directory, target):
    """Repackage unchanged native component payloads from a valid full context archive."""
    import onnx
    from onnx import helper
    p=read(directory/'prepared.json')
    source=IMPROVED/'prepared/models'/str(p['frames'])
    model=onnx.load(source/'encoder.onnx',load_external_data=False)
    original=[n for n in model.graph.node if n.op_type=='EPContext']
    offset=p['frames']//100+p['start'];count=p.get('count',2)
    picked=copy.deepcopy(original[offset:offset+count])
    with tarfile.open(source/'encoder_contexts.bin') as archive:
        package=json.load(archive.extractfile('context.json'))
    defs=copy.deepcopy(package['metaDef'][offset:offset+count])
    compiled=target/'compiled';compiled.mkdir()
    native_names=[f'block{x:02d}' for x in range(p['start'],p['start']+count)]
    for name in native_names:shutil.copytree(source/'compiled'/name,compiled/name)
    info=read(source/'compiled/flexml_info.json')
    info['subgraphs']=[v for v in info['subgraphs'] if v['name'] in native_names]
    info['binaries']=[v for v in info['binaries'] if v['name'].split('/')[0] in native_names]
    info['num_subgraphs']=len(info['subgraphs']);info['num_device_binaries']=len(info['binaries'])
    durable(compiled/'flexml_info.json',info)
    shapes=read(source/'compiled/partition_io_shapes.json')
    durable(compiled/'partition_io_shapes.json',{k:{n:v for n,v in values.items() if n in native_names} for k,values in shapes.items()})
    lines=(source/'compiled/gops.csv').read_text().splitlines()
    (compiled/'gops.csv').write_text(lines[0]+'\n'+'\n'.join(x for x in lines[1:] if x.split('/')[0] in native_names)+'\n')
    for i,(node,meta) in enumerate(zip(picked,defs)):
        meta['id']=f'vaiml_par_{i}'
        meta['vaimlParam'].update(vaimlModelPath=str(compiled/native_names[i]),vaimlUnarchivePath=str(compiled),subgraphName=native_names[i])
        for a in node.attribute:
            if a.name=='index':a.i=i
            elif a.name=='main_context':a.i=int(i==0)
            elif a.name=='ep_cache_context':a.s=b'baseline.bin'
            elif a.name=='log_dir':a.s=str(compiled).encode()
    graph=helper.make_graph(picked,'two_cached_blocks',
        [helper.make_tensor_value_info(p['input'],onnx.TensorProto.FLOAT,[p['tokens'],1024])],
        [helper.make_tensor_value_info(p['output'],onnx.TensorProto.FLOAT,[p['tokens'],1024])],
        value_info=[helper.make_tensor_value_info(n.output[0],onnx.TensorProto.FLOAT,[p['tokens'],1024]) for n in picked[:-1]])
    proto=helper.make_model(graph,opset_imports=list(model.opset_import));proto.ir_version=model.ir_version
    onnx.save_model(proto,target/'context.onnx')
    package['metaDef']=defs
    package['config']['cacheDir']=str(target)
    (compiled/'original-model-signature.txt').write_text(hashlib.md5((target/'context.onnx').read_bytes()).hexdigest())
    (compiled/'original-info-signature.txt').write_text(hashlib.md5(f'float32:{p["tokens"]},1024->{p["tokens"]},1024'.encode()).hexdigest())
    durable(compiled/'subgraphs_cache.json',package)
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    subprocess.run([str(tool),'-m',str(compiled),'-c',str(compiled/'compiled.rai'),'-d','0'],check=True)
    data=json.dumps(package).encode()
    with tarfile.open(target/'baseline.bin','w') as archive:
        info=tarfile.TarInfo('context.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
        archive.add(compiled/'compiled.rai',arcname='compiled.rai',recursive=False)
    durable(target/'lineage.json',{'source':str(source),'source_model_sha256':sha(source/'encoder.onnx'),
        'source_rai_sha256':sha(source/'compiled/compiled.rai'),'meta_indices':list(range(offset,offset+count)),
        'unmodified_native_payloads':True,'contexts':count})
    return target/'context.onnx'


def screen(directory):
    import numpy as np
    limits(12)
    from wide_gemm_probe import context
    p=read(directory/'prepared.json')
    report=read(directory/'evidence.json')
    assert len(report['cases'])==5 and report['assignment'].get('CPU',0)==0
    assert 'No hardware contexts running' in context(directory,'screen-before')
    # Keep each backend in its own process because the dispatcher shares session state.
    folder=directory/('screen-'+uuid.uuid4().hex[:6]);folder.mkdir()
    f=folder/'baseline';f.mkdir();baseline_pair(directory,f)
    (folder/'candidate').mkdir()
    from multiprocessing.connection import Connection
    processes={};connections={};logs=[]
    for label in ('baseline','candidate'):
        parent,child=socket.socketpair()
        log=(folder/(label+'.log')).open('wb');logs.append(log)
        cmd=[sys.executable,'-B',Path(__file__),'screen-worker',directory,'--screen-dir',folder,'--backend',label,'--fd',str(child.fileno())]
        processes[label]=subprocess.Popen(list(map(str,cmd)),pass_fds=(child.fileno(),),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        child.close();connections[label]=Connection(parent.detach())
        assert connections[label].recv()['status']=='ready'
    sequences=Counter()
    def call(label,x):
        rid=f'{label}-{sequences[label]}';sequences[label]+=1
        connections[label].send(('run',rid,x))
        return connections[label].recv()
    arrays={c['name']:np.fromfile(c['input']['path'],'<f4').reshape(c['input']['shape']) for c in p['cases']}
    worker_evidence={};records=[]
    try:
        for label in ('baseline','candidate'):
            for i in range(4):call(label,arrays['random_chain'])
        for round_id,labels in [(1,('baseline','candidate')),(2,('candidate','baseline'))]:
            for label in labels:
                for c in p['cases']:
                    for i in range(10):
                        t=time.perf_counter_ns();y=call(label,arrays[c['name']]);ns=time.perf_counter_ns()-t
                        if i==0:save(folder/(label+'.'+c['name']+f'.r{round_id}.f32'),y)
                        if label=='candidate':assert y.tobytes()==Path(report['cases'][c['name']]['runs'][0]['path']).read_bytes()
                        if label=='baseline' and c['name'].endswith('_chain'):
                            old=Path(p['source_stages'])/f'block{p["start"]+p.get("count",2)-1:02d}'/'run'/(c['name']+'.output.f32')
                            assert y.tobytes()==old.read_bytes(), 'Baseline subgraph identity changed'
                        records.append({'round':round_id,'backend':label,'case':c['name'],'iteration':i,'ms':ns/1e6})
        for label,c in connections.items():
            c.send(('finish',));worker_evidence[label]=c.recv()
    finally:
        for c in connections.values():c.close()
        for process in processes.values():
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=10)
        for log in logs:log.close()
    assert all(x.returncode==0 for x in processes.values())
    xrt={k:sum(v['xrt'][k] for v in worker_evidence.values()) for k in ('submitted','completed')}
    report.update(screen_records=records,screen_xrt=xrt,screen_workers=worker_evidence,
        status='executed_pair_probe',all_npu=True,model_sha256=sha(directory/'model.onnx'),
        portable_model_sha256=sha(directory/'context.onnx'))
    means={label:float(np.mean([r['ms'] for r in records if r['backend']==label])) for label in ('baseline','candidate')}
    report['screen_mean_ms']=means
    assert report['screen_xrt']['completed']==104*(p.get('count',2)+1)
    report['screen_directory']=str(folder)
    report['screen_scope']='Isolated workers: two EPContext baseline vs fused one-node session, same synthetic inputs and ABBA; IPC included; not complete Encoder performance'
    durable(directory/'evidence.json',report)
    gc.collect()
    assert 'No hardware contexts running' in context(directory,'cleanup')


def screen_worker(directory,folder,label,fd):
    import numpy as np
    from multiprocessing.connection import Connection
    limits(12)
    own=folder/label
    path=own/'context.onnx' if label=='baseline' else directory/'context.onnx'
    session=npu_session(path,own)
    connection=Connection(fd);events=[]
    connection.send({'status':'ready','pid':os.getpid()})
    try:
        while True:
            message=connection.recv()
            if message[0]=='finish':
                result={'pid':os.getpid(),'events':events,'xrt':counter(own,'screen-after')}
                count=read(directory/'prepared.json').get('count',2)
                assert result['xrt']['completed']==len(events)*(count if label=='baseline' else 1)
                durable(own/'events.json',result);connection.send(result);break
            _,rid,x=message
            t=time.perf_counter_ns();y=session.run(None,{session.get_inputs()[0].name:x})[0];ns=time.perf_counter_ns()-t
            connection.send(y)
            events.append({'request_id':rid,'session_run_ms':ns/1e6})
    finally:connection.close()


def worker(directory):
    limits(12)
    state={'status':'waiting_for_lock','completed':[],'services_before':model_processes()}
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert available()>=16*GIB and not state['services_before']
            state['status']='running'
            runtime=asset(load_config(),'npu_runtime_root')
            for action,space,rss,seconds in [('prepare',6,4,240),('execute',12,8,480)]:
                target=directory/action;target.mkdir()
                cmd=[runtime/('venv' if action=='prepare' else 'ryzen-1.9.0-venv')/'bin/python','-B',directory/'runner.py',action,directory]
                if action=='execute':cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',*cmd]
                result=guarded(['prlimit','--as='+str(space*GIB),'--core=0',*cmd],target,
                    {'memory_enforcement':'Per-process AS and aggregate sampled descendant RSS; no hard RSS/cgroup claim',
                     'host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':seconds})
                assert result['exit_code']==0, action+' failed'
                state['completed'].append(action)
                durable(directory/'result.json',state)
            state['status']='completed'
    except BaseException as exc:
        traceback.print_exc()
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state['services_after']=model_processes()
        state['services_unchanged']=state['services_before']==state['services_after']
        durable(directory/'result.json',state)
    return 0 if state['status']=='completed' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['launch','worker','prepare','execute','screen','resume-screen','screen-worker'])
    parser.add_argument('directory',nargs='?',type=Path)
    parser.add_argument('--frames',type=int,default=800,choices=[400,500,700,800])
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--count',type=int,default=2,choices=[2,4])
    parser.add_argument('--backend',choices=['baseline','candidate'])
    parser.add_argument('--fd',type=int)
    parser.add_argument('--screen-dir',type=Path)
    a=parser.parse_args()
    os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert 0<=a.start<=24-a.count and a.start%a.count==0 and available()>=16*GIB and not model_processes()
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        d=BASE/tag;d.mkdir(parents=True)
        shutil.copyfile(__file__,d/'runner.py');shutil.copyfile(PLAN,d/'plan.json')
        durable(d/'launch.json',{'frames':a.frames,'start':a.start,'count':a.count,'runner_sha256':sha(d/'runner.py'),
            'plan_sha256':sha(d/'plan.json'),'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
             'timeout','--signal=TERM','3600s','python3','-B',d/'runner.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','encoder-pairfusion','-f','/dev/null','new-session','-d','-s','pair-'+tag,shell],check=True)
        print(d)
    elif a.action=='worker':return worker(a.directory.resolve())
    elif a.action=='screen-worker':return screen_worker(a.directory,a.screen_dir,a.backend,a.fd)
    elif a.action=='resume-screen':
        d=a.directory.resolve();limits(12)
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert available()>=16*GIB and not model_processes()
            folder=d/('recovery-'+uuid.uuid4().hex[:6]);folder.mkdir()
            shutil.copyfile(__file__,folder/'runner.py')
            runtime=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
            cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime,'-B',folder/'runner.py','screen',d]
            result=guarded(cmd,folder,{'memory_enforcement':'12GiB per-process AS; 8GiB aggregate sampled RSS',
                'host_reserve_gib':8,'rss_stop_gib':8,'child_timeout_s':240})
            durable(folder/'result.json',{'exit_code':result['exit_code'],'new_compilation':False})
            return result['exit_code']
    else:
        assert a.directory.resolve().is_relative_to(BASE.resolve())
        return {'prepare':prepare,'execute':execute,'screen':screen}[a.action](a.directory.resolve())


if __name__=='__main__':sys.exit(main())
