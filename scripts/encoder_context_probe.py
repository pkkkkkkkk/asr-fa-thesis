"""Test whether this SDK can load multiple compiled EPContexts in one graph."""
import argparse
import copy
from datetime import datetime,timezone
import fcntl
import gc
import io
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tarfile
import uuid
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import available,durable,LOCK,model_processes,sha
from run_encoder_c1 import guarded

BASE=ROOT/'results/encoder-context-single'
GIB=1024**3

def compute(directory):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper as h
    from wide_gemm_probe import context
    source=ROOT/'results/wide-gemm/20261211T025724Z-23566d-identity-split512'
    shutil.copytree(source/'compiled',directory/'compiled')
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    options.add_session_config_entry('ep.context_enable','1')
    options.add_session_config_entry('ep.context_file_path',str(directory/'unit_ctx.onnx'))
    options.add_session_config_entry('ep.context_embed_mode','0')
    provider={'config_file':str(source/'ep-config.json'),'cache_dir':str(directory),'cache_key':'compiled',
              'enable_cache_file_io_in_mem':'0'}
    class StrictSession(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    assert 'No hardware contexts running' in context(directory,'contexts-before')
    session=StrictSession(str(source/'model.onnx'),sess_options=options,providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
                          provider_options=[provider,{}])
    session.disable_fallback()
    x=np.random.default_rng(72115).integers(-63,64,size=(128,1024)).astype(np.float32)/64
    assert np.array_equal(session.run(None,{'x':x})[0],x)
    del session;gc.collect()
    proto=onnx.load(directory/'unit_ctx.onnx',load_external_data=False)
    assert len(proto.graph.node)==1 and proto.graph.node[0].op_type=='EPContext'
    cache_name=next(a.s.decode() for a in proto.graph.node[0].attribute if a.name=='ep_cache_context')
    with tarfile.open(directory/cache_name) as archive:
        context_member=next(m.name for m in archive.getmembers() if m.name=='context.json' or m.name.endswith('/context.json'))
        package=json.load(archive.extractfile(context_member))
        assert len(package['metaDef'])==1
    extracted=directory/'extracted';extracted.mkdir()
    tool=asset(load_config(),'npu_runtime_root')/'bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils'
    subprocess.run([str(tool),'-m',str(extracted),'-c',str(source/'compiled/compiled.rai'),'-d','1'],check=True)
    definitions=[]
    for i in range(2):
        definition=copy.deepcopy(package['metaDef'][0])
        definition['id']=f'vaiml_par_{i}'
        definition['inputs']=['x' if i==0 else 'middle']
        definition['outputs']=['middle' if i==0 else 'y']
        definition['vaimlParam']['vaimlModelPath']=str(extracted/'vaiml_par_0')
        definition['vaimlParam']['vaimlUnarchivePath']=str(extracted)
        definitions.append(definition)
    package['metaDef']=definitions
    package['cacheFiles']=['context.json']
    data=json.dumps(package).encode()
    with tarfile.open(directory/'combined.bin','w') as archive:
        info=tarfile.TarInfo('context.json');info.size=len(data)
        archive.addfile(info,io.BytesIO(data))
    nodes=[]
    for i in range(2):
        node=copy.deepcopy(proto.graph.node[0]);node.name=f'context{i}'
        node.input[0]='x' if i==0 else 'middle';node.output[0]='middle' if i==0 else 'y'
        for a in node.attribute:
            if a.name=='ep_cache_context':
                a.s=b'combined.bin'
            elif a.name=='main_context':a.i=1 if i==0 else 0
            elif a.name=='index':a.i=i
            elif a.name=='partition_name':a.s=node.name.encode()
            elif a.name=='cache_file_use_cache_key_prefix':a.i=0
        nodes.append(node)
    middle=copy.deepcopy(proto.graph.output[0]);middle.name='middle'
    merged=h.make_model(h.make_graph(nodes,'two_contexts',list(proto.graph.input),list(proto.graph.output),
                                    value_info=[middle]),
                        opset_imports=list(proto.opset_import))
    merged.ir_version=proto.ir_version
    onnx.save_model(merged,directory/'two_contexts.onnx')
    onnx.checker.check_model(str(directory/'two_contexts.onnx'))
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    options.enable_profiling=True;options.profile_file_prefix=str(directory/'profile')
    provider={'cache_dir':str(directory/'runtime')}
    session=StrictSession(str(directory/'two_contexts.onnx'),sess_options=options,
        providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[provider,{}])
    session.disable_fallback()
    report={'status':'running','model_sha256':sha(directory/'two_contexts.onnx'),'cases':{}}
    durable(directory/'evidence.json',report)
    for label,data in [('zero',np.zeros_like(x)),('pattern',x),('independent',x[::-1].copy())]:
        for repeat in range(3):
            out=session.run(None,{'x':data})[0]
            assert out.shape==data.shape and np.array_equal(out,data)
        out.astype('<f4').tofile(directory/(label+'.output.f32'))
        report['cases'][label]={'exact':True,'repeats':3}
        durable(directory/'evidence.json',report)
    profile=json.loads(Path(session.end_profiling()).read_text())
    providers=sorted({v['args']['provider'] for v in profile if v.get('args',{}).get('provider')})
    trace=context(directory,'contexts-after')
    counters=[tuple(map(int,m.groups())) for m in re.finditer(
        r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
    assert counters and all(a==b for a,b in counters) and sum(b for a,b in counters)>=18
    assert providers==['VitisAIExecutionProvider']
    report.update(status='passed_two_context_single_session',kernel_providers=providers,
                  device_contexts=len(counters),xrt_completed=sum(b for a,b in counters))
    durable(directory/'evidence.json',report)

def worker(directory):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    policy={'memory_enforcement':'6GiB address space per process, 4GiB sampled tree RSS',
            'host_reserve_gib':4,'rss_stop_gib':4,'child_timeout_s':540}
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert not model_processes() and available()>=10*GIB
        npu=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
        cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',npu,'-B',
             directory/'runner.py','compute',directory]
        res=guarded(cmd,directory,policy)
        durable(directory/'result.json',{'child_exit':res['exit_code'],'remaining':res['remaining_processes']})
        return res['exit_code']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('launch','worker','compute'))
    parser.add_argument('directory',nargs='?',type=Path);args=parser.parse_args();os.umask(0o077)
    if args.action=='launch':
        folder=BASE/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])
        folder.mkdir(parents=True);shutil.copyfile(__file__,folder/'runner.py')
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'timeout','--signal=TERM','600s','python3','-B',folder/'runner.py','worker',folder]
        shell='cd '+shlex.quote(str(folder))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-context-single','-f','/dev/null','new-session','-d','-s','unit',shell],check=True)
        print(folder)
    elif args.action=='worker':
        def interrupted(signum,frame):raise InterruptedError(signum)
        import signal
        signal.signal(signal.SIGTERM,interrupted)
        sys.exit(worker(args.directory))
    else:compute(args.directory)
