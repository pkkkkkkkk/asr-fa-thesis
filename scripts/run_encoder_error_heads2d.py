"""Independent block23 two-dimensional weighted-V diagnostic; twelve NPU forwards."""
import argparse,fcntl,gc,json,os,re,resource,shlex,shutil,signal,subprocess,sys,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import LOCK,available,durable,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_error_counterfactual import metric,load
SOURCE=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'
CPU_TAPS=ROOT/'results/encoder-error/nodes-20261212T024746Z-534ba8'
GIB=1024**3
TAPS={'v688':[104,1024]}
def read(p):return json.loads(Path(p).read_text())
def limits(gib):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(gib*GIB,gib*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB=str(gib),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
def save(p,x):
    with Path(p).open('wb') as stream:x.astype('<f4').tofile(stream);stream.flush();os.fsync(stream.fileno())
    return {'path':str(Path(p).relative_to(ROOT)),'sha256':sha(p),'shape':list(x.shape),'dtype':'<f4'}
def gate(a,b):
    m=metric(a,b);assert m['max_abs']<=1e-4 and m['mean_abs']<=1e-5 and m['relative_l2']<=1e-4,m
    return m
def cpusession(p):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
    return ort.InferenceSession(p,o,providers=['CPUExecutionProvider'])
def prepare(d):
    import onnx
    from wide_gemm_probe import make_model
    limits(6);source=SOURCE/'models/block23/model.onnx';original=onnx.load(source);model=make_model(original,'tile1024x512-heads')
    inferred=onnx.shape_inference.infer_shapes(model,strict_mode=True);infos={v.name:v for v in [*inferred.graph.input,*inferred.graph.value_info,*inferred.graph.output]}
    assert model.graph.output[0].name=='v699'
    for name,shape in TAPS.items():
        assert [v.dim_value for v in infos[name].type.tensor_type.shape.dim]==shape;model.graph.output.append(infos[name])
    onnx.save_model(model,d/'model.onnx');onnx.checker.check_model(str(d/'model.onnx'),full_check=True)
    # Exact source-node mapping proof, independent of the newly augmented lowering.
    import numpy as np
    from onnx import helper as h,numpy_helper as nh
    producer={out:n for n in original.graph.node for out in n.output}
    reshape=producer['v688'];transpose=producer[reshape.input[0]]
    assert reshape.op_type=='Reshape' and transpose.op_type=='Transpose' and transpose.input[0]=='v686'
    assert {a.name:h.get_attribute_value(a) for a in transpose.attribute}=={'perm':[1,0,2]}
    target_shape=nh.to_array(next(v for v in original.graph.initializer if v.name==reshape.input[1])).tolist()
    assert target_shape==[-1,1024]
    mapping=[]
    for case in ('zero','random'):
        for kind in ('reference','chain'):
            flat=load(CPU_TAPS/('block23.'+case+'.'+kind+'.v688.f32'),(104,1024))
            headed=load(CPU_TAPS/('block23.'+case+'.'+kind+'.v686.f32'),(16,104,64))
            assert flat.reshape(104,16,64).transpose(1,0,2).tobytes()==headed.tobytes()
            mapping.append({'case':case,'input_kind':kind,'bitwise_equal':True})
    durable(d/'head-mapping-proof.json',{'schema_version':1,'source_model_sha256':sha(source),'source_nodes':{'v687':str(transpose),'v688':str(reshape)},'target_shape':target_shape,'inverse_mapping':'v688.reshape(104,16,64).transpose(1,0,2) == v686','cpu_saved_tensor_checks':mapping,'head_axis':0,'mapped_shape':[16,104,64]})
    plain=cpusession(str(source));diag=cpusession(str(d/'model.onnx'));cases=[]
    for case in ('zero','random'):
        for kind in ('reference','chain'):
            name=case+'_'+kind;p=SOURCE/'block23/run'/(name+'.input.f32');x=load(p,(104,1024));saved=load(SOURCE/'block23/run'/(name+'.expected.f32'),(104,1024))
            ref=plain.run(None,{plain.get_inputs()[0].name:x})[0];values=diag.run(None,{diag.get_inputs()[0].name:x});checks={'plain_vs_saved':gate(ref,saved),'diag_main_vs_plain':gate(values[0],ref)}
            inp=save(d/(name+'.input.f32'),x);assert inp['sha256']==sha(p);expected={}
            for output,value in zip(diag.get_outputs(),values):
                key=output.name
                if key in TAPS:checks[key]=gate(value,load(CPU_TAPS/('block23.'+case+'.'+kind+'.'+key+'.f32'),TAPS[key]))
                expected[key]=save(d/(name+'.'+key+'.expected.f32'),ref if key=='v699' else value)
            old=SOURCE/'block23/run'/(name+'.output.f32')
            cases.append({'name':name,'case':case,'input_kind':kind,'input':inp,'source_input_path':str(p.relative_to(ROOT)),'source_input_sha256':sha(p),'expected':expected,'original_npu_main':{'path':str(old.relative_to(ROOT)),'sha256':sha(old),'shape':[104,1024],'dtype':'<f4'},'semantic_checks':checks})
    durable(d/'prepared.json',{'schema_version':1,'status':'passed_cpu_semantic_checks','source_model_sha256':sha(source),'graph_sha256':sha(d/'model.onnx'),'main_output':'v699','tap_shapes':TAPS,'input_shape':[104,1024],'frames':800,'cases':cases,'cpu_placement':'CPUExecutionProvider only','gate':{'max_abs':1e-4,'mean_abs':1e-5,'relative_l2':1e-4}})
    print('passed_cpu_semantic_checks')
def compute(d):
    import numpy as np
    import onnxruntime as ort
    from wide_gemm_probe import context
    limits(12);p=read(d/'prepared.json');assert p['status']=='passed_cpu_semantic_checks' and sha(d/'model.onnx')==p['graph_sha256']
    assert 'No hardware contexts running' in context(d,'contexts-before')
    config={'passes':[{'name':'init','plugin':'vaip-pass_init'},{'name':'vaiml_partition','plugin':'vaip-pass_vaiml_partition','vaiml_config':{'optimize_level':1,'preferred_data_storage':'auto'}}],'target':'VAIML','targets':[{'name':'VAIML','pass':['init','vaiml_partition']}]}
    durable(d/'ep-config.json',config);os.environ['XLNX_ONNX_EP_REPORT_FILE']='operator_assignment.json'
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.enable_profiling=True;o.profile_file_prefix=str(d/'profile')
    report={'schema_version':1,'status':'compiling','diagnostic_only':True,'stage':'block23','frames':800,'graph_sha256':p['graph_sha256'],'source_model_sha256':p['source_model_sha256'],'main_output':'v699','taps':TAPS,'expected_call_count':12,'process_pid':os.getpid(),'ort_version':ort.__version__,'cases':{},'original_deployment_unchanged':True,'numerical_acceptance':'pending','quality_evaluated':False}
    durable(d/'diagnostic.json',report)
    class Strict(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('Refusing CPU-only retry')
            return super().set_providers(providers,provider_options)
    session=None
    try:
        session=Strict(str(d/'model.onnx'),o,providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[{'config_file':str(d/'ep-config.json'),'cache_dir':str(d),'cache_key':'compiled','enable_cache_file_io_in_mem':'0'},{}]);session.disable_fallback();counts={}
        for file in d.rglob('operator_assignment.json'):
            for dev in read(file).get('deviceStat',[]):counts[dev['name']]=counts.get(dev['name'],0)+int(dev['nodeNum'])
        report.update(assignment=counts,session_providers=session.get_providers());durable(d/'diagnostic.json',report)
        if not counts.get('VAIML',0):raise RuntimeError('No VAIML assignment after diagnostic compile; no inference attempted')
        report['status']='executing';durable(d/'diagnostic.json',report)
        names=[v.name for v in session.get_outputs()];assert names==['v699',*TAPS]
        for c in p['cases']:
            x=load(ROOT/c['input']['path'],(104,1024));assert sha(ROOT/c['input']['path'])==c['input']['sha256'];first=None;runs=[]
            for repeat in range(3):
                values=session.run(None,{session.get_inputs()[0].name:x});outputs={}
                if first is None:first=[v.copy() for v in values]
                else:assert all(v.tobytes()==f.tobytes() for v,f in zip(values,first)),('repeat mismatch',c['name'],repeat)
                for name,value in zip(names,values):
                    expected=load(ROOT/c['expected'][name]['path'],c['expected'][name]['shape']);assert np.isfinite(value).all() and value.shape==expected.shape
                    info=save(d/(c['name']+'.repeat'+str(repeat)+'.'+name+'.output.f32'),value);info['vs_cpu_diagnostic_expected']=metric(value,expected)
                    if name=='v699':
                        old=load(ROOT/c['original_npu_main']['path'],(104,1024));info['vs_original_untapped_npu_main']=metric(value,old);info['same_bytes_as_original_untapped_npu_main']=info['sha256']==c['original_npu_main']['sha256']
                    elif name=='v688':
                        assert value.shape==(104,1024)
                        value_heads=value.reshape(104,16,64).transpose(1,0,2)
                        expected_heads=expected.reshape(104,16,64).transpose(1,0,2)
                        heads=[]
                        for i in range(16):
                            item={'head':i,'vs_cpu':metric(value_heads[i],expected_heads[i]),'all_zero_against_nonzero_cpu':bool(np.all(value_heads[i]==0) and np.any(expected_heads[i]!=0))}
                            heads.append(item)
                        info.update(head_axis=0,mapped_shape=[16,104,64],inverse_mapping='reshape(104,16,64).transpose(1,0,2)',heads=heads)
                    else:
                        info['missing_nonzero_rows']=list(map(int,np.flatnonzero(np.all(value==0,axis=1)&np.any(expected!=0,axis=1))));info['missing_nonzero_columns']=list(map(int,np.flatnonzero(np.all(value==0,axis=0)&np.any(expected!=0,axis=0))))
                    outputs[name]=info
                runs.append({'repeat':repeat,'outputs':outputs});report['cases'][c['name']]={'case':c['case'],'input_kind':c['input_kind'],'source_input_sha256':c['source_input_sha256'],'input':c['input'],'runs':runs};durable(d/'diagnostic.json',report)
        profile=Path(session.end_profiling());events=read(profile);report['profile']={'path':str(profile.relative_to(ROOT)),'sha256':sha(profile)};report['kernel_providers']=sorted({v['args']['provider'] for v in events if v.get('args',{}).get('provider')})
        trace=context(d,'contexts-after');pidrow=re.search(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace);assert pidrow
        report['xrt_submitted'],report['xrt_completed']=map(int,pidrow.groups());assert report['xrt_submitted']==report['xrt_completed']>=12
        assert 'VitisAIExecutionProvider' in report['kernel_providers'];report.update(status='completed_independent_diagnostic_graph',all_main_outputs_same_as_original=all(run['outputs']['v699']['same_bytes_as_original_untapped_npu_main'] for c in report['cases'].values() for run in c['runs']),interpretation='Separate diagnostic graph; outputs may change placement/precision/synchronization. Equal main bytes do not prove original internal values. No root-cause/quality acceptance claim.')
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if session is not None and 'profile' not in report:
            try:
                failed_profile=Path(session.end_profiling());report['profile']={'path':str(failed_profile.relative_to(ROOT)),'sha256':sha(failed_profile)}
            except Exception as profile_error:report['profile_error']=str(profile_error)
        durable(d/'diagnostic.json',report)
        if session is not None:del session
        gc.collect()
    print(json.dumps({'status':report['status'],'xrt_completed':report['xrt_completed'],'all_main_outputs_same_as_original':report['all_main_outputs_same_as_original']}))
def worker(d):
    limits(12);before=model_processes();state={'status':'running','completed':[]}
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            runtime=asset(load_config(),'npu_runtime_root')
            def run(command,part,as_gib,rss,deadline):
                target=d/part;target.mkdir();policy={'memory_enforcement':str(as_gib)+'GiB per-process address space; '+str(rss)+'GiB sampled tree RSS','host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':deadline}
                res=guarded(command,target,policy);assert res['exit_code']==0,(part,res['exit_code']);state['completed'].append(part);durable(d/'result.json',state)
            run([runtime/'venv/bin/python','-B',d/'runner.py','prepare',d],'cpu',6,4,180)
            cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime/'ryzen-1.9.0-venv/bin/python','-B',d/'runner.py','compute',d]
            run(cmd,'npu',12,8,300);state['status']='completed'
    except BaseException as exc:traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state.update(production_processes_before=before,production_processes_after=model_processes(),production_unchanged=before==model_processes());durable(d/'result.json',state)
    return 0 if state['status']=='completed' else 1
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('launch','worker','prepare','compute'));p.add_argument('directory',nargs='?',type=Path);a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes();tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6];d=ROOT/'results/encoder-error'/('block23-heads2d-'+tag);d.mkdir(parents=True)
        shutil.copyfile(__file__,d/'runner.py');shutil.copyfile(ROOT/'experiments/encoder-error/heads2d-plan.json',d/'plan.json')
        durable(d/'launch.json',{'schema_version':1,'source_run':str(SOURCE.relative_to(ROOT)),'source_model_sha256':sha(SOURCE/'models/block23/model.onnx'),'runner_sha256':sha(d/'runner.py'),'plan_sha256':sha(d/'plan.json'),'logical_cpus':2,'cpu_address_space_gib':6,'cpu_rss_stop_gib':4,'cpu_deadline_s':180,'npu_address_space_gib':12,'npu_rss_stop_gib':8,'npu_deadline_s':300,'outer_deadline_s':600,'startup_available_gib':16,'host_reserve_gib':8,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','timeout','--signal=TERM','600s','python3','-B',d/'runner.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1';subprocess.run(['tmux','-L','encoder-error-a','-f','/dev/null','new-session','-d','-s','taps-'+tag,shell],check=True);print(d)
    elif a.action=='worker':return worker(a.directory.resolve())
    elif a.action=='prepare':return prepare(a.directory.resolve())
    else:return compute(a.directory.resolve())
if __name__=='__main__':sys.exit(main())
