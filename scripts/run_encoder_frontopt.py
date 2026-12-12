"""Pure-NPU front100-pos candidate: regular channel tiles, paired saved-input screening."""
import argparse,copy,fcntl,gc,hashlib,io,json,os,re,resource,shlex,shutil,signal,subprocess,sys,tarfile,time,traceback,uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import LOCK,available,durable,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_npu import DEFAULT_EXPORT,validate_m2
from run_encoder_error_counterfactual import metric
GIB=1024**3
SOURCE=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf/frontend'
OLD_CONTEXT=ROOT/'results/encoder-context-full/20261211T084511Z-5c8e00/parts/frontend'
REAL=ROOT/'results/encoder-real-mel/20261211T105235Z-03ba34'
SYNTH=SOURCE

def read(p):return json.loads(Path(p).read_text())
def limits(gib):
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2]);resource.setrlimit(resource.RLIMIT_AS,(gib*GIB,gib*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',THESIS_EXPERIMENT_AS_GIB=str(gib),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
def save(p,x):
    with Path(p).open('wb') as f:x.astype('<f4').tofile(f);f.flush();os.fsync(f.fileno())
    return {'path':str(p),'sha256':sha(p),'shape':list(x.shape),'dtype':'<f4'}
def load(info):
    import numpy as np
    p=Path(info['path']);assert sha(p)==info['sha256'];x=np.fromfile(p,'<f4').reshape(info['shape']);assert np.isfinite(x).all();return x

def gate(a,b):
    m=metric(a,b);assert m['max_abs']<=1e-4 and m['mean_abs']<=1e-5 and m['relative_l2']<=1e-4,m;return m

def session(p,profile=None,export=None,options=None):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
    if profile:o.enable_profiling=True;o.profile_file_prefix=str(profile)
    if export:
        o.add_session_config_entry('ep.context_enable','1');o.add_session_config_entry('ep.context_file_path',str(export));o.add_session_config_entry('ep.context_embed_mode','0')
    if options is None:return ort.InferenceSession(str(p),o,providers=['CPUExecutionProvider'])
    class Strict(ort.InferenceSession):
        def set_providers(self,providers=None,provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:raise RuntimeError('CPU-only retry refused')
            return super().set_providers(providers,provider_options)
    s=Strict(str(p),o,providers=['VitisAIExecutionProvider','CPUExecutionProvider'],provider_options=[options,{}]);s.disable_fallback();return s

def pack_context(source_context,rai,dest):
    import onnx
    dest.mkdir(parents=True,exist_ok=True);model=onnx.load(source_context);assert len(model.graph.node)==1 and model.graph.node[0].op_type=='EPContext'
    attrs={a.name:a for a in model.graph.node[0].attribute};old=source_context.parent/attrs['ep_cache_context'].s.decode()
    with tarfile.open(old) as tar:package=json.load(tar.extractfile('context.json'))
    assert len(package['metaDef'])==1
    package['cacheFiles']=['context.json','compiled.rai'];package['config']['cacheDir']=str(dest);package['config']['cacheKey']='compiled'
    parameter=package['metaDef'][0]['vaimlParam'];parameter['vaimlModelPath']=str(dest/'compiled/vaiml_par_0');parameter['vaimlUnarchivePath']=str(dest/'compiled')
    attrs['ep_cache_context'].s=b'context.bin';attrs['cache_file_use_cache_key_prefix'].i=0
    if 'log_dir' in attrs:attrs['log_dir'].s=str(dest/'compiled').encode()
    data=json.dumps(package).encode()
    with tarfile.open(dest/'context.bin','w') as tar:
        info=tarfile.TarInfo('context.json');info.size=len(data);tar.addfile(info,io.BytesIO(data));tar.add(rai,arcname='compiled.rai',recursive=False)
    onnx.save_model(model,dest/'context.onnx');durable(dest/'context.json',package)
    return {'model':str(dest/'context.onnx'),'archive':str(dest/'context.bin'),'model_sha256':sha(dest/'context.onnx'),'archive_sha256':sha(dest/'context.bin'),'rai_sha256':sha(rai)}

def prepare(d):
    import numpy as np
    import onnx
    from onnx import helper as h,TensorProto as T,numpy_helper as nh
    from wide_gemm_probe import make_model
    limits(6);sys.path.insert(0,str(ROOT/'npu'))
    from asr_encoder.frontend_probe import load_frontend,tile_convolutions
    from asr_encoder.diagnostics import embedded_tensors
    cfg=load_config();manifest,_=validate_m2(DEFAULT_EXPORT,cfg);launch=read(d/'launch.json');it,ot=launch['in_tile'],launch['out_tile']
    raw=d/'original';raw.mkdir();original,_=load_frontend('front100-pos',raw);onnx.save_model(original,raw/'model.onnx')
    tiled=tile_convolutions(original,out_tile=ot,in_tile=it);candidate=make_model(tiled,'tile1024x512');out=d/'candidate';out.mkdir();onnx.save_model(candidate,out/'model.onnx');onnx.checker.check_model(str(out/'model.onnx'),full_check=True)
    params={x.name:nh.to_array(x) for x in original.graph.initializer};slices=[]
    for n in original.graph.node:
        if n.op_type!='Conv':continue
        w,b=params[n.input[1]],params[n.input[2]];coverage=np.zeros(w.shape[:2],np.uint8)
        for row in range(0,w.shape[0],ot):
            for col in range(0,w.shape[1],it):
                stopr=min(row+ot,w.shape[0]);stopc=min(col+it,w.shape[1]);coverage[row:stopr,col:stopc]+=1
                slices.append({'source_weight':n.input[1],'source_bias':n.input[2],'out_range':[row,stopr],'in_range':[col,stopc],'weight_shape':[stopr-row,stopc-col,*w.shape[2:]],'weight_sha256':hashlib.sha256(w[row:stopr,col:stopc].copy().tobytes()).hexdigest(),'bias_in_this_partial':col==0,'bias_sha256':hashlib.sha256(b[row:stopr].copy().tobytes()).hexdigest() if col==0 else None})
        assert np.all(coverage==1)
    m2=onnx.load(DEFAULT_EXPORT/'encoder_dynamic.onnx',load_external_data=False);nodes=list(m2.graph.node[:28]);assert nodes[-1].output[0]=='v27'
    prefix=h.make_model(h.make_graph(nodes,'original_m2_frontend',[m2.graph.input[0]],[h.make_tensor_value_info('v27',T.FLOAT,['tokens',1024])],embedded_tensors(m2,nodes,DEFAULT_EXPORT)),opset_imports=list(m2.opset_import));prefix.ir_version=9
    onnx.save_model(prefix,raw/'m2-prefix.onnx');full=session(raw/'m2-prefix.onnx');single=session(raw/'model.onnx');new=session(out/'model.onnx')
    real=read(REAL/'private/windows.json')['windows'];assert len(real)==12 and len(set(w['case_id'] for w in real))==6
    groupmap={case:i for i,case in enumerate(dict.fromkeys(w['case_id'] for w in real))};windows=[]
    for label in ('zero','random'):
        pieces=[np.fromfile(SYNTH/(label+f'_block{i}.input.f32'),'<f4').reshape(1,128,100) for i in range(8)]
        windows.append({'cohort':'synthetic','group':label,'window':0,'mel':np.concatenate(pieces,axis=2),'source':{'input_files':[str(SYNTH/(label+f'_block{i}.input.f32')) for i in range(8)]}})
    for w in real:
        p=Path(w['mel']);assert sha(p)==w['mel_sha256'];mel=np.fromfile(p,'<f4').reshape(w['input_shape']);assert np.isfinite(mel).all()
        windows.append({'cohort':'real','group':groupmap[w['case_id']],'window':w['window_index'],'mel':mel,'source':{'mel':str(p),'mel_sha256':w['mel_sha256'],'window_key':w['key'],'frames_effective':w['frames_effective'],'frames_padded':w['frames_padded']}})
    blocks=[];private=d/'private';private.mkdir()
    for win in windows:
        mel=win.pop('mel');reference=full.run(None,{'mel':mel})[0];assert reference.shape==(mel.shape[2]//100*13,1024)
        for i in range(mel.shape[2]//100):
            key='B'+str(len(blocks)).zfill(3);x=np.ascontiguousarray(mel[:,:,i*100:(i+1)*100]);expected=reference[i*13:(i+1)*13].copy();a=single.run(None,{'mel':x})[0];b=new.run(None,{'mel':x})[0]
            row={**win,'key':key,'block':i,'input':save(private/(key+'.input.f32'),x),'expected':save(private/(key+'.expected.f32'),expected),'single_cpu_vs_m2_prefix':gate(a,expected),'candidate_cpu_vs_m2_prefix':gate(b,expected),'candidate_cpu_vs_single':gate(b,a),'single_cpu':save(private/(key+'.single.f32'),a),'candidate_cpu':save(private/(key+'.candidate.f32'),b)}
            if win['cohort']=='synthetic':row['old_saved_output']={'path':str(SYNTH/(win['group']+f'_block{i}.output.f32')),'sha256':sha(SYNTH/(win['group']+f'_block{i}.output.f32'))}
            blocks.append(row)
    assert Counter(b['cohort'] for b in blocks)=={'synthetic':16,'real':79}
    old=d/'old';old.mkdir();oldpack=pack_context(OLD_CONTEXT/'context.onnx',SOURCE/'compiled/compiled.rai',old/'portable')
    durable(d/'prepared.json',{'schema_version':1,'status':'passed_cpu_semantic_gate','in_tile':it,'out_tile':ot,'conv_out_tiles':{'K':1024,'N':512},'original_model_sha256':sha(raw/'model.onnx'),'graph_sha256':sha(out/'model.onnx'),'source_m2_graph_sha256':sha(DEFAULT_EXPORT/'encoder_dynamic.onnx'),'source_weights_sha256':sha(DEFAULT_EXPORT/'weights.f32'),'source_sft_sha256':manifest['model']['sha256'],'source_frontend':str(SOURCE),'source_frontend_graph_sha256':sha(SOURCE/'model.onnx'),'source_frontend_rai_sha256':sha(SOURCE/'compiled/compiled.rai'),'source_real_windows_sha256':sha(REAL/'private/windows.json'),'contract':{'input_name':'mel','input_shape':[1,128,100],'input_dtype':'float32','output_name':'positioned','output_shape':[13,1024],'output_dtype':'float32'},'conv_tiles':slices,'tile_coverage_no_overlap_or_gap':True,'semantics':'original Conv attrs/pad, bias once at first partial, full sum before exact Erf GELU, original position first13 rows, same conv_out K1024/N512','position_sha256':hashlib.sha256(params['position100'].tobytes()).hexdigest(),'old_portable':oldpack,'blocks':blocks,'counts':{'synthetic':16,'real':79,'recordings':6}})
    print('passed_cpu_semantic_gate: 16 synthetic + 79 server-local real blocks')
def counters(folder,name):
    from wide_gemm_probe import context
    trace=context(folder,name);rows=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
    assert rows and all(a==b for a,b in rows);return {'submitted':sum(a for a,b in rows),'completed':sum(b for a,b in rows)}

def compute(d,which):
    import numpy as np
    limits(12);p=read(d/'prepared.json');assert p['status']=='passed_cpu_semantic_gate';folder=d/which
    before=sha(SOURCE/'compiled/compiled.rai');assert before==p['source_frontend_rai_sha256']
    config={'passes':[{'name':'init','plugin':'vaip-pass_init'},{'name':'vaiml_partition','plugin':'vaip-pass_vaiml_partition','vaiml_config':{'optimize_level':1,'preferred_data_storage':'auto'}}],'target':'VAIML','targets':[{'name':'VAIML','pass':['init','vaiml_partition']}]}
    durable(folder/'ep-config.json',config);os.environ['XLNX_ONNX_EP_REPORT_FILE']='operator_assignment.json'
    allblocks=p['blocks'];firstreal=next(b for b in allblocks if b['cohort']=='real');xfirst=load(firstreal['input'])
    e={'schema_version':1,'status':'creating_session','variant':which,'in_tile':p['in_tile'] if which=='candidate' else 64,'out_tile':p['out_tile'] if which=='candidate' else 120,'graph_sha256':p['graph_sha256'] if which=='candidate' else p['source_frontend_graph_sha256'],'contract':p['contract'],'source_frontend':p['source_frontend'],'source_frontend_graph_sha256':p['source_frontend_graph_sha256'],'source_weights_sha256':p['source_weights_sha256'],'source_sft_sha256':p['source_sft_sha256'],'cases':{},'cold':{},'warmup':[],'formal':[],'profile':{},'no_old_recompilation':True,'timing_scope':'local session.run incl host/device/synchronization; sequential old then new, not complete Encoder benefit','numerical_acceptance':'pending','recognition_quality_evaluated':False}
    durable(folder/'evidence.json',e)
    from wide_gemm_probe import context
    assert 'No hardware contexts running' in context(folder,'contexts-before')
    start=time.perf_counter_ns()
    if which=='old':
        model=Path(p['old_portable']['model']);s=session(model,options={'cache_dir':str(folder/'runtime-noprofile')});e['compiled_in_this_run']=False;e['assignment']=read(SOURCE/'evidence.json')['assignment']
    else:
        s=session(folder/'model.onnx',export=folder/'context.onnx',options={'config_file':str(folder/'ep-config.json'),'cache_dir':str(folder),'cache_key':'compiled','enable_cache_file_io_in_mem':'0'})
        counts={}
        for file in folder.rglob('operator_assignment.json'):
            for dev in read(file).get('deviceStat',[]):counts[dev['name']]=counts.get(dev['name'],0)+int(dev['nodeNum'])
        e['assignment']=counts;e['compiled_in_this_run']=True
        durable(folder/'evidence.json',e);assert counts.get('VAIML',0)>0 and not counts.get('CPU',0),'Candidate has CPU assignment; no inference'
    e['initialization_ns']=time.perf_counter_ns()-start
    start=time.perf_counter_ns();cold=s.run(None,{'mel':xfirst})[0];e['cold']={'elapsed_ns':time.perf_counter_ns()-start,'output':save(folder/'cold.f32',cold)}
    for i in range(3):
        start=time.perf_counter_ns();y=s.run(None,{'mel':xfirst})[0];e['warmup'].append({'elapsed_ns':time.perf_counter_ns()-start,'sha256':hashlib.sha256(y.astype('<f4').tobytes()).hexdigest()})
    for repeat in range(3):
        for b in allblocks:
            x=load(b['input']);ref=load(b['expected']);start=time.perf_counter_ns();y=s.run(None,{'mel':x})[0];elapsed=time.perf_counter_ns()-start
            assert y.shape==(13,1024) and np.isfinite(y).all()
            assert not np.any(np.all(y==0,axis=1)&np.any(ref!=0,axis=1)) and not np.any(np.all(y==0,axis=0)&np.any(ref!=0,axis=0))
            item=save(folder/(b['key']+f'.{repeat}.output.f32'),y);item.update(repeat=repeat,elapsed_ns=elapsed,vs_cpu=metric(y,ref))
            old=e['cases'].setdefault(b['key'],{'cohort':b['cohort'],'group':b['group'],'window':b['window'],'block':b['block'],'input':b['input'],'expected':b['expected'],'runs':[]})
            if old['runs']:assert item['sha256']==old['runs'][0]['sha256'],'Repeat byte mismatch'
            if which=='old' and 'old_saved_output' in b:assert item['sha256']==b['old_saved_output']['sha256'],'Old cached synthetic output changed'
            old['runs'].append(item);e['formal'].append({'key':b['key'],'repeat':repeat,'elapsed_ns':elapsed});durable(folder/'evidence.json',e)
    e['unprofiled_counters']=counters(folder,'contexts-after-unprofiled');assert e['unprofiled_counters']['completed']==1+3+3*len(allblocks)
    del s;gc.collect();assert 'No hardware contexts running' in context(folder,'contexts-between')
    if which=='candidate':
        e['portable']=pack_context(folder/'context.onnx',folder/'compiled/compiled.rai',folder/'portable')
        e['portable']['archive_members']=['context.json','compiled.rai'];durable(folder/'portable/evidence.json',e['portable'])
    else:e['portable']=p['old_portable']
    e['status']='profiling_cached_session';durable(folder/'evidence.json',e)
    s=session(Path(e['portable']['model']),profile=folder/'profile',options={'cache_dir':str(folder/'runtime-profile')})
    pt=[]
    for b in allblocks:
        x=load(b['input']);start=time.perf_counter_ns();y=s.run(None,{'mel':x})[0];elapsed=time.perf_counter_ns()-start
        assert hashlib.sha256(y.astype('<f4').tobytes()).hexdigest()==e['cases'][b['key']]['runs'][0]['sha256'];pt.append({'key':b['key'],'elapsed_ns':elapsed})
    profile=Path(s.end_profiling());events=read(profile);providers=Counter(v['args']['provider'] for v in events if v.get('args',{}).get('provider'));assert providers=={'VitisAIExecutionProvider':len(allblocks)},providers
    e['profile']={'path':str(profile),'sha256':sha(profile),'kernel_events':dict(providers),'calls':len(allblocks),'timings':pt,'timing_scope':'separate cached profiling session, excluded from formal unprofiled timing'}
    e['profile_counters']=counters(folder,'contexts-after-profile');assert e['profile_counters']['completed']==len(allblocks)
    del s;gc.collect();assert 'No hardware contexts running' in context(folder,'contexts-cleanup')
    assert sha(SOURCE/'compiled/compiled.rai')==before
    e.update(status='completed_frontend_candidate_screen',all_npu=True,formal_calls=3*len(allblocks),total_npu_calls=1+3+4*len(allblocks),source_cache_unchanged=True,repeated_outputs_byte_stable=True)
    durable(folder/'evidence.json',e);print(json.dumps({'variant':which,'status':e['status'],'formal_calls':e['formal_calls'],'total_npu_calls':e['total_npu_calls']}))

def summarize(d):
    import numpy as np
    limits(6);p=read(d/'prepared.json');old=read(d/'old/evidence.json');new=read(d/'candidate/evidence.json');assert old['status']==new['status']=='completed_frontend_candidate_screen'
    private=[];public={}
    for cohort in ('synthetic','real'):
        groups=list(dict.fromkeys(b['group'] for b in p['blocks'] if b['cohort']==cohort));rows=[]
        for group in groups:
            bs=[b for b in p['blocks'] if b['cohort']==cohort and b['group']==group]
            cpu=np.concatenate([load(b['expected']) for b in bs]);a=np.concatenate([load(old['cases'][b['key']]['runs'][0]) for b in bs]);b=np.concatenate([load(new['cases'][b['key']]['runs'][0]) for b in bs]);am,bm=metric(a,cpu),metric(b,cpu)
            times={which:[sum(e['cases'][r['key']]['runs'][rep]['elapsed_ns'] for r in bs)/1e6 for rep in range(3)] for which,e in [('old',old),('candidate',new)]}
            row={'group':group,'blocks':len(bs),'old_vs_cpu':am,'candidate_vs_cpu':bm,'candidate_vs_old':metric(b,a),'formal_total_ms':times,'relative_l2_change':bm['relative_l2']-am['relative_l2']};rows.append(row);private.append({'cohort':cohort,**row})
        agg={}
        for which in ('old','candidate'):
            key=which+'_vs_cpu';agg[which]={k:{'mean':float(np.mean([r[key][k] for r in rows])),'min':min(r[key][k] for r in rows),'max':max(r[key][k] for r in rows)} for k in ('max_abs','mean_abs','relative_l2','absolute_l2','reference_l2','actual_l2','cosine')}
            agg[which]['per_group_unprofiled_sum_ms']={'mean':float(np.mean([np.mean(r['formal_total_ms'][which]) for r in rows])),'min':min(np.mean(r['formal_total_ms'][which]) for r in rows),'max':max(np.mean(r['formal_total_ms'][which]) for r in rows)}
        changes=[r['relative_l2_change'] for r in rows];agg.update(groups=len(groups),blocks=sum(r['blocks'] for r in rows),relative_l2_improved=sum(x<0 for x in changes),relative_l2_tied=sum(x==0 for x in changes),relative_l2_worse=sum(x>0 for x in changes));public[cohort]=agg
    durable(d/'private/paired-summary.json',{'rows':private})
    public.update(schema_version=1,status='completed_local_frontend_screen',in_tile=p['in_tile'],out_tile=p['out_tile'],source_run=str(d.relative_to(ROOT)),candidate_graph_sha256=new['graph_sha256'],candidate_rai_sha256=new['portable']['rai_sha256'],candidate_contract=p['contract'],formal_calls_per_model=285,cold_calls_per_model=1,warmup_calls_per_model=3,profile_calls_per_model=95,total_npu_calls_per_model=384,model_arithmetic_cpu_fallback=False,interpretation='Front100 local screening only; full six-recording Encoder CPU-primary/GPU-parallel and latency outcome requires replacement in original complete call. Development set, no quality acceptance.',numerical_acceptance='pending',recognition_quality_evaluated=False)
    public['baseline_comparison']={'source_run':read(d/'launch.json').get('baseline_run') or str(d),'historical_noncontemporaneous':bool(read(d/'launch.json').get('baseline_run')),'new_old_npu_calls_this_run':0 if read(d/'launch.json').get('baseline_run') else 384}
    durable(d/'summary.json',public);dest=ROOT/'experiments/encoder-frontopt';dest.mkdir(exist_ok=True);public['baseline_comparison']={'source_run':read(d/'launch.json').get('baseline_run') or str(d),'historical_noncontemporaneous':bool(read(d/'launch.json').get('baseline_run')),'new_old_npu_calls_this_run':0 if read(d/'launch.json').get('baseline_run') else 384};durable(dest/('in160-out96-summary.json' if (p['in_tile'],p['out_tile'])==(160,96) else 'summary.json'),public)
    print(json.dumps({'status':public['status'],'real_groups':public['real']['groups'],'real_rel_l2_old_mean':public['real']['old']['relative_l2']['mean'],'real_rel_l2_new_mean':public['real']['candidate']['relative_l2']['mean']}))
def worker(d):
    limits(12);before=model_processes();state={'schema_version':1,'status':'running','completed':[]};durable(d/'result.json',state)
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            runtime=asset(load_config(),'npu_runtime_root')
            def run(command,part,rss,deadline):
                f=d/('supervise-'+part);f.mkdir();policy={'memory_enforcement':('6' if part in ('cpu','summary') else '12')+'GiB process AS; '+str(rss)+'GiB sampled tree RSS','host_reserve_gib':8,'rss_stop_gib':rss,'child_timeout_s':deadline}
                r=guarded(command,f,policy);assert r['exit_code']==0,(part,r['exit_code']);state['completed'].append(part);durable(d/'result.json',state)
            run([runtime/'venv/bin/python','-B',d/'runner.py','prepare',d],'cpu',4,240)
            launch=read(d/'launch.json');baseline=Path(launch['baseline_run']) if launch.get('baseline_run') else None
            if baseline:
                first=read(baseline/'prepared.json');current=read(d/'prepared.json')
                for key in ('source_m2_graph_sha256','source_weights_sha256','source_sft_sha256','source_real_windows_sha256'):
                    assert first[key]==current[key],key
                assert len(first['blocks'])==len(current['blocks'])==95
                for a,b in zip(first['blocks'],current['blocks']):
                    assert a['key']==b['key'] and a['input']['sha256']==b['input']['sha256'] and a['expected']['sha256']==b['expected']['sha256']
                old=read(baseline/'old/evidence.json');assert old['status']=='completed_frontend_candidate_screen' and old['total_npu_calls']==384
                shutil.copyfile(baseline/'old/evidence.json',d/'old/evidence.json')
                durable(d/'old/reuse.json',{'source_run':str(baseline),'source_evidence_sha256':sha(baseline/'old/evidence.json'),'new_npu_calls':0,'all95_input_and_cpu_reference_sha_equal':True,'timing_scope':'historical local baseline, same input bytes, not contemporaneous pairing'})
                state['completed'].append('reused_old_saved_evidence');durable(d/'result.json',state)
            for variant in (('candidate',) if baseline else ('old','candidate')):
                command=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime/'ryzen-1.9.0-venv/bin/python','-B',d/'runner.py','compute',d,'--variant',variant]
                run(command,variant,8,420)
            run([runtime/'venv/bin/python','-B',d/'runner.py','summary',d],'summary',4,120);state['status']='completed'
    except BaseException as exc:traceback.print_exc();state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        state.update(model_processes_before=before,model_processes_after=model_processes(),production_unchanged=before==model_processes());durable(d/'result.json',state)
    return 0 if state['status']=='completed' else 1

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('launch','worker','prepare','compute','summary'));p.add_argument('directory',nargs='?',type=Path);p.add_argument('--in-tile',type=int,default=120);p.add_argument('--out-tile',type=int,default=120);p.add_argument('--variant',choices=('old','candidate'));p.add_argument('--baseline-run',type=Path);a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert (a.in_tile,a.out_tile) in ((120,120),(160,96)),'Candidate not enabled'
        assert (a.in_tile,a.out_tile)==(120,120) or a.baseline_run is not None,'Second candidate requires frozen baseline'
        assert available()>=16*GIB and not model_processes()
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6];d=ROOT/'results/encoder-frontopt'/((('in160-out96-'+tag) if (a.in_tile,a.out_tile)==(160,96) else tag));d.mkdir(parents=True)
        shutil.copyfile(__file__,d/'runner.py');shutil.copyfile(ROOT/'experiments/encoder-frontopt'/('plan-in160-out96.json' if (a.in_tile,a.out_tile)==(160,96) else 'plan.json'),d/'plan.json')
        durable(d/'launch.json',{'schema_version':1,'in_tile':a.in_tile,'out_tile':a.out_tile,'baseline_run':str(a.baseline_run.resolve()) if a.baseline_run else None,'runner_sha256':sha(d/'runner.py'),'plan_sha256':sha(d/'plan.json'),'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'logical_cpus':2,'startup_available_gib':16,'host_reserve_gib':8,'cpu_as_gib':6,'cpu_rss_stop_gib':4,'cpu_deadline_s':240,'npu_as_gib':12,'npu_rss_stop_gib':8,'npu_deadline_s':420,'summary_deadline_s':120,'outer_deadline_s':1200})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','timeout','--signal=TERM','1200s','python3','-B',d/'runner.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1';subprocess.run(['tmux','-L','encoder-frontopt-a','-f','/dev/null','new-session','-d','-s','frontopt-'+tag,shell],check=True);print(d)
    elif a.action=='worker':return worker(a.directory.resolve())
    elif a.action=='prepare':return prepare(a.directory.resolve())
    elif a.action=='compute':return compute(a.directory.resolve(),a.variant)
    else:return summarize(a.directory.resolve())
if __name__=='__main__':sys.exit(main())
