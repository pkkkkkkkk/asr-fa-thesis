"""Saved-array Encoder diagnostics; no model execution or precision acceptance."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha
from run_encoder_c1 import guarded

GIB=1024**3
DEFAULT_SOURCE=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'
PUBLIC=ROOT/'experiments/encoder-error'

def read(p): return json.loads(Path(p).read_text())
def limits():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.environ.update(THESIS_C1_SUPERVISED='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')

def analyze(source,destination):
    import numpy as np
    limits()
    inventory={}
    def arr(p,shape,digest=None):
        p=Path(p); key=str(p.relative_to(ROOT))
        assert p.stat().st_size==int(np.prod(shape))*4,(key,'file length')
        h=sha(p)
        if digest is not None: assert h==digest,(key,'sha')
        x=np.fromfile(p,'<f4').reshape(shape)
        assert np.isfinite(x).all(),(key,'nonfinite')
        inventory[key]={'shape':list(shape),'dtype':'<f4','sha256':h,'bytes':p.stat().st_size}
        return x.astype(np.float64)
    qs=[0,0.5,0.9,0.95,0.99,0.999,1]
    def quant(x):return {str(q):float(v) for q,v in zip(qs,np.quantile(x,qs))}
    def dist(v):
        v=np.asarray(v); order=np.argsort(v)[-8:][::-1]
        return {'quantiles':quant(v),'top8':[{'index':int(i),'value':float(v[i])} for i in order]}
    def metric(a,r):
        assert a.shape==r.shape and np.isfinite(a).all() and np.isfinite(r).all()
        d=a-r; ad=np.abs(d); an=float(np.linalg.norm(a)); rn=float(np.linalg.norm(r)); dn=float(np.linalg.norm(d))
        missing_rows=np.all(a==0,axis=1)&np.any(r!=0,axis=1)
        missing_cols=np.all(a==0,axis=0)&np.any(r!=0,axis=0)
        e2=np.sum(d*d,axis=1); all_e2=float(e2.sum()); c2=np.sum(d*d,axis=0)
        return {'max_abs':float(ad.max()),'mean_abs':float(ad.mean()),'absolute_l2':dn,
          'relative_l2':dn/max(rn,1e-30),'actual_l2':an,'reference_l2':rn,
          'norm_ratio':an/rn if rn else None,'cosine':float(np.sum(a*r)/(an*rn)) if an and rn else None,
          'abs_error_quantiles':quant(ad),'reference_abs_quantiles':quant(np.abs(r)),
          'missing_nonzero_rows':list(map(int,np.flatnonzero(missing_rows))),
          'missing_nonzero_columns':list(map(int,np.flatnonzero(missing_cols))),
          'zero_elements_against_nonzero_reference':int(np.count_nonzero((a==0)&(r!=0))),
          'token':{'mean_abs':dist(ad.mean(axis=1)),'l2':dist(np.sqrt(e2)),
                   'top8_error_energy_fraction':float(np.sort(e2)[-8:].sum()/all_e2) if all_e2 else 0},
          'channel':{'mean_abs':dist(ad.mean(axis=0)),'l2':dist(np.sqrt(c2)),
                   'top8_error_energy_fraction':float(np.sort(c2)[-8:].sum()/all_e2) if all_e2 else 0},
          'halves_relative_l2':[float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30)) for x,y in zip(np.array_split(a,2,axis=1),np.array_split(r,2,axis=1))]}
    def desc(p):return str(Path(p).relative_to(ROOT))
    rows=[];verified_cases=0;submitted=0;completed=0
    stages=['frontend',*[f'block{i:02d}' for i in range(24)],'projection']
    evidence={}
    for stage in stages:
        folder=source/stage if stage=='frontend' else source/stage/'run'
        e=read(folder/'evidence.json');evidence[stage]=e
        assert e['status']=='measured' and e['all_npu']
        assert e['kernel_providers']==['VitisAIExecutionProvider'] and not e['assignment'].get('CPU',0)
        assert e['xrt_submitted']==e['xrt_completed']==3*len(e['cases'])
        submitted+=e['xrt_submitted'];completed+=e['xrt_completed']
        assert sha(folder/'model.onnx')==e['graph_sha256']
        for c in e['contract']['cases']:
            for key in ('input','expected'):
                assert sha(Path(c[key]))==c[key+'_sha256']
        for name,c in e['cases'].items():
            assert c['stable_runs']==3
            a=arr(folder/(name+'.output.f32'),e['contract']['output_shape'],c['output_sha256'])
            r=arr(folder/(name+'.expected.f32'),e['contract']['output_shape'],c['expected_sha256'])
            arr(folder/(name+'.input.f32'),e['contract']['input_shape'],c['input_sha256'])
            m=metric(a,r)
            assert all(abs(m[k]-c['vs_fp32'][k])<1e-10 for k in ('max_abs','mean_abs','relative_l2'))
            assert not m['missing_nonzero_rows'] and not m['missing_nonzero_columns']
            verified_cases+=1
        evidence[stage]={'evidence_sha256':sha(folder/'evidence.json'),'graph_sha256':e['graph_sha256'],
           'assignment':e['assignment'],'contract':e['contract'],'stable_runs_asserted':3,'saved_outputs_per_case':1}
    for label in ('zero','random'):
        reference=[arr(source/'reference'/(label+f'.hidden{i}.f32'),(104,1024)) for i in range(25)]
        embedding=arr(source/'reference'/(label+'.embedding.f32'),(104,2048))
        front=np.concatenate([arr(source/'frontend'/(label+f'_block{i}.output.f32'),(13,1024)) for i in range(8)])
        front_expected=np.concatenate([arr(source/'frontend'/(label+f'_block{i}.expected.f32'),(13,1024)) for i in range(8)])
        assert np.array_equal(front_expected,reference[0])
        assert np.array_equal(front,arr(source/(label+'.front-hidden.f32'),(104,1024)))
        row={'case':label,'frames':800,'stage':'frontend','index':0,'shape':[104,1024],
          'cumulative':metric(front,reference[0]),'chain_local':metric(front,reference[0]),
          'reference_local':metric(front,reference[0]),'head_numeric_visibility':'not exposed; frontend has no attention',
          'array_sources':{'actual':desc(source/(label+'.front-hidden.f32')),'reference':desc(source/'reference'/(label+'.hidden0.f32'))}}
        rows.append(row);prev=front;prev_ref=reference[0]
        for index,stage in enumerate(stages[1:]):
            folder=source/stage/'run';shape=(104,1024 if index<24 else 2048)
            actual=arr(folder/(label+'_chain.output.f32'),shape)
            expected=arr(folder/(label+'_chain.expected.f32'),shape)
            chain_input=arr(folder/(label+'_chain.input.f32'),(104,1024))
            ref_input=arr(folder/(label+'_reference.input.f32'),(104,1024))
            ref_actual=arr(folder/(label+'_reference.output.f32'),shape)
            ref_expected=arr(folder/(label+'_reference.expected.f32'),shape)
            target=reference[index+1] if index<24 else embedding
            assert np.array_equal(chain_input,prev) and np.array_equal(ref_input,reference[index])
            assert np.array_equal(ref_expected,target)
            propagated=expected-target;local=actual-expected;total=actual-target
            closure=float(np.max(np.abs(total-(propagated+local))))
            pn=float(np.linalg.norm(propagated));ln=float(np.linalg.norm(local));tn=float(np.linalg.norm(total))
            dot=float(np.sum(propagated*local)); cosine=dot/(pn*ln) if pn and ln else None
            cross=2*dot;sum2=pn*pn+ln*ln+cross;closure2=abs(tn*tn-sum2)
            assert closure<1e-12 and closure2<=max(1e-10,tn*tn*1e-12)
            input_error=float(np.linalg.norm(chain_input-reference[index]))
            row={'case':label,'frames':800,'stage':stage,'index':index+1,'shape':list(shape),
              'cumulative':metric(actual,target),'chain_local':metric(actual,expected),
              'reference_local':metric(ref_actual,ref_expected),
              'cpu_current_stage_counterfactual':metric(expected,target),
              'decomposition':{'propagated_l2':pn,'local_l2':ln,'total_l2':tn,
                  'dot':dot,'cross_term':cross,'cosine':cosine,
                  'angle_degrees':math.degrees(math.acos(max(-1,min(1,cosine)))) if cosine is not None else None,
                  'propagated_squared':pn*pn,'local_squared':ln*ln,'total_squared':tn*tn,
                  'cross_fraction_total_squared':cross/(tn*tn) if tn else None,
                  'vector_closure_max_abs':closure,'squared_norm_closure_abs':closure2,
                  'input_error_l2':input_error,'cpu_map_error_gain':pn/input_error if input_error else None,
                  'previous_reference_l2':float(np.linalg.norm(prev_ref)),
                  'same_dimension_as_previous':list(shape)==list(prev.shape)},
              'head_numeric_visibility':'stage output only; mixed channels are not attention heads; no per-head numerical claim' if index<24 else 'no attention in post-LN + projection',
              'array_sources':{k:desc(folder/(label+suffix)) for k,suffix in {
                  'actual_chain_in':'_chain.input.f32','actual_chain_out':'_chain.output.f32',
                  'cpu_of_actual_chain_in':'_chain.expected.f32','reference_input_npu_out':'_reference.output.f32',
                  'reference_input':'_reference.input.f32','reference_output':'_reference.expected.f32'}.items()}}
            rows.append(row);prev=actual;prev_ref=target
        for k in ('max_abs','mean_abs','relative_l2'):
            assert abs(rows[-1]['cumulative'][k]-read(source/'result.json')['final_metrics'][label][k])<1e-10
    report={'schema_version':1,'status':'completed_saved_array_analysis','source_run':desc(source),
       'source_result_sha256':sha(source/'result.json'),'script_sha256':sha(Path(__file__)),
       'case_provenance':'two original M1 synthetic zero/random Mel [1,128,800]; no real audio',
       'definitions':{'delta':'actual - reference; float64 diagnostic reductions of saved FP32 arrays',
         'relative_l2':'L2(delta) / max(L2(reference),1e-30); reference is named in each comparison',
         'cumulative':'actual NPU chain output vs complete original CPU hidden0..24/embedding',
         'chain_local':'actual NPU output vs original CPU stage on its actual NPU chain input',
         'reference_local':'NPU stage on complete CPU reference input vs complete CPU stage output',
         'propagated':'CPU(actual NPU chain input) - complete CPU stage output',
         'local':'actual NPU output - CPU(actual NPU chain input)',
         'identity':'cumulative delta = propagated + local; norm^2 = propagated^2 + local^2 + 2 dot',
         'cpu_current_stage_counterfactual':'saved CPU expected on actual chain input; no new inference',
         'quantile_method':'numpy linear quantiles; top8 indexes are zero based'},
       'numerical_acceptance':'pending; historical thresholds unchanged','quality_evaluated':False,
       'additional_model_inference':False,'additional_device_inference':False,
       'evidence_limits':{'repeats':'first output per case saved; three-run equality asserted in original execution and checked from evidence, not independently replayed',
          'head':'no saved per-head taps in these 26 deployed stages; final mixed-channel summaries cannot verify per-head values',
          'missing_data':'no entirely zero row or column where corresponding saved CPU reference is nonzero; does not rule out smaller structured errors',
          'timing':'saved-array loading, SHA checks and analysis only; not Encoder execution timing'},
       'verified_case_outputs':verified_cases,'historical_xrt_submitted':submitted,'historical_xrt_completed':completed,
       'rows':rows,'evidence':evidence,'arrays':inventory}
    durable(destination/'analysis.json',report)
    fields=['case','stage','index','cum_max_abs','cum_mean_abs','cum_relative_l2','cum_absolute_l2','actual_l2','reference_l2','cosine','chain_local_relative_l2','reference_local_relative_l2','propagated_l2','local_l2','cross_term','angle_degrees','cpu_current_stage_relative_l2']
    with (destination/'layers.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator=chr(10));writer.writeheader()
        for r in rows:
            m=r['cumulative'];d=r.get('decomposition',{})
            writer.writerow({'case':r['case'],'stage':r['stage'],'index':r['index'],
               **{'cum_'+k:m[k] for k in ('max_abs','mean_abs','relative_l2','absolute_l2')},
               **{k:m[k] for k in ('actual_l2','reference_l2','cosine')},
               'chain_local_relative_l2':r['chain_local']['relative_l2'],
               'reference_local_relative_l2':r['reference_local']['relative_l2'],
               **{k:d.get(k) for k in ('propagated_l2','local_l2','cross_term','angle_degrees')},
               'cpu_current_stage_relative_l2':r.get('cpu_current_stage_counterfactual',{}).get('relative_l2')})
    print(json.dumps({'status':report['status'],'rows':len(rows),'verified_outputs':verified_cases,'path':str(destination/'analysis.json')}))

def worker(directory):
    limits(); result={'status':'running'};before=model_processes()
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert available()>=16*GIB and not before
            policy={'memory_enforcement':'6GiB per-process address space; 4GiB sampled tree RSS','host_reserve_gib':8,'rss_stop_gib':4,'child_timeout_s':240}
            config=load_config();cpu=asset(config,'npu_runtime_root')/'venv/bin/python'
            res=guarded([cpu,'-B',directory/'runner.py','analyze',directory],directory,policy)
            result.update(status='completed' if res['exit_code']==0 else 'failed',child_exit=res['exit_code'],remaining=res['remaining_processes'])
    except BaseException as exc:
        traceback.print_exc();result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        result.update(model_processes_before=before,model_processes_after=model_processes(),production_processes_unchanged=before==model_processes())
        durable(directory/'result.json',result)
    return 0 if result['status']=='completed' else 1

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('launch','worker','analyze'));p.add_argument('directory',nargs='?',type=Path);p.add_argument('--source',type=Path,default=DEFAULT_SOURCE);a=p.parse_args()
    os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes()
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        directory=ROOT/'results/encoder-error'/tag;directory.mkdir(parents=True)
        shutil.copyfile(__file__,directory/'runner.py');shutil.copyfile(PUBLIC/'plan.json',directory/'plan.json')
        durable(directory/'launch.json',{'source':str(a.source.resolve()),'source_result_sha256':sha(a.source/'result.json'),
          'script_sha256':sha(directory/'runner.py'),'plan_sha256':sha(directory/'plan.json'),
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'logical_cpus':2,'address_space_gib':6,'sampled_tree_rss_stop_gib':4,
          'startup_available_gib':16,'host_reserve_gib':8,'child_deadline_s':240,'outer_deadline_s':600})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','timeout','--signal=TERM','600s','python3','-B',directory/'runner.py','worker',directory]
        shell='cd '+shlex.quote(str(directory))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        socket='encoder-error-a';session='saved-'+tag
        subprocess.run(['tmux','-L',socket,'-f','/dev/null','new-session','-d','-s',session,shell],check=True)
        print(json.dumps({'directory':str(directory),'tmux_socket':socket,'tmux_session':session}))
    elif a.action=='worker':return worker(a.directory.resolve())
    else:
        directory=a.directory.resolve();source=Path(read(directory/'launch.json')['source'])
        return analyze(source,directory)

if __name__=='__main__':sys.exit(main())
