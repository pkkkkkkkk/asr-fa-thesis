"""Recompute paired Encoder results and inspect actual fused native payloads without inference."""
import argparse
from collections import Counter,defaultdict
import copy
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

from project_config import ROOT,asset,load_config
from run_encoder_real_profile import LOCK,available,durable,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_pairfusion import BASE,IMPROVED,GIB,limits
from encoder_optaudit_stats import distribution,latency_summary,numerical_summary
from audit_encoder_diagnostics import distance,interval_union
from audit_encoder_optaudit import native_archive,file_hashes


def read(p):return json.loads(Path(p).read_text())


def array(info):
    import numpy as np
    path=Path(info['path']);assert sha(path)==info['sha256']
    a=np.fromfile(path,'<f4').reshape(info['shape']);assert np.isfinite(a).all()
    return a


def audit_components(build,target):
    import numpy as np
    import onnx
    from wide_gemm_probe import make_model
    settings=read(build/'build.json');records=[];cache={};pair_count=0;body_files=0
    for frames,groups in settings['groups'].items():
        for start,path in groups.items():
            source=Path(path);p=read(source/'prepared.json');e=read(source/'evidence.json')
            assert p['count']==settings['count'] and p['start']==int(start) and p['frames']==int(frames)
            for phase in ('prepare','execute'):
                resource=read(source/phase/'resources.json')
                assert resource['exit_code']==0 and not resource['remaining_processes']
            original=onnx.load(source/'original.onnx');candidate=onnx.load(source/'model.onnx')
            originals=[onnx.load(Path(v['path'])) for v in p['original_models']]
            for v in p['original_models']:
                assert sha(v['path'])==v['sha256']
                contract_path=Path(v['path']).parent/'diagnostic.json'
                if contract_path.exists():
                    assert read(contract_path)['model_sha256']==v['sha256']
                else:
                    # Tail models have their contracts on the lowered graph, so verify
                    # the original subset directly against the saved M2 reference graph.
                    reference_path=Path(p['source_stages'])/'reference/model.onnx'
                    reference=onnx.load(reference_path,load_external_data=False)
                    ref_nodes={n.output[0]:n.SerializeToString() for n in reference.graph.node}
                    ref_tensors={t.name:t for t in reference.graph.initializer}
                    model=originals[p['original_models'].index(v)]
                    assert all(n.SerializeToString()==ref_nodes[n.output[0]] for n in model.graph.node)
                    for tensor in model.graph.initializer:
                        stored=copy.deepcopy(ref_tensors[tensor.name])
                        expected=onnx.numpy_helper.to_array(stored,base_dir=str(reference_path.parent))
                        actual=onnx.numpy_helper.to_array(tensor)
                        assert actual.shape==expected.shape and actual.dtype==expected.dtype and actual.tobytes()==expected.tobytes()
                    del reference,ref_nodes,ref_tensors,stored,expected,actual
            assert [n.SerializeToString() for n in original.graph.node]==[n.SerializeToString() for m in originals for n in m.graph.node]
            tensors={t.name:t.SerializeToString() for m in originals for t in m.graph.initializer}
            assert tensors=={t.name:t.SerializeToString() for t in original.graph.initializer}
            rebuilt=make_model(original,'tile1024x512-heads3d')
            assert rebuilt.SerializeToString()==candidate.SerializeToString()
            assert sha(source/'model.onnx')==p['model_sha256']
            for c in p['cases']:
                x,y=array(c['input']),array(c['expected'])
                for key in ('cpu_checks',):
                    assert all(v['max_abs']<=1e-4 and v['mean_abs']<=1e-5 and v['relative_l2']<=1e-4 for v in c[key])
                rs=e['cases'][c['name']]['runs'];assert len(rs)==3
                values=[array(r) for r in rs];assert len({v.tobytes() for v in values})==1
                metric=distance(values[0],y)
                for key in ('max_abs','mean_abs','relative_l2'):assert math.isclose(metric[key],e['cases'][c['name']]['vs_cpu'][key],abs_tol=1e-10)
            assert e['assignment'].get('VAIML',0)>0 and e['assignment'].get('CPU',0)==0
            profile=read(Path(e['profile']));counts=Counter(v['args']['provider'] for v in profile if v.get('args',{}).get('provider'))
            assert counts=={'VitisAIExecutionProvider':15} and e['xrt']=={'submitted':15,'completed':15}
            trace=(source/'after.txt').read_text()
            raw=[tuple(map(int,v)) for v in re.findall(r'\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
            assert raw==[(15,15)]
            pair_count+=1
            records.append({'frames':int(frames),'start':int(start),'count':p['count'],'graph_nodes':e['assignment']['VAIML'],
                'cases':5,'saved_outputs':15,'xrt_completed':15,'same_source_parameters_and_full_attention':True})
            del original,candidate,originals,rebuilt,tensors
        modeldir=build/'models'/frames
        e=read(modeldir/'evidence.json');assert e['model_sha256']==sha(modeldir/'encoder.onnx') and e['context_sha256']==sha(modeldir/'encoder_contexts.bin')
        packed=native_archive(ROOT,modeldir/'encoder_contexts.bin',target/('native-'+frames),cache)
        assert packed['rai_sha256']==e['rai_sha256']
        baseline=IMPROVED/'prepared/models'/frames
        model=onnx.load(modeldir/'encoder.onnx',load_external_data=False)
        old=onnx.load(baseline/'encoder.onnx',load_external_data=False)
        chunk=int(frames)//100
        ep=[n for n in model.graph.node if n.op_type=='EPContext'];assert len(ep)==chunk+24//settings['count']+1
        assert [n.SerializeToString() for n in old.graph.node if n.op_type!='EPContext']==[n.SerializeToString() for n in model.graph.node if n.op_type!='EPContext']
        defs=packed['package']['metaDef'];assert len(ep)==len(defs)
        for i,(node,meta) in enumerate(zip(ep,defs)):
            attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
            assert attrs['index']==i and attrs['main_context']==int(i==0) and attrs['ep_cache_context']==b'encoder_contexts.bin'
            assert list(node.input)==meta['inputs'] and list(node.output)==meta['outputs']
        old_defs=read(baseline/'compiled/subgraphs_cache.json')['metaDef']
        expected=[(x['inputs'],x['outputs']) for x in old_defs[:chunk]]
        for start in range(0,24,settings['count']):expected.append((old_defs[chunk+start]['inputs'],old_defs[chunk+start+settings['count']-1]['outputs']))
        expected.append((old_defs[-1]['inputs'],old_defs[-1]['outputs']))
        assert [(list(n.input),list(n.output)) for n in ep]==expected
        for name,component in e['components'].items():
            actual=packed['directory']/name
            if name in ('frontend','projection'):
                expect=baseline/'compiled'/name
                assert file_hashes(actual)==file_hashes(expect);body_files+=len(file_hashes(actual))
            else:
                source=Path(component['source']);decoded=native_archive(ROOT,source/'context.onnx_VITISAI.bin',target/(frames+'-'+name),cache)
                expect=decoded['directory']/component['native_name']
                a,b=file_hashes(actual),file_hashes(expect);assert set(a)==set(b)
                for key in a:
                    if key=='partition-info.json':
                        v,w=read(actual/key),read(expect/key);assert v.pop('modelname')==name;w.pop('modelname');assert v==w
                    else:assert a[key]==b[key]
    return {'groups':records,'fused_groups_verified':pair_count,'fused_case_outputs_verified':pair_count*15,
            'fused_compile_execution_xrt':pair_count*15,'unchanged_frontend_projection_payload_files':body_files,
            'actual_embedded_native_payloads_verified':True,'new_model_inference':False}


def duration(span):
    assert span['end_ns']>=span['start_ns']
    return (span['end_ns']-span['start_ns'])/1e6


def raw_counter(folder,record,pid):
    txt=(folder/record['snapshot']).read_text()
    values=[tuple(map(int,x)) for x in re.findall(r'\|\s*'+str(pid)+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',txt)]
    assert values and all(a==b for a,b in values)
    assert sum(a for a,b in values)==record['submitted']==record['completed']
    return record['completed']


def group_check(run,group,plan,*,baseline_group_size=1):
    import numpy as np
    folder=run/'private'/group;report=read(folder/'events.json');manifest=plan['groups'][group]
    resource=read(folder/'resources.json');exits=read(folder/'worker-exits.json')
    assert resource['exit_code']==0 and not resource['remaining_processes'] and exits['all_zero']
    assert len(exits['workers'])==4 and all(v['returncode']==0 for v in exits['workers'].values())
    assert [r['request_id'] for r in report['requests']]==[r['request_id'] for r in manifest['requests']]
    assert baseline_group_size in (1,4)
    functional=group=='functional';count=24//baseline_group_size if group.endswith('baseline') else 24//plan['count']
    assert report['profile_enabled']==functional
    parent={r['request_id']:r for r in report['requests']};worker={};profiles={}
    for f,bundle in report['workers'].items():
        assert read(folder/f/'events.json')==bundle
        wanted=[r['request_id'] for r in manifest['requests'] if str(r['frames'])==f]
        assert wanted==[r['request_id'] for r in bundle['events']]==bundle['metadata']['registered_request_ids']
        assert bundle['metadata']['profile_enabled']==functional
        assert [r['worker_seq'] for r in bundle['events']]==list(range(len(wanted)))
        assert [r['ort_run_ordinal'] for r in bundle['events']]==list(range(len(wanted)))
        worker.update({r['request_id']:r for r in bundle['events']})
        if functional:
            events=read(Path(bundle['profile']));runs=sorted([e for e in events if e.get('name')=='model_run'],key=lambda e:e['ts'])
            assert len(runs)==len(wanted)
            for call,actual in zip(bundle['events'],runs):
                a,b=actual['ts'],actual['ts']+actual['dur'];nodes=[e for e in events if e.get('args',{}).get('provider') and a<=e['ts']<=e['ts']+e['dur']<=b]
                providers=Counter(e['args']['provider'] for e in nodes)
                assert providers=={'VitisAIExecutionProvider':int(f)//100+count+1,'CPUExecutionProvider':2}
                stages=defaultdict(list);indexes=[]
                for e in nodes:
                    args=e['args']
                    if args['provider']=='CPUExecutionProvider':assert args['op_name'] in ('Split','Concat');stage=args['op_name']
                    else:
                        index=int(re.fullmatch(r'VitisAIExecutionProvider_vitis_ai_ep_\d+_(\d+)_kernel_time',e['name'])[1]);indexes.append(index)
                        stage='frontend' if index<int(f)//100 else 'transformer' if index<int(f)//100+count else 'projection'
                        shape=[13,1024] if stage=='frontend' else [int(f)//100*13,2048 if stage=='projection' else 1024]
                        assert args['output_type_shape']==[{'float':shape}]
                    stages[stage].append((e['ts'],e['ts']+e['dur']))
                assert sorted(indexes)==list(range(int(f)//100+count+1))
                covered=interval_union([x for vs in stages.values() for x in vs])
                profiles[call['request_id']]={'model_run_ms':actual['dur']/1000,'provider_union_ms':covered/1000,
                    'outside_provider_union_ms':(actual['dur']-covered)/1000,
                    **{k+'_ms':interval_union(v)/1000 for k,v in stages.items()}}
    assert set(parent)==set(worker)
    for rid,row in parent.items():
        own=worker[rid];a,b=row['parent_backend'],own['session_run']
        assert a['start_ns']<=b['start_ns']<=b['end_ns']<=a['end_ns']
        assert own['response_shape']==row['output_shape']
    for snap in report['counters']:
        completed=manifest['requests'][:snap['completed_requests']]
        for f,item in snap['workers'].items():
            value=raw_counter(folder/f,item,report['ready'][f]['pid'])
            assert value==sum(r['frames']//100+count+1 for r in completed if str(r['frames'])==f)
    first,last=report['counters'][0],report['counters'][-1]
    xrt=sum(last['workers'][f]['completed']-first['workers'][f]['completed'] for f in first['workers'])
    windows={w['key']:w for c in plan['cases'] for w in c['windows']};calls=[]
    for call in report['calls']:
        rows=[parent[rid] for rid in call['requests']]
        actual=folder/call['output_file'];assert sha(actual)==call['output_sha256']
        blob=b''.join(Path(row['output_file']).read_bytes() for row in rows);assert blob==actual.read_bytes()
        for row in rows:
            w=windows[row['window_key']];v=np.fromfile(row['output_file'],'<f4').reshape(w['shape']);assert np.isfinite(v).all()
            expected=Path(w['references']['baseline']['path']) if group.endswith('baseline') else run/'private/functional'/(w['key']+'.candidate.f32')
            assert Path(row['output_file'])==expected and sha(expected)==row['output_sha256']
            cpu=np.fromfile(w['references']['cpu']['path'],'<f4').reshape(w['shape'])
            metric=distance(v,cpu);assert metric['missing_nonzero_rows']==metric['missing_nonzero_columns']==0
        whole=duration(call['total']);prepare=sum(map(duration,call['prepare']));backend=sum(map(duration,call['backend']));join=duration(call['join'])
        assert whole-prepare-backend-join>=-1e-6
        item={'case_id':call['case_id'],'phase':call['phase'],'repeat':call['repeat'],'total_ms':whole,
            'round':1 if group.startswith('r1') else 2,'backend':'baseline' if group.endswith('baseline') else 'candidate'}
        if functional and call['phase']=='real':item['profile_ms']={k:sum(profiles[rid][k] for rid in call['requests']) for k in profiles[call['requests'][0]]}
        calls.append(item)
    return calls,xrt,resource


def compute(directory,run):
    import numpy as np
    limits(6)
    plan=read(run/'private/plan.json');build=Path(plan['build']);assert read(run/'result.json')['status']=='completed'
    launch=read(run/'launch.json')
    for name,digest in launch['source_hashes'].items():assert sha(run/'sources'/name)==digest
    assert sha(build/'build.json')==plan['build_manifest_sha256']
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(w['mel'])==w['mel_sha256']
            for ref in w['references'].values():assert sha(ref['path'])==ref['sha256']
    for models in plan['models'].values():
        for model in models.values():
            source=Path(model['source'])
            assert sha(source/'encoder.onnx')==model['model_sha256']
            assert sha(source/'encoder_contexts.bin')==model['context_sha256']
    private=directory/'private';private.mkdir()
    compiled=audit_components(build,private/'native')
    outputs={};timings=[];profiles=[];resources=[];total_xrt=0
    for group in ('functional','r1-baseline','r1-candidate','r2-candidate','r2-baseline'):
        rows,xrt,resource=group_check(run,group,plan);resources.append(resource);total_xrt+=xrt
        if group=='functional':profiles=[r['profile_ms'] for r in rows if r['phase']=='real']
        else:timings.extend(row for row in rows if row['phase']=='formal')
    functional=read(run/'private/functional/events.json');records=[];synthetic=[];byte_equal=Counter()
    for case in plan['cases']:
        windows=case['windows'];refs={k:np.concatenate([np.fromfile(w['references'][k]['path'],'<f4').reshape(w['shape']) for w in windows]) for k in windows[0]['references']}
        joined=np.concatenate([np.fromfile(run/'private/functional'/(w['key']+'.candidate.f32'),'<f4').reshape(w['shape']) for w in windows])
        saved=[x for x in functional['calls'] if x['case_id']==case['id']]
        assert len(saved)==(3 if case['cohort']=='synthetic' else 1)
        assert all(joined.tobytes()==(run/'private/functional'/s['output_file']).read_bytes() for s in saved)
        same=joined.tobytes()==refs['baseline'].tobytes();byte_equal[case['cohort']]+=int(same)
        if case['cohort']=='real':
            item={'case_id':case['id'],'baseline':{k:distance(refs['baseline'],refs[k]) for k in ('cpu','gpu')},
                'candidate':{k:distance(joined,refs[k]) for k in ('cpu','gpu')}}
            records.append(item)
        else:synthetic.append({'case':case['id'],'frames':windows[0]['frames'],'same_bytes_as_baseline':same,
                              'baseline_vs_cpu':distance(refs['baseline'],refs['cpu']),'candidate_vs_cpu':distance(joined,refs['cpu'])})
    order=[c['id'] for c in plan['cases'] if c['cohort']=='real'];latency,pairs=latency_summary(timings,order)
    numerical=numerical_summary(records)
    durable(private/'recording-pairs.json',{'timings':timings,'recordings':records,'latency_pairs':pairs})
    summary={'status':'passed_saved_pairfusion_audit','evaluation_run':str(run.relative_to(ROOT)),
        'build_run':str(build.relative_to(ROOT)),'baseline':'e0358eb in120/out120 frontend candidate',
        'compiled':compiled,'functional_windows':36,'formal_and_warmup_windows':112,'total_full_window_calls':148,
        'full_xrt_submitted_completed':total_xrt,'identical_recordings_to_baseline':byte_equal['real'],
        'identical_synthetic_cases_to_baseline':byte_equal['synthetic'],'synthetic_cases':synthetic,
        'numerical':numerical,'latency':latency,'functional_profile_recording_ms':{k:distribution([p[k] for p in profiles]) for k in profiles[0]},
        'resources':{'peak_sampled_tree_rss_bytes':max(v['peak_sampled_bytes'] for v in resources),
            'minimum_host_available_bytes':min(v['min_host_available_bytes'] for v in resources),'all_groups_exit_zero':True},
        'audit_scope':'Separate saved-evidence implementation; same single author as experiment. No new model inference during audit.',
        'numerical_acceptance':'pending','recognition_quality_evaluated':False,'default_deployment_changed':False,
        'privacy':'Only anonymous six-recording aggregates, synthetic inputs and model provenance are public. Raw records and arrays remain server local.'}
    assert total_xrt==2967
    durable(directory/'summary.json',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['launch','worker','compute'])
    p.add_argument('directory',nargs='?',type=Path);p.add_argument('--run',type=Path)
    a=p.parse_args();os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes() and read(a.run/'result.json')['status']=='completed'
        d=BASE/('audit-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]);d.mkdir(parents=True)
        shutil.copyfile(__file__,d/'auditor.py');durable(d/'launch.json',{'run':str(a.run.resolve()),'auditor_sha256':sha(d/'auditor.py')})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
            'timeout','--signal=TERM','600s','python3','-B',d/'auditor.py','worker',d]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','encoder-pairfusion','-f','/dev/null','new-session','-d','-s','audit-'+uuid.uuid4().hex[:6],shell],check=True);print(d)
    elif a.action=='compute':compute(a.directory,Path(read(a.directory/'launch.json')['run']))
    else:
        limits(6);d=a.directory;result={'status':'running','additional_inference':False}
        try:
            with LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not model_processes()
                cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',asset(load_config(),'npu_runtime_root')/'venv/bin/python','-B',d/'auditor.py','compute',d]
                z=guarded(cmd,d,{'memory_enforcement':'6GiB AS; 4GiB aggregate sampled RSS',
                    'host_reserve_gib':8,'rss_stop_gib':4,'child_timeout_s':480})
                assert z['exit_code']==0;result['status']='completed'
        except BaseException as exc:traceback.print_exc();result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        durable(d/'result.json',result);return int(result['status']!='completed')


if __name__=='__main__':sys.exit(main())
