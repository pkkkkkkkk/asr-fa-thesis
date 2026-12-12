#!/usr/bin/env python3
"""Local saved-output functional checks and provisional whole-recording aggregates; independent audit is separate."""
from collections import Counter,defaultdict
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys
from project_config import ROOT
from run_encoder_real_profile import durable,sha

def read(p):return json.loads(Path(p).read_text())
def stats(v):
    v=sorted(map(float,v));assert v and all(math.isfinite(x) for x in v)
    def pct(q):
        pos=(len(v)-1)*q;i=int(pos);return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(pos-i)
    return {'count':len(v),'mean':statistics.mean(v),'median':statistics.median(v),'min':v[0],'max':v[-1],'p95':pct(.95)}
def bootstrap6(d):
    assert len(d)==6;values=sorted(sum(d[i] for i in ids)/6 for ids in product(range(6),repeat=6))
    def pct(q):
        pos=(len(values)-1)*q;i=int(pos);return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i)
    return {'resamples':len(values),'method':'exact ordered replacement enumeration; linear percentiles','lower_ms':pct(.025),'upper_ms':pct(.975)}
def metric(y,g):
    import numpy as np
    assert y.shape==g.shape and np.isfinite(y).all() and np.isfinite(g).all()
    a=y.astype(np.float64).ravel();b=g.astype(np.float64).ravel();d=a-b;den=max(float(np.linalg.norm(b)),1e-30)
    return {'max_abs':float(np.max(np.abs(d))),'mean_abs':float(np.mean(np.abs(d))),
        'relative_l2':float(np.linalg.norm(d)/den),'absolute_l2':float(np.linalg.norm(d)),
        'cosine':float((a@b)/max(float(np.linalg.norm(a)*np.linalg.norm(b)),1e-30))}
def numeric_summary(rows):return {k:stats([r[k] for r in rows]) for k in rows[0]}

def verify_group(directory,group,plan):
    folder=directory/'private'/group;report=read(folder/'events.json');resource=read(folder/'resources.json');exits=read(folder/'worker-exits.json')
    assert report['status']=='completed' and resource['exit_code']==0 and not resource['remaining_processes']
    assert exits['all_zero'] and len(exits['workers'])==4 and all(v['returncode']==0 for v in exits['workers'].values())
    wanted=plan['groups'][group]['requests'];assert [r['request_id'] for r in report['requests']]==[r['request_id'] for r in wanted]
    worker={}
    for f,bundle in report['workers'].items():
        ids=[r['request_id'] for r in wanted if str(r['frames'])==f];events=bundle['events']
        assert [r['request_id'] for r in events]==ids and [r['worker_seq'] for r in events]==list(range(len(ids)))
        assert [r['ort_run_ordinal'] for r in events]==list(range(len(ids)))
        worker.update({r['request_id']:r for r in events})
    assert len(worker)==len(wanted)
    for r in report['requests']:
        a=r['parent_backend'];b=worker[r['request_id']]['session_run']
        assert a['start_ns']<=b['start_ns']<=b['end_ns']<=a['end_ns']
        assert r['output_shape']==worker[r['request_id']]['response_shape']
    snapshots=report['counters']
    for a,b in zip(snapshots,snapshots[1:]):
        rows=wanted[a['completed_requests']:b['completed_requests']]
        for f in a['workers']:
            expected=sum(r['frames']//100+25 for r in rows if str(r['frames'])==f)
            assert b['workers'][f]['completed']-a['workers'][f]['completed']==expected
    count=sum(snapshots[-1]['workers'][f]['completed']-snapshots[0]['workers'][f]['completed'] for f in snapshots[0]['workers'])
    assert count==(1123 if group=='functional' else 875)
    if group=='functional':
        providers=Counter()
        for bundle in report['workers'].values():
            events=read(bundle['profile'])
            providers.update(e['args']['provider'] for e in events if e.get('args',{}).get('provider'))
            assert {e['args']['op_name'] for e in events if e.get('args',{}).get('provider')=='CPUExecutionProvider'}=={'Split','Concat'}
        assert providers=={'VitisAIExecutionProvider':1123,'CPUExecutionProvider':72}
    else:assert report['profile_enabled'] is False and all(not v['metadata']['profile_enabled'] for v in report['workers'].values())
    return report

def audit(directory,target):
    import numpy as np
    directory=directory.resolve();target=target.resolve();base=(ROOT/'results/encoder-optcall').resolve()
    assert directory.is_relative_to(base) and target.is_relative_to(base) and not target.exists();target.mkdir(parents=True)
    plan=read(directory/'private/plan.json');functional=verify_group(directory,'functional',plan)
    windows={w['key']:w for c in plan['cases'] for w in c['windows']};by_call={c['call_id']:c for c in functional['calls']}
    candidate={};baseline={};references={};comparisons=defaultdict(list);individual=[];repeat=defaultdict(list)
    for call in functional['calls']:
        rows=[next(r for r in functional['requests'] if r['request_id']==rid) for rid in call['requests']]
        data=np.fromfile(directory/'private/functional'/call['output_file'],'<f4');assert sha(directory/'private/functional'/call['output_file'])==call['output_sha256']
        shape=[sum(windows[r['window_key']]['shape'][0] for r in rows),2048];data=data.reshape(shape);assert np.isfinite(data).all()
        old=np.concatenate([np.fromfile(windows[r['window_key']]['references']['baseline']['path'],'<f4').reshape(windows[r['window_key']]['shape']) for r in rows])
        cid=call['case_id'];candidate[cid]=data;baseline[cid]=old;repeat[cid].append(data.tobytes())
        refs={name:np.concatenate([np.fromfile(windows[r['window_key']]['references'][name]['path'],'<f4').reshape(windows[r['window_key']]['shape']) for r in rows]) for name in windows[rows[0]['window_key']]['references']}
        references[cid]=refs
    for case in plan['cases']:
        cid=case['id'];assert len(set(repeat[cid]))==1 and len(repeat[cid])==(3 if case['cohort']=='synthetic' else 1)
        y=candidate[cid];old=baseline[cid];metrics={}
        for ref,gold in references[cid].items():
            for name,out in [('candidate',y),('baseline',old)]:
                m=metric(out,gold);metrics[name+'_vs_'+ref]=m
                comparisons[case['cohort']+'_'+name+'_vs_'+ref].append(m)
        individual.append({'case_id':cid,'cohort':case['cohort'],'metrics':metrics})
    real=[r for r in individual if r['cohort']=='real'];assert len(real)==6
    directions={ref:{'improved':sum(r['metrics']['candidate_vs_'+ref]['relative_l2']<r['metrics']['baseline_vs_'+ref]['relative_l2'] for r in real),
        'equal':sum(r['metrics']['candidate_vs_'+ref]['relative_l2']==r['metrics']['baseline_vs_'+ref]['relative_l2'] for r in real),
        'worse':sum(r['metrics']['candidate_vs_'+ref]['relative_l2']>r['metrics']['baseline_vs_'+ref]['relative_l2'] for r in real)} for ref in ('cpu','gpu')}
    result={'status':'passed_local_saved_optcall_checks','plan_sha256':sha(directory/'private/plan.json'),
        'functional_windows':36,'functional_xrt_completed':1123,'whole_recordings':6,
        'numerical':{k:numeric_summary(v) for k,v in comparisons.items()},'whole_recording_error_direction_counts':directions,
        'numerical_acceptance':'pending','recognition_quality_evaluated':False,'independent_audit_in_this_tool':False,
        'scope':'fixed developer cohort; concatenate both windows before six-recording equal-weight statistics; full independent RAI and numerical audit is separate'}
    from audit_encoder_latency import parse_profiles
    adapted={'workers':{},'ready':functional['ready']};model_map={'models':{}}
    for f,bundle in functional['workers'].items():
        adapted['workers'][f]=dict(bundle,events=[dict(e,trace={'session_run':e['session_run']},phase='formal' if e['phase']=='real' else 'synthetic') for e in bundle['events']])
        e=read(Path(plan['models']['candidate'][f]['source'])/'evidence.json')
        model_map['models'][f]={'nodes':[{'index':m['index'],'stage':'frontend' if m['subgraph']=='frontend' else ('projection' if m['subgraph']=='projection' else 'transformer')} for m in e['meta_map']]}
    profile_requests,profile_counts,profile_clock=parse_profiles(directory,model_map,adapted)
    pooled=defaultdict(list)
    for call in functional['calls']:
        if call['phase']!='real':continue
        rows=[profile_requests[rid] for rid in call['requests']]
        for key in ('model_run_ms','provider_union_ms','outside_provider_union_ms','provider_overlap_ms'):
            pooled[key].append(sum(r[key] for r in rows))
        for stage in ('frontend','transformer','projection','cpu_split','cpu_concat'):
            pooled[stage+'_union_ms'].append(sum(r['stages'][stage]['union_ms'] for r in rows))
    assert profile_counts=={'frontend':79,'transformer':288,'projection':12,'cpu_split':12,'cpu_concat':12}
    result['functional_real_recording_profile_ms']={k:stats(v) for k,v in pooled.items()}
    result['functional_real_profile_event_counts']=profile_counts
    result['profile_scope']='separate functional profile group after six synthetic calls per shape; six whole-recording sums, not unprofiled steady-state performance or pure device time'
    groups=['r1-baseline','r1-candidate','r2-candidate','r2-baseline'];times=defaultdict(dict);rounds={}
    if all((directory/'private'/g/'events.json').exists() for g in groups):
        for group in groups:
            report=verify_group(directory,group,plan);formal=[r for r in report['calls'] if r['phase']=='formal'];assert len(formal)==6
            values=[]
            for call in formal:
                p=directory/'private'/group/call['output_file'];assert sha(p)==call['output_sha256']
                expected=candidate[call['case_id']] if group.endswith('candidate') else baseline[call['case_id']]
                assert p.read_bytes()==expected.astype('<f4').tobytes()
                value=(call['total']['end_ns']-call['total']['start_ns'])/1e6;values.append(value)
                times[call['case_id']][group]=value
            rounds[group]=stats(values)
        old=[];new=[]
        for case in [c for c in plan['cases'] if c['cohort']=='real']:
            row=times[case['id']];old.append((row['r1-baseline']+row['r2-baseline'])/2);new.append((row['r1-candidate']+row['r2-candidate'])/2)
        delta=[n-o for n,o in zip(new,old)]
        result['latency']={'baseline_ms':stats(old),'candidate_ms':stats(new),'candidate_minus_baseline_ms':stats(delta),'paired_bootstrap_95pct_ms':bootstrap6(delta),
            'rounds':rounds,'two_rounds_each_mean_more_than_2percent_faster':all(rounds[f'r{r}-candidate']['mean']<.98*rounds[f'r{r}-baseline']['mean'] for r in (1,2)),
            'aggregation':'two-round mean per recording, then six equal-weight recordings; profile/first/warmup excluded'}
        result['total_window_calls']=148;result['total_xrt_completed']=4623
    (target/'private').mkdir();durable(target/'private/recording-metrics.json',{'recordings':individual,'profile_requests':profile_requests,'profile_clock':profile_clock})
    durable(target/'summary.json',result);durable(target/'audit.json',{'status':result['status'],'summary_sha256':sha(target/'summary.json'),'new_inference_calls':0,'independent_audit':False})
    print(json.dumps({'status':result['status'],'output':str(target.relative_to(ROOT))}))
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
