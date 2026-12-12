#!/usr/bin/env python3
"""Recompute saved call-cost timing/profile aggregates; never run inference."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/encoder-call-cost/20261211T135540Z-758408'
FRAMES=(400,500,700,800)

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(v):
    v=sorted(v);assert v and all(math.isfinite(x) for x in v)
    a=(len(v)-1)*.95;i=int(a)
    return dict(count=len(v),mean_ms=statistics.mean(v),median_ms=statistics.median(v),
        p95_ms=v[i]+(v[min(i+1,len(v)-1)]-v[i])*(a-i),min_ms=v[0],max_ms=v[-1])
def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        assert b>=a
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return sum(b-a for a,b in out),out

def profile(path,f):
    events=read(path);runs=[e for e in events if e.get('name')=='model_run'];assert len(runs)==1
    run=runs[0];a=run['ts'];b=a+run['dur'];nodes=[e for e in events if e.get('args',{}).get('provider')]
    assert len(nodes)==f//100+27
    groups=defaultdict(list);npu_indices=[]
    for e in nodes:
        x=e['args'];assert e['ts']>=a and e['ts']+e['dur']<=b
        if x['provider']=='CPUExecutionProvider':
            assert x['op_name'] in ('Split','Concat');stage='cpu_'+x['op_name'].lower()
        else:
            assert x['provider']=='VitisAIExecutionProvider' and re.fullmatch(r'vitis_ai_ep_\d+',x['op_name'])
            index=int(re.fullmatch(r'VitisAIExecutionProvider_vitis_ai_ep_\d+_(\d+)_kernel_time',e['name']).group(1))
            npu_indices.append(index)
            out=x['output_type_shape'];assert len(out)==1 and set(out[0])=={'float'}
            shape=out[0]['float']
            if index<f//100:stage='frontend';assert shape==[13,1024]
            elif index<f//100+24:stage='transformer';assert shape==[f//100*13,1024]
            else:stage='projection';assert index==f//100+24 and shape==[f//100*13,2048]
        groups[stage].append(e)
    assert sorted(npu_indices)==list(range(f//100+25))
    result={}
    for stage,rows in groups.items():
        total=sum(e['dur'] for e in rows);covered,_=union([(e['ts'],e['ts']+e['dur']) for e in rows])
        result[stage]={'events':len(rows),'sum_ms':total/1000,'union_ms':covered/1000,'overlap_ms':(total-covered)/1000}
    covered,intervals=union([(e['ts'],e['ts']+e['dur']) for e in nodes])
    gaps=[intervals[0][0]-a,*[d[0]-c[1] for c,d in zip(intervals,intervals[1:])],b-intervals[-1][1]]
    total=sum(e['dur'] for e in nodes)
    return {'scope':'one first explicit forward per freshly created profiled shape worker; not steady state',
        'profile_sha256':sha(path),'model_run_ms':run['dur']/1000,'provider_groups':result,
        'provider_union_ms':covered/1000,'provider_sum_ms':total/1000,'provider_overlap_ms':(total-covered)/1000,
        'model_run_outside_provider_union_ms':(run['dur']-covered)/1000,'maximum_uncovered_gap_ms':max(gaps)/1000,
        'node_index_and_output_shape_agree':True,
        'device_time_separated':False}

def aggregate():
    plan=read(OLD/'private/plan.json');jobs=read(OLD/'private/jobs.json');saved=read(OLD/'summary.json')
    expected=[(r,b) for r in range(1,5) for b in (('gpu','npu') if r%2 else ('npu','gpu'))]
    assert [(r['round'],r['backend']) for r in jobs]==expected
    steady={b:defaultdict(list) for b in ('gpu','npu')};initial={b:{str(f):defaultdict(list) for f in FRAMES} for b in steady}
    rounds={};pairs=defaultdict(dict);source_hashes={};xrt=0
    for job in jobs:
        folder=OLD/'private'/job['tag'];base=folder/('output' if job['backend']=='gpu' else '')
        record=read(base/'native.json');source_hashes[job['tag']]=sha(base/'native.json')
        assert record['status']=='completed' and len(record['calls'])==6
        order=plan['cases'] if job['round']%2 else list(reversed(plan['cases']))
        assert [r['id'] for r in record['calls']]==[r['id'] for r in order]
        for row in record['calls']:
            t=row['timing'];res=t['total_ms']-sum(t[k] for k in ('prepare_ms','backend_ms','join_ms'));assert res>=-1e-6
            for k,v in dict(t,residual_ms=res).items():steady[job['backend']][k].append(v)
            pairs[(job['round'],row['id'])][job['backend']]=t['total_ms']
        rounds.setdefault(str(job['round']),{})[job['backend']]=statistics.mean(r['timing']['total_ms'] for r in record['calls'])
        for scope,key in [('first','first_by_shape'),('warmup','warmup')]:
            for row in record[key]:initial[job['backend']][str(row['frames'])][scope].append(row['timing']['total_ms'])
        if job['backend']=='npu':
            assert record['profiling_enabled'] is False
            assert record['formal_xrt_submitted']==record['formal_xrt_completed']==379
            def count(label):
                trace=(folder/'800'/(label+'.txt')).read_text()
                counts=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
                assert len(counts)==4 and all(a==b for a,b in counts)
                return sum(b for a,b in counts)
            xrt+=count('contexts-after-formal')-count('contexts-before-formal')
    steady={b:{k:stats(v) for k,v in rows.items()} for b,rows in steady.items()}
    for b in steady:
        for k in steady[b]:
            for field,v in steady[b][k].items():assert math.isclose(v,saved['steady_recording_call_ms'][b][k][field],rel_tol=1e-10,abs_tol=1e-9)
    profiles={str(f):profile(next((OLD/'private/diagnostic'/str(f)).glob('profile_*.json')),f) for f in FRAMES}
    assert xrt==1516 and len(pairs)==24
    # No source IDs, individual sample timings or tensor values are published.
    return {'status':'passed_saved_latency_boundary_recalculation','source_run':str(OLD.relative_to(ROOT)),
        'no_new_inference':True,'recordings':6,'windows_per_round':12,'rounds':4,
        'steady_recording_call_ms':steady,'round_mean_ms':rounds,
        'paired_npu_minus_gpu_ms':stats([r['npu']-r['gpu'] for r in pairs.values()]),
        'first_and_warmup_by_shape_ms':{b:{f:{k:stats(v) for k,v in rows.items()} for f,rows in shapes.items()} for b,shapes in initial.items()},
        'profile_diagnostics_by_shape':profiles,'formal_xrt_submitted_and_completed':xrt,
        'private_record_hashes':source_hashes,
        'boundary':'ready contiguous CPU F32 Mel -> ordered concatenated CPU F32 embedding; two serial windows per recording',
        'process_chain':'supervisor -> NPU scheduler -> four resident shape-isolated ORT workers; one session per worker; synchronous multiprocessing.Connection pickle IPC',
        'unresolved':'stable IPC vs session.run split; EPContext intervals include host runtime, conversions, handoff, execution and waits',
        'initialization':'fresh process/library/model sessions; OS file cache not cleared',
        'quality_or_numerical_acceptance_concluded':False}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    allowed=(ROOT/'results/encoder-latency').resolve();target=a.output.resolve();assert target.is_relative_to(allowed)
    target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists()
    start=time.perf_counter();report=aggregate();report['audit_wall_s']=time.perf_counter()-start
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'output':str(target.relative_to(ROOT))}))
if __name__=='__main__':main()
