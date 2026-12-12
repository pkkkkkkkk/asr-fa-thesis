#!/usr/bin/env python3
"""Server-local saved latency audit. Publish only six-recording aggregate statistics."""
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import uuid
from project_config import ROOT
from run_encoder_real_profile import durable,sha

def read(p):return json.loads(Path(p).read_text())
def ms(s):return (s['end_ns']-s['start_ns'])/1e6
def stats(values):
    v=sorted(values);assert v and all(math.isfinite(x) for x in v);a=(len(v)-1)*.95;i=int(a)
    return {'count':len(v),'mean_ms':statistics.mean(v),'median_ms':statistics.median(v),
        'p95_ms':v[i]+(v[min(i+1,len(v)-1)]-v[i])*(a-i),'min_ms':v[0],'max_ms':v[-1]}
def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        assert b>=a
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return sum(b-a for a,b in out),out

def count_raw(folder,value):
    text=(folder/value['snapshot']).read_text();pid=value['pid']
    counts=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*'+str(pid)+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',text)]
    assert counts and all(x==y for x,y in counts)
    assert sum(x for x,y in counts)==value['submitted'] and sum(y for x,y in counts)==value['completed']

def parse_profiles(directory,plan,group):
    folder=directory/'private/diagnostic';by_id={};coverage=Counter();clock=[]
    for f,worker in group['workers'].items():
        f=int(f);events=read(worker['profile']);runs=sorted([e for e in events if e.get('name')=='model_run'],key=lambda e:e['ts'])
        own=worker['events'];assert len(runs)==len(own)
        lower=[];upper=[]
        for ordinal,(run,row) in enumerate(zip(runs,own)):
            assert row['ort_run_ordinal']==ordinal
            a=run['ts'];b=a+run['dur'];trace=row['trace'];wall=trace['session_run'];assert run['dur']/1000<=ms(wall)+.1
            lower.append(wall['start_ns']-a*1000);upper.append(wall['end_ns']-b*1000)
            nodes=[e for e in events if e.get('args',{}).get('provider') and e['ts']>=a and e['ts']+e['dur']<=b]
            assert len(nodes)==f//100+27
            mapped={n['index']:n for n in plan['models'][str(f)]['nodes']};seen=set();groups=defaultdict(list)
            for e in nodes:
                x=e['args'];provider=x['provider']
                if provider=='CPUExecutionProvider':assert x['op_name'] in ('Split','Concat');stage='cpu_'+x['op_name'].lower()
                else:
                    assert provider=='VitisAIExecutionProvider'
                    match=re.fullmatch(r'VitisAIExecutionProvider_vitis_ai_ep_(\d+)_(\d+)_kernel_time',e['name']);assert match
                    index=int(match.group(2));assert int(match.group(1))==index+1 and x['op_name']==f'vitis_ai_ep_{index+1}'
                    assert index in mapped and index not in seen;seen.add(index);stage=mapped[index]['stage']
                    expected=[13,1024] if stage=='frontend' else [f//100*13,2048 if stage=='projection' else 1024]
                    assert x['output_type_shape']==[{'float':expected}]
                groups[stage].append((e['ts'],e['ts']+e['dur']))
            assert seen==set(mapped) and Counter({k:len(v) for k,v in groups.items()})=={'frontend':f//100,'transformer':24,'projection':1,'cpu_split':1,'cpu_concat':1}
            intervals=[i for values in groups.values() for i in values];covered,merged=union(intervals)
            total=sum(v-u for u,v in intervals);gaps=[merged[0][0]-a,*[d[0]-c[1] for c,d in zip(merged,merged[1:])],b-merged[-1][1]]
            profile={'request_id':row['request_id'],'ort_run_ordinal':ordinal,'model_run_ms':run['dur']/1000,
                'provider_union_ms':covered/1000,'provider_sum_ms':total/1000,'provider_overlap_ms':(total-covered)/1000,
                'outside_provider_union_ms':(run['dur']-covered)/1000,'maximum_gap_ms':max(gaps)/1000,
                'stages':{k:{'events':len(v),'sum_ms':sum(y-x for x,y in v)/1000,'union_ms':union(v)[0]/1000} for k,v in groups.items()}}
            by_id[row['request_id']]=profile
            if row['phase']=='formal':coverage.update({k:len(v) for k,v in groups.items()})
        lo=max(lower);hi=min(upper);assert lo<=hi+2000,'No consistent ORT relative-clock offset inside worker brackets'
        meta=group['ready'][str(f)];candidate=meta['profiling_start_time_ns'];sample=meta['clock_samples']
        mapped_api=candidate-sample['realtime_ns']+sample['perf_ns']
        clock.append({'frames':f,'offset_lower_ns':lo,'offset_upper_ns':hi,
            'api_start_ns_within_offset_bounds':lo-2000<=candidate<=hi+2000,
            'mapped_api_ns':mapped_api,'mapped_api_within_offset_bounds':lo<=mapped_api<=hi,
            'mapped_api_distance_to_center_us':abs(mapped_api-(lo+hi)/2)/1000,'offset_interval_width_us':(hi-lo)/1000,
            'association':'registered request order and one synchronous session.run at a time; relative profile intervals checked inside worker brackets'})
    return by_id,dict(coverage),clock

def audit(directory,target=None):
    import numpy as np
    directory=directory.resolve();assert directory.is_relative_to((ROOT/'results/encoder-latency').resolve())
    target=Path(target).resolve() if target is not None else (directory/('audit-'+uuid.uuid4().hex[:6]) if (directory/'summary.json').exists() else directory)
    assert target.is_relative_to((ROOT/'results/encoder-latency').resolve())
    if target!=directory:target.mkdir(parents=True,exist_ok=False)
    (target/'private').mkdir(exist_ok=True)
    plan=read(directory/'private/plan.json');launch=read(directory/'launch.json')
    for n,digest in launch['source_hashes'].items():assert sha(directory/'sources'/n)==digest
    windows={w['key']:w for c in plan['cases'] for w in c['windows']}
    for w in windows.values():
        assert sha(w['mel'])==w['mel_sha256'] and sha(w['expected'])==w['expected_sha256'] and sha(w['cpu'])==w['cpu_sha256']
    for f,m in plan['models'].items():assert sha(Path(m['source'])/'encoder.onnx')==m['model_sha256'] and sha(Path(m['source'])/'encoder_contexts.bin')==m['context_sha256']
    public_nested=defaultdict(lambda:defaultdict(list));initialization={};measurements=defaultdict(lambda:defaultdict(list));nested=defaultdict(lambda:defaultdict(list));clipped=defaultdict(lambda:defaultdict(list));pairs=defaultdict(dict)
    private_details={};groups={};total_xrt=0;resources=[];clock_roundtrips=[]
    for g,expected_requests,expected_xrt in [('main',112,2012),('diagnostic',28,875)]:
        folder=directory/'private'/g;record=read(folder/'events.json');groups[g]=record
        r=read(folder/'resources.json') if (folder/'resources.json').exists() else None
        # When called by the live supervisor, this group has already exited and resources are final.
        assert r is not None and r['exit_code']==0 and not r['remaining_processes'];resources.append(r)
        assert record['status']=='completed' and record['profiling_enabled']==(g=='diagnostic')
        exits=read(folder/'worker-exits.json');assert exits['all_zero'] and len(exits['workers'])==4 and all(v['returncode']==0 for v in exits['workers'].values())
        initialization[g]={'four_worker_spawn_to_ready_sum_ms':sum(ms(v['spawn_to_ready']) for v in record['ready'].values()),'four_session_constructor_sum_ms':sum(ms(v['session_load']) for v in record['ready'].values()),'scope':'fresh four shape-isolated processes/sessions, sequential initialization, OS file cache unchanged'}
        registered=plan['groups'][g]['requests'];assert len(registered)==expected_requests
        parent=record['requests'];assert [x['request_id'] for x in parent]==[x['request_id'] for x in registered]
        worker={}
        for f,bundle in record['workers'].items():
            assert read(folder/f/'events.json')['events']==bundle['events']
            wanted=[x for x in registered if str(x['frames'])==f];actual=bundle['events']
            assert [x['request_id'] for x in actual]==[x['request_id'] for x in wanted]
            assert [x['worker_seq'] for x in actual]==list(range(len(actual)))
            assert len({x['request_id'] for x in actual})==len(actual)
            worker.update({x['request_id']:x for x in actual})
        assert set(worker)=={x['request_id'] for x in parent}
        parent_by={x['request_id']:x for x in parent}
        for clock in record['clock_checks']:
            assert clock['offset_lower_ns']<=0<=clock['offset_upper_ns'];clock_roundtrips.append(ms(clock['parent']))
        snapshots=record['counters'];assert len({s['file_label'] for s in snapshots})==len(snapshots)
        for snap in snapshots:
            for f,value in snap['workers'].items():count_raw(folder/f,value)
        for a,b in zip(snapshots,snapshots[1:]):
            rows=registered[a['completed_requests']:b['completed_requests']]
            for f in a['workers']:
                wanted=sum(x['frames']//100+25 for x in rows if str(x['frames'])==f and x['phase']!='control')
                assert b['workers'][f]['completed']-a['workers'][f]['completed']==wanted
        completed=sum(snapshots[-1]['workers'][f]['completed']-snapshots[0]['workers'][f]['completed'] for f in snapshots[0]['workers'])
        assert completed==expected_xrt;total_xrt+=completed
        for call in record['calls']:
            ids=call['requests'];rows=[parent_by[i] for i in ids];own=[worker[i] for i in ids]
            total=ms(call['total']);prepare=sum(map(ms,call['prepare']));backend=sum(map(ms,call['backend']));join=ms(call['join']);residual=total-prepare-backend-join
            assert residual>=-1e-5 and all(ms(s)>=0 for s in [call['total'],call['join'],*call['prepare'],*call['backend']])
            output=folder/call['output_file'];gold=b''.join(Path(windows[x['window_key']]['expected']).read_bytes() for x in rows)
            assert output.read_bytes()==gold and sha(output)==call['output_sha256']
            actual=np.fromfile(output,'<f4');assert np.isfinite(actual).all()
            assert len(actual)==sum(math.prod(windows[x['window_key']]['shape']) for x in rows)
            offset=0
            for row in rows:
                w=windows[row['window_key']];n=math.prod(w['shape']);y=actual[offset:offset+n].reshape(w['shape']);offset+=n
                cpu=np.fromfile(w['cpu'],'<f4').reshape(w['shape'])
                assert not np.any(np.all(y==0,axis=1)&np.any(cpu!=0,axis=1))
                assert not np.any(np.all(y==0,axis=0)&np.any(cpu!=0,axis=0))
            key=f'{g}_{call["phase"]}_{call["mode"]}'
            vals={'total_ms':total,'prepare_ms':prepare,'backend_ms':backend,'join_ms':join,'orchestration_residual_ms':residual,
                'parent_process_cpu_ms':call['total']['process_cpu_ns']/1e6}
            if call['mode'] in ('B','P'):
                run=prefix=suffix=cpu=0;call_nested=defaultdict(float)
                for row,w in zip(rows,own):
                    pt=row['trace'];wt=w['trace']
                    assert pt['request_payload_bytes']==wt['request_payload_bytes'] and pt['response_payload_bytes']==wt['response_payload_bytes']
                    assert row['output_shape']==w['response_shape']==windows[row['window_key']]['shape']
                    stage='cached_output_lookup' if call['phase']=='control' else 'session_run';s=wt[stage];envelope=row['parent_backend']
                    assert envelope['start_ns']<=s['start_ns']<=s['end_ns']<=envelope['end_ns']
                    run+=ms(s);cpu+=s['process_cpu_ns']/1e6;prefix+=(s['start_ns']-envelope['start_ns'])/1e6;suffix+=(envelope['end_ns']-s['end_ns'])/1e6
                    for side,trace in [('parent',pt),('worker',wt)]:
                        for name,v in trace.items():
                            if isinstance(v,dict) and 'start_ns' in v:
                                nested[key][side+'_'+name+'_ms'].append(ms(v))
                                clipped_value=max(0,min(v['end_ns'],envelope['end_ns'])-max(v['start_ns'],envelope['start_ns']))/1e6
                                clipped[key][side+'_'+name+'_ms'].append(clipped_value)
                                call_nested[side+'_'+name+'_ms']+=clipped_value
                    call_nested['worker_received_to_body_start_ms']+=(s['start_ns']-wt['request_deserialize']['end_ns'])/1e6
                if call['phase'] in ('formal','control'):
                    for name,v in call_nested.items():public_nested[key][name].append(v)
                vals.update(worker_body_ms=run,worker_body_process_cpu_ms=cpu,external_envelope_ms=prefix+suffix,
                    dispatch_to_body_ms=prefix,body_to_parent_return_ms=suffix)
                assert math.isclose(backend,run+prefix+suffix,abs_tol=1e-6)
            for k,v in vals.items():measurements[key][k].append(v)
            if g=='main' and call['phase'] in ('formal','control'):pairs[(call['phase'],call['round'],call['case_id'])][call['mode']]=total
            if g=='diagnostic' and call['phase']=='formal':
                for rid,v in call['xrt_request_intervals'].items():
                    count_raw(folder/str(parent_by[rid]['frames']),v['before']);count_raw(folder/str(parent_by[rid]['frames']),v['after'])
                    assert v['after']['completed']-v['before']['completed']==parent_by[rid]['frames']//100+25
        private_details[g]={'request_count':len(parent),'xrt_completed':completed,'request_registration_verified':True}
    assert total_xrt==2887
    profile_by,coverage,profile_clock=parse_profiles(directory,plan,groups['diagnostic'])
    profile_aggregates=defaultdict(list)
    for call in groups['diagnostic']['calls']:
        if call['phase']!='formal':continue
        rows=[profile_by[rid] for rid in call['requests']]
        for k in ('model_run_ms','provider_union_ms','provider_sum_ms','provider_overlap_ms','outside_provider_union_ms'):
            profile_aggregates[k].append(sum(r[k] for r in rows))
        for stage in ('frontend','transformer','projection','cpu_split','cpu_concat'):
            profile_aggregates[stage+'_union_ms'].append(sum(r['stages'][stage]['union_ms'] for r in rows))
    assert coverage=={'frontend':79,'transformer':288,'projection':12,'cpu_split':12,'cpu_concat':12}
    assert all(set(v)=={'A','B'} for v in pairs.values())
    perturbation={phase:{'B_minus_A_ms':stats([r['B']-r['A'] for (p,_,_),r in pairs.items() if p==phase]),
        'ratio_of_mean_B_over_A':statistics.mean(r['B'] for (p,_,_),r in pairs.items() if p==phase)/statistics.mean(r['A'] for (p,_,_),r in pairs.items() if p==phase)} for phase in ('formal','control')}
    # Per-request intervals and raw profile digests remain in ignored results only.
    durable(target/'private/audit-details.json',{'groups':private_details,'profile_requests':profile_by,'profile_clock':profile_clock,
        'nested_interval_statistics_raw_including_idle':{k:{n:stats(v) for n,v in rows.items()} for k,rows in nested.items()},
        'nested_interval_statistics_clipped_to_parent_backend':{k:{n:stats(v) for n,v in rows.items()} for k,rows in clipped.items()},
        'nested_interval_warning':'receive spans include blocking/idle and overlap one another and session.run; never sum raw or clipped receive spans as transfer cost'})
    summary={'status':'passed_saved_encoder_latency_audit','version':launch['version'],
        'source_run':str(directory.relative_to(ROOT)),'recordings':6,'formal_windows_per_mode':24,
        'inference_window_calls':92,'control_windows_without_inference':48,'xrt_submitted_completed':2887,
        'measurements':{k:{n:stats(v) for n,v in rows.items()} for k,rows in measurements.items()},
        'initialization':initialization,
        'nested_clipped_recording_interval_ms':{k:{n:stats(v) for n,v in rows.items()} for k,rows in public_nested.items()},
        'nested_interval_scope':'sum first and tail windows per complete recording after clipping each interval to its parent_backend; intervals overlap across processes and include blocking; never sum these columns or interpret receive as pure transfer',
        'probe_perturbation_AB_BA':perturbation,'diagnostic_formal_recording_profile_ms':{k:stats(v) for k,v in profile_aggregates.items()},
        'diagnostic_formal_profile_event_counts':coverage,'diagnostic_formal_xrt_completed':379,
        'same_machine_clock_checks':{'count':len(clock_roundtrips),'roundtrip_ms':stats(clock_roundtrips),'zero_offset_in_all_brackets':True},
        'ort_profile_clock_api_agrees_all_workers':all(x['api_start_ns_within_offset_bounds'] for x in profile_clock),
        'ort_profile_clock_mapping':{'formula':'profiling_start_time_ns - clock_samples.realtime_ns + clock_samples.perf_ns',
            'all_mapped_api_starts_within_feasible_perf_offset_intervals':all(x['mapped_api_within_offset_bounds'] for x in profile_clock),
            'distance_to_interval_center_us':{'min':min(x['mapped_api_distance_to_center_us'] for x in profile_clock),'max':max(x['mapped_api_distance_to_center_us'] for x in profile_clock)},
            'feasible_offset_interval_width_us':{'min':min(x['offset_interval_width_us'] for x in profile_clock),'max':max(x['offset_interval_width_us'] for x in profile_clock)},
            'scope':'API start agrees with a realtime epoch; direct comparison to perf offsets is a different-domain comparison. Mapping uses adjacent sampled clocks and is bounded, not exact. Attribution uses same-domain worker/parent durations or ordinal-linked relative ORT events.'},
        'model_sha256_by_shape':{f:v['model_sha256'] for f,v in plan['models'].items()},
        'all_output_bytes_finite_shapes_order_missing_row_column_checks':True,
        'peak_sampled_tree_rss_bytes':max(r['peak_sampled_bytes'] for r in resources),
        'minimum_host_available_bytes':min(r['min_host_available_bytes'] for r in resources),
        'own_accel_engine_counter_available':any(x['accel_fdinfo']['engine_counter_available'] for g in groups.values() for x in g['ready'].values()),
        'aggregation':'equal weight per complete recording; diagnostic profile stages sum both serial windows before aggregation; first/warmup pooled across four shapes, isolated from formal',
        'intervals':'external_envelope = parent synchronous backend wall minus nested worker session.run (or cached-output lookup); includes dispatch, serialization, transfer, return and scheduling; receive spans overlap the worker run and must not be added',
        'cpu_time':'process_time_ns includes host process threads; reported beside wall time, never subtracted as pure device time',
        'profile_scope':'separate group, profile enabled, four fresh sessions, one first + three warmups per shape then 12 formal windows; ordinal/request association and PID XRT intervals verified',
        'control_scope':'cached same-byte outputs in the same resident worker processes; no inference; a counterfactual scale comparison, not removable/recoverable overhead',
        'receive_intervals':'worker request_receive begins while idle; parent response_receive includes worker execution; clip to request parent_backend before union/exclusive analysis; raw spans are not transfer cost',
        'device_time_separated':False,'os_file_cache_cleared':False,'numerical_acceptance':'pending',
        'recognition_quality_evaluated':False,'end_to_end_pipeline_measured':False,'extra_inference_during_audit':False,
        'gpu_comparison':'historical same-batch four-round 109.131313625 ms mean; no new GPU inference; new NPU A/B is not a simultaneous GPU comparison',
        'p95_scope':'empirical on repeated fixed six recordings; no population-tail claim'}
    durable(target/'summary.json',summary);durable(target/'audit.json',{'status':'passed_saved_encoder_latency_audit','summary_sha256':sha(target/'summary.json')})
    print(json.dumps({'status':summary['status'],'output':str((target/'summary.json').relative_to(ROOT))}))
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
