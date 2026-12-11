"""Audit saved paired timing records; publish no per-recording data."""
from collections import Counter
import json
import re
from pathlib import Path
import sys
from project_config import ROOT
from run_encoder_real_profile import durable,sha

def read(p):return json.loads(Path(p).read_text())

def stats(values):
    import numpy as np
    assert values and np.isfinite(values).all()
    a=np.asarray(values,np.float64)
    return {'count':len(values),'mean_ms':float(a.mean()),'median_ms':float(np.median(a)),
            'p95_ms':float(np.percentile(a,95)),'min_ms':float(a.min()),'max_ms':float(a.max())}

def audit(directory,target=None):
    import numpy as np
    target=target or directory
    p=directory/'private';plan=read(p/'plan.json');jobs=read(p/'jobs.json');policy=read(directory/'launch.json')
    assert len(jobs)==8
    expected=[(r,b) for r in range(1,5) for b in (('gpu','npu') if r%2 else ('npu','gpu'))]
    assert [(j['round'],j['backend']) for j in jobs]==expected
    per_backend={b:{k:[] for k in ('total_ms','prepare_ms','backend_ms','join_ms','residual_ms')} for b in ('gpu','npu')}
    loads={'gpu':[],'npu':[]};imports={'gpu':[],'npu':[]};first={'gpu':[],'npu':[]};warm={'gpu':[],'npu':[]}
    pure_session_loads=[];worker_imports=[]
    by_pair={};by_round={};rtf={'gpu':[],'npu':[]};all_resources=[];npu_submits=0;gpu_peaks=[]
    for j in jobs:
        folder=p/j['tag'];backend=j['backend'];r=read(folder/'resources.json')
        assert r['exit_code']==0 and not r['remaining_processes'];all_resources.append(r)
        memory=read(folder/'gpu-memory.json');assert not memory['reserve_breached']
        gpu_peaks.append(max(0,memory['peak_bytes']-(memory['initial_bytes'] or 0)))
        output=folder/'output' if backend=='gpu' else folder
        report=read(output/'native.json');assert report['status']=='completed'
        assert len(report['calls'])==6 and len(report['first_by_shape'])==4 and len(report['warmup'])==12
        order=plan['cases'] if j['round']%2 else list(reversed(plan['cases']))
        assert [c['id'] for c in report['calls']]==[c['id'] for c in order]
        loads[backend].append(report['model_load_ms']);imports[backend].append(report['library_init_ms'])
        first[backend]+=[v['timing']['total_ms'] for v in report['first_by_shape']]
        warm[backend]+=[v['timing']['total_ms'] for v in report['warmup']]
        if backend=='npu':
            assert report['profiling_enabled'] is False and report['resident_shape_sessions']==report['resident_shape_processes']==4
            assert report['formal_xrt_completed']==report['formal_xrt_submitted']==379
            pure_session_loads.append(sum(report['session_load_ms'].values()))
            worker_imports.append(sum(report['worker_library_import_ms'].values()))
            def total_counters(label):
                trace=(folder/'800'/(label+'.txt')).read_text()
                counters=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
                assert len(counters)==4 and all(a==b for a,b in counters)
                return sum(b for a,b in counters)
            assert total_counters('contexts-after-formal')-total_counters('contexts-before-formal')==379
            npu_submits+=report['formal_xrt_completed']
        else:assert any(row['type']!=0 and row['bytes']>0 for row in report['placement'])
        for saved,case in zip(report['calls'],order):
            path=output/saved['output_file'];actual=np.fromfile(path,'<f4')
            target_key='expected' if backend=='gpu' else 'npu_expected'
            expected_bytes=b''.join(Path(w[target_key]).read_bytes() for w in case['windows'])
            assert path.read_bytes()==expected_bytes and np.isfinite(actual).all()
            assert len(actual)==sum(int(np.prod(w['shape'])) for w in case['windows'])
            timing=saved['timing'];assert all(timing[k]>=0 for k in ('total_ms','prepare_ms','backend_ms','join_ms'))
            residual=timing['total_ms']-sum(timing[k] for k in ('prepare_ms','backend_ms','join_ms'))
            assert residual>=-1e-6
            for k in per_backend[backend]:per_backend[backend][k].append(residual if k=='residual_ms' else timing[k])
            by_pair.setdefault((j['round'],case['id']),{})[backend]=timing['total_ms']
            by_round.setdefault(j['round'],{}).setdefault(backend,[]).append(timing['total_ms'])
            rtf[backend].append(timing['total_ms']/1000/case['duration_s'])
    assert npu_submits==1516 and len(by_pair)==24 and all(set(v)=={'gpu','npu'} for v in by_pair.values())
    diagnostic=read(p/'diagnostic/native.json');assert diagnostic['profiling_enabled']
    assert diagnostic['diagnostic_providers']=={'VitisAIExecutionProvider':124,'CPUExecutionProvider':8}
    assert diagnostic['formal_xrt_completed']==124
    diagnostic_counts=Counter()
    for frames in (800,400,500,700):
        events=read(next((p/'diagnostic'/str(frames)).glob('profile_*.json')))
        counts=Counter(e['args']['provider'] for e in events if e.get('args',{}).get('provider'))
        assert counts=={'VitisAIExecutionProvider':frames//100+25,'CPUExecutionProvider':2}
        assert {e['args']['op_name'] for e in events if e.get('args',{}).get('provider')=='CPUExecutionProvider'}=={'Split','Concat'}
        diagnostic_counts.update(counts)
    assert dict(diagnostic_counts)==diagnostic['diagnostic_providers']
    # Verify every original input and all frozen source snapshots.
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(Path(w['mel']))==w['mel_sha256'] and sha(Path(w['expected']))==w['gpu_sha256'] and sha(Path(w['npu_expected']))==w['npu_sha256']
    for name,digest in policy['source_hashes'].items():assert sha(directory/'sources'/name)==digest
    result={b:{k:stats(v) for k,v in measures.items()} for b,measures in per_backend.items()}
    ratios=[v['npu']/v['gpu'] for v in by_pair.values()];deltas=[v['npu']-v['gpu'] for v in by_pair.values()]
    summary={'status':'passed_paired_call_cost_saved_evidence_audit','date':'2026-12-11','run':str(directory.relative_to(ROOT)),
        'recordings':6,'windows_per_round':12,'rounds':4,'recording_calls_per_backend':24,'window_calls_per_backend':48,
        'boundary':policy['boundary'],'policy':{k:v for k,v in policy.items() if k!='source_hashes'},
        'steady_recording_call_ms':result,'paired_npu_minus_gpu_ms':stats(deltas),
        'paired_npu_over_gpu_ratio':{'min':min(ratios),'mean':float(np.mean(ratios)),'max':max(ratios)},
        'ratio_of_mean_call_times_npu_over_gpu':result['npu']['total_ms']['mean_ms']/result['gpu']['total_ms']['mean_ms'],
        'paired_npu_faster_recording_calls':sum(v['npu']<v['gpu'] for v in by_pair.values()),
        'round_mean_ms':{str(r):{b:float(np.mean(v)) for b,v in rows.items()} for r,rows in by_round.items()},
        'process_model_or_session_load_ms':{b:stats(v) for b,v in loads.items()},
        'npu_four_session_constructor_sum_ms':stats(pure_session_loads),
        'npu_four_worker_library_import_sum_ms':stats(worker_imports),
        'initialization_comparison_scope':'GPU one native context; NPU four process-isolated shape sessions; not identical initialization work',
        'library_import_or_init_ms':{b:stats(v) for b,v in imports.items()},
        'first_forward_by_shape_pooled_ms':{b:stats(v) for b,v in first.items()},
        'warmup_by_shape_pooled_ms':{b:stats(v) for b,v in warm.items()},
        'rtf':{b:{'min':min(v),'mean':float(np.mean(v)),'max':max(v)} for b,v in rtf.items()},
        'formal_npu_xrt_completed':npu_submits,'diagnostic_npu_xrt_completed':124,
        'formal_profiling_enabled':False,'diagnostic_cpu_ops':['Concat','Split'],'model_arithmetic_cpu_fallback':False,
        'all_outputs_bitwise_equal_to_backend_reference':True,'finite_shapes_order_verified':True,
        'peak_sampled_tree_rss_bytes':max(r['peak_sampled_bytes'] for r in all_resources),
        'minimum_host_available_bytes':min(r['min_host_available_bytes'] for r in all_resources),'max_sampled_gpu_growth_bytes':max(gpu_peaks),
        'internal_handoff_timing':'NPU IPC serialization/transport, ORT, host/device copies, F32/BF16 conversion, device execution and synchronization are included in backend_ms; not separately attributed',
        'scope':'Standalone Encoder API cost; excludes WAV/STFT/Mel generation, file IO, text model and FA; host output boundary',
        'p95_scope':'Empirical percentile of 24 repeated calls on six recordings, not a population estimate',
        'numerical_acceptance':'pending','recognition_quality_evaluated':False,'end_to_end_pipeline_measured':False,
        'additional_device_inference_during_audit':False,'latency_interpretation':'Current Python ORT NPU vs native C++ GPU implementation, including their real host overhead'}
    summary['audit_run']=str(target.relative_to(ROOT))
    durable(target/'summary.json',summary)
    durable((p if target==directory else target)/'audit.json',{'status':'passed_saved_evidence_audit','summary_sha256':sha(target/'summary.json')})

if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
