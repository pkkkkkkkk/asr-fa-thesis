#!/usr/bin/env python3
"""Append bounded clock-domain clarification and anonymous scenarios to audited results; no inference/tensor IO."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from project_config import ROOT
from run_encoder_real_profile import durable,sha
from audit_encoder_latency import parse_profiles,stats

def read(p):return json.loads(Path(p).read_text())
def annotate(source,target):
    source=source.resolve();target=target.resolve();base=(ROOT/'results/encoder-latency').resolve()
    assert source.is_relative_to(base) and target.is_relative_to(base) and not target.exists()
    original=read(source/'summary.json');saved_audit=read(source/'audit.json')
    assert saved_audit['summary_sha256']==sha(source/'summary.json')
    group=read(source/'private/diagnostic/events.json');plan=read(source/'private/plan.json')
    _,_,clock=parse_profiles(source,plan,group)
    mapping={'formula':'profiling_start_time_ns - clock_samples.realtime_ns + clock_samples.perf_ns',
        'all_mapped_api_starts_within_feasible_perf_offset_intervals':all(x['mapped_api_within_offset_bounds'] for x in clock),
        'distance_to_interval_center_us':{'min':min(x['mapped_api_distance_to_center_us'] for x in clock),'max':max(x['mapped_api_distance_to_center_us'] for x in clock)},
        'feasible_offset_interval_width_us':{'min':min(x['offset_interval_width_us'] for x in clock),'max':max(x['offset_interval_width_us'] for x in clock)},
        'scope':'API start agrees with a realtime epoch; direct comparison to perf offsets is a different-domain comparison. Mapping uses adjacent sampled clocks and is bounded, not exact. Attribution uses same-domain worker/parent durations or ordinal-linked relative ORT events.'}
    assert original['ort_profile_clock_api_agrees_all_workers'] is False and mapping['all_mapped_api_starts_within_feasible_perf_offset_intervals']
    summary=dict(original,ort_profile_clock_mapping=mapping)
    main=read(source/'private/main/events.json');values=defaultdict(list)
    for call in main['calls']:
        if call['phase'] in ('formal','control'):
            values[f"{call['phase']}_r{call['round']}_{call['mode']}"] .append((call['total']['end_ns']-call['total']['start_ns'])/1e6)
    summary['round_mode_recording_call_ms']={k:stats(v) for k,v in values.items()}
    m=original['measurements'];b=m['main_formal_B'];p=m['diagnostic_formal_P'];profiles=original['diagnostic_formal_recording_profile_ms']
    total=b['total_ms']['mean_ms'];body=b['worker_body_ms']['mean_ms'];profile_total=p['total_ms']['mean_ms'];historical=109.131313625
    summary['arithmetic_scenarios']={'measured_B_full_call_mean_ms':total,'measured_B_session_run_sum_mean_ms':body,
        'all_session_external_wall_mean_ms':total-body,'backend_external_envelope_mean_ms':b['external_envelope_ms']['mean_ms'],
        'zero_all_session_external_time_other_terms_fixed_ms':body,
        'historical_GPU_mean_ms':historical,'zero_external_still_above_historical_GPU_by_ms':body-historical,
        'zero_one_profile_EPContext_class_other_terms_fixed_ms':{k:profile_total-profiles[k+'_union_ms']['mean_ms'] for k in ('frontend','transformer','projection')},
        'scope':'arithmetic scenarios only, holding other measured terms fixed; not physical lower bounds or achievable/recoverable speedups; profile group and historical GPU have different sampling/diagnostic conditions'}
    summary['profile_vs_nonprofile_scale']={'profile_complete_recording_mean_ms':profile_total,
        'nonprofile_B_complete_recording_mean_ms':total,'difference_ms':profile_total-total,'ratio':profile_total/total,
        'scope':'separate fresh-session diagnostic group vs two-round B; difference includes group/order/state/counter sampling effects and cannot be attributed solely to profiling'}
    target.mkdir(parents=True);(target/'private').mkdir()
    durable(target/'private/clock-evidence.json',{'clock':clock,'original_summary_sha256':sha(source/'summary.json'),'original_audit_sha256':sha(source/'audit.json')})
    durable(target/'summary.json',summary)
    durable(target/'audit.json',{'status':'passed_clock_domain_and_aggregate_annotation','input_summary_sha256':sha(source/'summary.json'),
        'output_summary_sha256':sha(target/'summary.json'),'original_measurement_audit_status':saved_audit['status'],
        'original_report_preserved':True,'new_inference_calls':0,'tensor_files_reopened':False})
    print(json.dumps({'status':'passed_clock_domain_and_aggregate_annotation','output':str((target/'summary.json').relative_to(ROOT)),
        'all_mapped_clock_starts_within_bounds':True,'original_direct_domain_test_retained':True,'original_direct_domain_test_value':False}))
if __name__=='__main__':annotate(Path(sys.argv[1]),Path(sys.argv[2]))
