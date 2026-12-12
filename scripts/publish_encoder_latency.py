#!/usr/bin/env python3
"""Publish a whitelist of anonymous whole-recording latency aggregates; no inference."""
import json
from pathlib import Path
import sys
from project_config import ROOT
from run_encoder_real_profile import durable

def publish(source):
    source=source.resolve();assert source.is_relative_to((ROOT/'results/encoder-latency').resolve())
    report=json.loads((source/'summary.json').read_text())
    keys=['status','version','source_run','recordings','formal_windows_per_mode','inference_window_calls',
        'control_windows_without_inference','xrt_submitted_completed','initialization','probe_perturbation_AB_BA',
        'diagnostic_formal_recording_profile_ms','diagnostic_formal_profile_event_counts','diagnostic_formal_xrt_completed',
        'same_machine_clock_checks','ort_profile_clock_api_agrees_all_workers','ort_profile_clock_mapping',
        'model_sha256_by_shape','all_output_bytes_finite_shapes_order_missing_row_column_checks',
        'peak_sampled_tree_rss_bytes','minimum_host_available_bytes','own_accel_engine_counter_available',
        'intervals','cpu_time','profile_scope','control_scope','receive_intervals','device_time_separated',
        'os_file_cache_cleared','numerical_acceptance','recognition_quality_evaluated','end_to_end_pipeline_measured',
        'extra_inference_during_audit','gpu_comparison','p95_scope','round_mode_recording_call_ms',
        'arithmetic_scenarios','profile_vs_nonprofile_scale']
    public={k:report[k] for k in keys}
    measured=('main_formal_A','main_formal_B','main_control_A','main_control_B','diagnostic_formal_P')
    public['measurements']={k:report['measurements'][k] for k in measured}
    public['nested_clipped_recording_interval_ms']={k:report['nested_clipped_recording_interval_ms'][k]
        for k in ('main_formal_B','main_control_B','diagnostic_formal_P')}
    public['nested_interval_scope']=report['nested_interval_scope']
    public['formal_recording_calls_per_mode']=12
    public['diagnostic_formal_recording_calls']=6
    public['aggregation']='equal weight per complete recording from the same six-recording cohort; both serial windows are summed before duration aggregation; repeated rounds are not independent new recordings'
    public['first_warmup_scope']='four first explicit calls and twelve warmups per group are outside formal measurements; their window-level timings remain private; no first/steady profile durations by shape are published'
    public['public_scope']='only whole-recording duration aggregates, model/method provenance, resource/clock metadata and execution totals; no per-recording/window IDs, timings, private record/profile digests, audio or tensors'
    for k,rows in public['measurements'].items():
        assert all(v['count']==(6 if k.startswith('diagnostic') else 12) for v in rows.values())
    for k,rows in public['nested_clipped_recording_interval_ms'].items():
        assert all(v['count']==(6 if k.startswith('diagnostic') else 12) for v in rows.values())
    assert all(v['count']==6 for v in public['diagnostic_formal_recording_profile_ms'].values())
    assert all(v['count']==6 for v in public['round_mode_recording_call_ms'].values())
    out=ROOT/'experiments/encoder-latency/summary.json'
    assert not out.exists(),'Public summary already exists; inspect before replacing'
    durable(out,public)
    print(json.dumps({'status':'published_anonymous_whole_recording_aggregates','path':str(out.relative_to(ROOT)),'new_inference_calls':0}))
if __name__=='__main__':publish(Path(sys.argv[1]))
