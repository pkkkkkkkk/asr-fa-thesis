#!/usr/bin/env python3
"""Publish only anonymous whole-recording/synthetic optcall aggregates from saved JSON."""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import re
import shutil
from project_config import ROOT
from run_encoder_real_profile import durable,sha
from plan_encoder_optcall import ORIGINAL_SHA256,PUBLIC_LF_SHA256,historical_normalization_proof

FIRST=ROOT/'results/encoder-optcall/20261212T091614Z-66510e'
SECOND=ROOT/'results/encoder-optcall/20261212T092015Z-66f1d7'

def read(p):return json.loads(Path(p).read_text())
def audit_source(run):return Path(read(run/'stages/audit.json')['output'])
def directions(rows,ref,metric,close=False):
    result={'improved':0,'equal':0,'worse':0}
    for r in rows:
        old=r['metrics']['baseline_vs_'+ref][metric];new=r['metrics']['candidate_vs_'+ref][metric]
        equal=math.isclose(old,new,rel_tol=1e-9,abs_tol=1e-12) if close else old==new
        key='equal' if equal else ('improved' if (new>old if metric=='cosine' else new<old) else 'worse')
        result[key]+=1
    assert sum(result.values())==6;return result

def publish(independent=None,audit_evidence=None):
    independent_status=None
    if audit_evidence is not None:
        evidence=Path(audit_evidence).resolve();assert evidence.is_relative_to((ROOT/'results/encoder-optaudit').resolve())
        checked=read(evidence);assert checked['status']=='passed_independent_frontend_optimization_saved_evidence_audit' and checked['additional_model_inference_during_audit'] is False
        assert independent is not None and not Path(independent).is_absolute()
        independent_status=checked['status']
    historical_normalization_proof()
    reports={};public_candidates={};policy=read(ROOT/'configs/encoder-npu-policy.json')['vs_m2_fp32']
    for key,run in [('in120_out120',FIRST),('in160_out96',SECOND)]:
        source=audit_source(run);s=read(source/'summary.json');assert read(source/'audit.json')['summary_sha256']==sha(source/'summary.json')
        detail=read(source/'private/recording-metrics.json')['recordings'];real=[r for r in detail if r['cohort']=='real'];assert len(real)==6
        synthetic=[]
        for r in detail:
            if r['cohort']!='synthetic':continue
            match=re.fullmatch(r'synthetic-(400|500|700|800)-(zero|random)',r['case_id']);assert match
            f=int(match.group(1));entry={'frames':f,'input':match.group(2),'metrics':r['metrics']}
            if f==800:
                entry['original_800_synthetic_gate']={backend:all(r['metrics'][backend+'_vs_cpu'][name]<=bound for name,bound in policy.items()) for backend in ('baseline','candidate')}
            synthetic.append(entry)
        assert len(synthetic)==8
        numerical={k.removeprefix('real_'):v for k,v in s['numerical'].items() if k.startswith('real_') and k!='real_baseline_vs_baseline'}
        assert all(v['count']==6 for metrics in numerical.values() for v in metrics.values())
        report={'source_run':str(run.relative_to(ROOT)),'local_saved_summary':str((source/'summary.json').relative_to(ROOT)),
            'numerical':numerical,'synthetic':synthetic,
            'direction_counts_exact':{ref:{m:directions(real,ref,m) for m in ('max_abs','mean_abs','relative_l2','absolute_l2','cosine')} for ref in ('cpu','gpu')},
            'direction_counts_descriptive_ties':{ref:{m:directions(real,ref,m,True) for m in ('max_abs','mean_abs','relative_l2','absolute_l2','cosine')} for ref in ('cpu','gpu')},
            'both_CPU_and_GPU_relative_L2_means_decreased':all(numerical['candidate_vs_'+ref]['relative_l2']['mean']<numerical['baseline_vs_'+ref]['relative_l2']['mean'] for ref in ('cpu','gpu')),
            'functional_profile_ms':s['functional_real_recording_profile_ms'],'functional_profile_real_event_counts':s['functional_real_profile_event_counts'],
            'functional_windows':36,'functional_xrt_submitted_completed':1123,
            'default_deployment_changed':False,'recognition_quality_evaluated':False,'numerical_acceptance':'pending'}
        assert all(v['count']==6 for v in report['functional_profile_ms'].values())
        reports[key]=s;public_candidates[key]=report
    selected=reports['in120_out120'];assert selected['total_window_calls']==148 and selected['total_xrt_completed']==4623
    plan=read(FIRST/'private/plan.json');models={f:{'onnx':str((Path(m['source'])/'encoder.onnx').relative_to(ROOT)),
        'context_archive':str((Path(m['source'])/'encoder_contexts.bin').relative_to(ROOT)),
        'model_sha256':m['model_sha256'],'context_sha256':m['context_sha256']} for f,m in plan['models']['candidate'].items()}
    resources=[];initialization={};groups=['functional','r1-baseline','r1-candidate','r2-candidate','r2-baseline']
    for run,items in [(FIRST,groups),(SECOND,['functional'])]:
        for group in items:
            folder=run/'private'/group;r=read(folder/'resources.json');e=read(folder/'events.json');exits=read(folder/'worker-exits.json')
            assert r['exit_code']==0 and not r['remaining_processes'] and exits['all_zero'] and len(exits['workers'])==4
            resources.append(r)
            if run==FIRST and group!='functional':
                initialization[group]={'four_worker_spawn_to_ready_sum_ms':sum((m['spawn_to_ready']['end_ns']-m['spawn_to_ready']['start_ns'])/1e6 for m in e['ready'].values()),
                    'four_session_constructor_sum_ms':sum((m['session_load']['end_ns']-m['session_load']['start_ns'])/1e6 for m in e['ready'].values()),
                    'first_window_calls':4,'warmup_window_calls':12,'formal_window_calls':12,'xrt_total':875,'formal_profile_enabled':False}
    latency=dict(selected['latency']);old=latency['baseline_ms']['mean'];new=latency['candidate_ms']['mean'];latency['relative_mean_reduction_percent']=(old-new)/old*100
    latency['round_relative_mean_reduction_percent']={str(r):(latency['rounds'][f'r{r}-baseline']['mean']-latency['rounds'][f'r{r}-candidate']['mean'])/latency['rounds'][f'r{r}-baseline']['mean']*100 for r in (1,2)}
    result={'publisher':'scripts/publish_encoder_optcall.py','status':'completed_with_separate_independent_saved_evidence_audit' if independent_status else 'completed_saved_local_checks_independent_audit_separate',
        'cohort':{'whole_recordings':6,'windows':12,'shape_counts':{'800':6,'400':3,'500':1,'700':2},'selection_set_is_developer_cohort':True},
        'frozen_public_plan':{'path':'experiments/encoder-optcall/plan.json','original_frozen_sha256':ORIGINAL_SHA256,'public_LF_sha256':PUBLIC_LF_SHA256,'normalization':'exactly one trailing CRLF changed to LF; original JSON criteria unchanged; scripts/plan_encoder_optcall.py proof verifies protected original bytes and the known SHA pair'},
        'candidates':public_candidates,'selected_candidate':'in120_out120',
        'selection_reason':'Lower complete-embedding CPU and GPU mean relative L2 and lower separate-profile model_run scale than the other candidate on this fixed developer cohort; formal AB/BA run only for the selected candidate',
        'latency':latency,'initialization':initialization,'initialization_scope':'fresh four workers per formal cell, serial session startup; OS file cache not cleared; first/warmup excluded from formal',
        'historical_synthetic_gate':{'source':'configs/encoder-npu-policy.json','original_frames':800,'values':policy,'scope':'unchanged original synthetic engineering check, only original800 zero/random gate results reported here; not a real-audio or recognition acceptance tolerance'},
        'tie_conventions':{'B_frozen_plan':'exact equality','independent_frozen_plan':'isclose atol1e-12 rtol1e-9 for descriptive reporting, not acceptance','both_counts_preserved':True},
        'artifacts':models,'artifact_dependencies':'Keep each complete shape directory including compiled/ and ep-config.json, source candidate and inherited original component configurations at their recorded server paths; relocation is not validated',
        'counts':{'selected_full_encoder_windows':148,'selected_xrt_submitted_completed':4623,'unselected_functional_windows':36,'unselected_xrt_submitted_completed':1123,'total_full_encoder_windows':184,'total_xrt_submitted_completed':5746,'extra_frontend_export_calls_by_B':0,'worker_processes_exited_zero':24},
        'resources':{'peak_sampled_tree_rss_bytes':max(r['peak_sampled_bytes'] for r in resources),'minimum_host_available_bytes':min(r['min_host_available_bytes'] for r in resources),'all_group_exits_zero':True,'own_descendants_remaining':False},
        'history':{'initial_prepare_controller_failed':True,'failed_controller':'results/encoder-optcall/20261212T091614Z-66510e/controllers/prepare-20261212T091614Z-20b579','failure_scope':'missing stages parent directory after all four packages and input plan succeeded','recovery_controller':'results/encoder-optcall/20261212T091614Z-66510e/controllers/prepare-20261212T091807Z-4a5deb','recovery':'supervised SHA/payload/input verification and marker only; no repacking or inference repeated'},
        'independent_audit':{'separate':True,'passed':independent_status is not None,'status':independent_status,'summary':str(independent) if independent else None},
        'historical_GPU_scope':'109.131313625 ms historical same-cohort GPU mean, not rerun/replaced; current NPU candidate remains slower',
        'profile_scope':'separate functional group with synthetic calls before real calls; EPContext/model_run wall time includes runtime, conversion, handoff, execution and waits; not pure device time or unprofiled paired speed',
        'privacy':'real-data duration and numerical statistics aggregate all six complete recordings; synthetic cases are separately labelled; no private recording/window identifiers or hashes, raw logs, tensors or individual results',
        'default_deployment_changed':False,'recognition_quality_evaluated':False,'numerical_acceptance':'pending','end_to_end_ASR_FA_pipeline_measured':False,'new_inference_calls_during_publication':0}
    out=ROOT/'experiments/encoder-optcall/summary.json'
    if out.exists():
        assert read(out).get('publisher')=='scripts/publish_encoder_optcall.py'
        backup=ROOT/'results/encoder-optcall/publication-backups'/('summary-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json');backup.parent.mkdir(parents=True,exist_ok=True);assert not backup.exists();shutil.copyfile(out,backup)
    durable(out,result);print(json.dumps({'status':'published_anonymous_optcall_aggregates','output':str(out.relative_to(ROOT)),'new_inference_calls':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--independent-summary');p.add_argument('--audit-evidence');a=p.parse_args();publish(a.independent_summary,a.audit_evidence)
