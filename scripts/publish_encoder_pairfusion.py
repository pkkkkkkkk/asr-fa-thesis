"""Publish only anonymous recording aggregates and synthetic group screening results."""
import argparse
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import statistics

from project_config import ROOT
from run_encoder_real_profile import durable,sha


def read(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit',type=Path);a=p.parse_args()
    audit=a.audit.resolve();source=read(audit/'summary.json')
    assert source['status']=='passed_saved_pairfusion_audit' and read(audit/'result.json')['status']=='completed'
    result=copy.deepcopy(source)
    result['audit_run']=str(audit.relative_to(ROOT))
    resource=read(audit/'resources.json');assert resource['exit_code']==0 and not resource['remaining_processes']
    result['audit_resources']={k:resource[k] for k in ('elapsed_s','peak_sampled_bytes','min_host_available_bytes','exit_code','remaining_processes')}
    run=ROOT/source['evaluation_run'];build=ROOT/source['build_run'];settings=read(build/'build.json')
    compiled=[]
    for groups in settings['groups'].values():
        for path in groups.values():
            for phase in ('prepare','execute'):
                z=read(Path(path)/phase/'resources.json');assert z['exit_code']==0 and not z['remaining_processes'];compiled.append(z)
    result['build_resources']={'peak_sampled_tree_rss_bytes':max(z['peak_sampled_bytes'] for z in compiled),
        'minimum_host_available_bytes':min(z['min_host_available_bytes'] for z in compiled),
        'all_group_children_exit_zero':True,'source_group_count':24}
    initial={key:[] for key in ('baseline','candidate')}
    for group in ('r1-baseline','r1-candidate','r2-candidate','r2-baseline'):
        data=read(run/'private'/group/'events.json');label='baseline' if group.endswith('baseline') else 'candidate'
        ms=lambda x:(x['end_ns']-x['start_ns'])/1e6
        initial[label].append({'four_worker_start_to_ready_ms':sum(ms(v['spawn_to_ready']) for v in data['ready'].values()),
                              'four_session_constructor_ms':sum(ms(v['session_load']) for v in data['ready'].values())})
    result['initialization']={label:{key:statistics.mean(v[key] for v in rows) for key in rows[0]} for label,rows in initial.items()}
    result['initialization_scope']='Two fresh four-worker groups per backend, sequential starts; OS file cache unchanged; outside steady-state timing'
    pilots=[]
    for rel in ('20261212T143321Z-cdb5b0','20261212T143955Z-665d05'):
        d=ROOT/'results/encoder-pairfusion'/rel;e=read(d/'evidence.json');q=read(d/'prepared.json')
        assert e['status']=='executed_pair_probe'
        pilots.append({'run':str(d.relative_to(ROOT)),'fused_blocks':q.get('count',2),
            'local_complete_roundtrip_mean_ms':e['screen_mean_ms'],
            'local_session_run_mean_ms':{label:statistics.mean(v['session_run_ms'] for v in own['events'][4:]) for label,own in e['screen_workers'].items()},
            'successful_screen_xrt':e['screen_xrt'],'scope':e['screen_scope'],
            'first_controller_status':read(d/'result.json')['status'],'recovery_preserved':q.get('count',2)==2})
    result['pilot_screens']=pilots
    result['history']={'failed_probe_and_recovery_attempts_preserved':True,
        'failures':'Stale source context path, missing module path, missing intermediate type, partial RAI metadata and multiple sessions sharing a dispatcher; isolated workers completed the local control without recompiling the candidate',
        'failed_attempt_execution_counters_complete':False,
        'counter_scope':'Compilation validation and full evaluation totals cover their successful audited scopes. Failed partial probe attempts are excluded from complete-call measurements and are not assigned an invented total.',
        'audit_tool_failures_preserved':['Missing fcntl import before compute','Tail original graphs have contracts on the lowered graph; verification changed to direct M2 node/parameter comparison'],
        'audit_inference_calls':0}
    result['artifacts']={f:{'model':str((build/'models'/f/'encoder.onnx').relative_to(ROOT)),
                            'contexts':str((build/'models'/f/'encoder_contexts.bin').relative_to(ROOT))} for f in settings['groups']}
    result['artifact_scope']='Retain complete shape directories and inherited configurations; relocation and production integration are untested'
    out=ROOT/'experiments/encoder-pairfusion/summary.json'
    if out.exists():
        backup=ROOT/'results/encoder-pairfusion/publication-backups'/('summary-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(out,backup)
    durable(out,result)
    durable(audit/'publication.json',{'public_summary_sha256':sha(out),'path':str(out.relative_to(ROOT)),'new_inference_calls':0})
    print(json.dumps({'status':'published_anonymous_pairfusion_summary','path':str(out.relative_to(ROOT))}))


if __name__=='__main__':main()
