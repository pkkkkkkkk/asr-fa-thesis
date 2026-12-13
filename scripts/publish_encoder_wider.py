"""Publish aggregates from a completed wider-frontend audit, with all local screens."""
import argparse
from pathlib import Path
import statistics

from project_config import ROOT
from run_encoder_wider import BASE, PLAN, read, sha, durable
from audit_encoder_optaudit import frontend_counters


def screening(folder, label):
    prepared = read(folder/'prepared.json')
    session = folder/label
    evidence = read(session/'evidence.json')
    stages = list(folder.glob('controllers/screen-*'))
    assert len(stages) == 1
    stage = stages[0]
    resource = read(stage/label/'resources.json')
    assert not resource['remaining_processes']
    report = dict(run=str(folder.relative_to(ROOT)), variant=label, exit_code=resource['exit_code'],
                  host_min_available_bytes=resource['min_host_available_bytes'],
                  peak_sampled_tree_rss_bytes=resource['peak_sampled_bytes'])
    if resource['exit_code']:
        assert resource['exit_code']==255 and not evidence['cases']
        assert '77-23363' in (stage/label/'child.log').read_text(errors='replace')
        return dict(report, status='mapping_failed', compiler_error='77-23363', model_calls=0)
    assert evidence['all_npu'] and evidence['total_npu_calls']==384
    for stamp, count in [('contexts-after-unprofiled',289),('contexts-after-profile',95)]:
        frontend_counters(session,stage/label,stamp,count)
    blocks = prepared['blocks']
    baseline = read(Path(read(folder/'launch.json')['control'])/'old/evidence.json')
    means = []
    for key in set(b['group'] for b in blocks if b['cohort']=='real'):
        rows=[b for b in blocks if b['cohort']=='real' and b['group']==key]
        means.append(sum(run['elapsed_ns'] for b in rows for run in evidence['cases'][b['key']]['runs'])/3e6)
    assert len(means)==6
    matches = 0
    for b in blocks:
        old = baseline['cases'][b['key']]
        current = evidence['cases'][b['key']]
        assert old['input']['sha256']==current['input']['sha256']==b['input']['sha256']
        assert len(current['runs'])==3 and len({v['sha256'] for v in current['runs']})==1
        matches += current['runs'][0]['sha256']==old['runs'][0]['sha256']
    return dict(report, status='executed', model_calls=384, vaiml=evidence['assignment']['VAIML'],
                matched_blocks=matches, real_recording_mean_ms=statistics.mean(means))


def publish(control, direct, late240, selected):
    assert control.is_relative_to(BASE) and control.parent.parent==selected
    assert all(folder.is_relative_to(BASE) for folder in (direct,late240,selected))
    assert read(control/'result.json')['status']=='completed'
    result = read(control/'summary.json')
    assert result['status']=='passed_saved_evidence_audit'
    original = Path(read(selected/'launch.json')['control'])
    assert original.is_relative_to(BASE)
    assert all(Path(read(d/'launch.json')['control'])==original for d in (direct,late240))
    assert all(sha(d/'plan.json')==sha(PLAN) for d in (original,direct,late240,selected))
    assert sha(late240/'late-plan.json')==sha(PLAN.with_name('late-plan.json'))
    assert sha(selected/'late-plan.json')==sha(PLAN.with_name('late480-plan.json'))
    samples={'baseline':screening(original,'old'), 'uniform240':screening(original,'candidate'),
             'direct120':screening(direct,'candidate'), 'late240':screening(late240,'candidate'),
             'late480':screening(selected,'candidate')}
    assert sum(s['model_calls'] for s in samples.values())==1536
    resource = read(control/'audit/resources.json')
    result.update(local_screens=samples, local_new_npu_calls=1536,
                  local_timing_scope='One original measurement reused for all screens. Unprofiled sum over blocks of each recording, averaged over 3 repeats then 6 recordings. Only late480 has a full-call comparison.',
                  audit_resources={k:resource[k] for k in ('exit_code','elapsed_s','peak_sampled_bytes','min_host_available_bytes')})
    target = PLAN.with_name('summary.json')
    if target.exists() and read(target)!=result:
        raise FileExistsError('Review the existing summary before publishing a different experiment')
    durable(target,result)
    print('Saved',target.relative_to(ROOT),'with',len(samples),'screen outcomes')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit',type=Path)
    p.add_argument('--direct',type=Path,required=True)
    p.add_argument('--late240',type=Path,required=True)
    args=p.parse_args()
    control=args.audit.resolve()
    publish(control,args.direct.resolve(),args.late240.resolve(),control.parent.parent)
