"""Replace just the frontend of the current four-layer fused NPU Encoder."""
import argparse
from pathlib import Path

from run_encoder_real_profile import durable, sha
from run_encoder_pairfusion import read
from run_encoder_wider import BASE, FUSED, PREVIOUS, FRAMES, CELLS
from run_encoder_optcall import group_run, shape_worker, manifest
from pack_encoder_optcall import prepare_candidate, replace_shape


def pack(d):
    assert read(d/'screen.json')['matched_blocks'] == 95
    assert read(FUSED/'result.json')['status']=='completed'
    assert read(PREVIOUS/'result.json')['status']=='completed'
    out = d/'packed'
    front = d/'candidate'
    export = out/'frontend'
    prepare_candidate(front, front/'portable/context.onnx', export, output_root=BASE)
    old = read(PREVIOUS/'private/plan.json')
    models = {'baseline':{}, 'candidate':{}}
    for f in FRAMES:
        source = FUSED/'models'/str(f)
        target = out/'models'/str(f)
        replace_shape(export, f, target, output_root=BASE, source=source, group_size=4)
        for key, path in [('baseline',source),('candidate',target)]:
            e = read(path/'evidence.json')
            models[key][str(f)] = dict(source=str(path),model_sha256=e['model_sha256'],
                                       context_sha256=e['context_sha256'])
    cases = old['cases']
    for c in cases:
        for w in c['windows']:
            reference = PREVIOUS/'private/functional'/(w['key']+'.candidate.f32')
            assert sha(reference) == w['references']['baseline']['sha256']
            w['references']['baseline'] = dict(path=str(reference),sha256=sha(reference))
    groups = {g:manifest(cases,g) for g in ('functional', *CELLS)}
    assert all(len(g['requests'])==(36 if k=='functional' else 28) for k,g in groups.items())
    p = d/'private/plan.json'
    assert not p.exists()
    durable(p, dict(models=models, cases=cases, count=4, groups=groups,
                    baseline_run=str(PREVIOUS), prior_plan_sha256=sha(PREVIOUS/'private/plan.json')))
    durable(out/'ready.json', dict(plan_sha256=sha(p), model_count=4, new_inference=0))


def validate(d, stage):
    p = d/'private/plan.json'
    assert sha(p)==read(d/'packed/ready.json')['plan_sha256']
    plan = read(p)
    assert sha(PREVIOUS/'private/plan.json')==plan['prior_plan_sha256']
    for models in plan['models'].values():
        for m in models.values():
            path=Path(m['source'])
            assert sha(path/'encoder.onnx')==m['model_sha256']
            assert sha(path/'encoder_contexts.bin')==m['context_sha256']
    for c in plan['cases']:
        for w in c['windows']:
            assert sha(w['mel'])==w['mel_sha256']
            for r in w['references'].values():
                assert sha(r['path'])==r['sha256']
            if stage=='measure':
                assert sha(d/'private/functional'/(w['key']+'.candidate.f32'))==w['references']['baseline']['sha256']
    if stage=='measure':
        assert read(d/'private/functional/resources.json')['exit_code']==0
        assert read(d/'private/functional/worker-exits.json')['all_zero']


def dispatch(d, action, control, cell):
    if action=='pack':
        pack(d)
    elif action=='validate':
        validate(d, read(control/'launch.json')['stage'])
    elif action=='group':
        assert cell in ('functional', *CELLS)
        group_run(d,cell,Path(__file__))
    elif action=='audit':
        from audit_encoder_wider import audit
        audit(d,control)
    else:
        raise ValueError(action)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['shape-worker'])
    parser.add_argument('directory',type=Path)
    parser.add_argument('--group',required=True)
    parser.add_argument('--frames',type=int,choices=FRAMES,required=True)
    parser.add_argument('--fd',type=int,required=True)
    args=parser.parse_args()
    assert args.directory.resolve().is_relative_to(BASE)
    shape_worker(args.directory,args.group,args.frames,args.fd)
