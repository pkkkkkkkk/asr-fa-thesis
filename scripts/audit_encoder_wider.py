"""Audit the executed archives, numerical checks and timing evidence without inference."""
from collections import Counter
from pathlib import Path

from project_config import ROOT
from run_encoder_pairfusion import read
from run_encoder_wider import FUSED, PREVIOUS, FRONT, FRAMES, CELLS
from run_encoder_real_profile import durable, sha
from audit_encoder_diagnostics import distance, array
from audit_encoder_optaudit import (native_archive, file_hashes, context_graph_without_log_paths,
                                    metadata_without_paths, frontend_counters)
from audit_encoder_pairfusion import group_check, duration
from encoder_optaudit_stats import distribution, latency_summary, numerical_summary


def resource(folder):
    r = read(folder/'resources.json')
    assert r['exit_code'] == 0 and not r['remaining_processes']
    assert len(r['logical_cpus']) == 2 and r['min_host_available_bytes'] >= 8*1024**3
    return r


def completed(d, stage):
    matches = []
    for c in d.glob('controllers/'+stage+'-*'):
        result = read(c/'result.json')
        if result['status'] == 'completed':
            assert result['services_unchanged']
            launch = read(c/'launch.json')
            assert launch['plan_sha256'] == sha(d/'plan.json')
            for name, digest in launch['code'].items():
                assert sha(c/name) == digest
            assert sha(c/'runner.py') == launch['code']['run_encoder_wider.py']
            matches.append(c)
    assert len(matches) == 1
    return matches[0]


def inspect_front(d):
    """Reassemble the three Conv tensors and check where the original activation runs."""
    import numpy as np
    import onnx
    from onnx import numpy_helper, helper
    from audit_encoder_optaudit import downstream_fingerprint
    model = onnx.load(d/'candidate/model.onnx')
    old = onnx.load(FRONT/'candidate/model.onnx')
    plain = onnx.load(FRONT/'original/model.onnx')
    prev = read(FRONT/'prepared.json')
    p = read(d/'prepared.json')
    assert p['original_model_sha256']==prev['original_model_sha256']==sha(FRONT/'original/model.onnx')
    assert p['graph_sha256']==sha(d/'candidate/model.onnx')
    assert downstream_fingerprint(old)==downstream_fingerprint(model)
    args = lambda n: {a.name:helper.get_attribute_value(a) for a in n.attribute}
    def parameters(m):
        return {x.name:numpy_helper.to_array(x) for x in m.graph.initializer}
    weights, source = parameters(model), parameters(plain)
    producers = {n.output[0]:n for n in model.graph.node}
    original = list(plain.graph.node)
    widths = [120, p['out_tile'], p['out_tile']]
    conv_count = 0
    for layer, index in enumerate(i for i,n in enumerate(original) if n.op_type=='Conv'):
        n = original[index]
        W, b = [source[k] for k in n.input[1:]]
        join = producers[original[index+5].output[0]]
        assert join.op_type=='Concat' and args(join)=={'axis':1}
        assert len(join.input)==480//widths[layer]
        for j, output in enumerate(join.input):
            sl = slice(j*widths[layer], (j+1)*widths[layer])
            # Match all operands of the five original GELU nodes, including scalar constants.
            mapped = {}
            for ref in reversed(original[index+1:index+6]):
                if not mapped:
                    mapped[ref.output[0]] = output
                op = producers[mapped[ref.output[0]]]
                assert op.op_type==ref.op_type and args(op)==args(ref)
                assert len(op.input)==len(ref.input)
                for arg, key in zip(op.input,ref.input):
                    if key in source:
                        assert np.array_equal(weights[arg],source[key])
                    else:
                        assert mapped.setdefault(key,arg)==arg
            last = mapped[n.output[0]]
            for k in reversed(range(0,W.shape[1],120)):
                if k:
                    addition=producers[last]
                    assert addition.op_type=='Add'
                    last, partial=addition.input
                else:
                    partial=last
                conv=producers[partial]
                assert conv.op_type=='Conv' and args(conv)==args(n)
                assert np.array_equal(weights[conv.input[1]], W[sl,k:k+120])
                assert len(conv.input)==(2 if k else 3)
                if not k:
                    assert np.array_equal(weights[conv.input[2]], b[sl])
                if layer:
                    channel=producers[conv.input[0]]
                    assert channel.op_type=='Slice' and channel.input[0]==n.input[0]
                    assert [weights[z].tolist() for z in channel.input[1:]]==[[k],[k+120],[1]]
                else:
                    assert conv.input[0]==n.input[0]
                conv_count+=1
    assert conv_count==sum(n.op_type=='Conv' for n in model.graph.node)
    assert np.array_equal(weights['position100'],source['position100'])
    assert p['frozen_inputs']==sha(FRONT/'prepared.json')
    control=completed(d,'screen')
    resource(control/'prepare-front')
    resource(control/'candidate')
    e=read(d/'candidate/evidence.json')
    assert e['all_npu'] and e['graph_sha256']==p['graph_sha256']
    assert e['assignment']['VAIML']==e['assignment']['all']
    profile=read(e['profile']['path'])
    assert Counter(x['args']['provider'] for x in profile if x.get('args',{}).get('provider'))=={'VitisAIExecutionProvider':95}
    for label, count in [('contexts-after-unprofiled',289),('contexts-after-profile',95)]:
        frontend_counters(d/'candidate',control/'candidate',label,count)
    def tensor(t):
        return array(t['path'],t['shape'],t['sha256'])
    assert len(p['blocks'])==len(prev['blocks'])==len(e['cases'])==95
    baseline=read(FRONT/'candidate/evidence.json')
    checks=[]
    for block, old_block in zip(p['blocks'],prev['blocks']):
        assert block['key']==old_block['key'] and block['input']==old_block['input']
        assert block['expected']==old_block['expected']
        tensor(block['input'])
        m=distance(tensor(block['candidate_cpu']),tensor(block['expected']))
        assert m['max_abs']<=1e-4 and m['mean_abs']<=1e-5 and m['relative_l2']<=1e-4
        checks.append(m)
        values=e['cases'][block['key']]['runs']
        previous=baseline['cases'][block['key']]['runs'][0]
        assert len(values)==3
        first=tensor(previous)
        for row in values:
            assert np.array_equal(tensor(row),first) and row['sha256']==previous['sha256']
    return {'conv_output_tiles':widths,'conv_nodes':conv_count,'vaiml_nodes':e['assignment']['VAIML'],
            'cpu_maxima':{k:max(v[k] for v in checks) for k in ('max_abs','mean_abs','relative_l2')},
            'blocks':95,'verified_repeat_outputs':285,'all_blocks_equal_to_previous':True,
            'unprofiled_xrt':289,'profile_xrt':95}


def inspect_packages(d, private):
    import onnx
    cache={}
    new_front=native_archive(ROOT,d/'candidate/portable/context.bin',private/'front',cache)
    assert new_front['rai_sha256']==sha(d/'candidate/compiled/compiled.rai')
    front=new_front['package']['metaDef'][0]
    original=new_front['directory']/front['vaimlParam']['subgraphName']
    shapes=[]
    for f in FRAMES:
        old=FUSED/'models'/str(f)
        new=d/'packed/models'/str(f)
        source=native_archive(ROOT,old/'encoder_contexts.bin',private/f'base-{f}',cache)
        result=native_archive(ROOT,new/'encoder_contexts.bin',private/f'wide-{f}',cache)
        for model,archive in [(old,source),(new,result)]:
            e=read(model/'evidence.json')
            assert sha(model/'encoder.onnx')==e['model_sha256']
            assert archive['archive_sha256']==e['context_sha256'] and archive['rai_sha256']==e['rai_sha256']
        graphs=[context_graph_without_log_paths(onnx.load(folder/'encoder.onnx')) for folder in (old,new)]
        assert graphs[0]==graphs[1]
        expected=['frontend']*(f//100)+[f'group{i:02d}' for i in range(0,24,4)]+['projection']
        defs=result['package']['metaDef']
        assert [v['vaimlParam']['subgraphName'] for v in defs]==expected
        for i,(a,b) in enumerate(zip(source['package']['metaDef'],defs)):
            assert (a['id'],a['inputs'],a['outputs'])==(b['id'],b['inputs'],b['outputs'])
            if i<f//100:
                assert metadata_without_paths(b,True)==metadata_without_paths(front,True)
            else:
                assert metadata_without_paths(a)==metadata_without_paths(b)
        files=0
        for name in set(expected)-{'frontend'}:
            old_files=file_hashes(source['directory']/name)
            assert old_files and old_files==file_hashes(result['directory']/name)
            files+=len(old_files)
        actual=result['directory']/'frontend'
        a,b=file_hashes(original),file_hashes(actual)
        del a['partition-info.json'], b['partition-info.json']
        assert a==b and a
        info=read(original/'partition-info.json')
        info['modelname']='frontend'
        assert info==read(actual/'partition-info.json')
        shapes.append(dict(frames=f, tokens=f//100*13, contexts=len(defs), unchanged_body_files=files,
                           frontend_payload_files=len(a), graph_connections_equal=True))
    return shapes

def audit(d, control):
    import numpy as np
    from measure_encoder_wider import validate
    validate(d,'measure')
    resources = []
    for name in ('pack', 'functional', 'measure'):
        stage = completed(d,name)
        resources.append(resource(stage/('pack' if name=='pack' else 'validate')))
    private = control/'evidence'
    private.mkdir()
    front = inspect_front(d)
    shapes = inspect_packages(d,private)
    plan = read(d/'private/plan.json')
    previous = read(PREVIOUS/'private/plan.json')
    for a,b in zip(plan['cases'],previous['cases']):
        assert a['id']==b['id'] and len(a['windows'])==len(b['windows'])
        for w,old in zip(a['windows'],b['windows']):
            assert w['mel_sha256']==old['mel_sha256'] and w['shape']==old['shape']
            assert w['references']['baseline']['sha256']==old['references']['baseline']['sha256']
    order = [c['id'] for c in plan['cases'] if c['cohort']=='real']
    entries, profiles, totals, init = [], [], {}, {}
    for cell in ('functional', *CELLS):
        rows,xrt,r=group_check(d,cell,plan,baseline_group_size=4)
        resources.append(r)
        events=read(d/'private'/cell/'events.json')
        assert len(events['requests'])==(36 if cell=='functional' else 28)
        assert xrt==(475 if cell=='functional' else 371)
        totals[cell]=xrt
        if cell=='functional':
            profiles=[v['profile_ms'] for v in rows if v['phase']=='real']
            assert len(profiles)==6
        else:
            assert Counter(v['phase'] for v in rows)=={'first':4,'warmup':12,'formal':6}
            formal=[v for v in rows if v['phase']=='formal']
            assert [v['case_id'] for v in formal]==(order if cell.startswith('r1') else order[::-1])
            entries.extend(formal)
            init[cell]={k:sum(duration(v[k]) for v in events['ready'].values()) for k in ('spawn_to_ready','session_load')}
    assert sum(totals.values())==1959
    latency,pairs=latency_summary(entries,order)
    round_wins=[]
    for i in (1,2):
        values={(r['case_id'],r['backend']):r['total_ms'] for r in entries if r['round']==i}
        round_wins.append(sum(values[k,'candidate']<values[k,'baseline'] for k in order))
    identical=Counter()
    numerical=[]
    synthetic=[]
    for c in plan['cases']:
        blob=b''.join((d/'private/functional'/(w['key']+'.candidate.f32')).read_bytes() for w in c['windows'])
        gold=b''.join((PREVIOUS/'private/functional'/(w['key']+'.candidate.f32')).read_bytes() for w in c['windows'])
        assert blob==gold
        identical[c['cohort']]+=1
        y=np.frombuffer(blob,'<f4').reshape(-1,2048)
        def compare(key):
            ref=np.concatenate([np.fromfile(w['references'][key]['path'],'<f4').reshape(w['shape']) for w in c['windows']])
            return distance(y,ref)
        if c['cohort']=='real':
            numerical.append({key:compare(key) for key in ('cpu','gpu')})
        else:
            synthetic.append(dict(case=c['id'],vs_cpu=compare('cpu')))
    assert identical=={'synthetic':8,'real':6}
    public_metrics={key:{m:distribution([v[key][m] for v in numerical])
                         for m in ('relative_l2','mean_abs','max_abs','cosine')} for key in ('cpu','gpu')}
    durable(private/'timing.json',{'pairs':pairs, 'entries':entries})
    nc=read(d/'launch.json')
    control_root=Path(nc['control'])
    old=read(control_root/'old/evidence.json')
    controller=next(control_root.glob('controllers/screen-*'))
    resources.append(resource(controller/'old'))
    for stamp, count in [('contexts-after-unprofiled',289),('contexts-after-profile',95)]:
        frontend_counters(control_root/'old',controller/'old',stamp,count)
    assert old['all_npu'] and old['total_npu_calls']==384
    reference=read(FRONT/'candidate/evidence.json')
    for b in read(d/'prepared.json')['blocks']:
        key=b['key']
        saved=old['cases'][key]
        assert saved['input']['sha256']==b['input']['sha256']
        assert len(saved['runs'])==3 and all(sha(v['path'])==reference['cases'][key]['runs'][0]['sha256']
                                             for v in saved['runs'])
    assert len(entries)==24 and len(profiles)==6
    for cell in ('functional', *CELLS):
        folder=d/'private'/cell
        events=read(folder/'events.json')
        want=plan['groups'][cell]
        assert [c['requests'] for c in want['calls']]==[c['requests'] for c in events['calls']]
        assert len({c['request_id'] for c in events['requests']})==len(want['requests'])
        exits=read(folder/'worker-exits.json')['workers']
        for f, worker in events['workers'].items():
            assert worker['metadata']['pid']==exits[f]['pid']
            assert int(f)==worker['metadata']['frames']
            items=[r for r in want['requests'] if r['frames']==int(f)]
            assert len(items)==len(worker['events'])
            for actual, registered in zip(worker['events'],items):
                assert all(actual[k]==v for k,v in registered.items())
        for call in events['calls']:
            intervals=[*call['prepare'],*call['backend'],call['join']]
            ordered=sorted((v['start_ns'],v['end_ns']) for v in intervals)
            assert call['total']['start_ns']<=ordered[0][0] and ordered[-1][1]<=call['total']['end_ns']
            assert all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:]))
        if cell=='functional':
            for worker in events['workers'].values():
                profile=read(worker['profile'])
                cpu=Counter(e['args']['op_name'] for e in profile
                            if e.get('args',{}).get('provider')=='CPUExecutionProvider')
                n=len(worker['events'])
                assert cpu=={'Split':n, 'Concat':n}
    summary={'status':'passed_saved_evidence_audit','run':str(d.relative_to(ROOT)),
        'baseline':str(PREVIOUS.relative_to(ROOT)), 'audit':str(control.relative_to(ROOT)),
        'front':front,'packages':shapes,'latency':latency,'faster_by_round':round_wins,
        'profile_ms_per_recording':{k:distribution([v[k] for v in profiles]) for k in profiles[0]},
        'profile_scope':'Separate functional sessions, real recording totals across two serial windows. Provider wall time includes transfer, execution, and waits.',
        'initialization_ms':init, 'initialization_scope':'Sum across four fresh isolated workers per cell, no OS file cache flush; excluded from formal timing.',
        'identical_to_prior_candidate':dict(identical),'numerical':public_metrics,'synthetic':synthetic,
        'functional_windows':36,'warmup_first_and_formal_windows':112,'formal_recordings_per_backend':12,
        'xrt':totals,'total_xrt':sum(totals.values()),'all_workers_exited_zero':True,
        'resources':{'peak_sampled_tree_rss_bytes':max(r['peak_sampled_bytes'] for r in resources),
                     'minimum_host_available_bytes':min(r['min_host_available_bytes'] for r in resources)},
        'input_domain':'Same six development recordings, 12 real windows. No transcript or end-to-end quality claims.',
        'recognition_evaluated':False,'numerical_acceptance':'pending','production_changed':False,
        'audit_scope':'One author; separate saved-data checks. No inference during audit.',
        'source_commit':nc['commit'],'plan_sha256':nc['plan_sha256']}
    durable(control/'summary.json',summary)
