"""Independent saved-evidence audit for Stage 3 (encoder-lite12, zero new inference)."""
from collections import Counter, defaultdict
from pathlib import Path
import re

from project_config import ROOT
from run_encoder_lite12 import BASE, PLAN, PREV_FS, FRAMES, CELLS, VAIML_CFG, WINDOW_PLAN
from run_encoder_pairfusion import read
from run_encoder_real_profile import durable, sha
from audit_encoder_diagnostics import distance, interval_union
from audit_encoder_optaudit import native_archive, file_hashes
from audit_encoder_pairfusion import duration, raw_counter
from encoder_optaudit_stats import distribution, latency_summary, numerical_summary


def check_res(folder):
    r = read(folder / 'resources.json')
    assert r['exit_code'] == 0 and not r['remaining_processes']
    assert len(r['logical_cpus']) == 2 and r['min_host_available_bytes'] >= 8 * 1024 ** 3
    return r


def group_check_lite12(run, group, plan):
    import numpy as np

    folder = run / 'private' / group
    report = read(folder / 'events.json')
    manifest = plan['groups'][group]
    resource = check_res(folder)
    exits = read(folder / 'worker-exits.json')
    assert exits['all_zero'] and len(exits['workers']) == 4
    assert all(v['returncode'] == 0 for v in exits['workers'].values())
    assert [r['request_id'] for r in report['requests']] == [r['request_id'] for r in manifest['requests']]
    functional = group == 'functional'
    is_base = group.endswith('baseline')
    ctx_map = plan['baseline_contexts'] if is_base else plan['candidate_contexts']
    assert report['profile_enabled'] == functional

    parent = {r['request_id']: r for r in report['requests']}
    worker = {}
    profiles = {}
    cpu_op_totals = Counter()

    for f, bundle in report['workers'].items():
        assert read(folder / f / 'events.json') == bundle
        wanted = [r['request_id'] for r in manifest['requests'] if str(r['frames']) == f]
        assert wanted == [r['request_id'] for r in bundle['events']] == bundle['metadata']['registered_request_ids']
        assert bundle['metadata']['profile_enabled'] == functional
        assert [r['worker_seq'] for r in bundle['events']] == list(range(len(wanted)))
        assert [r['ort_run_ordinal'] for r in bundle['events']] == list(range(len(wanted)))
        worker.update({r['request_id']: r for r in bundle['events']})
        if functional:
            fi = int(f)
            wp = WINDOW_PLAN[fi]
            n_conv = len(wp['conv_chunks'])
            n_ctx = ctx_map[f]
            assert n_ctx == n_conv + 2
            events = read(Path(bundle['profile']))
            runs = sorted([e for e in events if e.get('name') == 'model_run'], key=lambda e: e['ts'])
            assert len(runs) == len(wanted)
            for call, actual in zip(bundle['events'], runs):
                a, b = actual['ts'], actual['ts'] + actual['dur']
                nodes = [e for e in events if e.get('args', {}).get('provider') and a <= e['ts'] <= e['ts'] + e['dur'] <= b]
                providers = Counter(e['args']['provider'] for e in nodes)
                assert providers.get('VitisAIExecutionProvider', 0) == n_ctx, (f, providers)
                assert set(providers) <= {'VitisAIExecutionProvider', 'CPUExecutionProvider'}, providers
                stages = defaultdict(list)
                indexes = []
                for e in nodes:
                    args = e['args']
                    if args['provider'] == 'CPUExecutionProvider':
                        assert fi != 400, f'400f expected 0 CPU ops, got {args}'
                        assert args['op_name'] in ('Split', 'Slice', 'Concat'), f'Unexpected CPU op: {args}'
                        cpu_op_totals[args['op_name']] += 1
                        stages['cpu_layout'].append((e['ts'], e['ts'] + e['dur']))
                    else:
                        idx = int(re.fullmatch(r'VitisAIExecutionProvider_vitis_ai_ep_\d+_(\d+)_kernel_time', e['name'])[1])
                        indexes.append(idx)
                        if idx < n_conv:
                            stages['convonly'].append((e['ts'], e['ts'] + e['dur']))
                        elif idx == n_conv:
                            stages['co_t12'].append((e['ts'], e['ts'] + e['dur']))
                            stages['body'].append((e['ts'], e['ts'] + e['dur']))
                        else:
                            stages['t12_proj'].append((e['ts'], e['ts'] + e['dur']))
                            stages['body'].append((e['ts'], e['ts'] + e['dur']))
                assert sorted(indexes) == list(range(n_ctx)), (f, indexes)
                covered = interval_union([x for k, vs in stages.items() if k != 'body' for x in vs])
                profiles[call['request_id']] = {
                    'model_run_ms': actual['dur'] / 1000,
                    'provider_union_ms': covered / 1000,
                    'outside_provider_union_ms': (actual['dur'] - covered) / 1000,
                    'convonly_ms': (interval_union(stages['convonly']) / 1000) if stages['convonly'] else 0.0,
                    'co_t12_ms': (interval_union(stages['co_t12']) / 1000) if stages['co_t12'] else 0.0,
                    't12_proj_ms': (interval_union(stages['t12_proj']) / 1000) if stages['t12_proj'] else 0.0,
                    'body_ms': (interval_union(stages['body']) / 1000) if stages['body'] else 0.0,
                    'cpu_layout_ms': (interval_union(stages['cpu_layout']) / 1000) if stages['cpu_layout'] else 0.0,
                }
    assert set(parent) == set(worker)
    for rid, row in parent.items():
        own = worker[rid]
        a, b = row['parent_backend'], own['session_run']
        assert a['start_ns'] <= b['start_ns'] <= b['end_ns'] <= a['end_ns']
        assert own['response_shape'] == row['output_shape']
    for snap in report['counters']:
        completed = manifest['requests'][:snap['completed_requests']]
        for f, item in snap['workers'].items():
            value = raw_counter(folder / f, item, report['ready'][f]['pid'])
            assert value == sum(ctx_map[str(r['frames'])] for r in completed if str(r['frames']) == f)
    first, last = report['counters'][0], report['counters'][-1]
    xrt = sum(last['workers'][f]['completed'] - first['workers'][f]['completed'] for f in first['workers'])
    windows = {w['key']: w for c in plan['cases'] for w in c['windows']}
    calls = []
    for call in report['calls']:
        rows = [parent[rid] for rid in call['requests']]
        actual = folder / call['output_file']
        assert sha(actual) == call['output_sha256']
        blob = b''.join(Path(row['output_file']).read_bytes() for row in rows)
        assert blob == actual.read_bytes()
        for row in rows:
            w = windows[row['window_key']]
            v = np.fromfile(row['output_file'], '<f4').reshape(w['shape'])
            assert np.isfinite(v).all()
            expected = Path(w['references']['baseline']['path']) if is_base else run / 'private/functional' / (w['key'] + '.candidate.f32')
            assert Path(row['output_file']) == expected and sha(expected) == row['output_sha256']
            cpu = np.fromfile(w['references']['cpu']['path'], '<f4').reshape(w['shape'])
            m = distance(v, cpu)
            assert m['missing_nonzero_rows'] == m['missing_nonzero_columns'] == 0
        whole = duration(call['total'])
        prepare = sum(map(duration, call['prepare']))
        backend = sum(map(duration, call['backend']))
        join = duration(call['join'])
        assert whole - prepare - backend - join >= -1e-6
        item = {
            'case_id': call['case_id'], 'phase': call['phase'], 'repeat': call['repeat'],
            'total_ms': whole, 'round': 1 if group.startswith('r1') else 2,
            'backend': 'baseline' if is_base else 'candidate',
        }
        if functional and call['phase'] == 'real':
            keys = list(profiles[call['requests'][0]].keys())
            item['profile_ms'] = {k: sum(profiles[rid][k] for rid in call['requests']) for k in keys}
        calls.append(item)
    return calls, xrt, resource, dict(cpu_op_totals)


def audit(d, control):
    import numpy as np
    import onnx

    private = control / 'evidence'
    private.mkdir()
    resources = []

    # 1. Verify full-Encoder CPU semantic gates + all 10 compiled components (2 isolation + 8 body)
    comp_meta = read(d / 'components.json')
    comps = comp_meta['items']
    assert len(comps) == 10
    for f_str, checks in comp_meta['full_encoder_cpu_semantic_checks'].items():
        for tag, cm in checks.items():
            assert cm['max_abs'] <= 1e-4 and cm['mean_abs'] <= 1e-5 and cm['relative_l2'] <= 1e-4, (f_str, tag, cm)

    comp_summary, iso_summary = [], {}
    comp_xrt_total = 0
    for spec in comps:
        cid = spec['id']
        cdir = d / 'components' / cid
        resources.append(check_res(cdir / 'exec'))
        ev = read(cdir / 'evidence.json')
        assert ev['status'] == 'compiled_and_verified' and ev['all_npu']
        assert ev['assignment'].get('VAIML', 0) > 0 and ev['assignment'].get('CPU', 0) == 0
        assert ev['partition_info']['use_lite'] is True and ev['partition_info']['tp_size'] == 2
        assert ev['partition_info']['enable_preemption'] == 0
        assert sha(spec['model']) == spec['model_sha256'] == ev['source_model_sha256']
        assert read(cdir / 'ep-config.json')['passes'][1]['vaiml_config'] == VAIML_CFG
        n_calls = 3 * len(spec['cases'])
        assert ev['xrt'] == {'submitted': n_calls, 'completed': n_calls}
        comp_xrt_total += n_calls
        for c in spec['cases']:
            runs = ev['cases'][c['name']]['runs']
            assert len(runs) == 3
            blobs = [Path(r['path']).read_bytes() for r in runs]
            assert len(set(blobs)) == 1
        if spec['kind'] == 'isolation':
            iso_summary[cid] = {
                'compile_s': ev['compile_s'],
                'vaiml_nodes': ev['assignment']['VAIML'],
                'partition_info': ev['partition_info'],
                'cases': {
                    k: {
                        'full_relative_l2': v['vs_cpu']['relative_l2'],
                        'isolated_delta_relative_l2': v['isolated_delta_vs_cpu']['relative_l2'],
                        'quarter_col_rel_l2': v['quarter_col_rel_l2'],
                    } for k, v in ev['cases'].items()
                },
            }
        comp_summary.append({
            'id': cid, 'kind': spec['kind'], 'frames': spec['frames'],
            'compile_s': ev['compile_s'], 'vaiml_nodes': ev['assignment']['VAIML'],
            'use_lite': ev['partition_info']['use_lite'], 'tp_size': ev['partition_info']['tp_size'],
            'xrt_completed': n_calls,
        })

    # 2. Re-extract actual packed archives and verify all new + reused Stage 2 convonly payloads
    cache = {}
    packages = []
    for f in FRAMES:
        new_dir = d / 'packed/models' / str(f)
        ev = read(new_dir / 'evidence.json')
        assert sha(new_dir / 'encoder.onnx') == ev['model_sha256']
        packed = native_archive(ROOT, new_dir / 'encoder_contexts.bin', private / f'packed-{f}', cache)
        assert packed['archive_sha256'] == ev['context_sha256'] and packed['rai_sha256'] == ev['rai_sha256']
        model = onnx.load(new_dir / 'encoder.onnx', load_external_data=False)
        ep_nodes = [n for n in model.graph.node if n.op_type == 'EPContext']
        non_ep_ops = [n.op_type for n in model.graph.node if n.op_type != 'EPContext']
        if f == 400:
            assert non_ep_ops == [], non_ep_ops
        else:
            assert set(non_ep_ops) <= {'Slice', 'Split', 'Concat'}, non_ep_ops
        defs = packed['package']['metaDef']
        assert [v['vaimlParam']['subgraphName'] for v in defs] == ev['ep_sequence']
        assert len(ep_nodes) == len(defs) == ev['context_count']

        verified_files, reused_files = 0, 0
        for cname, cinfo in ev['components'].items():
            csrc = Path(cinfo['source'])
            dec = native_archive(ROOT, csrc / 'context.onnx_VITISAI.bin', private / f'src-{f}-{cname}', cache)
            src_sub = dec['directory'] / cinfo['native_name']
            act_sub = packed['directory'] / cname
            a, b = file_hashes(src_sub), file_hashes(act_sub)
            assert set(a) == set(b) and a
            for k in a:
                if k == 'partition-info.json':
                    p_src, p_act = read(src_sub / k), read(act_sub / k)
                    assert p_act.get('enable_preemption') == 0 and p_src.get('enable_preemption') == 0
                    if cname in ('co_t12', 't12_proj'):
                        assert p_act.get('use_lite') is True and p_act.get('tp_size') == 2
                    p_src.pop('modelname')
                    assert p_act.pop('modelname') == cname
                    assert p_src == p_act
                else:
                    assert a[k] == b[k]
            verified_files += len(a)
            if cinfo['reused_from_frontsplit']:
                fs_sub = PREV_FS / 'packed/models' / str(f) / 'compiled' / cname
                assert file_hashes(fs_sub) == b
                reused_files += len(a)
        packages.append({
            'frames': f, 'tokens': f // 100 * 13, 'contexts': len(defs),
            'conv_chunks': ev['conv_chunks'], 'ep_sequence': ev['ep_sequence'],
            'verified_native_files': verified_files, 'reused_frontsplit_conv_files': reused_files,
            'outer_non_ep_ops': non_ep_ops, 'enable_preemption': 0,
        })

    # 3. Verify functional + 4 AB/BA measurement cells
    plan = read(d / 'private/plan.json')
    order = [c['id'] for c in plan['cases'] if c['cohort'] == 'real']
    entries, profiles, totals, init, cpu_ops_func = [], [], {}, {}, {}
    for cell in ('functional', *CELLS):
        rows, xrt, r, cpu_ops = group_check_lite12(d, cell, plan)
        resources.append(r)
        events = read(d / 'private' / cell / 'events.json')
        assert len(events['requests']) == (36 if cell == 'functional' else 28)
        totals[cell] = xrt
        if cell == 'functional':
            profiles = [v['profile_ms'] for v in rows if v['phase'] == 'real']
            assert len(profiles) == 6
            cpu_ops_func = cpu_ops
        else:
            assert Counter(v['phase'] for v in rows) == {'first': 4, 'warmup': 12, 'formal': 6}
            formal = [v for v in rows if v['phase'] == 'formal']
            assert [v['case_id'] for v in formal] == (order if cell.startswith('r1') else order[::-1])
            entries.extend(formal)
            init[cell] = {k: sum(duration(v[k]) for v in events['ready'].values()) for k in ('spawn_to_ready', 'session_load')}

    # 4. Latency + exact paired bootstrap
    latency, pairs = latency_summary(entries, order)
    round_wins = []
    for i in (1, 2):
        vals = {(r['case_id'], r['backend']): r['total_ms'] for r in entries if r['round'] == i}
        round_wins.append(sum(vals[k, 'candidate'] < vals[k, 'baseline'] for k in order))

    # 5. Full numerical comparison vs M2 CPU, M4 GPU, and c1e78e2 baseline
    real_records, synthetic, byte_equal = [], [], Counter()
    for c in plan['cases']:
        ws = c['windows']
        refs = {k: np.concatenate([np.fromfile(w['references'][k]['path'], '<f4').reshape(w['shape']) for w in ws])
                for k in ws[0]['references']}
        cand = np.concatenate([np.fromfile(d / 'private/functional' / (w['key'] + '.candidate.f32'), '<f4').reshape(w['shape']) for w in ws])
        same = cand.tobytes() == refs['baseline'].tobytes()
        byte_equal[c['cohort']] += int(same)
        if c['cohort'] == 'real':
            real_records.append({
                'case_id': c['id'],
                'baseline': {k: distance(refs['baseline'], refs[k]) for k in ('cpu', 'gpu')},
                'candidate': {k: distance(cand, refs[k]) for k in ('cpu', 'gpu')},
                'candidate_vs_baseline': distance(cand, refs['baseline']),
            })
        else:
            cand_cpu = distance(cand, refs['cpu'])
            base_cpu = distance(refs['baseline'], refs['cpu'])
            item = {
                'case': c['id'], 'frames': ws[0]['frames'], 'same_bytes_as_baseline': same,
                'baseline_vs_cpu': base_cpu, 'candidate_vs_cpu': cand_cpu,
                'candidate_vs_baseline': distance(cand, refs['baseline']),
            }
            if ws[0]['frames'] == 800:
                item['original_800_synthetic_gate'] = {
                    'baseline': base_cpu['max_abs'] <= 0.02 and base_cpu['mean_abs'] <= 0.002 and base_cpu['relative_l2'] <= 0.05,
                    'candidate': cand_cpu['max_abs'] <= 0.02 and cand_cpu['mean_abs'] <= 0.002 and cand_cpu['relative_l2'] <= 0.05,
                }
            synthetic.append(item)

    numerical = numerical_summary(real_records)
    numerical['candidate_vs_baseline'] = {
        m: distribution([r['candidate_vs_baseline'][m] for r in real_records])
        for m in ('relative_l2', 'mean_abs', 'max_abs', 'cosine')
    }

    durable(private / 'recording-pairs.json', {'pairs': pairs, 'entries': entries, 'real_records': real_records})
    nc = read(d / 'launch.json')
    summary = {
        'status': 'passed_saved_evidence_audit',
        'run': str(d.relative_to(ROOT)),
        'baseline': str(PREV_FS.relative_to(ROOT)),
        'baseline_commit': 'c1e78e2',
        'audit': str(control.relative_to(ROOT)),
        'vaiml_config': VAIML_CFG,
        'runtime_provider_extra': plan['runtime_provider_extra'],
        'isolation_controls': iso_summary,
        'full_encoder_cpu_semantic_checks': comp_meta['full_encoder_cpu_semantic_checks'],
        'compiled_components': {
            'count': len(comp_summary),
            'total_compile_s': round(sum(x['compile_s'] for x in comp_summary), 2),
            'total_xrt_completed': comp_xrt_total,
            'items': comp_summary,
        },
        'packages': packages,
        'latency': latency,
        'faster_by_round': round_wins,
        'profile_ms_per_recording': {k: distribution([v[k] for v in profiles]) for k in profiles[0]},
        'functional_cpu_layout_ops': cpu_ops_func,
        'profile_scope': 'Separate functional sessions, real recording totals across two serial windows. Provider wall time includes transfer, execution, and waits.',
        'initialization_ms': init,
        'initialization_scope': 'Sum across four fresh isolated workers per cell, no OS file cache flush; excluded from formal timing.',
        'identical_to_prior_candidate': dict(byte_equal),
        'numerical': numerical,
        'synthetic': synthetic,
        'functional_windows': 36,
        'warmup_first_and_formal_windows': 112,
        'formal_recordings_per_backend': 12,
        'xrt': totals,
        'total_xrt': sum(totals.values()),
        'all_workers_exited_zero': True,
        'resources': {
            'peak_sampled_tree_rss_bytes': max(r['peak_sampled_bytes'] for r in resources),
            'minimum_host_available_bytes': min(r['min_host_available_bytes'] for r in resources),
        },
        'input_domain': 'Same six development recordings, 12 real windows. No transcript or end-to-end quality claims.',
        'recognition_evaluated': False,
        'numerical_acceptance': 'pending',
        'production_changed': False,
        'audit_scope': 'Separate saved-evidence checks, zero new inference during audit.',
        'source_commit': nc['commit'],
        'plan_sha256': nc['plan_sha256'],
    }
    durable(control / 'summary.json', summary)
    durable(ROOT / 'experiments/encoder-lite12/summary.json', summary)
    print('AUDIT PASSED:', summary['latency']['recording_two_round_means_ms']['baseline']['mean'],
          '->', summary['latency']['recording_two_round_means_ms']['candidate']['mean'])
