"""Read-only verification and anonymized aggregation for completed AISHELL retests."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from prepare_encoder_aishell import OUT, require
from run_encoder_real_profile import sha


def read(path):
    return json.loads(Path(path).read_text())


def memory(d):
    resources = [read(p) for p in d.rglob('resources.json')]
    require(all(r['exit_code']==0 and not r['remaining_processes'] for r in resources),'Resource exit')
    return dict(jobs=len(resources),max_rss_gib=max(r['peak_sampled_bytes'] for r in resources)/2**30,
                min_available_gib=min(r['min_host_available_bytes'] for r in resources)/2**30)


def verify_pair(d):
    import numpy as np
    meta = read(d/'complete.json')
    require(meta['action']=='pair' and sha(OUT/'extended60.jsonl')==meta['manifest'],'Unexpected run')
    n = 60 if len(meta['models'])==8 else 40
    ids = [f'A{i:03d}' for i in range(n)]
    samples = [json.loads(line) for line in (OUT/'extended60.jsonl').read_text().splitlines()][:n]
    shapes = {r['id']:'+'.join(map(str,r['frames'])) for r in samples}
    records = read(d/'records.json')
    total = Counter(f for s in samples for f in s['frames'])
    counts = {str(f):count*meta['models'][str(f)]['commands'] for f,count in total.items()}
    reference = {c['id']:c for c in read(Path(meta['source'])/'complete.json')['cases']}
    by_id = defaultdict(list)
    startup,rounds = [],[]
    for i in range(meta['rounds']):
        nd,gd = d/f'npu-{i}', d/f'gpu-{i}/out'
        gpu = read(gd/'native.json')
        npu = read(nd/'timing.json')
        require(npu['formal_xrt']==counts and 'No hardware contexts running' in (nd/'released.txt').read_text(), 'XRT')
        require(gpu['status']=='completed' and any('Vulkan' in dev['name'] and dev['bytes']>0 for dev in gpu['placement']), 'Vulkan')
        startup.append(npu['startup_s'])
        rows = [r for r in records if r['round']==i and r['id'].startswith('A')]
        require(sorted(r['id'] for r in rows)==ids,'Coverage')
        g = {r['id']:r for r in gpu['calls']}
        t = {r['id']:r for r in npu['calls']}
        require(list(t)==list(g) and [k for k in t if k.startswith('A')]==[r['id'] for r in rows], 'Order')
        for r in rows:
            k = r['id']
            require(r['shape']==shapes[k] and r['gpu_ms']==g[k]['timing']['total_ms'] and
                    r['npu_ms']==t[k]['total_ms'] and min(r['gpu_ms'],r['npu_ms'])>0, 'Timing')
            paths = [gd/g[k]['output_file'],nd/(k+'.f32'),Path(reference[k]['cpu'])]
            expected = meta['outputs'][k]
            require([sha(p) for p in paths]==[expected['gpu_sha256'],expected['sha256'],reference[k]['cpu_sha256']], 'Drift')
            if i==0:
                a,b,c = [np.fromfile(p,'<f4').astype('float64') for p in paths]
                for key,y,x in [('npu_gpu',b,a),('npu_cpu',b,c),('gpu_cpu',a,c)]:
                    require(math.isclose(r[key]['relative_l2'],float(np.linalg.norm(y-x)/np.linalg.norm(x)),rel_tol=1e-8),'L2')
            by_id[k].append(r)
        rounds.append([mean(r[k] for r in rows) for k in ('gpu_ms','npu_ms')])
    out = {}
    for shape in ['all','core40',*sorted(set(shapes.values()))]:
        keys = [k for k in ids if shape=='all' or shapes[k]==shape or (shape=='core40' and int(k[1:])<40)]
        rows = [r for k in keys for r in by_id[k]]
        g,npu = ([r[t] for r in rows] for t in ('gpu_ms','npu_ms'))
        stats = dict(recordings=len(keys), pairs=len(g), gpu=mean(g), npu=mean(npu),speedup=mean(g)/mean(npu),
                     median=median(npu),p95=float(np.percentile(npu,95)),faster=sum(b<a for a,b in zip(g,npu)),
                     session=mean(r['session_ms'] for r in rows))
        for field in ('npu_cpu','npu_gpu','gpu_cpu'):
            vals = [by_id[k][0][field]['relative_l2'] for k in keys]
            stats[field] = [mean(vals),min(vals),max(vals)]
        require(math.isclose(stats['speedup'],meta['summary'][shape]['speedup']), 'Speedup')
        out[shape] = stats
    return dict(run=d.name,variant=meta['variant'],rounds=rounds,formal_xrt=sum(counts.values())*len(rounds),
                startup_s=mean(startup),resources=memory(d),groups=out)


def latency(d):
    from audit_encoder_latency import parse_profiles
    folder = Path(read(d/'complete.json')['events_dir'])
    plan = read(folder/'plan.json')
    times,counts = defaultdict(list),{}
    for g in ('main','diagnostic'):
        group = read(folder/g/'events.json')
        require(group['status']=='completed' and read(folder/g/'worker-exits.json')['all_zero'], 'Probe exit')
        for e in group['calls']:
            span=e['total']
            times[e['phase']+'-'+e['mode']].append((span['end_ns']-span['start_ns'])/1e6)
        for f,w in group['workers'].items():
            for e in w['events']:
                if e['mode']=='B' and e['phase']=='formal':
                    span=e['trace']['session_run']
                    times['session'].append((span['end_ns']-span['start_ns'])/1e6)
        snapshots=group['counters']
        counts[g]=sum(w['completed']-snapshots[0]['workers'][f]['completed']
                      for f,w in snapshots[-1]['workers'].items())
        require(counts[g]==sum(e['frames']//100+25 for e in plan['groups'][g]['requests']
                               if e['phase']!='control'), 'Probe completion')
    plan['models']={}
    for f in (400,500,700,800):
        plan['models'][str(f)]={'nodes':[dict(index=i,stage='frontend' if i<f//100 else
            ('transformer' if i<f//100+24 else 'projection')) for i in range(f//100+25)]}
    profiles,coverage,_=parse_profiles(folder.parent,plan,group)
    for e in group['requests']:
        if e['phase']=='formal':
            row=profiles[e['request_id']]
            for key,val in row['stages'].items():
                times[key].append(val['union_ms'])
    return dict(run=d.name,xrt=counts,metrics={k:[len(v),mean(v)] for k,v in times.items()},resources=memory(folder))


def bridge(d):
    from audit_mtmd_async_prefetch import verify_bridge_dir, extract_asr_text
    folder=d/'gates'
    meta=read(folder/'run-meta.json')
    require(meta['status']=='completed' and meta['baseline_preserved_after_run'],'Bridge incomplete')
    for k in ('initial','final'):
        require('No hardware contexts running' in (folder/'xrt'/f'{k}.txt').read_text(),'Context left')
    rows=[json.loads(s) for s in (OUT/'extended60.jsonl').read_text().splitlines()]
    items={r['id']:r['frames'] for r in rows}
    require(meta['dev_window_frames']==list(items.values()) and len(items)==60,'Dataset mismatch')
    b=folder/'gate-b-parity'
    c=folder/'gate-c-mtmd-helper'
    scale=folder/'gate-d-scaling'
    e=folder/'gate-e-server'
    stages=[b]+[c/f'round-{r}' for r in range(4)]+[scale,e]
    daemons=[verify_bridge_dir(s/'bridge') for s in stages]
    frozen=read(Path(read(d/'complete.json')['source'])/'complete.json')['outputs']
    for i,k in enumerate(items):
        for suffix in ('sync','async'):
            require(sha(b/f'case{i}-{suffix}.f32')==frozen[k]['sha256'],'Bridge drift')
    parity=read(b/'parity-summary.json')
    require(parity['total_async_hits']==parity['total_windows']==75,'Parity coverage')
    modes=('gpu-sync','npu-sync','npu-async')
    stats=dict(run=d.name,windows=75,daemons=daemons,c={},e={},scaling={})
    for mode in (*modes,'npu-serial'):
        rr=read(scale/(mode+'.json'))['cases']
        require(Counter(r['audio_windows'] for r in rr)=={1:4,2:4,3:4,4:4},'Scaling')
        stats['scaling'][mode]=[mean(r['prompt_eval_wall_ms'] for r in rr if r['audio_windows']==w)
                                for w in range(1,5)]
    for label,n in [('c',4),('e',2)]:
        import numpy as np
        text, times, capped = {}, {}, set()
        totals='total_asr_wall_ms' if label=='c' else 'http_wall_ms'
        first='prompt_eval_wall_ms' if label=='c' else 'prompt_ms'
        for mode in modes:
            metrics={}
            if label=='c':
                calls=[]
                for i in range(n):
                    run=read(c/f'round-{i}'/(mode+'.json'))['cases']
                    require([r['id'] for r in run]==list(items)[::1 if i%2==0 else -1], 'Gate C order')
                    calls.extend([dict(r,round=i) for r in run])
                for r in calls:
                    size=len(items[r['id']])
                    require(r['audio_windows']==size and r['prefetch_hits']==(size if mode=='npu-async' else 0),'C hits')
                fields=['audio_encode_wait_ms','llm_prefill_ms','prompt_eval_wall_ms','decode_wall_ms','total_asr_wall_ms']
                text[mode]={(r['round'],r['id']):extract_asr_text(r['text']) for r in calls}
                metrics['hits']=sum(r['prefetch_hits'] for r in calls)
                metrics['token_limit']=sum(len(r['token_ids'])>=256 for r in calls)
            else:
                report=read(e/mode/'server-results.json')
                # GPU logs omit the parenthesized NPU counters. Count all audio events.
                chunks=(e/mode/'llama-server.log').read_text(errors='replace').count('audio processed in ')
                hits=report['server_log_npu_prefetch_hits_total']
                require(chunks==151 and (mode=='gpu-sync' or report['server_log_npu_chunks_total']==chunks),
                        'Server window count')
                require(hits==(chunks if mode=='npu-async' else 0),'Server hits')
                calls=[dict(r,**r['timings']) for r in report['calls']]
                fields=['http_wall_ms','prompt_ms','text_prefill_wall_ms','audio_encode_ms','predicted_ms']
                text[mode]={(r['round'],r['id']):r['text'] for r in calls}
                metrics.update(hits_including_warmup=hits,windows_including_warmup=chunks,
                               min_available_gib=report['min_avail_bytes']/2**30,
                               startup_s=report['startup_s'],token_limit=sum(r['predicted_n']>=256 for r in calls))
            times[mode]={(r['round'],r['id']):r for r in calls}
            for r in calls:
                count=len(r['token_ids']) if label=='c' else r['predicted_n']
                if count>=256:
                    capped.add(r['id'])
            require(len(calls)==n*60 and set(text[mode])=={(i,k) for i in range(n) for k in items}, 'Missing ID/round')
            metrics['calls']=len(calls)
            for key in fields:
                values=[r[key] for r in calls]
                require(all(math.isfinite(x) and x>=0 for x in values), key)
                metrics[key]=mean(values)
            stats[label][mode]=metrics
        for x,y in ((modes[0],modes[1]),(modes[1],modes[2])):
            stats[label][x+'_vs_'+y]=sum(text[x][k]==text[y][k] for k in text[x])
        # Exclude the entire recording across every mode and round only for the sensitivity table.
        stats[label]['capped_recordings']=len(capped)
        stats[label]['uncapped_recordings']=len(items)-len(capped)
        stats[label]['uncapped_ms']={mode:mean(r[totals] for (_,cid),r in times[mode].items()
                                              if cid not in capped) for mode in modes}
        groups=defaultdict(list)
        for row in rows:
            groups[row['speaker_id']].append(row['id'])
        require(len(groups)==20 and all(len(v)==3 for v in groups.values()),'Cluster size')
        for k in (totals,first):
            for a,b in [('npu-sync','gpu-sync'),('npu-async','npu-sync')]:
                delta={i:times[a][i][k]-times[b][i][k] for i in times[a]}
                speaker=np.array([mean(delta[j,s] for s in ids for j in range(n)) for ids in groups.values()])
                indices=np.random.default_rng(20261226).integers(len(speaker),size=(10000,len(speaker)))
                ci=np.percentile(speaker[indices].mean(axis=1),[2.5,97.5])
                stats[label][k+'_'+a+'_minus_'+b]=dict(mean=mean(delta.values()),ci=ci.tolist(),
                    faster=sum(v<0 for v in delta.values()),round_ms=[mean(delta[j,s] for s in items) for j in range(n)],
                    single_ms=mean(v for (_,s),v in delta.items() if len(items[s])==1),
                    double_ms=mean(v for (_,s),v in delta.items() if len(items[s])==2))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    results={}
    for path in parser.parse_args().paths:
        info=read(path/'complete.json')
        key=info['variant'] or info['action']
        require(key not in results, 'Duplicate variant')
        results[key]={'latency':latency,'bridge':bridge}.get(key,verify_pair)(path)
    print(json.dumps(results,indent=2,allow_nan=False))
