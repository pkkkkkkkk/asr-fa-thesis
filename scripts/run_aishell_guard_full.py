"""Full AISHELL pairs with matched short blocks and independent repetition controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import signal
import time

from audit_aishell_pipeline import audit_block, intervals, paired, read, record
from compare_aishell_guard import observations, comparison
from project_config import ROOT, asset, load_config
from run_aishell_pipeline import DATA, MANIFEST, WARM, block, samples
from run_encoder_real_profile import durable, sha
from run_pipeline import DRY_SETTINGS, add_repetition_options


def layout(rows):
    for i, offset in enumerate(range(0, len(rows), 13)):
        batch = rows[offset:offset+13]
        modes = ('gpu','npu-sync') if i % 2 == 0 else ('npu-sync','gpu')
        for mode in modes:
            yield f'{i:02d}-{mode}', mode, batch


def read_blocks(directory, rows, partial=False):
    setup = read(directory/'setup.json')
    dry = setup.get('asr_dry', False)
    assert setup['manifest'] == MANIFEST and isinstance(setup['repeat_guard'], bool)
    records, evidence = {}, {}
    reference = None
    for name, mode, batch in layout(rows):
        folder = directory/name
        if partial and not (folder/'finish.json').exists():
            continue
        start = read(folder/'start.json')
        plan = {k:v for k,v in start['plan'].items() if k != 'encoder'}
        assert plan['repeat_guard'] == setup['repeat_guard'] and plan.get('asr_dry', False) == dry
        assert ('--dry-multiplier' in plan['asr_command']) == dry
        if dry:
            assert plan['dry_verified'] == DRY_SETTINGS
        assert start['pause_s'] == 1
        reference = reference or plan
        assert plan == reference
        calls, info = audit_block(folder, mode, batch)
        evidence[name] = info
        for item,row in zip(calls,batch):
            key = (mode,row['sample_id'])
            assert key not in records
            records[key] = record(item,row)
    return records,evidence


def summarize(directory):
    rows = samples()
    records, evidence = read_blocks(directory, rows)
    assert len(records) == 600
    pairs = [(records['gpu',r['sample_id']],records['npu-sync',r['sample_id']]) for r in rows]
    assert all(a['windows'] == b['windows'] for a,b in pairs)
    assert all(x['valid'] for x in records.values())
    setup = read(directory/'setup.json')
    report = dict(status='passed', run=directory.name, repeat_guard=setup['repeat_guard'],
                  asr_dry=setup.get('asr_dry', False),
                  manifest=MANIFEST, requests=600, speakers=20, block_size=13,
                  pause_s=1, blocks=evidence, overall=paired(pairs),
                  by_windows={n:paired([(a,b) for a,b in pairs if len(a['windows'])==n]) for n in (1,2)},
                  by_duration={label:paired([(a,b) for a,b in pairs if a['duration_bin']==label])
                               for label in ('lt4','4to6','6to8','8to10','ge10')},
                  speaker_bootstrap_95=intervals(pairs),
                  by_first_mode={mode:paired([p for i,p in enumerate(pairs)
                                      if ('gpu' if i//13 % 2 == 0 else 'npu-sync')==mode])
                                 for mode in ('gpu','npu-sync')})
    # Historical unguarded measurements span restarts and differing block sizes.
    # Keep their comparison separate from the matched GPU/NPU result.
    old = observations(ROOT/'results/aishell-pipeline/ab01', rows, partial=True)
    completion = ROOT/'results/aishell-pipeline/completion02'
    for name, mode, batch in [('gpu-missing','gpu',rows[150:])]+[
            (f'npu-missing-{i}','npu-sync',rows[261+i:274+i]) for i in (0,13,26)]:
        calls,_ = audit_block(completion/name,mode,batch)
        old.update({(mode,r['sample_id']):record(c,r) for c,r in zip(calls,batch)})
    assert old.keys() == records.keys()
    before_config = read(completion/'setup.json')['config']
    after_config = read(directory/'setup.json')['config']
    assert before_config == after_config
    for path,digest in read(completion/'setup.json')['sha256'].items():
        if path in read(directory/'setup.json')['sha256']:
            assert digest == read(directory/'setup.json')['sha256'][path]
    report['historical_switch_comparison'] = {
        mode:{label:comparison(old,records,[k for k in old if k[0]==mode and pred(old[k])])
              for label,pred in [('all',lambda r:True),
                                 ('previously_capped',lambda r:r['times']['predicted_n']>=256),
                                 ('previously_uncapped',lambda r:r['times']['predicted_n']<256)]}
        for mode in ('gpu','npu-sync')}
    label = 'both' if report['repeat_guard'] and report['asr_dry'] else (
        'dry' if report['asr_dry'] else 'guarded' if report['repeat_guard'] else 'neither')
    if label != 'guarded':
        for groups in report['historical_switch_comparison'].values():
            for group in groups.values():
                if 'guarded' in group:
                    group[label] = group.pop('guarded')
    for mode in ('gpu','npu-sync'):
        hits = [r for key,r in records.items() if key[0]==mode and r['repeat_stop']]
        report.setdefault('triggered_samples',{})[mode] = dict(
            n=len(hits), edits=sum(r['errors'] for r in hits),
            reference_chars=sum(r['chars'] for r in hits),
            by_windows=dict(Counter(str(len(r['windows'])) for r in hits)))
    durable(directory/'summary.json',report)
    print(json.dumps({k:report['overall'][k] for k in ('npu_faster','normalized_equal')},
                     ensure_ascii=True),flush=True)
    for mode in ('gpu','npu'):
        group = report['overall'][mode]
        print(mode,group['n'],group['cer_pct'],group['capped'],group['repeat_stops'],
              group['times']['wall_ms'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--audit-only',action='store_true')
    add_repetition_options(parser)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('requires assertions')
    directory = args.directory.resolve()
    assert directory.is_relative_to(ROOT/'results')
    if args.audit_only:
        summarize(directory)
        return
    cfg = load_config(ROOT/'configs/llama-fa.json')
    rows = samples()
    directory.mkdir(parents=True,exist_ok=False)
    assets = [asset(cfg,key) for key in ('asr_binary','fa_binary','asr_model','asr_mmproj',
                                       'fa_model','fa_mmproj','pipeline_script')]
    assets += [asset(cfg,'asr_binary').parent/name for name in ('libmtmd.so.0','libllama-server-impl.so')]
    assets += [ROOT/'scripts'/name for name in (
        'run_aishell_guard_full.py','run_aishell_pipeline.py','run_pipeline.py',
        'run_placement_ab.py','audit_aishell_pipeline.py','midpoint_npu_bridge.py')]
    assets += [Path(cfg['_file']), *WARM]
    digests = {str(p):sha(p) for p in assets}
    durable(directory/'setup.json',dict(manifest=MANIFEST,repeat_guard=args.repeat_guard,
              asr_dry=args.asr_dry,block_size=13,
              pause_s=1,seed=20261217,config=cfg,sha256=digests))
    counts = Counter()
    for name,mode,batch in layout(rows):
        block(cfg,directory/name,mode,batch,args.repeat_guard,pause_s=1,asr_dry=args.asr_dry)
        calls,_ = audit_block(directory/name,mode,batch)
        counts[mode] += len(calls)
        durable(directory/'progress.json',dict(completed=dict(counts),last_block=name))
        print('verified',name,dict(counts),flush=True)
        time.sleep(2)
    assert all(sha(Path(p))==digest for p,digest in digests.items())
    summarize(directory)


if __name__ == '__main__':
    def stop(sig,frame):
        raise SystemExit(128+sig)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    main()
