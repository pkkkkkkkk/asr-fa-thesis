"""One new pooled observation per dev utterance. Reuse saved DRY texts for CER only."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import time

from audit_aishell_pipeline import audit_block, intervals, norm, record, summarize
from compare_aishell_dry import edit_count, repeat_stats
from midpoint_npu_bridge import POOLED_SHA, load_pooled_models
from project_config import asset, load_config, ROOT
from run_aishell_guard_full import read_blocks
from run_aishell_pipeline import block, MANIFEST, WARM, samples
from run_encoder_pairfusion import read
from run_encoder_real_profile import durable, sha
from run_pipeline import check_idle

BASE = ROOT/'results/pooled-integration'
OLD = ROOT/'results/aishell-pipeline/dry-full01'
BLOCK_SIZE = 13
PAUSE = 1


def historical(rows, cfg):
    setup = read(OLD/'setup.json')
    assert setup['manifest'] == MANIFEST and setup['asr_dry'] and not setup['repeat_guard']
    assert setup['seed'] == 20261217
    files = [asset(cfg,k) for k in ('asr_binary','fa_binary','asr_model','asr_mmproj','fa_model','fa_mmproj')]
    files += [files[0].parent/x for x in ('libmtmd.so.0','libllama-server-impl.so')]
    for p in files:
        assert sha(p) == setup['sha256'][str(p)]
    previous, evidence = read_blocks(OLD, rows)
    assert len(previous) == 600 and len(evidence) == 48
    return {label:[previous[mode,r['sample_id']] for r in rows]
            for mode,label in [('gpu','gpu'),('npu-sync','midpoint')]}


def quality(group, rows):
    result = summarize(group)
    assert len(group) == result['n'] == result['valid_boundaries'] == 300
    assert result['reference_chars'] == 4964
    for x,r in zip(group,rows):
        assert edit_count(norm(r['reference_text']), x['hyp']) == x['errors']
    repeats = [repeat_stats(x['text']) for x in group]
    return dict(**{k:result[k] for k in ('n','edits','cer_pct','exact','reference_chars','valid_boundaries','capped')},
                five_copies=sum(x for x,y in repeats), long_repeats=sum(y for x,y in repeats),
                max_generation=max(x['times']['predicted_n'] for x in group))


def compare(old, current):
    pairs = list(zip(old,current))
    assert all(a['speaker']==b['speaker'] and a['windows']==b['windows'] for a,b in pairs)
    return dict(cer_delta_pp=round(100*sum(b['errors']-a['errors'] for a,b in pairs)/4964,5),
                speaker_bootstrap95_pp=intervals(pairs)['cer_delta_pp'],
                same_text=sum(a['hyp']==b['hyp'] for a,b in pairs),
                same_text_and_fa=sum(a['hyp']==b['hyp'] and a['words']==b['words'] for a,b in pairs),
                fewer_edits=sum(a['errors']>b['errors'] for a,b in pairs),
                more_edits=sum(a['errors']<b['errors'] for a,b in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--execute',action='store_true')
    action.add_argument('--audit',type=Path)
    action.add_argument('--resume',type=Path, help='Continue at the first unstarted block')
    args = parser.parse_args()
    if not __debug__ or os.getenv('THESIS_CONFIG'):
        raise RuntimeError('Use default config with assertions enabled')
    os.umask(0o077)
    rows, cfg = samples(), load_config()
    previous = historical(rows,cfg)
    assert len(load_pooled_models()) == 8
    execute = args.execute or args.resume is not None
    if execute:
        signal.signal(signal.SIGTERM, on_term)
        check_idle(cfg['network'])
        assert shutil.disk_usage(BASE).free >= 4*2**30
    if args.execute:
        d = BASE/datetime.now(timezone.utc).strftime('quality-%Y%m%dT%H%M%SZ')
        d.mkdir()
        print(d,flush=True)
        durable(d/'setup.json',dict(manifest=MANIFEST,w5_sha256=POOLED_SHA,block_size=BLOCK_SIZE,pause_s=PAUSE,
                                    pipeline_sha256=sha(asset(cfg,'pipeline_script')),
                                    previous_setup_sha256=sha(OLD/'setup.json'), script=sha(Path(__file__))))
    else:
        d = (args.resume or args.audit).resolve()
        assert d.parent == BASE and d.name.startswith('quality-')
    setup = read(d/'setup.json')
    assert setup['manifest']==MANIFEST and setup['w5_sha256']==POOLED_SHA
    assert setup['previous_setup_sha256']==sha(OLD/'setup.json')
    assert setup['block_size']==BLOCK_SIZE and setup['pause_s']==PAUSE
    assert setup['pipeline_sha256']==sha(asset(cfg,'pipeline_script'))
    if args.resume:
        assert setup['script']==sha(Path(__file__)) and not (d/'summary.json').exists()
    current, blocks = [], []
    for i,offset in enumerate(range(0,len(rows),BLOCK_SIZE)):
        batch = rows[offset:offset+BLOCK_SIZE]
        path = d/f'{i:02d}-pooled'
        if execute and not path.exists():
            if i:
                time.sleep(2)
            block(cfg,path,'npu-sync',batch,True,asr_dry=True,npu_variant='pooled',pause_s=PAUSE)
        if not (path/'finish.json').is_file():
            raise RuntimeError(f'Missing or partial block {path.name}, inspect before continuing')
        assert read(path/'start.json')['pause_s']==PAUSE
        plan = read(path/'start.json')['plan']
        assert plan['asr_dry'] and plan['repeat_guard'] and plan['slots']==1
        assert plan['asr_command']==read(OLD/'00-gpu/start.json')['plan']['asr_command']
        calls, info = audit_block(path,'npu-sync',batch,variant='pooled')
        current.extend(record(item,r) for item,r in zip(calls,batch))
        res = info['resources']
        blocks.append(dict(n=len(batch), bridge=info['bridge'], windows=info['windows_with_warmup'],
                           peak_mib=res['peak_process_rss_mib'], min_available_gib=res['min_available_gib']))
        print('Audited',len(current),flush=True)
    stats = summarize(current)
    result = dict(run=d.name, manifest=MANIFEST, variant='pooled', w5_sha256=POOLED_SHA,
                  repeat_guard=True, asr_dry=True, speakers=20, slots=1, synthetic_warmups=len(WARM)*len(blocks),
                  block_size=BLOCK_SIZE, pause_s=PAUSE, historical_source=OLD.name,
                  windows=sum(len(x['windows']) for x in current), blocks=blocks,
                  pooled=dict(**quality(current,rows),repeat_stops=stats['repeat_stops'],
                              wall_ms=stats['times']['wall_ms'],rtf=stats['rtf']),
                  historical_dry_only={k:quality(group,rows) for k,group in previous.items()},
                  pooled_minus_saved={k:compare(group,current) for k,group in previous.items()})
    assert result['historical_dry_only']['gpu']['edits']==446
    assert result['historical_dry_only']['midpoint']['edits']==457
    if execute:
        durable(d/'summary.json',result)
    else:
        assert read(d/'summary.json') == result
    print(result['pooled'],result['pooled_minus_saved'])


def on_term(*_):
    raise SystemExit(143)


if __name__=='__main__':
    main()
