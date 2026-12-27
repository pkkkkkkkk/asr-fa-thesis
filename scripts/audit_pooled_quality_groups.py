"""Audit the frozen pooled quality report, including error counts by window count."""
import argparse
from collections import Counter
from pathlib import Path

from audit_aishell_pipeline import audit_block, norm, record
from compare_aishell_dry import edit_count
from compare_aishell_guard import observations
from run_aishell_pipeline import samples
from run_encoder_pairfusion import read
from run_encoder_real_profile import durable, sha
from project_config import load_config
from run_pooled_quality import BASE, OLD, BLOCK_SIZE, historical


def affected(rows):
    root = OLD.parent
    unguarded = observations(root/'ab01', rows, partial=True)
    for name, mode, batch in [('gpu-missing','gpu',rows[150:])] + [
            (f'npu-missing-{i}','npu-sync',rows[261+i:274+i]) for i in (0,13,26)]:
        calls, _ = audit_block(root/'completion02'/name, mode, batch)
        unguarded.update({(mode,r['sample_id']):record(c,r) for c,r in zip(calls,batch)})
    caps = [key[1] for key,x in unguarded.items() if x['times']['predicted_n'] >= 256]
    assert len(unguarded)==600 and len(caps)==8 and len(set(caps))==5
    return set(caps)


def group(rows, outputs, indices):
    chars = sum(len(norm(rows[i]['reference_text'])) for i in indices)
    result = dict(n=len(indices), reference_chars=chars)
    for name, records in outputs.items():
        counts = [edit_count(norm(rows[i]['reference_text']), records[i]['hyp']) for i in indices]
        assert counts == [records[i]['errors'] for i in indices]
        result[name] = dict(edits=sum(counts), cer_pct=round(100*sum(counts)/chars,5),
                            exact=counts.count(0))
    return result


def audit(run):
    summary = read(run/'summary.json')
    assert run.parent == BASE and summary['run'] == run.name
    assert summary['variant']=='pooled' and summary['block_size']==BLOCK_SIZE
    assert sha(Path(__file__).with_name('run_pooled_quality.py')) == read(run/'setup.json')['script']
    rows = samples()
    outputs = historical(rows, load_config())
    records, ids = [], []
    for i,offset in enumerate(range(0,len(rows),BLOCK_SIZE)):
        batch = rows[offset:offset+BLOCK_SIZE]
        folder = run/f'{i:02d}-pooled'
        calls, info = audit_block(folder,'npu-sync',batch,variant='pooled')
        assert info['bridge']==summary['blocks'][i]['bridge']
        records.extend(record(c,r) for c,r in zip(calls,batch))
        ids.extend(c['id'] for c in calls)
    assert len(ids)==len(set(ids))==300 and ids==[r['sample_id'] for r in rows]
    assert sorted(Counter(r['speaker_id'] for r in rows).values())==[15]*20
    outputs['pooled'] = records
    cases = affected(rows)
    groups = {}
    for label, select in [
            ('all',lambda i: True),
            ('single',lambda i: len(records[i]['windows'])==1),
            ('double',lambda i: len(records[i]['windows'])==2),
            ('previously_capped_either_backend',lambda i: ids[i] in cases),
            ('remaining',lambda i: ids[i] not in cases)]:
        groups[label] = group(rows, outputs, [i for i in range(len(rows)) if select(i)])
    assert groups['single']['n']+groups['double']['n']==300
    assert groups['previously_capped_either_backend']['reference_chars']==112
    for name in outputs:
        source = summary['pooled'] if name=='pooled' else summary['historical_dry_only'][name]
        assert all(source[k]==v for k,v in groups['all'][name].items())
    return dict(run=run.name, summary_sha256=sha(run/'summary.json'), groups=groups)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    result = audit(run)
    output = run/'groups.json'
    if output.exists():
        assert read(output)==result
    else:
        durable(output,result)
    print(result)
