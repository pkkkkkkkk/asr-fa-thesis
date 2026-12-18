"""Compare actual DRY and early-stop runs, without exporting utterance text."""
import argparse
from pathlib import Path
import re

from audit_aishell_pipeline import audit_block, intervals, norm, read, record, samples, summarize
from compare_aishell_guard import observations
from project_config import ROOT
from run_aishell_guard_full import read_blocks
from run_encoder_real_profile import durable

BASE = ROOT / 'results/aishell-pipeline'
REPEAT = re.compile(r'(.{1,16}?)\1{4,}', re.S)


def edit_count(a, b):
    """Independent bit-vector check of the scalar Levenshtein result."""
    masks = {}
    for i, char in enumerate(a):
        masks[char] = masks.get(char, 0) | (1 << i)
    pv, mv, total, top = ~0, 0, len(a), 1 << (len(a)-1)
    for char in b:
        eq = masks.get(char, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph, mh = mv | ~(xh | pv), pv & xh
        total += bool(ph & top) - bool(mh & top)
        ph = (ph << 1) | 1
        mh <<= 1
        pv, mv = mh | ~(xv | ph), ph & xv
    return total


def repeat_stats(text):
    matches = list(REPEAT.finditer(text))
    return (bool(matches), any(len(m[0])-len(m[1]) >= 16 for m in matches))


def compare(keys, guard, dry):
    pairs = [(guard[k], dry[k]) for k in keys]
    output = dict(n=len(pairs), normalized_equal=sum(a['hyp']==b['hyp'] for a,b in pairs),
                  raw_equal=sum(a['text']==b['text'] for a,b in pairs),
                  fewer_edits=sum(a['errors']>b['errors'] for a,b in pairs),
                  more_edits=sum(a['errors']<b['errors'] for a,b in pairs))
    for label, group in [('early_stop',[a for a,b in pairs]), ('dry',[b for a,b in pairs])]:
        stats = summarize(group)
        repeats = [repeat_stats(r['text']) for r in group]
        output[label] = {k:v for k,v in stats.items() if k!='times'}
        output[label].update(wall_ms=stats['times']['wall_ms'], predicted_n=stats['times']['predicted_n'],
                             five_copies=sum(x for x,y in repeats),
                             long_repeats=sum(y for x,y in repeats))
    return output


def main():
    if not __debug__:
        raise RuntimeError('requires assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    assert root.is_relative_to(ROOT/'results')
    previous = BASE/'guard-full01'
    rows = samples()
    refs = {x['sample_id']:norm(x['reference_text']) for x in rows}
    g, d = (read(p/'setup.json') for p in (previous,root))
    assert g['repeat_guard'] and not g.get('asr_dry') and d['asr_dry'] and not d['repeat_guard']
    assert g['config']==d['config'] and g['seed']==d['seed']
    assert g['block_size']==d['block_size']==13 and g['pause_s']==d['pause_s']==1
    for path, digest in g['sha256'].items():
        if not Path(path).is_relative_to(ROOT/'scripts'):
            assert d['sha256'][path]==digest
    guard,_ = read_blocks(previous,rows)
    dry,_ = read_blocks(root,rows)
    old = observations(BASE/'ab01',rows,partial=True)
    for name,mode,batch in [('gpu-missing','gpu',rows[150:])]+[
            (f'npu-missing-{i}','npu-sync',rows[261+i:274+i]) for i in (0,13,26)]:
        calls,_ = audit_block(BASE/'completion02'/name,mode,batch)
        old.update({(mode,r['sample_id']):record(c,r) for c,r in zip(calls,batch)})
    assert old.keys()==dry.keys()==guard.keys() and len(dry)==600
    assert all(edit_count(refs[k[1]],x['hyp'])==x['errors'] for k,x in dry.items())
    capped = {k for k,x in old.items() if x['times']['predicted_n']>=256}
    ids = {k[1] for k in capped}
    assert len(capped)==8 and len(ids)==5
    assert all(x['valid'] and not x['repeat_stop'] for x in dry.values())
    result = dict(dry_run=root.name, early_stop_run=previous.name, paired_items=600)
    for mode in ('gpu','npu-sync'):
        keys = [k for k in dry if k[0]==mode]
        result[mode] = dict(
            all=compare(keys,guard,dry),
            previous_caps=compare([k for k in keys if k in capped],guard,dry),
            previous_uncapped=compare([k for k in keys if k not in capped],guard,dry),
            affected_five=compare([k for k in keys if k[1] in ids],guard,dry),
            other_295=compare([k for k in keys if k[1] not in ids],guard,dry),
            paired_speaker_intervals=intervals([(guard[k],dry[k]) for k in keys]))
        print(mode, result[mode]['all']['dry']['cer_pct'], result[mode]['all']['dry']['capped'],
              result[mode]['all']['dry']['five_copies'],result[mode]['all']['dry']['long_repeats'])
    durable(root/'vs-guard.json',result)


if __name__ == '__main__':
    main()
