#!/usr/bin/env python3
"""No-model M2 window/layout contract checks (run in configured export venv)."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'npu'))
from asr_encoder.model import split_windows,expected_shapes


def main():
    assert len(expected_shapes())==398
    cases=[]
    for length,shapes,tokens in [(100,[100],13),(101,[200],26),(799,[800],104),
                                 (800,[800],104),(801,[800,100],117)]:
        source=np.arange(128*length,dtype=np.float32).reshape(1,128,length)
        parts=split_windows(source)
        assert [w.shape[2] for w in parts]==shapes
        assert sum(w.shape[2]//100*13 for w in parts)==tokens
        reconstructed=np.concatenate([w[:,:,:min(800,length-i*800)] for i,w in enumerate(parts)],axis=2)
        assert np.array_equal(source,reconstructed)
        for i,w in enumerate(parts): assert not w[:,:,min(800,length-i*800):].any()
        cases.append({'frames':length,'padded_windows':shapes,'tokens':tokens})
    for shape in [(1,128,0),(2,128,100),(1,127,100),(1,128,1601)]:
        try: split_windows(np.zeros(shape,dtype=np.float32))
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    report={'status':'passed','uses_model':False,'cases':cases,
            'checks':['distinct bin/frame layout','zero padding','reconstruction/order','token counts','invalid shape rejection']}
    destination=ROOT/'results/encoder-export/no-model-check.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
