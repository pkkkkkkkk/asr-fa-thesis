#!/usr/bin/env python3
"""Strict compatibility proof for the single known CRLF-to-LF plan normalization."""
import argparse
import hashlib
import json
from pathlib import Path
from project_config import ROOT

ORIGINAL_SHA256='f333cd3741c8e5d91734674cdf8170b61800a59154fab5f0ba893b39496485be'
PUBLIC_LF_SHA256='d1afa38ca87d7e24c7eb96ecca00017a4c48c0f2d93dcb8777b64eff44ed402c'
PUBLIC=ROOT/'experiments/encoder-optcall/plan.json'
SNAPSHOT=ROOT/'results/encoder-optcall/20261212T091614Z-66510e/controllers/prepare-20261212T091614Z-20b579/sources/experiments/encoder-optcall/plan.json'
FROZEN=ROOT/'results/encoder-optcall/plan-freeze'/('plan.original-'+ORIGINAL_SHA256+'.json')

def digest(b):return hashlib.sha256(b).hexdigest()
def original_bytes():
    raw=SNAPSHOT.read_bytes();assert digest(raw)==ORIGINAL_SHA256 and raw.count(b'\r\n')==1
    lf=raw.replace(b'\r\n',b'\n');assert b'\r' not in lf and digest(lf)==PUBLIC_LF_SHA256 and json.loads(raw)==json.loads(lf)
    return raw,lf

def historical_normalization_proof():
    raw,lf=original_bytes();current=PUBLIC.read_bytes()
    if current==raw:
        mode='original_frozen_bytes'
    else:
        assert current==lf and digest(current)==PUBLIC_LF_SHA256
        protected=FROZEN.read_bytes();assert protected==raw and digest(protected)==ORIGINAL_SHA256
        mode='strict_known_original_bytes_to_LF_equivalence'
    return {'status':'passed_known_plan_normalization_proof','mode':mode,
        'original_frozen_sha256':ORIGINAL_SHA256,'public_LF_sha256':PUBLIC_LF_SHA256,
        'JSON_semantically_equal':True,'only_CRLF_to_LF':True,'changed_CRLF_sequences':1,
        'protected_original':str(FROZEN.relative_to(ROOT))}

def verify_frozen_public_plan(expected):
    current=PUBLIC.read_bytes();actual=digest(current)
    if expected==actual:
        return {'status':'passed_frozen_plan_digest','mode':'direct_digest_match','public_sha256':actual}
    assert expected==ORIGINAL_SHA256 and actual==PUBLIC_LF_SHA256,'Frozen public plan digest changed'
    return historical_normalization_proof()

def normalize():
    raw,lf=original_bytes();assert PUBLIC.read_bytes()==raw,'Normalize only the known original once'
    FROZEN.parent.mkdir(parents=True,exist_ok=True)
    if FROZEN.exists():assert FROZEN.read_bytes()==raw
    else:
        with FROZEN.open('xb') as f:f.write(raw)
    PUBLIC.write_bytes(lf)
    proof=historical_normalization_proof()
    proof['source_snapshot']=str(SNAPSHOT.relative_to(ROOT));proof['historical_manifests_rewritten']=False
    path=FROZEN.parent/'normalization-proof.json';assert not path.exists();path.write_text(json.dumps(proof,indent=2)+'\n')
    return proof

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('normalize','proof'));a=p.parse_args()
    print(json.dumps(normalize() if a.action=='normalize' else historical_normalization_proof()))
