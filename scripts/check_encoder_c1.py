#!/usr/bin/env python3
"""Exercise the detached supervisor's failure and descendant cleanup paths.

Run inside a C1 audit worker (same two-CPU and address-space restrictions).
No model, audio, SDK session or NPU execution is created.
"""
import json
from pathlib import Path
import sys

from run_encoder_c1 import guarded


def check(directory):
    policy = {'memory_enforcement':'fixture inherits C1 worker limits',
              'host_reserve_gib':4,'rss_stop_gib':4,'child_timeout_s':5}
    failed = directory/'nonzero'; failed.mkdir()
    result = guarded([sys.executable,'-c','raise SystemExit(7)'],failed,policy)
    assert result['exit_code'] == 7 and not result['remaining_processes']
    timed = directory/'timeout'; timed.mkdir()
    timeout_policy = dict(policy,child_timeout_s=0.75)
    code = 'import subprocess,sys,time; subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"],start_new_session=True); time.sleep(30)'
    try:
        guarded([sys.executable,'-c',code],timed,timeout_policy)
    except TimeoutError:
        pass
    else:
        raise AssertionError('Expected supervisor deadline')
    saved = json.loads((timed/'resources.json').read_text())
    assert saved['exit_code'] == -15 and not saved['remaining_processes']
    assert saved['status'] == 'stopped' and 'TimeoutError' in saved['stop_reason']
    trace = [json.loads(s) for s in (timed/'resources.jsonl').read_text().splitlines()]
    assert max(len(r['processes']) for r in trace) >= 2, 'Grandchild was not observed'
    return {'status':'passed','model_inference':False,
        'checks':['nonzero exit code retained','deadline sends TERM to own process group',
                  'grandchild in its own process group observed and cleaned','stopped resources durably retained']}


if __name__ == '__main__':
    print(json.dumps(check(Path(sys.argv[1]))))
