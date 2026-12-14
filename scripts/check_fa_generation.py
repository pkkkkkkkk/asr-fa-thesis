"""Exercise the FA pipe with a real subprocess that reuses enc_1 after restart."""
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

from project_config import ROOT
sys.path.insert(0, str(ROOT/'pipeline'))
import phase2_pipeline as pipeline


STUB = r'''#!/usr/bin/env python3
import json, sys
from pathlib import Path

active = False
print("Ready.", file=sys.stderr, flush=True)
for line in sys.stdin:
    cmd, *args = line.split()
    with Path(__file__).with_name("commands").open("a") as log:
        print(cmd, file=log)
    if cmd == "/quit":
        break
    if cmd == "/encode":
        active = True
        reply = {"success":True,"session":"enc_1"}
    elif cmd == "/drop":
        reply = {"success":active,"session":args[0]}
        active = False
    elif cmd == "/decode":
        assert args[0]=="enc_1"
        reply = {"success":active,"session":"wrong" if args[-1]=="wrong" else args[0]}
        active = False
    elif cmd == "/partial":
        sys.stdout.write('{"incomplete":')
        sys.stdout.flush()
        continue
    print(json.dumps(reply), flush=True)
'''


def check():
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/'stub'
        binary.write_text(STUB)
        binary.chmod(0o700)
        log = Path(tmp)/'commands'
        fa = pipeline.FAProcess()
        with patch.object(pipeline, 'FA_BIN', str(binary)):
            try:
                first = fa.encode('a.wav')['session']
                fa.proc.terminate()
                fa.proc.wait(timeout=5)
                second = fa.encode('b.wav')['session']
                assert first.sid == second.sid == 'enc_1' and first.generation != second.generation
                try:
                    fa.decode(first, 'old', 'zh')
                except RuntimeError as exc:
                    assert 'expired' in str(exc)
                else:
                    raise AssertionError('stale decode accepted')
                assert fa.drop(first) is None
                assert log.read_text().splitlines()==['/encode','/encode']
                assert fa.decode(second,'new','zh')['success']
                third = fa.encode('c.wav')['session']
                assert fa.drop(third)['success']
                fourth = fa.encode('d.wav')['session']
                try:
                    fa.decode(fourth,'bad echo','wrong')
                except RuntimeError as exc:
                    assert 'different session' in str(exc)
                else:
                    raise AssertionError('mismatched response accepted')
                assert fa.proc is None
                fifth = fa.encode('e.wav')['session']
                start = time.monotonic()
                with fa.lock:
                    try:
                        fa._exchange('/partial',timeout=.25)
                    except TimeoutError:
                        pass
                    else:
                        raise AssertionError('partial reply accepted')
                assert time.monotonic()-start < 3 and fa.proc is None
                sixth = fa.encode('f.wav')['session']
                assert fa.drop(fifth) is None
                assert fa.decode(sixth,'new','zh')['success']
            finally:
                fa.stop()
            assert fa.proc is None and log.read_text().splitlines()[-1]=='/quit'
    print('FA generation, stale decode/drop, echo mismatch, partial reply and recovery passed')


if __name__=='__main__':
    check()
