#!/usr/bin/env python3
"""No-model checks for profiling limits, input rejection and result metrics."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from project_config import ROOT
from run_encoder_gpu_profile import BINARY,cpu_python,result_exit_code
from analyze_encoder_gpu_profile import difference,summary


def main():
    checks=[]
    values=difference(np.array([1.,3.]),np.array([1.,1.]))
    assert values['max_abs']==2 and values['mean_abs']==1 and abs(values['relative_l2']-np.sqrt(2))<1e-12
    stats=summary([1.,2.,9.]); assert stats['n']==3 and stats['mean_ms']==4 and stats['median_ms']==2
    checks.append('independent metric values and unequal mean/median fixture')
    failed={'analysis':{'numerical_acceptance':False}}
    assert result_exit_code('measure',failed)==2
    assert result_exit_code('analyze',failed)==0
    checks.append('measurement numeric failure returns nonzero; evidence-only analysis stays separate')
    with tempfile.TemporaryDirectory(prefix='asr-gpu-no-model-') as temporary:
        directory=Path(temporary)
        config=directory/'config.json'
        config.write_text(json.dumps({'paths':{'npu_export_python':'relative-venv/bin/python'}}))
        assert cpu_python({'_file':str(config)})==ROOT/'relative-venv/bin/python'
        checks.append('relative venv entrypoint stays project-relative without following symlinks')
        dry=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/run_encoder_gpu_profile.py'),'measure','--dry-run'],
                           cwd=directory,capture_output=True,text=True,check=True)
        plan=json.loads(dry.stdout)
        assert plan['memory_gib']==4 and plan['cpu_quota']=='200%' and plan['runtime_max_s']==600
        assert plan['synthetic_only'] and not plan['starts_server'] and not plan['npu_execution']
        assert plan['whole_encoder_npu_route']=='closed'
        checks.append('out-of-project dry run retains budgets and closed NPU route')
        request=directory/'invalid.json'
        request.write_text(json.dumps({'output':str(directory/'invalid-output'),'frames':0,'threads':8,'repeats':2,'warmups':1}))
        completed=subprocess.run([str(BINARY),str(request)],capture_output=True,text=True)
        assert completed.returncode!=0
        report=json.loads((directory/'invalid-output/native.json').read_text())
        assert report['status']=='failed' and 'Invalid limits/shape' in report['error']
        assert 'CLIP using' not in completed.stderr
        checks.append('invalid shape rejected before model/backend initialization')
    print(json.dumps({'status':'passed','checks':checks,'model_execution':False},indent=2))


if __name__=='__main__':main()
