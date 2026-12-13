"""Isolated latency experiments on the four-layer fused Encoder, with resumable stages."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_c1 import guarded
from run_encoder_pairfusion import GIB, limits, read
from run_encoder_real_profile import LOCK, available, durable, model_processes, sha

BASE = ROOT / 'results/encoder-wider'
PLAN = ROOT / 'experiments/encoder-wider/plan.json'
FRONT = ROOT / 'results/encoder-frontopt/20261212T090940Z-ae19e5'
FUSED = ROOT / 'results/encoder-pairfusion/build-20261212T144307Z-f8a6bf'
PREVIOUS = ROOT / 'results/encoder-pairfusion/eval-20261212T193921Z-2f23b1'
FRAMES = (800, 400, 500, 700)
CELLS = ('r1-baseline', 'r1-candidate', 'r2-candidate', 'r2-baseline')


def direct_channels(model):
    """Feed each contiguous GELU channel block directly to the corresponding Conv."""
    from onnx import numpy_helper
    params = {v.name: numpy_helper.to_array(v) for v in model.graph.initializer}
    joins = {n.output[0]: list(n.input) for n in model.graph.node
             if n.op_type == 'Concat' and len(n.input) == 4}
    links = {}
    removed = set()
    for node in model.graph.node:
        if node.op_type != 'Slice' or node.input[0] not in joins:
            continue
        a, b, axis = [int(params[k].item()) for k in node.input[1:]]
        assert axis == 1 and a % 120 == 0 and b == a + 120
        links[node.output[0]] = joins[node.input[0]][a//120]
        removed.update((node.output[0],node.input[0]))
    assert len(links) == 8 and len(removed) == 10
    kept = [n for n in model.graph.node if n.output[0] not in removed]
    for node in kept:
        for i, name in enumerate(node.input):
            if name in links:
                assert i == 0 and node.op_type == 'Conv'
                node.input[i] = links[name]
            assert node.input[i] not in removed
    used = {name for node in kept for name in node.input}
    constants = [v for v in model.graph.initializer if v.name in used]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    del model.graph.initializer[:]
    model.graph.initializer.extend(constants)
    return model


def late_wide(original, width):
    """Keep Conv1 at 120 outputs and widen only Conv2/3."""
    from asr_encoder.frontend_probe import tile_convolutions
    narrow = tile_convolutions(original, out_tile=120, in_tile=120)
    wide = tile_convolutions(original, out_tile=width, in_tile=120)
    boundary = original.graph.node[next(i for i,n in enumerate(original.graph.node)
                                        if n.op_type == 'Conv')+5].output[0]
    def split(graph):
        return next(i+1 for i,n in enumerate(graph.node) if boundary in n.output)
    nodes = list(narrow.graph.node)[:split(narrow.graph)] + list(wide.graph.node)[split(wide.graph):]
    first = {i for n in nodes[:split(narrow.graph)] for i in n.input}
    used = {i for n in nodes for i in n.input}
    tensors = [v for v in narrow.graph.initializer if v.name in first]
    tensors += [v for v in wide.graph.initializer if v.name in used-first]
    del wide.graph.node[:]
    wide.graph.node.extend(nodes)
    del wide.graph.initializer[:]
    wide.graph.initializer.extend(tensors)
    return wide


def prepare_front(d):
    import onnx
    from run_encoder_frontopt import load, session, gate, save
    from wide_gemm_probe import make_model
    sys.path.insert(0, str(ROOT/'npu'))
    from asr_encoder.frontend_probe import tile_convolutions

    p = read(FRONT/'prepared.json')
    assert p['status'] == 'passed_cpu_semantic_gate' and p['in_tile'] == p['out_tile'] == 120
    assert sha(FRONT/'original/model.onnx') == p['original_model_sha256']
    assert sha(FRONT/'candidate/model.onnx') == p['graph_sha256']
    assert read(FRONT/'candidate/evidence.json')['all_npu']
    original = onnx.load(FRONT/'original/model.onnx')
    settings = read(d/'launch.json')
    width = settings['out_tile']
    tiled = late_wide(original, width) if settings.get('late') else tile_convolutions(original, out_tile=width, in_tile=120)
    model = make_model(tiled, 'tile1024x512')
    if width == 120:
        model = direct_channels(model)
    out = d/'candidate'
    out.mkdir()
    onnx.save_model(model, out/'model.onnx')
    onnx.checker.check_model(str(out/'model.onnx'), full_check=True)
    cpu = session(out/'model.onnx')
    private = d/'private'
    private.mkdir()
    assert len(p['blocks']) == 95
    for b in p['blocks']:
        x = load(b['input'])
        y = cpu.run(None, {'mel': x})[0]
        b['candidate_cpu_vs_m2_prefix'] = gate(y, load(b['expected']))
        b['candidate_cpu_vs_single'] = gate(y, load(b['single_cpu']))
        b['candidate_cpu'] = save(private/(b['key']+'.cpu.f32'), y)
        b.pop('old_saved_output', None)
    old = FRONT/'candidate'
    (d/'old').mkdir()
    portable = read(old/'portable/evidence.json')
    assert sha(portable['model']) == portable['model_sha256']
    assert sha(portable['archive']) == portable['archive_sha256']
    p.update(out_tile=width, source_frontend=str(old), source_frontend_graph_sha256=p['graph_sha256'],
             source_frontend_rai_sha256=sha(old/'compiled/compiled.rai'), old_portable=portable,
             graph_sha256=sha(out/'model.onnx'), operator_counts=dict(Counter(n.op_type for n in model.graph.node)),
             frozen_inputs=sha(FRONT/'prepared.json'))
    p.pop('conv_tiles', None)  # The previous partition map does not describe this graph.
    durable(d/'prepared.json', p)


def run_front(d, label):
    import run_encoder_frontopt as screen
    screen.SOURCE = FRONT/'candidate'
    screen.compute(d, label)


def screen_summary(d):
    p = read(d/'prepared.json')
    old_dir = Path(read(d/'launch.json')['control'])
    old, new = (read(f/'evidence.json') for f in (old_dir/'old', d/'candidate'))
    assert old['all_npu'] and new['all_npu']
    saved = read(FRONT/'candidate/evidence.json')
    blocks = p['blocks']
    equal = 0
    for b in blocks:
        key = b['key']
        a, c = old['cases'][key], new['cases'][key]
        assert a['input']['sha256'] == c['input']['sha256'] == b['input']['sha256']
        assert a['runs'][0]['sha256'] == saved['cases'][key]['runs'][0]['sha256']
        equal += a['runs'][0]['sha256'] == c['runs'][0]['sha256']
    real = [b for b in blocks if b['cohort']=='real']
    assert len(real) == 79 and len(set(b['group'] for b in real)) == 6
    times = [sum(r['elapsed_ns'] for b in real for r in e['cases'][b['key']]['runs'])/18e6
             for e in (old, new)]
    durable(d/'screen.json', dict(status='completed', out_tile=p['out_tile'], assignment=new['assignment'],
        matched_blocks=equal, blocks=len(blocks), old_mean_ms=times[0], new_mean_ms=times[1],
        ratio=times[1]/times[0], reused_control=d!=old_dir, scope='Local frontend session.run sums only'))


def child(d, action, control, cell):
    if action == 'prepare-front':
        prepare_front(d)
    elif action in ('old', 'candidate'):
        run_front(d, action)
    elif action == 'screen-summary':
        screen_summary(d)
    else:
        from measure_encoder_wider import dispatch
        dispatch(d, action, control, cell)


def controller(d, stage, control):
    limits(12)
    before = model_processes()
    result = dict(status='starting', stage=stage, completed=[], services_before=before)
    runtime = asset(load_config(), 'npu_runtime_root')
    cpu, npu = [runtime/name/'bin/python' for name in ('venv', 'ryzen-1.9.0-venv')]
    def run(action, device=False, cell=None):
        tag = cell or action
        target = d/'private'/cell if cell else control/tag
        target.mkdir(parents=True, exist_ok=False)
        result.update(status='running', phase=tag)
        durable(control/'result.json', result)
        cmd = [npu if device else cpu, '-B', control/'runner.py', 'child', d,
               '--control', control, '--action', action]
        if cell:
            cmd += ['--cell', cell]
        if device or action in ('pack','audit'):
            cmd = ['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_', ROOT/'npu/activate_npu.sh', *cmd]
        space = 12 if device else 6
        z = guarded(['prlimit','--as='+str(space*GIB),'--core=0', *cmd], target, {
            'memory_enforcement':'per-process AS, sampled descendant RSS, no cgroup cap',
            'host_reserve_gib':8, 'rss_stop_gib':8 if device else 4,
            'child_timeout_s':420 if device else 300 if action=='audit' else 240})
        if z['exit_code'] or z['remaining_processes']:
            raise RuntimeError(f'{tag} failed, exit {z["exit_code"]}')
        result['completed'].append(tag)
        durable(control/'result.json', result)

    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert not before and available()>=16*GIB
            assert read(d/'launch.json')['plan_sha256'] == sha(PLAN)
            if stage == 'screen':
                run('prepare-front')
                if Path(read(d/'launch.json')['control']) == d:
                    run('old', True)
                run('candidate', True)
                run('screen-summary')
            elif stage == 'pack':
                run('pack')
            elif stage in ('functional','measure'):
                run('validate')
                for name in (('functional',) if stage=='functional' else CELLS):
                    run('group', True, name)
            elif stage == 'audit':
                run('audit')
            result['status'] = 'completed'
    except BaseException as exc:
        traceback.print_exc()
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        result.update(services_unchanged=model_processes()==before)
        durable(control/'result.json', result)
    return int(result['status']!='completed' or not result['services_unchanged'])


def launch(a):
    assert available()>=16*GIB and not model_processes()
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
    if a.stage=='screen':
        assert a.directory is None
        assert a.width != 480 or a.late
        d = BASE/(('late' if a.late else '')+str(a.width)+'-'+tag)
        d.mkdir(parents=True)
        source = a.reuse.resolve() if a.reuse else d
        assert source.is_relative_to(BASE) and (source==d or (source/'old/evidence.json').is_file())
        shutil.copyfile(PLAN, d/'plan.json')
        if a.late:
            assert a.width in (240,480)
            shutil.copyfile(PLAN.with_name('late-plan.json' if a.width==240 else 'late480-plan.json'), d/'late-plan.json')
        durable(d/'launch.json', dict(out_tile=a.width, late=a.late, control=str(source), plan_sha256=sha(PLAN),
            baseline_graph=sha(FRONT/'candidate/model.onnx'), original_inputs=sha(FRONT/'prepared.json'),
            commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    else:
        d = a.directory.resolve()
        assert d.is_relative_to(BASE) and (d/'launch.json').exists()
    control=d/'controllers'/(a.stage+'-'+tag)
    control.mkdir(parents=True)
    shutil.copyfile(__file__,control/'runner.py')
    sources=['run_encoder_wider.py','run_encoder_frontopt.py','run_encoder_optcall.py','run_encoder_c1.py',
             'run_encoder_pairfusion.py','wide_gemm_probe.py','pack_encoder_optcall.py','encoder_optaudit_stats.py',
             'run_encoder_latency.py','run_encoder_real_profile.py','run_encoder_error_counterfactual.py']
    if a.stage!='screen':sources.append('measure_encoder_wider.py')
    if a.stage=='audit':
        sources.extend(['audit_encoder_wider.py','audit_encoder_pairfusion.py','audit_encoder_optaudit.py',
                        'audit_encoder_diagnostics.py'])
    for name in sources:
        shutil.copyfile(ROOT/'scripts'/name,control/name)
    durable(control/'launch.json',dict(stage=a.stage, code={k:sha(control/k) for k in sources},
        plan_sha256=sha(PLAN), startup_bytes=available(), timeout_s=2400))
    cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2',
         'timeout','--signal=TERM','2400s','python3','-B',control/'runner.py','controller',d,'--stage',a.stage,'--control',control]
    shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >'+shlex.quote(str(control/'controller.log'))+' 2>&1'
    subprocess.run(['tmux','-L','encoder-wider','-f','/dev/null','new-session','-d','-s','wider-'+tag,shell],check=True)
    print(d,control)


def main():
    if not __debug__:
        raise RuntimeError('Validation assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['launch','controller','child'])
    p.add_argument('directory',type=Path,nargs='?')
    p.add_argument('--stage',choices=['screen','pack','functional','measure','audit'],default='screen')
    p.add_argument('--width',type=int,choices=[120,240,480],default=240)
    p.add_argument('--late',action='store_true',help='Keep first Conv at 120 outputs')
    p.add_argument('--control',type=Path)
    p.add_argument('--reuse',type=Path)
    p.add_argument('--action')
    p.add_argument('--cell')
    a=p.parse_args()
    os.umask(0o077)
    def interrupt(sig,frame):raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,interrupt)
    if a.mode=='launch':launch(a)
    elif a.mode=='controller':return controller(a.directory,a.stage,a.control)
    else:child(a.directory,a.action,a.control,a.cell)


if __name__=='__main__':sys.exit(main())
