"""Small ASR cold/steady comparison. Run only on an idle host. Never start FA or production."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import time

from audit_aishell_pipeline import norm, distance
from audit_mtmd_async_prefetch import verify_bridge_dir
from check_midpoint_p5 import audio, check_log
from midpoint_npu_bridge import POOLED_XRT, POOLED_SHA
from phase2_pipeline import extract_transcript
from project_config import ROOT, asset, load_config, runtime_env
from run_aishell_pipeline import DATA, samples, shapes, MANIFEST
from run_encoder_pairfusion import read
from run_encoder_real_profile import available, model_processes, sha, durable, LOCK as WINDOW_LOCK
from run_mtmd_async_prefetch import BridgeDaemon, LOCK, http_transcribe, check_port_free, BUILD_DIR
from run_pipeline import plan_for
from run_placement_ab import MemoryGuard, ManagedProcess, wait_ready

PORT = 8096
BASE = ROOT/'results/pooled-integration'


def start_trial(cfg, d, daemon, paths, *, flags=(), controls=None, real=False, scores=None, both=False):
    d.mkdir()
    use_guard = real or both
    cfg['runtime']['max_tokens'] = 256 if use_guard else 8
    plan = plan_for(cfg,1,'npu-sync',use_guard,use_guard)
    cmd = plan['asr_command']
    if '--warmup' in flags:
        cmd.remove('--no-warmup')
    cmd.extend(flags)
    env = runtime_env(cfg, component='asr')
    for key in ('MTMD_AUDIO_ASYNC_PREFETCH','LLAMA_ASR_REPEAT_GUARD','MTMD_AUDIO_NPU_TIMEOUT_MS'):
        env.pop(key,None)
    env.update(MTMD_AUDIO_NPU_MANIFEST=str(daemon.manifest_path),
               GGML_BACKEND_DL_PATH=str(BUILD_DIR/'bin'),GGML_VK_VISIBLE_DEVICES='0')
    if use_guard:
        env['LLAMA_ASR_REPEAT_GUARD'] = '1'
    if scores:
        assert not real
        env.update(LD_PRELOAD=str(scores), P5_SYNTHETIC_SCORES=str(d/'scores.txt'))
    env.update(controls or {})
    subprocess.run(['free','-g'],check=True)
    check_port_free(PORT)
    assert available() >= 8*2**30 and not model_processes()
    rows, expected = [], []
    workers = read(daemon.manifest_path)['workers']
    with (d/'asr.log').open('x') as log:
        asr = ManagedProcess(cmd,env=env,log=log)
        try:
            with MemoryGuard(asr,None,{'bridge':daemon},rss_limit_bytes=8*2**30,interval_s=0.25) as guard:
                wait_ready(plan['asr_url'],asr,guard)
                guard.steady = True
                for path in paths:
                    guard.check()
                    response,_ = http_transcribe(PORT,path)
                    timing = response['timings']
                    seq = shapes(path)
                    assert timing['prompt_n']==15+13*sum(seq)//100 and timing['predicted_n']>0
                    assert timing.get('cache_n',0)==0
                    assert ('asr_repeat_period' in timing)==use_guard
                    expected.extend(seq)
                    # Snapshot the last output of each used shape between serial calls.
                    stamps = []
                    for f in seq:
                        w = workers[str(f)]
                        buf = (Path('/dev/shm')/w['shm_v2']).read_bytes()
                        stamps.append(hashlib.sha256(buf[:w['out_offset']+w['out_bytes']]).hexdigest())
                    rows.append(dict(raw=response['text'], text=extract_transcript(response['text']),
                                     tokens=timing['predicted_n'], frames=seq, signals=stamps))
                    durable(d/'private.json',rows)
                    assert daemon.proc.poll() is None
                    guard.check()
                resources = guard.stats()
        finally:
            asr.stop()
    check_port_free(PORT)
    assert asr.proc.returncode==0 and not model_processes()
    check_log(d/'asr.log','sync',expected)
    if asset(cfg,'asr_binary').parent != BUILD_DIR/'bin':
        assert (d/'asr.log').read_text(errors='replace').count('[asr-kv] cleared stream 0')==len(paths)-1
    durable(d/'resources.json',resources)
    return rows, expected


def signals(rows):
    assert all(x['signals']==rows[0]['signals'] for x in rows)
    return dict(raw_equal=len({x['raw'] for x in rows})==1,
                text_equal=len({x['text'] for x in rows})==1,
                normalized_equal=len({norm(x['text']) for x in rows})==1,
                tokens=[x['tokens'] for x in rows],
                warm_equal=rows[1:2]==rows[2:], encoder_equal=True)


def synthetic(cfg,d,daemon,counts,*,fixed=False):
    wave = d/'input.wav'
    audio(wave,100)
    assert sha(wave)==read(ROOT/'experiments/pooled-integration/p5.json')['observations'][0]['wav_sha256']
    lib=d/'scores.so'
    src=ROOT/'engines/llama.cpp'
    subprocess.run(['c++','-shared','-fPIC','-std=c++17','-O2','-I',src/'include','-I',src/'ggml/include',
                    ROOT/'scripts/p5_scores.cpp','-ldl','-o',lib],check=True)
    reports={}
    trials=[('trace',dict(scores=lib))] if fixed else [
            ('trace',dict(scores=lib)),
            ('guard_dry',dict(both=True)),
            ('warmup',dict(flags=['--warmup'])),
            ('no_flash',dict(flags=['--flash-attn','off'])),
            ('no_reuse',dict(controls={'LLAMA_GRAPH_REUSE_DISABLE':'1'}))]
    for name,options in trials:
        rows,frames=start_trial(cfg,d/name,daemon,[wave]*3,**options)
        counts.update(frames)
        reports[name]=signals(rows)
        if name=='trace':
            known=read(ROOT/'experiments/pooled-integration/p5.json')['probe']['text_sha']
            reports[name]['original_match']=[hashlib.sha256(x['raw'].encode()).hexdigest()==s
                                              for x,s in zip(rows,known)]
        print(name,reports[name],flush=True)
        durable(d/'synthetic.json',reports)
    return reports


def isolate(cfg,d,daemon,counts):
    wave = d/'input.wav'
    audio(wave,100)
    lib=d/'scores.so'
    src=ROOT/'engines/llama.cpp'
    subprocess.run(['c++','-shared','-fPIC','-std=c++17','-O2','-I',src/'include','-I',src/'ggml/include',
                    ROOT/'scripts/p5_scores.cpp','-ldl','-o',lib],check=True)
    reports = {}
    for name,opts in [('zero_kv',dict(controls={'P5_ZERO_SINGLE_SLOT_KV':'1'})),
                      ('flash_off_trace',dict(flags=['--flash-attn','off'])),
                      ('vk_f32',dict(controls={'GGML_VK_DISABLE_F16':'1'}))]:
        rows,frames=start_trial(cfg,d/name,daemon,[wave]*3,scores=lib,**opts)
        counts.update(frames)
        reports[name]=signals(rows)
        if name=='zero_kv':
            reports[name]['clears']=(d/name/'asr.log').read_text(errors='replace').count('[p5] cleared single-slot KV data')
        print(name,reports[name],flush=True)
        durable(d/'synthetic.json',reports)
    return reports


def real_trials(cfg,d,daemon,counts):
    selected = {}
    for r in samples():
        selected.setdefault(r['speaker_id'],r)
    assert len(selected)==20
    stats=[]
    for i,r in enumerate(selected.values()):
        path = DATA/r['audio_filepath']
        rows,frames=start_trial(cfg,d/f'speech-{i:02d}',daemon,[path]*3,real=True)
        counts.update(frames)
        ref=norm(r['reference_text'])
        stats.append(dict(**signals(rows),chars=len(ref),windows=len(rows[0]['frames']),
                          edits=[distance(norm(x['text']),ref) for x in rows]))
        durable(d/'speech.json',stats)
        print('speech',i+1,stats[-1]['normalized_equal'],stats[-1]['edits'],flush=True)
        time.sleep(1)
    chars=sum(x['chars'] for x in stats)
    errors=[sum(x['edits'][i] for x in stats) for i in range(3)]
    return dict(n=len(stats),chars=chars,errors=errors,cer=[round(100*e/chars,4) for e in errors],
                single=sum(x['windows']==1 for x in stats),
                **{k:sum(x[k] for x in stats) for k in
                   ('raw_equal','text_equal','normalized_equal','warm_equal','encoder_equal')})


def stop(*_):
    raise SystemExit(143)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',required=True,action='store_true')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--isolate',action='store_true')
    modes.add_argument('--fixed',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM,stop)
    if not __debug__ or os.getenv('THESIS_CONFIG'):
        raise RuntimeError('Use standard config with assertions enabled')
    cfg=load_config()
    cfg['network']['asr_port']=PORT
    if args.fixed:
        from build_pooled_kv import fixed_server
        cfg['paths']['asr_binary']=str(fixed_server())
    assert sha(asset(cfg,'asr_binary'))==read(ROOT/'experiments/pooled-integration/packages.json')['binaries']['server_bin']
    with ExitStack() as stack:
        for lock in (LOCK,WINDOW_LOCK):
            fcntl.flock(stack.enter_context(lock.open('a')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(['free','-g'],check=True)
        assert available()>=16*2**30 and not model_processes()
        d=BASE/datetime.now(timezone.utc).strftime('cold-%Y%m%dT%H%M%SZ')
        d.mkdir()
        print(d,flush=True)
        daemon=BridgeDaemon(asset(cfg,'npu_runtime_root'),d/'bridge',warmup=1,variant='pooled')
        counts=Counter()
        with daemon:
            if args.isolate:
                synth=isolate(cfg,d,daemon,counts)
                speech=None
            else:
                synth=synthetic(cfg,d,daemon,counts,fixed=args.fixed)
                if args.fixed:
                    assert synth['trace']['raw_equal']
                    scores=(d/'trace/scores.txt').read_text().splitlines()
                    assert len(scores)==18 and scores[:6]==scores[6:12]==scores[12:]
                speech=real_trials(cfg,d,daemon,counts)
        bridge=verify_bridge_dir(d/'bridge',variant='pooled')
        assert bridge['xrt_cmds_by_shape']=={k:(counts[int(k)]+1)*v for k,v in POOLED_XRT.items()}
        durable(d/'summary.json',dict(run=d.name,w5_sha256=POOLED_SHA,manifest=MANIFEST,
                                      fixed=args.fixed,library=sha(asset(cfg,'asr_binary').parent/'libllama.so.0'),
                                      synthetic=synth,speech=speech,bridge=bridge))
        print(speech,flush=True)


if __name__=='__main__':
    main()
