"""Single-slot HTTP measurement for pooled Gate E, with isolated KV cleanup."""
import copy
from pathlib import Path
import re
import time

from audit_aishell_final import KV_SHA
from build_pooled_kv import fixed_server
from check_midpoint_p5 import check_log
from project_config import ROOT, asr_command, runtime_env
from run_encoder_pairfusion import read
from run_encoder_real_profile import durable, model_processes, sha
from run_mtmd_async_prefetch import BUILD_DIR, SERVER_BIN, SERVER_PORT, check_port_free, http_transcribe
from run_placement_ab import ManagedProcess, MemoryGuard, wait_ready


def settings(cfg):
    cfg = copy.deepcopy(cfg)
    cfg['paths']['asr_binary'] = str(SERVER_BIN)
    cfg['network']['asr_port'] = SERVER_PORT
    assert cfg['runtime']['max_tokens'] == 256 and cfg['runtime']['cache_ram_mib'] == 0
    cmd = asr_command(cfg, slots=1, binary=SERVER_BIN, no_cache_prompt=True) + ['--no-kv-unified']
    lib = fixed_server().parent/'libllama.so.0'
    assert sha(lib) == KV_SHA
    return cfg, cmd, lib


def measure(d, cfg, daemon, rows, warm, mode):
    cfg, cmd, lib = settings(cfg)
    env = runtime_env(cfg, component='asr')
    env.pop('LLAMA_ASR_REPEAT_GUARD', None)
    env.update(GGML_BACKEND_DL_PATH=str(BUILD_DIR/'bin'), GGML_VK_VISIBLE_DEVICES='0',
               LD_PRELOAD=str(lib), MTMD_AUDIO_NPU_MANIFEST=str(daemon.manifest_path),
               MTMD_AUDIO_ASYNC_PREFETCH=str(int(mode == 'npu-async')))
    check_port_free(SERVER_PORT)
    calls = []
    with (d/(mode+'.log')).open('x') as log:
        t0 = time.monotonic()
        asr = ManagedProcess(cmd, env=env, log=log)
        try:
            with MemoryGuard(asr, None, {'bridge':daemon}, rss_limit_bytes=8*2**30, interval_s=0.25) as guard:
                wait_ready(f'http://127.0.0.1:{SERVER_PORT}', asr, guard)
                startup = time.monotonic()-t0
                maps = Path(f'/proc/{asr.proc.pid}/maps').read_text()
                assert str(lib.resolve()) in maps
                (d/(mode+'-maps.txt')).write_text(maps)
                http_transcribe(SERVER_PORT, ROOT/warm['wav'])
                guard.steady = True
                for i in range(2):
                    for row in rows[::(-1)**i]:
                        guard.check()
                        result, elapsed = http_transcribe(SERVER_PORT, ROOT/row['wav'])
                        calls.append(dict(id=row['id'], round=i, http_wall_ms=elapsed,
                                          transcript=result['text'], timings=result['timings']))
                        guard.check()
                    durable(d/(mode+'.json'), dict(command=cmd, calls=calls))
                    print(mode, len(calls), 'HTTP calls', flush=True)
                proc = dict(startup_s=startup, min_avail_bytes=guard.min_available, guard=guard.stats())
        finally:
            asr.stop()
    check_port_free(SERVER_PORT)
    assert not model_processes() and asr.proc.returncode == 0
    return proc


def audit_http(d, cfg, rows, warm, mode):
    _, cmd, lib = settings(cfg)
    report = read(d/(mode+'.json'))
    assert report['command'] == cmd and str(lib.resolve()) in (d/(mode+'-maps.txt')).read_text()
    expected = [(i,r) for i in range(2) for r in rows[::(-1)**i]]
    calls = report['calls']
    assert len(calls) == len(expected)
    frames = list(warm['frames'])
    for call,(i,row) in zip(calls,expected):
        assert (call['round'],call['id']) == (i,row['id'])
        t = call['timings']
        assert t['prompt_n'] == 15+13*sum(row['frames'])//100 and 0 < t['predicted_n'] <= 256
        assert t.get('cache_n',0) == 0 and 'asr_repeat_period' not in t
        frames.extend(row['frames'])
    path = d/(mode+'.log')
    info = check_log(path, mode.removeprefix('npu-'), frames)
    log = path.read_text(errors='replace')
    clears = re.findall(r'\[asr-kv\] cleared stream (\d+) through (\d+) rows', log)
    assert len(clears) == 120 and all(s == '0' and int(v)>0 for s,v in clears)
    assert re.search(r'llama_context: kv_unified\s*=\s*false\b', log)
    assert ('Flash Attention was auto, set to enabled' in log or
            re.search(r'llama_context: flash_attn\s*=\s*enabled\b', log))
    proc = read(d/(mode+'-proc.json'))
    assert proc['guard']['stop_reason'] is None
    evidence = dict(kv_sha256=KV_SHA, clears=len(clears), startup_s=proc['startup_s'],
                    hits_with_warmup=info['prefetch_hits'], windows_with_warmup=info['audio_windows'])
    return [dict(c, n_decoded=c['timings']['predicted_n'], **c['timings']) for c in calls], evidence
