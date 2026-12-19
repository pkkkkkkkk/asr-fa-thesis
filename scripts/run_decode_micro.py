"""Synthetic fixed-width Vulkan control; run separately from all servers."""
from pathlib import Path
import os
import subprocess
import time
import argparse

from build_decode_probe import BUILD, ENGINE, OUT
from run_pipeline import check_idle
from run_placement_ab import available_bytes, rss_bytes
from project_config import load_config, runtime_env
from run_encoder_real_profile import durable, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', help='new directory name inside results/decode-probe, otherwise compile only')
    args = parser.parse_args()
    cfg = load_config()
    os.umask(0o077)
    binary = OUT/'decode-micro'
    src = Path(__file__).with_name('decode_micro.cpp')
    if not args.run:
        subprocess.run(['c++', '-std=c++17', '-O3', '-I'+str(ENGINE/'include'),
                        '-I'+str(ENGINE/'ggml/include'), src, '-L'+str(BUILD/'bin'),
                        '-lllama', '-lggml', '-lggml-base', '-o', binary], check=True)
        return
    if not __debug__:
        raise RuntimeError('assertions required')
    directory = OUT/args.run
    assert directory.resolve().parent == OUT.resolve()
    directory.mkdir(exist_ok=False)
    model = Path(cfg['paths']['asr_model'])
    durable(directory/'hashes.json', {p.name: sha(p) for p in
            (src, binary, model, BUILD/'bin/libllama.so', BUILD/'bin/libggml-vulkan.so')})
    for mode in ('regular', 'profile'):
        check_idle(cfg['network'])
        subprocess.run(['free','-g'], check=True)
        env = runtime_env(cfg, component='asr')
        for k in list(env):
            if k.startswith('GGML_VK_PERF_LOGGER'):
                del env[k]
        if mode == 'profile':
            env['GGML_VK_PERF_LOGGER'] = '1'
        with (directory/f'{mode}.log').open('x') as log, (directory/f'{mode}.txt').open('x') as times:
            proc = subprocess.Popen([binary, model], env=env, stdout=times, stderr=log)
            try:
                start = time.monotonic()
                history = []
                while proc.poll() is None:
                    history.append(rss_bytes({proc.pid})/2**20)
                    if (available_bytes() < 8*2**30 or history[-1] >= 8192
                            or time.monotonic()-start > 90
                            or (len(history)>8 and all(b > a+16 for a,b in zip(history[-6:],history[-5:])))):
                        raise RuntimeError('resource guard')
                    time.sleep(.5)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
            assert proc.returncode == 0, proc.returncode
            print(mode, 'peak RSS MiB', max(history))
        assert 'offloaded 29/29 layers to GPU' in (directory/f'{mode}.log').read_text()
        if mode == 'profile':
            assert 'Vulkan Timings:' in (directory/f'{mode}.log').read_text()


if __name__ == '__main__':
    main()
