#!/usr/bin/env python3
"""Real llama-fa through the pipeline client, using generated audio only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from project_config import ROOT, load_config, runtime_env
from run_placement_ab import available_bytes


def memory_check():
    if available_bytes() < 8 * 1024**3:
        raise RuntimeError("less than 8 GiB available")


def transcribe(config, path):
    """Offline ASR smoke test. Never launch or contact a llama-server."""
    memory_check()
    p = config['paths']
    binary = Path(p['asr_binary']).with_name('llama-mtmd-cli')
    command = [binary, '-m', p['asr_model'], '--mmproj', p['asr_mmproj'], '--audio', path,
               '-p', '<__media__>', '--no-warmup', '--temp', '0', '-t', '4', '-c', '2048',
               '-ngl', '99', '-n', '50']
    output = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env=runtime_env(config, component='asr'), timeout=90, check=True).stdout
    return next(line for line in reversed(output.splitlines()) if '<asr_text>' in line)


def speech_check(fa, pipeline, config, use_asr):
    folder = ROOT / 'results/fa-llama'
    reference = json.loads((folder / 'ref3.json').read_text())
    paths = [folder / f'synth{i}.wav' for i in range(3)]
    expected = ['1f56f8567a511973106d37b7710832a18ab700874f48dbccf38a5289f8e9de2b',
                '85ba90b8bb06e24ee87346a67c66557ed2b8f6c1709877edd542b1479525ad33',
                '8d17d5e400ea48e19fd4828a35992485784a5eb4cdb4b6c63d30c19b5604ed68']
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == expected
    assert [len(r) for r in reference] == [17, 9, 51]
    sessions = [fa.encode(path)['session'] for path in paths]
    matches = 0
    for i in (2, 1, 0):
        words = [w[0] for w in reference[i]]
        text = ' '.join(words)
        if use_asr and i < 2:
            text = pipeline.extract_transcript(transcribe(config, paths[i]))
        segmented = pipeline.llama_fa_text(text)
        assert segmented.split() == words
        result = fa.decode(sessions[i], segmented, ('zh', 'en', 'zh')[i])
        assert result['success'] and [w['word'] for w in result['words']] == words
        for w, (_, start, end) in zip(result['words'], reference[i]):
            matches += int(abs(w['start'] - start) < 1e-6) + int(abs(w['end'] - end) < 1e-6)
    print(json.dumps(dict(asr_cli_cases=2 if use_asr else 0, matched=matches, boundaries=154)))
    assert matches == 154


def protocol_check(fa):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'two windows.wav'
        with wave.open(str(path), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', ''))
            wav.writeframes(b'\0\0' * (9 * 16000))
        dropped = fa.encode(path)['session']
        assert fa.drop(dropped)['success']
        assert not fa.decode(dropped, 'test', 'en')['success']
        for bad in ('', 'a ' * 1400):
            session = fa.encode(path)['session']
            assert not fa.decode(session, bad, 'en')['success']
            assert not fa.drop(session)['success']
        # Each "a" adds three tokens, so a pair straddles rows
        # 127/128 at word 43. Read all batches before returning.
        enc = fa.encode(path)
        assert enc['n_audio_frames'] > 104
        result = fa.decode(enc['session'], 'a ' * 90, 'en')
        assert result['success'] and len(result['words']) == 90
        times = [w[key] for w in result['words'] for key in ('start', 'end')]
        assert times == sorted(times) and 0 <= times[0] <= times[-1] <= 9
        assert not fa.drop(enc['session'])['success']
        print(json.dumps(dict(frames=enc['n_audio_frames'], boundaries=len(times), protocol='passed')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech', action='store_true', help='check pinned SAPI fixtures against official FP32')
    parser.add_argument('--asr-cli', action='store_true', help='use offline ASR output for the speech check')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    os.environ['THESIS_CONFIG'] = str(ROOT / 'configs/llama-fa.json')
    sys.path.insert(0, str(ROOT / 'pipeline'))
    import phase2_pipeline as pipeline
    config = load_config()
    assert pipeline.llama_fa_text("你 好，world! It's 10.") == "你 好 world It's 10"
    memory_check()
    fa = pipeline.FAProcess()
    try:
        fa.start()
        proc = fa.proc
        protocol_check(fa)
        if args.speech or args.asr_cli:
            speech_check(fa, pipeline, config, args.asr_cli)
        assert fa.proc is proc and proc.poll() is None
    finally:
        fa.stop()
    assert proc.returncode == 0


if __name__ == '__main__':
    main()
