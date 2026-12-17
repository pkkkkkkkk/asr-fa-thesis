"""Compile the actual suffix detector and replay text locally, without inference."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DRIVER = r'''
#include "asr-repeat.h"
#include <iostream>
int main() {
    std::string text;
    while (std::getline(std::cin, text, '\0')) {
        const int period = asr_stop_repetition(text);
        std::cout << period << " " << text.size() << "\n";
    }
}
'''


def replay(binary, strings):
    # Submit all complete character prefixes. A real model can add multiple
    # characters per token, so replay cannot predict its exact stopping token.
    prefixes = [s[:i] for s in strings for i in range(1, len(s)+1)]
    if any('\0' in s for s in strings):
        raise ValueError('embedded NUL in text')
    data = ''.join(p+'\0' for p in prefixes).encode()
    out = subprocess.run([binary], input=data, stdout=subprocess.PIPE, check=True)
    lines = out.stdout.splitlines()
    assert len(lines) == len(prefixes)
    results = []
    pos = 0
    for text in strings:
        result = (0, text)
        for index, line in enumerate(lines[pos:pos+len(text)], 1):
            period, size = map(int, line.split())
            if period:
                result = period, text[:index].encode()[:size].decode()
                break
        results.append(result)
        pos += len(text)
    return results


def inspect_saved(binary, run):
    files = sorted(run.glob('*-*/requests.jsonl'))
    if not files:
        raise FileNotFoundError('no saved pipeline blocks')
    for path in files:
        rows = []
        lines = path.read_bytes().splitlines()
        for i, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if i != len(lines)-1 or line.endswith(b'}'):
                    raise
                print(f'Ignored incomplete last record in {path.parent.name}')
        responses = [row['response'] for row in rows if row['id'] is not None]
        if any('asr_repeat_period' in r['asr_profile'] for r in responses):
            raise ValueError('replay requires original unguarded outputs')
        caps = [r['asr_profile']['predicted_n'] >= 256 for r in responses]
        results = replay(binary, [r['text'] for r in responses])
        print(json.dumps(dict(block=path.parent.name, observed=len(responses), capped=sum(caps),
                              capped_detected=sum(bool(p) and c for (p, _), c in zip(results, caps)),
                              uncapped_detected=sum(bool(p) and not c for (p, _), c in zip(results, caps)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'results/datasets/aishell1-test-300/manifest.jsonl')
    parser.add_argument('--compiler', default='g++')
    parser.add_argument('--run', type=Path, help='Also replay saved unguarded requests, including partial runs')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('requires assertions')
    cases = []
    prefix = 'language Chinese<asr_text>今天发布消息，'
    for pattern in ('啊', '我们', '天气好', '今天下午', 'abc123', '天气☀️', '👋你好', '一二三四五六七八九十甲乙丙丁戊己'):
        cases.append((prefix + pattern * 25, len(pattern), prefix + pattern))
    for text in ('看看看看', '请注意，请注意，请注意。', '一二三四一二三四，接着向前走。',
                 '非常'*8, '零'*16, '你好世界'*4, 'ABCD'*4+'X'+'ABCD'*4, 'abc abc abc', ''):
        cases.append((text, 0, text))
    rows = [json.loads(line) for line in args.manifest.read_text(encoding='utf-8').splitlines()]
    assert len(rows) == 300 and len({x['sample_id'] for x in rows}) == 300
    refs = [row[key] for row in rows for key in ('reference_text', 'reference_text_compact')]
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/'driver.cpp'
        binary = Path(tmp)/'guard.exe'
        src.write_text(DRIVER, encoding='utf-8')
        subprocess.run([args.compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', str(ROOT/'engines/llama.cpp/tools/server'), str(src), '-o', str(binary)],
                       check=True)
        assert replay(binary, [x[0] for x in cases]) == [(p,t) for _,p,t in cases]
        hits = sum(bool(p) for p,t in replay(binary, refs))
        injected = [s+'，'+s[-2:]*20 for s in refs[1::2]]
        caught = sum(bool(p) for p,t in replay(binary, injected))
        assert caught == len(injected)
        print(json.dumps(dict(synthetic_cases=len(cases), injected_detected=caught, references=len(rows),
                              reference_forms=len(refs), reference_triggers=hits)))
        assert hits == 0
        if args.run:
            inspect_saved(binary, args.run)


if __name__ == '__main__':
    main()
