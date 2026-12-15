#!/usr/bin/env python3
"""No-model migration check: entrypoints, config paths, HTTP wiring and cleanup."""
import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from project_config import ROOT, load_config


def run(*args):
    return subprocess.check_output([sys.executable, '-B', *map(str, args)], cwd='/tmp', text=True)


def http_check():
    state = {'fail': False}
    class ASRStub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(500 if state['fail'] else 200)
            self.end_headers()
            self.wfile.write(json.dumps({'text': 'language Chinese<asr_text>测试</asr_text>',
                                         'timings': {'audio_encode_ms': 1}}).encode())
    asr = ThreadingHTTPServer(('127.0.0.1', 0), ASRStub)
    threading.Thread(target=asr.serve_forever, daemon=True).start()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        pipe_port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix='thesis-migration-check-') as directory:
        temp = Path(directory)
        events = temp / 'events.jsonl'
        stub = temp / 'fake-fa'
        stub.write_text('''#!/usr/bin/env python3
import json, sys
from pathlib import Path
events = Path(__file__).with_name('events.jsonl')
def event(value):
    with events.open('a') as f: f.write(json.dumps(value) + '\\n')
event({'argv': sys.argv[1:]})
print('Ready.', file=sys.stderr, flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    command = parts[0]
    event({'command': command})
    if command == '/quit': break
    if command == '/encode':
        payload = {'success': True, 'session': 'stub', 't_mel_ms': 0, 't_encode_ms': 1}
    elif command == '/decode':
        assert Path(parts[2][1:]).read_text() == '测 试'
        payload = {'success': True, 'session': parts[1], 'words': [{'word': '测', 'start': 0, 'end': 0.08}], 't_decode_ms': 1}
    else: payload = {'success': True}
    print(json.dumps(payload), flush=True)
''', encoding='utf-8')
        stub.chmod(0o755)
        dummy = temp / 'synthetic-asset'
        dummy.write_bytes(b'not a model; test stub only')
        config = load_config()
        config.pop('_file')
        config['paths']['asr_binary'] = str(stub)
        config['paths']['fa_binary'] = str(stub)
        fa_asset = 'fa_mmproj' if config['runtime'].get('fa_backend') == 'llama' else 'fa_filters'
        for key in ('asr_model', 'asr_mmproj', 'fa_model', fa_asset):
            config['paths'][key] = str(dummy)
        for key in ('npu_runtime_root', 'npu_reference_model_dir', 'npu_seed_dir'):
            config['paths'][key] = directory
        config['network'].update(host='127.0.0.1', asr_port=asr.server_port, pipeline_port=pipe_port)
        cfg = temp / 'config.json'
        cfg.write_text(json.dumps(config))
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        process = subprocess.Popen([sys.executable, '-B', str(ROOT / 'pipeline/phase2_pipeline.py'),
                                    '--config', str(cfg)], cwd='/tmp', env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            url = f'http://127.0.0.1:{pipe_port}'
            deadline = time.monotonic() + 15
            while True:
                if process.poll() is not None:
                    raise RuntimeError('Pipeline stub check exited before readiness')
                try:
                    with urllib.request.urlopen(url + '/health', timeout=1) as response:
                        health = json.load(response)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Pipeline stub check readiness timeout')
                    time.sleep(0.05)
            assert health['fa_ready'] and health['asr_url'] == f'http://127.0.0.1:{asr.server_port}'
            wav = io.BytesIO()
            with wave.open(wav, 'wb') as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(16000)
                writer.writeframes(b'\0\0' * 160)
            body = (b'--check\r\nContent-Disposition: form-data; name="audio"; filename="synthetic.wav"\r\n'
                    b'Content-Type: audio/wav\r\n\r\n' + wav.getvalue() + b'\r\n--check--\r\n')
            req = urllib.request.Request(url + '/pipeline', data=body,
                                         headers={'Content-Type': 'multipart/form-data; boundary=check'})
            with urllib.request.urlopen(req, timeout=5) as response:
                payload = json.load(response)
            assert payload['success'] and payload['text'] == '测试' and payload['words'][0]['word'] == '测'
            state['fail'] = True
            try:
                urllib.request.urlopen(req, timeout=5)
                raise AssertionError('Expected stub ASR failure')
            except urllib.error.HTTPError as exc:
                assert exc.code == 500
                exc.close()
            # The HTTP error response can arrive before the handler's finally block runs.
            deadline = time.monotonic() + 5
            while True:
                lines = [json.loads(line) for line in events.read_text().splitlines(keepends=True)
                         if line.endswith('\n')]
                if any(line.get('command') == '/drop' for line in lines):
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError('FA session not dropped after ASR failure')
                time.sleep(0.02)
            argv = lines[0]['argv']
            assert argv[argv.index('-m') + 1] == str(dummy)
            if fa_asset == 'fa_mmproj':
                assert argv[argv.index('--mmproj') + 1] == str(dummy)
            else:
                assert '--align' in argv and '--mmproj' not in argv
        finally:
            process.terminate()
            process.wait(timeout=10)
            asr.shutdown()
            asr.server_close()
        assert any(json.loads(line).get('command') == '/quit' for line in events.read_text().splitlines())
    return ['custom config selects stub FA', 'HTTP ASR URL routing', 'encode/decode', 'failure session drop', 'SIGTERM child cleanup']


def main():
    report = {'scope': 'synthetic stub only; no GGUF/ONNX inference or real recordings', 'checks': []}
    for directory in ('scripts', 'pipeline', 'npu'):
        for path in (ROOT / directory).glob('*.py'):
            ast.parse(path.read_text(), filename=str(path))
    for path in list((ROOT / 'npu').glob('*.sh')) + list((ROOT / 'scripts').glob('*.sh')):
        subprocess.run(['bash', '-n', str(path)], check=True)
    report['checks'].append('Python syntax and shell syntax')
    config = load_config()
    if not os.environ.get('THESIS_CONFIG'):
        assert config['runtime']['fa_backend'] == 'llama'
        assert Path(config['paths']['fa_binary']).name == 'llama-fa'
    for script in ('run_pipeline.py', 'run_placement_ab.py', 'run_asr_profile_baseline.py'):
        value = json.loads(run(ROOT / 'scripts' / script, '--dry-run'))
        text = json.dumps(value)
        assert config['paths']['asr_binary'] in text
        if script == 'run_pipeline.py':
            assert value['fa_binary'] == config['paths']['fa_binary']
        assert 'work/llama-vk/build/bin/llama-server' not in text
        assert 'work/fa-vk/build/qwen3-asr-cli' not in text
    for task in ('export', 'compile', 'externalize', 'quicktest'):
        value = json.loads(run(ROOT / 'scripts/run_npu.py', '--dry-run', task))
        assert str(ROOT / 'npu') in json.dumps(value)
        assert str(ROOT / 'results/npu') in value['report']
        if task in ('export', 'externalize'):
            assert load_config()['paths']['npu_export_python'] in value['command']
            assert str(ROOT / 'npu/activate_npu.sh') not in value['command']
        else:
            assert str(ROOT / 'npu/activate_npu.sh') in value['command']
    report['checks'].append('all dry-run entrypaths from outside the project')
    report['checks'].extend(http_check())
    report['status'] = 'passed'
    output = ROOT / 'results/migration-check.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
