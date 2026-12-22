"""Generate an isolated Linux timing build without editing any baseline assets."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from build_decode_probe import BUILD, ENGINE, SOURCE
from project_config import ROOT, load_config
from run_encoder_real_profile import sha

OUT = ROOT / 'results/fa-stagger'
BIN = OUT / 'bin'
HEADER = Path(__file__).with_name('stagger.h')
MTMD = ENGINE / 'tools/mtmd/mtmd.cpp'
FA = MTMD.with_name('fa.cpp')
PIPE = ROOT / 'pipeline/phase2_pipeline.py'


def edit(src, anchor, value):
    if src.count(anchor) != 1:
        raise ValueError(f'Nonunique or missing measurement anchor: {anchor}')
    return src.replace(anchor, value)


def transform(file):
    src = file.read_text()
    if file == PIPE:
        src = edit(src, 'import select\n', 'import select\nimport socket\n')
        src = edit(src, 'str(Path(__file__).resolve().parents[1] / "scripts")', repr(str(ROOT/'scripts')))
        src = edit(src, '                asr_future = ex.submit(timed_asr, src, lang or None, req_id)', '''
                key = uuid.uuid4().hex
                phase_ts["stagger_key"] = key
                mode = os.environ["STAGGER_POLICY"]
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as trigger:
                    if mode == "first":
                        trigger.bind("\\0fa-start-" + key)
                        trigger.settimeout(30)
                    phase_ts["asr_submit_ns"] = time.monotonic_ns()
                    asr_future = ex.submit(timed_asr, src, lang or None, key)
                    if mode == "first":
                        if trigger.recv(128) != key.encode():
                            raise RuntimeError("first-token trigger mismatch")
                    elif mode != "0":
                        due = phase_ts["asr_submit_ns"] + int(mode) * 1_000_000
                        time.sleep(max(0, due - time.monotonic_ns()) / 1e9)''')
        return edit(src, '                    # Held until the decode below consumes it;',
                    '                    phase_ts["encoder_start_ns"] = enc["encoder_start_ns"]\n'
                    '                    # Held until the decode below consumes it;')
    src = '#include "stagger.h"\n' + src
    if file == MTMD:
        src = edit(src, '            double wall_ms = 0.0;\n            std::string err;',
                   '            double wall_ms = 0.0;\n            std::string err;\n'
                   '            const auto stagger_start = stagger::now();')
        return edit(src, '            last_audio_encode_ms      = wall_ms;',
                    '            stagger::event(\'N\', "-", stagger_start, stagger::now());\n'
                    '            last_audio_encode_ms      = wall_ms;')
    if file == FA:
        src = edit(src, '        s.mel_ms = ms(start);', '''        s.mel_ms = ms(start);
        encoder_start_ns = stagger::now();''')
        src = edit(src, '    session encode(const std::string & path) {',
                   '    public: long long encoder_start_ns = 0;\n    session encode(const std::string & path) {')
        # Emit the interval start on the serialized worker's own stdout response.
        return edit(src, '{"t_encode_ms", s.encode_ms}};',
                    '{"t_encode_ms", s.encode_ms}, {"encoder_start_ns", fa.encoder_start_ns}};')
    assert file == SOURCE
    src = edit(src, '            task.params.oaicompat_cmpl_id = completion_id;', '''
            task.params.oaicompat_cmpl_id = completion_id;
            if (res_type == TASK_RESPONSE_TYPE_OAI_ASR) {
                std::string key;
                for (const auto & h : req.headers) {
                    if (!strcasecmp(h.first.c_str(), "X-Request-Id")) key = h.second;
                }
                if (key.size() != 32 || key.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("missing experiment nonce");
                task.params.oaicompat_cmpl_id = key;
            }''')
    src = edit(src, '                        slot.t_start_process_prompt = ggml_time_us();', '''
                        slot.t_start_process_prompt = ggml_time_us();
                        stagger::event('P', slot.task->params.oaicompat_cmpl_id.c_str(), stagger::now());''')
    src = edit(src, '                        int32_t res = input_tokens.process_chunk(', '''
                        stagger::event('A', slot.task->params.oaicompat_cmpl_id.c_str(), stagger::now());
                        int32_t res = input_tokens.process_chunk(''')
    return edit(src, '                    slot.t_start_generation = t_current;', '''
                    slot.t_start_generation = t_current;
                    stagger::first(slot.task->params.oaicompat_cmpl_id, stagger::now());''')


def build():
    os.umask(0o077)
    files = [SOURCE, FA, MTMD, PIPE]
    rendered = {p: transform(p) for p in files}
    BIN.mkdir(parents=True, exist_ok=False)
    for p in (BUILD/'bin').glob('*.so*'):
        if p.name not in ('libllama-server-impl.so', 'libmtmd.so.0'):
            (BIN/p.name).symlink_to(p)
    shutil.copy2(BUILD/'bin/llama-server', BIN/'llama-server')
    shutil.copy2(HEADER, BIN/HEADER.name)
    for p in files:
        (BIN/p.name).write_text(rendered[p])
    commands = json.loads((BUILD/'compile_commands.json').read_text())
    assets = [Path(__file__), HEADER, BIN/HEADER.name, *files, *(BIN/p.name for p in files)]
    for source, target, output in [(MTMD, 'mtmd', 'libmtmd.so.0'), (FA, 'llama-fa', 'llama-fa'),
                                    (SOURCE, 'llama-server-impl', 'libllama-server-impl.so')]:
        row, = [x for x in commands if Path(x['file']) == source]
        cmd = shlex.split(row['command'])
        obj = str(BIN/(source.name + '.o'))
        cmd[cmd.index('-o')+1] = obj
        cmd[cmd.index(str(source))] = str(BIN/source.name)
        cmd.insert(1, '-I' + str(source.parent))
        subprocess.run(cmd, cwd=row['directory'], check=True)
        path = BUILD/'tools'/source.parent.name
        link = shlex.split((path/f'CMakeFiles/{target}.dir/link.txt').read_text())
        link[link.index('-o')+1] = str(BIN/output)
        if source == SOURCE:
            link.insert(link.index('libserver-context.a'), obj)
        else:
            link[link.index(f'CMakeFiles/{target}.dir/{source.name}.o')] = obj
        subprocess.run(link, cwd=path, check=True)
        assets.append(BIN/output)
    for exe in ('llama-server', 'llama-fa'):
        ld = subprocess.check_output(['ldd', BIN/exe], text=True,
                                     env=dict(os.environ, LD_LIBRARY_PATH=str(BIN)))
        assert str(BIN/'libmtmd.so.0') in ld and 'not found' not in ld
        if exe == 'llama-server':
            assert str(BIN/'libllama-server-impl.so') in ld
    cfg = load_config(ROOT/'configs/llama-fa.json')
    cfg['paths'].update(asr_binary=str(BIN/'llama-server'), fa_binary=str(BIN/'llama-fa'),
                        pipeline_script=str(BIN/PIPE.name))
    cfg.pop('_file')
    (BIN/'config.json').write_text(json.dumps(cfg, indent=2))
    assets.extend([BIN/'config.json', BIN/'llama-server', ROOT/'configs/llama-fa.json'])
    (BIN/'build.json').write_text(json.dumps({str(p): sha(p) for p in assets}, indent=2))


if __name__ == '__main__':
    build()
