"""Build an opt-in, isolated profiling server from the existing release build."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from project_config import ROOT
from run_encoder_real_profile import sha

BUILD = ROOT / 'results/build-mtmd-npu'
OUT = ROOT / 'results/decode-probe'
ENGINE = ROOT / 'engines/llama.cpp'
SOURCE = ENGINE / 'tools/server/server-context.cpp'


def instrument(source):
    # Timestamps and task indices only. All events run on the slot scheduler thread.
    def edit(marker, replacement):
        nonlocal source
        if source.count(marker) != 1:
            raise ValueError(f'Expected one site for {marker}')
        source = source.replace(marker, replacement)

    edit('#include <algorithm>', r'''#include <algorithm>
#include <cstdio>
static FILE * decode_trace() {
    static FILE * f = []() -> FILE * {
        const char * path = std::getenv("ASR_DECODE_TRACE");
        if (!path) return nullptr;
        FILE * file = std::fopen(path, "wx");
        if (!file) std::abort();
        return file;
    }();
    return f;
}
static void trace_event(char kind, int64_t begin, int64_t end, int x, int y, int z) {
    if (auto * f = decode_trace()) {
        std::fprintf(f, "%c %lld %lld %d %d %d\n", kind,
                     (long long) begin, (long long) end, x, y, z);
    }
}''')
    init = 'slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));'
    edit(init, 'auto init_start = ggml_time_us();\n                ' + init +
         "\n                trace_event('I', init_start, ggml_time_us(), task.id, slot.id, 0);")
    edit('// next, batch any pending prompts without exceeding n_batch',
         'const int gen_rows = batch.n_tokens;\n        bool had_media = false;')
    edit('int32_t res = input_tokens.process_chunk(ctx_tgt,', '''had_media = true;
                        auto media_t0 = ggml_time_us();
                        int32_t res = input_tokens.process_chunk(ctx_tgt,''')
    edit('if (res == 0 && ctx_dft) {', """trace_event('A', media_t0, ggml_time_us(), slot.task->id, slot.id, res);
                        if (res == 0 && ctx_dft) {""")
    edit('const int ret = llama_decode(ctx_tgt, batch_view);', """const auto dec_begin = ggml_time_us();
            const int ret = llama_decode(ctx_tgt, batch_view);
            const int trace_g = std::max(0, std::min(int(n_tokens), gen_rows - int(i)));
            trace_event('D', dec_begin, ggml_time_us(), trace_g, n_tokens, int(had_media) + 2*(ret != 0));
            bool need_sync = true;""")
    sample = 'llama_token id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);'
    edit(sample, """if (need_sync && decode_trace()) {
                    auto sync_start = ggml_time_us();
                    llama_synchronize(ctx_tgt);
                    trace_event('Y', sync_start, ggml_time_us(), trace_g, n_tokens, 0);
                    need_sync = false;
                }
                const auto sample_start = ggml_time_us();
                """ + sample)
    edit('if (slot.n_decoded == 1) {', """trace_event('S', sample_start, t_current, slot.task->id, slot.n_decoded, tok_idx);
                if (slot.n_decoded == 1) {""")
    return source


def build(directory):
    # Only new objects and links under results/. Never rebuild the reference binary.
    directory.mkdir(parents=True, exist_ok=False)
    for p in (BUILD / 'bin').glob('*.so*'):
        if p.name != 'libllama-server-impl.so':
            (directory / p.name).symlink_to(p)
    shutil.copy2(BUILD / 'bin/llama-server', directory / 'llama-server')
    src = directory / SOURCE.name
    src.write_text(instrument(SOURCE.read_text()))
    srv = BUILD / 'tools/server'
    commands = json.loads((BUILD / 'compile_commands.json').read_text())
    row, = [x for x in commands if Path(x['file']) == SOURCE]
    obj = directory / 'server-context.cpp.o'
    cmd = shlex.split(row['command'])
    cmd[cmd.index('-o')+1] = str(obj)
    cmd[cmd.index(str(SOURCE))] = str(src)
    subprocess.run(cmd, cwd=row['directory'], check=True)
    lib = directory / 'libserver-context.a'
    shutil.copy2(srv / lib.name, lib)
    subprocess.run(['ar', 'rs', lib, obj], check=True)
    link = shlex.split((srv / 'CMakeFiles/llama-server-impl.dir/link.txt').read_text())
    link[link.index('-o')+1] = str(directory / 'libllama-server-impl.so')
    link[link.index(lib.name)] = str(lib)
    subprocess.run(link, cwd=srv, check=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(directory))
    ld = subprocess.check_output(['ldd', directory / 'llama-server'], env=env, text=True)
    assert str(directory / 'libllama-server-impl.so') in ld and 'not found' not in ld
    paths = [SOURCE, src, Path(__file__), BUILD/'tools/server/libserver-context.a',
             directory/'libllama-server-impl.so', directory/'llama-server']
    (directory / 'build.json').write_text(json.dumps({str(p): sha(p) for p in paths}, indent=2))


if __name__ == '__main__':
    build(OUT / 'trace-bin')
