"""Compile an isolated, reversible scheduler using the release CMake flags."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from build_decode_probe import BUILD, SOURCE
from project_config import ROOT
from run_encoder_real_profile import sha

OUT = ROOT / 'results/prefill-schedule'
BIN = OUT / 'bin'
HEADER = Path(__file__).with_name('prefill_schedule.h')
MODES = ('continuous', 'drain', 'bounded', 'overlap', 'combined')


def transform(src):
    def replace(anchor, new):
        nonlocal src
        if src.count(anchor) != 1:
            raise ValueError(f'upstream source mismatch: {anchor}')
        src = src.replace(anchor, new)

    replace('#include "sampling.h"', '#include "sampling.h"\n#include "prefill_schedule.h"')
    replace('    common_sampler_ptr smpl;', '''    common_sampler_ptr smpl;
    asr_schedule::preparation preparation;
    asr_schedule::admission admission;''')
    replace('        task_prev = std::move(task);', '''        preparation.clear();
        admission = {};
        task_prev = std::move(task);''')
    replace('    void destroy() {', '''    void destroy() {
        for (auto & slot : slots) slot.preparation.clear();''')
    replace('        // initialize samplers\n        if (task.need_sampling()) {', '''
        const bool eligible = task.params.res_type == TASK_RESPONSE_TYPE_OAI_ASR &&
            !task.params.stream && task.tokens.has_mtmd && !task.is_child() &&
            !task.params.sampling.backend_sampling && !slot.can_speculate() && task.need_sampling();
        if (eligible && asr_schedule::get().overlap) {
            slot.smpl.reset();
            llama_set_sampler(ctx_tgt, slot.id, nullptr);
            try {
                slot.preparation.start(model_tgt, task.params.sampling);
            } catch (const std::exception & e) {
                send_error(task, e.what(), ERROR_TYPE_SERVER);
                return false;
            }
        } else if (task.need_sampling()) {''')
    replace('        // next, batch any pending prompts without exceeding n_batch', '''
        const int schedule_rows = batch.n_tokens;
        const auto & schedule = asr_schedule::get();
        int arrivals = 0;
        for (const auto & s : slots) {
            if (s.state == SLOT_STATE_STARTED && s.task &&
                s.task->params.res_type == TASK_RESPONSE_TYPE_OAI_ASR) ++arrivals;
        }''')
    replace('                    const auto & input_tokens = slot.task->tokens;', '''
                    if (slot.state == SLOT_STATE_STARTED && schedule_rows &&
                            slot.task->params.res_type == TASK_RESPONSE_TYPE_OAI_ASR &&
                            !slot.task->params.stream && !slot.task->is_child() &&
                            (schedule.drain || (schedule.coalesce &&
                             slot.admission.defer(schedule_rows, arrivals, ggml_time_us())))) {
                        schedule.event('W', slot.task->id, schedule_rows, ggml_time_us());
                        continue;
                    }
                    const auto & input_tokens = slot.task->tokens;''')
    replace('                        slot.state = SLOT_STATE_DONE_PROMPT;', '''
                        if (slot.preparation.job.valid()) {
                            const auto start = ggml_time_us();
                            try {
                                slot.smpl = slot.preparation.job.get();
                                if (!slot.smpl) throw std::runtime_error("empty sampler");
                                schedule.event('J', slot.task->id, slot.id, ggml_time_us()-start);
                            } catch (const std::exception & e) {
                                batch.n_tokens = n_tokens_prev;
                                send_error(*slot.task, e.what(), ERROR_TYPE_SERVER);
                                slot.prompt_clear(true);
                                slot.prompt.checkpoints.clear();
                                slot.release();
                                continue;
                            }
                        }
                        slot.state = SLOT_STATE_DONE_PROMPT;''')
    replace('            const int ret = llama_decode(ctx_tgt, batch_view);', '''
            const int ret = llama_decode(ctx_tgt, batch_view);
            if (ret == 0) schedule.event('B', std::max(0, std::min(int(n_tokens),
                schedule_rows - int(i))), n_tokens, ggml_time_us());''')
    replace('                if (slot.n_decoded == 1) {', '''                schedule.event('S', slot.task->id, slot.n_decoded, t_current);
                if (slot.n_decoded == 1) {''')
    return src


def build():
    os.umask(0o077)
    BIN.mkdir(parents=True, exist_ok=False)
    for p in (BUILD / 'bin').glob('*.so*'):
        if p.name != 'libllama-server-impl.so':
            (BIN / p.name).symlink_to(p)
    shutil.copy2(BUILD/'bin/llama-server', BIN/'llama-server')
    shutil.copy2(HEADER, BIN/HEADER.name)
    src = BIN/SOURCE.name
    src.write_text(transform(SOURCE.read_text()))
    srv = BUILD/'tools/server'
    commands = json.loads((BUILD/'compile_commands.json').read_text())
    row, = [x for x in commands if Path(x['file']) == SOURCE]
    obj = BIN/'server-context.cpp.o'
    cmd = shlex.split(row['command'])
    cmd[cmd.index('-o')+1] = str(obj)
    cmd[cmd.index(str(SOURCE))] = str(src)
    subprocess.run(cmd, cwd=row['directory'], check=True)
    # Explicit object precedes the release archive, replacing only its context member.
    link = shlex.split((srv/'CMakeFiles/llama-server-impl.dir/link.txt').read_text())
    lib = BIN/'libllama-server-impl.so'
    link[link.index('-o')+1] = str(lib)
    link.insert(link.index('libserver-context.a'), str(obj))
    subprocess.run(link, cwd=srv, check=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(BIN))
    ld = subprocess.check_output(['ldd', BIN/'llama-server'], env=env, text=True)
    assert str(lib) in ld and 'not found' not in ld
    assets = [SOURCE, HEADER, src, BIN/HEADER.name, Path(__file__), lib, BIN/'llama-server']
    (BIN/'build.json').write_text(json.dumps({str(p):sha(p) for p in assets}, indent=2))


if __name__ == '__main__':
    build()
