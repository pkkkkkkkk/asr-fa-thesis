"""Build an isolated ASR library with physical cleanup on full KV sequence removal."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from project_config import ROOT
from run_encoder_real_profile import sha, durable
from run_mtmd_async_prefetch import BUILD_DIR

OUT = ROOT/'results/pooled-integration/kv-bin'
SRC = ROOT/'engines/llama.cpp/src/llama-kv-cache.cpp'
LIB = 'libllama.so.0'


def patch(source):
    start = source.index('bool llama_kv_cache::seq_rm(')
    end = source.index('uint32_t new_head = cells.size();',start)
    assert 'if (seq_id >= 0)' in source[start:end]
    code = r"""// This isolated build is for non-unified ASR slots without prompt reuse.
        // Remove only this stream's previously occupied prefix. The parent
        // tensor uses nb[2] as the slot stride. Never touch an active neighbour.
        if (p0 == 0 && p1 == std::numeric_limits<llama_pos>::max() && cells.get_used() > 0) {
            GGML_ASSERT(n_seq_max == n_stream && !v_trans);
            const auto s = seq_to_stream[seq_id];
            const size_t rows = cells.used_max_p1();
            for (const auto & layer : layers) {
                for (auto * t : {layer.k, layer.v}) {
                    GGML_ASSERT(t && ggml_is_contiguous(t) && rows <= (size_t) t->ne[1]);
                    ggml_backend_tensor_memset(t, 0, s*t->nb[2], rows*t->nb[1]);
                }
            }
            LLAMA_LOG_INFO("[asr-kv] cleared stream %u through %zu rows\n", (unsigned) s, rows);
        }

        """
    return source[:end]+code+source[end:]


def build(directory):
    assert directory.parent == OUT.parent
    directory.mkdir(mode=0o700,exist_ok=False)
    src=directory/SRC.name
    src.write_text(patch(SRC.read_text()))
    base=BUILD_DIR/'bin'
    for file in base.glob('*.so*'):
        if not file.name.startswith('libllama.so'):
            (directory/file.name).symlink_to(file)
    shutil.copy2(base/'llama-server',directory/'llama-server')
    commands=json.loads((BUILD_DIR/'compile_commands.json').read_text())
    row,=[x for x in commands if Path(x['file'])==SRC]
    obj=directory/(SRC.name+'.o')
    cmd=shlex.split(row['command'])
    cmd[cmd.index('-o')+1]=str(obj)
    cmd[cmd.index(str(SRC))]=str(src)
    subprocess.run(cmd,cwd=row['directory'],check=True)
    link_file=BUILD_DIR/'src/CMakeFiles/llama.dir/link.txt'
    link=shlex.split(link_file.read_text())
    link[link.index('CMakeFiles/llama.dir/llama-kv-cache.cpp.o')]=str(obj)
    link[link.index('-o')+1]=str(directory/LIB)
    subprocess.run(link,cwd=BUILD_DIR/'src',check=True)
    (directory/'libllama.so').symlink_to(LIB)
    env=dict(os.environ,LD_LIBRARY_PATH=str(directory))
    libs=subprocess.check_output(['ldd',directory/'llama-server'],env=env,text=True)
    assert str(directory/LIB) in libs and 'not found' not in libs
    report=dict(source=sha(SRC), generated=sha(src), builder=sha(Path(__file__)),
                original=sha(base/LIB), fixed=sha(directory/LIB), server=sha(base/'llama-server'),
                server_impl=sha(base/'libllama-server-impl.so'), mtmd=sha(base/'libmtmd.so.0'))
    durable(directory/'build.json',report)
    print(report)


def fixed_server():
    report=json.loads((OUT/'build.json').read_text())
    assert report['source']==sha(SRC) and report['builder']==sha(Path(__file__))
    for name,key in [(LIB,'fixed'),('llama-server','server'),('libllama-server-impl.so','server_impl'),
                     ('libmtmd.so.0','mtmd')]:
        if sha(OUT/name)!=report[key]:
            raise ValueError(f'Changed KV build: {name}')
    return OUT/'llama-server'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',required=True,action='store_true')
    parser.parse_args()
    if not __debug__:
        raise RuntimeError('Assertions required')
    build(OUT)
