# Qwen3-ForcedAligner 在 llama.cpp 上的两阶段接入

2026-12-15 在 aup 验证。ASR 和 FA 使用同一份 llama.cpp、libllama 和 libmtmd，分别运行 llama-server 与 llama-fa。FA 是由 Pipeline 管理的常驻子进程，不监听端口。原始 `baseline-gpu.json` 仍用 qwen3-asr-cpp 和旧版单文件 Q8_0，保留历史实验口径。

## 在 aup 使用

当前 `results/build-mtmd-npu/bin/` 已增量构建以下三个目标，`results/fa-llama/` 已有 FA 的 F16 文本模型和音频投影。以下命令从毕设仓库根目录执行。最后一行只在没有其他模型进程、可用内存至少 8 GiB 的测试窗口执行，切回基线时省略配置参数。

```bash
python3 scripts/project_config.py --config configs/llama-fa.json --check
python3 scripts/run_pipeline.py --config configs/llama-fa.json --dry-run
python3 scripts/run_pipeline.py --config configs/llama-fa.json
```

Pipeline 仍用 8766 的 `POST /pipeline`，ASR 用 8090。新后端默认 `both`，支持 `FA_COMPUTE_MODE=cpu|gpu_encoder|gpu_decoder|both`。FA 子进程不继承 ASR 专用的 NPU Manifest。4096 的上下文预算包含音频、文本和每词两个时间标记，最多缓存 8 个会话。文本分词覆盖中文逐字、英文按词及两者混排，保留转写原文，移除对齐输入中的标点（保留英文单引号）。日语、韩语专门分词未接入。无有效词或超出上下文会返回错误。

## 重建

原官方权重只读。机器可用内存至少 9 GiB 时，按项目构建限额执行。仅需在缺少工件时重新转换。旧版 FA 的单文件 GGUF 不能替代此处两个文件。

```bash
set -e
e=engines/llama.cpp
b=results/build-mtmd-npu
d=results/fa-llama
mkdir -p "$d"
cmake -S "$e" -B "$b" -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
  -DGGML_LLAMAFILE=ON -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DGGML_CCACHE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
systemd-run --user --wait --pipe --collect -p MemoryMax=6G -p MemorySwapMax=0 \
  -p CPUQuota=100% --working-directory="$PWD" cmake --build "$b" -j1 \
  --target llama-fa llama-mtmd-cli llama-server
py=$(python3 scripts/project_config.py --path npu_export_python)
src=$(python3 scripts/project_config.py --path npu_reference_model_dir)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" "$e/convert_hf_to_gguf.py" "$src" --outtype f16 --outfile "$d/text.gguf"
"$py" "$e/convert_hf_to_gguf.py" "$src" --outtype f16 --mmproj --outfile "$d/audio.gguf"
```

| 工件 | 张量数 | 本轮 SHA-256 |
|---|---:|---|
| text.gguf | 311 | `e9c81d6dd1028f29d313c8169d18030aafdcf2d7f2de42eb2dbe4b97c28b153b` |
| audio.gguf | 398 | `2fa50bcc9288ddecdf0b3b87b3a8338e016de4c9baf1d9b51f6803e579a6c2bc` |

## 推理路径

按 [上游 #32349](https://github.com/ggml-org/llama.cpp/pull/32349) 和 [b12425 计算图](https://github.com/ggml-org/llama.cpp/blob/b12425/src/models/qwen3vl.cpp) 适配当前分支。输入词表 152064，`output.weight` 为 1024 × 5000，输出左侧补负无穷以保持词表行宽。独立 `llama-fa` 入口避开旧 mtmd-cli 的分类调试分支。

- `/encode <wav>` 用 FA 自己的 Qwen3A 音频塔分窗编码。按会话复制各窗特征，保留音频首尾标记。多个会话可逆序解码。
- `/decode <session> @<text-file> <lang>` 读取已分词文本，清空 KV，依次输入音频前缀、每个词及两个 `<timestamp>`。按 128 token 分批，在下次 decode 覆盖缓冲区前按本批输入下标读取标记行，校验填充与有限值，在最后 5000 类取首个最大值。按原项目的最长非降子序列规则修正，每类 80 ms，截断到实际音频时长。
- 解码消费会话，`/drop <session>` 主动释放，`/quit` 退出。Pipeline 沿用进程代次校验。语音、模型、原始输出和运行日志保留在服务器。

## 验证范围

```bash
python3 scripts/check_llama_fa.py                # 只生成静音，仍加载真实 FA
python3 scripts/check_llama_fa.py --speech       # aup 固定合成语音和 FP32 参考
python3 scripts/check_llama_fa.py --asr-cli      # 两条短句先用真实 ASR CLI 转写
```

固定输入为 Windows SAPI 合成的 16 kHz PCM16 单声道 WAV。中文 Huihui 4.715 秒、英文 Zira 2.830 秒，另将中文重复三次得到 14.145 秒双窗输入。共 17、9、51 个字词。服务器 `results/fa-llama/reference3.py` 用官方 qwen_asr 的 Qwen3ForcedAligner 在 CPU FP32 上生成 `ref3.json`，检查脚本核对三份 WAV 摘要及逐词起止时间。四种放置串行运行，均通过 154/154 个边界检查（容差 1 微秒）。只有两条独立语句，无人工真值。未评估真实录音精度、与旧 Q8_0 的性能差异或多用户负载。

每种放置另测 9 秒双窗静音、130 个音频 token、90 个单词跨 3 个文本批次，180 个边界完整、单调且在时长内。覆盖逆序会话、释放后重用失败、空文本及超长文本失败后恢复。日志为 `results/fa-llama/{both,gpu_encoder,gpu_decoder,cpu}.log`。

FA 编码与解码均在 GPU 时使用本次构建的 ASR Q4_K_M 和 FA F16。另在临时端口 38201 跑真实 Pipeline HTTP 处理器，测试中把 ASR HTTP 客户端替换为本次构建的离线 llama-mtmd-cli，两个短句请求均返回 200，52/52 个边界与参考一致。脚本和日志在服务器 `results/fa-llama/http_check.py`、`http.log`。8088 已有生产进程，未启动第二个 llama-server，未验证完整双 HTTP 服务或 NPU 同跑。
