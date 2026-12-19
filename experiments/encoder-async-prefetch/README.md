# `encoder-async-prefetch`：基于八进程常驻 `midpoint` NPU 的 `mtmd-helper.cpp` 与 `llama-server` 跨设备异步预取

- **基线起点**：`a0cb7ee`（W5 八窗口常驻 `midpoint` NPU Encoder，覆盖 100–800 帧全部整百窗长）
- **核心运行**：`ap-20261214T063801Z`（独立离线审计通过，`Zero privacy leaks`，7 次 NPU daemon 生命周期 XRT 全部清零）
- **匿名汇总**：[`summary.json`](summary.json) · **实验计划**：[`plan.json`](plan.json)
- **基线保护与默认开关**：所有引擎改写均在隔离目录 `results/build-mtmd-npu/` out-of-tree 编译；原基线 `engines/llama.cpp/build/` 全部二进制与 `native_signatures()` 哈希、当时使用的旧基线配置 `configs/baseline-gpu.json` 以及 8088/8765 生产服务均 **100% 保持原状**（2026-12-15 FA 迁移后，项目默认配置已切换为共用 `llama.cpp` 后端的 `configs/llama-fa.json`）。未设置 `MTMD_AUDIO_NPU_MANIFEST` 时行为与原 Vulkan GPU 路径完全一致；设置 `MTMD_AUDIO_NPU_MANIFEST` 时，鉴于实测显示显式异步预取增量收益有限（`0–7.6 ms`），`MTMD_AUDIO_ASYNC_PREFETCH` 已调整为**默认关闭**（仅走同步 NPU 桥接 `npu-sync`，不创建后台预取线程），需显式设为 `1`/`true`/`on`/`yes` 才启用 `npu-async`。

---

## 一、体系结构与调度改写（源码事实）

1. **八进程常驻 `midpoint` NPU 桥接守护进程**（[`scripts/midpoint_npu_bridge.py`](../../scripts/midpoint_npu_bridge.py)）：
   - 核验 16 份冻结模型载荷（400/500/700/800 来自 MID `63778f6`，100/200/300/600 来自 W2 `26437e8`）SHA-256 后，按窗长拉起 8 个隔离 Python ORT worker（`VitisAIExecutionProvider` + `enable_preemption=1` + `intra=1` + ORT `IOBinding`）。
   - 每个 worker 持有独立 POSIX SharedMemory（输入 `[1,128,f]` 与输出 `[13*(f/100),2048]` 零拷贝分段布局）及短路径私有 `AF_UNIX` socket（`/tmp/mtmd-npu-<pid>-*/w<f>.sock`，权限 `0600`，避免触发 Linux 108 字节 `sun_path` 上限），通过 8 字节小端 `uint64_t seq` 握手，退出时仅发 `SIGTERM` 并在 `finally` 显式回收 SHM 与 socket 目录。
2. **C++ 直连桥接与双缓冲异步预取器**（[`engines/llama.cpp/tools/mtmd/mtmd-npu-bridge.h`](../../engines/llama.cpp/tools/mtmd/mtmd-npu-bridge.h) / [`.cpp`](../../engines/llama.cpp/tools/mtmd/mtmd-npu-bridge.cpp)）：
   - `mtmd_npu_bridge` 直接通过 `shm_open` + `mmap` + `AF_UNIX` `SOCK_STREAM` 对接 8 个常驻 worker，零转置匹配 `mtmd-audio.cpp` 的 `[n_mel=128, n_len=n_padded]` FP32 布局，内部用 `io_mtx_` 串行化 NPU 硬件调用并做有限性校验。
   - `mtmd_audio_prefetcher` 为单槽常驻后台线程，持有独立输入拷贝 `in_mel_` 与独立输出缓冲 `out_embd_`，采用 `(chunk_key, mel_fingerprint)` 双校验防止指针复用（ABA）。主线程与 GPU `llama_decode()` 仅访问 `ctx->image_embd_v`，命中后以 O(1) `swap` 交付，结构上杜绝数据竞争。
   - 当 `MTMD_AUDIO_NPU_MANIFEST` 生效且 `mmproj` 仅含音频塔时，`mtmd_context` 自动以 `no_alloc=true, warmup=false` 跳过约 612 MiB GPU 权重分配与 clip 预热；`mtmd_get_memory_usage()` 显式传入 `allow_npu_bridge=false` 避免探测阶段误连 socket。
3. **`mtmd-helper.cpp` 与 `llama-server` 跨设备前瞻调度**（[`mtmd-helper.cpp`](../../engines/llama.cpp/tools/mtmd/mtmd-helper.cpp)、[`server-common.cpp`](../../engines/llama.cpp/tools/server/server-common.cpp)、[`server-context.cpp`](../../engines/llama.cpp/tools/server/server-context.cpp)）：
   - 新增 `mtmd_helper_eval_chunk_single_prefetch(..., next_chunk, ...)` 及 `mtmd_helper_eval_chunks()` 的 RAII `cancel` 保护：
     - **文本前缀 ∥ 音频第 0 窗**：执行 `TEXT` chunk 前，若 `chunk[i+1]` 为 `AUDIO`，先调用 `mtmd_audio_prefetch_submit(W0)` 再执行 `llama_decode(text_batch)`。
     - **音频第 $k$ 窗 GPU Prefill ∥ 音频第 $k+1$ 窗 NPU 编码**：进入 `AUDIO` chunk $k$ 时，先 `mtmd_audio_prefetch_finish(Wk)` 取回并 O(1) 交换至 `ctx->image_embd_v`，随即提交 `mtmd_audio_prefetch_submit(W_{k+1})`，再执行 `mtmd_helper_decode_image_chunk(Wk)`。
   - 同步接入 `llama-server` 实际调度路径：`server-context.cpp` 在文本批次遇 `LLAMA_TOKEN_NULL` 停批时提前提交下一音频窗；`server_tokens::process_chunk()` 前瞻 `idx + cur_n_tokens` 并将下一音频窗传给 `mtmd_helper_eval_chunk_single_prefetch()`（草稿模型路径禁用预取，错误路径自动 `cancel`）。

---

## 二、已审计实验事实（Gates A–E，`ap-20261214T063801Z`）

### Gate A & Gate B：隔离编译、字节一致性与 XRT 硬件核验

- **Gate A**：out-of-tree 编译通过 `mtmd`、`llama-server`、`llama-mtmd-cli`、`mtmd-async-bench`；`engines/llama.cpp/build/` 全部哈希与 `native_signatures()` 保持不变。
- **Gate B（直接 C++ 桥接一致性）**：固定 6 条开发录音（12 个真实 Mel 窗口）经 `mtmd_tokenize()` → C++ `mtmd_npu_bridge` 输出与冻结 W5/MID `midpoint` FP32 参考 **6/6 录音、12/12 窗口 100% 逐字节一致**；`sync` 与 `async` 输出 **100% 逐字节一致**，异步预取命中 **12/12**；8 进程桥接启动 15.535 s，XRT 共完成 262 次子图提交，关闭后清零。
- 全部 7 次 daemon 生命周期（Gate B×1、Gate C×4、Gate D×1、Gate E×1）均通过 `parse_worker_xrt` 逐形状命令计数核验（`{100,300,400}` 每调用 4 次、`{200,500,600,700,800}` 每调用 5 次）且退出后 `No hardware contexts running`。

### Gate C：`mtmd_helper_eval_chunks()` 四轮三模式受控对比（6 条开发录音，每模式 24 次正式调用）

采用轮间反序（偶数轮 `gpu-sync → npu-sync → npu-async`、奇数轮 `npu-async → npu-sync → gpu-sync`，且 `gpu-sync` 在桥接关闭、0 NPU worker 的纯净主机上运行；每进程 2 次独立预热录音），`n_ctx=4096, n_batch=2048, ngl=99, t=8, temp=0, max_tokens=256`。

| 指标（均值，ms） | `gpu-sync` | `npu-sync` | `npu-async` | `npu-async − npu-sync` [95% CI]（胜场） | `npu-async − gpu-sync` [95% CI]（胜场） |
|---|---:|---:|---:|---|---|
| `prompt_eval_wall_ms`（TTFT） | 270.328 | 182.550 | 182.697 | +0.146 [`-2.69, +2.68`]（13/24） | **−87.631** [`-96.64, -79.19`]（**24/24**, **−32.42%**, 1.480×） |
| `audio_encode_wait_ms`（关键路径编码等待） | 209.397 | 84.539 | 81.324 | **−3.215** [`-4.57, -1.98`]（17/24） | **−128.073** [`-132.96, -123.52`]（24/24） |
| `audio_encode_npu_ms`（后台 NPU 实际耗时） | — | 84.539 | 84.635 | +0.096 [`-1.32, +1.34`] | — |
| `llm_prefill_ms`（`llama_decode` 主线程耗时） | 60.638 | 97.508 | 101.011 | +3.504 [`+1.73, +5.27`] | +40.373 [`+36.08, +44.24`] |
| `overlap_hidden_ms`（`npu_ms − wait_ms`） | 0.000 | 0.000 | 3.311 | +3.311 [`+3.12, +3.52`] | — |
| `decode_wall_ms`（自回归生成，均 27.2 tok） | 396.040 | 399.369 | 391.225 | −8.143 [`-15.14, +0.04`]（15/24） | −4.815 [`-10.12, -1.47`]（18/24） |
| `total_asr_wall_ms`（全流程不含读盘） | 677.841 | 593.085 | **584.659** | −8.427 [`-17.16, +1.19`]（15/24） | **−93.182** [`-106.67, -82.19`]（**24/24**, **−13.75%**） |

- **确定性与预取命中**：三种模式各自 4 轮 token 序列 100% 确定性复现；`npu-sync` 与 `npu-async` **24/24 调用 token ID 完全相同**；`npu-async` 异步预取命中 **48/48（100%）**（`gpu-sync`/`npu-sync` 为 0）。
- **开发集转写一致性代理**：在 6 条固定开发录音上，`midpoint` NPU ASR 与 GPU Vulkan ASR 转写正文 **6/6 完全一致（字符差异率 `0.0000`）**。该指标仅反映开发批两端一致代理，**不构成**人工标注下的独立测试集 WER/CER 最终验收。
- **冷启动开销**：由于跳过 612 MiB `mmproj` GPU 分配与预热，C++ 侧 `init_ms` 由 `463.53 ms`（GPU）降至 `293.21–311.58 ms`（NPU）；另需常驻 8 进程 NPU 桥接一次性冷启动均约 `16.128 s`。

### Gate D：多窗扩展性与纯串行四模式分解（合成 1/2/3/4 × 800 帧，每窗 4 次重复，`max_tokens=1`）

为定量区分“设备迁移收益”、“Vulkan 隐式异步收益”与“显式 C++ 预取收益”，增加 `npu-serial` 对照（每块 `llama_decode` 后显式 `llama_synchronize()` 强制消除全部跨设备重叠）：

| 窗口数（每窗 800 帧） | `gpu-sync` (ms) | `npu-serial` (ms) | `npu-sync` (ms) | `npu-async` (ms) | `async − serial` | `async − sync` | `async − gpu` | 隐藏于阻塞 `llama_decode` 的 NPU 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **W=1**（8 s） | 175.83 | 121.57 | 122.36 | 121.78 | +0.21 ms (+0.2%) | −0.58 ms (−0.5%) | **−54.05 ms (−30.7%)** | 1.39 / 48.37 ms (2.9%) |
| **W=2**（16 s） | 302.37 | 212.27 | 197.84 | **192.70** | **−19.57 ms (−9.2%)** | **−5.14 ms (−2.6%)** | **−109.67 ms (−36.3%)** | 3.49 / 91.12 ms (3.8%) |
| **W=3**（24 s） | 438.95 | 285.37 | 273.50 | **268.62** | **−16.75 ms (−5.9%)** | **−4.88 ms (−1.8%)** | **−170.34 ms (−38.8%)** | **40.99 / 138.64 ms (29.6%)** |
| **W=4**（32 s） | 577.89 | 366.18 | 344.46 | **341.85** | **−24.33 ms (−6.6%)** | **−2.61 ms (−0.8%)** | **−236.04 ms (−40.9%)** | **89.27 / 183.93 ms (48.5%)** |

其中 `W=4` 内部拆分：`npu-serial` 为 NPU `179.14 ms` + GPU Prefill `186.25 ms` = `366.18 ms`；`npu-async` 将暴露 NPU 等待压降至 `94.67 ms`（隐藏 `89.27 ms`），但并发期间 GPU `llm_prefill_ms` 由 `186.25 ms` 升至 `246.44 ms`（+60.19 ms），最终净降 `−24.33 ms`。

### Gate E：实机 `llama-server` HTTP `/v1/audio/transcriptions` 端到端验证（临时端口 8092，2 轮×6 条，`--no-cache-prompt`）

| 指标（均值，ms） | `gpu-sync` | `npu-sync` | `npu-async` | `npu-async − npu-sync` [95% CI]（胜场） | `npu-async − gpu-sync` [95% CI]（胜场） |
|---|---:|---:|---:|---|---|
| `prompt_ms`（服务端 TTFT） | 292.480 | 203.435 | **195.836** | **−7.599** [`-10.73, -4.56`]（**10/12**, −3.74%） | **−96.644** [`-103.71, -88.76`]（**12/12**, **−33.04%**） |
| `audio_encode_ms`（关键路径编码） | 212.429 | 83.500 | 83.649 | +0.150 [`-2.97, +3.93`]（7/12） | **−128.779** [`-132.81, -124.46`]（12/12） |
| `text_prefill_wall_ms`（`prompt − encode`） | 80.051 | 119.935 | 112.187 | **−7.749** [`-11.00, -4.75`]（8/12） | +32.135 [`+28.68, +35.84`]（0/12） |
| `predicted_ms`（自回归生成） | 384.734 | 371.927 | 383.208 | +11.281 [`-7.45, +32.98`]（3/12） | −1.526 [`-3.36, +0.31`]（7/12） |
| `http_wall_ms`（含 HTTP 上传与解码） | 691.995 | 590.193 | 594.267 | +4.073 [`-14.71, +22.97`]（7/12） | **−97.728** [`-105.37, -89.13`]（**12/12**, **−14.12%**） |

- `llama-server` 日志与桥接统计确认：`npu-async` 全部 **26/26 音频窗（100%）命中异步预取**（含 2 个预热窗 + 24 个测量窗），`npu-sync` 为 `0/26`；桥接总调用 `84` 次（32 启动预热 + 26 + 26）；`npu-sync` 与 `npu-async` **12/12 转写文本完全一致**；`llama-server` 自身启动时间由 `1.016 s` 降至 `0.753 s`（峰值 RSS `483.3 → 463.6 MiB`）。

---

## 三、机制解释与边界结论（区分实验事实与合理假设）

1. **端到端 TTFT 大幅提速（−32% 至 −41%）的主要来源是设备迁移消除同卡争用（实验事实 + 源码事实）**：
   - 在 `gpu-sync` 中，音频编码（F16 `clip`）与 LLM Prefill（Q4_K_M `llama`）共享同一 Vulkan0 队列，且每窗 `clip_image_batch_encode` 末尾的 `ggml_backend_tensor_get` 迫使 Vulkan0 同步等待前一窗 LLM Prefill，使 6 条开发录音 `gpu-sync` 关键路径 `audio_encode` 高达 `209–212 ms`（高于独立 W5 编码的 `107.8 ms`），`W=1..4` 的 `gpu-sync` 均窗斜率达 `+134 ms/窗`。
   - 迁移至八进程常驻 `midpoint` NPU 后，即便强制每窗 `llama_synchronize()` 的纯串行 `npu-serial`，TTFT 也已较 `gpu-sync` 降低 `−54.3` 至 `−211.7 ms`（占总收益约 85%–90%）。
2. **Vulkan 隐式异步提交 vs 显式 C++ 预取的互补边界（实验事实 + 源码事实）**：
   - `llama_decode()` 在 `ggml-vulkan` 上通过 `ggml_backend_sched_graph_compute_async()` 异步提交非 logits 批次，使 `npu-sync` 在 `W=2` 下已隐式获得部分 `W0_GPU ∥ W1_NPU` 重叠（`npu-sync` 较 `npu-serial` 提速 `−14.4 ms`），因此在独立 `mtmd_helper_eval_chunks` 2 窗调用（Gate C）中，显式 `npu-async` 相对 `npu-sync` 的 `prompt_eval_wall_ms` 差异与零无显著区别（`+0.15 ms`，CI 跨 0）。
   - 而在 **实机 `llama-server`（Gate E）** 中，`npu-async` 跨 `update_slots()` 首轮文本批次与次轮音频批次的调度边界提前提交 W0，取得置信区间不含零的 **`−7.60 ms`（`[-10.73, -4.56] ms`，10/12 更快）** `prompt_ms` 净收益。
   - 在 **3–4 窗长语音（Gate D）** 中，后续音频窗的 `llama_decode` 会在 Vulkan 队列上阻塞约 41–48 ms 等待前序图完成；`npu-async` 将下一窗 NPU 编码隐藏在该阻塞窗口内（`W=3` 隐藏 `40.99 ms` / 29.6%，`W=4` 隐藏 `89.27 ms` / 48.5%），较 `npu-serial` 额外降低 `−16.8` 至 `−24.3 ms`，较 `npu-sync` 稳定再降 `−2.6` 至 `−5.1 ms`。
3. **统一内存 APU 下的跨设备并发衰减现象（合理假设，有受控对照支撑）**：
   - `W=4` 上 `npu-async` 虽将 `89.27 ms` NPU 计算隐藏进 `llama_decode`，但实测 `prompt_eval` 净收益为 `−24.33 ms`（而非理论无竞争下的 ~`89 ms`），因为并发期间 GPU `llm_prefill_ms` 由纯串行 `186.25 ms` 升至 `246.44 ms`（+60.19 ms）。这指向 AMD Ryzen AI 9 HX 370 统一 LPDDR5X 带宽与共享 SoC 功耗墙（STAPM/PPT）耦合竞争；硬件级归因仍待后续配合内存带宽/PMU 计数器进一步核验。
4. **未完成验收项**：
   - 6 条开发录音无人工标注且不属于独立测试集，尚不能作为最终 WER/CER 验收结论；
   - 完整 **ASR + FA 两阶段协同流水线**（含 FA 编码重叠竞争与最终时间戳精度）尚未切换与实测。

---

## 四、复现入口（服务器 `/home/aup/work/asr-fa-thesis`）

```bash
# 1. out-of-tree 编译（不改动 engines/llama.cpp/build/）
PYTHONPATH=scripts python3 scripts/run_mtmd_async_prefetch.py --stage build

# 2. 运行 Gates B-E 全流程（自动使用锁、内存检查与 XRT 校验）
PYTHONPATH=scripts python3 -u scripts/run_mtmd_async_prefetch.py --stage run --run-id <RUN_ID>

# 3. 离线保存证据审计（零新增推理）并发布匿名 summary.json
PYTHONPATH=scripts ~/work/fa-npu/venv/bin/python scripts/audit_mtmd_async_prefetch.py \
  --run-dir results/encoder-async-prefetch/<RUN_ID> \
  --publish experiments/encoder-async-prefetch/summary.json
```
