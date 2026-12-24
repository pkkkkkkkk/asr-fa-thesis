# 人工校准时间边界真值评测（`wordvoice-5a-human-zh`，200 句）

2026-12-24，针对前期“仅有跨后端 0.0 ms 一致性、缺少人工时间边界真值”的质量收口边界，引入公开人工校准中文测试集 **`XXH333/WordVoice-5A`**（`wordvoice-5a-human` 中文子集，协议 `CC-BY-4.0`，提交 `a669218ef4492202dc871c9516ebca3b56759770`，音频源自多说话人语料 `LEMAS-Dataset-eval`），共 **200 句普通话、5,501 字（11,002 个人工校准字级起止边界）**，总时长 **1,315.63 s**（3.68–13.41 s，155 条单窗 + 45 条双窗，覆盖全部 8 种 NPU 静态窗长 `100`–`800`）。

原始 WAV（86×32 kHz / 30×24 kHz / 84×44.1 kHz 32-bit IEEE Float）统一使用 `ffmpeg -ac 1 -ar 16000 -c:a pcm_s16le -bitexact` 无相移重采样为 16 kHz 单声道 16-bit PCM WAV（最大时长差 0.042 ms，全部 200 句与 `llama_fa_text` 分词逐字一致，Manifest SHA-256 `226c8eb4f8452ff03e44ebd6031e26ae2e78f18b33bd12a7c413986c440533a3`）。

实验在统一配置 [configs/llama-fa.json](../../configs/llama-fa.json) 下分三阶段完成：① 官方 PyTorch CPU FP32 `Qwen3-ForcedAligner-0.6B` Oracle 文本参考；② 统一 `llama-fa` GPU F16 Oracle 文本对照；③ 默认双开解码（`--repeat-guard --asr-dry`、单 slot）下 **GPU（B★） vs NPU（`npu-sync`）** 16 块交替 AB/BA（每块 25 句、`pause_s=0.5`）完整流水线 400 次正式请求配对，全部通过零推理离线审计（且断言公开汇总零中文原文泄漏）。

## 1. Oracle 人工文本强制对齐精度（11,002 个人工校准边界）

采用与 Qwen3-ASR 技术报告第 4 节一致的 **AAS（Accumulated Averaging Shift，所有字起止边界绝对误差均值，ms）**、有符号偏移（预测 − 真值）及多档容差命中率：

| 对照对象（200 句，5,501 字，11,002 边界） | AAS（ms，95% 句级 CI） | 起始 / 结束 AAS（ms） | 中位数 / P95（ms） | ≤50 ms | ≤80 ms（1 帧步长） | ≤100 ms | ≤150 ms | 有符号偏移（ms） | 单句耗时均值（ms） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **官方 PyTorch CPU FP32 vs 人工真值** | **37.20** `[36.18, 38.20]` | 35.24 / 39.17 | 30.0 / 90.0 | 73.41% | **93.42%** | 97.27% | 99.77% | −25.80 | 967.94 |
| **统一 `llama-fa` GPU F16 vs 人工真值** | **37.98** `[36.95, 39.00]` | 35.83 / 40.12 | 30.0 / 90.0 | 72.39% | **92.93%** | 97.10% | 99.76% | −27.33 | **197.61** |
| **`llama-fa` GPU F16 vs 官方 CPU FP32** | **2.18** `[1.76, 2.63]` | 1.70 / 2.66 | **0.0 / 0.0** | **97.32%**（0 ms **97.26%**） | **99.95%** | 99.95% | 99.96%（≤200 ms **100%**） | −1.53 | 提速 **4.90×** |

- **移植保真度**：在 11,002 个真实语音边界上，`llama-fa`（Vulkan GPU F16）与官方 PyTorch CPU FP32 实现 **97.26% 严格 0.0 ms 一致**（P50/P90/P95 均为 0.0 ms）、**99.95% 在 1 帧步长（≤80 ms）内**、平均绝对差仅 **2.18 ms**；相对人工真值的 AAS 差仅 +0.77 ms（37.20 → 37.98 ms，95% CI 高度重叠）。
- **单窗与双窗无漂移**：`llama-fa` 在 155 条单窗（≤8 s）与 45 条双窗（8–13.41 s）上相对人工真值 AAS 分别为 **37.82 ms** 与 **38.30 ms**，未出现长音频累积漂移。
- **边界合法性与系统偏移**：`llama-fa` 输出 **200/200** 严格单调且落于 `[0, duration_s]` 内（官方 PyTorch 同样 200/200 单调，但有 5 句末边界因 80 ms 离散网格未截断而超出音频时长 22–30 ms）。两实现相对人工真值约 −26 至 −27 ms 的系统前偏与 80 ms 离散时间槽量化及人工/模型边界标注习惯一致，`>50 ms` 误差率（26.59%／27.61%）与公开文献报道的 `Qwen3-ForcedAligner-0.6B` 金标基线（28.04%）吻合。

## 2. 端到端完整流水线配对（GPU B★ vs NPU `npu-sync`，400 请求）

默认双开 `--repeat-guard --asr-dry`、单 slot、16 块交替 AB/BA（`block_size=25`、`pause_s=0.5`）：

| 端到端指标（200 句，5,501 参考字） | GPU（B★） | NPU（`npu-sync`） | 配对差（NPU − GPU）与 95% 句级 CI |
|---|---:|---:|---|
| 客户端端到端均值 / P50 / P95（ms） | 692.08 / 662.25 / 993.63 | **627.13** / 598.11 / 902.78 | **−64.95 ms（−9.39%）**，`[−67.05, −62.90] ms`，**200/200 更快** |
| 单窗（155 句） / 双窗（45 句）均值（ms） | 628.17 / 912.22 | **570.51** / **822.16** | −57.66 ms（155/155） / −90.06 ms（45/45） |
| 整集 RTF | 0.1052 | **0.0953** | GPU 先跑块 −66.84 ms（100/100）；NPU 先跑块 −63.07 ms（100/100） |
| ASR `audio_encode` / `text_prefill_wall` 均值（ms） | 130.84 / 81.96 | **43.03** / 112.35 | 编码省 87.81 ms，复现 Prefill 与 FA 编码竞争前移（+30.39 ms） |
| ASR CER（编辑数 / 精准命中句数） | **2.600%**（143 / 139） | **2.600%**（143 / 139） | **0.000 pp**，`[−0.055, +0.054] pp`（0 触顶，0 早停） |
| 端到端全量匹配字 FA AAS vs 人工真值（5,359/5,501 字，97.42%） | **37.90 ms** `[36.88, 38.90]` | **37.90 ms** `[36.89, 38.90]` | **+0.0034 ms**，`[0.0000, +0.0098] ms`（≤80 ms 均为 **92.95%**） |
| 双侧均完全命中人工文本子集 FA AAS（139 句，7,712 边界） | **37.57 ms** | **37.57 ms** | **0.000 ms**（GPU vs NPU 最大边界差 **0.0 ms**） |
| 双侧规范化转写一致子集（198/200 句） | 198/198 FA 逐项一致 | 最大边界差 **0.0 ms** | — |
| 双侧规范化转写存在差异子集（2/200 句，42 字） | 对人工真值 AAS 40.46 ms | 对人工真值 AAS 40.93 ms | 两端共同识别的 40/42 字（80 边界）**100% 严格 0.0 ms 一致** |

## 3. 核验、资源与复现

- **设备执行与资源**：NPU 8 块共完成 **1,606 次 XRT 命令**、**333 次 worker 调用**（与理论窗长次数完全吻合），全部退出码 `[0, 0]`，退出后无残留共享内存、Unix Socket 或 XRT 硬件上下文。去重进程树采样 RSS 峰值 GPU **968.4 MiB**、NPU **3,247.3 MiB**，主机最低可用内存 **19.20 GiB**；稳态 10 Hz `gpu_busy_percent` 均值 GPU 55.15%、NPU 52.72%（含请求间 0.5 s 冷却间隔）。实验结束后已恢复 `8088/8765` 生产服务并核验两端 `/health`。
- **匿名统计汇总**：原始运行记录位于服务器 `results/fa-groundtruth/wv200-01/`，完整脱敏指标见 [summary.json](summary.json)（原始音频与逐句转写仅保留在服务器忽略目录）。

```bash
# 从服务器项目根目录执行
PYTHONPATH=scripts python3 -B scripts/check_fa_groundtruth.py
PYTHONPATH=scripts python3 -B scripts/run_fa_groundtruth.py results/fa-groundtruth/wv200-01 --stage official-ref --official-threads 4
PYTHONPATH=scripts python3 -B scripts/run_fa_groundtruth.py results/fa-groundtruth/wv200-01 --stage oracle-llama-fa --fa-mode both
PYTHONPATH=scripts python3 -B scripts/run_fa_groundtruth.py results/fa-groundtruth/wv200-01 --stage e2e-paired --block-size 25 --pause-s 0.5
PYTHONPATH=scripts python3 -B scripts/audit_fa_groundtruth.py results/fa-groundtruth/wv200-01 --publish experiments/fa-groundtruth/summary.json
```
