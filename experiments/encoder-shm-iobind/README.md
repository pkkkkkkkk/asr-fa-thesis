# 零拷贝 POSIX 共享内存 IPC 与 ORT `IOBinding` 优化（及图／编译器瓶颈排查）

2026-12-13，固定 6 条开发录音，两轮交替测量。在 `67bc8a7`（[两段 `use_lite=True` 主干融合](../encoder-lite12/README.md)，48.160 ms）基础上，先完成前端卷积与运行时瓶颈筛选，确认图级与编译级优化已触及当前 FlexML／硬件上限；随后在**完全不修改模型文件、零重编译、输出 100% 逐字节相同**的前提下，将四 shape 隔离 worker 的进程间通信从 pickle 管道升级为**零拷贝 POSIX `SharedMemory` ＋ 预绑定 ORT `IOBinding` ＋ `intra_op_num_threads=1`**。完整 NPU Encoder 调用均值由同轮重测基线的 **48.628 ms 降至 47.235 ms**，平均减少 **1.393 ms（−2.86%）**，两轮 12 组配对全部更快，session 外主机／IPC 开销减半（1.485 → **0.737 ms**）。保留新运行链路与 `67bc8a7` 模型为实验候选，默认部署未切换。

## 图级／编译器瓶颈筛选（负例与硬件上限）

在动手调优运行时之前，针对 `67bc8a7` 的剩余三大组成部分（前端 `convonly` 17.53 ms、两段主干 `co_t12`+`t12_proj` 28.27 ms、外层宿主与 IPC ~1.5–2.0 ms），在服务器私有目录 `results/encoder-explore/batch4/` 执行了系统瓶颈筛选，确认图级与编译器侧已无显著空间：

| 探索方向 | 测试项 | 实测结论（非正式筛选） | 结论归因 |
|---|---|---|---|
| 未分块 Conv2（`480×480`）触发 `use_lite` | `c1`–`c5`（`B=1`/`u2`/`u4`/`B=4`/`orig_front`） | 全部超过 200–240 秒编译超时被终止 | 当前 FlexML 对 `480→480` 空间卷积不走快速 `use_lite` 路径 |
| 前端卷积其他分块与存储模式 | `c6`（`Conv1 out=240`）、`c8`（`vectorized`）、`c9`（`unvectorized`） | 分别 5.174 / 4.649 / 4.680 ms，均慢于现用 `convonly_u4`（4.540 ms） | `auto` ＋ `120/480/480`（`Conv3 in=240`）已属局部最优 |
| `Conv3` 不分输入（`in=480`） | `c7_c3in480_u4` | 4.504 ms（−0.8%），但编译耗时暴涨至 205 s（2.3×） | 收益可忽略，无保留价值 |
| 合并前端与主干为单图 | `c10_f400_convu4_co_t12` | 触发 `AssertionError: Repeat mismatch` | `convonly` 出口与 `Transpose+conv_out` 间为 FlexML 稳定边界 |
| 全 24 层单图融合（`t24`） | 先前筛选 | 编译峰值超 8 GiB RSS 停止线（需约 13 GiB）；且 `t12`×2 已跑出约 22.4–22.9 GB/s 有效权重流带宽 | 已接近 HX 370 NPU DMA 权重读取上限 |
| 同进程 4-shape 单进程多 session | 在 `67bc8a7`（`O3 use_lite=True`）上复测 | 仍报 FlexMLRT `Input tensor 0 size 4 ... not multiple of size 8 in flexmlrt-hsi.json` | 4-shape 进程隔离在当前运行时仍为必需 |

## 改了什么（零拷贝 SHM ＋ `IOBinding` ＋ `intra=1`）

复用 `67bc8a7` 全部四窗口打包模型（`encoder.onnx` 与 `encoder_contexts.bin` 摘要逐字节不变，`models_unchanged: true`），保持四 shape 独立常驻进程、两逻辑 CPU 与外部调用边界完全一致（CPU 就绪连续 FP32 Mel → 首尾窗串行调用 → CPU 拼接 FP32 embedding，包含主进程向共享内存写入输入、socket 同步通知、从共享内存拷贝独立返回数组及 `np.concatenate`）：

1. **零拷贝 POSIX 共享内存（`multiprocessing.shared_memory`）**：为每个 shape 进程在初始化时预建定长输入／输出共享内存区，调度进程仅通过 socket 传递短控制消息，消除每窗 400–800 帧 FP32 Mel 与 `[52..104, 2048]` FP32 embedding 的 pickle 序列化及内核管道拷贝；
2. **ORT 预绑定 `IOBinding`**：每个 worker 启动后将共享内存 NumPy 视图封装为 `OrtValue` 并固定绑定至 `mel` 输入与 `audio_embeddings` 输出，稳态前向直接调用 `session.run_with_iobinding(io_binding)`；
3. **`intra_op_num_threads=1`**：由于外层 CPU 仅含轻量 `Split`/`Concat`（400 帧为 0 个），单线程消除 ORT 内部线程池唤醒开销。

## 完整调用配对

固定 6 条开发录音，两轮 AB／BA（第二轮反序），正式计时关闭 profile，基线与候选均在同轮重测且禁用抢占（`enable_preemption="0"`）：

| 每条完整录音 | 同轮重测 `67bc8a7`（pickle + `intra=2`） | 本候选（SHM + `IOBinding` + `intra=1`） |
|---|---:|---:|
| 第一轮均值 | 48.646 ms | 47.265 ms |
| 第二轮均值 | 48.610 ms | 47.206 ms |
| 两轮均值 | 48.628 ms | **47.235 ms** |
| 中位数 | 47.354 ms | 45.776 ms |
| 经验 P95 | 53.588 ms | 52.407 ms |
| `session.run` 外主机／IPC 开销 | 1.485 ms | **0.737 ms**（−50.4%） |

平均减少 **1.393 ms（−2.86%）**，两轮均值分别下降 **2.84%** 与 **2.89%**（均超过预设 2% 门槛），两轮 12 组配对（各 6/6）全部更快，46656 种精确配对重采样 95% 区间为 **[−1.652, −1.184] ms**。相对原始 NPU 原型（318.449 ms）累计提速约 **6.74×**。

四进程顺序启动至就绪的两轮合计均值基本持平（基线 6.541 s vs 候选 **6.595 s**；其中 `session_load` 6.131 vs 6.199 s，未清 OS 缓存）。独立功能 profile 中 `convonly` 17.475 ms、`co_t12` 15.389 ms、`t12_proj` 13.521 ms（主干合计 28.910 ms）、外层 CPU 布局 0.248 ms（`Split` 27 次、`Concat` 27 次，400 帧为 0）、`model_run` 46.739 ms；`session.run` 外主机／IPC／拼接已压至 **0.737 ms**，进一步压缩空间微乎其微。

## 数值一致性与边界

因模型与计算载荷完全不变，全部 **8 个合成输入与 6 条完整开发录音输出均与 `67bc8a7` 100% 逐字节一致**（误差差值严格为 0.0）。对 M2 CPU 与 M4 GPU 的整段相对 L2 均值保持本工程迄今最低的 **0.074802** 与 **0.080232**（`mean_abs` 0.000697 / 0.000739）；历史 800 帧 0.05 合成门槛仍未通过（全零 0.062983、随机 0.102964）。数值可接受性、人工标注下的识别质量及端到端 ASR／FA 流水线收益仍待验证；与 Native Vulkan GPU 的同期四轮配对将在下一独立对照中给出。

## 核验与复现

功能组 36 窗（135 次 XRT）与两轮四格 112 窗（每格 105 次，共 420 次 XRT），合计 148 窗、555 次 XRT 提交与完成；所有 worker 退出码为 0，无残留共享内存或进程。保存证据审计 `controllers/all-20261213T091707Z-22a549`（1.34 秒、退出 0，无新增推理）复核模型哈希未变、SHM+IOBinding 配置、全量字节一致性与统计指标。全程采样树 RSS 峰值约 1.710 GiB，主机最低可用约 20.985 GiB，生产进程、SDK 与驱动未变。完整匿名汇总见 [summary.json](summary.json)。

```bash
# 从服务器项目根目录执行
python3 -B scripts/run_encoder_shm_iobind.py launch --stage all
```
