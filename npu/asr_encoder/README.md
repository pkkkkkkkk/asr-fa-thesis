# ASR Encoder：同源表示、历史阻塞与后续部署

**ASR 引擎 NPU 桥接、默认同步路径与集成前回归（2026-12-14—15）** 基于 W5 八进程常驻 `midpoint`（100–800 帧），在 `mtmd-npu-bridge.*`、`mtmd.*`、`mtmd-helper.cpp` 及 `llama-server` 中实现了 POSIX SHM + `AF_UNIX` 零拷贝直连桥接（out-of-tree 构建于 `results/build-mtmd-npu/`，原 `engines/llama.cpp/build/`、旧基线 `configs/baseline-gpu.json` 与 8088／8765 生产服务均保持原状）。独立离线审计（[`experiments/encoder-async-prefetch/README.md`](../../experiments/encoder-async-prefetch/README.md)，`45f5ed2`）证实：C++ 桥接 12/12 窗 100% 逐字节复现冻结 `midpoint` 参考；`mtmd_helper_eval_chunks` 端到端 TTFT 较 GPU 降低 **32.5%**（270.33→182.55 ms，24/24）、全流程降 **12.5%–13.8%**，6/6 开发录音转写与 GPU 一致；实机 `llama-server` 服务端 `prompt_ms` 较 GPU 降 **30.4%–33.0%**。鉴于显式跨设备异步预取相对 `npu-sync` 边际收益有限（0–7.6 ms，受统一内存共享 SoC 并发衰减制约），`0d828d0` 已将其默认关闭（按需设置 `MTMD_AUDIO_ASYNC_PREFETCH=1` 启用），默认走无后台线程的 `npu-sync`。随后 H1—H4 与 P4 完成协议 v2 独占共享内存、桥接超时／取消、媒体失败 slot 释放、FA 代次隔离与资源监控退场加固；[P5 默认同步回归](../../experiments/encoder-p5/README.md)（`1d7991f`）通过 25/25 实机 HTTP 全窗长请求（41 窗）与四类故障注入验证。此外，2026-12-15（`770e13b`／`c40e699`）起，毕设默认配置已切换为共用 `llama.cpp` 后端的 `configs/llama-fa.json`（见 [`experiments/fa-llama/README.md`](../../experiments/fa-llama/README.md)，FA 子进程独立运行，沿用自身音频塔而无需继承 ASR 专用 NPU Manifest）。

**midpoint 八窗口（2026-12-14）** 静态模型已覆盖 100 至 800 帧的所有整百窗长，分别输出 13、26、39、52、65、78、91、104 个 2048 维 token。每种形状对应一个常驻进程，主机使用共享内存与 IOBinding，按窗串行调度；同期四轮配对中八进程 `midpoint` 均值 **69.601 ms** 较原生 Vulkan GPU（107.760 ms）提速 **1.548×**（24/24 更快）。

| 阶段 | 实验与入口 |
|---|---|
| [W1](../../experiments/encoder-windows-w1/README.md) | 新四形状主干与动态 M2 对照 |
| [W2](../../experiments/encoder-windows-w2/README.md) | 新四套单 session 模型与逐组件复现 |
| [W3](../../experiments/encoder-windows-w3/README.md) | 八个 worker 常驻与资源检查 |
| [W4](../../experiments/encoder-windows-w4/README.md) | 整段 Mel 分窗、补齐与交错调用 |
| [W5](../../experiments/encoder-windows-w5/README.md) | 全形状 GPU／NPU 配对与数值误差 |

统一入口为 `scripts/run_encoder_windows.py`。W2 依赖 W1 输出，W3 至 W5 各自传入 W2 目录名，原四种窗口依赖 [63778f6 的模型目录](../../experiments/encoder-precision-midpoint/README.md)。详见各阶段 README；模型归档引用本机缓存路径，需保留上游配置。下文保留此前 M2／M3／M3.1 基础导出与历史阻塞诊断的详细说明。

**数值优化（2026-12-13）** 在均衡版上用独立合成场拟合卷积输出校正，在主机补偿并复用原 NPU 载荷。[单主干 global](../../experiments/encoder-precision-spatial/README.md) 对 CPU／GPU 的六条开发录音平均相对 L2 为 0.060385／0.060395。[第十二层合并](../../experiments/encoder-precision-midpoint/README.md) 为 0.057302／0.059274，[末端合并](../../experiments/encoder-precision-dual/README.md) 为 0.055426／0.056200，后两套满足原 800 帧两项合成用例的全部工程上限，分别比各自同期均衡版慢 18.143／34.139 ms。新增 64 个合成窗口平均值下降、最坏值上升，开发批仍有单条录音退化；人工标注识别质量及完整 ASR＋FA 端到端收益待验收。[起点及校准方法](../../experiments/encoder-precision/README.md)

**延迟优化阶段（2026-12-13）** 单模块 NPU Encoder 已完成四阶段提速、去副作用消融及两套主候选的同期四轮 GPU 对照：1）**极限单请求版**（[`67bc8a7`](../../experiments/encoder-lite12/README.md)+[`05bd819`](../../experiments/encoder-shm-iobind/README.md)，`enable_preemption=0`）在[同期四轮配对](../../experiments/encoder-gpu-vs-npu/README.md)（`1121d50`）中以 **46.798 ms** 较原生 Vulkan GPU（110.413 ms）提速 **2.359×**（24/24 更快），启动 6.36 s，开发批相对 CPU／GPU 相对 L2 达该阶段最低 **0.0748／0.0802**；2）**推荐均衡版**（[保留 `lite12`+SHM/`IOBinding` 架构、仅恢复 `enable_preemption=1`](../../experiments/encoder-lite12-preempt/README.md)）在 8 合成／6 真实输出与 `67bc8a7` **100% 逐字节一致**（零精度代价）、启动持平（6.44 s）的前提下，以 +4.00 ms 代价（48.40→52.40 ms）恢复多任务可抢占性，同期四轮对照仍以 **51.742 ms** 较原生 Vulkan GPU（107.130 ms）提速 **2.070×**（24/24 更快，95% 区间 `[2.019×, 2.114×]`）；另[去除 `frontsplit` 消融](../../experiments/encoder-intact-preempt/README.md)（`129c507`）证实退回人工分块 `frontend_100` 反而劣化延迟（60.89 ms）、启动（11.64 s）与相对 L2（0.0925/0.0929）。历史[前端卷积展开与拆分](../../experiments/encoder-frontsplit/README.md)、[VAIML O3 + 禁抢占](../../experiments/encoder-opt3/README.md)、[后两层卷积拓宽](../../experiments/encoder-wider/README.md)、[四层合并](../../experiments/encoder-pairfusion/README.md)、[前端分块](../../experiments/encoder-optcall/README.md)、[历史 GPU/NPU 对照](../../experiments/encoder-call-cost/README.md)、[真实 Mel](../../experiments/encoder-real-mel/README.md)、[调用内部诊断](../../experiments/encoder-latency/README.md)及[数值来源](../../experiments/encoder-error/README.md)继续保留，原 batch8 一次性编译仅作历史边界记录。

## M2：同源计算与 ONNX 导出

从 `/home/aup/work/asr-fa-thesis` 执行：

```bash
python3 scripts/run_encoder_export.py --dry-run
~/work/fa-npu/venv/bin/python -B scripts/check_encoder_export.py
python3 scripts/run_encoder_export.py
```

`--config` 选择工程配置，`--reference` 选择已通过的 M1 运行目录；默认使用最初的 M1 参考。工具核对权重 SHA、M1 数组 SHA、原生工具／引擎签名后逐阶段串行运行，每次新建唯一结果目录以保留前次模型和记录。

### 计算与导出规范

- 直接读取配置 `paths.asr_mmproj` 指向的同一 SFT GGUF，严格检查 398 个张量、形状、F16/F32 类型和模型元数据，仅采用该部署 SFT 权重。
- GGUFReader 的 NumPy 数组已按 GGML 维度反向解释为常规连续布局；卷积保持 `[out,in,mel_kernel,time_kernel]`，偏置展平，线性权重保持 `[out,in]`，ONNX Gemm 使用 `transB=1`。逐张量记录源字节／FP32 字节摘要和转换可逆性。
- 独立 PyTorch eager 表示使用 FP32 运算、Erf GELU、epsilon 来自 GGUF 的 LayerNorm、每 100 帧重置的位置表、24 层窗口内全注意力、post norm 和 1024→1024→2048 投影。GGUF F16 值精确提升至 FP32，保留标准 FP32 算术路径。
- 采用显式图构造生成 ONNX opset17 / IR9 模型，并将权重流式写入外部文件以避免复制大 protobuf。静态 800 帧图与动态整百帧图共享一份外部权重文件，检查器使用 `full_check=True`。
- 误差门槛由 `configs/encoder-export-policy.json` 在比较前冻结，运行目录保存副本及 SHA。对 GGML：最大绝对差 ≤ 1e-3、平均绝对差 ≤ 1e-4、相对 L2 ≤ 5e-3；ONNX 对 eager 分别为 1e-5、1e-6、1e-4。任一项失败即非零退出并保留记录。上述上限专用于 FP32 表示转换的工程校验，识别质量与 NPU 精度容差另行评估。

### 结果与边界

`results/encoder-export/run-<UTC>-<ID>/` 保存：

| 文件 | 内容 |
|---|---|
| `manifest.json` / `policy.json` | 配置、Python 路径、权重／M1／工具／关键引擎源码摘要、冻结门槛、既有进程快照 |
| `eager.json` / `ort.json` | 原始 800 帧零／随机输入的数值比较 |
| `export.json` | 398 项映射、转换证明、图节点／算子、模型文件摘要 |
| `encoder_800.onnx` + `weights.f32` | 静态 `[1,128,800]` → `[104,2048]` FP32 候选；**必须一起保存** |
| `encoder_dynamic.onnx` + 同一 `weights.f32` | CPU 边界对照图；按约定仅接收 100–800 等整百帧窗口输入（非整百或跨窗输入由调用方预先分窗补齐） |
| `boundary-*.json` / `boundary-*.f32` | 原生 GGML、eager、ONNX 的边界窗口、拼接与逐窗口对照 |
| `*-resources.json` / `*.log` / `result.json` | 各阶段实际 cgroup 峰值、OOM、退出码与汇总 |

边界测试使用独立固定种子的合成 Mel，检查 100/101、799/800 及 801 帧。按当前源码先拆最大 800 帧窗，每窗补齐至下一个 100，保留每个补齐块的全部 13 个输出 token（801 帧拆为 800 + 补齐 100，共 117 个 token），保持无 mask 与完整尾块输出语义。每窗与同一引擎的独立原生参考比较，并核验窗口顺序及拼接；测试范围限定于 Mel 接口层。

### M2 资源与范围

每阶段独立用户服务限制为 4 GiB、禁用 swap、2 核配额、600 秒、禁用 core dump。阶段间释放模型，运行前要求至少 8 GiB 主机可用内存，运行中保留 4 GiB，M1／M2 共享任务锁；自有服务使用唯一名称并在 `finally` 清理，运行期间仅记录既有生产服务状态并保持其原状。

CPU 在 M2 中承担导出校验后端角色，服务于 GPU→NPU 迁移主线；M2 保持 SDK、驱动与固件不变，GPU 一致性、真实转写质量与加速收益按后续阶段独立验证。历史 M3 从静态 800 帧图起步，后续各阶段适配按本文顶部记录追溯。

接口依据：[ONNX 外部数据格式](https://onnx.ai/onnx/repo-docs/ExternalData.html)、[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)。具体版本以运行记录为准。

## M3：历史首轮编译与执行可行性（2026-12-04 归档）

2026-12-04 首轮（`08a372e`）已归档：**当时整 800 帧图编译受阻**。两种布局触发格式断言，首轮缩小到 28 节点前端；第一层 block 可执行但数值失败。随后 M3.1 进一步缩小到 24 节点前缀，并取得无 SFT 的宽 Gemm 缺半输出复现，见下文及[历史进展快照第 5.4–5.6 节](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/8aba4f888c5407ddcb580bf47d007c510e9f73f5/docs/%E6%AF%95%E8%AE%BE%E8%AE%A1%E5%88%92%E8%BF%9B%E5%B1%95.md)（最新版进展对应第 3.1 节）。

工程根目录入口：

```bash
python3 -B scripts/run_encoder_npu.py compile --dry-run
~/work/fa-npu/venv/bin/python -B scripts/check_encoder_npu.py
python3 -B scripts/run_encoder_npu.py preflight
python3 -B scripts/run_encoder_npu.py compile
# 仅在有明确布局假设时使用（该配置在 M3 已验证失败）
python3 -B scripts/run_encoder_npu.py compile --data-storage unvectorized
```

`--config` 选择工程配置，`--export-dir` 选择已通过的 M2 目录；默认复用 M2 原始导出产物。入口核对原 GGUF、M1 数组、M2 结果／来源源码、静态 ONNX 及外部权重摘要，取得共享任务锁后启动 SDK，每次生成唯一 `results/encoder-npu/run-*` 目录以保留历史结果。

仅在定位明确阻塞时生成诊断图：

```bash
# 9 节点首层卷积前缀，及 CPU 逐位相同的 rank-one 常量变体
python3 -B scripts/run_encoder_npu.py prepare
# 28 节点完整前端、首层 Transformer block 及其 rank-one 常量变体
python3 -B scripts/run_encoder_npu.py prepare-block
# 选择上述输出目录内的一个 model.onnx，串行编译与执行
python3 -B scripts/run_encoder_npu.py compile --model /absolute/diagnostic/model.onnx
```

小图只嵌入其所需权重，保留原节点和合成输入／CPU 输出摘要；前端输出为 block 的参考输入，M1 Mel 为源输入。广播变体先经 CPU 逐位一致检查；M3 仅编译原始标量版本，一维常量变体留在准备目录作待测诊断资产。卷积前缀输出约 46.875 MiB，仅用于阻塞定位。

### 资源及通过条件

M3 每任务限制为 6 GiB、无 swap、2 核等效配额、600 秒；启动要求至少 10 GiB 主机可用内存，运行保留 4 GiB。唯一用户服务在 `finally` 清理并禁用 core dump，单任务独立运行，保持文本模型、FA、生产服务及共享 SDK／驱动／固件原状。工程激活脚本优先加载匹配的本地 XRT，避免 SDK coreutil shim 让 `xrt-smi` 查找错误路径。

`configs/encoder-npu-policy.json` 在首次 NPU 比较前冻结数值门槛：max abs 0.02、mean abs 0.002、relative L2 0.05，形状一致且全部有限。上述上限专用于合成输入可行性工程检查，独立于 M2 FP32 门槛及最终识别质量验收；设备内部 BF16 转换以编译记录为准。

worker 拒绝 ORT 自动 CPU-only 重试，同时保留 VitisAI 与 CPU provider 以记录正常分区。BF16 算子分配标签为 `VAIML`，INT8 示例常为 `NPU`，两者原始计数分别保存。实际执行通过须由分配报告、真实 `session.run`、ORT VitisAI kernel profile、XRT 提交／完成记录及数值检查共同确认。

`npu_compiled`、`npu_executed` 及 `numerical_gate_passed` 分别表示证据层次。M3 首层 block 两种布局均真实执行 8 次但数值失败，整个验证任务退出 1；整图编译任务为 SIGABRT，所有失败状态均按原始退出码如实保留。

### 证据及独立审计

运行目录保留命令、策略副本、来源／输入／模型摘要、完整 `job.log`、`worker.json`、`result.json`、`resources.json`、XRT 记录、编译缓存与 context、ORT profile 和输出。后期入口还保存 `sources/` 快照，峰值以实际 cgroup `memory.peak` 为准；所有运行产物保留在服务器忽略目录。

M3 独立审计为 `results/encoder-npu/run-20261204T054930Z-3ba5bf11/audit.json`，核对此前 13 个任务及全部 12 份已测 block 输出（无新增推理）。`passed_saved_evidence_audit` 表示记录核验通过，该轮整图可行性结论保持 `blocked`。审计保留初次 ONNX 硬链接准备失败和初次 BF16 报告标签误判，两项均属早期工具解析缺陷且已修正。再次检查已有记录可运行：

```bash
python3 -B scripts/run_encoder_npu.py verify
```

该审计专用于首轮无 study 标识的记录；命名 study 均按各自实测结果独立审计。

配置与执行接口：[AMD Ryzen AI 1.9 编译与部署](https://ryzenai.docs.amd.com/en/latest/modelrun.html)、[Linux 运行条件](https://ryzenai.docs.amd.com/en/latest/linux.html)。M3 实测限定于上述 SDK 版本、合成输入、形状与图表示。

## M3.1：历史边界与独立矩阵诊断（2026-12-04 归档）

研究标识 `m3-boundary-20261204` 的既有结果已完整保留，后续实验直接复用结论即可（详见《毕设计划进展》第 3.1 节）：

- 24 节点无位置编码前缀仍复现格式断言；三层卷积栈与卷积后尾段分开时越过该断言，线索指向卷积布局接入 `conv_out` 的边界。卷积栈随后 AIE 映射失败，尾段可执行但数值错误，两者均不具备直接部署条件。
- 原始 Q Gemm、预转置权重与 MatMul＋Add 的 NPU 输出一致，大误差无需注意力即可复现；常规 CPU BF16 舍入模拟（有限覆盖范围）无法解释该误差幅度。
- 无 SFT 参数的单 Gemm `Y=X·I+0`：`[128,128]` 对照完全通过；`[128,1024]` 模式输入前 512 列正确、后 512 列全零，相对 L2 约 0.707089（输入为可由 BF16 精确表示的整数／64）。该历史诊断限定于已测宽度，未进一步分离底层编译、运行时与缓冲根因。

`npu/asr_encoder/boundary_probes.py` 负责 CPU 准备与独立证据审计。每个准备阶段先过 CPU 对照；`compile --model` 沿用 6 GiB／2 核／600 秒及原 NPU 门槛。所有阶段使用 `--study`，来源、命令、源码快照和结果均写入唯一目录。

| 准备阶段 | 依赖与产物 |
|---|---|
| `prepare-boundaries` | M1/M2；CPU 中间张量、位置处理、首层 LayerNorm/Q 投影及尾段 |
| `prepare-refine` | 同 study 的边界准备及已执行 Q；转置／偏置反事实、等价 Q 表示及 `conv_out` 候选 |
| `prepare-precision` | 同 study 的边界准备及已执行 Q；CPU BF16 舍入模拟、卷积栈及 24 节点前缀 |
| `prepare-controls` | 同 study 的边界准备及已执行 Q；同形状单位矩阵、完整偏置候选 |
| `prepare-alignment` | 同 study 的已执行单位矩阵；仅将 104 行补到 128 行的对照 |
| `prepare-portable` | 生成 128 列／1024 列独立单位矩阵和纯模式输入（脱离 SFT 权重值）；通用入口仍核对项目既有资产 |

例如仅为新假设准备独立控制，以及审计已有研究：

```bash
python3 -B scripts/run_encoder_npu.py prepare-portable --study new-explicit-hypothesis
python3 -B scripts/run_encoder_npu.py compile --study new-explicit-hypothesis --model /absolute/prepared/model.onnx
python3 -B scripts/run_encoder_npu.py verify-boundaries --study m3-boundary-20261204
```

已生成但未编译的 `conv-out-original`、`conv-out-zero-bias`、`q-full-bias` 均单列记录。独立审计 `run-20261204T090728Z-95635be7/boundary-audit.json` 核验 19 个任务、11 个真实执行图、66 份测量输出及源码／数组摘要（无新增推理），仅将小单位矩阵记为通过并完整保留其余失败状态。

上述为 M3.1 当轮的历史诊断边界。后续矩阵与卷积改写、单 session、八窗口及 ASR 引擎桥接接入均按本文顶部的新阶段记录追溯。
