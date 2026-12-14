# ASR Encoder：同源表示、历史阻塞与后续部署

**跨设备异步预取接入 `libmtmd` 与 `llama-server`（2026-12-14）** 以 W5 八进程常驻 `midpoint` 为起点，在 `mtmd-npu-bridge.*`、`mtmd.*`、`mtmd-helper.cpp` 及 `llama-server`（`server-common.cpp` / `server-context.cpp`）实现了 POSIX SHM + `AF_UNIX` 直连桥接与单槽双缓冲跨设备前瞻预取（out-of-tree 构建于 `results/build-mtmd-npu/`，原基线 `engines/llama.cpp/build/` 与默认部署均保持不变；鉴于实测增量收益有限，`MTMD_AUDIO_ASYNC_PREFETCH` 默认关闭、按需显式 `=1` 开启，默认走无后台线程的 `npu-sync`）。经独立离线审计（[`experiments/encoder-async-prefetch/README.md`](../../experiments/encoder-async-prefetch/README.md)）：6 条开发录音（12 窗）C++ 桥接输出与冻结 `midpoint` 参考 100% 逐字节一致；`mtmd_helper_eval_chunks` 端到端 TTFT 由 `270.33 ms`（GPU）降至 `182.70 ms`（`−32.42%`，24/24 更快），全流程 ASR 由 `677.84 ms` 降至 `584.66 ms`（`−13.75%`，24/24 更快），6/6 开发录音转写与 GPU 一致；实机 `llama-server` HTTP 接口上 `npu-async` 实现 26/26（100%）预取命中，服务端 `prompt_ms` 由 `292.48 ms`（GPU）降至 `195.84 ms`（`−33.04%`，12/12），并较 `npu-sync`（`203.44 ms`）再降 `−7.60 ms`（95% CI `[-10.73, -4.56] ms`，10/12）；合成 1–4 窗扩展与纯串行 `npu-serial` 分解表明，设备迁移贡献主要提速，显式异步预取在 3–4 窗隐藏 29.6%–48.5% NPU 耗时，同时揭示了共享 SoC 并发衰减现象。

**midpoint 八窗口（2026-12-14）** 静态模型已覆盖 100 至 800 帧的所有整百窗长，分别输出 13、26、39、52、65、78、91、104 个 2048 维 token。每种形状一个常驻进程，主机使用共享内存和 IOBinding。八个进程在独立 Encoder 测试中同时就绪，按窗串行调度。没有切换默认流水线。

| 阶段 | 实验与入口 |
|---|---|
| [W1](../../experiments/encoder-windows-w1/README.md) | 新四形状主干与动态 M2 对照 |
| [W2](../../experiments/encoder-windows-w2/README.md) | 新四套单 session 模型与逐组件复现 |
| [W3](../../experiments/encoder-windows-w3/README.md) | 八个 worker 常驻与资源检查 |
| [W4](../../experiments/encoder-windows-w4/README.md) | 整段 Mel 分窗、补齐与交错调用 |
| [W5](../../experiments/encoder-windows-w5/README.md) | 全形状 GPU／NPU 配对与数值误差 |

统一入口为 `scripts/run_encoder_windows.py`。W2 依赖 W1 输出，W3 至 W5 各自传 W2 目录名，原四种窗口依赖 [63778f6 的模型目录](../../experiments/encoder-precision-midpoint/README.md)。详见各阶段 README。模型归档引用本机缓存路径，需保留上游配置。下文描述此前四窗口研究的范围。

**数值优化（2026-12-13）** 在均衡版上用独立合成场拟合卷积输出校正，在主机补偿、复用原 NPU 载荷。[单主干 global](../../experiments/encoder-precision-spatial/README.md) 对 CPU／GPU 的六条开发录音平均相对 L2 为 0.060385／0.060395。[第十二层合并](../../experiments/encoder-precision-midpoint/README.md) 为 0.057302／0.059274，[末端合并](../../experiments/encoder-precision-dual/README.md) 为 0.055426／0.056200，后两套满足原 800 帧两项合成用例的全部工程上限，分别比各自同期均衡版慢 18.143／34.139 ms。新增 64 个合成窗口平均值下降、最坏值上升，仍有真实录音退化。保持实验候选和原默认部署，数值接受、人工识别质量及端到端收益未验收。[起点及校准方法](../../experiments/encoder-precision/README.md)

延迟阶段（2026-12-13）：单模块 NPU Encoder 已完成四阶段提速、去副作用消融及两套主候选的同期四轮 GPU 对照：1）**极限单请求版**（[`67bc8a7`](../../experiments/encoder-lite12/README.md)+[`05bd819`](../../experiments/encoder-shm-iobind/README.md)，`enable_preemption=0`）在[同期四轮配对](../../experiments/encoder-gpu-vs-npu/README.md)（`1121d50`）中以 **46.798 ms** 较原生 Vulkan GPU（110.413 ms）提速 **2.359×**（24/24 更快），启动 6.36 s，相对 CPU／GPU 相对 L2 达该阶段最低 **0.0748／0.0802**；2）**推荐均衡版**（[保留 `lite12`+SHM/`IOBinding` 架构、仅恢复 `enable_preemption=1`](../../experiments/encoder-lite12-preempt/README.md)）在 8 合成／6 真实输出与 `67bc8a7` **100% 逐字节一致**（零精度代价）、启动持平（6.44 s）的前提下，以仅 +4.00 ms 代价（48.40→52.40 ms）彻底恢复多任务可抢占性，同期四轮对照仍以 **51.742 ms** 较原生 Vulkan GPU（107.130 ms）提速 **2.070×**（24/24 更快，95% 区间 `[2.019×, 2.114×]`）；另[去除 `frontsplit` 消融](../../experiments/encoder-intact-preempt/README.md)（`129c507`）证实退回人工分块 `frontend_100` 反而劣化延迟（60.89 ms）、启动（11.64 s）与相对 L2（0.0925/0.0929）。保留全部实验候选与原默认部署；这两套原始候选的 800 帧合成门槛、数值可接受性、人工标注识别质量及完整 ASR／FA 端到端协同收益仍待后续验收。历史[前端卷积展开与拆分](../../experiments/encoder-frontsplit/README.md)、[VAIML O3 + 禁抢占](../../experiments/encoder-opt3/README.md)、[后两层卷积拓宽](../../experiments/encoder-wider/README.md)、[四层合并](../../experiments/encoder-pairfusion/README.md)、[前端分块](../../experiments/encoder-optcall/README.md)、[历史 GPU/NPU 对照](../../experiments/encoder-call-cost/README.md)、[真实Mel](../../experiments/encoder-real-mel/README.md)、[调用内部诊断](../../experiments/encoder-latency/README.md)及[数值来源](../../experiments/encoder-error/README.md)继续保留，原batch8一次性编译仍非前置条件。

从 `/home/aup/work/asr-fa-thesis` 执行：

```bash
python3 scripts/run_encoder_export.py --dry-run
~/work/fa-npu/venv/bin/python -B scripts/check_encoder_export.py
python3 scripts/run_encoder_export.py
```

`--config` 选择工程配置，`--reference` 选择已通过的 M1 运行目录；默认使用最初的 M1 参考。工具核对权重 SHA、M1 数组 SHA、原生工具/引擎签名，再逐阶段串行运行。每次新建唯一结果目录，不覆盖前次模型和记录。

## 计算与导出

- 直接读取配置 `paths.asr_mmproj` 指向的同一 SFT GGUF，严格检查 398 个张量、形状、F16/F32 类型和模型元数据。没有加载官方 FA/BF16 checkpoint。
- GGUFReader 的 NumPy 数组已按 GGML 维度反向解释为常规连续布局；卷积保持 `[out,in,mel_kernel,time_kernel]`，偏置展平，线性权重保持 `[out,in]`，ONNX Gemm 使用 `transB=1`。逐张量记录源字节/FP32 字节摘要和转换可逆性。
- 独立 PyTorch eager 表示使用 FP32 运算、Erf GELU、epsilon 来自 GGUF 的 LayerNorm、每100帧重置的位置表、24层窗口内全注意力、post norm 和1024→1024→2048投影。GGUF F16值精确提升至FP32；不模拟 GGML 内核中的激活取整。
- 显式构造 ONNX opset17 / IR9 图，而非依赖 Torch tracing。权重流式写入外部文件，避免复制大 protobuf。静态800帧图和动态整百帧图共享一个外部权重文件；检查器使用 `full_check=True`。
- 误差门槛由 `configs/encoder-export-policy.json` 在比较前冻结，运行目录保存副本及 SHA。对 GGML：最大绝对差≤1e-3、平均绝对差≤1e-4、相对L2≤5e-3；ONNX 对 eager 分别为1e-5、1e-6、1e-4。任何一项失败则非零退出，保留记录。它们是当前FP32表示转换的工程门槛，不是识别质量或未来NPU量化容差。

## 结果与边界

`results/encoder-export/run-<UTC>-<ID>/` 保存：

| 文件 | 内容 |
|---|---|
| `manifest.json` / `policy.json` | 配置、Python路径、权重/M1/工具/关键引擎源码摘要、冻结门槛、既有进程快照 |
| `eager.json` / `ort.json` | 原始800帧零/随机输入的数值比较 |
| `export.json` | 398项映射、转换证明、图节点/算子、模型文件摘要 |
| `encoder_800.onnx` + `weights.f32` | 静态 `[1,128,800]` → `[104,2048]` FP32候选；**必须一起保存** |
| `encoder_dynamic.onnx` + 同一 `weights.f32` | CPU边界对照图；只按约定传入100、200、800等整百帧窗口，不能直接传799或跨窗801 |
| `boundary-*.json` / `boundary-*.f32` | 原生GGML、eager、ONNX的边界窗口、拼接与逐窗口对照 |
| `*-resources.json` / `*.log` / `result.json` | 各阶段实际cgroup峰值、OOM、退出码与汇总 |

边界测试使用独立固定种子的合成 Mel，检查100/101、799/800及801帧。按当前源码先拆最大800帧窗，每窗补到下一个100，保留每个补齐块的全部13个输出token；801帧为800+补齐100，共117个token。没有另加mask或尾块裁剪。每窗与同一引擎的独立原生参考比较，并检查窗口顺序及拼接。它覆盖Mel接口，不覆盖WAV/STFT、音频归一化或完整识别。

## M2资源与范围

每阶段独立用户服务：4 GiB、禁用swap、2核配额、600秒、禁用core dump。阶段间释放模型，运行前至少8 GiB主机可用内存，运行中保留4 GiB，M1/M2共享任务锁。自己的服务使用唯一名称并在finally清理。既有生产服务仅记录，不启停，不启动另一份llama-server。

CPU是验证后端，当前工作服务于GPU→NPU主线。M2不调用NPU，不修改SDK/驱动/固件，也不证明GPU一致、真实转写质量或加速收益。历史M3从静态800帧图开始；后续重新适配按本文顶部的新阶段记录追溯，精度转换、设备放置、回退和真实执行仍分别登记。

接口依据：[ONNX外部数据格式](https://onnx.ai/onnx/repo-docs/ExternalData.html)、[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)。具体版本以运行记录为准。

## M3：编译与执行可行性

2026-12-04首轮（`08a372e`）已归档：**整800帧图仍受阻，不是部署完成**。两种布局触发格式断言，首轮缩小到28节点前端；第一层block可执行但数值失败。随后M3.1进一步缩小到24节点前缀，并取得无SFT的宽Gemm缺半输出复现，见下文及[历史进展第5.4–5.6节](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/8aba4f888c5407ddcb580bf47d007c510e9f73f5/docs/%E6%AF%95%E8%AE%BE%E8%AE%A1%E5%88%92%E8%BF%9B%E5%B1%95.md)。

工程根目录入口：

```bash
python3 -B scripts/run_encoder_npu.py compile --dry-run
~/work/fa-npu/venv/bin/python -B scripts/check_encoder_npu.py
python3 -B scripts/run_encoder_npu.py preflight
python3 -B scripts/run_encoder_npu.py compile
# 有明确布局假设时使用；本轮已验证失败，不要无依据重复整图编译
python3 -B scripts/run_encoder_npu.py compile --data-storage unvectorized
```

`--config`选择工程配置，`--export-dir`选择已经通过的M2目录；默认复用第5.3节原始产物。入口核对原GGUF、M1数组、M2结果／来源源码、静态ONNX及外部权重摘要，取得共享任务锁后才启动SDK。每次生成唯一`results/encoder-npu/run-*`，不会覆盖旧结果。

仅在明确阻塞后生成诊断图：

```bash
# 9节点首层卷积前缀，及CPU逐位相同的rank-one常量变体
python3 -B scripts/run_encoder_npu.py prepare
# 28节点完整前端、首层Transformer block及其rank-one常量变体
python3 -B scripts/run_encoder_npu.py prepare-block
# 选择上述输出目录内的一个model.onnx，串行编译与执行
python3 -B scripts/run_encoder_npu.py compile --model /absolute/diagnostic/model.onnx
```

小图只嵌入其所需权重，保留原节点和合成输入／CPU输出摘要。前端输出为block的参考输入；M1 Mel仍为来源。广播变体必须先通过CPU逐位一致检查。本轮只编译原始标量版本，一维常量变体尚未进行NPU验证；生成文件不表示已经执行。卷积前缀输出约46.875 MiB，只用于诊断，不能据此认定适合作迁移边界。

### 资源及通过条件

M3每任务6 GiB、无swap、2核等效配额、600秒；启动至少10 GiB主机可用内存，运行保留4 GiB。唯一用户服务在finally清理，禁止core dump；不启动文本模型或FA，不启停生产服务，不改共享SDK、驱动或固件。工程激活脚本优先加载匹配的本地XRT，避免SDK coreutil shim让`xrt-smi`查找错误路径。

`configs/encoder-npu-policy.json`在首次NPU比较前冻结数值门槛：max abs 0.02、mean abs 0.002、relative L2 0.05，形状一致且全部有限。它们是合成输入的可行性工程门槛，不是识别质量验收，也不是M2的FP32门槛。设备内部BF16转换以编译记录为准。

worker拒绝ORT自动CPU-only重试；同时保留VitisAI与CPU provider以记录正常分区。BF16算子分配标签是`VAIML`，INT8示例常为`NPU`，两者原始计数分别保存。通过要求包含分配报告、真实`session.run`、ORT VitisAI kernel profile及数值门槛；保存XRT context及提交／完成记录辅助确认。`Actually running on NPU`日志、provider存在、编译中间文件或preliminary summary不能替代真实执行和正确输出。

`npu_compiled`、`npu_executed`及`numerical_gate_passed`分别表示证据层次。当前block两种布局均真实执行8次，但数值失败，整个验证任务退出1；整图编译任务为SIGABRT。失败状态不能改成通过。

### 证据及独立审计

运行目录保留命令、策略副本、来源／输入／模型摘要、完整`job.log`、`worker.json`、`result.json`、`resources.json`、XRT记录、编译缓存与context、ORT profile和输出。后期入口还保存`sources/`快照；峰值以实际cgroup `memory.peak`为准。所有运行产物保留服务器并由Git忽略。

本轮独立审计为`results/encoder-npu/run-20261204T054930Z-3ba5bf11/audit.json`，核对此前13个任务及全部12份已测block输出，没有新增推理。`passed_saved_evidence_audit`只表示记录核验通过；整图可行性仍为`blocked`。审计保留初次ONNX硬链接准备失败和初次BF16报告标签误判，两项工具问题均已修正，不能归为模型不支持。再次检查已有记录可运行：

```bash
python3 -B scripts/run_encoder_npu.py verify
```

该审计保留首轮无study标识的记录；命名study单独审计，不能沿用旧`blocked`结论覆盖新实验。通过代表性模型计算验证前，不进入流水线性能测试。

配置与执行接口：[AMD Ryzen AI 1.9编译与部署](https://ryzenai.docs.amd.com/en/latest/modelrun.html)、[Linux运行条件](https://ryzenai.docs.amd.com/en/latest/linux.html)。本轮实测限定于上述SDK版本、合成输入、形状与图表示。

## M3.1：边界与独立矩阵诊断

研究标识`m3-boundary-20261204`的既有结果已经保留，**不必重跑整模型或整套诊断**。结论与全部运行目录见进展第5.5节：

- 24节点无位置编码前缀仍复现格式断言；三层卷积栈、卷积后尾段分开时越过该断言，线索在卷积布局接入conv_out的边界。卷积栈随后AIE映射失败，尾段可执行但数值错误，两者均非可用候选。
- 原始Q Gemm、预转置权重与MatMul＋Add的NPU输出相同；大误差不需要注意力就能复现。CPU BF16舍入模拟不足以解释其幅度，模拟范围也不覆盖所有硬件累加行为。
- 无SFT参数的单Gemm `Y=X·I+0`：`[128,128]`对照完全通过；`[128,1024]`模式输入前512列正确、后512列全零，相对L2约0.707089。输入为可由BF16精确表示的整数/64。当前未分离编译器、运行时、缓冲与输出拼装的根因，也未验证全部宽度。

`npu/asr_encoder/boundary_probes.py`负责CPU准备与独立证据审计。每个准备阶段先过CPU对照；`compile --model`沿用6 GiB/2核/600秒及原NPU门槛。所有阶段使用`--study`，来源、命令、源码快照和结果仍写入唯一目录。

| 准备阶段 | 依赖与产物 |
|---|---|
| `prepare-boundaries` | M1/M2；CPU中间张量、位置处理、首层LayerNorm/Q投影及尾段 |
| `prepare-refine` | 同study的边界准备及已执行Q；转置／偏置反事实、等价Q表示及conv_out候选 |
| `prepare-precision` | 同study的边界准备及已执行Q；CPU BF16舍入模拟、卷积栈及24节点前缀 |
| `prepare-controls` | 同study的边界准备及已执行Q；同形状单位矩阵、完整偏置候选 |
| `prepare-alignment` | 同study的已执行单位矩阵；仅将104行补到128行的对照 |
| `prepare-portable` | 生成128列／1024列独立单位矩阵和纯模式输入，不读取SFT值；通用入口仍核对项目既有资产 |

例如只为新假设准备独立控制，以及审计已有研究：

```bash
python3 -B scripts/run_encoder_npu.py prepare-portable --study new-explicit-hypothesis
python3 -B scripts/run_encoder_npu.py compile --study new-explicit-hypothesis --model /absolute/prepared/model.onnx
python3 -B scripts/run_encoder_npu.py verify-boundaries --study m3-boundary-20261204
```

准备不等于NPU验证：本轮生成的`conv-out-original`、`conv-out-zero-bias`、`q-full-bias`尚未编译。独立审计`run-20261204T090728Z-95635be7/boundary-audit.json`核验19个任务、11个真实执行图、66份测量输出及源码／数组摘要，无新增推理；只把小单位矩阵记为通过，不覆盖失败状态。

上述为M3.1当轮的历史诊断边界。后续矩阵与卷积改写、单session及真实Mel执行结果按本文顶部的新阶段记录追溯；小矩阵控制和完整模型的证据分别登记。
