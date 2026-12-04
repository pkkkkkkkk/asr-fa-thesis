# ASR Encoder：M2同权重表示与M3受限NPU验证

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

CPU是验证后端，当前工作服务于GPU→NPU主线。M2不调用NPU，不修改SDK/驱动/固件，也不证明GPU一致、真实转写质量或加速收益。后续编译先使用静态800帧图，并单独登记精度转换、设备放置、回退和真实执行结果。

接口依据：[ONNX外部数据格式](https://onnx.ai/onnx/repo-docs/ExternalData.html)、[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)。具体版本以运行记录为准。

## M3：编译与执行可行性

2026-12-04本轮已归档：**整800帧图仍受阻，不是部署完成**。`auto`、`unvectorized`均在FlexML `DataFormat.cpp:1167`中止；同一断言已缩小到不含Transformer的28节点前端。首层Conv＋GELU前缀越过该断言，但在后续AIE硬件资源映射失败。第一层Transformer block可编译并真实执行，输出全部有限且重复稳定，数值却远超冻结门槛。完整记录及后续边界见[进展第5.4–5.5节](../../docs/毕设计划进展.md)。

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

该审计针对本轮故障记录；后续出现新的结果类别或数值定位时，应相应更新审计口径，不能沿用本轮`blocked`结论覆盖新实验。下一轮先缩小28节点前端的格式问题，并单独检查第一层block的数值来源；通过前不进入流水线性能测试。

配置与执行接口：[AMD Ryzen AI 1.9编译与部署](https://ryzenai.docs.amd.com/en/latest/modelrun.html)、[Linux运行条件](https://ryzenai.docs.amd.com/en/latest/linux.html)。本轮实测限定于上述SDK版本、合成输入、形状与图表示。
