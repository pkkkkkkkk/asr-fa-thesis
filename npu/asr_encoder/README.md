# M2：同权重表示与 ONNX CPU 对照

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

## 资源与范围

每阶段独立用户服务：4 GiB、禁用swap、2核配额、600秒、禁用core dump。阶段间释放模型，运行前至少8 GiB主机可用内存，运行中保留4 GiB，M1/M2共享任务锁。自己的服务使用唯一名称并在finally清理。既有生产服务仅记录，不启停，不启动另一份llama-server。

CPU是验证后端，当前工作服务于GPU→NPU主线。M2不调用NPU，不修改SDK/驱动/固件，也不证明GPU一致、真实转写质量或加速收益。后续编译先使用静态800帧图，并单独登记精度转换、设备放置、回退和真实执行结果。

接口依据：[ONNX外部数据格式](https://onnx.ai/onnx/repo-docs/ExternalData.html)、[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)。具体版本以运行记录为准。
