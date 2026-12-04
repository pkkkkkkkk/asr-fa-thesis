# M1：ASR 单窗口 CPU 参考

从毕设工程根目录执行：

```bash
python3 scripts/run_encoder_reference.py --dry-run
python3 scripts/run_encoder_reference.py --build-only
python3 scripts/check_encoder_reference.py
python3 scripts/run_encoder_reference.py
```

默认读取 `configs/baseline-gpu.json` 的 `paths.asr_mmproj`，可用 `--config` 选择配置。只加载音频塔，`use_gpu=false`，不加载 ASR 文本权重或 FA，不启动 HTTP 服务或第二个 llama-server，不读取录音、转写。

## 输入与输出

- 固定输入为 C 连续的 `[1,128,800]` F32，小端序，索引 `mel_bin*800+frame`。
- 两个输入：全零；xorshift32，seed 默认 `20261204`。每元素更新无符号 32 位状态（左移13、右移17、左移5），取 `((state>>8)-2^23)*2^-26`，范围 `[-0.125,0.125)`。该构造的整数转 F32 和二次幂缩放可精确复现。
- 直接调用现有 clip 图，一类输入预热1次、测量3次。输出应为 `[104,2048]` F32。
- 要求输出全有限、同输入三次逐位相同；否则返回非零状态并保留失败记录。只支持完整800帧窗，未覆盖尾窗和跨窗语义。

结果按唯一运行目录保存在 `results/encoder-reference/run-<UTC时间>-<随机ID>/`：

| 文件 | 内容 |
|---|---|
| `result.json` | 权重、程序、动态库、源码摘要，设备分配，输入输出与重复差异，原服务进程快照 |
| `resources.json` | 实际 cgroup 限额、峰值、OOM计数、主机可用内存和退出码 |
| `native/native.json` | 原生前向结果，加载、预热和每次完整调用墙钟 |
| `native/{zero,random}.input.f32` | 合成输入，无文件头；dtype和shape由JSON说明 |
| `native/{zero,random}.output.f32` | 首次测量的参考embedding，不是转写或时间戳 |
| `native.log` / `job.log` | 原生库和任务运行日志 |

所有数组摘要在 `result.json` 登记；不覆盖旧运行目录，`results/` 被 Git 忽略。后续比较可按小端 F32 读取输入并 reshape 为 `[1,128,800]`，输出 reshape 为 `[104,2048]`。

## 资源、设备与复现边界

构建与运行均在独立用户服务中限制为4 GiB内存、2核CPU配额、禁用cgroup swap、600秒。计算线程为2；运行前要求至少8 GiB可用内存，运行中保留至少4 GiB主机可用量。任务锁防止本工具重复运行；退出清理仅针对本次创建的唯一服务。

已有生产服务可被记录为共享主机背景，但本工具不会启停或修改它们。出现多个已有 llama-server 时拒绝运行。CPU-only音频塔参考不是额外的完整ASR服务；不得借此启动第二个文本模型、生产重启或无限压测。

设备证据来自强制 `use_gpu=false` 的 clip 上下文和模型/计算缓冲分配表。该上下文的 scheduler 仅接收CPU backend。动态库可能依赖Vulkan以支持其他路径，不能用 `ldd` 中出现Vulkan判断本任务在GPU执行；未采集独立GPU trace。

模型SHA校验先于加载，会预热文件缓存；共享主机、CPU配额和图内框架开销都会影响耗时。记录不是冷启动、GPU/NPU加速比或完整流水线性能结论。

工具使用当前引擎的**内部** `clip.h` C++接口，须与同版本头文件和动态库配套。运行前检查构建时登记的头文件、库和程序摘要；发生变化后先重新构建本工具，并核对引擎自身的构建来源。它不会重新编译或更改引擎图。

`--generate-only` 是原生工具的无模型模式；检查脚本使用它独立核对输入字节和固定seed规范，并确认非法799帧参数在初始化前被拒绝。这个CLI拒绝检查不是799帧模型前向验证。

M1为后续GPU→NPU适配建立数值参考，CPU在这里是参考后端；它不表示已开展CPU特征提取等任务迁移。通过M1不证明与GPU/ONNX/NPU一致，不证明真实识别质量或端到端收益。
