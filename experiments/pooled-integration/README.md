# pooled 接入与 AISHELL-1 开发集验证

下列记录均使用第五章 `pooled` 的八个静态窗长模型。原始工件保存在服务器的 `results/pooled-integration/`。所有公开数据仅含汇总或合成输入的检查摘要。

| 阶段 | 可复核证据 | 结果 |
|---|---|---|
| 模型接入 | [模型摘要](packages.json) | 8 组 ONNX 与上下文，16 个文件。每窗预期 XRT 命令数依次为 3、4、3、3、4、4、4、4 |
| Gate B | [桥接结果](parity.json) | 60 条、75 窗，同步和异步均与 pooled W5 逐字节一致 |
| P5 修复前 | [重复输入检查](p5.json) | 25 次同步调用均成功。100 帧合成输入首次和重复请求的文本不一致，保留未通过结论 |
| P5 修复后 | [KV 回归](kv-regression.json) | 25 次同步请求、41 窗。100 和 1000 帧重复输出一致，异步命中 2/2 窗，20 条真实语音三次转写均一致 |
| ASR＋FA 修复前 | [质量汇总](quality.json)和[分组结果](quality-groups.json) | 300 条，CER 8.985%（446/4,964），整句正确 173 条，触顶 0 次，早停 0 次 |

## 请求间 KV 数据隔离

[修复构建脚本](../../scripts/build_pooled_kv.py)只在独立目录 `results/pooled-integration/kv-bin` 编译并链接 ASR 侧的 `libllama.so.0`。沿用原可执行文件及其余动态库。原始库和 `midpoint` 入口保持不变。当前验证范围为单 slot、关闭 prompt 缓存、独立 KV 流、非转置 V 的默认 Vulkan ASR 路径。仅在移除整条序列时清零该流此前占用的 K/V 行，保留部分截断原行为。该构建不适用于共享 KV 流或转置 V。未测并发性能和清零开销。

- `llama_kv_cache::seq_rm` 释放位置，原缓冲区保留旧数值。原始 100 帧合成音三次均从零缓存、相同提示和编码结果开始，得分第 4 步发生翻转。普通预热、关闭图复用、启用 DRY 和早停均未消除文本差异。关闭 Flash Attention 后文本相同，但候选得分仍有变化。清零单槽 KV 的诊断对照与正式修复均使三次前两名和所记录的得分逐步一致。未确定底层算子如何受无效位置影响。
- [诊断脚本](../../scripts/check_pooled_cold.py)用原始二进制做冷、热对照，`--isolate` 单独检查 KV 全清零与计算开关，`--fixed` 使用修复构建。分数探针只在隔离服务的合成输入上加载。证据中每行分数依次为前两名的 token ID 与得分、非有限值数。实际 P5、真实录音与完整流水线均未加载探针。
- 首轮真实语音每人一条，每条重启 ASR 后连续调用三次，NPU 保持常驻。受影响的同一条录音由 0、1、1 个错误变为 0、0、0。第 8 章历史 300 条中对应 20 条的规范化结果与修复后均一致。不同请求顺序可产生不同结果，不能将这次对照外推为 300 条总体 CER 的改善幅度。
- 启动实验时，已有 `kv-bin` 目录直接复用。若缺少构建，在原构建环境中运行 `python3 -B scripts/build_pooled_kv.py --build`。指定 `--variant pooled` 的 P5 入口和 `npu_variant='pooled'` 的流水线加载该库并核验进程映射。原历史实验保留在各自目录，`--audit` 对旧结果仍只读。

## 质量测量与对照

正式记录为 `quality-20261227T052813Z`。早先中断的 `quality-20261227T025938Z` 已保留，首批请求文件为 0 字节，未计入结果。使用固定的 AISHELL-1 Test 开发集，20 位说话人各 15 条，按种子 20261217 打乱。每条仅有一份正式结果。没有使用独立终测的 1,000 条录音。

- 仅测 `pooled` 同步路径，ASR 文本侧与 FA 在 GPU 上，单 slot，开启 DRY 和重复早停。共 23 批各 13 条，末批 1 条。每批另有 2 条合成预热，逐条同步落盘，调用后暂停 1 秒，批间等待 2 秒。延迟与 RTF 使用客户端计时，排除启动、预热和暂停。
- 复用 `results/aishell-pipeline/dry-full01` 的 GPU 与 `midpoint` 两组仅开 DRY 的原始转写。已核对模型、原生二进制、音频摘要及 ASR 命令。历史转写早停回放依据见[进展文档第 8.3 节](../../docs/毕设计划进展.md)。仅将其用于同录音质量对照，不能据此提供同期耗时差或消除配置与批次差异。
- 对参考与转写做 NFKC、大小写折叠并去除空白及 Unicode 标点。编辑距离采用动态规划与位向量算法交叉核对。CER 差按说话人整组有放回重采样 10,000 次，种子 20261217，报告描述性 95% 区间。每个子集按各自参考字符总数计算 CER。历史触顶 5 条取自原双关轮两端触顶录音的并集，与双窗分层有重叠。早期双关轮的中断记录使用其原有补齐数据，复核合并后的 600 个键和 8 次触顶。
- 正式语音 378 窗，另有 48 条合成预热共 72 窗，合计 450 窗。计入每批每种窗长各一次的 worker 预热，共 642 次调用和 2,367 条 XRT 命令。24 批均检查进程退出、共享内存、Socket 和 XRT 清理。采样进程树 RSS 峰值 3211.8 MiB，主机最低可用内存 19.128 GiB。
- FA 边界检查只验证时间顺序与录音范围。该集合没有人工时间边界真值。识别质量结果不能替代 P5 的重复输入一致性检查。

## 离线复核

在保留原始文件的服务器仓库根目录运行以下命令。第一条重新计算并核对总表，第二条按窗数及历史触顶集合核对分组。分组脚本首次生成汇总时写入 `groups.json`，文件已存在时只复核。两者均不发出模型请求。

```bash
python3 -B scripts/run_pooled_quality.py --audit results/pooled-integration/quality-20261227T052813Z
python3 -B scripts/audit_pooled_quality_groups.py results/pooled-integration/quality-20261227T052813Z
```

## KV 修复后的调度与人工边界验证

- [第 10.3 节](schedule-kv.json) 使用 `results/prefill-schedule/pooled-kv01`，单独的准入目录为 `pooled-gate-kv01`。重启前 8 个完整块经调度事件、逐请求结果、模型和文件摘要复核后保留。未产生请求记录的目录单独保留为 `08-r0-c1-overlap.interrupted`。`resume_pooled_schedule.py` 仅执行清单中目录缺失的块，已有块须通过审计。18 块正式请求累计 4,644 条 XRT 命令，桥接就绪后 4,122 条，共 1,278 次 worker 调用。
- [第 11.2 节](fa-kv.json) 新增 200 次 pooled 请求，原始数据在 `results/pooled-integration/wv200-kv01`，复用 `results/fa-groundtruth/wv200-01/e2e` 的 GPU 与 midpoint 输出。8 块累计 1,273 条 XRT 命令，就绪后 1,041 条，333 次 worker 调用，208 次单槽 KV 清理。无触顶、早停或异常退出。原始录音及逐句结果不入库。
- 以下命令只读取已有模型输出并离线计算汇总。第二条命令会重写实验目录中的 `summary.json`。两组实验使用相同的 pooled KV 库，版本请见 [KV 回归](kv-regression.json)。

```bash
python3 -B scripts/audit_prefill_schedule.py --run pooled-kv01
python3 -B scripts/run_pooled_fa.py --audit wv200-kv01
```
