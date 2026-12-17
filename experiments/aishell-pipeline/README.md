# AISHELL-1 子集上的完整 ASR 与 FA 配对实验

在 aup 用同一套 `configs/llama-fa.json`、同一份 ASR 权重和编译产物运行两组。B★ 沿用原 GPU 放置，FA 统一升级为 F16 `llama-fa`。候选只将 ASR 音频塔切到八窗口 midpoint 同步桥接。两组 ASR 文本模型、FA 编码和解码都在 Vulkan 上，ASR 与 FA 编码重叠，随后用识别文本执行 FA 解码。

## 数据与测量

固定 [AISHELL-1](https://www.openslr.org/33/) 测试子集，20 位说话人每人 15 条，按时长分层，共 1,827.45 秒。音频和原始转写来自 [固定版本的镜像](https://huggingface.co/datasets/shenyunhang/AISHELL-1/tree/2724409d538167445e43ebf846990319f12a1cbf)。清单和采样工具在服务器 `results/datasets/aishell1-test-300/` 下。子集结果只描述这批录音。

固定种子 20261217 打乱后平分。前 150 条按 GPU、NPU 顺序，后 150 条按 NPU、GPU 顺序。每个区块重新启动一组服务，依次发送两条独立合成预热和 150 条正式音频。单 slot 串行，每条每组一次。ASR 使用 4096 上下文、温度 0、种子 1234、生成上限 256、关闭提示缓存，不指定识别语言。每次 NPU 启动另有每种窗长一次预热。

- 对参考文本和假设均做 Unicode NFKC、casefold、删除空白与 Unicode 标点。保留数字写法和简繁差异。CER 为字符编辑距离总和除以参考字符总数。整句正确按规范化文本完全一致统计。
- 端到端以客户端发起本机 HTTP 请求到解析完整响应为准，含返回对齐结果，排除读取文件、组装请求、启动与预热。RTF 为端到端耗时总和除以录音总时长。P50 取中位数，P90、P95 和 P99 取最近秩。ASR、FA 来自 Pipeline 计时，重叠部分不能重复累加。
- 以说话人为单位有放回重采样 10,000 次，每次保留同一说话人的 15 对样本。区间反映这批说话人的抽样波动，未覆盖多轮系统抖动。剔除任一侧生成触顶的配对仅用于诊断。
- 核验两个进程的库映射、后端日志、逐窗 token、桥接调用与 XRT 计数、FA 字词和边界。AISHELL-1 提供转写，未提供本实验所需的逐字时间真值。

## ab01 的阶段记录

2026-12-17，基于 `9b4581d` 和本阶段脚本，在 aup 的 `results/aishell-pipeline/ab01/` 运行。已核验前 150 对，覆盖 2,562 个参考字符。以下为首半批结果，不能代替全 300 对的汇总。

| 指标 | B★（新 FA） | midpoint（新 FA） |
|---|---:|---:|
| 字符编辑距离总和 | 571 | 700 |
| CER | 22.287% | 27.322% |
| 端到端均值（ms） | 636.06 | 610.21 |
| P50（ms） | 574.08 | 526.23 |
| P95（ms） | 860.60 | 787.54 |
| 边界单调且在音频范围内的请求 | 150 | 150 |

两侧均出现重复生成直至 256 token 上限的样本。GPU 首半批两条触顶请求贡献 354 次字符编辑。首个 NPU 区块共 201 个音频窗（含两条服务预热），加上 8 个 worker 预热，合计 209 次调用、975 次 XRT 命令完成。退出后 XRT、共享内存和 Socket 清理通过。

## 重复生成早停实验

在毕设构建中，`--repeat-guard` 只给 ASR 进程设置 `LLAMA_ASR_REPEAT_GUARD=1`。默认关闭。对非流式转写，每个完整 UTF-8 片段生成后，在末尾检查 1～16 个 Unicode 码点的精确周期。连续至少五遍、且第一遍之外至少多出 16 个码点时，保留首遍并结束解码。FA 使用处理后的文本。原 256 token 上限和解码参数保持一致。

开启时 `asr_profile.asr_repeat_period` 为 0 表示未触发，正数为触发周期。输出 token 计数记录实际计算量。审计按组报告触顶数、早停数、早停样本的字符编辑总数。真实长复读可能被截短，变体循环可能漏检。须结合全样本 CER、触顶数、正常样本的转写变化与端到端延迟判断取舍。

本机使用 g++ 编译检测器，17 个合成用例通过。300 条参考文本分别按原始和去空格形式逐字回放，600 份均未触发。每条去空格参考后人为追加逗号及末两字重复 20 次，300 份均触发。尚待实机验证。以下第一条命令可直接回放已有记录，支持只完成部分区块的运行。逐字回放只能检查文本模式，实际停止位置取决于模型的 token 边界。

```bash
python3 -B scripts/check_asr_repeat.py --run results/aishell-pipeline/ab01
bash scripts/build.sh
python3 -B scripts/run_aishell_pipeline.py results/aishell-pipeline/guard01 --repeat-guard
python3 -B scripts/audit_aishell_pipeline.py results/aishell-pipeline/guard01
```

## 复现

在服务器仓库根目录执行。需要已有的模型、冻结清单和合成预热文件。正式运行使用新目录，并遵守单实例和生产服务停启约定。

```bash
python3 -B scripts/run_aishell_pipeline.py results/aishell-pipeline/ab02 --preflight
python3 -B scripts/run_aishell_pipeline.py results/aishell-pipeline/ab02
python3 -B scripts/audit_aishell_pipeline.py results/aishell-pipeline/ab02
```

`setup.json` 记录配置和摘要。各区块的 `start.json`、`requests.jsonl`、`finish.json`、运行日志与桥接记录保存在服务器忽略目录，仅汇总统计进入仓库。
