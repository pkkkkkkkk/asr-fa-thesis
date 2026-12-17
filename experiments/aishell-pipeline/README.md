# AISHELL-1 子集上的完整 ASR 与 FA 配对实验

在 aup 用同一套 `configs/llama-fa.json`、同一份 ASR 和 FA 权重运行两组。B★ 沿用原 GPU 放置，FA 统一升级为 F16 `llama-fa`。候选只将 ASR 音频塔切到八窗口 midpoint 同步桥接。两组 ASR 文本模型、FA 编码和解码都在 Vulkan 上，ASR 与 FA 编码重叠，随后用识别文本执行 FA 解码。

## 数据与测量

固定 [AISHELL-1](https://www.openslr.org/33/) 测试子集，20 位说话人每人 15 条，按时长分层，共 1,827.45 秒。音频和原始转写来自 [固定版本的镜像](https://huggingface.co/datasets/shenyunhang/AISHELL-1/tree/2724409d538167445e43ebf846990319f12a1cbf)。清单和采样工具在服务器 `results/datasets/aishell1-test-300/` 下。子集结果只描述这批录音。

用种子 20261217 打乱后平分。前 150 条先 GPU 后 NPU，后半批中的 111 条先 NPU 后 GPU，最后 39 条先 GPU 后 NPU。每块重启服务，先发两条独立合成预热。单 slot 串行，主表每条每组一次。ASR 使用 4096 上下文、温度 0、种子 1234、生成上限 256、关闭提示缓存，不指定识别语言。每次 NPU 启动另有每种窗长一次预热。

- 对参考文本和假设均做 Unicode NFKC、casefold、删除空白与 Unicode 标点。保留数字写法和简繁差异。CER 为字符编辑距离总和除以参考字符总数。整句正确按规范化文本完全一致统计。
- 端到端以客户端发起本机 HTTP 请求到解析完整响应为准，含返回对齐结果，排除读取文件、组装请求、启动与预热。RTF 为端到端耗时总和除以录音总时长。P50 取中位数，P90、P95 和 P99 取最近秩。ASR、FA 来自 Pipeline 计时，重叠部分不能重复累加。
- 以说话人为单位有放回重采样 10,000 次，每次保留同一说话人的 15 对样本。区间反映这批说话人的抽样波动，未覆盖多轮系统抖动。剔除任一侧生成触顶的配对仅用于诊断。
- 核验两个进程的库映射、后端日志、逐窗 token、桥接调用与 XRT 计数、FA 字词和边界。AISHELL-1 提供转写，未提供本实验所需的逐字时间真值。

## 300 对完整请求（早停关闭）

2026-12-17。主表使用全部 4,964 个参考字符。NPU 在 288/300 对中更快，平均节省 43.80 ms（7.21%）。两组规范化文本一致 289 条，这 289 条的 FA 字词与起止边界也完全一致。[完整统计](summary.json) 含分窗结果、配对差、说话人重采样区间及各运行块资源记录。

| 指标 | B★（新 FA） | midpoint（新 FA） |
|---|---:|---:|
| 编辑距离总和 / CER | 1,018 / 20.51% | 910 / 18.33% |
| 整句正确 | 173/300 | 171/300 |
| 端到端均值 / P50（ms） | 607.24 / 536.58 | 563.45 / 497.95 |
| P95 / P99（ms） | 821.14 / 3,956.04 | 755.49 / 3,968.50 |
| RTF | 0.09969 | 0.09250 |
| ASR 总耗时 / 音频编码（ms） | 487.26 / 145.03 | 444.90 / 53.35 |
| ASR 文本预填充墙钟 / 生成（ms） | 75.81 / 257.74 | 119.54 / 263.24 |
| FA 编码 / 解码（ms） | 103.81 / 117.96 | 109.42 / 116.43 |
| 单窗 222 条 / 双窗 78 条端到端均值（ms） | 492.78 / 933.03 | 456.30 / 868.39 |
| 边界单调且在音频范围内 | 300/300 | 300/300 |

8 次触顶均来自双窗请求，涉及 5 条录音。GPU 4 次贡献 607 个编辑，NPU 4 次贡献 492 个。排除这 5 对后，295 对的 CER 为 8.35% / 8.55%，平均延迟为 558.07 / 514.86 ms。全量 NPU 减 GPU 的 CER 差 95% 描述性区间为 −13.89 至 +7.15 个百分点，均值延迟差区间为 −80.27 至 −7.97 ms。无法据此判定识别质量优劣。

### 中断与补测

以服务器 `results/aishell-pipeline/` 为根目录。保留 `ab01` 中 411 次有效请求（前半两侧各 150 条，后半 NPU 111 条）。末尾损坏记录丢弃，`ab01-complete` 没有可用的新增结果。原批使用 `9b4581d` 加当时的接入脚本。升级到 `45a55f0` 并重新构建后，在 `completion02` 补齐 GPU 150 条和 NPU 3×13 条，关闭早停。ASR 程序摘要发生变化，权重、FA 程序、libmtmd、启动参数及样本清单保持一致。NPU 补测与两侧定向复测每次请求后落盘并间隔 1 秒，均在计时区间外。跨重启、构建及负载条件的配对只代表本次观测。

中断的 NPU 区块保留 111 条有效响应，含预热的 136 窗中日志只留下 132 窗，缺少最终 XRT 计数与退出记录。已逐条核对 ID、WAV、窗长、提示 token 数、FA 文本及边界。完整 NPU 区块的 XRT 计数和清理通过，独立位向量算法复核两侧编辑总数一致。

## 重复生成早停实验

在毕设构建中，`--repeat-guard` 只给 ASR 进程设置 `LLAMA_ASR_REPEAT_GUARD=1`。默认关闭。对非流式转写，每个完整 UTF-8 片段生成后，在末尾检查 1～16 个 Unicode 码点的精确周期。连续至少五遍、且第一遍之外至少多出 16 个码点时，保留首遍并结束解码。FA 使用处理后的文本。原 256 token 上限和解码参数保持一致。

开启时 `asr_profile.asr_repeat_period` 为 0 表示未触发，正数为触发周期。输出 token 计数记录实际计算量。审计按组报告触顶数、早停数、早停样本的字符编辑总数。真实长复读可能被截短，变体循环可能漏检。须结合全样本 CER、触顶数、正常样本的转写变化与端到端延迟判断取舍。

检测器通过 17 个合成用例。300 条参考文本的原始版和去空格版共 600 份，均未触发。每条去空格参考后追加逗号及末两字重复 20 次，300 份均触发。对 600 份实际原输出按字符前缀回放，命中触顶 8/8、未触顶 0/592。逐字回放不能预测模型的确切停止 token。

把 5 条涉及触顶的录音在两侧各重跑一次，共 10 次，均有有效 FA 边界。原先 6 次触顶全部复测，平均延迟从 4,152.45 降至 829.84 ms。计入补测新增的两次后，8 次触顶全部提前结束，生成 24～36 token，平均延迟从 4,150.50 降至 834.06 ms，编辑数从 1,099 降至 90（6 次改善、2 次持平）。仍有 90/178 的字符错误，截断重复无法还原缺失语音对应的文字。

另两次原来没有触顶的对照中，一次保持不变，另一次 GPU 从 23 token 正常结束变为 32 token 触发早停，编辑数从 6 增至 11。单次复测无法区分生成差异与截断影响。定向复测结果独立报告，不回填主表。默认保持关闭。复核本次存档可运行 `python3 -B scripts/compare_aishell_guard.py results/aishell-pipeline/ab01 results/aishell-pipeline/completion02`。下列命令用于另行开展全量开关对照。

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
