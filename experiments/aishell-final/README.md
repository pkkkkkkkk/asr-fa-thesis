# AISHELL-1 独立录音终验准备

2026-12-26 已完成选样、下载、参考转写匹配和服务器数据校验。**尚未执行推理或压测**。下文请求数均为计划值。只发布[数据摘要与 SHA-256](dataset.json)和脚本。WAV、ID、转写、逐条清单及未来运行日志均位于 Git 忽略的 `results/` 下。

## 选样与隔离

沿用[原 300 条开发集](../aishell-pipeline/README.md)的 [AISHELL-1 Test](https://www.openslr.org/33/) [固定镜像版本](https://huggingface.co/datasets/shenyunhang/AISHELL-1/tree/2724409d538167445e43ebf846990319f12a1cbf)。从 7,176 条按 ID 与 LFS 内容摘要排除开发集，余下 6,876 条。按剩余池时长比例设定以下整数配额，区间左闭右开。每位说话人在两个集合中各有 50 条和 10 条。以整数规划最小化各人各时长档配额与该人在候选池中相应比例目标的绝对偏差之和，档内按固定种子 20261226 抽样。第二次抽样只使用已选的 1,000 条。

| 时长（秒） | 余下候选 | 实验一、二 | 实验三 |
|---|---:|---:|---:|
| <4 | 2,117 | 308 | 62 |
| 4–6 | 3,173 | 462 | 92 |
| 6–8 | 1,254 | 182 | 36 |
| 8–10 | 288 | 42 | 9 |
| ≥10 | 44 | 6 | 1 |
| 合计 | 6,876 | 1,000 | 200 |

两集分别为 4,993.51125 和 1,005.3628125 秒，覆盖同一批 20 位说话人。依原生分窗规则推算为 952／48 和 190／10 条单窗／双窗，均覆盖 100–800 帧八种形状。按录音与开发集隔离，说话人有重合。两组时长接近剩余池分布，长句较少，实验三不单独支撑长句并发结论。AISHELL-1 提供转写，FA 时间边界真值评测另见 [WordVoice-5A](../fa-groundtruth/README.md)。

## 数据目录和校验

服务器仓库根目录下的 `results/datasets/aishell1-final-v1/` 包含 `audio/`、`manifest.jsonl`（1,000）、`load200.jsonl`（200）、`ids1000.txt`、`ids200.txt` 和 `summary.json`。子集直接引用同一 WAV。核对原始转写文件与 LFS 摘要、16 kHz 单声道 PCM16、帧数与实测时长、清单嵌套关系、ID／文件／PCM 去重和旧集隔离。实验入口还会校验仓库中的清单摘要。

[数据准备工具](../../scripts/prepare_aishell_final.py)的四个操作按以下顺序使用。已有数据只需最后一步。

1. 在保留旧集的机器上使用 `metadata`，从旧集提取候选目录与排除清单到 `results/aishell-final-acquisition/`。
2. 将该目录内的 `candidates.jsonl` 和 `exclude.json` 放到联网采集机的同名目录。使用 `acquire` 选样并下载，可断点续传。本次使用 Python 3.12.3、NumPy 1.26.4、SciPy 1.13.1、requests 2.32.3。脚本核对两个固定 ID 摘要，求解结果如有差异将停止。
3. 使用 `finalize` 写出逐条清单，将生成的 `results/datasets/aishell1-final-v1/` 传到服务器同名位置。
4. 在服务器仓库根目录执行 `python3 -B scripts/prepare_aishell_final.py verify`，只读取数据并校验或生成摘要。此步仅需标准库。

## 终验配置

固定为 `aishell-final-pooled-kv-v1`。实验一、二和三中的 `npu-sync` 均使用 **pooled 单主干、同步编码**。沿用原始样本、轮次和并发度。实验一和二共用一次运行的输出。

- 终验入口检查 [pooled W5](../encoder-aishell/calibration-extended.json) 的冻结摘要、八个窗长的模型与上下文共 16 个文件，以及 ASR 的 mmproj。100 至 800 帧每窗 XRT 命令数依次为 3、4、3、3、4、4、4、4。只有 NPU 组启动桥接。
- CPU、GPU 和 NPU 组的 ASR 都使用 `results/pooled-integration/kv-bin/` 下的同一可执行文件与[按槽清理 KV 的库](../pooled-integration/kv-regression.json)。ASR 子进程优先从该目录加载库。FA 沿用原配置、原库与 GPU 放置。该选择只作用于终验入口，其他实验的默认后端不变。
- 启动前清除外部设置的 `LLAMA_ARG_*` 和 `LD_PRELOAD`，以免改变各组的执行参数。启动脚本会拒绝带这些覆盖项的实验环境。每块核对实际程序路径、独立 KV 槽、Flash Attention 状态及按槽清理范围和次数。NPU 还核对实际加载的 ASR 修复库、pooled 版本、同步路由及各形状 XRT 计数。

使用 [llama-fa.json](../../configs/llama-fa.json) 对应的统一引擎与权重。均启用 DRY、重复早停、立即提交 FA、普通锁和连续批处理。每 slot 上下文 4096，温度 0，seed 1234，生成上限 256，关闭提示缓存。FA 始终在 GPU 上运行。每块另用两条合成录音预热，NPU 桥接按形状各预热一次，均不计入正式测量。

| 入口 | 方案与顺序 | 正式请求 |
|---|---|---:|
| `main` 实验一、二共用 | 单 slot、C=1。CPU 参考为 ASR 音频塔与文本均用 CPU。GPU 基线为 ASR 全 GPU。NPU 只迁移音频塔，文本留在 GPU。分 10 批，每批每人 5 条、共 100 条，批内三种配置共用同序录音，批间轮换配置次序 | 1,000 × 3 = 3,000 |
| `load` 实验三 | 固定 4 slot，GPU 与同步 NPU，闭环 C=1、2、4、6。每条件每轮 200 条，首轮打乱、次轮反序、第三轮再打乱。配对后端先后顺序在并发档位及轮间交替 | 200 × 2 × 4 × 3 = 4,800 |

[正式入口](../../scripts/run_aishell_final.py)要求显式指定 `--execute`。仅在获准开始实验且按项目规范处理生产服务后，依次使用 `python3 -B scripts/run_aishell_final.py main --execute` 和 `python3 -B scripts/run_aishell_final.py load --execute`。核查第一组结果后再开始第二组。脚本不停止生产服务，检测到现有模型进程或可用内存低于 8 GiB 时拒绝启动。沿用临时端口 8090、8766，单实例串行启动、监控 RSS 和可用内存、退出并核对清理。

每次运行写入 `results/aishell-final/<阶段>-pooled-kv-<UTC时间>/`。块结束后在计时区间外同步落盘。中断后在同阶段执行命令追加 `--resume <运行目录>`。已完成块必须通过重新审计，中断块保留并整块重做，资产漂移或完整块审计失败时停止。用 `--audit <运行目录>` 替换 `--execute` 可只复核完整记录。保留中断与异常原因，报告尝试次数，避免把失败后重跑解释为全程零失败。

## 统计口径

[统计脚本](../../scripts/audit_aishell_final.py)复用[逐块审计](../../scripts/audit_concurrency_attribution.py)。核对解码参数、设备放置、窗口 token、桥接计数及清理、请求身份、相位计时、FA 字词与边界。按完整配对输出 `summary.json`，其中 `protocol` 标明 pooled、W5 摘要、每窗 XRT 计数和 ASR KV 库摘要。各条件与各块保留变体标记和清理计数。启动和预热单列。

- 客户端延迟从发送 HTTP 请求到解析完整时间戳响应，不含读文件和组装请求。P50、P95、P99 用线性插值。RTF 为请求延迟总和除以对应音频时长总和。吞吐为请求数除以各块从首次发送到最后接收的时长之和。4 slot 下 C=1 与单 slot 主实验分别报告。
- 实验二直接读取实验一的相同输出。参考与假设均做 NFKC、casefold 并去除空白及 Unicode 标点。CER 为总字符编辑数除以总参考字符数。最短编辑路径同分时依次优先对角、删除、插入。另报整句正确率、触顶、早停及输出一致性，触顶保留在主表。未设置未经确认的质量通过阈值。
- 差值按候选减参考，负的时延差代表提速。按同一录音、同一轮配对，按说话人聚类重采样 10,000 次，每次保留相应录音和重复轮次，报告均值差、相对延迟变化、CER 与整句正确率差的 95% 区间。吞吐按轮及总体报告。重复请求不增加独立录音数量。
