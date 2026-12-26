# AISHELL-1 音频编码器重测

2026-12-26 在 aup 重测。准备前的代码基点为 `5414701`，统一入口为 `bc76be7`。测量结果见[阶段记录](progress.md)和[毕设进展](../../docs/毕设计划进展.md)。原实验使用的双窗录音仅留历史记录。

## 录音与窗口

在仓库根目录，数据位于 `results/datasets/aishell1-encoder-v1/`。清单直接引用已校验的 `aishell1-test-300/audio`，不复制音频。原始语料见 [OpenSLR 33](https://www.openslr.org/33/) 及[项目采集说明](../aishell-pipeline/README.md)。仅复用开发批，不消耗独立测试录音。逐条清单、录音、张量、轨迹和运行日志均留在服务器忽略目录。

| 清单 | 组成 | 录音 / 窗口 | 秒 |
|---|---|---:|---:|
| core40.jsonl | 400、500、700、800 各 10 条单窗 | 40 / 40 | 220.6935 |
| extended60.jsonl | 前 40 行为核心集，另加 600、800+100、800+200、800+300 各 5 条 | 60 / 75 | 387.1838125 |
| warmup8.jsonl | 每种录音形状独立一条 | 8 / 11 | 56.0110625 |
| join1.jsonl | 四形状版本的 800+400 拼接检查 | 1 / 2 | 11.077875 |

[选样脚本](../../scripts/prepare_encoder_aishell.py) 固定源清单、种子 20261226、区间两端 50 ms 余量，核对 300 条 WAV 与 PCM 摘要。按录音形状、说话人进行整数流分配，每组内说话人各不重复，20 人在核心集各 2 条、扩展集各 3 条。69 条文件、PCM 和 ID 均互斥。录音顺序固定。全部时长来自真实 WAV 帧数。按原生实现预计有效帧数为 floor(samples / 160) + 1，按 800 帧分窗，向上补至 100 的倍数。reference 已核对实际有效帧、静态形状、零填充和两次导出字节。

- 源清单 SHA-256 为 `d43c93e46628706b104f67a5d0ecc2f483536bd8a07f948fcc5a18ec2250328a`。
- 核心清单 SHA-256 为 `38a03058823ba598e786bc38ab21995276b2ab43b1dda28c02a25e76fc9a99bc`。
- 扩展清单 SHA-256 为 `5bc53f37704bbfaafe112c66011a94f5c2ded91fac237ed9b1e4258dbdae615d`。

需要重建时用 `python3 -B scripts/prepare_encoder_aishell.py --write`，已存在时只复核，禁止覆写。

## 逐阶段工件审计

[工件映射](../../scripts/encoder_aishell_assets.py) 列出确切运行目录。服务器 `results/encoder-aishell-audit/inventory-v1.json` 保留文件级摘要。60 对 ONNX 与 encoder_contexts.bin 分别匹配各自 evidence.json、精度候选 private/plan.json 或 W2 summary.json。逐包检查了 context.json、compiled.rai 目录项和引用路径。M2 动态和 800 帧图、权重及原始音频投影摘要均匹配。此处为实验前的静态检查，实际执行和 XRT 核验数据见阶段记录。

| 原阶段 | 工件与处置 | 新入口 |
|---|---|---|
| M1/M2、M3、合成误差与编译故障定位 | 无需随录音更换重做。沿用 M2 动态 FP32 参考 | reference |
| M4 | 旧 GPU 画像程序支持 1–2 窗，最多 7 条。按形状每批 5 条加 1 条独立预热，两轮反序，三种模式 | profile |
| 真实 Mel | 旧 C++ 强制 2 窗。改为显式传入预期窗数，缺省仍为 2。已单独编译此工具 | reference |
| 初版单会话完整调用、早期内部计时 | 原始 4 份缓存可复用。新清单取代旧 6 条及其 frozen 输出 | pair initial，latency |
| 卷积分块两种候选、四层融合、后两层拓宽 | 4 × 4 份缓存，首个前端版本为后续融合起点 | front-a、front-b、fusion、wide |
| O3、前端展开、两段主干 | 各 4 份包。排除 O3 的 packed-failed-flexmlinfo | o3、split、lite |
| SHM / IOBinding、去展开、恢复抢占 | lite-shm 与 lite 共用图，另两组各 4 份包 | lite-shm、intact、balanced |
| 校准与候选筛选 | 合成场系数沿用，组件输出在新样本上重算，4 组已封装模型各 4 份 | screen、mix、global、dual、midpoint |
| W1–W5 | 复用 midpoint 4 份及 W2 的 4 份新增缓存。W5 GPU 程序保存源码与当前 gpu.cpp 摘要匹配 | w5 |
| 引擎接入与预取 | 保留现有 bench、桥接脚本、动态库及实验服务二进制。新 W5 逐条输出作为一致性参考 | bridge |
| P5 合成回归、第 8–11 章 | 独立语料或合成检查，无需随本轮换集重跑 | 沿用原记录 |

精度候选引用 balanced 的底层缓存，八窗口路径又引用 midpoint。不得单独搬动缓存目录。核查时磁盘剩余约 26 GiB，新结果逐轮保留，分阶段留意余量。

## 复现步骤

以下为复现步骤。在 aup 仓库根目录串行运行，检查每一步的完成状态后再继续。仅在明确允许实验后使用 `--execute`。任何现有模型服务都应先按项目规则处理，脚本不会关闭生产服务。实测初版、lite-shm、intact、balanced 和 w5 使用四轮，其余筛选版本追加 `--rounds 2`。

```bash
cmake -S scripts/encoder_real_mel -B results/encoder-aishell-build -DCMAKE_BUILD_TYPE=Release
cmake --build results/encoder-aishell-build --target encoder-real-mel -j2
python3 -B scripts/run_encoder_aishell.py profile --execute
python3 -B scripts/run_encoder_aishell.py reference --execute
```

[统一入口](../../scripts/run_encoder_aishell.py) 为各任务创建独立的 `results/encoder-aishell/<时间戳-随机后缀>`。只接受已写出 complete.json 的上游目录。下面的 REF、INITIAL、BALANCED 和 W5 分别指 reference、pair initial、pair balanced、pair w5 的输出目录。各命令单独使用，替换变量时选择明确的运行目录。

```bash
python3 -B scripts/run_encoder_aishell.py pair --variant initial --source "${REF:?}" --execute
python3 -B scripts/run_encoder_aishell.py latency --source "${INITIAL:?}" --execute
python3 -B scripts/run_encoder_aishell.py pair --variant balanced --source "${REF:?}" --execute
python3 -B scripts/run_encoder_aishell.py screen --source "${BALANCED:?}" --execute
python3 -B scripts/run_encoder_aishell.py pair --variant w5 --source "${REF:?}" --execute
python3 -B scripts/run_encoder_aishell.py bridge --source "${W5:?}" --execute
```

- 其他模型沿用 pair 命令替换 variant。默认四轮，按轮交替 GPU/NPU 先后，录音正反序各两轮。每轮从同一份主机 FP32 Mel 到按序拼接的 FP32 embedding，预热、校验、文件写入与 CPU 参考另计。独立诊断将 pair 换成 diagnostic，单轮启用 ORT profile，时间不能计入正式性能表。使用 `OPENBLAS_NUM_THREADS=1 ~/work/fa-npu/venv/bin/python -B scripts/audit_encoder_aishell.py <运行目录>` 对已完成的 pair、latency、bridge 进行离线核验，无需重新推理。
- [工作进程](../../scripts/encoder_aishell_worker.py) 按窗长隔离进程，早期方案使用管道，lite-shm 起使用共享内存及 IOBinding。按 PID、调用数与包中上下文数核对 XRT 完成量。records.json 保存逐次配对，summary 分列四形状、核心 40、扩展新增 20 及全部。比较不同版本时取相同核心 40，不能拿扩展集总体对比核心集。重复轮数不增加录音数。内部计时与早期旧脚本并非完全同一实现，需使用本轮同期对照。
- latency 在 results/encoder-latency/aishell-* 内复用初版序列化探针，输出 main / diagnostic 和控制轨迹。screen 用原有 11 个组件及合成系数复算候选，不读取旧录音中间值。旧的固定 6 条审计和发布脚本不能直接用于新输出，另用统一审核脚本复核。
- bridge 复用原 Gate B–E，含同步与异步对齐、离线 ASR、合成多窗及临时 8092 串行服务测试。旧入口未传入新数据时仍用旧集合。新集合仅限开发验证，不承担最终 CER 评测。

## 第五章单主干校准补测

2026-12-27 复用 20261213T122925Z-7ae0eb 的 pixel 与 pooled 系数，未调整系数或改变识别引擎配置。所有原始工件位于服务器 `results/encoder-calibration/<运行编号>/`。pooled 和 pixel 的时延比较统一引用 [midpoint 原核心集](precision.json)与[原扩展集](w5.json)。每个阶段的匿名汇总内含脚本摘要、系数摘要和直接运行编号。时间戳按 UTC 生成。

| 阶段 | 记录 | 范围 |
|---|---|---|
| core | [四形状](calibration-core.json) | 各自复用 global 单主干编译缓存。两种新增封装核对 8 个原合成输入，再各测四轮独立 GPU 配对，逐条比对筛选输出 |
| validation | [64 窗验证](calibration-validation.json) | 复用独立合成输入、M2 参考和旧版输出，逐文件验摘要，新增两个方案各 64 次正式调用 |
| windows | [八窗长](calibration-windows.json) | W1 组件复用，W2 分段与整图核验，W3 乱序与空闲恢复，W4 50 种边界长度和 7 个非法输入 |
| extended | [扩展 60 条](calibration-extended.json) | 两种单主干各测四轮完整调用，核对各自与四进程版本在核心子集的一致性 |

在满足本项目独占模型与资源要求后，按以下顺序使用[补测脚本](../../scripts/run_encoder_calibration.py)。CORE 和 WINDOWS 分别指前面 core、windows 阶段生成且已有 summary.json 的目录。同一阶段内逐个运行方案，阶段间复核结果。保留原始缓存和其引用目录。这里的八窗长验证仅覆盖独立 Encoder。生产系统和面向实验一至三的冻结清单均未改动。

```bash
python3 -B scripts/run_encoder_calibration.py core --execute
python3 -B scripts/run_encoder_calibration.py validation --core "${CORE:?}" --execute
python3 -B scripts/run_encoder_calibration.py windows --core "${CORE:?}" --execute
python3 -B scripts/run_encoder_calibration.py extended --core "${CORE:?}" --windows "${WINDOWS:?}" --execute
```
