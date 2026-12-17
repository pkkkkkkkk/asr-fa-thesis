# 毕设工程迁移记录（2026-12-03）

> **历史快照与后续演进说明**：本文记录 2026-12-03 初始工程迁移当轮的继承范围与验证结果。此后工程完成了三项结构演进：① 同日整合为顶层单仓库，`engines/` 内不再保留独立 `.git`（见 [`SINGLE_REPOSITORY.md`](SINGLE_REPOSITORY.md)）；② 2026-12-14 接入八进程常驻 `midpoint` NPU 桥接（默认同步 `npu-sync`）并完成集成前加固与 P5 回归；③ 2026-12-15（`770e13b`／`c40e699`）起默认配置与构建切换为共用 `llama.cpp` 后端的 `configs/llama-fa.json`（构建于 `results/build-mtmd-npu/`），原 `configs/baseline-gpu.json` 与 `engines/qwen3-asr-cpp/` 保留作历史 Q8_0 基线对照（见根目录 [`README.md`](../README.md) 与 [`experiments/fa-llama/README.md`](../experiments/fa-llama/README.md)）。

## 继承范围（迁移当轮）

初始迁移时，引擎从 `~/work/llama-vk`（`bcb1519`）与 `~/work/fa-vk`（`bfc205e`）独立克隆（使用 `git clone --no-hardlinks` 保留完整对象文件，随后于单仓库整合阶段外置备份 `.git`），保持原有上游版本、推理算法与权重不变。

`~/work/fa-phase2` 的编排迁入 `pipeline/phase2_pipeline.py`，放置和阶段计时脚本迁入 `scripts/`。路径解析集中到 `scripts/project_config.py`，默认指向工程内构建并输出至 `results/`。编排继承 `/encode`、`/decode`、`/drop`、FA 锁等待计时和失败清理机制。

NPU 迁入可复用的导出、编译检查、外部权重转换、cgroup 采样与限额验证代码，并新增统一有界任务入口 `scripts/run_npu.py`，以 `compile` 子命令及 `--model`、`--data-storage`、`--run-name` 参数替代原三个固定实验名 shell 脚本。一次性下载、安装、固件修改、设备重绑及历史报告脚本均留在原目录，独立于新工程运行依赖。

## 共享资产与写入边界

- 模型：原生产模型目录，只读引用。
- FA Slaney 滤波器：`~/work/fa-mel/official_filters_slaney.npy`（用于 `configs/baseline-gpu.json` 旧 FA 基线，通过 `FA_MEL_FILTERS` 显式传入）。
- NPU 用户态 SDK / venv / XRT：`~/work/fa-npu`，通过工程激活脚本引用；CPU 导出使用独立的 `venv/bin/python`，AMD 编译环境为 `ryzen-1.9.0-venv`，分别配置以隔离 `qwen_asr` 依赖，保持 `~/.bashrc` 原状。
- 官方参考权重与历史 ONNX、合成校验工件：配置显式指定；新导出、编译缓存、报告与临时文件统一写入 `results/npu/`。
- 原始实验数据与历史二进制：保留于原位置，迁移检查保持真实录音与转写零读取。

正式入口通过统一配置显式指定引擎与资源路径，仅阶段计时脚本中的 `original_asr_binary` 保留作历史对照例外。

## 版本与证据

迁移当轮构建同时关闭 `LLAMA_BUILD_UI` 与 `LLAMA_USE_PREBUILT_UI`，避免联网拉取预制 UI 并保留 ASR HTTP 接口（当轮未改引擎源码）。

`baseline-inventory.json` 保存迁移前的引擎提交、原程序 SHA-256、原构建参数、被迁入脚本的原文件摘要，以及生产启动脚本与编排摘要（仅作迁移前状态登记，原二进制与源码的对应关系需另行核对）。

首次构建的命令、提交、程序摘要和状态写在 `results/build/build-report.json`，日志位于 `results/build/build.log`；迁移检查记录在 `results/migration-check.json`，最终核对记录在 `results/migration-final.json`。

迁移当轮仅完成本地迁入与无模型路径／协议校验，保持生产服务原状；Git 提交推送及真实模型／端到端测试均在后续阶段开展。

## 迁移当轮已完成验证（2026-12-03）

2026-12-03，ASR server、`llama-bench` 与 FA CLI 在工程目录独立构建通过；CLI 帮助和动态库检查确认 GGML / llama / mtmd 库来自本工程构建目录，关闭预制 UI 后的离线增量复核同步通过。

`results/build/resources-pre-ui-fix.json` 为首次完整构建的资源记录（退出码 0，实际 cgroup 内存峰值约 6 GiB，无 OOM）；`resources-final.json` 为关闭预制 UI 后的增量复核记录，首次完整构建内存需求须以前者为准。早先 3 / 4 GiB 限额触发的 cgroup OOM 日志保留归档。

无模型迁移检查覆盖项目外启动路径解析、独立 CPU 导出／AMD 编译环境选择、HTTP ASR 路由、FA encode／decode、失败 session 释放及 SIGTERM 子进程清理。NPU 用户态环境导入检查确认 ORT 1.30.0 提供 VitisAI / CPU EP，临时目录指向 `results/npu/tmp`（该项仅核验用户态环境与路径配置）。

迁移结束后核验：原实验引擎提交、工作树、历史程序摘要与迁入脚本原摘要保持不变；生产启动脚本、编排摘要及 PID 98686 / 98725 / 98727（8088 / 8765 健康检查）均保持原状，新启动器在检测到已有模型进程时按预期拒绝启动。
