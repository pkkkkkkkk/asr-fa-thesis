# 毕设工程迁移记录（2026-12-03）

## 继承范围

引擎从 `~/work/llama-vk`（`bcb1519`）与 `~/work/fa-vk`（`bfc205e`）独立克隆，使用 `git clone --no-hardlinks` 保留 Git 历史与独立对象文件；新副本的 origin push URL 设置为 `DISABLED`。没有更新上游、变更推理算法或替换权重。

`~/work/fa-phase2` 的编排迁入 `pipeline/phase2_pipeline.py`，放置和阶段计时脚本迁入 `scripts/`。路径解析集中到 `scripts/project_config.py`，程序默认指向新引擎构建，输出归入 `results/`。编排继承 `/encode`、`/decode`、`/drop`、FA 锁等待计时和失败清理机制。

NPU 迁入可复用的导出、编译检查、外部权重转换、cgroup 采样与限额验证代码；新增统一有界任务入口 `scripts/run_npu.py`。原先固定实验名的三个 compile shell 入口由 `compile` 子命令及 `--model`、`--data-storage`、`--run-name` 参数替代。没有迁入一次性下载、安装、固件修改、设备重绑、历史报告整理脚本；它们仍完整保留在原目录，不属于新工程的运行依赖。

## 共享资产与写入边界

- 模型：原生产模型目录，只读引用。
- FA Slaney 滤波器：`~/work/fa-mel/official_filters_slaney.npy`，通过 `FA_MEL_FILTERS` 显式传给 FA。
- NPU 用户态 SDK / venv / XRT：`~/work/fa-npu`，通过新的激活脚本引用；CPU 导出使用其中独立的 `venv/bin/python`，AMD 编译环境为 `ryzen-1.9.0-venv`。分别配置和选择，避免 AMD 环境缺少 qwen_asr 导致导出失败；不改 `~/.bashrc`。
- 官方参考权重与历史 ONNX、合成校验工件：配置显式指定。新导出、编译缓存、报告与临时文件写入 `results/npu`，不会覆盖原文件。
- 原始实验数据和历史二进制：保留原位置；未复制、读取真实录音或转写内容。

引擎内部个别历史工具或资源探测 fallback 仍可能出现原目录字符串，它们不是新入口的程序选择。正式入口使用统一配置覆盖 FA 滤波器等资源选择，不通过旧实验脚本或旧实验引擎运行；阶段计时脚本的 `original_asr_binary` 明确作为历史对照例外。

## 版本与证据

构建同时关闭 `LLAMA_BUILD_UI` 与 `LLAMA_USE_PREBUILT_UI`，避免不必要的预制 UI 下载，保留所需 ASR HTTP 接口。引擎源码未为此改动。

`baseline-inventory.json` 保存迁移前的引擎提交、原程序 SHA-256、原构建参数、被迁入脚本的原文件摘要，以及生产启动脚本与编排摘要。它不证明原二进制与当前源码一一对应。

新构建的命令、提交、程序摘要和状态写在 `results/build/build-report.json`；日志为 `results/build/build.log`。迁移检查结果写在 `results/migration-check.json`；最终核对记录在 `results/migration-final.json`。

本次不提交或推送 Git 改动，不切换生产服务，不执行真实音频或实际模型推理。无模型检查用于确认路径和协议迁移；后续在获授权的单实例测试窗口内，才检查新构建的真实输出与端到端性能。

## 已完成验证

2026-12-03，ASR server、llama-bench 与 FA CLI 已在新目录独立构建通过。CLI 帮助和动态库检查通过，GGML / llama / mtmd 库来自新工程构建目录。构建关闭预制 UI 后的离线增量复核也通过。

`results/build/resources-pre-ui-fix.json` 是首次完整构建的资源记录：退出码 0，实际 cgroup 内存峰值约 6 GiB，无 OOM；`resources-final.json` 是关闭预制 UI 后的增量复核记录，不能用其较小峰值代表首次构建需求。此前的 3 / 4 GiB 尝试均为构建 cgroup 内存限额触发的 OOM，日志保留。

无模型迁移检查通过，包括项目外启动的路径解析、独立 CPU 导出/AMD 编译环境选择、HTTP ASR 路由、FA encode/decode、失败 session 释放和 SIGTERM 子进程清理。NPU 用户态环境导入检查确认 ORT 1.30.0 提供 VitisAI / CPU EP，新临时目录指向本工程 `results/npu/tmp`；这不是 NPU 推理验证。

原实验引擎提交、工作树、历史程序摘要与迁入脚本的原文件摘要均保持不变；生产启动脚本及编排摘要不变。生产 PID 98686 / 98725 / 98727、命令参数保持不变，8088 / 8765 健康检查正常。新启动器在发现已有模型进程时按预期拒绝启动。
