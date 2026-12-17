# 单仓库整合记录（2026-12-03）

`asr-fa-thesis` 由顶层 Git 统一管理编排、配置、实验工具与两个引擎源码；`engines/` 下的引擎及其 vendored GGML 均以普通受版本管理文件存放（无独立 `.git` 或 submodule），原许可证与来源记录完整保留。

## 历史备份

两个引擎整合前的工作树均干净，来源分别为 ASR `bcb1519cac4132014703e1c45a53d10d0fe955af` 与 FA `bfc205eb84dd584ac261a2d1afdaff3431f451a2`。完整历史分别生成 bundle 并通过 `git bundle verify`，随后将原 `.git` 目录移至项目外。

精确备份位置、bundle 摘要、原始 Git tree 与整合后源码摘要见 `engine-origins.json`。备份目录中的 `manifest.json` 保存整合前的逐文件 Git blob 与模式。查阅旧历史时可对备份 `.git` 使用 `git --git-dir=/备份路径/llama.cpp.git log`，或将对应 bundle 克隆至独立目录，需避免向受顶层 Git 管理的引擎目录放回独立 `.git`。

原 `~/work/llama-vk`、`~/work/fa-vk` 与生产目录均保持原状。

## 跟踪范围

仓库纳入两个引擎的源码、许可证、脚本、配置和文档，排除模型、实际音频、数值输出、运行环境、构建产物、私钥与日志。原引擎中的 `fa_logits.bin`、测试 MP3、历史日志及一个 `.key` 扩展名设计文件留在服务器原位，完整原始历史存于项目外备份。

`engine-origins.json` 明确列出原仓库中未纳入公开快照的文件。源码摘要专指顶层 Git 纳入的引擎文件集合，与原仓库整体 tree SHA 分别核算。

## 版本与验证

`scripts/source_versions.py` 记录顶层提交号、原引擎提交号、当前引擎源码摘要、文件数及修改状态；初始摘要仅在整合时登记一次，后续源码演进均保留初始来源记录。

`scripts/build.py` 沿用上述版本登记机制（自 `c40e699` 起默认构建 `configs/llama-fa.json` 指向的 `results/build-mtmd-npu/` 目标，传入 `--config configs/baseline-gpu.json` 可重编旧基线）；`scripts/verify_workspace.py` 检查引擎由顶层 Git 统一管理，并保留旧实验与生产文件的只读完整性校验。

2026-12-03 当轮整合仅变更版本管理结构，原有二进制与构建报告继续保留真实来源；后续功能开发（含 ASR NPU 桥接、`llama-fa` 后端等）均在顶层仓库持续提交并按新构建分别登记。
