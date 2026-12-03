# 单仓库整合记录（2026-12-03）

`asr-fa-thesis` 由顶层 Git 统一管理编排、配置、实验工具和两个引擎源码。`engines/` 中没有独立 `.git`，也没有将两个引擎注册为 submodule。引擎及其 vendored GGML 的源码是普通受版本管理的文件，原许可证和来源记录保留。

## 历史备份

两个引擎整合前的工作树均干净，来源分别为 ASR `bcb1519cac4132014703e1c45a53d10d0fe955af` 和 FA `bfc205eb84dd584ac261a2d1afdaff3431f451a2`。完整历史分别生成 bundle 并通过 `git bundle verify`，随后将原 `.git` 目录移到项目外。

精确备份位置、bundle 摘要、原始 Git tree 与整合后源码摘要见 `engine-origins.json`。备份目录中 `manifest.json` 保存整合前的逐文件 Git blob 与模式。需要查旧历史时可对备份中的 `.git` 使用 `git --git-dir=/备份路径/llama.cpp.git log`，或将对应 bundle 克隆到另一个目录；不应把 `.git` 直接放回当前受顶层 Git 管理的引擎目录。

原 `~/work/llama-vk`、`~/work/fa-vk` 与生产目录均保持不变。

## 跟踪范围

上传两个引擎的源码、许可证、脚本、配置和文档。排除模型、实际音频、数值输出、运行环境、构建产物、私钥与日志。原引擎中的 `fa_logits.bin`、测试 MP3、历史日志和一个 `.key` 扩展名的设计文件不进入此次公开源码快照；原文件仍留在服务器，完整原始历史在项目外备份。

`engine-origins.json` 明确列出原仓库中未纳入公开快照的文件。源码摘要针对顶层 Git 纳入的引擎文件，不能与原仓库整体 tree SHA 混为一谈。

## 版本与验证

`scripts/source_versions.py` 记录顶层提交号、原引擎提交号、当前引擎源码摘要、文件数及修改状态。初始摘要只在整合时登记一次；未来修改源码不会覆盖初始来源记录。

`scripts/build.py` 使用上述记录，兼容尚未首次提交时顶层提交号为空的情况。`scripts/verify_workspace.py` 检查引擎由顶层 Git 管理，保留旧实验与生产文件的校验，不再要求引擎目录存在独立 Git 或始终停留在原提交。

本次 Git 整合不改推理源码、不重新加载模型，也不等价于再次复现历史性能。已有二进制和原构建报告继续保留真实来源，后续构建才会登记新的顶层提交。
