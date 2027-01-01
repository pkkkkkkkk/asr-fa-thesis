# ASR / FA 异构协同推理毕设工程

本目录在服务器 `/home/aup/work/asr-fa-thesis`，从已有 GPU 实验版本继承代码。生产目录与原实验目录保留，新增开发在这里进行。

[AISHELL-1 独立录音终验](experiments/aishell-final/README.md)已完成 1,000 条录音的单请求性能与识别质量评测。与全 GPU 的 ASR 相比，同步 `pooled` NPU 音频塔将完整请求平均延迟从 508.19 ms 降至 453.04 ms，CER 从 7.563% 变为 7.625%。[配对统计与审计记录](experiments/aishell-final/main.json)覆盖三组共 3,000 次请求。独立并发终验尚未执行。

[ASR Decode 热点与批处理分析](experiments/decode-probe/README.md)比较固定批宽 Vulkan 前向与在线合批情况。[Prefill 与 Decode 调度实验](experiments/prefill-schedule/README.md)进一步对照新请求接纳策略和采样器异步初始化，附独立构建、启用及复核方法。

[ASR Prefill 与 FA Encoder 错峰实验](experiments/fa-stagger/README.md)比较立即提交、固定延迟与首 token 触发。延后 FA 编码会改变与 ASR 生成的重叠，当前保留立即提交。

[人工校准时间边界真值评测](experiments/fa-groundtruth/README.md)在公开中文人工校准测试集 `wordvoice-5a-human`（200 句、11,002 边界）上对照官方 PyTorch CPU FP32、统一 `llama-fa` GPU F16 及端到端 GPU/NPU 完整流水线，收口 FA 绝对时间边界质量边界。

## 目录与版本

- `engines/llama.cpp/`：ASR 引擎与默认 FA 后端，继承 `bcb1519`，由顶层 Git 管理。
- `engines/qwen3-asr-cpp/`：原 FA 基线引擎源码，继承 `bfc205e`，由顶层 Git 管理。
- `pipeline/`：两阶段 FA 与 ASR 重叠编排。
- `npu/`：Encoder 导出、编译检查、存储转换和资源验证工具。
- `configs/`：运行路径与配置。
- `scripts/`：构建、启动、放置实验、阶段计时和无模型迁移检查。
- `results/`：新构建、检查和实验输出，默认不纳入 Git。
- `docs/`：长期通用的项目说明、基线登记、源码来源和管理约定。
- `experiments/`：按阶段保存可公开、纳入 Git 的实验汇总与证据索引，例如 [完整Encoder单session部署汇总](experiments/encoder-singlegraph/README.md)。原始运行工件仍留在服务器 `results/`。

顶层 Git 统一管理两个引擎源码、编排、配置、脚本和文档。在项目根目录使用 `git status` / `git diff` 即可查看全部源码改动。原来两个引擎的 Git 元数据与完整历史 bundle 已备份到项目目录外。初始来源、源码摘要与备份位置见 `docs/engine-origins.json`，原实验程序摘要见 `docs/baseline-inventory.json`。

后续构建记录顶层仓库提交号、继承的引擎提交号和当前引擎源码摘要，见 `scripts/source_versions.py`。单仓库整合方式见 `docs/SINGLE_REPOSITORY.md`。

## 配置与共享资源

默认配置为 [configs/llama-fa.json](configs/llama-fa.json)。ASR 与 FA 共用 llama.cpp，FA 使用 `llama-fa` 与 F16 模型，详见[构建、启动及合成语音验证](experiments/fa-llama/README.md)。复现 qwen3-asr-cpp 的 Q8_0 基线时，显式添加 `--config configs/baseline-gpu.json`。配置优先级为命令行 `--config`、环境变量 `THESIS_CONFIG`、项目默认值。配置文件内的相对路径始终以项目根目录解析。

ASR/FA 可执行文件来自本目录独立构建。现有模型、Slaney 滤波器、NPU SDK/venv、官方参考权重和历史 NPU 导出工件通过配置引用，不复制、不覆盖。真实音频仍在原位置；迁移检查不读取真实录音或转写。

```bash
cd ~/work/asr-fa-thesis
python3 scripts/project_config.py --check
python3 scripts/run_pipeline.py --dry-run
python3 scripts/run_placement_ab.py --dry-run
python3 scripts/run_asr_profile_baseline.py --dry-run
python3 scripts/run_npu.py --dry-run compile
```

## 构建和检查

`bash scripts/build.sh` 默认在 `results/build-mtmd-npu/` 构建 llama-fa、llama-server、llama-mtmd-cli 和 llama-bench。需要重新构建旧基线时，执行 `bash scripts/build.sh --config configs/baseline-gpu.json`，使用原先两个引擎各自的 build 目录。入口检查至少 9 GiB 可用内存，以用户服务限制为单编译任务、1 核 CPU 配额、6 GiB 内存、禁用 cgroup swap。可先执行 `bash scripts/build.sh --dry-run` 查看命令。

```bash
python3 scripts/check_migration.py
```

上述检查使用临时 HTTP ASR 桩和 FA CLI 桩、合成静音 WAV，检查路径、协议合流、错误释放和子进程退出；不会加载实际模型。

构建同时关闭 `LLAMA_BUILD_UI` 和 `LLAMA_USE_PREBUILT_UI`，避免该版本在关闭 UI 源码构建后仍尝试联网下载预制 Web UI；ASR HTTP 接口保留。

## 启动与实验

毕设默认配置下，GPU 与 NPU 都开启 ASR 的 DRY 序列惩罚和重复早停。DRY 在采样时抑制重复，早停在长重复仍然出现时结束生成。两者均只作用于 ASR。以下参数适用于 `scripts/run_pipeline.py` 和两个 AISHELL 测量入口。

| 策略 | 追加参数 |
|---|---|
| 两者开启 | 无，或 `--repeat-guard --asr-dry` |
| 仅 DRY | `--no-repeat-guard` |
| 仅早停 | `--no-asr-dry` |
| 两者关闭 | `--no-repeat-guard --no-asr-dry` |

用 `python3 scripts/run_pipeline.py --dry-run` 查看 `repeat_guard` 和 `asr_dry`。历史 `configs/baseline-gpu.json` 使用旧二进制，默认双关。

在已获授权、生产服务按规范停止、没有其他 ASR/FA 模型进程的测试窗口中：

```bash
python3 scripts/run_pipeline.py
# 前台运行，Ctrl+C 停止本次启动的 ASR/Pipeline，由 Pipeline 关闭自己的 FA。
```

默认使用 8090 / 8766、ASR 8/8 线程、FA 12 线程、单 slot 和上下文 4096。ASR `-ngl 99`、音频编码器卸载 GPU，FA `both`。launcher 拒绝已有模型进程，检查至少 8 GiB 可用内存，运行中监控内存并在退出时 terminate + wait。

在同一配置下，`python3 scripts/run_pipeline.py --encoder npu-sync` 可切换至八窗口 midpoint ASR Encoder，默认限单 slot（仅门控或多 slot 实验通过 `--allow-experimental-multislot-npu` 显式开启）。启动器管理八个常驻 worker 和协议 v2 Manifest，只有 ASR 收到 Manifest，FA 仍用 Vulkan。使用 `--encoder gpu` 切回 GPU。两组均通过 `POST /pipeline` 接收音频，单请求配对见 [AISHELL-1 配对实验](experiments/aishell-pipeline/README.md)，并发扩展与竞争归因见 [并发与竞争归因实验](experiments/concurrency-attribution/README.md)。

放置实验使用 `scripts/run_placement_ab.py`，输出在 `results/placement/`；阶段计时使用 `scripts/run_asr_profile_baseline.py`，输出在 `results/asr-profile/`。后者保留原来对计时补丁的对照校验，`original_asr_binary` 是明确登记的历史对照，不能误当作本次开发的 ASR。

真实样本实验按原隐私授权范围执行，音频和转写留在服务器，实验文件仅保留数值与汇总。

## NPU

```bash
source npu/activate_npu.sh
python -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())'
```

新工具默认输出到 `results/npu/`，临时文件在其 `tmp/`。导出和外部权重转换复用 `npu_export_python` 指定的 CPU 环境（含 qwen_asr），编译和 quicktest 使用 `npu_runtime_root` 下的 AMD 运行时；这两个既有环境不能混用。不修改全局环境、驱动或固件。

```bash
# 先检查命令；实际执行时去掉 --dry-run，并按任务调整预算。
python3 scripts/run_npu.py --dry-run export
python3 scripts/run_npu.py --dry-run compile -- --run-name my-encoder-compile
python3 scripts/run_npu.py --dry-run externalize
python3 scripts/run_npu.py --dry-run quicktest
```

实际执行通过独立 systemd 用户服务限制内存、CPU、时间和 swap，并记录实际 cgroup 资源。若预算不能留出 4 GiB 主机余量，入口会拒绝开始。编译入口优先使用新输出的 ONNX；没有新输出时显式复用 `npu_seed_dir` 中已校验的导出工件。

详见 `docs/MIGRATION.md`；单仓库管理见 `docs/SINGLE_REPOSITORY.md`，服务器 GitHub 认证与日常提交方式见 `docs/GITHUB.md`。
