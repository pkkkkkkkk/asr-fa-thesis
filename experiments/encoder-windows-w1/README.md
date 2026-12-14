# W1 补齐四种静态主干

从均衡版 400 帧的两段未分块 ONNX 生成 13／26／39／78 token 静态主干，重建 conv_out 的重排尺寸及块内重复位置表。按层核对 16 个 head 的完整注意力。100／200 帧复用 u1 一次／两次，300／600 帧复用 u3 一次／两次。M1 零／随机输入逐频带截取，未加校准的组合 FP32 对 M2 动态图 8 组对照最大相对 L2 为 1.564×10⁻⁶。组件复用 O3、lite、tp_size=2 和抢占，每个组件在同输入 CPU 参考下做两例各三次，重复字节稳定。阶段仅确认组件支持及执行。

在服务器仓库根目录执行 `python3 -B scripts/run_encoder_windows.py launch w1`。该命令返回唯一运行目录名。以 state.json 的 complete 和汇总为准，依赖上游原始工件。任务持有共享锁，使用两个逻辑 CPU，要求启动可用 ≥16 GiB、运行保留 ≥8 GiB。CPU 子进程地址空间 6 GiB、树 RSS 采样停止线 4 GiB，NPU 分别为 12／8 GiB。资源见汇总，各阶段原始数组和日志仅保留在服务器。

运行目录为 `results/encoder-windows/w1-20261214T051618Z-4d76e9/`。详见 [summary.json](summary.json)。本阶段仅涉及独立 Encoder，未评测 ASR 转写质量、FA 或完整请求。
