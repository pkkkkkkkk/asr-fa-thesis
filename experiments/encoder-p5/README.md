# P5 默认同步路径的轻量回归

基于 `0d828d0` 的隔离构建，使用合成 16 kHz 单声道 PCM16 WAV，经 `/v1/audio/transcriptions` 调用实际 llama-server。单 slot、关闭 prompt 缓存，正常请求生成上限 8 token。设置协议 v2 Manifest 并移除 `MTMD_AUDIO_ASYNC_PREFETCH` 后，真实 midpoint 默认同步路径 25/25 请求成功，41 窗均未命中预取。八种窗长分别作为单窗和 800 帧后的尾窗，另测 99、101、799、801、1599、1601、2401 帧及 100、1000 帧重复请求。逐窗 Prefill token 顺序与预期一致，提示总数均为音频 token 加 15，重复输入的文本及计数一致。

未设置 Manifest 时 GPU 路径通过；显式启用预取后 1000 帧请求 2/2 窗命中，文本及计数与默认同步一致。含每形状一次预热，共 51 次 NPU 调用、241 次 XRT 完成。另用模拟 worker 在默认同步模式注入第二窗 NaN、半 ACK 超时、断连、错误 ACK；连续四次 NaN 后同一服务恢复成功，三种通信故障均隔离故障窗长并保持其他窗长可用。测试结束后进程、共享内存、Socket 和 XRT 上下文清理通过。只验收功能与可控故障，未评估真实识别质量、多 slot 并发、速度或 ASR＋FA 完整流水线。

## 复现

在 aup 仓库根目录运行。使用从当前源码构建、带协议 v2 的实验版二进制，旁边需有配套 libmtmd.so.0 和 libllama-server-impl.so。其余共享库来自 results/build-mtmd-npu/bin。输出目录必须是新目录。

```bash
~/work/fa-npu/venv/bin/python -B scripts/check_midpoint_p5.py \
    results/integration-fix/p5build-78a6ce51/bin/llama-server \
    results/integration-fix/p5-recheck-01/test --port 8096
```

本次原始记录在服务器 `results/integration-fix/p5run-0d3793b6/test/`。本次在既有 out-of-tree 构建基础上重编 mtmd.cpp、mtmd-helper.cpp、mtmd-npu-bridge.cpp、server-common.cpp、server-context.cpp，复用其余对象并单独链接，构建记录在 `results/integration-fix/p5build-78a6ce51/`。运行时核对实际加载的动态库。二进制与脚本 SHA、各请求预期窗长、实测音频 token 序列、硬件计数和退出状态见 [summary.json](summary.json)。

音频按 (有效帧数 − 1) × 160 生成采样点。日志中逐窗 decode 批次的 token 数与预期逐个比较，再按 worker 复核 XRT 命令总数。正常组三个模式串行启动，全程最多一个 ASR 实例，八进程 daemon 由同步和异步组先后独占。故障组生成上限 4 token，通信截止时间 500 ms。三个通信故障各发两次失败请求，第二次未再访问对应 worker，随后 100 帧请求返回 200。故障通道恢复依赖重建桥接。

执行时持有两个实验锁，限制两个逻辑 CPU，启动可用内存至少 16 GiB，运行保留 8 GiB，进程地址空间上限 12 GiB，树 RSS 采样停止线 8 GiB。正常组树 RSS 采样峰值约 3.53 GiB，主机最低可用约 18.41 GiB。仅记录功能回归的资源情况。
