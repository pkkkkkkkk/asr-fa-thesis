# 宽 Gemm 与注意力 MatMul 的缺输出诊断

2026-12-10，HX370、Ryzen AI 1.9／VitisAI ORT 1.30.0 下，保存的 1024 列单位矩阵负例再次复现。按输出列拆分可恢复 K=1024 的单位矩阵和首层 Q 投影。FFN 降维 K=4096 需要同时拆分输入维度，当前验证使用每个 Gemm 的 K≤1024、N≤512。

分块计算采用 `Y_j = Σ_k X_k W_jk^T + b_j`，偏置只加入一个部分结果，部分结果在图内相加，再按输出列 Concat。CPU 先检验改写与原始同源图的形状、有限值及浮点表示误差，NPU 执行保存算子分配、ORT profile、硬件提交／完成和输出。

首层 block 的中间输出另定位到注意力 QK MatMul 的后 8 个 head 全零。将两个注意力 MatMul 分别按 head 切成二维矩阵乘法，再在图内恢复 head 维度后，首层 block 可以全图在 VAIML 执行，合成 Mel 来源输入的相对 L2 约 0.0068–0.0076。

方形单位矩阵、4096维输入分块求和以及16-head选择矩阵三个独立控制的改写输出均逐元素正确。同源首层线性层和 block 的数值可接受性继续记录为待验证。本文覆盖首层和控制图；完整24层 Encoder 的后续记录另见 `experiments/encoder-deployment/`。

2026-12-11补充了紧凑的 `tile1024x512-heads3d` 表示：Split均分16个head，每个MatMul保留长度为1的batch维度，再Concat恢复。精确注意力控制全部元素正确；首层block优化后142个VAIML节点，三个输入各三次输出与先前298节点的二维head版本逐字节一致。最初显式Split尺寸被SDK当作外部张量读取而导致形状推导失败，移除可由形状确定的尺寸输入后解决；原失败记录保留。

## 入口

在 `/home/aup/work/asr-fa-thesis` 执行。每次命令返回独立结果目录，检查该目录的 `result.json` 后再串行启动下一项。

```bash
python3 -B scripts/wide_gemm_probe.py launch identity split512
python3 -B scripts/wide_gemm_probe.py launch ffn-down tile1024x512
python3 -B scripts/wide_gemm_probe.py launch block tile1024x512-heads
python3 -B scripts/wide_gemm_probe.py launch audit original
```

`original` 提供原图对照，`split512/256/128` 仅拆输出列，`tile1024x512` 同时拆输入维度和输出列，`tile1024x512-heads` 继续对三维注意力 MatMul 按 head 计算。`-taps` 变体暴露中间输出，用于定位首个异常节点。增加输出会改变图优化与放置，本批 tapped block 有一个 CPU Transpose，需结合各自的分配报告解读。

当前来源包括固定的无SFT控制图、M3同源首层 Q／FFN／conv_out 和首层 block。历史零／随机Mel来源的中间张量沿用原工件，每项另增加固定种子72115的独立合成输入，三个输入各执行三次，运行中检查重复一致性。

## 资源与追溯

任务使用私有 tmux，继承两个逻辑CPU的亲和性、每进程6 GiB地址空间上限、子进程树RSS采样4 GiB停止线、主机4 GiB可用余量和540秒子任务截止，入口外层600秒TERM截止。RSS每0.25秒采样，清理自己创建的进程及后代。该后端的内存预算以地址空间与采样RSS口径记录。

模型、参数、合成输入／输出、编译缓存与日志保存在服务器忽略目录 `results/wide-gemm/`。当前入口执行结果目录内的 runner 快照。较早任务的 runner 快照及版本差异随各自运行记录保留。原始门槛文件及历史实验结果继续保留。

`audit_wide_gemm.py` 重算保存输出的误差，核对来源摘要、图摘要、形状／有限值、分配及执行记录。早期任务仅保存首份输出，重复一致性的证据来自运行时的逐次断言、`stable_runs=3`及硬件执行计数。早期缺失的独立输入CPU参考在审计时按原生成方法重算。审计记录分别标记精确控制正例、原图缺数据负例、准备工具错误和数值可接受性待验证的测量结果。

最新保存证据审计为 `results/wide-gemm/20261211T080957Z-39a30f-audit-original/audit.json`，核验20项完整测量、182次已返回NPU调用，含两次原始block负例调用；审计没有新增NPU推理。公开汇总见 [summary.json](summary.json)。
