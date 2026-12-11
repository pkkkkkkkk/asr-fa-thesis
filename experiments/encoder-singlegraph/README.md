# 完整Encoder单session部署路线与标准整图历史边界

2026-12-11，预编译NPU子图已合成一个ONNX、一个ORT session的完整Encoder原型，输入`[1,128,800]`，输出`[104,2048]`。两种合成Mel各调用三次，合并session共198次NPU提交／完成，输出与此前分段NPU链路逐字节一致。CPU只执行输入拆分与拼接。现阶段以这条已执行路线为主线；原batch8标准图的一次性编译保留历史边界和工具，不再作为主要攻关任务或当前部署验收前置条件。

## 预编译子图合并：已执行

复用[前一阶段](../encoder-deployment/README.md)已验证的26份NPU编译缓存，将前端、24层Transformer及末投影封装成33个EPContext节点：前端复用8次，后接24层及投影。调用者只创建一个ORT session、传入整窗Mel并取得最终embedding，不在Python中逐层交接。每层注意力仍覆盖完整104个token，位置表每13个token重置。

原始封装图42节点，包含8个CPU Slice及1个CPU Concat。ORT把8个Slice融合成一次Split，实际每次完整调用为33个VitisAI kernel、1个CPU Split和1个CPU Concat；六次调用共198／12个NPU／CPU kernel事件。各源图均为VAIML计算，没有Conv、Gemm、注意力或其他模型算子回退CPU的记录。此方案仍含主机侧的缓冲交接，没有验证设备缓冲零拷贝。

缓存封装需要唯一的子图名、一个main context及连续索引，并把26份原生子图重新打包的`compiled.rai`与`context.json`一起纳入EPContext归档。只改原生路径而未纳入RAI时，运行时只加载首份子图，出现`subgraph block00 not found`；原尝试记录保留。打包签名只标识本次封装，不表示联合编译成功，不改SDK或二进制执行载荷。

正式记录为`results/encoder-context-full/20261211T084511Z-5c8e00/`，子进程退出0。独立审计`audit-a9983c/audit.json`重新提取合并RAI及26份原缓存，核对156份原生执行载荷文件逐字节一致；仅允许分区元数据的modelname重命名。审计同时核对六份完整输出、输入来源、profile、XRT计数和资源清理，结论为`passed_saved_evidence_audit`，未新增设备推理。此前首次成功任务`20261211T083825Z-36618e`也取得同样的六次完整输出。

| 合成Mel | 最终最大绝对差 | 最终平均绝对差 | 最终相对L2 |
|---|---:|---:|---:|
| 零 | 0.010728968 | 0.001384876 | 0.067042457 |
| 随机 | 0.049710017 | 0.001146307 | 0.101581559 |

比较对象沿用前一阶段的同源M2 CPU FP32完整Encoder参考。合并组织相对分段NPU输出的三项误差全部为0。该轮覆盖800帧合成输入；后续真实Mel执行见下节链接，数值可接受性、识别质量及完整部署成本继续待验证。可行性调用的墙钟不作为稳定延迟或加速结论。封装准备另对26份源图各执行一次缓存输出校验，没有混入六次完整Encoder调用计数。

```bash
python3 -B scripts/run_encoder_context_single.py launch
python3 -B scripts/run_encoder_context_single.py audit \
  /home/aup/work/asr-fa-thesis/results/encoder-context-full/20261211T084511Z-5c8e00
```

任务独立于SSH，使用共享锁、两个逻辑CPU亲和性、每进程12 GiB地址空间、8 GiB采样RSS停止线、主机8 GiB余量、1200秒子任务及1500秒外层截止。审计使用6 GiB地址空间、4 GiB采样RSS停止线、180／240秒截止。监护仅TERM清理自己的进程。

## 现阶段主线与下一步

400／500／700帧[尾窗合成验证](../encoder-tail-windows/README.md)、同批6条录音的[真实Mel核查](../encoder-real-mel/README.md)及[完整调用成本测量](../encoder-call-cost/README.md)均已完成。当前NPU按shape隔离进程的单请求Encoder耗时约为GPU的2.918倍，尚无完整调用延迟收益；GPU继续作为延迟基线。后续优化或协同价值需新证据，数值可接受性及最终识别质量仍待验证。

原batch8标准算子图未完成编译的事实保持不变，相关断言、超时、退出码、工具及产物保留供复查；不安排例行重试。

## 标准算子整图：历史编译边界，非当前前置条件

800帧前端、位置处理、24层Transformer和末投影另合成标准ONNX图，原二维head表示6360节点，紧凑三维head表示2616节点，两者均含1,270,330,240字节外部FP32权重。

前端将原四维Transpose再Flatten改成先合并通道／频率、再做三维Transpose及Flatten，卷积继续按输入通道64、输出通道120分块，Gemm继续采用K≤1024、N≤512分块。Transformer沿用已验证的逐head二维MatMul。位置表按原13个位置重复8次，所有层保持104-token注意力。

### CPU校验

| 合成Mel | 最大绝对差 | 平均绝对差 | 相对L2 |
|---|---:|---:|---:|
| 零 | 1.043081284e-7 | 1.468905199e-8 | 6.946643844e-7 |
| 随机 | 1.639127731e-6 | 2.121527012e-8 | 2.026887648e-6 |

比较对象为M2保存的同源CPU FP32完整Encoder输出。CPU表示对照在NPU编译前执行，冻结检查上限为最大绝对差1e-4、平均绝对差1e-5、相对L2为1e-4。

后续紧凑注意力使用等分Split和batch1 MatMul，减少原逐head二维表示中的Slice／Reshape。精确选择矩阵控制全部逐元素正确，首层block优化后142个节点均为VAIML，三种输入的主输出与原298节点方案逐字节一致。`--compact-heads`在拼图时从原始同源block生成该表示，保持各层的104-token注意力。

### 编译结果、入口与资源

| 任务 | 结果 |
|---|---|
| `20261211T021213Z-c3d3ec`，6360节点 | CPU校验通过；NPU初始化触及4 GiB采样RSS停止线，退出-15，未执行 |
| `20261211T022009Z-1cccd3`，同图提高至8 GiB停止线 | 1800秒编译超时，退出-15，未完成session；采样RSS峰值约4.80 GiB |
| `20261211T032311Z-552eb3`，2616节点 | CPU校验通过；1800秒编译超时，退出-15，未完成session；采样RSS峰值约5.02 GiB |

三项保存证据审计均通过，模型结果仍为未完成编译／未执行。编译器预报告的100%支持和一个VAIML候选分区不等于生成可执行模型。

从服务器工程根目录执行。`--frontend`指向包含800帧CNN及conv_out的等价图，工具拼入完整位置处理、24层及投影，并生成全新的单图和权重文件。

```bash
python3 -B scripts/run_encoder_singlegraph.py launch \
  --frontend /home/aup/work/asr-fa-thesis/results/frontend-npu/20261211T020257Z-861dbb-front800-flat3-ctile-tile1024x512/model.onnx
```

`--reuse /absolute/previous-run`复用摘要一致且CPU检查通过的单图，保留上一任务记录，生成新目录后仅重试NPU阶段。`--storage`提供官方支持的`auto`、`unvectorized`、`vectorized`布局，当前优化级别为1。[AMD编译配置说明](https://ryzenai.docs.amd.com/en/latest/modelrun.html)

准备和CPU校验各限制540秒，整图NPU编译／执行限制1800秒，外层截止3000秒。任务独立于SSH，持有共享实验锁并保持2个逻辑CPU亲和性。初次任务在每进程6 GiB地址空间、4 GiB采样RSS停止线下停止于NPU初始化。随后任务使用每进程12 GiB地址空间、8 GiB采样RSS停止线，并保留主机8 GiB可用余量。资源监护仅TERM清理自己的任务进程。

源模型、外部权重、输入／输出、编译日志、profile、XRT记录及资源trace均保存在服务器`results/encoder-singlegraph/`。准备、CPU检查和NPU阶段分别使用独立进程。审计使用保存数组重算误差并核对摘要。

```bash
OPENBLAS_NUM_THREADS=2 taskset -c 0,1 timeout --signal=TERM 120s \
  /home/aup/work/fa-npu/venv/bin/python -B scripts/audit_encoder_singlegraph.py /absolute/completed-run
```

原batch8卷积通道分块图仍触发`DataFormat.cpp:1167`。将四维Transpose改成先合并通道／频率、再三维Transpose的前端，在auto和unvectorized两种设置下均于540秒编译超时；预算内未见该断言，尚不能判定已解决。时间轴零间隔重组在CPU语义对照通过、291个优化节点分配VAIML后，第一次设备调用以`qds_device::wait()`错误退出-6，没有有效输出。所有负例保持原状态。

最终单图结果与证据索引见[summary.json](summary.json)。
