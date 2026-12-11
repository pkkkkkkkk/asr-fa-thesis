# 前端布局与完整Encoder分段NPU执行

2026-12-11，在HX370、Ryzen AI 1.9／VitisAI ORT 1.30.0上，卷积通道分块和既有矩阵改写使单100帧前端完成NPU执行。完整Encoder随后通过前端、24个Transformer block和末投影的顺序NPU图执行，输入为M1保存的零／随机合成Mel `[1,128,800]`，最终输出 `[104,2048]`。

本文保留分段执行阶段的证据。当前部署主线已推进到[预编译子图合并后的单ONNX／单session方案](../encoder-singlegraph/README.md)；旧阶段审计中的剩余事项反映当时记录，原batch8标准图的一次性编译不再作为当前主要攻关任务或部署验收前置条件。

## 前端图改写

三层stride-2 Conv保持原权重、pad和Erf GELU。输出通道按120划分，输入通道按64划分，部分卷积在图内相加，偏置仅加一次，完整卷积结果经过原GELU后按通道拼接。conv_out继续采用K≤1024、N≤512的矩阵分块。单块前端包括原位置表的前13行相加。

800帧窗口按原模型语义拆成8个100帧卷积块，得到8段 `[13,1024]`，CPU按原次序拼成 `[104,1024]`。每个Transformer block的注意力都覆盖完整104个token和16个head。模型计算使用NPU，CPU负责缓冲交接和调度，另执行诊断所需的参考计算。

原批量8的前端在Gemm改写后仍触发`DataFormat.cpp:1167`。单100帧原卷积前端越过该断言后出现AIE资源映射失败，通道分块后完成三层Conv、conv_out和位置处理的NPU执行。显式展开8块的单图在540秒预算内未完成编译，由监护停止，退出-15，记录归入编译超时。

## 完整执行与误差

部署记录位于服务器 `results/encoder-deployment/20261210T165040Z-c966bf/`。前端、24层block及末投影共26段，全部记录VAIML分配和VitisAI kernel执行，共426次XRT完成。

每段先用CPU参考输入检查局部改写，再接收上一段实际NPU输出进行完整串联。零／随机输入各形成一条完整Encoder链路。每段的每种输入连续调用三次并检查主输出逐位一致，保存首份输出。部署过程逐段初始化和释放session，记录中包含编译、CPU诊断和初始化成本。

| 原始合成Mel | 最终最大绝对差 | 最终平均绝对差 | 最终相对L2 |
|---|---:|---:|---:|
| 零 | 0.010728968 | 0.001384876 | 0.067042457 |
| 随机 | 0.049710017 | 0.001146307 | 0.101581559 |

比较对象为同源M2 CPU FP32完整Encoder输出。带中间输出的CPU参考对原M2保存结果的最大差约8.3e-7。当前数值可接受性及最终识别质量待验证。当前覆盖固定800帧窗口，两条完整合成输入链路，其他窗口形状、真实录音及完整调用性能仍需相应验证。

## 执行入口

从服务器工程根目录运行。每次返回唯一目录，使用`result.json`查看进度与结果。

```bash
python3 -B scripts/run_encoder_deployment.py launch
python3 -B scripts/run_encoder_deployment.py audit \
  /home/aup/work/asr-fa-thesis/results/encoder-deployment/20261210T165040Z-c966bf
```

`prepare`在受限CPU子任务中复核M1/M2来源，保存全链路中间参考并导出24层和投影。`chain`生成当前阶段在实际NPU输入下的CPU诊断参考。NPU子任务复用`wide_gemm_probe.py`的Gemm分块、逐head MatMul和严格provider检查。

前端局部图可分别复查。

```bash
python3 -B scripts/wide_gemm_probe.py launch front100-conv1-ctile tile1024x512
python3 -B scripts/wide_gemm_probe.py launch front100-convs-ctile tile1024x512
python3 -B scripts/wide_gemm_probe.py launch front100-pos-ctile tile1024x512
python3 -B scripts/wide_gemm_probe.py launch front800-unrolled-ctile tile1024x512
```

每个子任务使用2个逻辑CPU亲和性、每进程6 GiB地址空间上限、RSS采样4 GiB停止线、主机4 GiB余量和540秒截止。完整串联的外层截止为3600秒，单图实验和审计外层为600秒。私有tmux任务独立于SSH，使用共享实验锁串行执行。原始模型、参数、输入／输出、profile和编译日志保留服务器忽略目录。

原审计位于该部署目录的`audit-e5ecc9/audit.json`；补充前端单图负例后的最新审计为`audit-9d2b3b/audit.json`，均为`passed_saved_evidence_audit`。它核对保存输出、390个Transformer／投影原始参数张量摘要、算子分配、profile、XRT计数及完整链路最终误差，并逐字节检查上一段NPU输出与下一段实际输入的连接。时间轴重组的前端虽然编译完成，但第一次执行出现`qds_device::wait()`设备错误，没有有效输出；它没有计入可执行方案。任务结束后无本轮进程、私有tmux会话或NPU硬件context残留。公开记录见 [summary.json](summary.json)。
