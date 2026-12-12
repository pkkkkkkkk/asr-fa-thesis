# Encoder数值与延迟来源：独立保存证据审计

2026-12-12，独立读取服务器保存数组和事件完成复算，没有新增模型、ORT或设备推理。当前保留预编译子图合并、四个shape隔离进程和GPU延迟基线；数值可接受性及人工标注下的识别质量仍待验证。

## 核验范围

| 证据 | 独立核验 |
|---|---|
| 原26段部署 | 142份首输出、来源SHA、形状、有限值、三项误差、层间字节连接、provider、426次历史XRT完成及资源退出 |
| 新逐层分析 | 52行、480份数组元数据；累计、实际链输入本层、CPU参考输入本层三类误差；token／通道分位与报告索引、传播向量及平方范数交叉项 |
| CPU后缀与节点反事实 | 16份后缀最终输出、130组CPU节点比较、116份已保存模拟输出；统一参考分母、残差方向、BF16中点例与参数／入口改变计数 |
| 三输出独立图 | CPU准备通过；编译出现`VAIML-BE-TPGEN 9042`／`VAIML-COMPILE 1000`，298节点分配CPU、无推理输出，保持负例 |
| 二维加权V独立图 | 原Transpose／Reshape及CPU字节逆映射、24份输出、三次重复、12份主输出与原NPU字节相同；64个head／输入组合无整head缺失，298 VAIML、12次XRT完成 |
| 真实Mel | 6条录音、12窗的三对张量与完整录音拼接；重复输出、缓存摘要、provider和1137次历史XRT完成 |
| 调用成本与新计时诊断 | 原四轮24组GPU／NPU配对；新92次NPU窗口、48窗无推理IPC对照、2887次XRT完成；注册ID、worker序号、profile、嵌套区间、时钟域和退出清理 |

原26段每个输入只保存首输出，三次一致性由原执行断言与计数证明；新二维图保存了全部重复输出，两者分别登记。原生缓存载荷的提取证明继承已通过的单session／尾窗审计，本轮重核缓存摘要，没有调用SDK重新提取。已有四个前端独立切图的说明和来源见[数值分析](../encoder-error/README.md)，其原切图边界与完整前端分别解释。

## 真实Mel的完整录音比较

先按原顺序拼接首尾窗，再对6条完整录音等权统计；下表为相对L2的均值。

| 比较 | 使用该对参考的分母 | 全部统一为同条GPU embedding范数 |
|---|---:|---:|
| M2 CPU − 原GPU | 0.022086 | 0.022086 |
| NPU − M2 CPU | 0.087392 | 0.087280 |
| NPU − 原GPU | 0.091564 | 0.091564 |

CPU与GPU本身存在差异，不能把NPU对GPU的全部差异归于NPU；各差向量也不能按范数直接相加或换算成误差来源占比。三对余弦均值分别为0.999748／0.995954／0.995538。完整匿名汇总见[summary.json](summary.json)，没有新增转写或质量评价。

## 结果判读与继续条件

[数值分析](../encoder-error/README.md)显示前端已有偏差，后段传播需要关注。随机block21→22→23累计相对L2约0.031699→0.041720→0.077760；同一实际输入仅将block23改走CPU，累计误差仍约0.072570。NPU前端后接全CPU后缀，零／随机最终相对L2仍约0.059267／0.095861。这些是CPU反事实，不能当作已部署混合方案、精度恢复承诺或线性归因。简化BF16边界和FP32分块求和顺序也不足以解释已观测残差；没有改变历史合成工程门槛。

[新调用内部诊断](../encoder-latency/README.md)的原路径A／轻探针B完整录音均值为317.073／317.258 ms。B的两个`session.run`合计315.899 ms，占完整边界约99.57%；完整边界中session外时间约1.359 ms。独立profile组P中，前端和24层Transformer的主机EPContext区间并集分别为163.414／153.358 ms／录音。区间含运行时、转换、设备交接、执行及等待，不等于纯设备计算。

本轮未重跑GPU。保留[原四轮基线](../encoder-call-cost/README.md)GPU109.131 ms、NPU318.449 ms及24组均未更快的结论。仅在其他测得项固定的算术情景下，删除B全部session外时间仍为315.899 ms；独立P只删前端或只删24层这一类EPContext仍分别为157.587／167.643 ms。它们不是实际实现下界或可回收优化量。

当前暂停把IPC优化、合进程、单层高精度或分块求和顺序作为主要改造方向。继续性能迁移应提供前端与Transformer两个主要范围的可验证联合节省，或新的ASR／FA协同收益证据；精度定位聚焦前端与后段传播。GPU基线、现有图和四进程隔离方式保留。审计通过只表示证据与计算核验通过，不表示性能、数值接受或最终质量通过。

## 记录与复现

通过的完整审计为服务器`results/encoder-diagnostics/20261212T041521Z-f8cd3b/`。`summary.json`及`private/`是私有完整报告，含细组和旧单次profile；只将白名单生成的`public-summary.json`作为本目录的公开`summary.json`。公开内容仅含跨全部6条录音的汇总、合成结果、来源与总计，不含逐条记录、单窗shape耗时或私有记录摘要。

入口为`scripts/audit_encoder_diagnostics.py`，小型无模型检查为`scripts/check_encoder_diagnostics.py`。从服务器项目根目录运行，替换为已完成且已排期允许审计的目录：

```bash
python3 -B scripts/audit_encoder_diagnostics.py launch \
  --error-run results/encoder-error/20261212T023852Z-f4a144 \
  --suffix-run results/encoder-error/suffix-20261212T024256Z-3a0961 \
  --rounding-run results/encoder-error/nodes-20261212T024746Z-534ba8 \
  --tap-run results/encoder-error/block23-taps-20261212T025719Z-8f93a8 \
  --head-run results/encoder-error/block23-heads2d-20261212T041210Z-55cefe \
  --latency-run results/encoder-latency/20261212T025052Z-1187bb \
  --latency-summary results/encoder-latency/20261212T025052Z-1187bb/clock-clarified-v2/summary.json
```

每次创建新目录，私有tmux独立于SSH并持项目共享锁；2个逻辑CPU、每进程6 GiB地址空间、4 GiB树RSS采样停止线，启动可用16 GiB／运行保留8 GiB，子任务300秒、外层600秒，持续落盘，仅TERM核对过的自有PID。正式审计约6.643秒、采样树RSS峰值约0.170 GiB、主机最低可用约23.058 GiB，退出0、无自有子进程残留，原生产模型进程状态不变。

首次审计`20261212T040943Z-9b45d8`因错误码空格解析而退出1，修正后重读保存证据通过，没有重跑模型；旧失败报告保留。旧节点任务`nodes-20261212T024522Z-556d26`不进入统计，正式数值来自保存全部模拟输出且采用FP64差值的`nodes-20261212T024746Z-534ba8`。
