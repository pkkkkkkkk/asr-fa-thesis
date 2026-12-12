# 纯NPU前端：规则通道分块的两项局部筛选

2026-12-12，工程基线`aada2be`。两种候选均保持同源SFT参数、三层Conv的stride／pad、完整求和后的原Erf GELU、conv_out的K≤1024／N≤512分块，以及原位置表前13行。输入为连续FP32 `mel[1,128,100]`，输出保持`positioned[13,1024]`。没有改生产、SDK或既有完整Encoder。

两项候选已实际NPU执行，局部调用时间下降，但真实输入前端平均相对L2均略升，不能称为数值与速度联合改善。后续已完成[完整Encoder验证及配对测量](../encoder-optcall/README.md)：局部前端误差均值未改善与整条误差均值下降分别判读；这里不据单一合成输入筛掉候选，也不把局部时间当成完整收益。

## 结果与范围

[局部结果表](screen-table.md)列出六条录音按原块顺序拼接前端输出后的等权统计；完整三项误差、双范数、余弦、最坏值、改善／持平／变差数、profile分组和资源见[两候选汇总](screen-comparison.json)。首轮原摘要为[summary.json](summary.json)，第二轮独立摘要为[in160-out96-summary.json](in160-out96-summary.json)，首轮未覆盖。

| 纯NPU前端 | VAIML节点 | 六条等权相对L2均值 | 最坏相对L2 | 最大绝对差的最坏值 | 平均绝对差均值 | 相对L2改善／持平／变差 | 正式块调用和均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原in64／out120 | 247 | 0.020495166 | 0.021926784 | 0.224372864 | 0.011587234 | 基线 | 161.785 ms |
| in120／out120 | 175 | 0.020524394 | 0.022010429 | 0.224372864 | 0.011606116 | 1／0／5 | 128.375 ms |
| in160／out96 | 183 | 0.020522071 | 0.021953265 | 0.194099665 | 0.011615555 | 1／0／5 | 135.488 ms |

in120／out120的局部调用和减少约20.65%；in160／out96约减少16.25%，后者复用首轮旧结果作为非同期历史基准。这些时间是每条录音所有100帧块的独立`session.run`之和，包含主机／设备交接、转换与等待；不含Transformer或末投影，不是纯设备kernel时间，也不是完整Encoder延迟。首轮旧→新也是顺序测量，不能排除运行顺序和负载影响。

两种合成Mel各覆盖全部8块，共16块。按两条完整合成前端输出统计，原相对L2均值为0.019319627；in120／out120为0.019215942，in160／out96为0.018683721，两者均是1条改善、1条变差。合成结果和真实六条结果分别保留，没有用其中某个输入决定最终选用。

## 假设、语义与来源

原in64在480输入通道上分为8路，末路只有32通道；首选in120改成4路等长，out120保持4块。三层Conv节点由68减至36，卷积部分和Add由56减至24。第二候选in160分为3路，out96分为5块，Conv为35、卷积部分和Add为20。现测结果只证明这两份具体图的行为，不能概括为更大的tile总是更快或更准确。

CPU阶段使用三方对照：原M2动态整窗前缀输出再按13-token块切分、独立原100帧语义图、候选100帧图。两次均对全部95块检查最大绝对差≤1e-4、平均绝对差≤1e-5、相对L2≤1e-4。第二次另逐项核对95份输入和CPU参考SHA与首轮完全相同。每个Conv tile记录原W／b名称、输入／输出范围、片段SHA；所有原W[out,in]覆盖计数恰为1，偏置只放首个部分卷积，完整求和后再做原Erf GELU。conv_out仍为K≤1024／N≤512，position仍为原前13行。

固定真实输入复用已保存原Mel：6条录音、12个窗口、79个100帧块；没有重读WAV或PCM。模型、原始Mel／张量、逐条或逐块计时、profile、日志和身份关联均留在服务器忽略目录。公开只包含合成汇总及跨六条录音聚合。

历史`configs/encoder-npu-policy.json`的合成工程门槛仍为最大绝对差0.02、平均绝对差0.002、相对L2 0.05，原范围是完整`[1,128,800]→[104,2048]` Encoder。门槛没有被替换，也不改套为本次`[13,1024]`前端的接受标准。这里CPU语义gate、局部NPU误差、完整Encoder数值接受和最终识别质量分别判读。

## 调用与计数

首轮原缓存和in120／out120各执行384次：冷首次1、预热3、非profile正式95块×3次共285、独立cached profile 95次。第二轮只对in160／out96执行同样384次，旧图输出与旧计时直接复用首轮，新增旧图调用数为0。本轮合计新增1152次NPU提交／完成。

所有正式重复输出逐字节一致，形状正确、有限，未见CPU参考非零而整行／整列全零；独立profile输出逐字节匹配正式首输出。旧图只加载既有EPContext和原RAI，未重新编译；首轮16份旧合成输出与原保存输出逐字节一致，原RAI在前后均未变化。两候选编译分配分别175／175和183／183 VAIML，独立profile仅记录VitisAI kernel。

冷首次、预热、非profile正式和独立profile分组保存，不能混为同一计时样本。冷／预热使用一个固定真实块，其原始时长仅留服务器；profile跨六条聚合另列在screen-comparison，不混入表中的正式局部时间。

## 可封装交付

两份候选目录已固定，不覆盖原结果：

- `/home/aup/work/asr-fa-thesis/results/encoder-frontopt/20261212T090940Z-ae19e5/candidate`
- `/home/aup/work/asr-fa-thesis/results/encoder-frontopt/in160-out96-20261212T091343Z-45c168/candidate`

每个目录提供`model.onnx`、`compiled/compiled.rai`、`ep-config.json`、原导出`context.onnx`与归档，以及`portable/context.onnx`、含`context.json`和`compiled.rai`的`portable/context.bin`、`portable/context.json`、`portable/evidence.json`。图／归档／RAI SHA、IO名称／形状／dtype、同源来源、分配、重复与计数均在`evidence.json`及汇总中。可在保持原四种shape主干和末投影载荷不变时只替换frontend；完整调用验证另行记录。

最终完整录音的数值筛选以六条录音各自按原窗口次序拼接后的M2 CPU相对L2为主、原GPU并列；只有两种口径均值均下降，才称本批两种口径均改善。必须保留最大／平均绝对差、最坏值及改善／持平／变差数。该固定开发集不转为正式质量验收；局部改善但完整输出退化也必须披露。

## 资源与复现

独立私有tmux、共享锁、2逻辑CPU；启动主机可用至少16GiB，运行保留8GiB。CPU阶段6GiB地址空间／4GiB树RSS采样停线／240秒；每个NPU阶段12GiB／8GiB／420秒；外层1200秒。项目监护持续落盘资源、退出与清理证据，仅TERM核验过的自有进程。

首轮CPU15.77秒、旧缓存阶段8.21秒、候选阶段54.19秒；第二轮CPU14.46秒、候选阶段56.20秒。所有阶段退出0、无自有后代。采样峰值与最低主机可用内存见screen-comparison。阶段时长含初始化、编译、IO和诊断工作，不作为稳定部署延迟。

```bash
python3 -B scripts/run_encoder_frontopt.py launch --in-tile 120 --out-tile 120
python3 -B scripts/run_encoder_frontopt.py launch --in-tile 160 --out-tile 96 \
  --baseline-run /home/aup/work/asr-fa-thesis/results/encoder-frontopt/20261212T090940Z-ae19e5
python3 -B scripts/summarize_encoder_frontopt.py
```

前两条需要相应实验排期；每次创建新目录、冻结计划和runner。最后一条仅处理已保存JSON，不加载模型、不推理、不改两份源结果。两项计划分别见[plan.json](plan.json)和[plan-in160-out96.json](plan-in160-out96.json)。本轮没有第三候选。

## 共同偏差的下一方向：仅提案

用保存的误差范数和新旧输出差范数按余弦恒等式计算，六条拼接前端残差与旧残差的余弦均值约0.961499／0.959536。两次改变Conv和部分和数量后，真实相对误差均值仍接近旧图，提示有较强共同成分；这不能区分卷积与激活根因。

现有assignment仍列展开GELU：原图／in120／in160的Erf与Div分别12／12／15，Mul为24／24／30，没有Gelu节点。可见编译目录未保存MLIR／IR或优化后ONNX；单一VitisAI kernel和RAI文本标记也不能证明内部融合或累积类型。

值得先核对的方向是保持原Erf函数的融合GELU表达，减少可见中间舍入边界。标准ONNX从opset20提供`Gelu(approximate="none")`的原Erf语义；它也可能被后端重新展开，当前RyzenAI支持、是否产生不同lowering和是否改善精度均未知，不能当成已验证方案。[ONNX官方定义](https://onnx.ai/onnx/operators/onnx__Gelu.html)

没有改用tanh近似，没有校准改SFT权重，没有编码或执行第三图。只有CPU语义核对及不同后端边界获得证据后，才有理由另行排期；不从当前结果宣称系统偏差已定位。
