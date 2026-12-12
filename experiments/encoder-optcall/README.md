# 前端缓存替换后的完整NPU Encoder

本轮保持同源SFT参数、FP32外部接口、原精度、位置与完整窗口注意力，只改变100帧前端的卷积输入／输出通道分块。复用400／500／700／800帧既有单ONNX／单ORT session，保留原24层Transformer与末段缓存。当前默认部署没有切换；这里保存独立实验候选与证据，不能据此推断识别质量或数值接受。

## 冻结协议与两候选功能筛选

[plan.json](plan.json)是执行前冻结的计划；其中状态描述冻结时点，实际执行范围见下文。固定开发批次为原6条录音、12窗，真实录音、逐条指标／计时、Mel、embedding、profile及原始日志只留服务器。数值先按原序拼首尾窗，再对6条完整录音等权统计，以M2 CPU的相对L2为主，原GPU并列，原部署NPU为第三参考。最坏值和改善／持平／变差次数分别保留，历史合成门槛不变。候选筛选使用同一开发批，不能重新标作独立验收集。

| 功能组：完整录音相对L2均值 | 原部署 | in120／out120 | in160／out96 |
|---|---:|---:|---:|
| 对M2 CPU | 0.08739240 | 0.07890763 | 0.08536515 |
| 对原GPU | 0.09156411 | 0.08443774 | 0.08796523 |
| 对CPU的改善／持平／变差数 | — | 5／0／1 | 3／0／3 |
| 对GPU的改善／持平／变差数 | — | 5／0／1 | 3／0／3 |
| 独立profile的前端区间 ms／录音 | 历史163.414 | 131.892 | 136.316 |
| 独立profile的24层区间 ms／录音 | 历史153.358 | 152.568 | 151.471 |
| 独立profile的model_run ms／录音 | 历史318.884 | 286.492 | 289.721 |

两候选的完整CPU／GPU均值均下降，但各自仍有整条录音退化。in120／out120在本批完整误差及profile量级上均优于另一候选，因此选择它进行正式配对；in160／out96功能结果完整保留。上述profile各自来自独立组，不是同期profile关闭性能配对，主机事件也包含运行时、转换、交接、执行和等待。前端局部CPU相对L2曾轻微上升，没有据此直接淘汰；最终判断使用真正完整embedding的三参考对照。

每个功能组覆盖4shape×零／随机两种合成输入×3次，共24窗，再覆盖固定真实12窗，共36窗、1123次XRT提交／完成。四shape均真实执行，全部输出有限、形状正确，未见参考非零而整行／整列缺失，重复字节稳定，原顺序拼接检查通过。上述执行与稳定性不等于最终质量或通用容差通过。

## 正式完整调用配对

仅对in120／out120运行两轮AB／BA，A为原部署NPU，B为新候选；第二轮反转录音顺序。每格重新建立同样四个shape隔离进程，各一个ORT session，两个逻辑CPU；每shape首次1次、预热3次单列，随后正式6条录音12窗。四格合计112窗、3500次XRT，正式每格379次；profile全部关闭。起点是已就绪的连续CPU FP32 Mel，终点是按原序拼接的CPU FP32 embedding，含返回与读回，IO／校验／落盘在计时外。不清OS文件缓存，启动／session构造另列。四worker启动时间在这两轮中合计均值为原44.855 s、新42.742 s，与稳态延迟分开；这只是本轮合计均值，不是冷盘或未来启动承诺。

性能先对每条录音分别平均新旧各两轮，再让6条等权；各轮均值／中位数／经验P95单列。差值为新减旧，对6个录音均值差做6^6=46656种有放回有序重采样，95%区间使用线性2.5／97.5分位。两轮各自的均值都下降超过2%才满足本轮预先约定的实际改善参考；小样本经验分位与描述性bootstrap不作为总体保证。没有重跑或替换历史GPU109.131 ms基线。

四格均已完成，profile关闭。先对每条录音的新旧后端各平均两轮，再对6条等权，完整调用均值从**322.815 ms降至285.538 ms**，平均减少37.277 ms，约11.55%。配对差值（新减旧）的精确46656次有放回bootstrap 95%区间为**−43.275至−32.640 ms**。六条录音的两轮均值差均小于0；两轮各自均值下降约12.365%／10.725%，满足预先约定的各自超过2%参考。它仍是同一固定开发批的描述性结果，不是总体性能保证。

| 完整录音调用：ms | 原NPU | 首选候选 |
|---|---:|---:|
| 两轮先平均后的6条均值 | 322.815 | 285.538 |
| 同口径中位数 | 313.764 | 278.097 |
| 同口径经验P95 | 356.316 | 311.902 |
| 第一轮均值 | 323.737 | 283.707 |
| 第一轮中位数／经验P95 | 317.433／355.884 | 274.699／308.823 |
| 第二轮均值 | 321.893 | 287.370 |
| 第二轮中位数／经验P95 | 310.096／358.462 | 281.594／314.982 |

**误差退化需要同时披露。** 首选CPU相对L2最坏值从0.126680降至0.117045，GPU口径从0.131169降至0.119395；但CPU最坏最大绝对差从0.072876升至0.075766，CPU最坏平均绝对差从0.000923859升至0.000942449，GPU最坏平均绝对差也从0.000957727升至0.000969550。CPU／GPU相对L2各有1条完整录音退化，不能把两种均值下降写成所有误差项改善、数值接受或识别质量通过。其余聚合、合成输入和匿名方向计数见[summary.json](summary.json)。

两组功能共72窗加正式112窗，实际共184窗、5746次XRT；两份前端已有portable归档，没有额外调用前端缓存导出，没有重编旧主干或重跑功能组。六组（两功能、四格正式）全部退出0，24个shape worker均退出0，资源与清理记录均保留。当前锁已释放；仍保留历史GPU109.131 ms基线，新候选没有达到该历史GPU延迟，也未切换默认部署。

## 当前可复用资产与入口

首选完整封装根目录为服务器项目根下：

`results/encoder-optcall/20261212T091614Z-66510e/prepared/models/`

| shape | 单ONNX相对路径 | 同目录归档 |
|---:|---|---|
| 400 | `results/encoder-optcall/20261212T091614Z-66510e/prepared/models/400/encoder.onnx` | `encoder_contexts.bin` |
| 500 | `results/encoder-optcall/20261212T091614Z-66510e/prepared/models/500/encoder.onnx` | `encoder_contexts.bin` |
| 700 | `results/encoder-optcall/20261212T091614Z-66510e/prepared/models/700/encoder.onnx` | `encoder_contexts.bin` |
| 800 | `results/encoder-optcall/20261212T091614Z-66510e/prepared/models/800/encoder.onnx` | `encoder_contexts.bin` |

应保留每个shape的整个目录，至少包括上述两文件、`compiled/`内原生载荷／RAI／元数据和同目录`ep-config.json`。当前封装仍有绝对缓存路径，并继承旧主干元数据中的配置来源：原400／500／700尾窗与800单session来源目录及其原分段配置、源前端候选目录也保持不动。已经验证的是此服务器当前路径布局；不能把两个文件搬走后宣称全部依赖已消除。移位或独立发布需要重新封装／核验路径与签名。

前端来源：`results/encoder-frontopt/20261212T090940Z-ae19e5/candidate/`，portable提供`context.onnx`与含RAI的`context.bin`。新包仅替换frontend原生载荷与必要metaDef／汇总元数据／封装签名／缓存路径，外层节点连线、shape、位置及注意力保持；每shape保留25个旧主干／末投影组件的175份文件，其中150份是非分区元数据原生文件。独立审计已重新解包14份实际RAI，确认两候选各4shape合计700份旧组件文件逐字节不变；范围见[独立审计](../encoder-optaudit/README.md)，局部复制摘要不替代独立提取检查。

当前使用的四worker入口是`scripts/run_encoder_optcall.py`中的`group_run`／`shape_worker`，由独立tmux控制器启动；`private/plan.json`将backend、shape映射到上述新包或原包，每个worker预注册请求ID、固定一个shape／session。默认生产或原实验入口没有改写成该候选。

## 记录、接续与资源

| 记录 | 服务器相对目录 |
|---|---|
| in120／out120完整功能与正式测量 | `results/encoder-optcall/20261212T091614Z-66510e/` |
| in160／out96完整功能，未进入正式配对 | `results/encoder-optcall/20261212T092015Z-66f1d7/` |
| 首选本地功能汇总 | 首选根下`audits/audit-20261212T091959Z-1e6128/` |
| 另一候选本地功能汇总 | 另一根下`audits/audit-20261212T092251Z-96979c/` |

各根的`prepared/`保存新包、输入／参数／来源摘要和metaDef映射；`private/functional/`保存36窗实际输出、profile、XRT及四worker退出；正式四格保存在`private/r1-baseline`、`r1-candidate`、`r2-candidate`、`r2-baseline`。每阶段控制器、来源快照和资源在`controllers/<stage>-<UTC>-<ID>/`，阶段完成摘要在`stages/`。本地汇总不是独立审计；所有数组与逐条结果只留私有目录。完整独立保存证据审计已通过，范围及白名单结果见[独立审计说明](../encoder-optaudit/README.md)及[独立公开摘要](../encoder-optaudit/summary.json)，不把审计通过当作质量接受。正式本地保存证据报告为首选根下`audits/audit-20261212T140915Z-a0ce6e/`，受限CPU子任务退出0、约0.562秒、采样RSS约0.131 GiB、主机最低可用约22.73 GiB，无新增推理和自有残留。

首选第一次prepare的四包封装与plan子任务均退出0，最后写`stages/prepare.json`时因未创建父目录而失败；原`prepare-20261212T091614Z-20b579`失败控制器完整保留。修复后以`prepare-20261212T091807Z-4a5deb`在6 GiB／4 GiB限额内重核四份模型／context／RAI、25组件载荷及plan输入／参考SHA，仅补完成标记（`recovered_marker_without_repacking=true`），没有重打包或推理。后续准备入口已先创建stages目录。

从服务器项目根运行，`<run>`替换为实际目录，新输出目录不能已存在：

```bash
# 无ORT session／无设备推理检查
~/work/fa-npu/venv/bin/python -B scripts/check_encoder_optcall.py "$PWD/results/encoder-frontopt/20261212T090940Z-ae19e5/candidate"
# 分阶段准备／功能／正式测量；实际推理需项目共享锁排期
python3 -B scripts/run_encoder_optcall.py launch --candidate "$PWD/results/encoder-frontopt/<source>/candidate" --portable "$PWD/results/encoder-frontopt/<source>/candidate/portable/context.onnx" --stage prepare
python3 -B scripts/run_encoder_optcall.py launch "$PWD/results/encoder-optcall/<run>" --stage functional
python3 -B scripts/run_encoder_optcall.py launch "$PWD/results/encoder-optcall/<run>" --stage measure
# 保存结果本地核查；创建新audits目录，不重跑模型
python3 -B scripts/run_encoder_optcall.py launch "$PWD/results/encoder-optcall/<run>" --stage audit
```

接续只跳过已保存且退出、清理和摘要核验成功的阶段；已有不完整推理目录不会自动覆盖／重跑。仅审计失败则使用已有输出，在新目录修复报告。普通子任务6 GiB地址空间、4 GiB树RSS采样停止线、240秒；NPU每进程12 GiB、整个子进程树8 GiB停止线、360秒；外层2400秒。启动可用16 GiB、运行保留8 GiB、两个逻辑CPU，私有tmux持共享锁，每0.25秒资源监护落盘，只TERM核实过的自有进程并保存实际退出码及残留。不操作生产、全局环境或原缓存。

B冻结计划对持平使用精确相等，独立审计冻结计划使用atol1e-12／rtol1e-9作为描述性持平报告容差；两份计划保留，不用该描述性容差替换历史门槛。当前两候选CPU／GPU相对L2均没有持平，方向计数不受这一区别影响。

公开计划末行仅一处CRLF规范为LF，JSON内容与所有冻结判据完全不变。原始字节及已知原SHA保存在服务器`results/encoder-optcall/plan-freeze/`，原private manifest和控制器来源快照没有改写；[summary.json](summary.json)分别列原冻结SHA与公开LF SHA。`scripts/plan_encoder_optcall.py proof`校验原快照、保护副本及严格CRLF→LF等价。当前入口在expected等于当前公开SHA时仍直接通过，不依赖旧实验；只有本次已知原SHA／已知LF SHA这一历史例外才核对保护副本，任何其他内容改变不会沿该例外通过。
