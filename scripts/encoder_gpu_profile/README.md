# M4：ASR连续子图的GPU代价与边界筛选

从服务器工程根目录执行：

```bash
python3 -B scripts/run_encoder_gpu_profile.py measure --dry-run
python3 -B scripts/run_encoder_gpu_profile.py build
~/work/fa-npu/venv/bin/python -B scripts/check_encoder_gpu_profile.py
python3 -B scripts/run_encoder_gpu_profile.py measure
```

工具仅链接本工程既有`libmtmd`／GGML／Vulkan库，不重编译或修改引擎；`clip.h`为版本绑定的内部API，入口核对源码、头文件、实际库和可执行文件摘要。只加载同源SFT音频塔，复用M1的800帧零／随机Mel及M2的100帧边界Mel和CPU输出；不加载文本模型或FA，不读取录音，不启动服务，不调用NPU。整Encoder NPU路线保持关闭。

`build`生成本工程`results/encoder-gpu-profile/build/asr-encoder-gpu-profile`。每阶段唯一用户服务：4 GiB、禁用swap、200% CPU、600秒；启动至少8 GiB主机可用，运行保留4 GiB；共享M1/M2锁，finally清理自己的服务。GPU工具使用配置的8个CPU计算线程，但受2核等效配额限制，不等同于B★整条流水线的运行条件。

## 计时与证据层次

| 模式 | 记录 | 使用限制 |
|---|---|---|
| `plain` | 未注册检查点回调的完整GPU音频塔调用，含图准备、输入上传、计算和最终读回 | 合成预计算Mel、独立音频塔，非WAV预处理、完整ASR、FA重叠或历史B★复现 |
| `coarse` | 分块输入、三层卷积、conv_out、Transformer/post norm、末投影的检查点间墙钟 | scheduler在检查点同步；包含提交、等待和主机开销，不是纯kernel耗时 |
| `detail` | 另外在24层attention/FFN残差边界同步 | 本轮完整调用比plain高约48–52%；不可直接把逐层和当作未插桩分解 |
| `transfer` | 同步后，对已有GGML张量做get/set，同值写回；每次3组采样 | 只代表当前Vulkan主机暂存方式，未包含NPU／ORT转换、调度、读回和新图接口；不是跨后端零拷贝证据或严格下界 |
| `perf` | 既有`GGML_VK_PERF_LOGGER`设备timestamp日志 | 插入屏障及等待，本轮完整调用比plain高约25–40%；只作算子／形状热点佐证 |

各模式输出与plain逐位相同，各自重复逐位稳定。模式串行、没有交替配对；完整调用差值也包含批次／调度波动。coarse随机输入保留一次91.071 ms观测，不删除离群值。

`configs/encoder-gpu-profile-policy.json`在比较前冻结CPU参考门槛(max/mean/relative L2 = 0.005/0.0001/0.01)与插桩门槛(1e-5/1e-6/1e-4)。**本轮GPU对CPU严格门槛未通过；插桩完整性通过，不等于GPU正确性或识别质量验收。** 失败状态、数值及门槛均保留，没有看结果后放宽。

## 本轮结果与归因检查

原始测量`results/encoder-gpu-profile/measure-20261204T120121Z-bdf492ba/`的8个GPU任务均执行完成；旧分析入口因数值门槛失败退出1，原`result.json`仍为failed。后续只重读已保存输出生成带失败标记的分析，不重复测量来挑选数据。

单独关闭Flash Attention的检查`attribute-20261204T120501Z-b0800a0d/`未使数值通过，因此没有把差异唯一归因于Flash Attention，也没有修改GPU基线配置。相关入口：

```bash
python3 -B scripts/run_encoder_gpu_profile.py attribute --measure-dir /absolute/measure-directory
python3 -B scripts/run_encoder_gpu_profile.py analyze --measure-dir /absolute/measure-directory --attribute-dir /absolute/attribute-directory
python3 -B scripts/run_encoder_gpu_profile.py finalize --measure-dir /absolute/measure-directory --analysis-dir /absolute/analysis-directory --attribute-dir /absolute/attribute-directory
```

`measure`在数值门槛失败时保存报告并退出2。`attribute`只表示该检查完成前向；数值验收由分析结果单列。只读`analyze`完整保存所有比较，即使数值失败也输出`completed_with_numeric_gate_failures`，`numerical_acceptance=false`。`finalize`退出0表示测量完整性核验完成，不能解释为数值验收通过。策略、源码快照、命令、日志、实际cgroup峰值、主机可用内存及退出码均可回查。

最终分析为`analyze-20261204T120730Z-12f3222f/analysis.json`；独立核验与筛选为`finalize-20261204T121411Z-ba1b3594/verification.json`和`screening.json`，核验82次前向记录及15份保存输出，没有新增模型执行。CPU分块／拼接微基准单列，不能当作完整后端交接成本。GPU逻辑缓冲约796.6 MB，cgroup峰值不能代替GPU驱动／共享内存总占用；同时查看主机可用量和缓冲表。

## 筛选结论与后续

仅保留**C1：单100帧三层Conv＋Erf GELU前端**作为条件性可行性核查对象，当前可部署NPU候选为0。C1不包含conv_out、Transformer、FFN或末投影；沿用同源权重，不缩小模型宽度。800帧包含8个独立卷积块，卷积输出拼接后，原GPU Transformer仍处理完整104个位置，不能把整Encoder改成8个独立100帧注意力窗口。

C1入选依据是GPU三层卷积约16.5–17.1 ms/800帧，具有待验证的替换窗口；batch1中间张量比已失败的batch8小8倍，并绕开Conv→Gemm的NPU布局边界。这是新的、限定到卷积前端形状的假设，不证明当前SDK能够编译它。下一步先检查独立CPU/GPU卷积边界数值，再受限核查batch1 NPU图；同类资源或数值问题不能独立绕开时即停止C1，不重开整Encoder底层攻关。

候选需要独立前端表示、CPU分块／拼接及让GGML剩余图接收卷积特征的新入口。用回调替换输出但仍计算GPU卷积，不能算作迁移或收益。约2.03 ms/块仅为本轮参考数据推算的初筛预算；NPU完整调用必须包含转换、执行、同步和读回，完整集成代价与端到端收益均未测。

Transformer/FFN因宽Gemm负例且无独立绕行依据排除；Conv＋conv_out仍触及已知断言；末投影窗口较小且含宽线性层；单个归一化／激活容易增加频繁交接。详细实测表、数值失败及下一步条件见服务器`docs/毕设计划进展.md`的M4部分。

全部模型、数组、二进制、日志和JSON运行产物由Git忽略，保留在服务器；源码及进展分阶段提交。
