# ASR / FA 从 CPU 基线到全 GPU 放置的代码改动梳理

核对日期：2026-12-09。本文基于服务器实际源码、Git 历史、CMakeCache 和启动脚本进行静态对照；没有重新编译、启动服务或执行模型，没有读取录音或转写。

## 1. 对照范围与核心结论

| 对象 | 路径 | 本次核对的版本 |
|---|---|---|
| 生产 ASR | `/home/aup/asr-fa-server/llama.cpp` | HEAD `0bad62297a7d8c19a069181417346dcf63f91717`；已有异步音频编码分支 |
| work ASR | `/home/aup/work/llama-vk` | `bcb1519cac4132014703e1c45a53d10d0fe955af`，工作树干净 |
| 生产 FA | `/home/aup/asr-fa-server/qwen3-asr-cpp` | HEAD `0a0bd13213e05116420feb8157a4a2132f2db9e7`；当前另有6个文件的未提交改动 |
| work FA | `/home/aup/work/fa-vk` | `bfc205eb84dd584ac261a2d1afdaff3431f451a2`，工作树干净 |
| 毕设工程 | `/home/aup/work/asr-fa-thesis` | 核对起点 `038caa539d168309882327913ce01b9c4403df4b`；本文涉及的两套引擎关键文件与上述work版本相同 |

主要结论：ASR复用llama.cpp已有的Vulkan后端和卸载开关，核心变化是构建及启动配置；FA的实质改动集中在设备识别、权重缓冲、可选调度器、缓存放置和分阶段接口。流水线重叠是建立在这些能力上的另一项协同改动。

本文把“主要网络模块放置GPU”简称为“全GPU配置”。它不表示音频读取、Mel、分词、请求调度、时间戳后处理都迁到了GPU，也不单凭配置断言所有算子没有CPU回退。

**当前生产目录与历史纯CPU基线需要区分。** `start.sh.bak_20261208`仍指向CPU程序；当前`start.sh`已增加`ASR_BACKEND=auto|cpu|vulkan|npu`的选择逻辑，默认auto可选择Vulkan，FA程序也可切换到`build-vkstatic`。NPU分支只是预留配置，本文不据此声称NPU可用。当前生产FA未提交改动中也已经包含GPU设备缓冲、IGPU/ACCEL探测和后端注册相关代码，因此不能把今天生产目录中的所有文件都称为原封不动的纯CPU实现。

### 1.1 改动代码量是否大

从源码规模看，主要是几百行级的后端适配和协同接口。ASR复用已有Vulkan模型图与卸载逻辑；FA七个GPU相关文件相对生产已提交CPU源码的差异为**增加500行、删除36行，净增加464行**。其中还包含阶段拆分、独立ASR支持和诊断，不能全部称为直接GPU迁移代码。逐文件增删、逐函数的修改前后行为及另外7个ASR计时文件详见第9节。

## 2. 四个网络模块分别怎样放到GPU

| 模块 | CPU构建基线 | work中的GPU配置／实现 | 是否为新写的模型GPU计算图 |
|---|---|---|---|
| ASR Encoder及投影 | `build-async`，`GGML_VULKAN=OFF` | `llama-vk/build`启用Vulkan，使用`--mmproj-offload` | 否，复用已有音频塔GPU路径 |
| ASR文本Decoder | CPU构建无Vulkan后端 | Vulkan构建加`-ngl 99`，要求实际语言模型层卸载GPU | 否，复用已有层卸载路径 |
| FA Encoder及投影 | FA `build`，`GGML_VULKAN=OFF` | GPU设备权重缓冲，Encoder选用GPU优先调度器 | 改动主要在加载与后端调度 |
| FA Decoder分类前向 | CPU构建中的既有分类图 | Decoder权重与缓存跟随模式放GPU，选择GPU优先调度器 | 改动主要在加载、缓存与调度 |

FA这里的Decoder是给已知文本计算时间戳类别的分类前向，不是ASR逐词元生成文本的Decoder。

本次读取的构建缓存确认：ASR的生产`build-async`与FA的生产`build`均为`GGML_VULKAN=OFF`；两个work构建均为`GGML_VULKAN=ON`。两边对应的引擎根`CMakeLists.txt`相同，GPU能力通过构建选项开启，不是另写了一套CMake构建系统。

## 3. ASR：主要是构建和参数选择

### 3.1 启用已有Vulkan后端

`GGML_VULKAN=ON`让构建包含Vulkan后端。实验入口改为使用`/home/aup/work/llama-vk/build/bin/llama-server`，CPU历史路径则使用生产`build-async/bin/llama-server`。

### 3.2 分别控制音频塔和文本模型

- `--mmproj-offload`控制音频Encoder／投影的GPU卸载，本版本默认开启；显式传入可以固定实验配置。
- `-ngl 99`控制文本模型层的GPU卸载上限。它不表示模型有99层，也不负责单独控制音频Encoder。
- Vulkan构建中的`-ngl 0`不能单独证明整个程序纯CPU；历史纯CPU构建的`GGML_VULKAN=OFF`与“Vulkan构建但层数为0”要分开。

源码依据为[参数解析](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/engines/llama.cpp/common/arg.cpp#L2214)中的`--mmproj-offload`和同文件的`-ngl`，以及[默认参数](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/engines/llama.cpp/common/common.h#L570)中的`mmproj_use_gpu=true`。

本次对照确认，生产与work的`common/arg.cpp`、`src/llama-model.cpp`、`tools/mtmd/clip.cpp`、`tools/mtmd/models/qwen3a.cpp`内容相同。这些已有GPU入口与模型图不是为了本次迁移在work中重写的。

### 3.3 后来添加的ASR源码改动属于计时

work的`bcb1519`修改7个文件：`tools/mtmd/mtmd.cpp`、`mtmd.h`及`tools/server/server-common.cpp`、`.h`、`server-context.cpp`、`server-task.cpp`、`.h`，增加阶段计时及返回字段，合计55行增加、3行删除。这些改动用于测量和分析，不是启用GPU的必要条件。

此外，生产ASR在共同起点`3fa2121`之后有`68f3754`、`e902f9d`、`0bad622`的异步音频编码和等待修正；work则沿另一分支增加字节码清理与阶段计时。两者不是简单的“同一版本只切换CPU/GPU”。这些服务器执行结构差异不能误算为GPU移植补丁，也不能在性能比较中忽略。

## 4. FA：真正的设备管理与放置改动

当前FA主路径集中在[forced_aligner.cpp](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/engines/qwen3-asr-cpp/src/forced_aligner.cpp)及[forced_aligner.h](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/engines/qwen3-asr-cpp/src/forced_aligner.h)。以下位置也对应`/home/aup/work/fa-vk/src/`中的同名文件。

### 4.1 设备探测和四种计算模式

`ForcedAligner::load_model()`在普通GPU初始化失败时再尝试`GGML_BACKEND_DEVICE_TYPE_IGPU`，兼容核显被后端登记为IGPU的情况。

头文件新增`fa_compute_mode`，构造函数在加载权重前读取`FA_COMPUTE_MODE`：

| 环境变量值 | Encoder | Decoder |
|---|---|---|
| `cpu` | CPU | CPU |
| `gpu_encoder` | GPU目标 | CPU |
| `gpu_decoder` | CPU | GPU目标 |
| `both` | GPU目标 | GPU目标 |

默认枚举值为`gpu_both`。设备是否存在、算子是否支持及实际分配仍由运行时决定。

位置：头文件第16、320行；CPP构造函数第65行、`load_model()`第107行。

### 4.2 分配真实GPU权重缓冲，而不只包装主机指针

旧加载方式会尝试`ggml_backend_dev_buffer_from_host_ptr`，随后让张量指向文件数据中的CPU地址。work的`load_tensor_data()`新增独立`model_.gpu_buffer`：

1. 从GPU设备取得buffer type，并分配设备缓冲。
2. 标记为`GGML_BACKEND_BUFFER_USAGE_WEIGHTS`。
3. 以张量名是否属于`audio.encoder.*`区分Encoder与其余Decoder／head权重。
4. 根据计算模式选择权重应放的设备；选中GPU的张量指向GPU buffer的相应偏移，并通过`ggml_backend_tensor_set()`上传。
5. 保留CPU文件数据缓冲，并分别释放GPU buffer和CPU资源。

`both`会选择全部相关权重；两种混合模式只将指定部分的张量指向GPU。当前实现的GPU buffer申请大小仍是GGUF数据区大小，不能将张量选择理解为已经实现按选中权重紧凑分配。

位置：CPP `load_tensor_data()`第477行，分配逻辑第519行，张量选择第546行；头文件`gpu_buffer`第160行，释放逻辑CPP第1974行。

APU共享物理内存不等于这里没有设备缓冲或传输成本；本代码明确使用后端管理的缓冲和上传／读回接口。

### 4.3 Encoder与Decoder分别选择调度器

新增`state_.sched_cpu`，与原来的`state_.sched`并存：前者只包含CPU；后者按GPU、CPU的顺序注册后端，保留回退能力。

| 函数 | 新的选择逻辑 | 对应位置 |
|---|---|---|
| `encode_audio()` | `gpu_encoder`或`gpu_both`选择GPU优先scheduler；否则选择CPU scheduler | CPP第686行 |
| `forward_decoder()` | `gpu_decoder`或`gpu_both`选择GPU优先scheduler；否则选择CPU scheduler | CPP第1165行 |

图分配、执行、错误分支和reset均跟随选中的scheduler。这里是让已有GGML图按设备模式执行，不是重写卷积、注意力或矩阵乘法的Vulkan内核。

旧生产提交已经有GGML scheduler调用；它不是“没有scheduler”。区别在于CPU构建没有注册Vulkan后端，work补上真实设备权重、IGPU识别及独立可选调度。

### 4.4 Decoder缓存跟随Decoder设备

`init_kv_cache()`新增`decoder_on_gpu`判断：只有`gpu_decoder`／`gpu_both`且GPU可用时，将缓存分配到GPU；否则使用CPU。这样缓存的放置与Decoder的权重、图调度保持一致。

位置：CPP第602行开始，设备选择第643行。

### 4.5 输入上传与结果读回

Encoder输入、Decoder的token／位置／mask／音频特征通过`ggml_backend_tensor_set()`写入；编码特征和logits通过`ggml_backend_tensor_get()`读回。许多set/get调用原本就存在，迁移的关键是它们现在对应GPU实际分配的张量，而不是每个调用都属于新增代码。

FA仍使用主机`std::vector<float>`保存部分中间结果；Encoder卷积输出也有读回和后续重新组织。因此不能把全GPU配置描述为全程零拷贝或完全没有CPU参与。时间戳类别提取及LIS修正仍在CPU执行。

## 5. 为协同执行增加的接口和Python编排

这部分能够让ASR与FA编码重叠，但不是单独把FA的`/align`计算放到GPU的必要条件。

| 文件／入口 | 改动 | 作用 |
|---|---|---|
| `src/forced_aligner.h` | `fa_encoded_audio`、`encode_file()`、`decode_features()` | 保存可交接的音频特征，将FA编码与文本条件分类拆开 |
| `src/forced_aligner.cpp`第1746、1786行 | 分别实现编码和带文本的后半段 | FA编码不再必须等待ASR转写 |
| [src/main.cpp](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/engines/qwen3-asr-cpp/src/main.cpp#L752) | `/encode`、`/decode`、`/drop` | 通过session交接特征，解码消费session，失败路径可主动释放 |
| `src/main.cpp`第629行 | 最多64个session，300秒TTL及淘汰 | 控制未消费特征占用，避免会话无限累积 |
| `/home/aup/work/fa-phase2/phase2_pipeline.py` | 请求ASR的同时执行FA encode，取得文本后decode；锁保护FA进程协议 | 从串行整段调用改成有依赖的阶段重叠 |

生产`pipeline_server.py`仍是先请求ASR，再调用FA的`/align`。work编排则是：

```text
ASR Encoder + Decoder ──→ 转写文本 ───┐
                                     ├──→ FA Decoder → 时间戳后处理
FA Encoder ─────────────→ 编码特征 ───┘
```

新毕设工程中的对应文件为[pipeline/phase2_pipeline.py](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/pipeline/phase2_pipeline.py#L317)。主机线程并行发起两条分支，不自动证明GPU内核在硬件上同时执行。

原实验`run_placement_ab.py`显式设置`--mmproj-offload`、`-ngl`和`FA_COMPUTE_MODE`。新工程统一到[configs/baseline-gpu.json](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/configs/baseline-gpu.json)及[scripts/project_config.py](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/038caa539d168309882327913ce01b9c4403df4b/scripts/project_config.py#L30)：`asr_ngl=99`、`fa_mode=both`，ASR命令显式加入`--mmproj-offload`。这是后续统一路径和复现实验的工程封装，不能倒推成原始GPU内核开发工作。

## 6. 出现在diff中、但需要分开说明的改动

### 6.1 独立ASR代码的顺带适配

`e2b2efe`还修改了qwen3-asr-cpp中的以下文件：

- `src/audio_encoder.cpp`：补充IGPU初始化回退。
- `src/text_decoder.cpp`：补充IGPU回退、真实GPU权重缓冲及上传。
- `src/gguf_loader.cpp`：设备buffer分配、权重用途标记、上传及CPU回退。

这些主要服务于该仓库自带的独立ASR实现。当前完整流水线的ASR使用llama.cpp，FA则使用自己的`ForcedAligner`加载与计算路径；不能把这三个文件当作当前llama.cpp ASR上GPU的核心实现。

### 6.2 后端诊断代码

`ggml/src/ggml-backend.cpp`增加`GGML_SCHED_DEBUG >= 2`时的支持算子数、offload检查、权重buffer及后端兼容性日志。它用于定位“设备存在但没有真正卸载”等问题，不是新增GPU矩阵乘法内核。提交还归一化了换行符，不能将数千行表面diff视为数千行GPU算法改写。

### 6.3 已被CPU生产版本共同包含的正确性／CPU优化修正

| 改动 | 本次核对结果 | 如何表述 |
|---|---|---|
| 分类头`GGML_PREC_F32`及LLAMAFILE精度门控，`e1c1d42` | 已在生产和work共同历史中；`ggml-cpu.c`内容相同 | 正确性与CPU优化基础，不是work独有的GPU迁移改动 |
| 官方Slaney滤波器、floor长度计算与pad检查 | 生产与work已有对应修正；`mel_spectrogram.cpp`相同 | 数值语义对齐，不应全部归为GPU计算代码 |
| FA Encoder全音频注意力 | work `2914a50`，生产 `0a0bd13`均已修正 | 共同模型正确性修复，不是当前差异中的GPU放置能力 |
| ASR阶段计时`bcb1519` | work新增 | 性能观测，不是启用GPU的必要补丁 |
| ASR生产异步音频worker及等待修正 | 生产有独立提交，work不包含这条分支 | 另一类并发改动，比较CPU/GPU性能时须交代版本差异 |

本次还确认，两边对应的`ggml/src/ggml-vulkan/ggml-vulkan.cpp`相同；上述GPU放置提交没有新增Vulkan算子内核。

## 7. 两个最关键的历史提交

| work FA提交 | 文件数 | 增加／删除（忽略行尾差异） | 主要内容 |
| --- | --- | --- | --- |
| `e2b2efe1164633a9c52b45586fea38d318863e7e` | 4 | +90 / -4 | GPU缓冲上传、IGPU兼容及scheduler诊断；三个独立ASR文件和一个GGML诊断文件 |
| `f683bb03e693c5438d2d5b1773e617714cc4f4cd` | 3 | +464 / -30 | FA设备模式、权重／缓存／scheduler选择、两阶段API与session；也包含当时一起提交的正确性和诊断代码 |
| 合计 | 7 | +554 / -34 | 历史提交累计；最终与CPU基准的差异见第9节 |

`bfc205e`主要纠正CLI帮助中的Decoder后端说明；`21dfa9a`调整转换工具寻找gguf-py的路径；矩阵布局benchmark是独立实验。它们不应与核心GPU执行改动合并计数。

上述短提交号来自原实验引擎仓库。两个引擎合并到毕设单仓库后，旧历史保存在项目外；它们不是当前GitHub单仓库中的同名提交。本文源码链接固定到毕设工程的已公开提交`038caa5`，对应本次核对的work关键源码。

## 8. 当前生产回迁情况与结论边界

12月8日的生产改动已经开始回用GPU能力：启动器可选择Vulkan程序并通过`FA_BIN`选择FA构建，FA当前未提交代码尝试IGPU/ACCEL设备与真实设备buffer。其实现不完全等于work的四模式分流：例如生产的buffer分配使用`ggml_backend_alloc_ctx_tensors_from_buft()`，work仍是独立`gpu_buffer`加逐张量选择；生产也没有work这套两阶段FA协议与重叠编排。

因此，本文回答的是“历史CPU构建到work全GPU方案涉及哪些构建、代码和调度变化”，同时标明当前生产已有的回迁。它不证明当前生产服务正在使用哪个后端，也不将现存源码、某个CPU/Vulkan构建缓存和历史测试二进制自动视为同一工件。

本次核验覆盖：源码与提交历史对照、关键文件一致性、构建缓存和启动配置。没有重测实际算子分配、CPU回退、输出一致性或加速比；已有性能结论仍应使用各自原始记录与同条件对照。

论文中可准确概括为：复用llama.cpp的Vulkan卸载能力完成ASR音频塔与文本模型的GPU配置；在FA中完善核显识别、权重设备缓冲、缓存与阶段调度，提供可选设备分工；进一步通过FA两阶段接口实现与ASR的请求级重叠。各部分应分别说明实现内容和验证范围。

## 9. 代码量与逐文件、函数明细

### 9.1 先区分三种统计口径

本节行数均为Git diff的增加／删除行，忽略行尾空白与CRLF/LF差异，仍包含注释和空行。修改一行通常计作删除旧行、增加新行；这些数字不是不重复的有效代码行，更不能全部算作GPU算子开发量。

| 统计口径 | 基准与目标 | 增加／删除 | 含义 |
| --- | --- | --- | --- |
| 已提交CPU源码 → work GPU相关文件 | FA `0a0bd13` → `bfc205e` | +500 / -36 | 7个相关文件的最终源码差异；净增464行 |
| 两个历史功能提交累计 | `e2b2efe`、`f683bb0`各自相对父提交 | +554 / -34 | 包含当时一起提交的正确性等改动，不与第一行混用 |
| 当前生产工作树 → work | 含12月8日回迁的生产未提交文件 → `bfc205e` | +501 / -133 | 仅作当前差异快照，不作原始迁移量 |

回答“相对于生产纯CPU版本，改了多少”时，采用第一行的**已提交CPU源码基准**。第二行说明历史提交的投入范围；第三行只说明核对时生产目录已存在后续改动，不能用作原始迁移工作量。

FA核心类本身的两个文件合计`+267 / -32`；CLI两阶段协议`+143 / -0`；独立ASR顺带适配三个文件`+34 / -4`；scheduler诊断`+56 / -0`。总计`+500 / -36`。其中FA核心类也包含阶段拆分和诊断，**没有将它们冒充全部直接用于GPU放置的代码**。

原始统计、各文件摘要和复现方法见[行数统计JSON](https://github.com/pkkkkkkkk/asr-fa-thesis/blob/main/experiments/cpu-gpu-placement/change-counts-20261209.json)。相对CPU基准的统计先用`git show`导出两仓库的指定文件，统一LF，再用`git diff --no-index --ignore-space-at-eol --numstat`对照；没有把未跟踪构建目录、生成文件或字节码算进去。

### 9.2 FA七个文件：行数和修改内容

下列文件路径均相对于`/home/aup/work/fa-vk/`；毕设副本对应`engines/qwen3-asr-cpp/`。行数以生产提交`0a0bd13`的文件内容与work提交`bfc205e`对照，**不是与生产12月8日已回迁的未提交文件对照**。

| 文件 | 增加行 | 删除行 | 净增加 | 具体范围 |
| --- | --- | --- | --- | --- |
| `ggml/src/ggml-backend.cpp` | 56 | 0 | 56 | scheduler的算子／buffer支持日志 |
| `src/audio_encoder.cpp` | 1 | 0 | 1 | 独立ASR音频Encoder的IGPU初始化回退 |
| `src/forced_aligner.cpp` | 238 | 29 | 209 | FA主路径：设备模式、GPU权重、两个scheduler、缓存选择、分阶段方法及诊断 |
| `src/forced_aligner.h` | 29 | 3 | 26 | 设备枚举、GPU buffer／CPU scheduler成员、编码特征结构和新API声明 |
| `src/gguf_loader.cpp` | 16 | 2 | 14 | 独立ASR通用加载器的GPU缓冲、上传和CPU回退 |
| `src/main.cpp` | 143 | 0 | 143 | 阶段命令、session缓存、TTL／容量淘汰及释放 |
| `src/text_decoder.cpp` | 17 | 2 | 15 | 独立ASR文本Decoder的IGPU及权重设备buffer适配 |
| 合计：7文件 | 500 | 36 | 464 | 包含放置、阶段协同和辅助诊断 |

### 9.3 FA核心类：逐函数和成员对照

位置以work当前版本`bfc205e`为准，与毕设工程当前同名C++文件一致。这里给函数级行为，不对混合hunk强行拆出一个容易误导的“纯GPU新增行数”。

| 文件与位置 | 函数／成员 | 原CPU源码基准中的行为 | work中的具体修改 | 分类 |
|---|---|---|---|---|
| `src/forced_aligner.h:16` | `fa_compute_mode` | 没有四模式枚举 | 增加`cpu`、`gpu_encoder`、`gpu_decoder`、`gpu_both` | 直接设备分工 |
| `src/forced_aligner.h:160` | `forced_aligner_model::gpu_buffer` | 没有与CPU模型buffer并列的该GPU成员 | 保存独立GPU权重缓冲，并在释放模型时单独释放 | 直接设备放置 |
| `src/forced_aligner.h:201` | `forced_aligner_state::sched_cpu` | 仅有原scheduler成员 | 增加仅注册CPU的scheduler，供显式CPU阶段选择 | 直接设备分工 |
| `src/forced_aligner.h:210` | `fa_encoded_audio` | 没有跨阶段音频特征载体 | 增加特征向量、编码帧数、Mel帧数、时长及阶段计时 | 两阶段协同 |
| `src/forced_aligner.h:227` | `set_compute_mode()` | 无对应接口 | 允许调用方在加载权重前设置设备模式 | 直接设备分工 |
| `src/forced_aligner.h:239` | `encode_file()`、`decode_features()`声明 | 只有整段对齐入口 | 增加独立编码和消费特征的分类接口 | 两阶段协同 |
| `src/forced_aligner.h:320` | `compute_mode_`默认值 | 无该模式状态 | 默认`gpu_both`，再由环境变量或setter覆盖 | 直接设备分工 |
| `src/forced_aligner.cpp:65` | 构造函数 | 默认构造，没有读取设备模式 | 解析`FA_COMPUTE_MODE`，在加载权重前确定放置，并输出模式日志 | 直接设备分工 |
| `src/forced_aligner.cpp:85` | 析构函数 | 不存在新建CPU专用scheduler的释放 | 增加`sched_cpu`释放和清空 | 生命周期管理 |
| `src/forced_aligner.cpp:107` | `load_model()` | 尝试普通GPU后端，保留原scheduler；CPU构建没有Vulkan后端 | 普通GPU失败后尝试IGPU；额外创建CPU专用scheduler | 直接设备放置／分工 |
| `src/forced_aligner.cpp:477` | `load_tensor_data()` | 尝试包装主机地址，张量指向文件数据中的地址 | 分配独立GPU buffer并标记WEIGHTS；按`audio.encoder.*`和计算模式选择权重，设置设备地址并上传；CPU缓冲仍保留 | 直接设备放置 |
| `src/forced_aligner.cpp:602` | `init_kv_cache()` | GPU后端存在时倾向使用GPU，没有Decoder模式约束 | 先判断Decoder是否选GPU，再选择缓存设备 | 直接设备放置 |
| `src/forced_aligner.cpp:686` | `encode_audio()` | 统一通过原scheduler分配、计算和reset | 入口选择`encoder_sched`，卷积图及Transformer／投影图的alloc、compute、reset均跟随它 | 直接阶段调度 |
| `src/forced_aligner.cpp:1165` | `forward_decoder()` | 统一使用原scheduler | 入口选择`decoder_sched`；分配、计算、错误分支及reset均使用选定scheduler | 直接阶段调度 |
| `src/forced_aligner.cpp:1746` | `encode_file()` | 没有独立编码入口 | 单独完成WAV读取、Mel及Encoder；保存特征与帧数，不等待转写文本 | 两阶段协同 |
| `src/forced_aligner.cpp:1786` | `decode_features()` | 没有消费已编码特征的入口 | 校验pad／帧数，组织文本token与音频特征，调用Decoder并生成时间戳结果 | 两阶段协同 |
| `src/forced_aligner.cpp:27`及`:42` | `debug_dump_timestamp_classes()`、`debug_dump_f32()` | 无这些输出诊断辅助函数 | 可选保存原始／修正时间戳类别、Mel及特征；由环境变量控制 | 数值诊断，非GPU放置 |
| `src/forced_aligner.cpp:1874` | `align()`中的调试调用 | 原有整段对齐流程 | 增加可选Mel、Encoder特征及时间戳类别dump；不因此改变设备算法 | 数值诊断 |
| `src/forced_aligner.cpp:1973` | `free_forced_aligner_model()` | 没有新GPU buffer的释放 | 先释放独立GPU缓冲，再释放其他模型资源 | 生命周期管理 |

FA的`build_decoder_graph()`不是在这次放置改动中重新实现了一套GPU数学图。分类头精度门控、全音频注意力等共同修复，应按第6.3节单列。

### 9.4 CLI与辅助文件：逐项对照

| 文件与位置 | 修改的具体内容 | 解决的问题 | 与当前完整流水线的关系 |
|---|---|---|---|
| `src/main.cpp`：头文件与帮助 | 增加后端／chrono／map所需引用以及`/encode`、`/decode`、`/drop`帮助 | 支持新增阶段协议及会话结构 | 协同入口，不是新GPU算子 |
| `src/main.cpp:613`附近的`run_server()` | 新增`encoded_session`、session map、序号、64条上限、300秒TTL及淘汰逻辑 | 防止已编码而未消费的特征无限累积 | 每条命令检查过期，插入前执行容量淘汰 |
| `src/main.cpp:752` | `/encode`调用`encode_file()`，保存特征并返回session、帧数和计时 | 在文本尚未返回时先做音频编码 | 直接服务ASR／FA阶段重叠 |
| `src/main.cpp:778` | `/decode`查找session、读取文本、调用`decode_features()`、消费session并返回结果 | 将FA后半段推迟到ASR文本就绪 | Decoder设备由计算模式决定，不能从命令名推断CPU或GPU |
| `src/main.cpp:830` | `/drop`主动释放未消费session | ASR失败或请求异常时回收特征 | 配合Python finally清理 |
| `src/audio_encoder.cpp:55` | GPU初始化失败后再尝试IGPU；这一项相对CPU源码仅`+1`行 | 兼容核显设备类型 | 属于qwen3-asr-cpp自带独立ASR路径，不是当前llama.cpp ASR Encoder |
| `src/text_decoder.cpp:80`及`:304`附近 | IGPU回退；用GPU buft分配权重，标记WEIGHTS，设置设备地址并逐张量上传，失败时保留CPU路径 | 避免仅包装CPU指针却认为权重已经上GPU | 属于该仓库自带独立ASR Decoder，当前FA有自己的加载器 |
| `src/gguf_loader.cpp:288`附近 | GPU／IGPU选择、真实设备buffer、WEIGHTS标记、上传及CPU回退 | 通用模型加载路径的设备缓冲适配 | 不应误记成llama.cpp ASR移植补丁 |
| `ggml/src/ggml-backend.cpp:1032`附近 | 增加GPU支持／offload检查计数、首个失败算子及buffer兼容性日志，受`GGML_SCHED_DEBUG >= 2`控制 | 排查“有GPU设备却没有卸载”等情况 | `+56`行都是这组后端观测代码；不包括GPU矩阵乘法内核实现 |

### 9.5 ASR与构建：哪些没有新增GPU算法代码

| 文件／位置 | 实际情况 | GPU迁移代码量应如何理解 |
|---|---|---|
| 两套引擎根`CMakeLists.txt` | 生产与work文件相同，构建缓存的Vulkan开关不同 | 通过`GGML_VULKAN=ON`重新构建；不是修改了CMake源文件 |
| llama.cpp `common/arg.cpp:2214`及`:2351` | 原有`--mmproj-offload`和`-ngl`参数解析，生产与work相同 | 新增的GPU参数解析代码为0；改的是启动配置 |
| llama.cpp `src/llama-model.cpp` | 生产与work相同，已有层卸载实现 | 没有为本次迁移新增层卸载算法 |
| llama.cpp `tools/mtmd/clip.cpp` | 生产与work相同，已有音频塔设备选择及图执行 | 没有为本次迁移重写音频Encoder GPU执行图 |
| llama.cpp `tools/mtmd/models/qwen3a.cpp` | 生产与work相同 | 模型的卷积、Transformer及投影图不是这次上GPU时新写的 |
| 两个引擎各自的`ggml/src/ggml-vulkan/ggml-vulkan.cpp` | 本次核对内容相同 | 没有把该文件的既有Vulkan实现计为项目新增代码 |

另外，ASR `bcb1519`的7个计时文件确有`+55 / -3`行，但应另计为观测支持：

| ASR文件 | 增加／删除 | 具体改动 | 归类 |
| --- | --- | --- | --- |
| `tools/mtmd/mtmd.cpp` | +12 / -0 | 增加调用线程的预处理／Encoder计时、getter及清零／累计 | 阶段计时 |
| `tools/mtmd/mtmd.h` | +4 / -0 | 声明两项最近一次音频计时读取API | 阶段计时 |
| `tools/server/server-common.cpp` | +12 / -1 | process_chunk传递编码计时；clone复制准备信息；process_mtmd_prompt记录输入准备 | 阶段计时 |
| `tools/server/server-common.h` | +5 / -1 | 增加server_tokens计时字段及process_chunk可选累计参数 | 阶段计时 |
| `tools/server/server-context.cpp` | +11 / -1 | slot记录／清零编码计时，累计媒体块时间，导出排队及派生Prefill墙钟 | 阶段计时 |
| `tools/server/server-task.cpp` | +6 / -0 | 在timings JSON及ASR响应中输出阶段计时 | 阶段计时 |
| `tools/server/server-task.h` | +5 / -0 | 增加五个result_timings字段 | 阶段计时 |
| 合计 | +55 / -3 | 计时提交相对父版本的增量 | 不纳入GPU实现量 |

### 9.6 Python编排与实验入口：具体修改内容

以下为原实验文件及其毕设工程对应文件的职责梳理，没有将HTTP框架、既有解析代码和后续路径封装全部算成新增GPU代码。

| 文件 | 函数／配置 | 修改或新增的行为 | 分类 |
|---|---|---|---|
| `/home/aup/work/fa-phase2/phase2_pipeline.py`；毕设对应`pipeline/phase2_pipeline.py` | `FAProcess.encode()` | 向FA子进程发送`/encode`，取得session，记录阶段及锁等待时间 | 两阶段协议 |
| 同上 | `FAProcess.decode()` | 将session与文本送入`/decode`，取得时间戳结果 | 两阶段协议 |
| 同上 | `FAProcess.drop()` | 释放异常请求留下的session | 清理与稳定性 |
| 同上 | `Handler._handle()` | 线程池发起ASR请求，同时调用FA encode；取得文本后再decode；finally释放未消费session | 请求级协同 |
| 同上 | ASR URL与命令行入口 | 可以选择实验ASR服务地址，避免固定连到生产端口 | 实验路由 |
| `/home/aup/work/fa-phase2/run_placement_ab.py`；毕设对应`scripts/run_placement_ab.py` | ASR启动命令 | 显式加入`--mmproj-offload`，为各布局传入`-ngl`，固定线程、缓存及生成参数 | 放置配置与对照 |
| 同上 | 子进程环境 | 按布局设置`FA_COMPUTE_MODE`及`FA_MEL_FILTERS`，启动匹配FA模式的pipeline | 放置配置与复现 |
| 毕设`scripts/project_config.py:30` | `runtime_env()` | 从配置传递FA模式、滤波器与实际构建库路径 | 后续路径统一 |
| 毕设`scripts/project_config.py:47` | `asr_command()` | 从配置组织ASR命令，固定mmproj卸载并选择语言模型卸载层数 | 后续启动封装 |
| 毕设`configs/baseline-gpu.json` | `runtime.asr_ngl`、`runtime.fa_mode` | 当前GPU基线为99与both | 配置，不是新增模型算子 |

以上Python工作与FA的两阶段C++接口共同构成协同机制。仅把四个网络模块放到GPU，与进一步实现ASR／FA编码重叠，应分开陈述工作量。

### 9.7 对“代码多不多”的判断

从源码规模看，这是**几百行级的后端适配、设备管理、阶段接口与协同编排工作**，不属于重新实现一个推理引擎或大量GPU算子。ASR上GPU主要复用已有能力；FA承担了主要的C++适配改动。

行数较少不自动意味着研究工作少。论文中应分别说明设备放置为何需要修改、改动后的数值与实际执行如何验证，以及阶段重叠是否降低完整请求时间；不能将现成框架代码、换行符变化、已有共同修复或大量实验脚本框架都计算成自研GPU算法。
