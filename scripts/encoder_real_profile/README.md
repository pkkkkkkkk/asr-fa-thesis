# M4：真实录音的独立GPU音频Encoder测量

只加载当前工程的同源SFT音频塔，复用既有mtmd／GGML／Vulkan动态库、原生Qwen3-ASR音频预处理和历史M4检查点。无需文本模型、ASR服务、FA、CPU Encoder对照或NPU执行，不修改引擎或生产目录。

从服务器工程根目录执行，每次命令返回独立服务及结果目录：

```bash
python3 -B scripts/run_encoder_real_profile.py build
python3 -B scripts/run_encoder_real_profile.py smoke
# 确认上述smoke目录result.json为completed后：
python3 -B scripts/run_encoder_real_profile.py measure --smoke-directory /absolute/smoke-directory
# 全批结束后，用独立的受限审计任务检查已保存证据，不重复推理：
systemd-run --user --wait --pipe --collect \
  -p WorkingDirectory=/home/aup/work/asr-fa-thesis \
  -p MemoryMax=1G -p MemorySwapMax=0 -p CPUQuota=100% \
  -p RuntimeMaxSec=60 -p SendSIGKILL=no \
  /usr/bin/python3 -B /home/aup/work/asr-fa-thesis/scripts/check_encoder_real_profile.py /absolute/measure-directory
```

控制器运行于独立systemd用户服务，单任务4 GiB、swap 0、200% CPU、最长300秒；native调用最长45秒，编译最长120秒。每项启动前至少10 GiB主机可用，执行期间保留8 GiB，另监测cgroup、子进程RSS及GPU已用内存变化。仅SIGTERM停止自己创建的精确进程组，不发SIGKILL。共享M1/M2任务锁，启动前拒绝生产或其他模型进程。

JSON采用临时文件、fsync、rename和目录fsync；资源trace、native日志、每个窗口结果和输出数组及时落盘。资源监护覆盖模型初始化和调用，依赖SSH会话的父控制器不再是唯一保护。

复用此前固定的6条16 kHz单声道PCM16录音及不重叠预热。WAV按`sample / 32768`转换为FP32，随后直接调用引擎原生STFT／Mel、全音频归一化和800帧分窗、尾窗补至100帧倍数的逻辑。未将整段音频改为100帧独立注意力窗。两轮分别正序／逆序运行plain、coarse、transfer，第二轮录音次序也反向；每条件先处理一条独立预热。

- plain：完整GPU Encoder调用，含图准备、上传、同步及最终读回；Mel预处理和batch准备单列。
- coarse：输入分块、三层卷积与激活、conv_out、24层Transformer／post norm、末投影及读回尾部。检查点强制同步，包含CPU提交／等待，不是无扰动kernel分解。
- transfer：对已就绪Vulkan张量同值get/set，只作主机暂存交接参考；不代表实际NPU转换、调用、读回或完整接口成本。

本轮只检查形状、有限值、窗口覆盖、GPU放置、分段闭合，以及GPU各模式／重复之间的输出字节一致性，以确认测量工具完整性。这不是CPU／GPU转写对照或ASR质量验收。识别质量评价留待人工标注具备后，对GPU基线和未来实际NPU迁移方案进行比较；本轮不宣称质量保持或NPU加速。

`results/encoder-real-profile/`中的录音来源、逐条摘要、PCM、embedding、请求和日志均为服务器私有且被Git忽略，仅`summary.json`发布汇总。候选选择还须结合已有M3布局／宽Gemm负例、完整替换成本和实际NPU可行性，不因热点时间较大就认定适合迁移。
