# 扩展卷积校准集及主干反例

沿用 [首阶段](../encoder-precision/README.md) 的 v20 后 CPU FP32 Mul、Add 和均衡版 NPU 载荷。新增 384 个合成块，覆盖白噪声、低变化场、平滑场、带下限和尾部补零的平滑场。三种估计器使用相同样本，比较逐通道增益、逐位置增益、两者合并。位置偏移均按通道和位置估计。未用六条录音的张量拟合，开发批参与筛选。

| 单次主干候选 | 六条整段平均相对 L2，M2 CPU／原 GPU | 800 零／随机 |
|---|---|---|
| 原均衡版 | 0.074802／0.080232 | 0.062983／0.102964 |
| 第一阶段 mix | 0.064085／0.065851 | 0.049942／0.051785 |
| 扩充后逐通道 global | 0.060385／0.060395 | 0.036396／0.055766 |
| 逐位置 pixel | 0.063639／0.062668 | 0.034199／0.060464 |
| 合并估计 pooled | 0.066078／0.067211 | 0.034114／0.058121 |

只打包 global。对比原均衡版，CPU／GPU 最坏相对 L2 降至 0.084155／0.080171，分别 4／5 条改善。相较 mix 两参考各 4 条改善、2 条退化，差值区间均跨零。随机 800 帧最大绝对差 0.026104、相对 L2 0.055766 超过旧门槛，两项均较 mix 变差。保留为实验候选。完整调用与同期均衡版两轮 AB／BA 为 53.665→52.432 ms，差值区间跨零。148 窗、555 次 XRT 完成。保存证据复核 d01e6d2a，无新推理。见 [匿名汇总](summary.json)。

另一假设是首十二层后有可校正的系统漂移。在第一阶段 mix 上，用 24 个合成 400 帧窗比较同输入局部及累计漂移，各拟合通道增益加偏移、仅偏移。四组分段实测对 CPU／GPU 均值范围 0.065870–0.068366／0.067860–0.070356，都劣于 mix，未打包。记录 20261213T122825Z-684ca7。切点含 conv_out 和位置相加。

复现流程沿用首阶段共享锁、资源和隐私规范。以下命令串行运行，每一步等 current=complete。服务器根目录 results/encoder-precision/ 下的原运行目录名见汇总，模型及继承依赖留服务器。global 审计还读取第一阶段单 session 保存输出。数值接受、最终质量及完整流水线未验收。

```bash
python3 -B scripts/run_encoder_precision.py launch <first-fit> body
python3 -B scripts/run_encoder_precision.py launch <replay> spatial
python3 -B scripts/run_encoder_precision.py launch <spatial-fit> global
python3 -B scripts/audit_encoder_precision.py <global-run>
```
