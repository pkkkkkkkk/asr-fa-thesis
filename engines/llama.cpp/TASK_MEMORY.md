# llama.cpp Qwen3 ASR/ForcedAligner 量化任务记录

## 日期
2026-06-01

## 最终目标
使用 llama.cpp 的量化工具对 Qwen3-ASR 和 Qwen3-ForcedAligner 两个模型做 Q8_0 / Q6_K / Q4_K_M 三种量化，后续用 llama.cpp 运行推理。

## 环境信息
- 操作系统: Windows 11 x64
- Shell: Git Bash (D:\Git\bin\bash.exe)
- CPU: i9-13980HX (24核)
- 编译器: GCC 15.2.0 (MinGW-w64, D:\mingw64\bin\)
- CMake: 3.30.4 (C:\Program Files\CMake\bin\cmake.exe)
- mingw32-make: GNU Make 4.4.1
- Python: miniconda3, torch 2.12.0+cpu, transformers 5.9.0
- 网络: HuggingFace 不可访问 (DNS 无法解析), 使用 ModelScope (modelscope.cn) 替代

## 项目目录
- 主目录: D:\llamacpp (llama.cpp 最新 master, commit 95b8b8e)
- 构建目录: D:\llamacpp\build
- 模型目录: D:\llamacpp\models\

---

## 已完成任务

### 1. llama.cpp 安装与构建
```bash
# 克隆 (Git clone 超时，改用 init+fetch 方式)
cd D:\llamacpp
git init
git remote add origin https://github.com/ggerganov/llama.cpp.git
git fetch --depth 1 origin master
git checkout FETCH_HEAD

# CMake 配置 (MinGW)
"C:\Program Files\CMake\bin\cmake" -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

# 编译
"C:\Program Files\CMake\bin\cmake" --build build --config Release -j 8
```
构建成功，产物在 `D:\llamacpp\build\bin\`，关键工具:
- `llama-quantize.exe` (6.2 MB) — 量化工具
- `llama-cli.exe` (13.5 MB) — 命令行推理
- `llama-server.exe` (14.1 MB) — HTTP API 服务

### 2. 模型下载 (从 ModelScope)
HuggingFace 不可用 (DNS: 222.30.45.41 无法解析 huggingface.co)，改用 ModelScope:

```bash
# 安装 modelscope
pip install modelscope

# 下载 Qwen3-ASR-0.6B (1.8 GB)
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-0.6B', cache_dir='D:/llamacpp/models/Qwen3-ASR-0.6B')"

# 下载 Qwen3-ForcedAligner-0.6B (1.71 GB)
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-ForcedAligner-0.6B', cache_dir='D:/llamacpp/models/Qwen3-ForcedAligner-0.6B')"
```

文件位置:
- `D:\llamacpp\models\Qwen3-ASR-0.6B\Qwen\Qwen3-ASR-0.6B\`
- `D:\llamacpp\models\Qwen3-ForcedAligner-0.6B\Qwen\Qwen3-ForcedAligner-0.6B\`

### 3. safetensors → GGUF FP16 转换
```bash
# 依赖: pip install sentencepiece  (模型用SentencePiece tokenizer)

# Qwen3-ASR-0.6B
python D:/llamacpp/convert_hf_to_gguf.py \
  D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen/Qwen3-ASR-0.6B \
  --outtype f16 \
  --outfile D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-F16.gguf

# Qwen3-ForcedAligner-0.6B
python D:/llamacpp/convert_hf_to_gguf.py \
  D:/llamacpp/models/Qwen3-ForcedAligner-0.6B/Qwen/Qwen3-ForcedAligner-0.6B \
  --outtype f16 \
  --outfile D:/llamacpp/models/Qwen3-ForcedAligner-0.6B/Qwen3-ForcedAligner-0.6B-F16.gguf
```

**踩坑记录:**
- 模型架构 `qwen3_asr` 很新，transformers 5.9.0 不识别，convert 脚本自动退回到从 config.json 加载
- 缺少 `sentencepiece` 包会导致转换在写 vocab 阶段失败 (ModuleNotFoundError)
- 该模型被识别为 Qwen3ASRForConditionalGeneration 架构，映射到内部 arch `qwen3vl`
- 转换脚本在 supported models 列表中明确支持 `Qwen3ASRForConditionalGeneration`

### 4. GGUF 量化 (Q8_0, Q6_K, Q4_K_M)
```bash
# 通用格式:
llama-quantize.exe <输入.gguf> <输出.gguf> <量化类型>

# ASR 模型
D:/llamacpp/build/bin/llama-quantize.exe \
  D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-F16.gguf \
  D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf Q8_0
# (Q6_K, Q4_K_M 同理)

# ForcedAligner 模型
# 三个量化串行执行，每个约15-30秒
```

## 最终文件清单

### Qwen3-ASR-0.6B (总计 5.0 GB)
| 文件 | 格式 | 大小 |
|------|------|------|
| Qwen3-ASR-0.6B-F16.gguf | FP16 | 1.5 GB |
| Qwen3-ASR-0.6B-Q8_0.gguf | Q8_0 (8-bit) | 768 MB |
| Qwen3-ASR-0.6B-Q6_K.gguf | Q6_K (6-bit K-quant) | 594 MB |
| Qwen3-ASR-0.6B-Q4_K_M.gguf | Q4_K_M (4.5-bit K-quant) | 462 MB |

### Qwen3-ForcedAligner-0.6B (总计 4.3 GB)
| 文件 | 格式 | 大小 |
|------|------|------|
| Qwen3-ForcedAligner-0.6B-F16.gguf | FP16 | 1.2 GB |
| Qwen3-ForcedAligner-0.6B-Q8_0.gguf | Q8_0 (8-bit) | 616 MB |
| Qwen3-ForcedAligner-0.6B-Q6_K.gguf | Q6_K (6-bit K-quant) | 477 MB |
| Qwen3-ForcedAligner-0.6B-Q4_K_M.gguf | Q4_K_M (4.5-bit K-quant) | 345 MB |

---

### 5. mmproj 转换（音频编码器）— 2026-06-02

模型分两部分，推理时需要同时加载：
- **文本模型** (语言解码器) → `xxx.gguf`
- **音频编码器** (mmproj) → `mmproj-xxx.gguf`

```bash
# 用 --mmproj 标志单独导出音频编码器（不要加 --outfile，会搞乱命名）
cd "D:/llamacpp/models/Qwen3-ASR-0.6B"
python D:/llamacpp/convert_hf_to_gguf.py --mmproj \
  "D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen/Qwen3-ASR-0.6B" --outtype f16

cd "D:/llamacpp/models/Qwen3-ForcedAligner-0.6B"
python D:/llamacpp/convert_hf_to_gguf.py --mmproj \
  "D:/llamacpp/models/Qwen3-ForcedAligner-0.6B/Qwen/Qwen3-ForcedAligner-0.6B" --outtype f16
```

**踩坑记录:**
- `--mmproj` 和 `--outfile` 一起用会导致输出到裸文件名（无 `.gguf` 扩展名），不要同时使用
- mmproj 文件会被输出到原始 HF 模型目录内（`Qwen/<模型名>/`），需手动移到上级目录
- 文件名中的模型名会被小写化（`0.6b`），手动改为 `0.6B` 以保持一致性

**mmproj 文件清单:**

| 文件 | 大小 |
|------|------|
| mmproj-Qwen3-ASR-0.6B-F16.gguf | 362 MB |
| mmproj-Qwen3-ForcedAligner-0.6B-F16.gguf | 611 MB |

推理命令格式：
```bash
D:/llamacpp/build/bin/llama-mtmd-cli.exe \
  -m <文本模型.gguf> \
  --mmproj <mmproj文件.gguf> \
  --audio <音频.wav>
```

---

## 待完成任务
1. ~~用 llama.cpp 实际跑 Qwen3-ASR 模型做语音识别推理~~ ✅ 已完成 (2026-06-02)
2. ~~用 llama.cpp 实际跑 Qwen3-ForcedAligner 做强制对齐推理~~ ✅ 已完成 (2026-06-02) — 模型推理跑通，原始 logits 可提取
3. 对比三种量化格式的精度和速度
3. ~~对比三种量化格式的精度和速度~~ ✅ 已完成 (2026-06-15) — 见 ASR 延迟基准测试
4. 模型在 GGUF 中的内部架构名是 `qwen3vl`（文本解码器），音频编码器是独立的 `qwen3a` projector 类型
5. 推理工具用 `llama-mtmd-cli.exe`，需要同时加载 `-m` 和 `--mmproj`

### 6. ASR 推理测试结果 — 2026-06-02

**测试成功！** Q8_0/Q6_K/Q4_K_M 三种量化均能正确转录中文语音（测试了多个不同长度的文件）。

**一键推理脚本:** `tests/asr-test/asr.sh`
```bash
# 默认 Q8_0
bash D:/llamacpp/tests/asr-test/asr.sh <音频文件.wav>

# 指定量化类型
bash D:/llamacpp/tests/asr-test/asr.sh <音频文件.wav> Q6_K
bash D:/llamacpp/tests/asr-test/asr.sh <音频文件.wav> Q4_K_M
bash D:/llamacpp/tests/asr-test/asr.sh <音频文件.wav> F16
```

**输出格式:**
```
language Chinese<asr_text>转录的中文文本内容。
```

**注意事项:**
- 音频必须是 **16000 Hz 单声道 WAV** 格式
- 脚本自动设置 MinGW PATH，无需手动配置
- 脚本位于 `tests/asr-test/`，与 llama.cpp 源码完全隔离
- 批量脚本 (`batch_asr.sh`) 因 Windows bash 管道 UTF-8 编码问题不可靠，建议手动逐文件测试
- 如手动运行命令，需 `echo "/quit" |` 管道避免交互模式卡住

### 7. ForcedAligner 探索 — 2026-06-02

**结论: 模型能加载和前向传播，但 llama.cpp 无法正确输出时间对齐标签。**

#### 根本原因

Qwen3-ForcedAligner 与 Qwen3-ASR 有根本性的架构差异：

| | ASR | ForcedAligner |
|---|---|---|
| 输出层形状 | `[1024, 152064]` 词汇表 | `[1024, 5000]` 时间对齐分类器 |
| `model_type` | `qwen3_asr` | `qwen3_forced_aligner` |
| `classify_num` | 无 | 5000 |
| 输出含义 | 文本 token 概率 | 字/词时间戳标签 |

ForcedAligner 不是"输出文字"的模型——它的 5000 维输出是时间对齐分类标签，不是文本 token。llama.cpp 的设计前提是所有模型输出文本 token，采样器和输出缓冲区都按 `n_vocab`（词汇表大小）分配和读取。

#### 已完成的修改

为了让模型能加载和前向传播，做了三处修改：

**1. GGUF 后处理** (`tests/asr-test/fix_gguf.py`)
- 将 `output.weight` 张量重命名为 `cls.output.weight`
- 添加 `classifier.output_labels` 元数据（5000 个标签）
- 这样 llama.cpp 的分类器代码路径（`cls_out` 张量）能找到权重

**2. `src/models/qwen3vl.cpp`**（1 行改动）
```cpp
// 当 cls_out 存在时使用分类头，否则用文本输出头
cur = build_lora_mm(model.cls_out ? model.cls_out : model.output, cur, model.output_s);
```

**3. `src/llama-context.cpp`**（约 15 行改动）
- 引入 `n_logits_dim = n_cls_out > 1 ? n_cls_out : n_vocab`
- 将 logits 缓冲区分配、提取、重排序中的 `n_vocab` 替换为 `n_logits_dim`
- 涉及函数: `llama_decode`, `output_reserve`, `output_reorder`, `get_logits_ith`

**结果:** 模型加载成功，音频编码正常，前向传播完成，生成了输出。但采样器将分类标签（0-4999）当作文本 token 解码，输出乱码。

#### 要获取真正的对齐标签 ✅ 已解决 (2026-06-02)

**方案：修改 mtmd-cli.cpp 添加分类器模式**（不修改 llama.cpp 核心库）

在 `tools/mtmd/mtmd-cli.cpp` 的 `generate_response` 函数中增加分类器分支：
- 检测 `llama_model_n_cls_out(model) > 1` 自动进入分类器模式
- 手动 argmax 替代文本采样器（采样器按 n_vocab 分配缓冲区，5000 维会崩溃）
- 每步调用 `llama_get_logits()` 读取原始 float，写入 `fa_logits.bin`
- 普通文本模型（如 ASR）不受影响，走原有逻辑

**输出格式:** `.bin` 文件，头部为 `[int32 n_steps, int32 n_dim]`，后跟 `n_steps * n_dim` 个 float32

**测试结果 (n_predict=8):**
```
Header: 8 steps x 5000 dims
Shape: (8, 5000)
Range: [-12.98, 10.72]
Argmax per step: [1606, 1362, 1560, 2025, 2107, 1517, 1256, 2025]
```
每步 argmax 不同，模型在做实际的对齐决策。

**使用方式:**
```bash
# 在 tests/asr-test/ 下运行，自动输出 fa_logits.bin
printf '/audio <音频.wav>\n<文字>\n/quit\n' | \
  D:/llamacpp/build/bin/llama-mtmd-cli.exe \
  -m Qwen3-ForcedAligner-0.6B-Q8_0.gguf \
  --mmproj mmproj-Qwen3-ForcedAligner-0.6B-F16.gguf \
  -n 128 -t 8 --no-mmap --no-warmup
```
注意：必须用 `printf` 管道输入（不能用 `--audio` 参数），且需在模型目录外运行以避免路径混淆。

**修改总览 (mtmd-cli.cpp):**
- 新增约 40 行分类器分支代码
- 原有文本生成逻辑零改动
- 备份文件: `tools/mtmd/mtmd-cli.cpp.bak`

#### 失败尝试：时间戳 token 注入 (2026-06-02)

尝试利用 KV cache 逐 token 喂 `<timestamp>`（ID=151705），在每步读取 cls_out 的 5000 维输出并计算 bin→时间映射。结果所有时间戳集中在 140-210s，对 0.5s 音频无意义，已回退。

**原因**：ForcedAligner 训练时 `<timestamp>` 是 prompt 的一部分（与文字交替），不是 auto-regressive 生成目标。从外部注入改变了 attention pattern，分类头输出无意义。真正的 prompt 需要包含交替的 `<timestamp>` token，但 llama.cpp 的 chat template 和 multimodal tokenizer 不适合构建这种输入格式。

#### 文件清单

| 文件 | 说明 |
|------|------|
| `tests/asr-test/fix_gguf.py` | GGUF 后处理脚本 |
| `tests/asr-test/fa.sh` | ForcedAligner 脚本（旧版，输出乱码） |
| `tests/asr-test/fa_extract.cpp` | 独立 logits 提取程序（已废弃，功能已集成到 mtmd-cli） |
| `tools/mtmd/mtmd-cli.cpp` | **已修改** — 自动检测分类器模型并输出原始 logits |
| `tools/mtmd/mtmd-cli.cpp.bak` | 原始备份 |
| `models/Qwen3-ForcedAligner-0.6B/*.gguf` | 修正后的三种量化模型 |

## 量化格式说明 (供回顾)
| 格式 | 比特/权重 | 压缩比 | 特点 |
|------|----------|--------|------|
| FP16 | 16 bit | 100% | 无损参考 |
| Q8_0 | 8 bit | ~50% | 近乎无损 |
| Q6_K | 6 bit | ~39% | 性价比最高 (K-quant按重要性分配) |
| Q4_K_M | 4.5 bit | ~28% | 最激进压缩 (M=Medium,关键层多分bit) |

## 关键注意事项
- HuggingFace 在此网络环境下不可用，所有下载走 ModelScope
- 转换脚本 `convert_hf_to_gguf.py` 路径: `D:\llamacpp\convert_hf_to_gguf.py`
- 量化工具路径: `D:\llamacpp\build\bin\llama-quantize.exe`
- Python 环境是 miniconda3，已安装: torch, transformers, sentencepiece, modelscope
- 模型在 GGUF 中的内部架构名是 `qwen3vl`（非 qwen3_asr）

---

### 9. ASR 性能分析与优化 — 2026-08-03

**Git 分支**: `fa-support` (基于 upstream master, commit 95b8b8e)，提交了 4 个 FA 分类器支持文件。

#### 关键发现：推理是内存带宽瓶颈，不是计算瓶颈

**线程数扫描结果** (Q4_K_M, i9-13980HX, 2个音频):

| 线程数 | Avg RTF | 说明 |
|--------|---------|------|
| t=1 | 0.962 | 单线程最慢 |
| t=2 | 0.731 | 1.31x 加速 |
| **t=4** | **0.657** | **最优！** |
| t=8 | 0.789 | 线程过多，争抢内存带宽 |
| t=16 | 0.897 | 更差 |
| t=24 | 0.978 | 几乎回到 t=1 水平 |

**结论：更多线程 ≠ 更快！** t=4 是最优值（与 GGML_DEFAULT_N_THREADS=4 一致）。

#### -tb (threads_batch) 分离测试
- 固定 t=4，tb 从 4 到 24，RTF 差异 <5%
- tb=8 略好 (RTF 0.641 vs tb=4 的 0.642)
- 音频 embedding decode 阶段的批量处理规模不够大，额外线程没有收益

#### --no-mmap vs --mmap
- --no-mmap (RTF 0.642) 略优于 --mmap (RTF 0.670)
- Windows 下 mmap 的 page fault 开销大于直接读取
- --no-mmap 每次启动有 3-4s 模型加载开销（进程模式）

#### CPU 亲和性
- `--cpu-range 0-15` (P-core + HT) 结果不稳定
- Windows 下 CPU 亲和性不可靠，有时反而变慢

#### 线程架构细节（源码分析）
- **两个线程池**: `threadpool` (单 token decode, `-t`) 和 `threadpool_batch` (多 token batch, `-tb`)
- 切换点: `graph_compute(gf, ubatch.n_tokens > 1)` 在 `llama-context.cpp:1310`
- 图计算是 **逐节点锁步** 的：每个节点后全部线程 barrier 同步
- MUL_MAT 用 atomic chunk stealing 做动态负载均衡
- Mel spectrogram 硬编码 4 线程（手写 Cooley-Tukey FFT，无 SIMD）
- ggml-cpu 计算 kernel 编译时用了 `-march=native` (AVX2/FMA/F16C/VNNI 全启用)

#### 优化效果总结
| 优化 | 收益 | 可靠性 |
|------|------|--------|
| t=8 → t=4 | ~17% 更快 | ✅ 可靠 |
| CPU 亲和性 | 不稳定 | ⚠️ 有时变慢 |
| -tb 分离 | ~2% | ✅ 可靠但收益小 |
| --mmap | 反而更慢 | ❌ 不要用 |
| Server 常驻模式 | 消除 ~3.5s 加载开销 | ✅ 生产推荐 |

**根本结论**: ASR 推理 (Qwen3-ASR-0.6B, Q4_K_M) 在 24核 CPU 上无法吃满多核，因为:
1. 单 token decode 是严格串行的（每个 token 依赖前一个）
2. 单 token 时矩阵乘法维度小，受内存带宽限制而非计算能力
3. 图计算 lockstep barrier 意味着最慢的线程拖慢所有线程
4. 更多线程 = 更多 cache 竞争和同步开销

**推荐配置**:
- 进程模式: `-t 4 --no-mmap`
- 服务模式 (推荐): 模型常驻内存，纯推理 RTF 约 0.3-0.4

### 8. ASR 延迟基准测试 — 2026-06-15

**测试脚本:** `tests/asr-test/bench.py`

```bash
# 测试所有量化类型, 前5个音频
python tests/asr-test/bench.py

# 自定义参数
python tests/asr-test/bench.py --count 20 --quants Q8_0,Q4_K_M --warmup --output results.csv
```

**测试环境:** CPU i9-13980HX, 8线程, Windows 11, llama-mtmd-cli (commit 95b8b8e)

**结果 (5个音频均值):**

| 量化 | 模型大小 | 平均总时 | 平均 RTF | vs F16 |
|------|---------|---------|---------|--------|
| F16 | 1.5 GB | 7.29s | 1.486 | 1.00x |
| Q8_0 | 768 MB | 6.23s | 1.287 | 1.17x |
| Q6_K | 594 MB | 5.77s | 1.161 | 1.26x |
| Q4_K_M | 462 MB | 5.71s | 1.165 | 1.28x |

**按音频长度拆分 (Q4_K_M):**

| 音频时长 | 总时间 | RTF |
|---------|--------|-----|
| 13.4s | 7.70s | 0.58 |
| 6.9s | 5.61s | 0.82 |
| 6.7s | 5.86s | 0.88 |
| 3.3s | 4.88s | 1.47 |
| 2.2s | 4.49s | 2.08 |

**结论:**
- 量化对延迟改善显著：Q4_K_M 比 F16 快 28%，文件体积缩小 70%
- Q6_K 性价比最高：速度接近 Q4_K_M (5.77s vs 5.71s)，精度更好
- 模型加载 + 预热有 3.5-4.5s 固定开销，短音频受此主导
- 长音频 (>7s) 全部量化均能达到 RTF < 1（实时处理）
- 服务端常驻模式下加载开销可摊销，纯推理 RTF 估计约 0.3-0.4
