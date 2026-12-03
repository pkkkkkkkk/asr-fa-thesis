# Qwen3-ASR 模型量化与推理指南

本文档记录 Qwen3-ASR 系列模型在 llama.cpp 下的 GGUF 转换、量化及推理全流程，供实验室成员复现使用。

---

## 环境要求

| 项目 | 说明 |
|------|------|
| 操作系统 | Windows 11 x64 |
| 编译工具 | MinGW-w64 (GCC 15.2.0)，路径 `D:\mingw64\bin\` |
| llama.cpp | commit `95b8b8e`，已编译，产物在 `D:\llamacpp\build\bin\` |
| Python | 3.13，依赖包安装在 `D:\python_packages\` |
| 音频格式 | **16000 Hz 单声道 WAV**（其他格式需先重采样） |

> Python 仅用于模型转换，推理不需要 Python。

---

## 模型文件清单

所有模型位于 `D:\llamacpp\models\`。

### Qwen3-ASR-0.6B（官方预训练）

| 文件名 | 量化 | 大小 | 推理内存 |
|--------|------|------|---------|
| `Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-F16.gguf` | FP16 | 1.5 GB | - |
| `Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf` | Q8_0 | 768 MB | - |
| `Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q6_K.gguf` | Q6_K | 594 MB | - |
| `Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q4_K_M.gguf` | Q4_K_M | 462 MB | - |
| `Qwen3-ASR-0.6B/mmproj-Qwen3-ASR-0.6B-F16.gguf` | 音频编码器 | 362 MB | - |

### Qwen3-ASR-1.7B（SFT 微调版本）

来源：实验室成员基于 Qwen3-ASR 微调，目录 `qwen3-asr-1.7b-sft-wash_aug_ep1/`。

| 文件名 | 量化 | 大小 | 推理内存 |
|--------|------|------|---------|
| `qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-F16.gguf` | FP16 | 3.3 GB | - |
| `qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q8_0.gguf` | Q8_0 | 1.8 GB | ~9.2 GB |
| `qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q6_K.gguf` | Q6_K | 1.4 GB | ~8.8 GB |
| `qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q4_K_M.gguf` | Q4_K_M | 1.1 GB | ~7.9 GB |
| `qwen3-asr-1.7b-sft-wash_aug_ep1/mmproj-qwen3-asr-1.7b-sft-wash_aug_ep1-F16.gguf` | 音频编码器 | 613 MB | - |

### 量化说明

| 格式 | 比特/权重 | 压缩比 | 推荐场景 |
|------|----------|--------|---------|
| FP16 | 16 bit | 100% | 无损参考 |
| Q8_0 | 8 bit | ~50% | 近乎无损，推荐首选 |
| Q6_K | 6 bit | ~39% | 性价比最高 |
| Q4_K_M | 4.5 bit | ~28% | 最省内存 |

---

## 推理方法

### 快速一键推理

使用 Git Bash 执行：

```bash
PATH="/d/mingw64/bin:$PATH"

# === 0.6B 模型 ===
echo "/quit" | D:/llamacpp/build/bin/llama-mtmd-cli.exe \
    -m D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf \
    --mmproj D:/llamacpp/models/Qwen3-ASR-0.6B/mmproj-Qwen3-ASR-0.6B-F16.gguf \
    --audio <你的音频.wav> \
    -p "Transcribe the following audio." \
    -n 256 -t 8 --no-mmap --no-warmup

# === 1.7B SFT 模型 ===
echo "/quit" | D:/llamacpp/build/bin/llama-mtmd-cli.exe \
    -m D:/llamacpp/models/qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q4_K_M.gguf \
    --mmproj D:/llamacpp/models/qwen3-asr-1.7b-sft-wash_aug_ep1/mmproj-qwen3-asr-1.7b-sft-wash_aug_ep1-F16.gguf \
    --audio <你的音频.wav> \
    -p "Transcribe the following audio." \
    -n 256 -t 8 --no-mmap --no-warmup
```

### 参数说明

| 参数 | 说明 |
|------|------|
| `-m` | 文本解码器模型（`.gguf`） |
| `--mmproj` | 音频编码器（`mmproj-*.gguf`） |
| `--audio` | 输入音频文件（16kHz 单声道 WAV） |
| `-p` | 提示词（中文/英文均可） |
| `-n 256` | 最大生成 token 数 |
| `-t 8` | CPU 线程数 |
| `--no-mmap` | 不使用内存映射（避免 Windows 下偶发问题） |
| `--no-warmup` | 跳过预热（加快启动） |

### 切换量化版本

只需修改 `-m` 参数中的量化后缀：

```
Qwen3-ASR-0.6B-Q8_0.gguf   →  Qwen3-ASR-0.6B-Q6_K.gguf
qwen3-asr-1.7b-sft-Q4_K_M.gguf  →  qwen3-asr-1.7b-sft-Q8_0.gguf
```

mmproj 文件不需要量化，所有量化版本共用同一个。

### 输出解读

成功运行时，输出格式如下：

```
language Chinese<asr_text>这是模型转录出的中文文本内容，以<asr_text>标记分隔。
```

- `language Chinese` — 识别到的语言
- `<asr_text>...</asr_text>` — 转录文本

---

## 批量测试

`audios/resampled_16k/` 下有 115 个预处理好的测试音频（16kHz WAV）可供批量测试。

也可使用 `tests/asr-test/asr.sh` 脚本（针对 0.6B 预配置，修改路径后可用于 1.7B）。

---

## 常见问题

**Q: 报错 `llama-mtmd-cli.exe: No such file or directory`**
> 需要先设置 MinGW 运行时：`export PATH="/d/mingw64/bin:$PATH"`

**Q: 输出乱码或无法识别**
> 检查音频是否为 16000 Hz 单声道 WAV。可使用 ffmpeg 重采样：
> ```bash
> ffmpeg -i input.mp3 -ar 16000 -ac 1 output.wav
> ```

**Q: 内存不足**
> 换用更小的量化版本（Q4_K_M → Q6_K → Q8_0 → FP16 内存递增）。

**Q: 推理速度慢**
> 增大 `-t` 参数（线程数，建议不超过 CPU 核心数）。

---

## 转换与量化（如需添加新模型）

以下步骤已对上述两个模型执行完毕。如需对新模型重复此流程：

### 1. 转换 HF safetensors → GGUF FP16

```bash
PYTHONPATH="D:/python_packages" python D:/llamacpp/convert_hf_to_gguf.py \
    <HF模型目录> \
    --outtype f16 \
    --outfile <输出路径.gguf>
```

### 2. 导出音频编码器（mmproj）

```bash
# 注意：不要同时使用 --mmproj 和 --outfile
PYTHONPATH="D:/python_packages" python D:/llamacpp/convert_hf_to_gguf.py \
    --mmproj <HF模型目录> \
    --outtype f16
```

mmproj 文件会生成在 HF 模型目录内，手动移动并重命名。

### 3. 量化

```bash
D:/llamacpp/build/bin/llama-quantize.exe \
    <FP16模型.gguf> \
    <输出-Q8_0.gguf> \
    Q8_0
```

量化类型可选：`Q8_0`、`Q6_K`、`Q4_K_M`。

### 前置依赖

Python 依赖包均已安装在 `D:\python_packages\`：
- `torch` (2.12.1+cpu)
- `transformers` (5.8.0)
- `sentencepiece`
- `safetensors`

使用时需设置 `PYTHONPATH="D:/python_packages"`。

---

## Forced Aligner 推理

Forced Aligner（强制对齐）可以将已知文字与音频对齐，输出每个词的开始/结束时间戳。使用独立项目 `qwen3-asr-cpp`（位于 `D:\qwen3-asr-cpp\`）。

### 模型文件

| 文件名 | 量化 | 大小 | 说明 |
|--------|------|------|------|
| `Qwen3-ForcedAligner-0.6B-F16.gguf` | FP16 | 1.84 GB | 无损参考（含音频编码器+文本解码器+分类头+tokenizer） |
| `Qwen3-ForcedAligner-0.6B-Q8_0.gguf` | Q8_0 | 1.19 GB | 推荐首选 |

> FA 模型的 GGUF 是**单文件**，不需要 mmproj。

### 快速使用

**前提**：先用 ASR 得到音频的转录文字，再把文字喂给 FA 对齐。

#### 步骤 1：ASR 转录（获得文字）

```bash
# 设置 MinGW 运行时
PATH="/d/mingw64/bin:$PATH"

# 用 printf 管道避免交互模式卡住
printf '/audio <音频文件.wav>\n/prompt Transcribe the following audio.\n/quit\n' | \
  D:/llamacpp/build/bin/llama-mtmd-cli.exe \
    -m D:/llamacpp/models/Qwen3-ASR-0.6B/Qwen3-ASR-0.6B-Q8_0.gguf \
    --mmproj D:/llamacpp/models/Qwen3-ASR-0.6B/mmproj-Qwen3-ASR-0.6B-F16.gguf \
    -n 256 -t 8 --no-mmap 2>/dev/null
```

输出示例：`language Chinese<asr_text>今天天气很好我们出去散步吧</asr_text>`

提取 `<asr_text>...</asr_text>` 中间的文字即可。

#### 步骤 2：中文分词

FA 按空格分词。中国文字需要手动或脚本添加空格：

```
今天 天气 很好 我们 出去 散步 吧
```

将分词后的文字写入 UTF-8 文本文件（如 `text.txt`）。

> Windows 命令行直接传中文会编码损坏，必须用 `--text-file`。

#### 步骤 3：Forced Alignment（对齐）

```bash
D:/qwen3-asr-cpp/build/qwen3-asr-cli.exe \
  -m D:/llamacpp/models/Qwen3-ForcedAligner-0.6B/Qwen3-ForcedAligner-0.6B-Q8_0.gguf \
  -f <音频文件.wav> \
  --align \
  --text-file text.txt \
  -o alignment.json
```

输出 `alignment.json`：

```json
{
  "words": [
    {"word": "今天", "start": 0.000, "end": 0.320},
    {"word": "天气", "start": 0.320, "end": 0.640},
    {"word": "很好", "start": 0.640, "end": 1.040}
  ]
}
```

### FA 参数说明

| 参数 | 说明 |
|------|------|
| `-m` | FA 模型文件（`.gguf`，单文件） |
| `-f` | 输入音频（16kHz 单声道 WAV） |
| `--align` | 启用对齐模式 |
| `--text` | 命令行传入参考文字（仅英文推荐） |
| `--text-file` | 从 UTF-8 文件读取参考文字（**中文必须用这个**） |
| `-o` | 输出 JSON 文件路径（默认 stdout） |

### FA 注意事项

- 音频必须是 **16000 Hz 单声道 WAV**，同上文的 ASR
- 中文文本**必须**先分词（空格隔开），否则整句视为一个词
- 从文件读取中文用 `--text-file`，不要用 `--text`（避免 Windows 编码问题）
- FA 是非自回归的**单次前向传播**，比 ASR 快得多
- 文字必须与音频内容匹配，不匹配时也可运行但时间戳不准确

### 构建 FA 工具

如需重新编译：

```bash
cd D:/qwen3-asr-cpp
"C:/Program Files/CMake/bin/cmake" -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
"C:/Program Files/CMake/bin/cmake" --build build --config Release -j 8
```

产物在 `D:\qwen3-asr-cpp\build\qwen3-asr-cli.exe`。

---

## 测试记录

| 日期 | 模型 | 量化 | 测试文件 | 结果 |
|------|------|------|---------|------|
| 2026-06-02 | 0.6B | Q8_0/Q6_K/Q4_K_M | 多个 | 全部通过 |
| 2026-06-23 | 1.7B SFT | Q8_0 | 1.wav (418K) | 通过 |
| 2026-06-23 | 1.7B SFT | Q6_K | 3.wav | 通过 |
| 2026-06-23 | 1.7B SFT | Q4_K_M | 2.wav (188K) | 通过 |
