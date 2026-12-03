# Qwen3-ASR 语音识别 + 时间对齐服务接口文档

> **支持两个前端场景**:
> - **场景 A（纯识别）**: 麦克风 → WAV → 返回文字
> - **场景 B（识别+对齐）**: 麦克风 → WAV → 返回文字 + 每个字的时间戳
>
> **目标读者**: 前端/后端开发人员或 AI Agent，只需本文档即可完成对接。
>
> **⚠️ 路径说明**: 本文档中的路径以当前 Windows 开发机为例。实际部署时，服务器大概率是 Linux，所有路径需替换为服务器上的实际路径。下文用 `<PROJECT_ROOT>` 表示 llama.cpp 项目根目录，用 `<MODEL_DIR>` 表示模型存放目录，具体值以服务器实际部署为准。
>
> **路径映射参考**（Windows 开发机 → Linux 服务器）：
>
> | 用途 | Windows（本文档） | Linux（部署时替换） |
> |------|-------------------|---------------------|
> | 项目根目录 | `D:/llamacpp` | `<PROJECT_ROOT>` 如 `/opt/llama.cpp` |
> | 可执行文件 | `D:/llamacpp/build/bin/` | `<PROJECT_ROOT>/build/bin/` |
> | 模型文件 | `D:/llamacpp/models/` | `<MODEL_DIR>` 如 `/data/models/` |
> | MinGW 运行时 | `D:/mingw64/bin/`（`export PATH`） | 不需要（Linux 原生） |

---

## 目录

1. [背景：为什么是这套方案](#1-背景为什么是这套方案)
2. [快速开始（3 步跑起来）](#2-快速开始3-步跑起来)
3. [HTTP API 接口规范](#3-http-api-接口规范)
4. [前端对接指南](#4-前端对接指南)
5. [模型说明](#5-模型说明)
6. [环境与构建（一次性）](#6-环境与构建一次性)
7. [故障排查](#7-故障排查)
8. [附录](#8-附录)

---

## 1. 背景：为什么是这套方案

### 1.1 最初尝试：在 llama.cpp 内直接跑 ForcedAligner

项目最初目标是用 llama.cpp 同时支持 ASR（语音转文字）和 ForcedAligner（时间对齐，输出每个词的开始/结束时间戳）。

ASR 很顺利——llama.cpp 的 `qwen3vl` 架构天然支持 Qwen3-ASR 模型，`convert_hf_to_gguf.py` 直接能转换，量化后推理正常，中文识别准确。

**ForcedAligner 在 llama.cpp 中跑不通。** 原因是：

- ForcedAligner 不是"输出文字"的模型。它的输出层是 5000 维的分类头（对应 0-400 秒、80ms 分辨率的时间标签），而非 152064 维的文本词汇表。
- llama.cpp 的设计前提是所有模型都输出文本 token——采样器、输出缓冲区全部按 `n_vocab` 分配。5000 维 vs 152064 维的维度不匹配导致采样器崩溃。
- 即使修改了 llama.cpp 核心代码（`llama-context.cpp` 用 `n_logits_dim` 泛化替换 `n_vocab`、`qwen3vl.cpp` 增加 `cls_out` 分类头支持、`mtmd-cli.cpp` 新增 FA 单次前向传播分支），模型能加载、能跑前向传播，但 `llama_get_logits_ith` 始终返回空——新版 llama.cpp 的 `ubatch_split` / `output_ids` 管线与多 chunk 处理产生了不兼容。

**结论：在 llama.cpp 里从头实现 ForcedAligner 的完整推理管线（词级时间戳注入、逐位置 logits 提取、LIS 修正、时间戳映射）工作量过大，且与 llama.cpp 的文本生成假设根本冲突。**

### 1.2 当前方案：两个 HTTP 服务

```
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│  场景 A: 纯识别（ASR only）                                    │
│                                                              │
│  [前端] ──POST /v1/audio/transcriptions──→ [llama-server :8088]  │
│     ↑                                                    │   │
│     └─────── {"text": "language Chinese<asr_text>..."} ───┘   │
│                                                              │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  场景 B: 识别 + 时间对齐（ASR + FA）                            │
│                                                              │
│  [前端] ──POST /pipeline──→ [pipeline_server :8765]           │
│                                  │                           │
│                                  ├─→ [llama-server :8088]    │
│                                  │     ASR 识别 → 文字        │
│                                  │                           │
│                                  └─→ [qwen3-asr-cli --server] │
│                                        FA 对齐 → 时间戳       │
│      ↑                                                    │  │
│      └── {"text":"...", "words":[{word,start,end},...]} ──┘  │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

| 服务 | 端口 | 可执行文件 | 功能 |
|------|------|-----------|------|
| ASR 服务 | 8088 | `llama-server` | 语音→文字（HTTP，llama.cpp 原生） |
| Pipeline 服务 | 8765 | `pipeline_server.py` | 语音→文字+时间戳（Python，串联 ASR+FA） |

> Pipeline 服务依赖 ASR 服务——启动 pipeline 之前必须先启动 ASR。

---

## 2. 快速开始

> ✅ 以下步骤已在 Windows 开发机上验证通过（2026-06-30 实测，Q4_K_M 模型，ASR 3.4s，Pipeline 9.8s）。

### Step 1: 设置环境

**Windows (Git Bash)**:
```bash
export PATH="/d/mingw64/bin:$PATH"
```

**Linux**:
```bash
# 通常不需要额外设置
export LD_LIBRARY_PATH=<PROJECT_ROOT>/build/lib:$LD_LIBRARY_PATH  # 如需
```

### Step 2: 启动 ASR 服务（必须，端口 8088）

```bash
# Windows
<PROJECT_ROOT>/build/bin/llama-server.exe \
    -m <MODEL_DIR>/qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q4_K_M.gguf \
    --mmproj <MODEL_DIR>/qwen3-asr-1.7b-sft-wash_aug_ep1/mmproj-qwen3-asr-1.7b-sft-wash_aug_ep1-F16.gguf \
    --host 127.0.0.1 --port 8088 -t 8 -c 4096 --no-warmup --mlock --no-jinja

# Linux（去掉 .exe，--host 0.0.0.0 允许外部访问）
<PROJECT_ROOT>/build/bin/llama-server \
    -m <MODEL_DIR>/qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q4_K_M.gguf \
    --mmproj <MODEL_DIR>/qwen3-asr-1.7b-sft-wash_aug_ep1/mmproj-qwen3-asr-1.7b-sft-wash_aug_ep1-F16.gguf \
    --host 0.0.0.0 --port 8088 -t 8 -c 4096 --no-warmup --mlock --no-jinja
```

看到 `server is listening` 即启动成功。**不要关闭终端。**

### Step 3（可选）: 启动 Pipeline 服务（如需时间对齐，端口 8765）

**开第二个终端**，执行：

```bash
export PATH="/d/mingw64/bin:$PATH"
export PYTHONPATH="D:/python_packages"   # Windows 开发机需要；Linux 通常不需要
python <PROJECT_ROOT>/tests/asr-test/pipeline_server.py --port 8765
```

看到 `[server] Ready! POST http://127.0.0.1:8765/pipeline` 即启动成功。

Pipeline 服务依赖 ASR 服务——它内部会调用 `http://127.0.0.1:8088` 做语音识别。

### Step 4: 测试

```bash
# 场景 A：纯识别
curl -s -X POST http://127.0.0.1:8088/v1/audio/transcriptions -F "file=@你的音频.wav"

# 场景 B：识别 + 时间对齐
curl -s -X POST http://127.0.0.1:8765/pipeline -F "audio=@你的音频.wav"
```

返回（`llama-server` 实际格式）：
```json
{
  "type": "transcript.text.done",
  "text": "language Chinese<asr_text>今天天气很好我们出去散步吧</asr_text>",
  "usage": {
    "input_tokens": 197,
    "output_tokens": 22,
    "total_tokens": 219
  }
}
```
`text` 字段中的实际文字用正则提取：`/<asr_text>(.*?)<\/asr_text>/`

---

## 3. HTTP API 接口规范

### 3.1 语音识别（核心接口）

```
POST /v1/audio/transcriptions
Content-Type: multipart/form-data
```

**请求参数：**

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `file` | File | ✅ | 音频文件，格式要求见 §3.2 |

**响应（200 OK）：**

```json
{
  "type": "transcript.text.done",
  "text": "language Chinese<asr_text>识别的文字内容</asr_text>",
  "usage": {
    "input_tokens": 197,
    "output_tokens": 22,
    "total_tokens": 219
  }
}
```

| 字段 | 说明 |
|------|------|
| `type` | 固定 `"transcript.text.done"` |
| `text` | 完整输出，格式 `language Chinese<asr_text>文字</asr_text>` |
| `usage.input_tokens` | 音频编码后的 token 数 |
| `usage.output_tokens` | 生成的文字 token 数 |

> `text` 字段需用正则提取实际文字：`/<asr_text>(.*?)<\/asr_text>/`

### 3.2 音频格式要求

| 参数 | 要求 |
|------|------|
| 采样率 | **16000 Hz** |
| 声道 | **单声道 (Mono)** |
| 编码 | **WAV (PCM 16-bit)** |

不满足 → 识别失败或乱码。前端必须在上传前转换。

**服务端补转换（可选）**：如果前端无法保证格式，后端收到后用 ffmpeg 预处理：
```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -sample_fmt s16 output.wav
```

### 3.3 健康检查

```
GET /health
```
返回 200 及状态 JSON。

### 3.4 完整调用示例

**curl：**
```bash
curl -s -X POST http://127.0.0.1:8088/v1/audio/transcriptions -F "file=@audio.wav"
```

**Python：**
```python
import urllib.request, json

boundary = "----FormBoundary"
with open("audio.wav", "rb") as f:
    audio_bytes = f.read()

body = b"\r\n".join([
    f"--{boundary}".encode(),
    b'Content-Disposition: form-data; name="file"; filename="audio.wav"',
    b"Content-Type: audio/wav",
    b"",
    audio_bytes,
    f"--{boundary}--".encode(),
])

req = urllib.request.Request(
    "http://127.0.0.1:8088/v1/audio/transcriptions",
    data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
)
resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
print(resp["text"])
```

**JavaScript（浏览器）：**
```javascript
async function transcribe(audioBlob) {
    const fd = new FormData();
    fd.append("file", audioBlob, "audio.wav");
    const res = await fetch("http://127.0.0.1:8088/v1/audio/transcriptions", {
        method: "POST", body: fd,
    });
    const data = await res.json();
    const m = data.text.match(/<asr_text>(.*?)<\/asr_text>/);
    return m ? m[1] : data.text;
}
```

**JavaScript（Node.js）：**
```javascript
async function transcribe(filePath) {
    const { readFileSync } = require("fs");
    const fd = new FormData();
    fd.append("file", new Blob([readFileSync(filePath)]), require("path").basename(filePath));
    const res = await fetch("http://127.0.0.1:8088/v1/audio/transcriptions", {
        method: "POST", body: fd,
    });
    const data = await res.json();
    const m = data.text.match(/<asr_text>(.*?)<\/asr_text>/);
    return m ? m[1] : data.text;
}
```

---

### 3.5 识别 + 时间对齐（Pipeline 接口）

> 此接口由 `pipeline_server.py` 提供（端口 8765），内部串联 llama-server (ASR) + qwen3-asr-cli (FA)。

```
POST /pipeline
Content-Type: multipart/form-data
```

**请求参数：**

| 字段 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `audio` | File | ✅ | 音频文件，要求同 §3.2（16kHz mono WAV） |

**响应（200 OK）：**

```json
{
  "success": true,
  "text": "今天天气很好我们出去散步吧",
  "language": "chinese",
  "words": [
    {"word": "今", "start": 0.08, "end": 0.16},
    {"word": "天", "start": 0.16, "end": 0.32},
    {"word": "天", "start": 0.32, "end": 0.48},
    {"word": "气", "start": 0.48, "end": 0.64}
  ],
  "timing": {
    "asr_s": 3.48,
    "fa_s": 6.3,
    "total_s": 9.78
  }
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `success` | bool | 是否成功 |
| `text` | string | ASR 识别的完整文字（已提取，无 `<asr_text>` 标签） |
| `language` | string | 语言标识（`chinese`/`english` 等） |
| `words[]` | array | 每个字/词的时间对齐结果 |
| `words[].word` | string | 字或词 |
| `words[].start` | float | 开始时间（秒） |
| `words[].end` | float | 结束时间（秒） |
| `timing` | object | 各阶段耗时统计 |

> **注意**: 当前实现使用**逐字对齐**（每个中文字单独一个 word），而非词级对齐。如需词级对齐，需在 `pipeline_server.py` 的 `segment_chinese()` 函数中接入 jieba 等分词库。

**curl：**

```bash
curl -s -X POST http://127.0.0.1:8765/pipeline -F "audio=@audio.wav"
```

**JavaScript（浏览器）：**

```javascript
async function transcribeWithTimestamps(audioBlob) {
    const fd = new FormData();
    fd.append("audio", audioBlob, "audio.wav");
    const res = await fetch("http://127.0.0.1:8765/pipeline", {
        method: "POST", body: fd,
    });
    return await res.json();
    // → { success, text, words: [{word, start, end}, ...], timing }
}
```

---

## 4. 前端对接指南

### 4.1 场景 A：纯识别

```
[麦克风] → getUserMedia → AudioContext 重采样至 16kHz mono
                │
                ▼
       [MediaRecorder] → WAV Blob
                │
                ▼
       [fetch POST] → :8088/v1/audio/transcriptions
                │
                ▼
       {"text": "language Chinese<asr_text>...</asr_text>"}
                │
                ▼
       [正则提取] → 展示文字
```

### 4.2 场景 B：识别 + 时间对齐

```
[麦克风] → ... → WAV Blob
                │
                ▼
       [fetch POST] → :8765/pipeline
                │
                ▼
       {"text":"...", "words":[{word,start,end},...]}
                │
                ▼
       [展示文字] + [时间轴高亮]
```

### 4.3 完整前端封装

```javascript
class ASRClient {
    constructor(asrUrl = "http://127.0.0.1:8088", pipelineUrl = "http://127.0.0.1:8765") {
        this.serverUrl = asrUrl;
        this.pipelineUrl = pipelineUrl;
    }

    /** 开始录音，返回 { stop(): Promise<Blob> } */
    async record(timeoutMs = 10000) {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: { sampleRate: 16000, channelCount: 1 }
        });
        const recorder = new MediaRecorder(stream, { mimeType: "audio/webm" });
        const chunks = [];
        recorder.ondataavailable = e => chunks.push(e.data);
        recorder.start();

        // 超时自动停止
        const timer = setTimeout(() => recorder.state === "recording" && recorder.stop(), timeoutMs);

        return {
            stop: () => new Promise(resolve => {
                clearTimeout(timer);
                recorder.onstop = async () => {
                    stream.getTracks().forEach(t => t.stop());
                    const audioCtx = new AudioContext({ sampleRate: 16000 });
                    const buf = await audioCtx.decodeAudioData(
                        await new Blob(chunks).arrayBuffer()
                    );
                    const wav = this._audioBufferToWav(buf);
                    resolve(new Blob([wav], { type: "audio/wav" }));
                };
                if (recorder.state === "recording") recorder.stop();
            }),
        };
    }

    /** 发送纯识别请求 (场景 A) */
    async transcribe(audioBlob) {
        const fd = new FormData();
        fd.append("file", audioBlob, "audio.wav");
        const res = await fetch(`${this.serverUrl}/v1/audio/transcriptions`, {
            method: "POST", body: fd,
        });
        if (!res.ok) throw new Error(`ASR error: ${res.status}`);
        const data = await res.json();
        const m = data.text?.match(/<asr_text>(.*?)<\/asr_text>/);
        return m ? m[1] : (data.text || "");
    }

    /** 发送识别+时间对齐请求 (场景 B，需 pipeline_server :8765) */
    async transcribeWithTimestamps(audioBlob) {
        const fd = new FormData();
        fd.append("audio", audioBlob, "audio.wav");
        const res = await fetch(`${this.pipelineUrl}/pipeline`, {
            method: "POST", body: fd,
        });
        if (!res.ok) throw new Error(`Pipeline error: ${res.status}`);
        return await res.json();
        // → { success, text, words: [{word, start, end}, ...], timing }
    }

    /** AudioBuffer → WAV 16-bit PCM ArrayBuffer */
    _audioBufferToWav(buffer) {
        const nCh = buffer.numberOfChannels, sr = buffer.sampleRate;
        const len = buffer.length * nCh * 2 + 44;
        const wav = new ArrayBuffer(len), v = new DataView(wav);
        const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
        ws(0, "RIFF"); v.setUint32(4, len - 8, true);
        ws(8, "WAVE"); ws(12, "fmt ");
        v.setUint32(16, 16, true); v.setUint16(20, 1, true);
        v.setUint16(22, nCh, true); v.setUint32(24, sr, true);
        v.setUint32(28, sr * nCh * 2, true);
        v.setUint16(32, nCh * 2, true); v.setUint16(34, 16, true);
        ws(36, "data"); v.setUint32(40, len - 44, true);
        let o = 44;
        for (let i = 0; i < buffer.length; i++)
            for (let ch = 0; ch < nCh; ch++) {
                v.setInt16(o, Math.max(-1, Math.min(1, buffer.getChannelData(ch)[i])) * 0x7FFF, true);
                o += 2;
            }
        return wav;
    }
}

// ── 使用：场景 A（纯识别）──
const asr = new ASRClient("http://127.0.0.1:8088");
const recorder = await asr.record(15000);   // 最长 15 秒
// ... 用户说话 ...
const blob = await recorder.stop();
const text = await asr.transcribe(blob);
console.log("识别:", text);

// ── 使用：场景 B（识别+时间戳）──
const result = await asr.transcribeWithTimestamps(blob);
console.log("文字:", result.text);
console.log("时间轴:", result.words);
// result.words = [{word: "今", start: 0.08, end: 0.16}, ...]
```

### 4.3 注意事项

- 需 HTTPS 或 localhost 才能调用 `getUserMedia`
- `MediaRecorder` 的 `mimeType: "audio/webm"` 兼容性最好
- 重采样在 `stop()` 中完成，耗时与音频长度成正比（~100ms for 10s）
- 非本机部署时，`127.0.0.1` 换成服务器 IP，服务端启动需 `--host 0.0.0.0`
- 建议加超时和重试逻辑：ASR 服务忙时可能排队

---

## 5. 模型说明

### 5.1 可用模型

| 模型 | 量化 | 大小 | 说明 |
|------|------|------|------|
| `qwen3-asr-1.7b-sft-Q4_K_M.gguf` | Q4_K_M | 1.1 GB | **推荐生产用** |
| `qwen3-asr-1.7b-sft-Q6_K.gguf` | Q6_K | 1.4 GB | 精度更好 |
| `qwen3-asr-1.7b-sft-Q8_0.gguf` | Q8_0 | 1.8 GB | 近乎无损 |
| `Qwen3-ASR-0.6B-Q4_K_M.gguf` | Q4_K_M | 462 MB | 最轻量，精度略低 |

所有模型位于 `D:/llamacpp/models/` 下各自的子目录。mmproj（音频编码器文件）各量化版本共用同一个。

### 5.2 切换模型

只改 `-m` 参数：
```bash
-m .../qwen3-asr-1.7b-sft-Q4_K_M.gguf   →   -m .../qwen3-asr-1.7b-sft-Q8_0.gguf
```

### 5.3 性能参考（CPU i9-13980HX, 8 线程）

| 量化 | RTF (13s 音频) | 10s 音频处理时间 |
|------|---------------|----------------|
| Q4_K_M | 0.58 | ~5.8s |
| Q8_0 | 0.78 | ~7.8s |

> 固定启动开销（模型加载）约 3.5-4.5s，服务常驻模式下可忽略。

---

## 6. 环境与构建（一次性）

### 6.1 开发环境（当前）

| 项目 | 值 |
|------|-----|
| OS | Windows 11 x64 |
| Shell | Git Bash (`D:\Git\bin\bash.exe`) |
| MinGW 运行时 | `D:\mingw64\bin\`（需 `export PATH`） |
| llama.cpp 构建 | `D:\llamacpp\build\bin\` |
| 编译器 | GCC 15.2.0 (MinGW-w64) |

### 6.2 Linux 部署环境

| 项目 | 典型值 |
|------|--------|
| OS | Ubuntu 22.04+ / Rocky Linux 9+ |
| 编译器 | GCC 12+ 或 Clang 16+ |
| 依赖 | `apt install build-essential cmake` |
| llama.cpp 构建 | `<PROJECT_ROOT>/build/bin/` |

### 6.3 编译

```bash
# 配置 (Windows MinGW)
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release

# 配置 (Linux / macOS)
cmake -B build -DCMAKE_BUILD_TYPE=Release

# 编译
cmake --build build --config Release -j 8
```

### 6.4 Python 依赖（仅转换模型时需要）

```bash
pip install torch transformers sentencepiece safetensors modelscope
```

### 6.5 服务管理

```bash
# 启动 (Linux)
<PROJECT_ROOT>/build/bin/llama-server \
    -m <MODEL_DIR>/qwen3-asr-1.7b-sft-wash_aug_ep1/qwen3-asr-1.7b-sft-Q4_K_M.gguf \
    --mmproj <MODEL_DIR>/qwen3-asr-1.7b-sft-wash_aug_ep1/mmproj-qwen3-asr-1.7b-sft-wash_aug_ep1-F16.gguf \
    --host 0.0.0.0 --port 8088 -t 8 -c 4096 --no-warmup --mlock --no-jinja

# 停止
Ctrl+C
# 或
pkill llama-server
```

---

## 7. 故障排查

| 症状 | 原因 | 解决 |
|------|------|------|
| 启动报 "No such file" | MinGW PATH 未设 | `export PATH="/d/mingw64/bin:$PATH"` |
| 识别结果乱码 | 音频不是 16kHz mono WAV | ffmpeg 重采样 |
| `connection refused` | 服务未启动或端口错 | 检查端口：`netstat -an \| grep 8088` |
| 服务启动后 503 | 模型还在加载 | 等 5-10 秒重试 |
| 中文终端乱码 | Windows CMD 编码问题 | 用 Git Bash，或通过 HTTP 调用 |
| 端口被占用 | 旧进程 | `taskkill /F /IM llama-server.exe` |
| `getUserMedia` 报错 | 非 HTTPS/localhost | 用 `http://localhost` |

---

## 8. 附录

### 8.1 llama.cpp 源码修改状态

当前工作区有 4 个文件被修改（未提交），是 FA 在 llama.cpp 内的尝试代码。**不影响普通 ASR 功能。** 改动已通过 `git stash` 保存：

```bash
git stash list
# stash@{0}: forced-aligner: cls_out support, n_logits_dim, mtmd-cli classifier branch
git stash pop   # 恢复改动
```

修改概要：

| 文件 | 修改 |
|------|------|
| `src/models/qwen3vl.cpp` | `cls_out` 分类头 vs `output` 文本头切换（1 行） |
| `src/llama-context.cpp` | `n_vocab` → `n_logits_dim` 泛化（~43 行） |
| `tools/mtmd/mtmd-cli.cpp` | FA 单次前向传播分支（+153 行） |
| `tools/CMakeLists.txt` | `add_subdirectory(qwen3-asr)`（+1 行） |

### 8.2 双模型 Pipeline（ASR + 时间对齐）

如需同时做识别 + 每个词的时间戳对齐（输出 `{word, start_sec, end_sec}`）：

```bash
export PATH="/d/mingw64/bin:$PATH"
export PYTHONIOENCODING=utf-8
cd D:/llamacpp
python tests/asr-test/pipeline.py --serve
```

交互命令：`/asr <音频>` 仅识别，`/align <音频>` 识别+对齐，`/quit` 退出。详见 `tests/asr-test/commands.md`。

### 8.3 新增模型（GGUF 转换 + 量化）

模型下载走 ModelScope（HuggingFace 此网络不可用）：
```python
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen3-ASR-0.6B', cache_dir='目标目录')
```

```bash
# 转换 safetensors → FP16 GGUF
PYTHONPATH="D:/python_packages" python D:/llamacpp/convert_hf_to_gguf.py \
    <HF模型目录> --outtype f16 --outfile <输出.gguf>

# 导出 mmproj（不要同时加 --outfile！）
PYTHONPATH="D:/python_packages" python D:/llamacpp/convert_hf_to_gguf.py \
    --mmproj <HF模型目录> --outtype f16

# 量化
D:/llamacpp/build/bin/llama-quantize.exe <输入-F16.gguf> <输出-Q8_0.gguf> Q8_0
```
