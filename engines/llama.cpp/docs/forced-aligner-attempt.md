# ForcedAligner 在 llama.cpp 中的实现尝试

## 背景

Qwen3-ForcedAligner 是一个序列标注模型（非自回归生成模型）。与 ASR 不同，它不输出文本 token，而是在每个 `<timestamp>` 位置输出 5000 维分类标签，每个分类对应一个时间偏移（80ms 分辨率）。

## 参考实现：qwen3-asr.cpp

项目 [predict-woo/qwen3-asr.cpp](https://github.com/predict-woo/qwen3-asr.cpp) 提供了 ForcedAligner 的正确实现方式：

### Prompt 构建
```
<audio_start> <pad> × N <audio_end> word1_BPE_tokens <ts> <ts> word2_BPE_tokens <ts> <ts> ...
```
- 每个词后插入两个 `<timestamp>` token（start + end）
- 使用 `parse_special = true` 让 tokenizer 正确解析 `<timestamp>`

### 推理方式：单次前向传播
- **不是**逐 token 自回归生成
- 一次性将所有 token 送入 decoder，使用 causal mask
- 一次 `forward_decoder` 调用计算全部位置的 logits

### 输出提取
```
for each <ts> position: argmax(logits[i], 5000) → class_id
class_id × 80ms → 时间(秒)
LIS 算法修正非单调异常值
配对 → {word: {start, end}}
```

## 已完成的修改

### 1. `src/models/qwen3vl.cpp`（1 行）
```cpp
// 有 cls_out 时使用分类头，否则用文本输出头
cur = build_lora_mm(model.cls_out ? model.cls_out : model.output, cur, model.output_s);
```

### 2. `src/llama-context.cpp`（约 15 行）
在 `get_logits_ith`、`encode`、`decode`、`output_reserve`、`output_reorder` 五个函数中，将 logits 缓冲区维度从 `n_vocab` 改为：
```cpp
const int64_t n_logits_dim = model.hparams.n_cls_out > 1 ? model.hparams.n_cls_out : model.vocab.n_tokens();
```
- 对所有非分类器模型（`n_cls_out = 0`），行为与修改前完全一致
- 对 ForcedAligner（`n_cls_out = 5000`），正确分配 5000 维而非 152064 维

### 3. `tools/mtmd/mtmd-cli.cpp`（约 80 行新增）
在 `main()` 的 single-turn 分支中新增 ForcedAligner 处理路径：
- 检测 `n_cls_out > 1` 进入 FA 模式
- 绕过 chat template，构建裸 prompt：`<__media__>\n<ref_text><timestamp><timestamp>`
- 通过 `mtmd_tokenize` 分词
- 音频 chunk 用 `mtmd_helper_eval_chunk_single` 处理
- 文本 chunk 手动构建 `llama_batch`，只在 `<timestamp>` 位置设 `batch.logits = true`
- 调用 `llama_decode` 完成单次前向传播
- 用 `llama_get_logits_ith(i)` 读取分类输出

其中旧的 auto-regressive 分支（`generate_response` 内约 40 行）已不再被 single-turn 模式使用。

## 测试命令

```bash
export PATH="/d/mingw64/bin:$PATH"

echo "/quit" | D:/llamacpp/build/bin/llama-mtmd-cli.exe \
    -m D:/llamacpp/models/Qwen3-ForcedAligner-0.6B/Qwen3-ForcedAligner-0.6B-Q4_K_M.gguf \
    --mmproj D:/llamacpp/models/Qwen3-ForcedAligner-0.6B/mmproj-Qwen3-ForcedAligner-0.6B-F16.gguf \
    --audio D:/llamacpp/audios/resampled_16k/1.wav.reformatted.wav_main_vocal_16k.wav \
    -p "真服了" \
    -n 1 -t 8 --no-mmap --no-warmup
```

## 当前现象

模型加载正常，音频编码正常，前向传播完成（无崩溃），但 logits 读取失败：

```
[FA] 2 ts positions, logits [2 x 5000] -> fa_logits.bin
E get_logits_ith: invalid logits id 0, reason: batch.logits[0] != true
E get_logits_ith: invalid logits id 1, reason: batch.logits[1] != true
```

- `fa_logits.bin` 文件被创建，但内容为零值（logits 未被实际写入）
- `[FA] 2 ts positions` 表示我们正确找到了 2 个 `<timestamp>` 位置
- 但 `llama_get_logits_ith(0)` 和 `llama_get_logits_ith(1)` 调用均失败

## 问题分析

### 原因定位

`llama_get_logits_ith(i)` 的内部逻辑（`src/llama-context.cpp:796`）：

```cpp
int64_t llama_context::output_resolve_row(int32_t i) const {
    // i 是 output 索引，通过 output_ids 映射到内部行号
    j = output_ids[i];
    if (j < 0) {
        // output_ids[i] 为 -1，说明该位置没有 output
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }
    return j;
}
```

**问题**：`output_ids[0]` 和 `output_ids[1]` 的值都是 -1。这说明 `llama_decode` 内部虽然收到了 `batch.logits[j] = true` 的标记，但 `output_ids` 数组并没有被正确填充。

### 为什么会出现这个情况

llama.cpp 新版（commit 95b8b8e）引入了 `ubatch_split` 机制，output 管线比早期版本更复杂。`output_ids` 的构造逻辑分布在多处：

| 位置 | 行号 | 作用 |
|------|------|------|
| `ubatch_split` | 1371 | 初始化 `output_ids[i] = i`（恒等映射） |
| decode | 1960 | `output_ids[out_id] = i` |
| decode | 1989 | `fill(output_ids, -1)` 清空 |
| decode | 1992 | `output_ids[out_ids[i]] = i` 逆映射 |
| `output_reserve` | 2143 | `fill(output_ids, -1)` 再次清空 |

**目前未看透的点**：在 `batch.logits[j] = true` 的条件下，`output_ids` 的填充链路是如何走的。特别是：

1. `n_outputs`（输出计数）与 `output_ids` 的关系
2. `output_reserve` 中 `output_ids` 的清空/重填逻辑
3. 多 chunk 处理时 `output_ids` 是否被正确累加

### 可能的解决方向

1. **深入阅读** `output_reserve` 和 decode 中 output 管线的完整逻辑
2. **尝试在音频 chunk 处理前设置 `logits_last = true`**，看是否会改变 output_ids 行为
3. **将所有 token（音频+文本）合并到一个 `llama_batch`**，在单次 `llama_decode` 中处理
4. **直接在 GGUF 层面读取** `t_logits` 张量（绕过 `llama_get_logits_ith`）

## 文件清单

| 文件 | 状态 | 说明 |
|------|------|------|
| `src/models/qwen3vl.cpp` | 已修改 | 1 行，使用 cls_out |
| `src/llama-context.cpp` | 已修改 | ~15 行，n_logits_dim |
| `tools/mtmd/mtmd-cli.cpp` | 已修改 | ~80 行新增 FA 分支 |
| `tools/mtmd/mtmd-cli.cpp.bak` | 备份 | 原始文件 |
| `docs/forced-aligner-attempt.md` | 本文档 | |
| `docs/qwen3-asr-usage.md` | ASR 使用文档 | |

## Git stash

所有改动已通过以下 stash 保存，可随时恢复：

```
git stash list
stash@{0}: forced-aligner: cls_out support, n_logits_dim, mtmd-cli classifier branch
```

恢复命令：`git stash pop`

## 后续工作

1. 解决 `output_ids` / logits 读取问题
2. 实现分词级别的 `<timestamp>` 插入（目前只在末尾放两个）
3. 实现 LIS 修正（`fix_timestamp_classes`）
4. 实现 `classes_to_timestamps`
5. 输出 JSON 格式的 `{word, start, end}`
