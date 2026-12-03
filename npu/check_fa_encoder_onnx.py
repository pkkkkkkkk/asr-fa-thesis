"""CPU-only FA encoder export audit; uses model weights and synthetic mel, never audio.

Run under a bounded user systemd service (see the project experiment record).
The exported bucket contains all 24 attention layers and preserves global eager
attention. It is a prototype, not a replacement for the deployed GGUF encoder.
"""
import argparse
import collections
import gc
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from project_config import load_config, asset
CONFIG = load_config()
import resource
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors import safe_open
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRAudioEncoderConfig
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
    Qwen3ASRAudioEncoder, SinusoidsPositionEmbedding,
    _get_feat_extract_output_lengths,
)


class EncoderBucket(torch.nn.Module):
    def __init__(self, encoder, mel_frames):
        super().__init__()
        self.encoder = encoder
        self.chunks = mel_frames // 100
        self.tokens = self.chunks * 13
        self.register_buffer("cu_seqlens", torch.tensor([0, self.tokens], dtype=torch.int32))

    def forward(self, mel, attention_bias):
        enc = self.encoder
        # Padding and the attention bias are prepared on CPU outside the graph.
        x = mel.reshape(1, 128, self.chunks, 100).permute(0, 2, 1, 3)
        x = x.reshape(self.chunks, 1, 128, 100)
        x = torch.nn.functional.gelu(enc.conv2d1(x))
        x = torch.nn.functional.gelu(enc.conv2d2(x))
        x = torch.nn.functional.gelu(enc.conv2d3(x))
        x = x.permute(0, 3, 1, 2).contiguous().reshape(self.chunks, 13, 480 * 16)
        x = enc.conv_out(x)
        x = x + enc.positional_embedding.positional_embedding[:13].unsqueeze(0)
        x = x.reshape(self.tokens, 1024)
        for layer in enc.layers:
            x = layer(x, self.cu_seqlens, attention_mask=attention_bias)[0]
        return enc.proj2(enc.act(enc.proj1(enc.ln_post(x))))


def load_encoder(model_dir):
    config = json.loads((model_dir / "config.json").read_text())["thinker_config"]["audio_config"]
    cfg = Qwen3ASRAudioEncoderConfig(**config)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        encoder = Qwen3ASRAudioEncoder(cfg)
    encoder.positional_embedding = SinusoidsPositionEmbedding(cfg.max_source_positions, cfg.d_model)
    prefix = "thinker.audio_tower."
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        weights = {key[len(prefix):]: f.get_tensor(key).float()
                   for key in f.keys() if key.startswith(prefix)}
    encoder.load_state_dict(weights, strict=True, assign=True)
    encoder.eval().requires_grad_(False)
    assert all(t.device.type == "cpu" for t in encoder.parameters())
    return encoder, len(weights)


def make_input(frames, bucket):
    # Reproducible synthetic log-mel-like values; no recordings or transcripts.
    gen = torch.Generator().manual_seed(20261127 + frames)
    source = torch.randn(128, frames, generator=gen) * 0.1
    mel = torch.nn.functional.pad(source, (0, bucket - frames)).unsqueeze(0)
    valid = int(_get_feat_extract_output_lengths(torch.tensor([frames]))[0])
    bias = torch.zeros(1, 1, 1, bucket // 100 * 13)
    bias[..., valid:] = torch.finfo(torch.float32).min
    return source, mel, bias, valid


def metrics(actual, expected):
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    return {"max_abs": float(np.max(np.abs(diff))),
            "mean_abs": float(np.mean(np.abs(diff))),
            "relative_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-12)),
            "finite": bool(np.isfinite(actual).all())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=asset(CONFIG, 'npu_reference_model_dir'))
    parser.add_argument("--output-dir", type=Path, default=asset(CONFIG, 'npu_work_dir'))
    parser.add_argument("--bucket", type=int, default=1600)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    assert args.bucket >= 1600 and args.bucket % 100 == 0
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "encoder_compatibility.json"
    model_path = args.output_dir / "fa_encoder_1600.onnx"
    report = {"scope": "synthetic CPU only; no NPU compilation/inference; no audio",
              "bucket_mel_frames": args.bucket, "dtype": "float32 from official BF16 checkpoint",
              "opset": 17, "torch": torch.__version__, "onnx": onnx.__version__,
              "onnxruntime": ort.__version__, "providers": ort.get_available_providers(),
              "reference_attention": "global eager; position reset per 100-mel CNN chunk",
              "native_forward_dynamic_risks": ["tensor.tolist and Python loops", "pad_sequence", "boolean packed indexing"],
              "validated_mel_lengths": [], "npu_compiled": False}

    def save():
        report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        if not args.check_only:
            print("Loading encoder weights only", flush=True)
            encoder, tensors = load_encoder(args.model_dir)
            wrapper = EncoderBucket(encoder, args.bucket).eval()
            report["weight_tensors"] = tensors
            report["parameters"] = sum(p.numel() for p in encoder.parameters())
            with torch.inference_mode():
                for frames in (1500, 1520):
                    src, mel, bias, valid = make_input(frames, args.bucket)
                    ref = encoder(src, feature_lens=torch.tensor([frames])).last_hidden_state
                    pred = wrapper(mel, bias)[:valid]
                    comparison = metrics(pred.numpy(), ref.numpy())
                    torch.testing.assert_close(pred, ref, atol=2e-3, rtol=2e-3)
                    report["validated_mel_lengths"].append({"mel_frames": frames, "output_frames": valid, **comparison})
                    # Only synthetic features; saved locally for a separate bounded ORT check.
                    np.savez(args.output_dir / f"synthetic_{frames}.npz", mel=mel.numpy(),
                             attention_bias=bias.numpy(), expected=ref.numpy())
                    print(f"Synthetic reference check {frames}: {comparison}", flush=True)
                    save()
                print("Exporting static bucket with all 24 layers", flush=True)
                started = time.monotonic()
                torch.onnx.export(wrapper, (mel, bias), str(model_path), opset_version=17,
                                  input_names=["mel", "attention_bias"], output_names=["audio_embeddings"],
                                  dynamo=False, do_constant_folding=True)
                report["export_seconds"] = time.monotonic() - started
            del wrapper, encoder, ref, pred, mel, src, bias
            gc.collect()
            save()
        else:
            report.update(json.loads(report_path.read_text()))

        print("Checking ONNX graph", flush=True)
        onnx.checker.check_model(str(model_path), full_check=True)
        report["onnx_checker"] = "passed with full_check=True"
        graph = onnx.load(str(model_path), load_external_data=False)
        ops = collections.Counter(node.op_type for node in graph.graph.node)
        report["operators"] = dict(sorted(ops.items()))
        report["nodes"] = sum(ops.values())
        report["inputs"] = {i.name: [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
                            for i in graph.graph.input}
        report["outputs"] = {i.name: [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
                             for i in graph.graph.output}
        # AMD table checked 2026-11-27. This is an operator-name screening only,
        # not a compiler result or a guarantee for a particular tensor configuration.
        report["amd_bf16_table_gaps"] = {op: ops[op] for op in ("LayerNormalization", "Softmax", "Gelu", "Range", "NonZero", "GatherND") if op in ops}
        report["amd_operator_source"] = "https://ryzenai.docs.amd.com/en/latest/ops_support.html"
        report["model_bytes"] = model_path.stat().st_size
        del graph
        gc.collect()
        save()
        print("Running ORT CPU synthetic check (two threads)", flush=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        report["ort_cpu"] = []
        for frames in (1500, 1520):
            with np.load(args.output_dir / f"synthetic_{frames}.npz") as case:
                out = session.run(None, {"mel": case["mel"], "attention_bias": case["attention_bias"]})[0]
                ref = case["expected"]
                comparison = metrics(out[:len(ref)], ref)
                np.testing.assert_allclose(out[:len(ref)], ref, atol=2e-3, rtol=2e-3)
                report["ort_cpu"].append({"mel_frames": frames, **comparison})
                print(f"ORT CPU {frames}: {comparison}", flush=True)
                save()
        report["status"] = "ONNX and CPU checks passed; NPU compiler check pending"
        save()
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
        save()
        raise


if __name__ == "__main__":
    main()
