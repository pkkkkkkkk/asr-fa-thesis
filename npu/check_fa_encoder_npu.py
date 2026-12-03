"""Compile-only FA encoder audit, separate from NPU execution validation.

Use a bounded systemd user service. No audio or inference is performed here.
An ORT session with only the CPU provider is always treated as a failure.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from project_config import load_config, asset
CONFIG = load_config()
import resource
import time
import traceback


def main():
    # Disable dumps only for this compiler process, including piped apport
    # handlers (which can ignore the shell's RLIMIT_CORE setting).
    if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Unable to disable this process's core dumps")
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=asset(CONFIG, 'npu_work_dir'))
    parser.add_argument("--run-name", default="encoder-1600-rai190")
    parser.add_argument("--quicktest-report", type=Path, default=asset(CONFIG, 'npu_seed_dir') / 'quicktest-190-fw64-resources.json')
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data-storage", choices=["auto", "unvectorized", "vectorized"], default="auto")
    args = parser.parse_args()
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = root / args.run_name
    run.mkdir(exist_ok=False)
    report_path = run / "compile_status.json"
    report = {"scope": "compile only; no audio, inference or performance test",
              "model": str((args.model or (root / "fa_encoder_1600.onnx" if (root / "fa_encoder_1600.onnx").exists() else asset(CONFIG, "npu_seed_dir") / "fa_encoder_1600.onnx")).resolve()),
              "npu_execution_validated": False, "status": "started"}
    report["quicktest_exit_code"] = json.loads(args.quicktest_report.read_text())["exit_code"]
    started = time.monotonic()

    def save():
        report["elapsed_s"] = time.monotonic() - started
        report["peak_process_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    save()
    try:
        os.environ["XLNX_ONNX_EP_REPORT_FILE"] = "operator_assignment.json"
        import onnxruntime as ort
        class StrictSession(ort.InferenceSession):
            def set_providers(self, providers=None, provider_options=None):
                if not providers or "VitisAIExecutionProvider" not in providers:
                    raise RuntimeError("Refusing ORT's automatic CPU-only retry")
                return super().set_providers(providers, provider_options)
        report["ort_version"] = ort.__version__
        report["available_providers"] = ort.get_available_providers()
        if "VitisAIExecutionProvider" not in report["available_providers"]:
            raise RuntimeError("VitisAIExecutionProvider is unavailable")
        config = {
            "passes": [
                {"name": "init", "plugin": "vaip-pass_init"},
                {"name": "vaiml_partition", "plugin": "vaip-pass_vaiml_partition",
                 "vaiml_config": {"optimize_level": 1, "preferred_data_storage": args.data_storage}}
            ],
            "target": "VAIML",
            "targets": [{"name": "VAIML", "pass": ["init", "vaiml_partition"]}]
        }
        config_path = run / "vai_ep_config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 1
        options.add_session_config_entry("ep.context_enable", "1")
        options.add_session_config_entry("ep.context_file_path", str(run / "encoder_ctx.onnx"))
        options.add_session_config_entry("ep.context_embed_mode", "0")
        provider_options = {"config_file": str(config_path), "cache_dir": str(run),
                            "cache_key": "compiled", "enable_cache_file_io_in_mem": "0"}
        report["provider_options"] = provider_options
        report["status"] = "creating_session"
        save()
        session = StrictSession(report["model"], sess_options=options,
                                       providers=["VitisAIExecutionProvider", "CPUExecutionProvider"],
                                       provider_options=[provider_options, {}])
        session.disable_fallback()
        report["session_providers"] = session.get_providers()
        if "VitisAIExecutionProvider" not in report["session_providers"]:
            raise RuntimeError("ORT fell back to a CPU-only session")
        report["inputs"] = [{"name": x.name, "shape": x.shape, "type": x.type}
                            for x in session.get_inputs()]
        report["outputs"] = [{"name": x.name, "shape": x.shape, "type": x.type}
                             for x in session.get_outputs()]
        report["assignment_reports"] = [str(p) for p in run.rglob("operator_assignment.json")]
        report["status"] = "session_created; inspect assignment report before claiming NPU coverage"
        save()
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    except BaseException:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        save()
        raise


if __name__ == "__main__":
    main()
