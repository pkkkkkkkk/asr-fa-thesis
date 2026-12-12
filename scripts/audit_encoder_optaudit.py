"""Independent saved-evidence audit for frontend-only Encoder optimization.

This module reads arrays/models and can unpack native archives with a CPU utility.
It never constructs an inference session or launches an accelerator workload.
"""
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile
import shutil

from audit_encoder_diagnostics import array, distance, durable, require, resource_evidence, sha, close, duration, interval_union, counter_record
from encoder_optaudit_stats import distribution, numerical_summary, latency_summary, paired_counts

EXPORT = "results/encoder-export/run-20261204T050328Z-ca71b5a4"
REAL = "results/encoder-real-mel/20261211T105235Z-03ba34"


def read(path):
    return json.loads(Path(path).read_text())


def info_array(root, info):
    path = (root / info["path"]).resolve()
    require(path.is_relative_to((root / "results").resolve()), "array outside private result roots")
    require(info.get("dtype", "<f4") in ("<f4", "float32"), "FP32 array required")
    return array(path, info["shape"], info["sha256"])


def checked_metric(actual, reference, saved):
    actual_metric = distance(actual, reference)
    for key in ("max_abs", "mean_abs", "relative_l2", "cosine", "norm_ratio", "reference_l2"):
        if key in saved and saved[key] is not None:
            close(actual_metric[key], saved[key], "optimization metric " + key)
    for key in ("absolute_l2", "delta_l2"):
        if key in saved:
            close(actual_metric["delta_l2"], saved[key], "optimization metric " + key)
    return actual_metric


def initializer_arrays(model):
    from onnx import numpy_helper
    return {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}


def normalized_node(node, inputs=None, outputs=None, name=None):
    revised = copy.deepcopy(node)
    if inputs is not None:
        del revised.input[:]
        revised.input.extend(inputs)
    if outputs is not None:
        del revised.output[:]
        revised.output.extend(outputs)
    if name is not None:
        revised.name = name
    return revised.SerializeToString()


def verify_convolution_reconstruction(original, candidate, prepared):
    """Parse actual slices, Conv leaves, sum chain, Erf GELU and channel join."""
    import numpy as np
    from onnx import helper
    original_params, params = initializer_arrays(original), initializer_arrays(candidate)
    candidate_nodes = {output: node for node in candidate.graph.node for output in node.output}
    it, ot = prepared["in_tile"], prepared["out_tile"]
    require(it > 0 and ot > 0, "positive tile sizes")
    manifest = {(entry["source_weight"], tuple(entry["out_range"]), tuple(entry["in_range"])): entry for entry in prepared["conv_tiles"]}
    require(len(manifest) == len(prepared["conv_tiles"]), "duplicate tile manifest")
    inspected, reconstructed, convolution_count = set(), [], 0
    raw = list(original.graph.node)
    for index, conv in enumerate(raw):
        if conv.op_type != "Conv":
            continue
        activation = raw[index + 1:index + 6]
        require([node.op_type for node in activation] == ["Mul", "Div", "Erf", "Add", "Mul"], "original Erf GELU chain")
        output = activation[-1].output[0]
        weight, bias = (original_params[conv.input[i]] for i in (1, 2))
        rebuilt, rebuilt_bias = np.empty_like(weight), np.empty_like(bias)
        coverage = np.zeros(weight.shape[:2], np.uint8)
        attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
        channel_parts, row_outputs = [], []
        for start in range(0, weight.shape[1], it):
            stop = min(start + it, weight.shape[1])
            input_name = conv.input[0]
            if start or stop != weight.shape[1]:
                input_name = output + f"_channels{start}"
                node = candidate_nodes[input_name]
                require(node.op_type == "Slice" and node.input[0] == conv.input[0], "Conv channel slice input")
                require([params[name].tolist() for name in node.input[1:4]] == [[start], [stop], [1]], "Conv channel slice bounds/axis")
            channel_parts.append((input_name, start, stop))
        for row in range(0, weight.shape[0], ot):
            end = min(row + ot, weight.shape[0])
            prefix, products = output + f"_out{row}", []
            for input_name, start, stop in channel_parts:
                value = prefix + f"_in{start}"
                node = candidate_nodes[value]
                require(node.op_type == "Conv" and node.input[0] == input_name, "actual tiled Conv input")
                require({a.name: helper.get_attribute_value(a) for a in node.attribute} == attrs, "Conv attributes changed")
                require(params[node.input[1]].tobytes() == weight[row:end, start:stop].tobytes(), "Conv tile weight differs")
                require(list(params[node.input[1]].shape) == [end-row, stop-start, *weight.shape[2:]], "Conv tile weight shape")
                require(len(node.input) == (3 if start == 0 else 2), "bias must occur once before full sum")
                if start == 0:
                    require(params[node.input[2]].tobytes() == bias[row:end].tobytes(), "Conv tile bias differs")
                    rebuilt_bias[row:end] = params[node.input[2]]
                rebuilt[row:end, start:stop] = params[node.input[1]]
                coverage[row:end, start:stop] += 1
                key = (conv.input[1], (row, end), (start, stop))
                entry = manifest[key]
                require(entry["source_bias"] == conv.input[2] and entry["bias_in_this_partial"] == (start == 0), "tile manifest bias")
                require(entry["weight_shape"] == list(params[node.input[1]].shape), "tile manifest shape")
                require(hashlib.sha256(params[node.input[1]].tobytes()).hexdigest() == entry["weight_sha256"], "tile manifest weight SHA")
                if start == 0:
                    require(hashlib.sha256(params[node.input[2]].tobytes()).hexdigest() == entry["bias_sha256"], "tile manifest bias SHA")
                inspected.add(key)
                convolution_count += 1
                products.append(value)
            value = products[0]
            for k, part in enumerate(products[1:]):
                combined = prefix + f"_sum{k}"
                node = candidate_nodes[combined]
                require(node.op_type == "Add" and list(node.input) == [value, part], "full Conv sum leaves/order")
                value = combined
            rename = {conv.output[0]: value}
            for source in activation:
                inputs = [rename.get(name, name) for name in source.input]
                outputs = [prefix + "_" + name for name in source.output]
                actual = candidate_nodes[outputs[0]]
                require(normalized_node(actual) == normalized_node(source, inputs, outputs, outputs[0]), "GELU must follow full sum unchanged")
                for name in source.input:
                    if name in original_params:
                        require(params[name].tobytes() == original_params[name].tobytes(), "GELU constant changed")
                rename.update(zip(source.output, outputs))
            row_outputs.append(rename[output])
        join = candidate_nodes[output]
        require(join.op_type == "Concat" and list(join.input) == row_outputs, "Conv output channel order")
        require({a.name: helper.get_attribute_value(a) for a in join.attribute} == {"axis": 1}, "Conv concat axis")
        require(np.all(coverage == 1), "Conv tile gap or overlap")
        require(rebuilt.tobytes() == weight.tobytes() and rebuilt_bias.tobytes() == bias.tobytes(), "reconstructed original parameters")
        reconstructed.append({"weight": conv.input[1], "bias": conv.input[2], "weight_elements": int(weight.size), "bias_elements": int(bias.size)})
    require(len(reconstructed) == 3 and inspected == set(manifest), "three Conv complete tile coverage")
    require(sum(node.op_type == "Conv" for node in candidate.graph.node) == convolution_count, "unexpected candidate Conv")
    require(params["position100"].tobytes() == original_params["position100"].tobytes(), "position first13 changed")
    require(hashlib.sha256(params["position100"].tobytes()).hexdigest() == prepared["position_sha256"], "position SHA")
    return {"convolutions": 3, "actual_partial_convolutions": convolution_count,
            "original_weight_bias_reconstruction": True, "bias_once_full_sum_then_erf_gelu": True,
            "input_slices_and_output_channel_order_verified": True, "position_first13_unchanged": True,
            "tile_coverage_no_gap_or_overlap": True}


def downstream_fingerprint(model, start="v20"):
    active, nodes = {start}, []
    for node in model.graph.node:
        if any(name in active for name in node.input):
            nodes.append(node.SerializeToString())
            active.update(node.output)
    params = initializer_arrays(model)
    used = {name for node in model.graph.node if node.SerializeToString() in nodes for name in node.input if name in params}
    return nodes, {name: hashlib.sha256(params[name].tobytes()).hexdigest() for name in used}


def frontend_counters(folder, resource_folder, label, expected):
    text = (folder / (label + ".txt")).read_text()
    rows = [tuple(map(int, match)) for match in re.findall(r"\|\s*(\d+)\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)", text)]
    require(len(rows) == 1 and rows[0][1] == rows[0][2] == expected, "frontend raw XRT submit/completion")
    sampled = set()
    for line in (resource_folder / "resources.jsonl").read_text().splitlines():
        sampled.update(int(pid) for pid in json.loads(line)["processes"])
    require(rows[0][0] in sampled, "frontend XRT PID not owned by supervised task")
    return rows[0][0]


def frontend_saved_evidence(root, directory, private):
    import numpy as np
    import onnx
    prepared, launch, state = (read(directory / name) for name in ("prepared.json", "launch.json", "result.json"))
    require(prepared["status"] == "passed_cpu_semantic_gate" and state["status"] == "completed", "frontend run completion")
    require(state["production_unchanged"], "frontend production processes changed")
    require(sha(directory / "runner.py") == launch["runner_sha256"] and sha(directory / "plan.json") == launch["plan_sha256"], "frontend frozen source")
    require(sha(directory / "original/model.onnx") == prepared["original_model_sha256"], "original frontend model SHA")
    require(sha(directory / "candidate/model.onnx") == prepared["graph_sha256"], "candidate frontend model SHA")
    require(sha(root / EXPORT / "encoder_dynamic.onnx") == prepared["source_m2_graph_sha256"], "M2 graph source")
    require(sha(root / EXPORT / "weights.f32") == prepared["source_weights_sha256"], "M2 weights source")
    require(sha(root / REAL / "private/windows.json") == prepared["source_real_windows_sha256"], "real windows source")
    original = onnx.load(directory / "original/model.onnx")
    candidate = onnx.load(directory / "candidate/model.onnx")
    old_source = Path(prepared["source_frontend"])
    require(sha(old_source / "model.onnx") == prepared["source_frontend_graph_sha256"], "old frontend graph lineage")
    require(sha(old_source / "compiled/compiled.rai") == prepared["source_frontend_rai_sha256"], "old frontend native lineage")
    reconstruction = verify_convolution_reconstruction(original, candidate, prepared)
    old_model = onnx.load(old_source / "model.onnx")
    require(downstream_fingerprint(old_model) == downstream_fingerprint(candidate), "conv_out/position tail changed")
    mapping = {entry["name"]: entry["fp32_bytes_sha256"] for entry in read(root / EXPORT / "export.json")["mapping"]}
    original_parameters = initializer_arrays(original)
    required_names = {name for node in original.graph.node if node.op_type == "Conv" for name in node.input[1:3]}
    linears = [node for node in original.graph.node if node.op_type == "Gemm"]
    require(len(linears) == 1 and len(linears[0].input) == 2, "original bias-free conv_out")
    required_names.add(linears[0].input[1])
    require(len(required_names) == 7 and all(name in mapping for name in required_names), "seven original Conv and conv_out parameters")
    for name in required_names:
        require(hashlib.sha256(original_parameters[name].tobytes()).hexdigest() == mapping[name], "original same-source parameter")
    m2 = onnx.load(root / EXPORT / "encoder_dynamic.onnx", load_external_data=False)
    position_tensor = next(item for item in m2.graph.initializer if item.name == "a.position_embd.weight")
    position = onnx.numpy_helper.to_array(position_tensor, base_dir=str(root / EXPORT))
    require(original_parameters["position100"].tobytes() == np.ascontiguousarray(position[:13]).tobytes(), "position100 differs from original M2 first13 rows")
    matched = len(required_names)
    require(Counter(row["cohort"] for row in prepared["blocks"]) == {"synthetic": 16, "real": 79}, "frontend fixed input coverage")
    evidence = {which: read(directory / which / "evidence.json") for which in ("old", "candidate")}
    old_reused = (directory / "old/reuse.json").exists()
    if old_reused:
        reuse = read(directory / "old/reuse.json")
        require(reuse["new_npu_calls"] == 0, "reused old result must not count new calls")
    for which, item in evidence.items():
        require(item["status"] == "completed_frontend_candidate_screen" and item["all_npu"], "frontend actual execution")
        require(item["graph_sha256"] == (prepared["graph_sha256"] if which == "candidate" else prepared["source_frontend_graph_sha256"]), "frontend executed graph")
        require(item["formal_calls"] == 285 and item["total_npu_calls"] == 384, "frontend execution budget")
        require(item["unprofiled_counters"]["completed"] == 289 and item["profile_counters"]["completed"] == 95, "frontend cold/warm/formal/profile separation")
        require(item["profile"]["kernel_events"] == {"VitisAIExecutionProvider": 95}, "frontend placement")
        require(not item["assignment"].get("CPU", 0) and item["assignment"].get("VAIML", 0) > 0, "frontend CPU arithmetic fallback")
        profile = Path(item["profile"]["path"])
        require(sha(profile) == item["profile"]["sha256"], "frontend profile SHA")
        events = [event for event in read(profile) if event.get("args", {}).get("provider")]
        require(Counter(event["args"]["provider"] for event in events) == {"VitisAIExecutionProvider": 95}, "frontend profile actual providers")
        actual_folder = profile.parent
        resources = actual_folder.parent / ("supervise-" + which)
        resource_evidence(resources / "resources.json")
        frontend_counters(actual_folder, resources, "contexts-after-unprofiled", 289)
        frontend_counters(actual_folder, resources, "contexts-after-profile", 95)
    resource_evidence(directory / "supervise-cpu/resources.json")
    resource_evidence(directory / "supervise-summary/resources.json")
    real_plan = read(root / REAL / "private/windows.json")["windows"]
    real_windows = {row["key"]: row for row in real_plan}
    real_groups = {case: i for i, case in enumerate(dict.fromkeys(row["case_id"] for row in real_plan))}
    source_arrays = {}
    groups, arrays_verified = {}, 0
    for block in prepared["blocks"]:
        inp, expected, single, lowered = (info_array(root, block[key]) for key in ("input", "expected", "single_cpu", "candidate_cpu"))
        require(inp.shape == (1, 128, 100) and expected.shape == single.shape == lowered.shape == (13, 1024), "frontend block shapes")
        if block["cohort"] == "real":
            source = block["source"]
            window = real_windows[source["window_key"]]
            require(source["mel"] == window["mel"] and source["mel_sha256"] == window["mel_sha256"], "frontend real source window")
            require(block["group"] == real_groups[window["case_id"]] and block["window"] == window["window_index"], "frontend real group/window association")
            key = window["key"]
            if key not in source_arrays:
                source_arrays[key] = array(window["mel"], window["input_shape"], window["mel_sha256"])
            original_block = np.ascontiguousarray(source_arrays[key][:, :, block["block"]*100:(block["block"]+1)*100])
            require(original_block.tobytes() == inp.tobytes(), "frontend original Mel block bytes")
        else:
            require(block["cohort"] == "synthetic", "frontend unknown cohort")
            source = Path(block["source"]["input_files"][block["block"]])
            require(source.read_bytes() == inp.tobytes(), "frontend synthetic block bytes")
        for name, a, b in (("single_cpu_vs_m2_prefix", single, expected), ("candidate_cpu_vs_m2_prefix", lowered, expected), ("candidate_cpu_vs_single", lowered, single)):
            metric = checked_metric(a, b, block[name])
            require(metric["max_abs"] <= 1e-4 and metric["mean_abs"] <= 1e-5 and metric["relative_l2"] <= 1e-4, "frontend CPU representation gate")
        values = {"cpu": expected}
        times = {}
        for which, item in evidence.items():
            saved = item["cases"][block["key"]]
            require(saved["input"]["sha256"] == block["input"]["sha256"] and len(saved["runs"]) == 3, "frontend input/repeat association")
            first, elapsed = None, []
            for output in saved["runs"]:
                actual = info_array(root, output)
                require(actual.shape == (13, 1024), "frontend actual output shape")
                if first is None:
                    first = actual
                require(actual.tobytes() == first.tobytes(), "frontend repeated output byte stability")
                metric = distance(actual, expected)
                require(metric["missing_nonzero_rows"] == metric["missing_nonzero_columns"] == 0, "frontend missing nonzero rows/columns")
                for name in ("vs_cpu", "vs_expected"):
                    if name in output:
                        checked_metric(actual, expected, output[name])
                elapsed.append(output["elapsed_ns"] / 1e6)
                arrays_verified += 1
            values[which] = first
            times[which] = elapsed
            if which == "old" and block["cohort"] == "synthetic":
                require(sha(Path(block["old_saved_output"]["path"])) == saved["runs"][0]["sha256"], "old synthetic output changed")
        group = groups.setdefault((block["cohort"], block["group"]), [])
        group.append({"window": block["window"], "block": block["block"], "values": values, "times": times})
    private_rows, public = [], {}
    for cohort in ("synthetic", "real"):
        selected = [(key, rows) for key, rows in groups.items() if key[0] == cohort]
        require(len(selected) == (2 if cohort == "synthetic" else 6), "frontend group coverage")
        metrics = {which: [] for which in ("old", "candidate", "candidate_vs_old")}
        timing = {which: [] for which in ("old", "candidate")}
        for key, rows in selected:
            rows.sort(key=lambda row: (row["window"], row["block"]))
            require(len({(row["window"], row["block"]) for row in rows}) == len(rows), "duplicate frontend block position")
            values = {name: np.concatenate([row["values"][name] for row in rows]) for name in ("cpu", "old", "candidate")}
            evaluated = {"old": distance(values["old"], values["cpu"]), "candidate": distance(values["candidate"], values["cpu"]),
                         "candidate_vs_old": distance(values["candidate"], values["old"])}
            group_times = {which: [math.fsum(row["times"][which][rep] for row in rows) for rep in range(3)] for which in timing}
            private_rows.append({"cohort": cohort, "group": key[1], "metrics": evaluated, "local_three_repeat_sum_ms": group_times})
            for which in metrics:
                metrics[which].append(evaluated[which])
            for which in timing:
                timing[which].append(math.fsum(group_times[which]) / 3)
        section = {which: {name: distribution([row[name] for row in values]) for name in ("max_abs", "mean_abs", "relative_l2", "cosine", "norm_ratio")} for which, values in metrics.items()}
        if cohort == "real":
            section["relative_l2_paired_counts"] = paired_counts([r["relative_l2"] for r in metrics["candidate"]], [r["relative_l2"] for r in metrics["old"]])
        section["local_session_wall_ms"] = {which: distribution(values) for which, values in timing.items()}
        section["timing_scope"] = ("Historical reused old timings versus new candidate; noncontemporaneous local screen, not a paired speedup claim."
                                   if old_reused else "Separate old-then-candidate local frontend screen, three repeats per block; not paired complete Encoder timing or a stable speedup claim.")
        public[cohort] = section
    durable(private / (directory.name + "-frontend.json"), {"recording_rows": private_rows})
    return {"source_run": str(directory.relative_to(root)), "in_tile": prepared["in_tile"], "out_tile": prepared["out_tile"],
            "semantic_and_parameter_checks": reconstruction, "same_source_parameter_tensors": matched,
            "conv_out_and_position_downstream_graph_unchanged": True, "saved_actual_outputs_recomputed": arrays_verified,
            "historical_execution_calls_per_backend": 384, "historical_xrt_calls_per_backend": 384,
            "old_results_reused_without_new_calls": old_reused,
            "local_aggregates": public, "acceptance_scope": "Candidate screening only; all candidates, worsening counts and full-recording outcomes must be disclosed."}


def native_archive(root, archive_path, destination, cache):
    """Decode the bytes actually embedded in a context archive, never its manifest alone."""
    digest = sha(archive_path)
    if digest in cache:
        return cache[digest]
    from project_config import load_config, asset
    tool = asset(load_config(), "npu_runtime_root") / "bootstrap-venv/lib/python3.12/site-packages/flexmlrt/bin/vaiml_fbs_utils"
    destination.mkdir(parents=True, exist_ok=False)
    rai = destination / "embedded.rai"
    with tarfile.open(archive_path) as archive:
        require(sorted(archive.getnames()) == ["compiled.rai", "context.json"], "native archive members")
        require(all(member.isfile() and not Path(member.name).is_absolute() and ".." not in Path(member.name).parts for member in archive.getmembers()), "native archive traversal or links")
        package = json.load(archive.extractfile("context.json"))
        with rai.open("wb") as output:
            shutil.copyfileobj(archive.extractfile("compiled.rai"), output, length=1024**2)
    extracted = destination / "decoded"
    extracted.mkdir()
    with (destination / "decode.log").open("wb") as log:
        subprocess.run([str(tool), "-m", str(extracted), "-c", str(rai), "-d", "1"], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    result = {"directory": extracted, "package": package, "rai_sha256": sha(rai),
              "archive_sha256": digest, "decoder_sha256": sha(tool)}
    cache[digest] = result
    return result


def file_hashes(directory):
    return {path.relative_to(directory).as_posix(): sha(path) for path in sorted(directory.rglob("*")) if path.is_file()}


def metadata_without_paths(item, frontend=False):
    item = copy.deepcopy(item)
    params = item["vaimlParam"]
    for key in ("vaimlModelPath", "vaimlUnarchivePath"):
        params[key] = "<native-path>"
    if frontend:
        params["subgraphName"] = "frontend"
        params["configJson"] = "<config-path>"
        for key in ("id", "inputs", "outputs"):
            item.pop(key, None)
    return item


def context_graph_without_log_paths(model):
    model = copy.deepcopy(model)
    for node in model.graph.node:
        if node.op_type == "EPContext":
            for attr in node.attribute:
                if attr.name == "log_dir":
                    attr.s = b"<native-log-path>"
    return model.SerializeToString()


def package_saved_evidence(root, directory, private, cache):
    import onnx
    from onnx import helper
    launch = read(directory / "launch.json")
    candidate = Path(launch["candidate"])
    candidate_evidence = read(candidate / "evidence.json")
    export = directory / "prepared/candidate-export"
    exported = read(export / "evidence.json")
    require(sha(candidate / "model.onnx") == candidate_evidence["graph_sha256"] == exported["candidate_graph_sha256"], "packaged executed frontend graph")
    require(sha(candidate / "compiled/compiled.rai") == exported["candidate_rai_sha256"], "candidate native RAI lineage")
    portable = onnx.load(Path(launch["portable"]), load_external_data=False)
    require(len(portable.graph.node) == 1 and portable.graph.node[0].op_type == "EPContext", "portable frontend context graph")
    archive_name = next(attr.s.decode() for attr in portable.graph.node[0].attribute if attr.name == "ep_cache_context")
    candidate_archive = Path(launch["portable"]).parent / archive_name
    front = native_archive(root, candidate_archive, private / (directory.name + "-candidate-native"), cache)
    require(front["rai_sha256"] == exported["candidate_rai_sha256"], "portable archive actual RAI")
    front_info = read(front["directory"] / "flexml_info.json")
    require(front_info["num_subgraphs"] == len(front_info["subgraphs"]) == 1, "portable frontend subgraph count")
    front_name = front_info["subgraphs"][0]["name"]
    front_files = file_hashes(front["directory"] / front_name)
    front_meta = front["package"]["metaDef"][0]
    require(front_meta["vaimlParam"]["inputNames"] == ["mel"] and front_meta["vaimlParam"]["outputNames"] == ["positioned"], "frontend native IO names")
    require(front_meta["vaimlParam"]["inputShapes"] == [{"shapes": ["1", "128", "100"]}] and front_meta["vaimlParam"]["outputShapes"] == [{"shapes": ["13", "1024"]}], "frontend native IO shapes")
    shapes, body_files = [], 0
    for frames in (400, 500, 700, 800):
        model_dir = directory / "prepared/models" / str(frames)
        evidence = read(model_dir / "evidence.json")
        baseline = Path(evidence["source"])
        baseline_evidence = read(baseline / "evidence.json")
        require(sha(baseline / "encoder.onnx") == evidence["source_model_sha256"] == baseline_evidence["model_sha256"], "baseline context graph provenance")
        require(sha(baseline / "encoder_contexts.bin") == evidence["source_context_sha256"] == baseline_evidence["context_sha256"], "baseline context archive provenance")
        require(sha(model_dir / "encoder.onnx") == evidence["model_sha256"] and sha(model_dir / "encoder_contexts.bin") == evidence["context_sha256"], "new context archive provenance")
        before = onnx.load(baseline / "encoder.onnx", load_external_data=False)
        after = onnx.load(model_dir / "encoder.onnx", load_external_data=False)
        onnx.checker.check_model(after)
        require(context_graph_without_log_paths(before) == context_graph_without_log_paths(after), "outer graph changed beyond log paths")
        shape = lambda info: [dim.dim_value for dim in info.type.tensor_type.shape.dim]
        require(shape(after.graph.input[0]) == [1, 128, frames] and shape(after.graph.output[0]) == [frames // 100 * 13, 2048], "four-shape external contract")
        ep = [node for node in after.graph.node if node.op_type == "EPContext"]
        attrs = [{attr.name: helper.get_attribute_value(attr) for attr in node.attribute} for node in ep]
        require([item["index"] for item in attrs] == list(range(frames // 100 + 25)) and sum(item["main_context"] for item in attrs) == 1, "context ordering and main context")
        old_native = native_archive(root, baseline / "encoder_contexts.bin", private / ("baseline-native-" + str(frames)), cache)
        new_native = native_archive(root, model_dir / "encoder_contexts.bin", private / (directory.name + "-native-" + str(frames)), cache)
        require(old_native["rai_sha256"] == evidence["source_rai_sha256"] == sha(baseline / "compiled/compiled.rai"), "old embedded RAI lineage")
        require(new_native["rai_sha256"] == evidence["rai_sha256"] == sha(model_dir / "compiled/compiled.rai"), "new embedded RAI lineage")
        old_meta, new_meta = old_native["package"]["metaDef"], new_native["package"]["metaDef"]
        require(len(old_meta) == len(new_meta) == len(ep), "context metadata cardinality")
        for index, (a, b, node) in enumerate(zip(old_meta, new_meta, ep)):
            require({key: a[key] for key in ("id", "inputs", "outputs")} == {key: b[key] for key in ("id", "inputs", "outputs")}, "context wire metadata changed")
            require(b["inputs"] == list(node.input) and b["outputs"] == list(node.output) and b["device"] == "VAIML", "context native wire/provider")
            if index < frames // 100:
                require(metadata_without_paths(b, True) == metadata_without_paths(front_meta, True), "new frontend descriptor differs from executed candidate")
            else:
                require(metadata_without_paths(a) == metadata_without_paths(b), "body native metadata changed")
        names = ["frontend", *[f"block{i:02d}" for i in range(24)], "projection"]
        for decoded in (old_native, new_native):
            info = read(decoded["directory"] / "flexml_info.json")
            require(info["num_subgraphs"] == 26 and {row["name"] for row in info["subgraphs"]} == set(names), "actual RAI subgraphs")
        for name in names[1:]:
            old_files = file_hashes(old_native["directory"] / name)
            new_files = file_hashes(new_native["directory"] / name)
            require(old_files == new_files, "Transformer/projection native payload changed")
            reported = evidence["kept_body_native_file_hashes"][name]
            require({key:value for key,value in old_files.items() if key!="partition-info.json"} == {key:value for key,value in reported.items() if key!="partition-info.json"}, "reported protected body payload hashes")
            require(read(old_native["directory"]/name/"partition-info.json") == read(baseline/"compiled"/name/"partition-info.json"), "protected body partition metadata changed")
            body_files += len(old_files)
        fresh_files = file_hashes(new_native["directory"] / "frontend")
        require({key: value for key, value in fresh_files.items() if key != "partition-info.json"} == {key: value for key, value in front_files.items() if key != "partition-info.json"}, "actual new frontend payload differs")
        old_partition = read(front["directory"] / front_name / "partition-info.json")
        new_partition = read(new_native["directory"] / "frontend/partition-info.json")
        require(new_partition.pop("modelname") == "frontend", "renamed frontend partition")
        old_partition.pop("modelname")
        require(old_partition == new_partition, "frontend partition changed beyond modelname")
        shapes.append({"frames": frames, "input_shape": [1, 128, frames], "output_shape": [frames // 100 * 13, 2048],
                       "npu_context_nodes": frames // 100 + 25, "body_components_byte_unchanged": 25,
                       "outer_graph_unchanged_except_log_paths": True, "actual_rai_decoded": True})
    return {"source_run": str(directory.relative_to(root)), "shapes": shapes,
            "protected_native_body_files_verified": body_files, "executed_candidate_frontend_native_payload_verified": True,
            "native_decode_only_no_model_inference": True}


def optcall_group(root, directory, group, plan, private):
    """Reassociate both ends, saved actual joins, XRT snapshots and ORT ordinals."""
    import numpy as np
    folder = directory / "private" / group
    report = read(folder / "events.json")
    manifest = plan["groups"][group]
    functional = group == "functional"
    backend = "candidate" if functional or group.endswith("candidate") else "baseline"
    require(report["status"] == "completed" and report["backend"] == backend and report["profile_enabled"] == functional, "optcall group state/profile")
    require(len(report["requests"]) == (36 if functional else 28), "optcall request budget")
    require([row["request_id"] for row in report["requests"]] == [row["request_id"] for row in manifest["requests"]], "optcall parent registered sequence")
    require([call["call_id"] for call in report["calls"]] == [call["call_id"] for call in manifest["calls"]], "optcall registered calls")
    windows = {window["key"]: window for case in plan["cases"] for window in case["windows"]}
    parent = {row["request_id"]: row for row in report["requests"]}
    require(len(parent) == len(manifest["requests"]), "optcall duplicate request")
    worker, profile_rows = {}, {}
    pids = {metadata["pid"] for metadata in report["ready"].values()}
    require(len(pids) == 4 and set(report["ready"]) == {"400", "500", "700", "800"}, "four isolated shape workers")
    for frames, bundle in report["workers"].items():
        saved = read(folder / frames / "events.json")
        require(saved == bundle, "worker on-disk and returned evidence")
        metadata = saved["metadata"]
        expected = [row for row in manifest["requests"] if str(row["frames"]) == frames]
        require(metadata["pid"] == report["ready"][frames]["pid"] and metadata["frames"] == int(frames), "worker PID/shape")
        require(metadata["profile_enabled"] == functional and metadata["backend"] == backend, "worker backend/profile")
        require(metadata["registered_request_ids"] == [row["request_id"] for row in expected], "worker registered request IDs")
        require([row["request_id"] for row in saved["events"]] == metadata["registered_request_ids"], "worker completed request sequence")
        for index, (row, schedule) in enumerate(zip(saved["events"], expected)):
            for key in schedule:
                require(row[key] == schedule[key] == parent[row["request_id"]][key], "request association field")
            require(row["worker_seq"] == row["ort_run_ordinal"] == index and row["pid"] == metadata["pid"], "worker sequence/ORT ordinal")
            require(row["response_shape"] == windows[row["window_key"]]["shape"], "worker output shape")
            worker[row["request_id"]] = row
        if functional:
            events = read(Path(saved["profile"]))
            runs = sorted([event for event in events if event.get("name") == "model_run"], key=lambda event: event["ts"])
            require(len(runs) == len(saved["events"]), "functional ORT run association")
            nodes = [event for event in events if event.get("args", {}).get("provider")]
            assigned = 0
            for row in saved["events"]:
                run = runs[row["ort_run_ordinal"]]
                start, stop = run["ts"], run["ts"] + run["dur"]
                kernels = [node for node in nodes if start <= node["ts"] <= node["ts"] + node["dur"] <= stop]
                counts = Counter(node["args"]["provider"] for node in kernels)
                require(counts == {"VitisAIExecutionProvider": int(frames)//100 + 25, "CPUExecutionProvider": 2}, "functional provider per-run counts")
                stages, indexes = {}, []
                for node in kernels:
                    if node["args"]["provider"] == "CPUExecutionProvider":
                        require(node["args"]["op_name"] in ("Split", "Concat"), "model arithmetic CPU fallback")
                        stage = "cpu_" + node["args"]["op_name"].lower()
                    else:
                        match = re.fullmatch(r"VitisAIExecutionProvider_vitis_ai_ep_\d+_(\d+)_kernel_time", node["name"])
                        require(match is not None, "functional context event index")
                        index = int(match[1]); indexes.append(index)
                        stage = "frontend" if index < int(frames)//100 else "transformer" if index < int(frames)//100 + 24 else "projection"
                        output_shape = [13, 1024] if stage == "frontend" else [int(frames)//100*13, 1024 if stage == "transformer" else 2048]
                        require(node["args"]["output_type_shape"] == [{"float": output_shape}], "functional context output contract")
                    stages.setdefault(stage, []).append((node["ts"], node["ts"] + node["dur"]))
                require(sorted(indexes) == list(range(int(frames)//100 + 25)), "functional model contexts complete")
                spans = [(node["ts"], node["ts"] + node["dur"]) for node in kernels]
                union = interval_union(spans); assigned += len(kernels)
                profile_rows[row["request_id"]] = {"model_run_ms": run["dur"]/1000,
                    "provider_union_ms": union/1000, "provider_overlap_ms": (sum(b-a for a,b in spans)-union)/1000,
                    "outside_provider_union_ms": (run["dur"]-union)/1000,
                    **{name+"_ms": interval_union(parts)/1000 for name,parts in stages.items()}}
            require(assigned == len(nodes), "unassociated functional kernel")
        else:
            require(saved["profile"] is None and metadata["profiling_start_time_ns"] is None, "formal profiling enabled")
    require(set(worker) == set(parent), "missing worker request")
    for check in report["clock_checks"]:
        require(check["parent"]["start_ns"] <= check["worker_perf_ns"] <= check["parent"]["end_ns"], "same-machine monotonic clock handshake")
    exits = read(folder / "worker-exits.json")
    require(exits["all_zero"] and exits["group_reached_finish"] and len(exits["workers"]) == 4, "worker exit state")
    require(all(value["returncode"] == 0 and value["pid"] == report["ready"][frames]["pid"] for frames,value in exits["workers"].items()), "worker exit PID/code")
    calls, seen = [], set()
    for call, planned in zip(report["calls"], manifest["calls"]):
        require(call["requests"] == planned["requests"] and call["call_id"] not in seen, "call request wiring/unique ID")
        seen.add(call["call_id"])
        total = duration(call["total"])
        spans = call["prepare"] + call["backend"] + [call["join"]]
        for span in spans:
            duration(span)
            require(call["total"]["start_ns"] <= span["start_ns"] <= span["end_ns"] <= call["total"]["end_ns"], "call child interval outside boundary")
        covered = interval_union([(span["start_ns"],span["end_ns"]) for span in spans])
        require(sum(duration(span) for span in spans) == covered <= total, "outer call intervals overlap or do not close")
        path = folder / call["output_file"]
        require(sha(path) == call["output_sha256"], "saved actual joined output SHA")
        flat = np.fromfile(path,"<f4");require(np.isfinite(flat).all(),"saved actual joined output finite")
        offset = 0
        for index,rid in enumerate(call["requests"]):
            row, child = parent[rid], worker[rid];window = windows[row["window_key"]]
            shape = window["shape"];elements = math.prod(shape)
            actual = flat[offset:offset+elements].reshape(shape);offset += elements
            require(row["parent_backend"] == call["backend"][index] and row["parent_prepare"] == call["prepare"][index], "call/parent interval association")
            body = child["session_run"];boundary = row["parent_backend"]
            require(boundary["start_ns"] <= body["start_ns"] <= body["end_ns"] <= boundary["end_ns"], "worker session outside backend")
            frozen = Path(row["output_file"])
            require(sha(frozen) == row["output_sha256"] and actual.tobytes() == frozen.read_bytes(), "actual window output/frozen output equality")
            expected = Path(window["references"]["baseline"]["path"]) if backend == "baseline" else directory / "private/functional" / (window["key"]+".candidate.f32")
            require(actual.tobytes() == expected.read_bytes(), "backend output repeat/reference stability")
            cpu = array(window["references"]["cpu"]["path"],shape,window["references"]["cpu"]["sha256"])
            metric = distance(actual,cpu)
            require(metric["missing_nonzero_rows"] == metric["missing_nonzero_columns"] == 0,"missing nonzero rows/columns")
        require(offset == flat.size,"joined output token order/size")
        item = {"case_id":call["case_id"],"phase":call["phase"],"repeat":call["repeat"],"total_ms":total/1e6,
                "backend":backend,"backend_ms":sum(duration(span) for span in call["backend"])/1e6,
                "prepare_ms":sum(duration(span) for span in call["prepare"])/1e6,"join_ms":duration(call["join"])/1e6,
                "orchestration_residual_ms":(total-covered)/1e6}
        if not functional:
            item["round"] = 1 if group.startswith("r1-") else 2
        if functional and call["phase"] == "real":
            rows = [profile_rows[rid] for rid in call["requests"]]
            item["profile_ms"] = {name:sum(row[name] for row in rows) for name in rows[0]}
        calls.append(item)
    snapshots = report["counters"]
    require(len({snap["label"] for snap in snapshots}) == len(snapshots), "unique counter snapshot labels")
    initial,final=snapshots[0],snapshots[-1]
    for snap in snapshots:
        completed = manifest["requests"][:snap["completed_requests"]]
        for frames,item in snap["workers"].items():
            counter_record(folder/frames,item,report["ready"][frames]["pid"])
            expected=sum(row["frames"]//100+25 for row in completed if str(row["frames"])==frames)
            require(item["completed"]-initial["workers"][frames]["completed"]==expected,"XRT per-shape/request-prefix count")
    completed=sum(final["workers"][frames]["completed"]-initial["workers"][frames]["completed"] for frames in final["workers"])
    require(completed == (1123 if functional else 875),"optcall group XRT budget")
    require("No hardware contexts running" in (folder/"contexts-after-close.txt").read_text(),"NPU contexts remained after group")
    resources=resource_evidence(folder/"resources.json")
    durable(private/(directory.name+"-"+group+".json"),{"calls":calls,"resources":resources,"xrt_completed":completed})
    return {"group":group,"calls":calls,"xrt_completed":completed,"window_forwards":len(manifest["requests"]),"resources":resources}


def optcall_saved_evidence(root,directory,private,selected):
    import numpy as np
    plan=read(directory/"private/plan.json");marker=read(directory/"stages/prepare.json")
    require(marker["status"]=="completed" and marker["plan_sha256"]==sha(directory/"private/plan.json"),"prepared plan marker")
    require(plan["source_windows_sha256"]==sha(root/REAL/"private/windows.json"),"optcall original windows manifest")
    cases=plan["cases"];real=[case for case in cases if case["cohort"]=="real"]
    synthetic=[case for case in cases if case["cohort"]=="synthetic"]
    require(len(real)==6 and len(synthetic)==8,"optcall frozen recording/synthetic coverage")
    for case in cases:
        for window in case["windows"]:
            array(window["mel"],[1,128,window["frames"]],window["mel_sha256"])
            for reference in window["references"].values():
                array(reference["path"],window["shape"],reference["sha256"])
    functional=optcall_group(root,directory,"functional",plan,private)
    recording_rows=[]
    for case in real:
        values={reference:np.concatenate([array(window["references"][reference]["path"],window["shape"],window["references"][reference]["sha256"]) for window in case["windows"]]) for reference in ("cpu","gpu","baseline")}
        candidate=np.concatenate([array(directory/"private/functional"/(window["key"]+".candidate.f32"),window["shape"]) for window in case["windows"]])
        row={"case_id":case["id"],"baseline":{ref:distance(values["baseline"],values[ref]) for ref in ("cpu","gpu")},
             "candidate":{ref:distance(candidate,values[ref]) for ref in ("cpu","gpu")},"candidate_vs_baseline":distance(candidate,values["baseline"])}
        recording_rows.append(row)
    synthetic_rows=[];gate={"max_abs":.02,"mean_abs":.002,"relative_l2":.05}
    for case in synthetic:
        window=case["windows"][0];shape=window["shape"]
        cpu=array(window["references"]["cpu"]["path"],shape,window["references"]["cpu"]["sha256"])
        baseline=array(window["references"]["baseline"]["path"],shape,window["references"]["baseline"]["sha256"])
        candidate=array(directory/"private/functional"/(window["key"]+".candidate.f32"),shape)
        metrics={"baseline_vs_cpu":distance(baseline,cpu),"candidate_vs_cpu":distance(candidate,cpu),"candidate_vs_baseline":distance(candidate,baseline)}
        synthetic_rows.append({"synthetic_case":case["id"],"frames":window["frames"],**metrics,
            "historical_gate_values":gate,"original_gate_shape_applies":window["frames"]==800,
            "baseline_all_metrics_within_historical_values":all(metrics["baseline_vs_cpu"][key]<=limit for key,limit in gate.items()),
            "candidate_all_metrics_within_historical_values":all(metrics["candidate_vs_cpu"][key]<=limit for key,limit in gate.items()),
            "scope":"Original gate applies to 800-frame synthetic input; other shapes are diagnostic comparisons to the same unchanged values, not newly validated tolerances."})
    numerical=numerical_summary(recording_rows)
    real_profile=[row["profile_ms"] for row in functional["calls"] if row["phase"]=="real"]
    require(len(real_profile)==6,"six recording functional profile aggregates")
    result={"source_run":str(directory.relative_to(root)),"recording_numerical":numerical,"synthetic_cases":synthetic_rows,
            "candidate_vs_old_npu_recording_aggregate":{name:distribution([row["candidate_vs_baseline"][name] for row in recording_rows]) for name in ("max_abs","mean_abs","relative_l2","cosine","norm_ratio")},
            "functional_real_profile_recording_ms":{name:distribution([row[name] for row in real_profile]) for name in real_profile[0]},
            "functional_window_forwards":36,"functional_xrt_completed":1123,"formal_measurement_performed":selected}
    if selected:
        formal=[];groups=[]
        for group in ("r1-baseline","r1-candidate","r2-candidate","r2-baseline"):
            verified=optcall_group(root,directory,group,plan,private);groups.append(verified)
            formal.extend(row for row in verified["calls"] if row["phase"]=="formal")
        latency,paired=latency_summary(formal,[case["id"] for case in real])
        result.update(complete_call_latency=latency,formal_including_first_warmup_window_forwards=112,
                      formal_including_first_warmup_xrt_completed=sum(group["xrt_completed"] for group in groups))
        durable(private/(directory.name+"-latency-recording-pairs.json"),{"rows":paired})
    else:
        require(not any((directory/"private"/group).exists() for group in ("r1-baseline","r1-candidate","r2-candidate","r2-baseline")),"unselected candidate unexpectedly measured")
    durable(private/(directory.name+"-numerical-recording-pairs.json"),{"rows":recording_rows})
    return result
