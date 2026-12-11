"""Test equivalent ONNX lowerings of Y=X W^T+b on the HX370, in isolation."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid

from project_config import ROOT, load_config, asset
from run_encoder_real_profile import available, durable, LOCK, model_processes, sha
from run_encoder_c1 import guarded

ARCHIVE = ROOT / 'results/encoder-npu'
BASE = ROOT / 'results/wide-gemm'
SOURCE = {
    'identity': 'run-20261204T090346Z-484db2fb/portable-identity-1024',
    'conv-out': 'run-20261204T085128Z-db563df5/conv-out-original',
    'block': 'run-20261204T054227Z-250b026f/block0-scalar0',
    'q': 'run-20261204T084617Z-98a53bcd/q-gemm',
}
GIB = 1024**3

def read(path):
    return json.loads(path.read_text())

def context(directory, name):
    data = subprocess.check_output(['xrt-smi', 'examine', '--batch', '--device',
        '0000:66:00.1', '--report', 'aie-partitions'], text=True, timeout=15)
    (directory / (name + '.txt')).write_text(data)
    return data

def make_model(model, variant, share_weights=False):
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh
    if variant == 'original':
        return model
    tile = 512 if variant.startswith('tile1024x512') else int(variant.removeprefix('split'))
    input_tile = 1024 if variant.startswith('tile1024x512') else None
    revised = copy.deepcopy(model)
    graph = revised.graph
    tensors = {t.name: t for t in graph.initializer}
    shapes = {}
    if '-heads' in variant:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        for value in [*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output]:
            shapes[value.name] = [d.dim_value for d in value.type.tensor_type.shape.dim]
        shapes.update({value.name: list(value.dims) for value in model.graph.initializer})
    nodes = []
    removed = set()
    added = set()
    for node in graph.node:
        if node.op_type == 'MatMul' and '-heads' in variant:
            left, right = [shapes[name] for name in node.input]
            if len(left) != 3 or len(right) != 3 or left[0] != right[0]:
                raise ValueError('Expected matching rank-three attention matrices')
            output, = node.output
            if variant.endswith('heads3d'):
                operands=[]
                for side,name in enumerate(node.input):
                    pieces=[f'{output}_operand{side}_head{i}' for i in range(left[0])]
                    nodes.append(h.make_node('Split',[name],pieces,name=output+f'_split{side}',axis=0))
                    operands.append(pieces)
                heads=[]
                for head in range(left[0]):
                    part=output+f'_head3d_{head}'
                    nodes.append(h.make_node('MatMul',[operands[0][head],operands[1][head]],[part],name=part))
                    heads.append(part)
                nodes.append(h.make_node('Concat',heads,[output],name=output+'_heads_join',axis=0))
                continue
            heads = []
            for head in range(left[0]):
                operands = []
                for side, (name, shape) in enumerate(zip(node.input, [left, right])):
                    prefix = f'{output}_head{head}_in{side}'
                    inputs = [name]
                    for label, array in [('start', [head]), ('end', [head+1]), ('axis', [0])]:
                        key = prefix + '_' + label
                        graph.initializer.append(nh.from_array(np.array(array, np.int64), key))
                        inputs.append(key)
                    sliced = prefix + '_slice'
                    nodes.append(h.make_node('Slice', inputs, [sliced], name=sliced))
                    shape_key = prefix + '_shape'
                    graph.initializer.append(nh.from_array(np.array(shape[1:], np.int64), shape_key))
                    nodes.append(h.make_node('Reshape', [sliced, shape_key], [prefix], name=prefix))
                    operands.append(prefix)
                product = f'{output}_head{head}_product'
                nodes.append(h.make_node('MatMul', operands, [product], name=product))
                restored = f'{output}_head{head}'
                key = restored + '_shape'
                graph.initializer.append(nh.from_array(np.array([1,left[1],right[2]], np.int64), key))
                nodes.append(h.make_node('Reshape', [product, key], [restored], name=restored))
                heads.append(restored)
            nodes.append(h.make_node('Concat', heads, [output], name=output+'_heads_join', axis=0))
            continue
        if node.op_type != 'Gemm':
            nodes.append(node)
            continue
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        if attrs != {'transB': 1} or len(node.input) not in (2, 3):
            raise ValueError(f'Unsupported Gemm in {node.name}: {attrs}')
        x, weight, *bias = node.input
        w = nh.to_array(tensors[weight])
        if w.ndim != 2:
            raise ValueError('Expected rank-two Gemm weights')
        if w.shape[0] <= tile and (input_tile is None or w.shape[1] <= input_tile):
            nodes.append(node)
            continue
        y, = node.output
        parts = []
        chunks = []
        step = input_tile or w.shape[1]
        for start in range(0, w.shape[1], step):
            stop = min(start + step, w.shape[1])
            if start == 0 and stop == w.shape[1]:
                chunks.append((x, start, stop))
                continue
            chunk = f'{y}_input{start}'
            slice_inputs = [x]
            for label, value in [('start', start), ('stop', stop), ('axis', 1)]:
                key = f'{chunk}_{label}'
                graph.initializer.append(nh.from_array(np.array([value], np.int64), key))
                slice_inputs.append(key)
            nodes.append(h.make_node('Slice', slice_inputs, [chunk], name=chunk))
            chunks.append((chunk, start, stop))
        for i in range(0, w.shape[0], tile):
            part = f'{y}_part{i}'
            products = []
            for chunk, start, stop in chunks:
                product = f'{part}_k{start}'
                key = weight+f'_n{i}_k{start}' if share_weights else product+'_weight'
                if key not in added:
                    graph.initializer.append(nh.from_array(np.ascontiguousarray(w[i:i+tile,start:stop]), key))
                    added.add(key)
                inputs = [chunk, key]
                # Include the bias in the first partial product only.
                if bias and start == 0:
                    bias_array = nh.to_array(tensors[bias[0]])
                    if bias_array.shape != (w.shape[0],):
                        raise ValueError('Unsupported bias broadcast')
                    key = bias[0]+f'_n{i}' if share_weights else part+'_bias'
                    if key not in added:
                        graph.initializer.append(nh.from_array(np.ascontiguousarray(bias_array[i:i+tile]), key))
                        added.add(key)
                    inputs.append(key)
                nodes.append(h.make_node('Gemm', inputs, [product], name=product, transB=1))
                products.append(product)
            total = products[0]
            for j, product in enumerate(products[1:], start=1):
                combined = f'{part}_sum{j}'
                nodes.append(h.make_node('Add', [total, product], [combined], name=combined))
                total = combined
            parts.append(total)
        removed.update([weight, *bias])
        nodes.append(h.make_node('Concat', parts, [y], name=y+'_join', axis=1))
    del graph.node[:]
    graph.node.extend(nodes)
    still_used = {arg for n in graph.node for arg in n.input}
    keep = [v for v in graph.initializer if v.name not in removed - still_used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    return revised

def load_source(source, directory):
    import numpy as np
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as T
    if source == 'stage':
        path = Path(os.environ['THESIS_STAGE_MODEL'])
        contract = read(path.parent/'diagnostic.json')
        assert sha(path)==contract['model_sha256']
        return onnx.load(path),contract
    if source.startswith('front'):
        sys.path.insert(0,str(ROOT/'npu'))
        from asr_encoder.frontend_probe import load_frontend
        return load_frontend(source,directory)
    if source == 'attention-control':
        input_shape, output_shape = [16,104,64], [16,104,104]
        weights = np.concatenate([np.eye(64), np.eye(64)[:,:40]], axis=1).astype(np.float32)
        weights = np.tile(weights[None], (16,1,1))
        graph = h.make_graph([h.make_node('MatMul', ['x','w'], ['y'])], source,
            [h.make_tensor_value_info('x', T.FLOAT, input_shape)],
            [h.make_tensor_value_info('y', T.FLOAT, output_shape)], [nh.from_array(weights, 'w')])
        model = h.make_model(graph, opset_imports=[h.make_opsetid('',17)])
        model.ir_version = 9
        path = directory / 'control-source.onnx'
        onnx.save_model(model, path)
        head, row, col = np.indices(input_shape, dtype=np.int32)
        pattern = (((head*23 + row*17 + col*7) % 127)-63).astype(np.float32) / 64
        cases = []
        for name, x in [('zero',np.zeros_like(pattern)), ('pattern',pattern)]:
            expected = np.concatenate([x, x[...,:40]], axis=-1)
            case = {'name':name}
            for key, array in [('input',x), ('expected',expected)]:
                path = directory / f'{name}.{key}.f32'
                array.astype('<f4').tofile(path)
                case[key], case[key+'_sha256'] = str(path), sha(path)
            cases.append(case)
        return model, {'model_sha256':sha(directory/'control-source.onnx'),
                      'input_shape':input_shape,'output_shape':output_shape,'cases':cases}
    if source == 'sum-control':
        rows, k, n = 128, 4096, 1024
        w = np.tile(np.eye(n, dtype=np.float32), (1, 4))
        node = h.make_node('Gemm', ['x', 'w', 'b'], ['y'], transB=1)
        graph = h.make_graph([node], source,
            [h.make_tensor_value_info('x', T.FLOAT, [rows, k])],
            [h.make_tensor_value_info('y', T.FLOAT, [rows, n])],
            [nh.from_array(w, 'w'), nh.from_array(np.zeros(n, np.float32), 'b')])
        model = h.make_model(graph, opset_imports=[h.make_opsetid('', 17)])
        model.ir_version = 9
        path = directory / 'control-source.onnx'
        onnx.save_model(model, path)
        row = np.arange(rows, dtype=np.int32)[:, None]
        col = np.arange(k, dtype=np.int32)[None, :]
        pattern = (((row * 17 + col * 7) % 127) - 63).astype(np.float32) / 64
        cases = []
        for name, x in [('zero', np.zeros_like(pattern)), ('pattern', pattern)]:
            expected = sum(np.hsplit(x, 4))
            case = {'name': name}
            for key, array in [('input', x), ('expected', expected)]:
                path = directory / f'{name}.{key}.f32'
                array.astype('<f4').tofile(path)
                case[key], case[key + '_sha256'] = str(path), sha(path)
            cases.append(case)
        return model, {'model_sha256': sha(directory / 'control-source.onnx'),
            'input_shape': [rows, k], 'output_shape': [rows, n], 'cases': cases}
    base = ARCHIVE / SOURCE.get(source, SOURCE['block'])
    contract = read(base/'diagnostic.json')
    old = base/'model.onnx'
    assert sha(old) == contract['model_sha256']
    model = onnx.load(old)
    if source not in ('ffn-up','ffn-down'):
        return model,contract
    timeline = ARCHIVE/'run-20261204T084617Z-98a53bcd'
    name, k, n = ('v48',1024,4096) if source == 'ffn-up' else ('v54',4096,1024)
    node, = [item for item in model.graph.node if name in item.output]
    inputs = [h.make_tensor_value_info(node.input[0],T.FLOAT,[104,k])]
    outputs = [h.make_tensor_value_info(name,T.FLOAT,[104,n])]
    graph = h.make_graph([node],source,inputs,outputs,[v for v in model.graph.initializer if v.name in node.input])
    part = h.make_model(graph,opset_imports=list(model.opset_import))
    part.ir_version = model.ir_version
    cases = []
    for label in ('zero','random'):
        case = {'name':label}
        for key, tap in [('input',node.input[0]),('expected',name)]:
            file = timeline/f'{label}.{tap}.cpu.f32'
            case[key],case[key+'_sha256'] = str(file),sha(file)
        cases.append(case)
    return part,dict(contract, cases=cases, input_shape=[104,k], output_shape=[104,n])

def compute(directory, source, variant, storage='auto'):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper as nh
    sys.path.insert(0,str(ROOT/'npu'))
    from check_asr_encoder_npu import metric, assignment_counts
    from asr_encoder.boundary_probes import bf16_rne
    if source == 'audit':
        from audit_wide_gemm import audit
        return audit(directory)
    original, contract = load_source(source, directory)
    taps = ('v28','v29','v31','v32','v34','v35','v37','v39','v41','v42',
            'v44','v45','v46','v47','v48','v53','v54')
    if variant.endswith('-taps'):
        assert source == 'block'
        inferred = onnx.shape_inference.infer_shapes(original, strict_mode=True)
        infos = {v.name: v for v in inferred.graph.value_info}
        original.graph.output.extend([infos[name] for name in taps])
    prepared = original
    if source.endswith('-ctile'):
        from asr_encoder.frontend_probe import tile_convolutions
        prepared = tile_convolutions(original,share_weights='unrolled' in source)
    model = make_model(prepared,variant,share_weights='unrolled' in source)
    path = directory/'model.onnx'
    onnx.save_model(model,path)
    onnx.checker.check_model(str(path),full_check=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    cpu = ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    input_name = original.graph.input[0].name
    linear = len(original.graph.node) == 1 and original.graph.node[0].op_type == 'Gemm'
    if linear:
        node, = original.graph.node
        params = {p.name:nh.to_array(p) for p in original.graph.initializer}
        w = params[node.input[1]]
        b = params[node.input[2]] if len(node.input)==3 else np.zeros(w.shape[0],np.float32)
    xs = {}
    for case in contract['cases']:
        for key in ('input','expected'):
            assert sha(Path(case[key])) == case[key+'_sha256']
        xs[case['name']] = (np.fromfile(case['input'],'<f4').reshape(contract['input_shape']),
            np.fromfile(case['expected'],'<f4').reshape(contract['output_shape']))
    rng = np.random.default_rng(72115)
    x = rng.integers(-63,64,size=contract['input_shape']).astype('float32') / 64
    if linear:
        extra_reference = x if source=='identity' else x @ w.T + b
    elif source == 'attention-control':
        extra_reference = np.concatenate([x, x[...,:40]], axis=-1)
    else:
        ref_session = ort.InferenceSession(original.SerializeToString(),opts,providers=['CPUExecutionProvider'])
        extra_reference = ref_session.run(None,{input_name:x})[0]
        del ref_session
    xs['independent'] = (x,extra_reference)
    report = {'source':source,'variant':variant,'status':'cpu_reference','source_sha256':contract['model_sha256'],
        'graph_sha256':sha(path),'ort_version':ort.__version__, 'contract': contract, 'cases':{}}
    def save():
        durable(directory/'evidence.json',report)
    save()
    for name,(x,ref) in xs.items():
        x.astype('<f4').tofile(directory / (name + '.input.f32'))
        ref.astype('<f4').tofile(directory / (name + '.expected.f32'))
        actual = cpu.run(None,{input_name:x})[0]
        m = metric(actual,ref)
        report['cases'][name] = {'cpu_vs_reference':m}
        assert m['max_abs'] <= 1e-4 and m['relative_l2']<=1e-4
    del cpu
    tap_reference = {}
    if variant.endswith('-taps'):
        tap_cpu = ort.InferenceSession(original.SerializeToString(), opts, providers=['CPUExecutionProvider'])
        for name, (x, _) in xs.items():
            tap_reference[name] = tap_cpu.run(None, {input_name:x})[1:]
        del tap_cpu
    save()
    assert 'No hardware contexts running' in context(directory,'contexts-before')
    config = {'passes':[{'name':'init','plugin':'vaip-pass_init'},
        {'name':'vaiml_partition','plugin':'vaip-pass_vaiml_partition',
         'vaiml_config':{'optimize_level':1,'preferred_data_storage':storage}}],
        'target':'VAIML','targets':[{'name':'VAIML','pass':['init','vaiml_partition']}]}
    durable(directory/'ep-config.json',config)
    opts.enable_profiling=True
    opts.profile_file_prefix=str(directory/'profile')
    os.environ['XLNX_ONNX_EP_REPORT_FILE']='operator_assignment.json'
    report['status']='compiling'
    save()
    class StrictSession(ort.InferenceSession):
        def set_providers(self, providers=None, provider_options=None):
            if not providers or 'VitisAIExecutionProvider' not in providers:
                raise RuntimeError('Refusing CPU-only provider retry')
            return super().set_providers(providers,provider_options)
    session = StrictSession(str(path),sess_options=opts,providers=['VitisAIExecutionProvider','CPUExecutionProvider'],
        provider_options=[{'config_file':str(directory/'ep-config.json'),'cache_dir':str(directory),
                           'cache_key':'compiled','enable_cache_file_io_in_mem':'0'},{}])
    session.disable_fallback()
    assignments=list(directory.rglob('operator_assignment.json'))
    report['assignment']=assignment_counts(assignments)
    assert report['assignment'].get('VAIML',0)>0
    report['status']='executing'
    save()
    for name,(x,ref) in xs.items():
        item = report['cases'][name]
        if linear:
            bf = bf16_rne(bf16_rne(x) @ bf16_rne(w).T + bf16_rne(b))
            item['cpu_bf16_vs_fp32']=metric(bf,ref)
        for i in range(3):
            outputs = session.run(None,{input_name:x})
            actual = outputs[0]
            assert actual.shape==ref.shape and np.isfinite(actual).all()
            if i==0:
                first=actual.copy()
                actual.astype('<f4').tofile(directory/(name+'.output.f32'))
                item.update(vs_fp32=metric(actual,ref),vs_cpu_bf16=metric(actual,bf) if linear else None,
                    half_relative_l2=[metric(a,r)['relative_l2'] for a,r in
                        zip(np.array_split(actual,2,axis=-1),np.array_split(ref,2,axis=-1))],
                    unexpectedly_zero=int(np.count_nonzero((actual==0)&(ref!=0))),
                    exact=bool(np.array_equal(actual,ref)))
                item['output_sha256'] = sha(directory / (name + '.output.f32'))
                reduction_axes = tuple(range(actual.ndim - 1))
                item['all_zero_columns'] = int(np.all(actual == 0, axis=reduction_axes).sum())
                item['input_sha256'] = sha(directory / (name + '.input.f32'))
                item['expected_sha256'] = sha(directory / (name + '.expected.f32'))
                if tap_reference:
                    item['taps'] = {}
                    for tap, value, expected in zip(taps, outputs[1:], tap_reference[name]):
                        value.astype('<f4').tofile(directory / (name + '.' + tap + '.output.f32'))
                        expected.astype('<f4').tofile(directory / (name + '.' + tap + '.expected.f32'))
                        item['taps'][tap] = metric(value, expected)
                save()
            else:
                assert np.array_equal(actual,first)
        item['stable_runs']=3
    profile=read(Path(session.end_profiling()))
    report['kernel_providers']=sorted({e['args']['provider'] for e in profile if e.get('args',{}).get('provider')})
    trace=context(directory,'contexts-after')
    pidrow=re.search(r'\|\s*'+str(os.getpid())+r'\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)
    assert pidrow, 'Missing XRT context counters for own PID'
    report['xrt_submitted'],report['xrt_completed']=map(int,pidrow.groups())
    assert report['xrt_submitted']==report['xrt_completed'] and report['xrt_completed']>=len(xs)*3
    report['all_npu']=report['kernel_providers']==['VitisAIExecutionProvider'] and report['assignment'].get('CPU',0)==0
    report['status']='measured'
    save()

def supervise(directory, source, variant, storage='auto'):
    before = model_processes()
    assert not before and available()>=10*GIB
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
    resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    # Use the existing tmux/RSS supervisor. The child gets a dedicated ORT worker.
    os.environ.update(THESIS_C1_SUPERVISED='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    policy={'memory_enforcement':'6 GiB address space per process, 4 GiB sampled tree RSS',
            'host_reserve_gib':4,'rss_stop_gib':4,'child_timeout_s':540}
    result = {'status':'running'}
    durable(directory/'result.json',result)
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            runtime=asset(load_config(),'npu_runtime_root')/'ryzen-1.9.0-venv/bin/python'
            cmd=['/bin/bash','-c','set -e; source "$1"; shift; exec "$@"','_',ROOT/'npu/activate_npu.sh',runtime,
                 '-B',Path(__file__).resolve(),'compute',source,variant,str(directory),'--storage',storage]
            resources=guarded(cmd,directory,policy)
            result.update(child_exit=resources['exit_code'],remaining=resources['remaining_processes'],
                          status='completed' if resources['exit_code']==0 else 'failed')
    except BaseException as exc:
        traceback.print_exc()
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        resource_path = directory/'resources.json'
        if resource_path.exists():
            saved_resources = read(resource_path)
            result.setdefault('child_exit', saved_resources.get('exit_code'))
            result.setdefault('remaining', saved_resources.get('remaining_processes'))
        result['production_unchanged'] = model_processes()==before
        durable(directory/'result.json',result)
    return 0 if result['status']=='completed' else 1

def main():
    global BASE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('launch','supervise','compute'))
    parser.add_argument('source',choices=(*SOURCE,'ffn-up','ffn-down','sum-control','attention-control','audit',
                                        'front100','front800','front100-ctile','front100-conv1-ctile',
                                        'front100-convs-ctile','front100-pos-ctile','front800-unrolled-ctile',
                                        'front800-ctile','front800-flat3-ctile','front800-timefold-ctile','stage'))
    parser.add_argument('variant',choices=('original','split512','split256','split128',
                                         'tile1024x512','tile1024x512-taps',
                                         'tile1024x512-heads','tile1024x512-heads-taps','tile1024x512-heads3d'))
    parser.add_argument('directory',nargs='?',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--storage',choices=('auto','vectorized','unvectorized'),default='auto')
    args=parser.parse_args()
    if args.source.startswith('front'):
        BASE = ROOT/'results/frontend-npu'
    if args.source == 'stage':
        BASE = ROOT/'results/encoder-stage'
        if args.model:
            os.environ['THESIS_STAGE_MODEL'] = str(args.model.resolve())
        assert Path(os.environ['THESIS_STAGE_MODEL']).is_file()
    os.umask(0o077)
    if args.action=='launch':
        assert not model_processes() and available()>=10*GIB
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        directory=BASE/(tag+'-'+args.source+'-'+args.variant)
        directory.mkdir(parents=True)
        shutil.copyfile(__file__,directory/'runner.py')
        if args.source.startswith('front'):
            shutil.copyfile(ROOT/'npu/asr_encoder/frontend_probe.py',directory/'frontend_builder.py')
        durable(directory/'launch.json', {'source':args.source,'variant':args.variant,
            'storage':args.storage,
            'runner_sha256':sha(directory/'runner.py'),'limits':{'logical_cpus':2,
                'address_space_gib_per_process':6,'rss_stop_gib':4,'child_timeout_s':540,'outer_timeout_s':600},
            'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'timeout','--signal=TERM','600s',
             '/usr/bin/python3','-B',str(directory/'runner.py'),'supervise',
             args.source,args.variant,str(directory),'--storage',args.storage]
        if args.source == 'stage':
            cmd += ['--model',os.environ['THESIS_STAGE_MODEL']]
        shell='cd '+shlex.quote(str(directory))+' && exec '+shlex.join(cmd)+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','asr-wide-gemm','-f','/dev/null','new-session','-d','-s','probe-'+tag,shell],check=True)
        print(directory)
    elif args.action=='supervise':
        def interrupted(signum,frame):
            raise InterruptedError(signum)
        signal.signal(signal.SIGTERM,interrupted)
        return supervise(args.directory,args.source,args.variant,args.storage)
    else:
        compute(args.directory,args.source,args.variant,args.storage)

if __name__=='__main__':
    sys.exit(main())
