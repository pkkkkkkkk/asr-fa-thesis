#!/usr/bin/env python3
"""M2 worker: synthetic same-GGUF eager / ONNX CPU comparisons only."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from project_config import load_config,asset
from run_encoder_reference import effective_limits,sha,write,processes


def save_array(path,data):
    with path.open('xb') as f: f.write(data.astype('<f4').tobytes())


def compare(actual,expected,gates):
    import numpy as np
    if actual.shape!=expected.shape: raise ValueError(f'Shape mismatch {actual.shape} vs {expected.shape}')
    finite=bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    if not finite: raise ValueError('Nonfinite output/reference')
    d=actual.astype(np.float64)-expected.astype(np.float64)
    metrics={'max_abs':float(np.max(np.abs(d))),'mean_abs':float(np.mean(np.abs(d))),
             'relative_l2':float(np.linalg.norm(d)/max(np.linalg.norm(expected),1e-30))}
    metrics.update(shape=list(actual.shape),finite=finite,passed=all(metrics[k]<=v for k,v in gates.items()))
    return metrics


def synthetic(frames,seed):
    import numpy as np
    values=np.empty(128*frames,dtype='<f4')
    for i in range(len(values)):
        seed^=(seed<<13)&0xffffffff; seed^=seed>>17; seed^=(seed<<5)&0xffffffff
        values[i]=((seed>>8)-8388608)/67108864
    return values.reshape(1,128,frames)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['eager','export','ort','boundary-reference','boundary-eager','boundary-ort'])
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--config',required=True)
    args=p.parse_args()
    directory=args.run_dir.resolve()
    if not directory.is_relative_to(ROOT/'results/encoder-export'): raise ValueError('Invalid result path')
    config=load_config(args.config)
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['policy_sha256']==sha(directory/'policy.json')
    for relative,digest in manifest['sources'].items():
        assert sha(ROOT/relative)==digest, f'Source changed: {relative}'
    model=asset(config,'asr_mmproj')
    assert sha(model)==manifest['model']['sha256']
    policy=json.loads((directory/'policy.json').read_text())
    report={'status':'running','phase':args.phase,'effective_limits':effective_limits(),
            'services_before':processes(),'comparisons':[],'npu_compiled':False,'npu_executed':False}
    destination=directory/(args.phase+'.json')
    if destination.exists(): raise RuntimeError('Phase result already exists')
    started=time.monotonic()
    write(destination,report)
    try:
        import numpy as np
        from asr_encoder.model import split_windows
        reference=Path(manifest['m1_reference'])
        def array(path,shape):
            return np.fromfile(path,dtype='<f4').reshape(shape)
        def check(name,actual,expected,gate):
            metrics=compare(actual,expected,policy[gate])
            report['comparisons'].append({'name':name,'gate':gate,**metrics})
            write(destination,report)
            print(name,metrics,flush=True)
            if not metrics['passed']: raise RuntimeError(f'Frozen numerical gate failed: {name}')
        def eager_model():
            import torch
            from asr_encoder.model import load_eager
            torch.set_num_threads(2); torch.set_num_interop_threads(1)
            torch.backends.mkldnn.enabled=False
            report['torch']=torch.__version__
            return load_eager(model)
        def eager_forward(encoder,mel):
            import torch
            with torch.inference_mode(): return encoder(torch.from_numpy(mel)).numpy()
        def session(filename):
            import onnxruntime as ort
            options=ort.SessionOptions()
            options.intra_op_num_threads=2; options.inter_op_num_threads=1
            options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            options.enable_cpu_mem_arena=False
            s=ort.InferenceSession(str(directory/filename),sess_options=options,providers=['CPUExecutionProvider'])
            assert s.get_providers()==['CPUExecutionProvider']
            report['onnxruntime']=ort.__version__; report['providers']=s.get_providers()
            return s
        if args.phase=='eager':
            encoder=eager_model()
            for case in ('zero','random'):
                mel=array(reference/'native'/f'{case}.input.f32',(1,128,800))
                out=eager_forward(encoder,mel)
                save_array(directory/f'{case}.eager.f32',out)
                expected=array(reference/'native'/f'{case}.output.f32',(104,2048))
                check(case,out,expected,'vs_ggml')
        elif args.phase=='export':
            from asr_encoder.model import export_graphs
            import onnx
            report.update(export_graphs(model,directory))
            report['onnx']=onnx.__version__
            assert report['weight_tensors']==398 and all(row['exact_value_conversion'] for row in report['mapping'])
            report['artifacts']={name:sha(directory/name) for name in ('encoder_800.onnx','encoder_dynamic.onnx','weights.f32')}
        elif args.phase=='ort':
            s=session('encoder_800.onnx')
            for case in ('zero','random'):
                mel=array(reference/'native'/f'{case}.input.f32',(1,128,800))
                out=s.run(None,{'mel':mel})[0]
                save_array(directory/f'{case}.onnx.f32',out)
                check(case+'/eager',out,array(directory/f'{case}.eager.f32',(104,2048)),'onnx_vs_eager')
                check(case+'/M1',out,array(reference/'native'/f'{case}.output.f32',(104,2048)),'vs_ggml')
        elif args.phase=='boundary-reference':
            source=ROOT/'scripts/encoder_boundary_reference'
            build=directory/'boundary-build'
            for cmd in (['cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release'],
                        ['cmake','--build',str(build),'--parallel','1']):
                subprocess.run(cmd,check=True)
            requests=[]; cases=[]
            for frames in policy['boundary_lengths']:
                mel=synthetic(frames,20261204+frames)
                windows=split_windows(mel)
                assert np.array_equal(np.concatenate([w[:,:,:min(800,frames-i*800)] for i,w in enumerate(windows)],axis=2),mel)
                case={'frames':frames,'windows':[],'output_tokens':0}
                for i,window in enumerate(windows):
                    name=f'boundary-{frames}-{i}'
                    save_array(directory/(name+'.input.f32'),window)
                    n=window.shape[2]
                    requests.append({'input':str(directory/(name+'.input.f32')),'output':str(directory/(name+'.reference.f32')),'frames':n})
                    case['windows'].append({'name':name,'padded_frames':n,'effective_frames':min(800,frames-i*800),'tokens':n//100*13})
                    case['output_tokens']+=n//100*13
                cases.append(case)
            write(directory/'boundary-request.json',requests)
            binary=build/'asr-boundary-reference'
            env=os.environ.copy(); env['LD_LIBRARY_PATH']=str(ROOT/'engines/llama.cpp/build/bin')
            for name in ('MTMD_DEBUG_EMBEDDINGS','MTMD_BACKEND_DEVICE','GGML_BACKEND_PATH'): env.pop(name,None)
            with (directory/'boundary-native.log').open('w') as log:
                subprocess.run([str(binary),str(model),str(directory/'boundary-request.json')],check=True,env=env,stdout=log)
            report['cases']=cases; report['binary_sha256']=sha(binary)
            report['arrays']={p.name:sha(p) for p in directory.glob('boundary-*.f32')}
        else:
            cases=json.loads((directory/'boundary-reference.json').read_text())['cases']
            if args.phase=='boundary-eager': encoder=eager_model()
            else: s=session('encoder_dynamic.onnx')
            for case in cases:
                outputs=[]; references=[]
                for window in case['windows']:
                    name=window['name']; shape=(window['tokens'],2048)
                    mel=array(directory/(name+'.input.f32'),(1,128,window['padded_frames']))
                    if args.phase=='boundary-eager':
                        out=eager_forward(encoder,mel)
                        save_array(directory/(name+'.eager.f32'),out)
                    else:
                        out=s.run(None,{'mel':mel})[0]
                        save_array(directory/(name+'.onnx.f32'),out)
                        check(name+'/eager',out,array(directory/(name+'.eager.f32'),shape),'onnx_vs_eager')
                    ref=array(directory/(name+'.reference.f32'),shape)
                    check(name+'/native',out,ref,'vs_ggml')
                    outputs.append(out); references.append(ref)
                # Also check concatenation/order, including 801 -> 800 + padded100.
                check(f"assembled-{case['frames']}",np.concatenate(outputs),np.concatenate(references),'vs_ggml')
        report['services_after']=processes()
        assert report['services_after']==report['services_before'], 'Existing services changed'
        report['status']='passed'
    except BaseException as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_s']=time.monotonic()-started
        write(destination,report)
    print(json.dumps({'status':'passed','phase':args.phase,'result':str(destination)}),flush=True)


if __name__=='__main__': main()
