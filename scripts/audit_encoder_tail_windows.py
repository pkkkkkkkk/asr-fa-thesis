"""Independently audit tail-window shapes, provenance and saved NPU outputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from project_config import ROOT
from run_encoder_real_profile import durable,sha
from audit_encoder_deployment import audit_run
from audit_encoder_context import audit as audit_context

def read(path):return json.loads(Path(path).read_text())

def distances(a,b):
    import numpy as np
    a=a.astype(np.float64);b=b.astype(np.float64);d=a-b
    return {'max_abs':float(np.abs(d).max()),'mean_abs':float(np.abs(d).mean()),
            'relative_l2':float(np.linalg.norm(d)/max(np.linalg.norm(b),1e-30))}

def audit(directory,target):
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    state=read(directory/'result.json');launch=read(directory/'launch.json')
    assert state['status']=='completed_tail_windows' and state['completed_frames']==launch['frames']
    assert state['production_model_processes_unchanged']
    for name,digest in launch['source_hashes'].items():
        frozen=directory/'sources'/name
        source=frozen if frozen.exists() else {
            'scripts/run_encoder_tail_windows.py':directory/'runner.py',
            'scripts/run_encoder_context_single.py':directory/'context_runner.py'}.get(name,ROOT/name)
        assert sha(source)==digest,name
    m2=ROOT/'results/encoder-export/run-20261204T050328Z-ca71b5a4'
    export=read(m2/'export.json')
    parameter_digests={v['name']:v['fp32_bytes_sha256'] for v in export['mapping']}
    rows=[]
    for frames in launch['frames']:
        work=directory/str(frames);tokens=frames//100*13
        assert read(work/'result.json')['status']=='completed_tail_window'
        plan=read(work/'prepared.json');checks=read(work/'cpu-check.json')
        assert plan['frames']==frames and plan['tokens']==tokens
        assert sha(m2/'encoder_800.onnx')==plan['source_M2_sha256']
        assert sha(m2/'encoder_dynamic.onnx')==plan['source_dynamic_sha256']
        assert sha(work/'reference/weights.f32')==plan['weights_sha256']==export['artifacts']['weights.f32']
        assert checks['gate']==launch['cpu_gate']
        for label,source in plan['input_sources'].items():
            assert sha(Path(source['path']))==source['sha256']
            input_path=Path(plan['inputs'][label]);assert sha(input_path)==source['input_sha256']
            original=np.fromfile(source['path'],'<f4').reshape(1,128,800)
            assert original[:,:,:frames].tobytes()==input_path.read_bytes()
            dynamic=np.fromfile(work/'reference'/(label+'.m2-dynamic.f32'),'<f4').reshape(tokens,2048)
            for kind,suffix in [('fixed_vs_dynamic','.embedding.f32'),('lowered_vs_dynamic','.lowered.embedding.f32')]:
                output=np.fromfile(work/'reference'/(label+suffix),'<f4').reshape(tokens,2048)
                assert np.isfinite(output).all() and np.isfinite(dynamic).all()
                values=distances(output,dynamic)
                assert all(abs(values[k]-checks[kind][label][k])<1e-11 for k in values)
                assert all(values[k]<=v for k,v in checks['gate'].items())
        # Inspect the executed lowering, independently of the preparation's
        # own attention metadata. Every head spans the full original window.
        verified_parameters=0;checked_case_outputs=0
        stages=[]
        for i,name in enumerate([*[f'block{i:02d}' for i in range(24)],'projection']):
            original=onnx.load(work/'models'/name/'model.onnx')
            for tensor in original.graph.initializer:
                if tensor.name in parameter_digests:
                    assert hashlib.sha256(nh.to_array(tensor).tobytes()).hexdigest()==parameter_digests[tensor.name]
                    verified_parameters+=1
            lowered=onnx.load(work/'lowered'/name/'model.onnx')
            inferred=onnx.shape_inference.infer_shapes(lowered,strict_mode=True)
            values={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim]
                    for v in [*inferred.graph.input,*inferred.graph.output,*inferred.graph.value_info]}
            if i<24:
                shapes=[values[n.output[0]] for n in lowered.graph.node if n.op_type=='MatMul']
                assert shapes.count([tokens,tokens])==16 and shapes.count([tokens,64])==16
                assert len(shapes)==32,(frames,name,shapes)
            assert sha(work/name/'model.onnx')==sha(work/'lowered'/name/'model.onnx')
            stages.append(audit_run(work/name/'run'))
            evidence=read(work/name/'run/evidence.json')
            for label in evidence['cases']:
                shape=evidence['contract']['output_shape']
                actual=np.fromfile(work/name/'run'/(label+'.output.f32'),'<f4').reshape(shape)
                expected=np.fromfile(work/name/'run'/(label+'.expected.f32'),'<f4').reshape(shape)
                assert not np.any(np.all(actual==0,axis=1)&np.any(expected!=0,axis=1)),(frames,name,label,'missing rows')
                assert not np.any(np.all(actual==0,axis=0)&np.any(expected!=0,axis=0)),(frames,name,label,'missing columns')
                checked_case_outputs+=1
        assert verified_parameters==390
        for label in ('zero','random'):
            first=np.fromfile(work/'block00/run'/(label+'_chain.input.f32'),'<f4').reshape(tokens,1024)
            pieces=[np.fromfile(work/'frontend'/(label+f'_block{i}.output.f32'),'<f4').reshape(13,1024)
                    for i in range(frames//100)]
            assert np.array_equal(np.concatenate(pieces),first)
            for previous,current in zip(stages[:-1],stages[1:]):
                previous_path=ROOT/previous['directory']/(label+'_chain.output.f32')
                current_path=ROOT/current['directory']/(label+'_chain.input.f32')
                assert sha(previous_path)==sha(current_path)
        reuse=read(work/'frontend-reuse.json')
        assert reuse['new_device_calls']==0
        assert sha(work/'frontend/model.onnx')==reuse['model_sha256']
        assert sha(work/'lowered/frontend/model.onnx')==reuse['model_sha256']
        assert sha(work/'frontend/compiled/compiled.rai')==reuse['compiled_rai_sha256']
        context_target=target/str(frames);context_target.mkdir()
        audit_context(work/'single-session',context_target)
        combined=read(context_target/'audit.json')
        resources=[]
        folders=[work/'prepare',*[work/name/k for name in [*[f'block{i:02d}' for i in range(24)],'projection']
                                   for k in ('prepare','run')],work/'single-session/execute']
        for folder in folders:
            r=read(folder/'resources.json')
            assert r['exit_code']==0 and not r['remaining_processes']
            resources.append(r)
        rows.append({'frames':frames,'tokens':tokens,'input_shape':[1,128,frames],'output_shape':[tokens,2048],
            'cpu_checks':checks,'attention':'24 layers, 16 heads; each head spans the complete original window',
            'original_parameter_tensors_verified':verified_parameters,'fresh_compiled_stages':25,
            'stage_case_outputs_checked_for_missing_rows_and_columns':checked_case_outputs,
            'frontend_reused':reuse,'stage_xrt_completed':sum(s['xrt_completed'] for s in stages),
            'combined_session':combined,'stages':stages,
            'peak_sampled_tree_rss_bytes':max(r['peak_sampled_bytes'] for r in resources),
            'minimum_host_available_bytes':min(r['min_host_available_bytes'] for r in resources)})
    report={'status':'passed_saved_evidence_audit','date':'2026-12-11',
        'run':str(directory.relative_to(ROOT)),'audit_run':str(target.relative_to(ROOT)),
        'frames':launch['frames'],'windows':rows,'launch':launch,'additional_device_inference':False,
        'real_audio_tested':False,'numerical_acceptance':'pending','recognition_quality_evaluated':False,
        'full_encoder_calls':sum(r['combined_session']['full_encoder_calls'] for r in rows),
        'single_session_xrt_completed':sum(r['combined_session']['xrt_completed'] for r in rows),
        'scope':'Two M1-derived synthetic Mel inputs per window; original-window attention; no latency/speedup claim'}
    durable(target/'audit.json',report)

if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
