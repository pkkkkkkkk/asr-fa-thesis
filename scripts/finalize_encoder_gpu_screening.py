#!/usr/bin/env python3
"""Audit saved GPU profiling evidence and budget a single convolution candidate.

No model/backend execution. CPU layout microbenchmarks use synthetic arrays.
Failed CPU/GPU gates stay failed; only measurement integrity is accepted here.
"""
import json
from pathlib import Path
import statistics
import sys
import time
from urllib.request import urlopen
import numpy as np
from project_config import ROOT
from run_encoder_reference import sha,write,processes


def error(a,b):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    delta=a.astype(np.float64)-b.astype(np.float64)
    return {'max_abs':float(np.max(np.abs(delta))),'mean_abs':float(np.mean(np.abs(delta))),
            'relative_l2':float(np.sqrt(np.sum(delta**2))/max(float(np.sqrt(np.sum(b.astype(np.float64)**2))),1e-30))}


def timed(function):
    values=[]
    for i in range(24):
        start=time.perf_counter_ns(); result=function(); elapsed=(time.perf_counter_ns()-start)/1e6
        if i>=4: values.append(elapsed)
    return {'n':len(values),'mean_ms':statistics.mean(values),'median_ms':statistics.median(values),
            'min_ms':min(values),'max_ms':max(values)}


def finalize(measured,analysis_dir,attribute,out):
    manifest=json.loads((measured/'manifest.json').read_text())
    policy=json.loads((measured/'policy.json').read_text())
    analysis=json.loads((analysis_dir/'analysis.json').read_text())
    assert analysis['instrumentation_all_passed']
    assert sha(Path(manifest['model']['path']))==manifest['model']['sha256']
    assert manifest['services_before']==processes()
    for name,digest in manifest['inputs'].items(): assert sha(ROOT/name)==digest
    for name,digest in manifest['sources'].items():
        if '/build/' in name: assert sha(ROOT/name)==digest, 'Pinned engine library changed'
        else: assert sha(measured/'sources'/name)==digest, 'Original source snapshot changed'
    arrays=0; forwards=0; expected_arrays=0; expected_forwards=0; resources=[]
    paths=[p for directory in (measured,analysis_dir,attribute) for p in directory.glob('*-resources.json')]
    for path in sorted(paths):
        r=json.loads(path.read_text())
        assert r['status']=='finished' and r['memory_limit_gib']==4
        events=dict(line.split() for line in r['memory_events'].splitlines())
        assert all(int(events[k])==0 for k in ('max','oom','oom_kill'))
        assert r['min_host_available_kib']*1024>=4*1024**3
        if path==measured/'analysis-resources.json' and r['exit_code']!=0:
            assert r['exit_code']==1 and 'GPU vs CPU' in (measured/'analysis.log').read_text()
        else: assert r['exit_code']==0
        resources.append({'file':str(path.relative_to(ROOT)),'peak_cgroup_bytes':int(r['kernel_memory_peak']),
                          'min_host_available_kib':r['min_host_available_kib'],'exit_code':r['exit_code']})
    comparisons=[]
    for job in policy['jobs']:
        tag=job['mode']+'-'+str(job['frames']); native=json.loads((measured/tag/'native.json').read_text())
        request=json.loads((measured/(tag+'-request.json')).read_text())
        assert native['status']=='passed' and native['repeat_bitwise_stable']
        expected_arrays+=len(request['cases'])
        expected_forwards+=len(request['cases'])*(job['warmups']+job['repeats'])
        for case in native['cases']:
            forwards+=len(case['warmup_ms'])+len(case['runs'])
            assert len(case['runs'])==job['repeats'] and all(r['vs_first']['bitwise_equal'] for r in case['runs'])
            path=measured/tag/(case['name']+'.output.f32')
            values=np.fromfile(path,dtype='<f4').reshape(case['output_shape']); assert np.isfinite(values).all()
            reference=next(c['reference'] for c in request['cases'] if c['name']==case['name'])
            cpu=np.fromfile(reference,dtype='<f4').reshape(case['output_shape'])
            calculated=error(values,cpu)
            saved=next(c for c in analysis['comparisons'] if c['tag']==tag and c['input']==case['name'])
            assert all(abs(v-saved['vs_cpu'][k])<=1e-12 for k,v in calculated.items())
            assert sha(path)==saved['output_sha256']
            plain=measured/('plain-'+str(job['frames']))/(case['name']+'.output.f32')
            assert path.read_bytes()==plain.read_bytes(), 'Instrumentation changed GPU output bytes'
            for row in case['runs']:
                points=[v['since_call_start_ms'] for v in row['checkpoints']]
                assert points==sorted(points) and (not points or points[-1]<=row['wall_ms'])
            arrays+=1; comparisons.append({'tag':tag,'input':case['name'],'vs_cpu':calculated})
    attr=json.loads((attribute/'plain-no-flash-800/native.json').read_text())
    attr_request=json.loads((attribute/'no-flash-request.json').read_text())
    expected_arrays+=len(attr_request['cases'])
    expected_forwards+=len(attr_request['cases'])*(attr_request['warmups']+attr_request['repeats'])
    for case in attr['cases']:
        forwards+=len(case['warmup_ms'])+len(case['runs']); arrays+=1
        values=np.fromfile(attribute/'plain-no-flash-800'/(case['name']+'.output.f32'),dtype='<f4').reshape(case['output_shape'])
        cpu=np.fromfile(next(c['reference'] for c in attr_request['cases'] if c['name']==case['name']),dtype='<f4').reshape(case['output_shape'])
        calculated=error(values,cpu)
        saved=next(c for c in analysis['flash_attribution']['cases'] if c['input']==case['name'])
        assert all(abs(v-saved['vs_cpu'][k])<=1e-12 for k,v in calculated.items())
    assert arrays==expected_arrays and forwards==expected_forwards
    cpu_all=all(all(v<=policy['vs_native_cpu'][k] for k,v in row['vs_cpu'].items()) for row in comparisons)
    assert cpu_all==analysis['cpu_reference_all_passed']
    # Exact layout contracts, checked independently against logical indices.
    mel=np.arange(128*800,dtype=np.float32).reshape(128,800)
    packed=mel.reshape(128,8,100).transpose(1,0,2).copy()
    c=np.arange(8)[:,None,None]; f=np.arange(128)[None,:,None]; t=np.arange(100)[None,None,:]
    assert np.array_equal(packed,c*100+f*800+t)
    pieces=[np.arange(480*16*13,dtype=np.float32).reshape(480,16,13)+i*(480*16*13) for i in range(8)]
    combined=np.stack(pieces)
    assert np.array_equal(combined.reshape(-1),np.arange(8*480*16*13,dtype=np.float32))
    layout={'input_pack_800_to_8x100':timed(lambda:mel.reshape(128,8,100).transpose(1,0,2).copy()),
            'output_stack_8x399360_bytes':timed(lambda:np.stack(pieces)),
            'scope':'CPU allocation+copy microbenchmarks only; NPU conversion, execution and readback remain unmeasured'}
    coarse=analysis['segments']; transfer=analysis['transfers']
    conv={name:coarse['coarse-800:'+name]['after_conv_blocks']['mean_ms'] for name in ('zero','random')}
    stage_table={name:{key:val['mean_ms'] for key,val in coarse['coarse-800:'+name].items()} for name in ('zero','random')}
    small_conv=coarse['coarse-100:boundary100']['after_conv_blocks']['mean_ms']
    upload={name:transfer['transfer-800:'+name]['after_conv_blocks']['set']['median_ms'] for name in ('zero','random')}
    known=layout['input_pack_800_to_8x100']['median_ms']+layout['output_stack_8x399360_bytes']['median_ms']+statistics.mean(upload.values())
    screen={'status':'screening_complete_with_gpu_cpu_consistency_caveat' if not cpu_all else 'screening_complete','whole_encoder_npu_route':'closed',
        'retained_feasibility_candidates':1,'deployable_npu_candidates':0,
        'candidate':{'name':'C1: three Conv+Erf GELU frontend, one 100-frame convolution block',
            'selection':'conditional independent feasibility check only; not approved for pipeline integration',
            'source':'same SFT, no conv_out, no Transformer/FFN/projector, no model width reduction',
            'boundary_100':{'input_f32_shape':[1,1,128,100],'input_bytes':51200,'output_f32_shape':[1,480,16,13],'output_bytes':399360},
            'boundary_800':{'convolution_blocks':8,'aggregate_input_bytes':409600,'aggregate_output_bytes':3194880},
            'gpu_conv_segment_800_ms':conv,'gpu_conv_segment_100_ms':small_conv,
            'known_host_pack_gather_upload_reference_ms':known,
            'illustrative_npu_full_call_per_block_budget_ms':(min(conv.values())-known)/8,
            'budget_note':'Arithmetic screening reference only; eight NPU calls, NPU conversion/readback and additional synchronization have not been measured',
            'feasibility_hypothesis':'Batch1 reduces convolution intermediates by 8 relative to failed batch8 and avoids the Conv-to-Gemm layout boundary; compilation/support remains unproved',
            'stop_conditions':['same unrepairable resource/numerical blocker in the smaller independent graph',
                               'complete replacement cost lacks stable headroom against the GPU segment',
                               'requires reopening whole-encoder/compiler/runtime repair']},
        'excluded':[
            {'name':'Conv+conv_out','reason':'includes 24-node layout assertion and unvalidated wide linear execution'},
            {'name':'continuous Transformer blocks / FFN','reason':'large GPU share but directly requires wide Gemm with recorded counterexamples; no independent workaround evidence'},
            {'name':'final projector','reason':'only ~0.47-0.51ms coarse segment and includes unvalidated wide linear layers'},
            {'name':'individual norms or activations','reason':'fine granularity adds repeated handoffs; unsupported numerical acceptance and net benefit'}],
        'gpu_cpu_consistency_passed':cpu_all,'instrumentation_outputs_bitwise_unchanged':True,
        'next':'Validate only the isolated 100-frame convolution candidate against CPU and existing GPU boundaries before any NPU/pipeline benefit claim'}
    record={'status':'passed_measurement_integrity_audit','numerical_acceptance':cpu_all,
        'source_measurement':str(measured),'source_analysis':str(analysis_dir),'source_attribute':str(attribute),
        'source_manifest_sha256':sha(measured/'manifest.json'),'forward_calls_verified':forwards,'saved_output_arrays_verified':arrays,
        'no_additional_inference':True,'cpu_layout_microbenchmarks':layout,'gpu_cpu_comparisons':comparisons,
        'segments_800_ms':stage_table,'resources':resources,'screening':screen,'services_unchanged':processes()==manifest['services_before']}
    record['health']={}
    for port in (8088,8765):
        with urlopen(f'http://127.0.0.1:{port}/health',timeout=5) as response: record['health'][str(port)]=json.loads(response.read())
        assert record['health'][str(port)]['status']=='ok'
    assert record['health']['8765']['fa_ready'] and record['services_unchanged']
    write(out/'screening.json',screen); write(out/'verification.json',record)
    print(json.dumps({'status':record['status'],'numerical_acceptance':cpu_all,'calls':forwards,'arrays':arrays,
        'conditional_candidates':1,'deployable_candidates':0,'cpu_layout':layout,'screening':str(out/'screening.json')},indent=2))


if __name__=='__main__': finalize(*[Path(arg).resolve() for arg in sys.argv[1:]])
