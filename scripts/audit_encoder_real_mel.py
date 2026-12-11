"""Audit private real-Mel evidence and publish anonymous aggregate results only."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from project_config import ROOT
from run_encoder_real_profile import durable,sha
from run_encoder_real_profile import native_signatures
from run_encoder_npu import DEFAULT_EXPORT

def read(p):return json.loads(Path(p).read_text())

def compare(a,b):
    import numpy as np
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel();d=a-b
    na=np.linalg.norm(a);nb=np.linalg.norm(b)
    return {'max_abs':float(abs(d).max()),'mean_abs':float(abs(d).mean()),'relative_l2':float(np.linalg.norm(d)/max(nb,1e-30)),
            'cosine':float(np.dot(a,b)/max(na*nb,1e-30)),'norm_ratio':float(na/max(nb,1e-30))}

def distribution(rows):
    import numpy as np
    return {k:{'min':min(r[k] for r in rows),'mean':float(np.mean([r[k] for r in rows])),
               'max':max(r[k] for r in rows)} for k in rows[0]}

def audit(directory,target=None):
    import numpy as np
    import wave
    target=target or directory
    p=directory/'private';plan=read(p/'windows.json');native=read(p/'native/native.json')
    assert sha(DEFAULT_EXPORT/'encoder_dynamic.onnx')==plan['cpu_model_sha256']
    assert sha(DEFAULT_EXPORT/'weights.f32')==plan['cpu_weights_sha256']
    assert native==read(p/'audit-native/native.json')
    for c in native['cases']:
        for w in c['windows']:
            assert sha(p/'native'/w['mel_file'])==sha(p/'audit-native'/w['mel_file'])
    assert Counter(w['frames_padded'] for w in plan['windows'])=={800:6,400:3,500:1,700:2}
    assert len(native['cases'])==6 and len(plan['windows'])==12
    cpu_gpu=[];vs_cpu=[];vs_gpu=[];counts={};sources={}
    for cohort in ('smoke','full'):
        rows=[w for w in plan['windows'] if cohort=='full' or w['case_id']==plan['pilot_case']]
        total=Counter()
        for f in sorted({w['frames_padded'] for w in rows}):
            folder=p/f'{cohort}-{f}';e=read(folder/'evidence.json');r=read(folder/'resources.json')
            assert r['exit_code']==0 and not r['remaining_processes']
            assert e['status']=='completed_real_mel_execution' and not e['model_arithmetic_cpu_fallback']
            source=Path(e['source']);assert sha(source/'encoder.onnx')==e['model_sha256']
            assert sha(source/'encoder_contexts.bin')==e['context_sha256']
            sources[str(f)]={'model_sha256':e['model_sha256'],'context_sha256':e['context_sha256']}
            events=read(next(folder.glob('profile_*.json')))
            providers=Counter(v['args']['provider'] for v in events if v.get('args',{}).get('provider'))
            selected=[w for w in rows if w['frames_padded']==f]
            assert providers=={'VitisAIExecutionProvider':len(selected)*3*(f//100+25),'CPUExecutionProvider':len(selected)*6}
            assert dict(providers)==e['kernel_events']
            assert {v['args']['op_name'] for v in events if v.get('args',{}).get('provider')=='CPUExecutionProvider'}=={'Split','Concat'}
            trace=(folder/'contexts-after.txt').read_text()
            counters=[tuple(map(int,m.groups())) for m in re.finditer(r'\|\s*\d+\s*\|[^|]+\|\s*(\d+)\s*\|[^\n]+\n\s*\|[^|]*\|[^|]*\|\s*(\d+)',trace)]
            assert counters and all(a==b for a,b in counters) and sum(b for a,b in counters)==e['xrt_completed']==e['xrt_submitted']
            total.update(encoder_calls=len(selected)*3,npu_events=providers['VitisAIExecutionProvider'],cpu_layout_events=providers['CPUExecutionProvider'])
            for w in selected:
                assert sha(Path(w['mel']))==w['mel_sha256'] and sha(Path(w['cpu']))==w['cpu_sha256'] and sha(Path(w['gpu']))==w['gpu_sha256']
                cpu=np.fromfile(w['cpu'],'<f4').reshape(w['output_shape']);gpu=np.fromfile(w['gpu'],'<f4').reshape(w['output_shape'])
                cpu_gpu.append(compare(cpu,gpu)) if cohort=='full' else None
                hashes=[]
                for i,saved in enumerate(e['cases'][w['key']]['runs']):
                    path=folder/(w['key']+f'.{i}.f32');assert sha(path)==saved['sha256']
                    actual=np.fromfile(path,'<f4').reshape(w['output_shape']);assert np.isfinite(actual).all()
                    assert not np.any(np.all(actual==0,axis=1)&np.any(cpu!=0,axis=1))
                    assert not np.any(np.all(actual==0,axis=0)&np.any(cpu!=0,axis=0))
                    for key,ref in [('vs_cpu',cpu),('vs_gpu',gpu)]:
                        measured=compare(actual,ref);assert all(abs(measured[k]-saved[key][k])<1e-9 for k in measured)
                    hashes.append(sha(path))
                assert len(hashes)==3 and len(set(hashes))==1
                if cohort=='full':
                    vs_cpu.append(e['cases'][w['key']]['runs'][0]['vs_cpu']);vs_gpu.append(e['cases'][w['key']]['runs'][0]['vs_gpu'])
                    if w['case_id']==plan['pilot_case']:
                        assert sha(folder/(w['key']+'.0.f32'))==sha(p/f'smoke-{f}'/(w['key']+'.0.f32'))
        joined=read(p/(cohort+'-joined.json'));assert len(joined['cases'])==(1 if cohort=='smoke' else 6)
        for case_id,value in joined['cases'].items():
            windows=[w for w in rows if w['case_id']==case_id]
            assert [w['window_index'] for w in windows]==[0,1]
            for i,saved in enumerate(value['runs']):
                pieces=[np.fromfile(p/f"{cohort}-{w['frames_padded']}"/(w['key']+f'.{i}.f32'),'<f4').reshape(w['output_shape']) for w in windows]
                joined_path=p/(case_id+f'.{cohort}.{i}.joined.f32')
                assert np.concatenate(pieces).tobytes()==joined_path.read_bytes() and sha(joined_path)==saved['sha256']
                for key,reference_name in [('vs_cpu','cpu'),('vs_gpu','gpu')]:
                    reference=np.concatenate([np.fromfile(w[reference_name],'<f4').reshape(w['output_shape']) for w in windows])
                    calculated=compare(np.concatenate(pieces),reference)
                    assert all(abs(calculated[k]-saved[key][k])<1e-9 for k in calculated)
        counts[cohort]=dict(total)
    provenance=read(p/'provenance.json')
    assert provenance['native_signatures']==native_signatures()
    for row in provenance['cases']:
        assert sha(Path(row['wav']))==row['wav_sha256'] and sha(Path(row['pcm']))==row['pcm_sha256']
        with wave.open(row['wav']) as wav:
            assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth(),wav.getcomptype())==(16000,1,2,'NONE')
            assert wav.getnframes()==row['n_samples']
            pcm=np.frombuffer(wav.readframes(wav.getnframes()),'<i2').astype(np.float32)/32768
            assert pcm.tobytes()==Path(row['pcm']).read_bytes()
    for name,digest in read(directory/'launch.json')['source_hashes'].items():
        assert sha(directory/'sources'/name)==digest
    resource_records=[read(x) for x in p.glob('*/resources.json') if x.parent.name!='audit']
    assert all(r['exit_code']==0 and not r['remaining_processes'] for r in resource_records)
    joined=read(p/'full-joined.json')['cases']
    summary={'status':'passed_real_mel_saved_evidence_audit','date':'2026-12-11','run':str(directory.relative_to(ROOT)),
        'recordings':6,'windows':12,'window_shapes':{'400':3,'500':1,'700':2,'800':6},'counts':counts,
        'real_audio_tested':True,'compiled_in_this_run':False,'cached_models_executed':True,
        'native_mel_reexport_bitwise_equal':True,'pcm_source_verified':True,'M4_engine_signatures_verified':True,
        'missing_nonzero_rows_and_columns_checked':True,'concatenated_metrics_independently_recomputed':True,
        'all_outputs_finite':True,'repeats_bitwise_stable':True,'smoke_full_outputs_bitwise_equal':True,
        'concatenation_shape_order_verified':True,'model_arithmetic_cpu_fallback':False,'cpu_ops':['Concat','Split'],
        'window_diagnostics':{'npu_vs_M2_cpu':distribution(vs_cpu),'npu_vs_M4_gpu':distribution(vs_gpu),'M2_cpu_vs_M4_gpu':distribution(cpu_gpu)},
        'recording_concatenation_diagnostics':{key:distribution([v['runs'][0][key] for v in joined.values()]) for key in ('vs_cpu','vs_gpu')},
        'diagnostic_aggregation':'Unweighted distribution of per-window or per-recording metrics; not per-recording results',
        'sources':sources,'peak_sampled_tree_rss_bytes':max(r['peak_sampled_bytes'] for r in resource_records),
        'minimum_host_available_bytes':min(r['min_host_available_bytes'] for r in resource_records),
        'additional_npu_inference_during_audit':False,'numerical_acceptance':'pending','recognition_quality_evaluated':False,
        'transcription_generated':False,'performance_evaluated':False,'raw_data_location':'Server private directory only',
        'policy':read(directory/'launch.json')}
    summary['policy'].pop('source_hashes')
    summary['audit_run']=str(target.relative_to(ROOT))
    summary['native_export_binary_sha256']=sha(directory/'build/encoder-real-mel')
    durable(target/'summary.json',summary)
    durable((p if target==directory else target)/'audit.json',{'status':'passed_saved_evidence_audit','summary_sha256':sha(target/'summary.json')})

if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
