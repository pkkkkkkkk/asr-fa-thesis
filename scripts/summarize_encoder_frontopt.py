"""Summarize two frozen frontend screens from saved JSON only; no model inference."""
import argparse,json,math
from pathlib import Path
from project_config import ROOT
from run_encoder_real_profile import durable,sha
FIRST=ROOT/'results/encoder-frontopt/20261212T090940Z-ae19e5'
SECOND=ROOT/'results/encoder-frontopt/in160-out96-20261212T091343Z-45c168'
PUBLIC=ROOT/'experiments/encoder-frontopt'
def read(p):return json.loads(Path(p).read_text())
def summarize():
    variants=[]
    for d,label in [(FIRST,'in120-out120'),(SECOND,'in160-out96')]:
        saved=read(d/'summary.json');e=read(d/'candidate/evidence.json');state=read(d/'result.json');assert state['status']=='completed' and e['status']=='completed_frontend_candidate_screen'
        rows=[r for r in read(d/'private/paired-summary.json')['rows'] if r['cohort']=='real'];cos=[]
        for r in rows:
            a=r['old_vs_cpu']['absolute_l2'];b=r['candidate_vs_cpu']['absolute_l2'];c=r['candidate_vs_old']['absolute_l2'];cos.append((a*a+b*b-c*c)/(2*a*b))
        resources={}
        for p in d.glob('supervise-*/resources.json'):
            r=read(p);assert r['exit_code']==0 and not r['remaining_processes'];resources[p.parent.name]={k:r[k] for k in ('elapsed_s','peak_sampled_bytes','min_host_available_bytes','exit_code','remaining_processes')}
        assignment=read(d/'candidate/compiled/operator_assignment.json');counts={}
        for row in assignment['nodeStat']:counts[row['opType']]=counts.get(row['opType'],0)+1
        profile={}
        # Anonymous across-group sums, distinct from non-profiled formal measurements.
        for cohort in ('synthetic','real'):
            groups=list(dict.fromkeys(c['group'] for c in e['cases'].values() if c['cohort']==cohort));times=[]
            for group in groups:
                keys={key for key,c in e['cases'].items() if c['cohort']==cohort and c['group']==group};times.append(sum(t['elapsed_ns'] for t in e['profile']['timings'] if t['key'] in keys)/1e6)
            profile[cohort]={'groups':len(groups),'sum_per_group_ms_mean':sum(times)/len(times),'min':min(times),'max':max(times)}
        oldtime=saved['real']['old']['per_group_unprofiled_sum_ms']['mean'];newtime=saved['real']['candidate']['per_group_unprofiled_sum_ms']['mean']
        record={'name':label,'run':str(d.relative_to(ROOT)),'candidate_directory':str((d/'candidate').resolve()),'candidate_graph_sha256':e['graph_sha256'],'candidate_rai_sha256':e['portable']['rai_sha256'],'portable':e['portable'],'contract':e['contract'],'assignment':e['assignment'],'assignment_op_counts':counts,'synthetic':saved['synthetic'],'real':saved['real'],'historical_baseline_noncontemporaneous':d==SECOND,'local_real_time_reduction_fraction':1-newtime/oldtime,'same_recording_residual_cosine_from_saved_l2':{'mean':sum(cos)/len(cos),'min':min(cos),'max':max(cos),'method':'(old_delta_l2^2 + new_delta_l2^2 - new_minus_old_l2^2)/(2*old_delta_l2*new_delta_l2), six original-recording frontend concatenations'},'cold_and_warmup':{'cold_calls':1,'warmup_calls':3,'timings':'server-only because these are one original real block; excluded from formal and profile aggregates'},'independent_profile':profile,'xrt':{'unprofiled':e['unprofiled_counters'],'profile':e['profile_counters']},'formal_calls':285,'profile_calls':95,'source_cache_unchanged':e['source_cache_unchanged'],'repeated_outputs_byte_stable':e['repeated_outputs_byte_stable'],'resources':resources,'whole_encoder_evaluated_here':False,'local_real_relative_l2_mean_improved':saved['real']['candidate']['relative_l2']['mean']<saved['real']['old']['relative_l2']['mean']}
        variants.append(record)
    policy=read(ROOT/'configs/encoder-npu-policy.json')
    result={'schema_version':1,'status':'completed_two_local_frontend_screens','variants':variants,'cohort':{'synthetic_blocks':16,'original_recordings':6,'real_blocks':79,'real_windows':12},'new_npu_calls_total':1152,'call_accounting':'First old384 + first candidate384 + second candidate384; second old data reused, not recounted. Each384=cold1+warmup3+formal285+profile95.','cpu_gate':{'max_abs':1e-4,'mean_abs':1e-5,'relative_l2':1e-4},'historical_npu_gate':{'policy':'configs/encoder-npu-policy.json','policy_sha256':sha(ROOT/'configs/encoder-npu-policy.json'),'thresholds':policy['vs_m2_fp32'],'scope':'Original M3 full [1,128,800] to [104,2048] synthetic Encoder engineering gate; unchanged, not reassigned as this frontend acceptance threshold.'},'selection_boundary':'Neither candidate reduced the mean local real frontend relative L2; each had1 improved and5 worse original recordings. Complete Encoder six-recording CPU-primary/GPU-parallel numerical and latency screening is separate; development set, no recognition quality acceptance.','static_gelu_review':{'old_assignment':{'Conv':68,'Erf':12,'Div':12,'Mul':24,'Gemm':16},'candidate_assignment':[v['assignment_op_counts'] for v in variants],'visible_backend_ir':'No saved MLIR/IR or optimized ONNX found in these compiled artifacts. Assignment retains expanded Erf GELU; it does not prove hardware fusion or accumulator boundaries.','hypothesis_only':'A future exact Erf-GELU fused expression may address a common bias; native support and a distinct lowering need evidence before another candidate. No third graph was coded or executed.','standard_semantics_reference':'https://onnx.ai/onnx/operators/onnx__Gelu.html'},'full_encoder_findings':'pending separate complete-call experiment','numerical_acceptance':'pending','recognition_quality_evaluated':False,'privacy':'Only synthetic and across-six-recording aggregates; no recording IDs, per-recording results, tensor values or raw logs.'}
    durable(PUBLIC/'screen-comparison.json',result)
    table=['| 局部前端方案 | VAIML节点 | 六条等权相对L2均值 | 最坏相对L2 | 最大绝对差均值／最坏 | 平均绝对差均值 | 改善／持平／变差 | 正式块调用和均值 ms |','|---|---:|---:|---:|---:|---:|---:|---:|']
    old=variants[0]['real']['old'];table.append(f'| 原in64/out120 | 247 | {old["relative_l2"]["mean"]:.9f} | {old["relative_l2"]["max"]:.9f} | {old["max_abs"]["mean"]:.6f}／{old["max_abs"]["max"]:.6f} | {old["mean_abs"]["mean"]:.9f} | 基线 | {old["per_group_unprofiled_sum_ms"]["mean"]:.3f} |')
    for v in variants:
        a=v['real'];m=a['candidate'];table.append(f'| {v["name"]} | {v["assignment"]["VAIML"]} | {m["relative_l2"]["mean"]:.9f} | {m["relative_l2"]["max"]:.9f} | {m["max_abs"]["mean"]:.6f}／{m["max_abs"]["max"]:.6f} | {m["mean_abs"]["mean"]:.9f} | {a["relative_l2_improved"]}／{a["relative_l2_tied"]}／{a["relative_l2_worse"]} | {m["per_group_unprofiled_sum_ms"]["mean"]:.3f} |')
    table+=['','第二候选复用首轮旧数据及计时，属于同输入字节、非同期局部筛选。上述时间为每条录音所有100帧块的session.run之和，非完整Encoder延迟。']
    (PUBLIC/'screen-table.md').write_text('\n'.join(table)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'candidates':2,'new_npu_calls':1152,'additional_inference_in_summary':False}))
if __name__=='__main__':summarize()
