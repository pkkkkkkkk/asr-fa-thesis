"""Aggregate-only synthetic publication from locked saved evidence."""
import json
from pathlib import Path
import shutil
from project_config import ROOT
from run_encoder_real_profile import durable,sha
from run_encoder_error import limits
from run_encoder_error_counterfactual import metric,load
BASE=ROOT/'results/encoder-error'
SAVED=BASE/'20261212T023852Z-f4a144'
SUFFIX=BASE/'suffix-20261212T024256Z-3a0961'
NODES=BASE/'nodes-20261212T024746Z-534ba8'
SOURCE=ROOT/'results/encoder-deployment/20261210T165040Z-c966bf'
PUBLIC=ROOT/'experiments/encoder-error'
def read(p):return json.loads(Path(p).read_text())
def scalar(m):return {k:v for k,v in m.items() if isinstance(v,(int,float,str,bool)) or v is None}
def summarize(destination):
    import numpy as np
    limits();a=read(SAVED/'analysis.json');s=read(SUFFIX/'suffix.json');n=read(NODES/'nodes-rounding.json');suffix=[]
    for r in s['rows']:
        case=r['case'];target=load(SOURCE/'reference'/(case+'.embedding.f32'),(104,2048)).astype(np.float64)
        full=load(SOURCE/'projection/run'/(case+'_chain.output.f32'),(104,2048)).astype(np.float64)
        value=load(ROOT/r['output_path'],(104,2048)).astype(np.float64);assert sha(ROOT/r['output_path'])==r['output_sha256']
        e=full-target;c=value-target;diff=full-value;en=float(np.linalg.norm(e));cn=float(np.linalg.norm(c));refn=float(np.linalg.norm(target));dn=float(np.linalg.norm(diff));cross=2*float(np.sum(c*diff))
        suffix.append({k:v for k,v in r.items() if k not in ('output_path','output_sha256')}|{'residual_comparison_to_full_npu':{'cosine':float(np.sum(c*e))/(cn*en) if cn and en else None,'counterfactual_residual_l2':cn,'full_npu_residual_l2':en,'full_minus_counterfactual_l2':dn,'full_minus_counterfactual_over_cpu_reference_l2':dn/refn,'cross_term':cross,'squared_norm_identity_closure':abs(en*en-cn*cn-dn*dn-cross)}})
    front=[];original=read(SOURCE/'frontend/evidence.json')
    for prefix,name in [('20261210T163111Z-be39ae','conv1+ErfGELU'),('20261210T163444Z-597b9e','conv1..3+ErfGELU'),('20261210T163919Z-0f80b9','conv1..3+ErfGELU+conv_out'),('20261210T164521Z-c31d12','conv1..3+ErfGELU+conv_out+position')]:
        folder,=list((ROOT/'results/frontend-npu').glob(prefix+'*'));e=read(folder/'evidence.json');assert e['status']=='measured' and e['all_npu']
        for case in ('zero','random'):
            c=e['cases'][case];shape=e['contract']['output_shape'];assert c['input_sha256']==original['cases'][case+'_block0']['input_sha256']
            for key in ('input','expected','output'):assert sha(folder/(case+'.'+key+'.f32'))==c[key+'_sha256']
            m=metric(load(folder/(case+'.output.f32'),shape),load(folder/(case+'.expected.f32'),shape))
            assert all(abs(m[k]-c['vs_fp32'][k])<1e-10 for k in ('max_abs','mean_abs','relative_l2'))
            front.append({'prefix':name,'case':case,'shape':shape,'frames':100,'block':0,'same_input_bytes_as_deployed_first_block':True,'is_original_graph_tap':False,'vs_own_cpu_prefix':m,'positioned_output_same_as_deployed_first_block':c['output_sha256']==original['cases'][case+'_block0']['output_sha256'] if name.endswith('+position') else None,'scope':'independent prefix graph cumulative from identical Mel; not single-op local error','evidence_sha256':sha(folder/'evidence.json')})
    layers=[]
    for r in a['rows']:
        layers.append({k:r[k] for k in ('case','frames','stage','index','shape','head_numeric_visibility')}|{'cumulative':scalar(r['cumulative']),'chain_local':scalar(r['chain_local']),'reference_local':scalar(r['reference_local']),'cpu_current_stage_counterfactual':scalar(r['cpu_current_stage_counterfactual']) if 'cpu_current_stage_counterfactual' in r else None,'decomposition':r.get('decomposition')})
    rounding=[]
    for r in n['rounding_rows']:
        q={k:v for k,v in r.items() if k not in ('output_path','output_sha256')};q['simulated_minus_npu_over_same_cpu_reference_l2']=r['simulated_vs_real_npu']['absolute_l2']/r['simulated_vs_cpu']['reference_l2'];rounding.append(q)
    resources=[]
    for part,path in [('saved_arrays',SAVED),('suffix',SUFFIX),('nodes_corrected',NODES)]:
        st=read(path/'result.json');res=read(path/'resources.json');assert st['status']=='completed' and res['exit_code']==0 and not res['remaining_processes']
        resources.append({'part':part,'run':str(path.relative_to(ROOT)),'elapsed_s':res['elapsed_s'],'peak_sampled_tree_rss_bytes':res['peak_sampled_bytes'],'minimum_host_available_bytes':res['min_host_available_bytes'],'exit_code':res['exit_code'],'remaining_processes':res['remaining_processes']})
    summary={'schema_version':1,'status':'completed_saved_evidence_summary','date':'2026-12-12','source_runs':{'saved':str(SAVED.relative_to(ROOT)),'suffix':str(SUFFIX.relative_to(ROOT)),'nodes':str(NODES.relative_to(ROOT))},'excluded_run':{'path':'results/encoder-error/nodes-20261212T024522Z-556d26','reason':'superseded FP32 residual subtraction and missing simulated outputs; excluded from all statistics'},'provenance':'two original M1 synthetic Mel inputs; 800-frame analysis and same first100-frame independent frontend prefix graphs; no real audio','definitions':a['definitions'],'evidence_limits':a['evidence_limits'],'verified_saved_case_outputs':142,'historical_xrt_completed':426,'layers':layers,'suffix':suffix,'frontend_prefixes':front,'cpu_node_diagnostics':n['node_rows'],'rounding_counterfactuals':rounding,'bf16_representability':n['bf16_representability'],'counterfactual_limits':n['limits'],'resources':resources,'additional_device_inference':False,'historical_thresholds_changed':False,'numerical_acceptance':'pending','quality_evaluated':False}
    diagnostic=PUBLIC/'diagnostic-summary.json'
    if diagnostic.exists():
        summary.update(read(diagnostic))
        if summary.get('independent_audit',{}).get('status')=='passed_independent_saved_evidence_audit':
            summary['status']='completed_synthetic_diagnostics_with_scoped_independent_audit'
    durable(PUBLIC/'summary.json',summary);durable(PUBLIC/'distributions.json',{'schema_version':1,'scope':'synthetic quantiles and token/channel top8 aggregates only','rows':[{k:v for k,v in r.items() if k!='array_sources'} for r in a['rows']]});(PUBLIC/'layers.csv').write_text((SAVED/'layers.csv').read_text(),encoding='utf-8')
    durable(destination/'suffix-vector-front-prefix.json',{'schema_version':1,'suffix':suffix,'frontend_prefixes':front})
    lines=['| 切点 | Mel | 最终相对L2 | 与全NPU残差余弦 | NPU与反事实差值L2／CPU参考范数 |','|---|---|---:|---:|---:|']
    for r in suffix:
        if r['input_kind']=='actual_npu_cut':
            m=r['residual_comparison_to_full_npu'];lines.append(f'| hidden{r["cut_hidden"]} | {r["case"]} | {r["final_vs_complete_cpu"]["relative_l2"]:.9f} | {m["cosine"]:.6f} | {m["full_minus_counterfactual_over_cpu_reference_l2"]:.9f} |')
    lines+=['','| 独立前缀 | Mel | 最大差 | 平均差 | 相对L2 | 实际L2 | 参考L2 |','|---|---|---:|---:|---:|---:|---:|']
    for r in front:
        m=r['vs_own_cpu_prefix'];lines.append(f'| {r["prefix"]} | {r["case"]} | {m["max_abs"]:.9g} | {m["mean_abs"]:.9g} | {m["relative_l2"]:.9f} | {m["actual_l2"]:.6g} | {m["reference_l2"]:.6g} |')
    (PUBLIC/'counterfactual-tables.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_svg(summary,PUBLIC/'errors.svg')
    durable(destination/'publication.json',{'status':'published_aggregate_only','files':{p:sha(PUBLIC/p) for p in ['summary.json','distributions.json','layers.csv','counterfactual-tables.md','errors.svg','diagnostic-summary.json','README.md']}})
    print(json.dumps({'status':'published_aggregate_only','suffix_rows':len(suffix),'frontend_rows':len(front)}))


def write_svg(summary,path):
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="620" viewBox="0 0 1100 620">','<rect width="1100" height="620" fill="white"/>','<style>text{font-family:Arial,sans-serif;fill:#24354b;font-size:14px}</style>','<text x="55" y="30" font-size="20">Synthetic 800-frame Encoder error: separate references</text>','<text x="55" y="52">Both panels share a 0-12% relative L2 scale; frontend, blocks 00-23, post-LN + projector.</text>']
    for panel,case in enumerate(('zero','random')):
        left=70+panel*535;top=105;width=440;height=390
        parts.append(f'<text x="{left}" y="{top-20}" font-size="18">{case} Mel</text>')
        for pct in range(0,13,2):
            y=top+height-pct/12*height;parts.append(f'<line x1="{left}" y1="{y}" x2="{left+width}" y2="{y}" stroke="#dce5ef"/><text x="{left-42}" y="{y+5}">{pct}%</text>')
        rows=[r for r in summary['layers'] if r['case']==case]
        for field,color in [('cumulative','#d04c36'),('chain_local','#146caa'),('reference_local','#2d9661')]:
            points=' '.join(f'{left+r["index"]/25*width:.2f},{top+height-r[field]["relative_l2"]/.12*height:.2f}' for r in rows)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for index,label in [(0,'front'),(1,'00'),(6,'05'),(11,'10'),(16,'15'),(19,'18'),(23,'22'),(24,'23'),(25,'tail')]:
            x=left+index/25*width;parts.append(f'<text x="{x}" y="{top+height+22}" transform="rotate(40 {x} {top+height+22})">{label}</text>')
    for i,(label,color) in enumerate([('Cumulative vs full CPU','#d04c36'),('Local on actual chain input','#146caa'),('Local on CPU reference input','#2d9661')]):
        x=55+i*345;parts.append(f'<line x1="{x}" y1="580" x2="{x+32}" y2="580" stroke="{color}" stroke-width="3"/><text x="{x+42}" y="585">{label}</text>')
    parts.append('</svg>');Path(path).write_text('\n'.join(parts)+'\n',encoding='utf-8')

if __name__=='__main__':
    import subprocess,sys
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/run_encoder_error_counterfactual.py'),'launch','--part','report'],check=True)
