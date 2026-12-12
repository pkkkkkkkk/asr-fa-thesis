"""CPU-only suffix recovery and diagnostic rounding counterfactuals."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import traceback
import uuid
from project_config import ROOT,load_config,asset
from run_encoder_real_profile import LOCK,available,durable,model_processes,sha
from run_encoder_c1 import guarded
from run_encoder_error import limits,DEFAULT_SOURCE,GIB

def read(p):return json.loads(Path(p).read_text())
def metric(a,r):
    import numpy as np
    assert a.shape==r.shape and np.isfinite(a).all() and np.isfinite(r).all()
    a=a.astype(np.float64);r=r.astype(np.float64);d=a-r;an=float(np.linalg.norm(a));rn=float(np.linalg.norm(r));dn=float(np.linalg.norm(d))
    return {'max_abs':float(np.abs(d).max()),'mean_abs':float(np.abs(d).mean()),'absolute_l2':dn,'actual_l2':an,'reference_l2':rn,'relative_l2':dn/max(rn,1e-30),'cosine':float(np.sum(a*r)/(an*rn)) if an and rn else None}
def load(p,shape):
    import numpy as np
    x=np.fromfile(p,'<f4').reshape(shape);assert np.isfinite(x).all();return x
def session(p):
    import onnxruntime as ort
    o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
    return ort.InferenceSession(p,o,providers=['CPUExecutionProvider'])
def suffix(source,destination):
    import numpy as np
    limits();cuts=[0,21,23,24];states={};rows=[];loads=[];nforwards=0
    for index in range(25):
        stage=f'block{index:02d}' if index<24 else 'projection'
        model=source/'models'/stage/'model.onnx'
        s=session(str(model));loads.append({'stage':stage,'model_sha256':sha(model),'providers':s.get_providers()})
        if index in cuts:
            for label in ('zero','random'):
                npupath=source/(label+'.front-hidden.f32') if index==0 else source/f'block{index-1:02d}'/'run'/(label+'_chain.output.f32')
                cpupath=source/'reference'/(label+f'.hidden{index}.f32')
                for kind,path in [('actual_npu_cut',npupath),('cpu_control_cut',cpupath)]:
                    states[(index,label,kind)]=load(path,(104,1024))
        for key,value in list(states.items()):
            result=s.run(None,{s.get_inputs()[0].name:value})[0]
            assert np.isfinite(result).all();states[key]=result;nforwards+=1
        del s
        durable(destination/'suffix-progress.json',{'last_stage':stage,'completed_cpu_forwards':nforwards})
    for (cut,label,kind),value in states.items():
        target=load(source/'reference'/(label+'.embedding.f32'),(104,2048));m=metric(value,target)
        if kind=='cpu_control_cut':assert m['max_abs']<=1e-4 and m['mean_abs']<=1e-5 and m['relative_l2']<=1e-4
        path=destination/f'suffix.hidden{cut}.{label}.{kind}.f32';value.astype('<f4').tofile(path)
        rows.append({'cut_hidden':cut,'case':label,'input_kind':kind,'final_vs_complete_cpu':m,'output_path':str(path.relative_to(ROOT)),'output_sha256':sha(path),'shape':[104,2048]})
    durable(destination/'suffix.json',{'schema_version':1,'status':'completed_cpu_suffix_counterfactual','source_run':str(source.relative_to(ROOT)),
       'timing_scope':'CPU graph load, reference/control and counterfactual execution; no deployment timing','cuts':cuts,'cpu_forwards':nforwards,
       'comparison':'all final outputs use identical original full CPU embedding denominator per case','rows':rows,'models':loads,
       'model_placement':'CPUExecutionProvider only','additional_device_inference':False,'numerical_acceptance':'pending','quality_evaluated':False})
    print(json.dumps({'status':'completed_suffix','forwards':nforwards,'rows':len(rows)}))

def nodes(source,destination):
    import numpy as np
    import onnx
    from onnx import helper as h,numpy_helper as nh
    limits();node_rows=[];rounding=[];files=[];bf16_stats=[]
    def bf(x):
        x=np.asarray(x,dtype=np.float32);assert np.isfinite(x).all()
        u=x.view(np.uint32);return ((u+np.uint32(0x7fff)+((u>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
    tests=np.array([0.0,-0.0,1+1/256,1+3/256,-1-1/256,-1-3/256],np.float32)
    desired=np.array([0.0,-0.0,1.0,1+1/64,-1.0,-1-1/64],np.float32)
    assert np.array_equal(bf(tests).view(np.uint32),desired.view(np.uint32))
    durable(destination/'bf16-rne-tests.json',{'inputs_bits':[hex(int(v)) for v in tests.view(np.uint32)],'rounded_bits':[hex(int(v)) for v in bf(tests).view(np.uint32)],'expected_bits':[hex(int(v)) for v in desired.view(np.uint32)],'passed':True,'rounding':'nearest ties to even; finite FP32 input only'})
    for stage in ('block18','block23','projection'):
        path=source/'models'/stage/'model.onnx';model=onnx.load(path)
        inferred=onnx.shape_inference.infer_shapes(model,strict_mode=True)
        infos={v.name:v for v in [*inferred.graph.input,*inferred.graph.value_info,*inferred.graph.output]}
        original_output=model.graph.output[0].name
        taps=[n.output[0] for n in model.graph.node if n.output[0] in infos]
        seen={v.name for v in model.graph.output}
        model.graph.output.extend([infos[n] for n in taps if n not in seen])
        s=session(model.SerializeToString());output_names=[v.name for v in s.get_outputs()]
        weights={p.name:nh.to_array(p).copy() for p in model.graph.initializer}
        for pname,value in weights.items():
            if value.dtype==np.float32 and (pname.endswith('.weight') or pname.endswith('.bias')):
                changed=int(np.count_nonzero(value!=bf(value)))
                bf16_stats.append({'stage':stage,'kind':'parameter','name':pname,'elements':value.size,'changed_by_bf16_rne':changed,'non_bf16_fraction':changed/value.size})
        indices={n.output[0]:(i,n) for i,n in enumerate(model.graph.node)}
        results={};semantic=[]
        for label in ('zero','random'):
            for kind in ('reference','chain'):
                x=load(source/stage/'run'/(label+'_'+kind+'.input.f32'),(104,1024))
                changed=int(np.count_nonzero(x!=bf(x)))
                bf16_stats.append({'stage':stage,'kind':'input','case':label,'input_kind':kind,'elements':x.size,'changed_by_bf16_rne':changed,'non_bf16_fraction':changed/x.size})
                outs=s.run(None,{s.get_inputs()[0].name:x});outmap=dict(zip(output_names,outs));results[(label,kind)]=outmap
                expected=load(source/stage/'run'/(label+'_'+kind+'.expected.f32'),outs[0].shape)
                gate=metric(outs[0],expected)
                assert gate['max_abs']<=1e-4 and gate['mean_abs']<=1e-5 and gate['relative_l2']<=1e-4,(stage,label,kind,gate)
                semantic.append({'case':label,'kind':kind,'tap_graph_final_vs_saved_cpu':gate})
                for name,value in outmap.items():
                    fp=destination/(stage+'.'+label+'.'+kind+'.'+name+'.f32');value.astype('<f4').tofile(fp)
                    files.append({'stage':stage,'case':label,'kind':kind,'node':name,'shape':list(value.shape),'dtype':'<f4','path':str(fp.relative_to(ROOT)),'sha256':sha(fp)})
            for name in output_names:
                a=results[(label,'chain')][name];r=results[(label,'reference')][name]
                i,n=indices[name]
                node_rows.append({'stage':stage,'case':label,'node':name,'node_index':i,'op_type':n.op_type,'inputs':list(n.input),'shape':list(a.shape),'cpu_chain_input_vs_cpu_reference_input':metric(a,r)})
        del s,inferred
        if stage=='block23':
            ni=list(model.graph.node);last=next(n for n in reversed(ni) if n.op_type=='Gemm')
            assert last.input[1]=='a.blk.23.ffn_down.weight'
            end=ni[-1];assert end.op_type=='Add' and last.output[0] in end.input
            skipname=next(n for n in end.input if n!=last.output[0])
            for label in ('zero','random'):
                for kind in ('reference','chain'):
                    outmap=results[(label,kind)];x=outmap[last.input[0]];w=weights[last.input[1]];b=weights[last.input[2]];skip=outmap[skipname]
                    assert x.shape==(104,4096) and w.shape==(1024,4096)
                    target=load(source/stage/'run'/(label+'_'+kind+'.expected.f32'),(104,1024))
                    actual=load(source/stage/'run'/(label+'_'+kind+'.output.f32'),(104,1024))
                    real=actual.astype(np.float64)-target.astype(np.float64);rn=float(np.linalg.norm(real))
                    def record_ffn(name,value,details):
                        fp=destination/(stage+'.'+label+'.'+kind+'.'+name+'.simulation.f32');value.astype('<f4').tofile(fp)
                        assert value.dtype==np.float32 and np.isfinite(value).all()
                        r=value.astype(np.float64)-target.astype(np.float64);sn=float(np.linalg.norm(r));dot=float(np.sum(r*real))
                        rounding.append({'stage':stage,'case':label,'input_kind':kind,'variant':name,'details':details,'output_path':str(fp.relative_to(ROOT)),'output_sha256':sha(fp),'shape':list(value.shape),'dtype':'<f4',
                          'simulated_vs_cpu':metric(value,target),'real_npu_vs_same_cpu':metric(actual,target),'simulated_vs_real_npu':metric(value,actual),
                          'residual_direction':{'cosine':dot/(sn*rn) if sn and rn else None,'simulated_over_real_l2':sn/rn if rn else None,'unexplained_over_real_l2':float(np.linalg.norm(real-r))/rn if rn else None}})
                    baseline=x@w.T+b+skip;check=metric(baseline,target)
                    assert check['max_abs']<=1e-4 and check['mean_abs']<=1e-5 and check['relative_l2']<=1e-4
                    record_ffn('ffn-down-fp32-dense',baseline,'Exact CPU GELU input and residual skip; same-source W/b; FP32 BLAS then residual Add')
                    for name,xx,ww,bb,ro in [('input-bf16',bf(x),w,b,False),('weight-bf16',x,bf(w),b,False),('bias-bf16',x,w,bf(b),False),('input-weight-bf16',bf(x),bf(w),b,False),('output-bf16',x,w,b,True),('all-linear-boundaries-bf16',bf(x),bf(w),bf(b),True)]:
                        z=xx@ww.T+bb
                        record_ffn('ffn-down-'+name,(bf(z) if ro else z)+skip,'RNE at named FFN-down linear boundaries, exact CPU residual skip; all upstream CPU; FP32 BLAS')
                    for order in ('forward','reverse','tree'):
                        for biaspos in ('early','late'):
                            columns=[]
                            for j in (0,512):
                                ts=[x[:,i:i+1024]@w[j:j+512,i:i+1024].T for i in (0,1024,2048,3072)]
                                if biaspos=='early':ts[0]=ts[0]+b[j:j+512]
                                if order=='reverse':ts=ts[::-1]
                                if order=='tree':y=(ts[0]+ts[1])+(ts[2]+ts[3])
                                else:
                                    y=ts[0]
                                    for t in ts[1:]:y=y+t
                                if biaspos=='late':y=y+b[j:j+512]
                                columns.append(y)
                            value=np.concatenate(columns,axis=1)+skip
                            record_ffn('ffn-down-K1024-N512-'+order+'-bias-'+biaspos,value,'Actual K=4x1024, N=2x512 deployment dimensions; original graph is forward, bias in first partial; externally FP32 partial/add and exact CPU residual skip')
                    for mode in ('partial-bf16','partial-and-sum-bf16'):
                        columns=[]
                        for j in (0,512):
                            ts=[x[:,i:i+1024]@w[j:j+512,i:i+1024].T for i in (0,1024,2048,3072)]
                            ts[0]=ts[0]+b[j:j+512];ts=[bf(t) for t in ts];y=ts[0]
                            for t in ts[1:]:
                                y=y+t
                                if mode=='partial-and-sum-bf16':y=bf(y)
                            columns.append(y)
                        record_ffn('ffn-down-K1024-N512-'+mode,np.concatenate(columns,axis=1)+skip,'Actual deployment partition; RNE explicit partial/add boundaries; FP32 internal product/reduction; exact CPU residual skip')
        if stage=='projection':
            # Original post-LN, linear/GELU/linear semantic order is checked by op type and weight names.
            ln=next(n for n in model.graph.node if n.op_type=='LayerNormalization')
            linears=[n for n in model.graph.node if n.op_type=='Gemm'];assert len(linears)==2
            first,last=linears
            assert first.input[1]=='mm.a.mlp.1.weight' and last.input[1]=='mm.a.mlp.2.weight'
            assert last.input[0] in results[('zero','chain')]
            for label in ('zero','random'):
                for kind in ('reference','chain'):
                    outmap=results[(label,kind)];x=outmap[last.input[0]];w=weights[last.input[1]];b=weights[last.input[2]]
                    target=load(source/stage/'run'/(label+'_'+kind+'.expected.f32'),(104,2048))
                    actual=load(source/stage/'run'/(label+'_'+kind+'.output.f32'),(104,2048))
                    baseline=x@w.T+b;check=metric(baseline,target)
                    assert check['max_abs']<=1e-4 and check['mean_abs']<=1e-5 and check['relative_l2']<=1e-4
                    real=actual.astype(np.float64)-target.astype(np.float64);realnorm=float(np.linalg.norm(real))
                    def record(name,value,details):
                        fp=destination/(stage+'.'+label+'.'+kind+'.'+name+'.simulation.f32');value.astype('<f4').tofile(fp)
                        assert value.dtype==np.float32 and np.isfinite(value).all()
                        residual=value.astype(np.float64)-target.astype(np.float64);sn=float(np.linalg.norm(residual));dot=float(np.sum(residual*real))
                        rounding.append({'stage':stage,'case':label,'input_kind':kind,'variant':name,'details':details,'output_path':str(fp.relative_to(ROOT)),'output_sha256':sha(fp),'shape':list(value.shape),'dtype':'<f4',
                          'simulated_vs_cpu':metric(value,target),'real_npu_vs_same_cpu':metric(actual,target),
                          'simulated_vs_real_npu':metric(value,actual),
                          'residual_direction':{'cosine':dot/(sn*realnorm) if sn and realnorm else None,'simulated_over_real_l2':sn/realnorm if realnorm else None,'unexplained_over_real_l2':float(np.linalg.norm(real-residual))/realnorm if realnorm else None}})
                    record('mlp2-fp32',baseline,'Exact saved CPU GELU input; FP32 numpy BLAS output; all earlier nodes CPU; internal BLAS reduction order unspecified')
                    for name,xx,ww,bb,roundout in [('mlp2-input-bf16',bf(x),w,b,False),('mlp2-weight-bf16',x,bf(w),b,False),('mlp2-bias-bf16',x,w,bf(b),False),('mlp2-input-weight-bf16',bf(x),bf(w),b,False),('mlp2-output-bf16',x,w,b,True),('mlp2-input-weight-bias-output-bf16',bf(x),bf(w),bf(b),True)]:
                        y=xx@ww.T+bb
                        record(name,bf(y) if roundout else y,'Finite RNE at named boundaries; FP32 BLAS matmul and accumulation; no hardware accumulator emulation')
                    nsplit=np.concatenate([x@w[j:j+512].T+b[j:j+512] for j in range(0,w.shape[0],512)],axis=1)
                    record('mlp2-actual-N512-K1024-fp32',nsplit,'Actual deployment K=1024 is not split; four N=512 columns, concatenate only; FP32 BLAS')
                    # Full tail simulations preserve original post-LN + Erf GELU semantics; CPU nonlinear operator fragments are independent diagnostic sessions.
                    tail_input=load(source/stage/'run'/(label+'_'+kind+'.input.f32'),(104,1024))
                    def element_model(nodes,inname,outname,init):
                        g=h.make_graph(nodes,'cpu_nonlinear_diagnostic',[h.make_tensor_value_info(inname,onnx.TensorProto.FLOAT,[104,1024])],[h.make_tensor_value_info(outname,onnx.TensorProto.FLOAT,[104,1024])],init)
                        m=h.make_model(g,opset_imports=list(model.opset_import));m.ir_version=9
                        return session(m.SerializeToString())
                    lnparams=[p for p in model.graph.initializer if p.name in ln.input[1:]]
                    ns=element_model([ln],ln.input[0],ln.output[0],lnparams)
                    # GELU chain is all nodes strictly between first and last Gemm.
                    ni=list(model.graph.node);aidx=next(i for i,n in enumerate(ni) if n.output[0]==first.output[0]);bidx=next(i for i,n in enumerate(ni) if n.output[0]==last.output[0])
                    gelunodes=ni[aidx+1:bidx];used={name for n in gelunodes for name in n.input};inits=[p for p in model.graph.initializer if p.name in used]
                    gs=element_model(gelunodes,first.output[0],last.input[0],inits)
                    def fulltail(mode):
                        z=ns.run(None,{ln.input[0]:bf(tail_input) if mode in ('input-only','all-boundaries') else tail_input})[0]
                        if mode in ('all-boundaries','nonlinear-boundaries'):z=bf(z)
                        for li,n in enumerate((first,last)):
                            ww=weights[n.input[1]];bb=weights[n.input[2]]
                            if mode in ('weights-only','all-boundaries'):ww,bb=bf(ww),bf(bb)
                            if mode=='all-boundaries':z=bf(z)
                            z=z@ww.T+bb
                            if mode in ('all-boundaries','linear-output-only'):z=bf(z)
                            if li==0:
                                z=gs.run(None,{first.output[0]:z})[0]
                                if mode in ('all-boundaries','nonlinear-boundaries'):z=bf(z)
                        return z
                    for mode in ('fp32-baseline','input-only','weights-only','linear-output-only','nonlinear-boundaries','all-boundaries'):
                        y=fulltail(mode)
                        if mode=='fp32-baseline':
                            m=metric(y,target);assert m['max_abs']<=1e-4 and m['mean_abs']<=1e-5 and m['relative_l2']<=1e-4
                        record('fulltail-'+mode,y,'Post-LN and exact Erf GELU via CPUExecutionProvider fragments; linear FP32 BLAS; RNE at specified external boundaries; diagnostic, no original NPU internal taps')
                    del ns,gs
        durable(destination/(stage+'-semantic.json'),{'stage':stage,'source_model_sha256':sha(path),'original_model_unchanged':True,'providers':['CPUExecutionProvider'],'extra_outputs_change_optimization':True,'checks':semantic})
        del model,weights,results
    report={'schema_version':1,'status':'completed_cpu_node_and_rounding_counterfactuals','source_run':str(source.relative_to(ROOT)),
      'model_placement':'CPUExecutionProvider for diagnostic graphs; numpy FP32 BLAS for linear counterfactuals','additional_device_inference':False,
      'node_rows':node_rows,'rounding_rows':rounding,'arrays':files,'bf16_representability':bf16_stats,
      'limits':['No original deployed NPU intermediate outputs exist here; block23 FFN-down simulations compare to the whole visible block residual, projector simulations to the whole visible projector residual. Earlier CPU nodes and exact CPU residual skip are retained; no internal-node NPU error attribution.',
         'Adding diagnostic outputs can change CPU graph optimization; checked final outputs against saved CPU expected values.',
         'BF16 RNE models use FP32 BLAS products and reductions; accelerator internal accumulation and nonlinear approximations are not modeled.',
         'No simulated variant is a deployment graph result or compiler/runtime root cause.'],
      'numerical_acceptance':'pending; historical thresholds unchanged','quality_evaluated':False}
    durable(destination/'nodes-rounding.json',report)
    print(json.dumps({'status':report['status'],'nodes':len(node_rows),'rounding_rows':len(rounding)}))

def worker(directory,part):
    limits();before=model_processes();result={'status':'running','part':part}
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert available()>=16*GIB and not before
            policy={'memory_enforcement':'6GiB per-process address space; 4GiB sampled tree RSS','host_reserve_gib':8,'rss_stop_gib':4,'child_timeout_s':240}
            cpu=asset(load_config(),'npu_runtime_root')/'venv/bin/python'
            res=guarded([cpu,'-B',directory/'runner.py',part,directory],directory,policy)
            result.update(status='completed' if res['exit_code']==0 else 'failed',child_exit=res['exit_code'],remaining=res['remaining_processes'])
    except BaseException as exc:traceback.print_exc();result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        result.update(model_processes_before=before,model_processes_after=model_processes(),production_processes_unchanged=before==model_processes());durable(directory/'result.json',result)
    return 0 if result['status']=='completed' else 1

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('launch','worker','suffix','nodes','report'));p.add_argument('directory',nargs='?',type=Path);p.add_argument('--part',choices=('suffix','nodes','report'),default='suffix');a=p.parse_args()
    os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError(signum)
    signal.signal(signal.SIGTERM,interrupted)
    if a.action=='launch':
        assert available()>=16*GIB and not model_processes();tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        d=ROOT/'results/encoder-error'/(a.part+'-'+tag);d.mkdir(parents=True)
        shutil.copyfile(__file__,d/'runner.py');shutil.copyfile(ROOT/'experiments/encoder-error/counterfactual-plan.json',d/'plan.json')
        durable(d/'launch.json',{'source':str(DEFAULT_SOURCE),'source_result_sha256':sha(DEFAULT_SOURCE/'result.json'),'script_sha256':sha(d/'runner.py'),'plan_sha256':sha(d/'plan.json'),'part':a.part,
          'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'logical_cpus':2,'address_space_gib':6,'sampled_tree_rss_stop_gib':4,'startup_available_gib':16,'host_reserve_gib':8,'child_deadline_s':240,'outer_deadline_s':600})
        cmd=['env','PYTHONPATH='+str(ROOT/'scripts'),'OPENBLAS_NUM_THREADS=2','OMP_NUM_THREADS=2','MKL_NUM_THREADS=2','timeout','--signal=TERM','600s','python3','-B',d/'runner.py','worker',d,'--part',a.part]
        shell='cd '+shlex.quote(str(d))+' && exec '+shlex.join(list(map(str,cmd)))+' >controller.log 2>&1'
        subprocess.run(['tmux','-L','encoder-error-a','-f','/dev/null','new-session','-d','-s',a.part+'-'+tag,shell],check=True);print(d)
    elif a.action=='worker':return worker(a.directory.resolve(),a.part)
    else:
        d=a.directory.resolve();source=Path(read(d/'launch.json')['source'])
        if a.action=='report':
            from summarize_encoder_error import summarize
            return summarize(d)
        return suffix(source,d) if a.action=='suffix' else nodes(source,d)
if __name__=='__main__':sys.exit(main())
