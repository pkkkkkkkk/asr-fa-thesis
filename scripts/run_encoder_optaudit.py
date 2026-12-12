"""Bounded independent saved-evidence audit; no model or accelerator inference."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import uuid

GIB=1024**3


def configure_paths(root):
    sys.path.append(str(root/"scripts"))


def compute(args):
    from audit_encoder_diagnostics import durable,require,sha
    from audit_encoder_optaudit import frontend_saved_evidence,package_saved_evidence,optcall_saved_evidence
    root,target=args.root,args.directory;private=target/"private";private.mkdir(mode=0o700,exist_ok=True)
    plan=json.loads((target/"plan.json").read_text())
    policy=json.loads((root/"configs/encoder-npu-policy.json").read_text())
    require(policy["vs_m2_fp32"]==plan["historical_synthetic_gate"]["vs_m2_fp32"],"historical synthetic gate changed")
    require(len(args.front_run)==len(args.call_run)==2 and args.selected_call_run in args.call_run,"two frozen candidates and one selected measured run")
    summary={"schema_version":1,"status":"running","plan_sha256":sha(target/"plan.json"),
        "baseline_commit":plan["baseline_commit"],"additional_model_inference_during_audit":False,
        "numerical_acceptance":"pending","recognition_quality_evaluated":False,
        "development_set_promotes_candidate_to_production":False}
    fronts=[]
    for directory in args.front_run:
        fronts.append(frontend_saved_evidence(root,directory,private))
        durable(target/"progress.json",{"completed_frontend_screens":len(fronts)})
    summary["frontend_screens"]=fronts
    packages=[];cache={}
    for directory in args.call_run:
        packages.append(package_saved_evidence(root,directory,private,cache))
        durable(target/"progress.json",{"completed_frontend_screens":len(fronts),"completed_package_audits":len(packages)})
    summary["package_audits"]=packages
    calls=[]
    for directory in args.call_run:
        calls.append(optcall_saved_evidence(root,directory,private,directory==args.selected_call_run))
    summary["complete_encoder_candidates"]=calls
    selected=next(row for row in calls if row["formal_measurement_performed"])
    new_front_calls=sum(384*(1 if row["old_results_reused_without_new_calls"] else 2) for row in fronts)
    full_windows=sum(row["functional_window_forwards"]+row.get("formal_including_first_warmup_window_forwards",0) for row in calls)
    full_xrt=sum(row["functional_xrt_completed"]+row.get("formal_including_first_warmup_xrt_completed",0) for row in calls)
    require(new_front_calls==1152 and full_windows==184 and full_xrt==5746,"stage scope or duplicate historical calls")
    summary.update(status="passed_independent_frontend_optimization_saved_evidence_audit",
        selected_complete_run=selected["source_run"],new_frontend_100frame_calls_and_xrt=1152,
        new_complete_encoder_window_calls=184,new_complete_encoder_xrt_completed=5746,
        reporting_tie_scope="C plan uses abs1e-12/rel1e-9 for reporting ties; B's earlier frozen exact-equality plan is retained. Actual pair directions are disclosed without changing historical acceptance gates.",
        selection_scope="Two candidates screened on the same fixed development recordings; only selected in120/out120 received formal baseline/candidate AB/BA. No production default switch or held-out acceptance.",
        proposed_interpretation="Retain the measured faster experimental candidate and original default deployment. Report batch means, all worsening counts, worst max abs and descriptive recording-unit confidence intervals; no quality acceptance.")
    durable(target/"summary.json",summary)


def worker(args):
    from audit_encoder_diagnostics import durable,require,available,supervise
    from run_encoder_real_profile import LOCK,model_processes
    before=model_processes();state={"status":"waiting_for_lock","additional_inference":False}
    durable(args.directory/"result.json",state)
    try:
        with LOCK.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require(not before and available()>=16*GIB,"startup resources/model processes")
            cpu=args.root.parent/"fa-npu/venv/bin/python"
            command=[cpu,"-B",Path(__file__).resolve(),"compute","--root",args.root,"--directory",args.directory]
            for directory in args.front_run:command += ["--front-run",directory]
            for directory in args.call_run:command += ["--call-run",directory]
            command += ["--selected-call-run",args.selected_call_run]
            outcome=supervise(command,args.directory)
            require(outcome["exit_code"]==0,"CPU evidence audit failed")
            state.update(status="completed",child_exit_code=0)
    except BaseException as error:
        state.update(status="failed",error=type(error).__name__+": "+str(error))
    finally:
        after=model_processes();state.update(services_before=before,services_after=after,services_unchanged=before==after)
        durable(args.directory/"result.json",state)
    return 0 if state["status"]=="completed" and state["services_unchanged"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("launch","worker","compute"))
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--directory",type=Path)
    parser.add_argument("--front-run",type=Path,action="append",default=[])
    parser.add_argument("--call-run",type=Path,action="append",default=[])
    parser.add_argument("--selected-call-run",type=Path,required=True)
    args=parser.parse_args();args.root=args.root.resolve()
    args.front_run=[path.resolve() for path in args.front_run];args.call_run=[path.resolve() for path in args.call_run]
    args.selected_call_run=args.selected_call_run.resolve()
    if args.directory:args.directory=args.directory.resolve()
    configure_paths(args.root);os.umask(0o077)
    def interrupted(signum,frame):raise InterruptedError("TERM received")
    signal.signal(signal.SIGTERM,interrupted)
    if args.action!="launch":
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:2])
        resource.setrlimit(resource.RLIMIT_AS,(6*GIB,6*GIB));resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        return worker(args) if args.action=="worker" else compute(args)
    from audit_encoder_diagnostics import require,available,durable,sha
    require(available()>=16*GIB,"startup host available below 16GiB")
    require(len(args.front_run)==len(args.call_run)==2,"two frontend and complete candidates required")
    for directory in [*args.front_run,*args.call_run]:require(directory.is_relative_to(args.root/"results"),"source outside server results")
    tag=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:6]
    target=args.root/"results/encoder-optaudit"/tag;code=target/"code";code.mkdir(parents=True,mode=0o700)
    names=["run_encoder_optaudit.py","audit_encoder_optaudit.py","encoder_optaudit_stats.py","check_encoder_optaudit.py","audit_encoder_diagnostics.py"]
    for name in names:shutil.copyfile(args.root/"scripts"/name,code/name)
    shutil.copyfile(args.root/"experiments/encoder-optaudit/plan.json",target/"plan.json")
    command=["/usr/bin/timeout","--signal=TERM","600s","/usr/bin/env","PYTHONDONTWRITEBYTECODE=1","PYTHONPATH="+str(args.root/"scripts"),
             "OPENBLAS_NUM_THREADS=2","OMP_NUM_THREADS=2","MKL_NUM_THREADS=2",sys.executable,"-B",code/"run_encoder_optaudit.py","worker","--root",args.root,"--directory",target]
    for directory in args.front_run:command += ["--front-run",directory]
    for directory in args.call_run:command += ["--call-run",directory]
    command += ["--selected-call-run",args.selected_call_run]
    durable(target/"launch.json",{"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=args.root,text=True).strip(),
        "code_sha256":{name:sha(code/name) for name in names},"plan_sha256":sha(target/"plan.json"),
        "front_runs":list(map(str,args.front_run)),"call_runs":list(map(str,args.call_run)),"selected_call_run":str(args.selected_call_run),
        "cpu_only":True,"logical_cpus":2,"address_space_gib":6,"sampled_tree_rss_stop_gib":4,"startup_available_gib":16,"host_reserve_gib":8,"child_deadline_s":300,"outer_deadline_s":600})
    shell="cd "+shlex.quote(str(args.root))+" && exec "+shlex.join(list(map(str,command)))+" >"+shlex.quote(str(target/"controller.log"))+" 2>&1"
    subprocess.run(["tmux","-L","asr-encoder-optaudit","-f","/dev/null","new-session","-d","-s","audit-"+tag.lower(),shell],check=True)
    print(json.dumps({"status":"launched","directory":str(target)}))
    return 0


if __name__=="__main__":raise SystemExit(main())
