"""Schedule V2 calibration, measured production arrays and bounded recovery on Slurm."""
import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .calibration import scientific_source
from .models import atomic_json, claim, cleanup, fetch, lease, lock, read, registry_revision


def positive(s):
    n=int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    for name in ["submit","pipeline"]:
        q=sub.add_parser(name)
        q.add_argument("--root",type=Path,default=Path.cwd())
        q.add_argument("--repo-id",required=True)
        q.add_argument("--python",default=sys.executable,help="Existing model interpreter")
        q.add_argument("--data-python",help="Interpreter with pyarrow for consolidation")
        q.add_argument("--fetch-python",help="Interpreter with huggingface_hub")
        q.add_argument("--campaign",default="main")
        q.add_argument("--revision")
        q.add_argument("--afterok",help="Colon-separated Slurm job IDs")
        q.add_argument("--partition",default="short-simple")
        q.add_argument("--qos",default="simple")
        q.add_argument("--node",help="Equivalent node list, for untyped GPU GRES")
        q.add_argument("--gpus",type=positive,default=1)
        q.add_argument("--cpus",type=positive,default=4)
        q.add_argument("--mem",default="24G")
        q.add_argument("--time",default="04:00:00")
        q.add_argument("--cpu-partition",default="short-simple",help="CPU consolidation/control partition")
        q.add_argument("--fetch-partition",default="install",help="CPU partition with network egress")
        q.add_argument("--fetch-time",default="00:30:00")
        q.add_argument("--concurrency",type=positive,default=1,help="Quota-checked limit for independent replicas of this model")
        q.add_argument("--campaign-gpus",type=positive,help="Maximum GPUs concurrently reserved by this campaign across arrays")
        q.add_argument("--benchmark-batches",default="1,2",help="Comma separated candidate batch sizes")
        q.add_argument("--repeats",type=positive,default=3)
        q.add_argument("--dtype",choices=["auto","bfloat16","float16"],default="auto")
        q.add_argument("--attention",choices=["eager","sdpa","flash_attention_2"])
        q.add_argument("--cpu-offload-gib",type=positive,help="Explicit single-node CPU allowance for weight offload")
        q.add_argument("--gpu-weight-gib",type=positive,help="Paired per-GPU weight allowance for CPU offload")
        q.add_argument("--max-batch-tokens",type=int,default=0,help="One shared visual/text estimate budget per batch")
        q.add_argument("--trust-remote-code",action="store_true",help="Use the pinned snapshot official modeling/processing code")
        q.add_argument("--max-new-tokens",type=positive,default=48)
        q.add_argument("--reserve-gib",type=float,default=2)
        q.add_argument("--quota-free-gib",type=float)
        q.add_argument("--retain-weights",action="store_true")
        q.add_argument("--next-repo-id",help="Prefetch one next snapshot while production is running")
        q.add_argument("--dry-run",action="store_true")
        q.add_argument("--wait-seconds",type=int,default=0,help="Maximum retry time in the login process while waiting for immediate GPU capacity")
        q.add_argument("--retry",action="store_true",help="Retry a terminal, unsuccessful submission")
        if name=="submit":
            q.add_argument("--stage",choices=["fetch","smoke","bench","production","reconcile"],required=True)
    q=sub.add_parser("execute")
    q.add_argument("--spec",type=Path,required=True)
    q=sub.add_parser("status")
    q.add_argument("--root",type=Path,default=Path.cwd())
    q.add_argument("--campaign",default="main")
    return p


def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()


def catalog_model(root,repo):
    return next(m for m in read(root/"data/catalog.json") if m["repo_id"]==repo)


def base(root, spec):
    return root/"runs"/spec["campaign"]/spec["slug"]


def paths_for(root,s):
    out=base(root,s)
    calibration=out
    if s.get("hardware_trial"):
        from .topology import path_for
        calibration=path_for(root,s,s["hardware_trial"])
    return calibration/"smoke",calibration/"bench",out/"production",out/"validated"


def profile_inputs(s):
    return {k:s.get(k) for k in ["repo_id","python","dtype","attention","gpus","max_new_tokens","max_batch_tokens","trust_remote_code","revision","cpu_offload_gib","gpu_weight_gib"]}


def scientific_inputs(root,cfg):
    return {
        "profile":profile_inputs(cfg),
        "dataset_sha256":read(root/"data/manifest.json")["dataset_sha256"],
        "sources":{name:hashlib.sha256(scientific_source(name,root).read_bytes()).hexdigest() for name in ("adapters.py","worker.py")},
    }


def hardware(python):
    code=("import json,torch;print(json.dumps({'gpus':sorted([(torch.cuda.get_device_name(i),"
          "torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]),"
          "'torch':str(torch.__version__),'cuda':torch.version.cuda}))")
    return json.loads(subprocess.check_output([python,"-c",code],text=True))


def worker(s,snapshot,mode,items,output,batch,extra=()):
    cmd=[s["python"],"-m","v2.worker","--mode",mode,"--snapshot",str(snapshot),"--items",str(items),
         "--images",str(Path(s["root"])/"data/images"),"--out",str(output),"--batch-size",str(batch),
         "--model-id",s["repo_id"],"--revision",s["revision"],"--dtype",s["dtype"],
         "--max-new-tokens",str(s["max_new_tokens"]),"--max-batch-tokens",str(s["max_batch_tokens"]),
         "--device-map","balanced" if s["gpus"]>1 else "single",*extra]
    if s.get("cpu_offload_gib"):
        cmd.extend(["--cpu-offload-gib",str(s["cpu_offload_gib"]),"--gpu-weight-gib",str(s["gpu_weight_gib"])])
    if s.get("trust_remote_code"):
        cmd.append("--trust-remote-code")
    if s.get("attention"):
        cmd.extend(["--attention",s["attention"]])
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    # Forward the pre-walltime warning so the worker can finish its current journal block.
    started = time.time()
    clock_path = output / ("clock-" + uuid.uuid4().hex + ".json")
    clock = dict(started=started, job=os.environ.get("SLURM_JOB_ID"), mode=mode,
                 repo_id=s["repo_id"], revision=s["revision"], batch_size=batch)
    release = Path(s["root"])/"profiles/release-current.json"
    if release.is_file():
        clock["release"] = read(release)["release"]
    atomic_json(clock_path, clock)
    proc=subprocess.Popen(cmd,cwd=s["root"],env=env)
    old=signal.signal(signal.SIGUSR1,lambda sig,_: proc.send_signal(sig) if proc.poll() is None else None)
    try:
        code = proc.wait()
        atomic_json(clock_path, {**clock, "finished": time.time(), "returncode": code})
        return code
    finally:
        signal.signal(signal.SIGUSR1,old)


def batch_search_stop(candidates, batch, code, metrics):
    if batch==1:
        return None
    if code==86 or metrics.get("oom_reductions"):
        return "CUDA memory limit at candidate batch"
    if not metrics.get("parity_passed"):
        return "candidate did not reproduce the serial reference"
    if len(candidates)>=3:
        a,b,c=(entry["rate"] for entry in candidates[-3:])
        if b<1.05*a and c<1.05*b:
            return "two consecutive batch increases improved throughput by less than 5 percent"
    return None


def run_gpu(s,root):
    smoke,bench,prod,_=paths_for(root,s)
    cfg=dict(s)
    stage=s["stage"]
    with lease(root,s["repo_id"]) as m:
        if s.get("revision") and s["revision"] != m["revision"]:
            raise ValueError("Snapshot changed")
        cfg["revision"]=m["revision"]
        snapshot=root/m["snapshot"]
        if stage=="smoke":
            return worker(cfg,snapshot,"smoke",root/"data/smoke.jsonl",smoke,1)
        if stage=="bench":
            if not (smoke/"complete.json").is_file():
                raise ValueError("Run and validate smoke before benchmark")
            machine=hardware(cfg["python"])
            candidates=[]
            reference=bench/"batch-001"/"predictions.jsonl"
            separate_reference=cfg["dtype"]!="auto" or cfg["attention"] is not None
            if separate_reference:
                point=bench/"native-reference"
                native={**cfg,"dtype":"auto","attention":None}
                native_rc=worker(native,snapshot,"benchmark",root/"data/benchmark.jsonl",point,1)
                if native_rc==86:return native_rc
                if native_rc!=0:
                    raise RuntimeError("Native dtype/attention single-item reference failed")
                reference=point/"predictions.jsonl"
            tested=[]
            stop_reason=None
            for batch in sorted(set([1]+s["batches"])):
                point=bench/f"batch-{batch:03d}"
                extra=["--repeats",str(s["repeats"])]
                if batch!=1 or separate_reference:
                    extra+=["--reference",str(reference)]
                rc=worker(cfg,snapshot,"benchmark",root/"data/benchmark.jsonl",point,batch,extra)
                metrics=read(point/"metrics.json") if (point/"metrics.json").is_file() else {}
                tested.append({"batch_size":batch, "exit":rc, "parity_passed":metrics.get("parity_passed")})
                if rc==0:
                    if metrics.get("parity_passed") and not metrics.get("oom_reductions") and metrics.get("throughput_questions_s",0)>0:
                        candidates.append({"batch_size":batch,"rate":metrics["throughput_questions_s"],"metrics":str((point/"metrics.json").relative_to(root))})
                if batch==1 and rc==86:return rc
                if batch==1 and not candidates:
                    raise RuntimeError(f"Reference benchmark failed (exit {rc})")
                if s.get("adaptive_batches"):
                    if rc not in (0,86) and metrics.get("parity_passed") is not False:
                        return rc
                    stop_reason=batch_search_stop(candidates,batch,rc,metrics)
                    if stop_reason:
                        break
            best=max(candidates,key=lambda c:c["rate"])
            selected=min((c for c in candidates if c["rate"]>=0.95*best["rate"]),key=lambda c:c["batch_size"])
            atomic_json(bench/"profile.json",{"inputs":scientific_inputs(root,cfg),"machine":machine,"candidates":candidates,"selected":selected,
                       "projected_single_replica_inference_seconds":58607/selected["rate"],"measured_replicas":1,"batch_search":{"tested":tested,"reason":stop_reason or "end of grid"}})
            return 0
        profile=read(bench/"profile.json")
        if profile["inputs"]!=scientific_inputs(root,cfg) or profile["machine"]!=hardware(cfg["python"]):
            raise RuntimeError("Production stack differs from calibrated profile")
        idx=int(os.environ["SLURM_ARRAY_TASK_ID"])
        shard=f"{idx:05d}"
        return worker(cfg,snapshot,"production",root/f"data/shards/{shard}.jsonl",prod/shard,profile["selected"]["batch_size"],
                      ["--verified-batches",",".join(str(c["batch_size"]) for c in profile["candidates"])])


def missing_shards(root,s):
    _,_,prod,_=paths_for(root,s)
    return [int(p.stem) for p in sorted((root/"data/shards").glob("*.jsonl")) if not (prod/p.stem/"complete.json").is_file()]


def execute(specfile):
    s=read(specfile)
    root=Path(s["root"])
    if s["stage"]=="fetch":
        fetch(root,s["repo_id"],s.get("revision"),reserve_gib=s["reserve_gib"],quota_free_gib=s["quota_free_gib"])
        return 0
    if s["stage"] in ["smoke","bench","production"]:
        import torch
        from .dispatch import require_allocation, no_offload
        no_offload(s)
        require_allocation(torch,gpu_count=s["gpus"])
        return run_gpu(s,root)
    missing=missing_shards(root,s)
    if missing:
        print(f"Outstanding shards: {missing}. Resume from the login dispatcher.",flush=True)
        return 75
    _,_,prod,out=paths_for(root,s)
    subprocess.run([s["data_python"],"-m","v2.storage","consolidate","--predictions",str(prod),"--out",str(out),"--model",s["slug"],"--data",str(root/"data")],cwd=root,check=True)
    if not s["retain_weights"]:
        cleanup(root,s["repo_id"],out/"complete.json",s["slug"])
    return 0


def command(root,s,tag,specfile):
    stage=s["stage"]
    gpu=stage in ["smoke","bench","production"]
    partition=s["partition"] if gpu else (s["fetch_partition"] if stage=="fetch" else s["cpu_partition"])
    qos=s["qos"] if gpu else ("complex" if partition.endswith("complex") else "simple")
    time_limit=s["time"] if gpu else (s["fetch_time"] if stage=="fetch" else "01:00:00")
    cmd=["sbatch","--parsable","--requeue","--kill-on-invalid-dep=yes",f"--chdir={root}",f"--job-name={tag}",
         f"--partition={partition}",f"--qos={qos}",f"--time={time_limit}",f"--cpus-per-task={s['cpus'] if gpu else 2}",
         f"--mem={s['mem'] if gpu else ('12G' if stage=='reconcile' else '4G')}",f"--output={root}/logs/%x-%A_%a.out"]
    if gpu:
        cmd.extend([f"--gres=gpu:{s['gpus']}","--signal=B:USR1@120"])
        if s["node"]:
            cmd.append(f"--nodelist={s['node']}")
    if stage=="production":
        ids=s["indices"]
        if not ids:
            raise ValueError("Empty production shard list")
        expression=f"{ids[0]}-{ids[-1]}" if len(ids)>1 and ids==list(range(ids[0],ids[-1]+1)) else ",".join(map(str,ids))
        cmd.append(f"--array={expression}%{s['concurrency']}")
    for dep in ("afterany","afterok"):
        if s.get(dep):
            if not re.fullmatch(r"[0-9]+(:[0-9]+)*",s[dep]):
                raise ValueError("Invalid dependency IDs")
            cmd.append(f"--dependency={dep}:{s[dep]}")
            break
    control=s["fetch_python"] if stage=="fetch" else (s["data_python"] if stage=="reconcile" else s["python"])
    return cmd+[str(root/"scripts/slurm_v2.sh"),str(root),control,str(specfile)]


def lookup(tag):
    # Empty accounting results alone are not proof that a submission never reached Slurm.
    result=subprocess.run(["squeue","-h","-u",os.environ.get("USER",""),"-n",tag,"-o","%i|%T"],text=True,capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    jobs=[line.split("|",1) for line in result.stdout.splitlines() if "|" in line]
    if jobs:
        return [jobs[0][0].split("_")[0],jobs[0][1]]
    return None


def terminal_failure(job):
    r=subprocess.run(["scontrol","show","job",str(job),"-o"],text=True,capture_output=True)
    match=re.search(r"\bJobState=(\w+)",r.stdout)
    if match:
        return match.group(1) in {"FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","BOOT_FAIL","PREEMPTED","DEADLINE"}
    return False


def campaign_allocation(folder, wanted, cap, dependencies):
    """Reserve logical GPU lanes. A dependent job may reuse its predecessor's lanes."""
    if not cap or not wanted:
        return [], []
    if wanted>cap:
        raise ValueError(f"Stage requests up to {wanted} GPUs; campaign limit is {cap}")
    records={}
    parents={}
    for path in folder.glob("*.job.json"):
        data=read(path)
        specpath=path.with_name(path.name.replace(".job.json",".spec.json"))
        spec=read(specpath) if specpath.exists() else {}
        explicit=[j for mode in ("afterok","afterany") for j in (spec.get(mode) or "").split(":") if j]
        for attempt in data["attempts"]:
            job=attempt.get("job_id")
            if job:
                records[job]=attempt
                parents[job]=explicit+attempt.get("wait_for_gpu_budget",[])
    if not records:
        return list(range(wanted)), []
    r=subprocess.run(["squeue","-u",os.environ.get("USER",""),"-h","-o","%i"],capture_output=True,text=True,check=True)
    active={row.split("_")[0].strip() for row in r.stdout.splitlines()}
    ancestors=set()
    todo=list(dependencies)
    while todo:
        job=todo.pop()
        if job not in ancestors:
            ancestors.add(job)
            todo.extend(parents.get(job,[]))
    # New records encode the exact occupied lane IDs. Legacy records are charged conservatively:
    # their lane was not recorded, so a leaf can start after all overlapping legacy jobs finish.
    heads=[set() for _ in range(cap)]
    for job,rec in sorted(records.items(),key=lambda item:item[1].get("time",0)):
        if job not in active or not rec.get("gpu_slots"):
            continue
        lanes=rec.get("gpu_lanes")
        if lanes is None or len(lanes)!=rec["gpu_slots"] or any(i<0 or i>=cap for i in lanes):
            lanes=sorted(range(cap),key=lambda i:len(heads[i]))[:rec["gpu_slots"]]
            for lane in lanes:
                heads[lane].add(job)
        else:
            for lane in lanes:
                heads[lane]={job}
    def priority(i):
        # First choice: lanes already ordered by an explicit predecessor. Second: free lanes.
        jobs=heads[i]
        if jobs and jobs.issubset(ancestors):
            return 0,0,i
        if not jobs:
            return 1,0,i
        return 2,max(records[j].get("time",0) for j in jobs),i
    selected=sorted(range(cap),key=priority)[:wanted]
    waiting=sorted({j for lane in selected for j in heads[lane] if j not in ancestors})
    return selected,waiting


def enqueue(root,s,dry=False,retry=False):
    if s["stage"] in ("smoke","bench","production","scaling","calibrate"):
        raise RuntimeError("GPU work must use the immediate dispatcher")
    if not re.fullmatch(r"[A-Za-z0-9._-]+",s["campaign"]) or s["campaign"] in (".",".."):
        raise ValueError("Invalid campaign name")
    # Include the resolved profile and dependencies in the ID; compare full specs on ledger reuse.
    key=digest(s)[:20]
    tag="v2-"+s["stage"][:4]+"-"+key[:12]
    folder=root/"manifests"/"submissions"/s["campaign"]
    sp=folder/(key+".spec.json")
    record=folder/(key+".job.json")
    cmd=command(root,s,tag,sp)
    if dry:
        print(shlex.join(cmd))
        return "100"
    (root/"logs").mkdir(parents=True,exist_ok=True)
    # Serialize admission for distinct arrays as well as duplicate submissions.
    with lock(folder/"submit.lock"):
        history=read(record) if record.exists() else {"attempts":[]}
        if history["attempts"]:
            prev=history["attempts"][-1]
            job=prev.get("job_id")
            if not job and prev.get("rejected") and retry and len(history["attempts"])<3:
                job=None
            elif not job:
                recovered=lookup(tag)
                if not recovered:
                    raise RuntimeError(f"Submission outcome unknown for {tag}; reconcile job history before retry")
                job=recovered[0]
                prev["job_id"]=job
                atomic_json(record,history)
            if job and (not retry or not terminal_failure(job)):
                return job
            if len(history["attempts"])>=3:
                raise RuntimeError("Submission retry limit exceeded")
        if s["stage"] in ("smoke","bench","production"):
            claim(root,s["repo_id"],s["campaign"])
        atomic_json(sp,s)
        slots=0
        if s["stage"] in ("smoke","bench","production"):
            slots=s["gpus"]*(min(len(s["indices"]),s["concurrency"]) if s["stage"]=="production" else 1)
        parents=[j for mode in ("afterok","afterany") for j in (s.get(mode) or "").split(":") if j]
        lanes,barrier=campaign_allocation(folder,slots,s.get("campaign_gpus"),parents)
        if barrier:
            dep="afterany:"+":".join(barrier)
            position=next((i for i,arg in enumerate(cmd) if arg.startswith("--dependency=")),None)
            if position is not None:
                cmd[position]+=","+dep
            else:
                cmd.insert(1,"--dependency="+dep)
        attempt={"time":time.time(),"job_name":tag,"gpu_slots":slots,"gpu_lanes":lanes,"wait_for_gpu_budget":barrier}
        history["attempts"].append(attempt)
        atomic_json(record,history)
        result=subprocess.run(cmd,cwd=root,capture_output=True,text=True)
        if result.returncode:
            attempt["error"]=result.stderr.strip()
            attempt["rejected"]=("Batch job submission failed" in result.stderr)
            atomic_json(record,history)
            raise RuntimeError(result.stderr or f"sbatch returned {result.returncode}")
        job=result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch output for {tag}: {result.stdout!r}")
        attempt["job_id"]=job
        atomic_json(record,history)
        return job


def schedule(a):
    root=a.root.resolve()
    if a.cpu_offload_gib or a.gpu_weight_gib:
        raise ValueError('Offload is forbidden for this GPU-only campaign')
    if a.wait_seconds<0:raise ValueError('Negative dispatch deadline')
    a.revision=registry_revision(root,a.repo_id,a.revision)
    s={**vars(a),"root":str(root),"python":str(Path(a.python).absolute()),
       "data_python":str(Path(a.data_python or a.python).absolute()),"fetch_python":str(Path(a.fetch_python or a.python).absolute()),
       "slug":catalog_model(root,a.repo_id)["slug"]}
    for k in ("dry_run","retry","action","wait_seconds"):
        s.pop(k,None)
    batches=[int(x) for x in s.pop("benchmark_batches").split(",")]
    if not batches or min(batches)<1 or a.max_batch_tokens<0 or a.reserve_gib<0 or (a.quota_free_gib is not None and a.quota_free_gib<0):
        raise ValueError("Invalid batch or storage budget")
    s["batches"]=sorted(set(batches))
    def submit(stage,spec):
        j=enqueue(root,{**spec,"stage":stage},a.dry_run,a.retry)
        print(f"{stage}: {j}",flush=True)
        return j
    from .dispatch import GPU_STAGES, stage_ready, supervise
    stage="calibrate" if a.action=="pipeline" else a.stage
    if stage in GPU_STAGES:
        gpu_spec={**s,"stage":stage}
        if a.dry_run:
            print(f"srun --immediate=1 --gres=gpu:{s['gpus']} stage={stage} (resource discovery on dispatch)")
            return 0
        import socket
        if not re.fullmatch(r"slurm-client[12]",socket.gethostname().split(".")[0]) or os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Run GPU admission on an Apuana login node")
        if a.action=="pipeline" and not stage_ready(root,gpu_spec)[0]:
            submit("fetch",s)
        if stage=="production" and s.get("next_repo_id"):
            nxt=s["next_repo_id"]
            submit("fetch",{**s,"repo_id":nxt,"slug":catalog_model(root,nxt)["slug"],
                            "revision":registry_revision(root,nxt),"afterok":None,"next_repo_id":None})
        rc=supervise(root,gpu_spec,a.wait_seconds)
        if stage=="production" and rc==0 and not missing_shards(root,s):
            submit("reconcile",{**s,"afterok":None,"afterany":None})
        return rc
    submit(stage,s)
    return 0


def main():
    a=cli().parse_args()
    if a.action=="execute":
        raise SystemExit(execute(a.spec))
    if a.action=="status":
        for p in sorted((a.root/"manifests/submissions"/a.campaign).glob("*.job.json")):
            rec=read(p)["attempts"][-1]
            job=rec.get("job_id")
            if job:
                current=lookup(rec["job_name"])
                if current:
                    rec["state"]=current[1]
                else:
                    r=subprocess.run(["scontrol","show","job",job,"-o"],capture_output=True,text=True)
                    state=re.search(r"\bJobState=(\w+)",r.stdout)
                    rec["state"]=state.group(1) if state else "not retained by controller"
            print(json.dumps(rec,ensure_ascii=False))
        return
    raise SystemExit(schedule(a))


if __name__=="__main__":
    main()
