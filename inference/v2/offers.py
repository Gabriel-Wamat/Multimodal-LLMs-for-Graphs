"""Optional neutral batch admission for clusters without sbatch --immediate.

Normal dispatch uses srun --immediate. No offer is submitted without explicit opt-in.
"""
import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from datetime import datetime, timedelta
import os
import pwd
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from . import dispatch, mailbox
from .models import atomic_json, lock, read

IDLE_SECONDS = 8
WATCHDOG_SECONDS = 35


def exec_cmd(cmd, seconds=4):
    return subprocess.run(cmd,capture_output=True,text=True,timeout=seconds)


def slurm_job(job):
    r=exec_cmd(["scontrol","show","job",str(job),"-o"])
    return dispatch.fields(r.stdout) if r.returncode==0 else {}


def named_jobs(tag):
    r=exec_cmd(["squeue","-h","-u",pwd.getpwuid(os.getuid()).pw_name,"-n",tag,"-o","%i|%j|%T"])
    if r.returncode:
        raise RuntimeError(r.stderr)
    rows=[]
    for line in r.stdout.splitlines():
        fields=line.split("|")
        if len(fields)==3 and fields[0].isdigit() and fields[1]==tag:
            rows.append((fields[0],fields[2]))
    return rows


def cancel_pending(tag,job=None):
    if not re.fullmatch(r"v2-off-[0-9a-f]{16}",tag):
        raise ValueError("Unsafe neutral job label")
    args=["scancel","--state=PENDING","--user="+pwd.getpwuid(os.getuid()).pw_name,"--name="+tag]
    if job is not None:
        if not str(job).isdigit(): raise ValueError("Invalid Slurm job ID")
        args.append(str(job))
    return exec_cmd(args).returncode


def running(job,tag,node):
    info=slurm_job(job)
    return (info.get("JobState")=="RUNNING" and info.get("JobName")==tag and info.get("NodeList")==node
            and info.get("UserId","").split("(")[0]==pwd.getpwuid(os.getuid()).pw_name
            and dispatch.gres_count(info.get("AllocTRES") or info.get("TRES",""))>0)


EVENTS = {"watchdog":"watchdog","rejected":"watchdog","closed":"controller","assignment":"controller",
          "go":"controller","running":"compute","ready":"compute","accepted":"compute","finished":"compute"}


def prepare(folder):
    for name in set(EVENTS.values()):
        mailbox.create(folder/(name+".ndjson"))


def event(folder,name):
    return mailbox.state(folder/(EVENTS[name]+".ndjson")).get(name)


def announce(folder,name,value):
    # Every file has a single writer across NFS clients. Named JSON files are audit mirrors only.
    mailbox.put(folder/(EVENTS[name]+".ndjson"),name,value)
    atomic_json(folder/(name+".json"),value)


def controller_alive(folder):
    try:
        with lock(folder/"owner.lock",blocking=False):
            return False
    except BlockingIOError:
        return True


def watchdog(folder):
    tag=folder.name
    expires=time.monotonic()+WATCHDOG_SECONDS
    announce(folder,"watchdog",{"pid":os.getpid()})
    while time.monotonic()<expires and not event(folder,"accepted"):
        if event(folder,"closed"):
            cancel_pending(tag)
            return 0
        try:
            for job,state in named_jobs(tag):
                if state=="PENDING":
                    cancel_pending(tag,job)
                    announce(folder,"rejected",{"job":job,"state":"PENDING","time":time.time()})
                    # Keep guarding a delayed scheduler response even if parent disconnected.
                    continue
                if state=="RUNNING" and not controller_alive(folder):
                    return 0
        except (OSError,RuntimeError,subprocess.TimeoutExpired):
            try:
                cancel_pending(tag)
            except (OSError,subprocess.TimeoutExpired):
                pass
        time.sleep(.15)
    if not event(folder,"accepted"):
        cancel_pending(tag)
    return 0


def await_assignment(folder):
    tag=folder.name
    job=os.environ["SLURM_JOB_ID"]
    node=socket.gethostname().split(".")[0]
    if os.environ.get("SLURM_JOB_NAME")!=tag or not re.fullmatch("cluster-node[0-9]+",node):
        raise RuntimeError("Expected the neutral Slurm job on a compute host")
    challenge=uuid4().hex
    announce(folder,"running",{"job":job,"node":node,"challenge":challenge})
    end=time.monotonic()+IDLE_SECONDS
    token=None
    while time.monotonic()<end:
        if event(folder,"closed") or event(folder,"rejected"): return None
        task=event(folder,"assignment")
        if task and task.get("job")==job and task.get("challenge")==challenge:
            if token is None:
                if not running(job,tag,node):return None
                token=uuid4().hex
                announce(folder,"ready",{"job":job,"token":token})
            approval=event(folder,"go")
            if approval and approval=={"job":job,"token":token} and running(job,tag,node):
                announce(folder,"accepted",{"job":job,"node":node,"time":time.time()})
                return task
        time.sleep(.08)
    return None


STEP_START_SECONDS = 6.0


def step_enabled(root,node):
    policy=root/"manifests/fleet/neutral-offers.json"
    if not policy.is_file():return False
    config=read(policy)
    allowed=config.get("native_step_nodes",[])
    if not isinstance(allowed,list) or any(not isinstance(n,str) or not re.fullmatch(r"cluster-node[0-9]+",n) for n in allowed):
        raise ValueError("native_step_nodes must be an explicit list of Apuana compute nodes")
    return config.get("enabled") is True and node in allowed


def model_command(root,folder,spec):
    return ["bash",str(root/"scripts/despacho_gpu.sh"),str(root),spec["python"],str(folder/"node-work.json")]


@contextmanager
def relay_signals(proc):
    old={}
    def relay(sig,frame):
        if proc.poll() is None:proc.send_signal(sig)
    for sig in (signal.SIGUSR1,signal.SIGTERM):
        old[sig]=signal.signal(sig,relay)
    try:
        yield
    finally:
        for sig,handler in old.items():signal.signal(sig,handler)


def step_body(root,folder,job,node):
    # A numeric step ID is required. The batch/extern process and any other allocation
    # cannot publish a ready step or execute the model. CUDA visibility is Slurm's decision.
    step=os.environ.get("SLURM_STEP_ID","")
    if (not job.isdigit() or os.environ.get("SLURM_JOB_ID")!=job or not step.isdigit()
            or socket.gethostname().split(".")[0]!=node or not re.fullmatch(r"cluster-node[0-9]+",node)):
        return dispatch.INCOMPATIBLE
    # The step's SLURM_JOB_NAME may also be the parent allocation's name. Validate against
    # the numeric job above, plus the unique per-offer token delivered by the batch process.
    ready={"job":job,"node":node,"step":step,"challenge":uuid4().hex}
    mailbox.put(folder/"step-ready.ndjson","ready",ready)
    deadline=time.monotonic()+STEP_START_SECONDS
    while time.monotonic()<deadline:
        if mailbox.state(folder/"step-control.ndjson").get("go")==ready:
            cmd=model_command(root,folder,read(folder/"node-work.json"))
            os.execvp(cmd[0],cmd)
        time.sleep(.05)
    return dispatch.INCOMPATIBLE


def stop_step_launcher(proc):
    if proc.poll() is not None:return
    try:proc.terminate()
    except ProcessLookupError:return
    try:proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=1)
        except (subprocess.TimeoutExpired,ProcessLookupError):
            # No GO was issued; even a delayed Slurm step exits without launching work.
            pass


def native_step(root,folder,spec,job,node,gpus):
    safe=(job.isdigit() and os.environ.get("SLURM_JOB_ID")==job and os.environ.get("SLURM_JOB_NAME")==folder.name
          and os.environ.get("SLURM_STEP_ID","") in ("","batch") and re.fullmatch(r"cluster-node[0-9]+",node)
          and socket.gethostname().split(".")[0]==node)
    try:
        verified=safe and running(job,folder.name,node)
    except (OSError,RuntimeError,subprocess.TimeoutExpired):
        verified=False
    if not verified:
        atomic_json(folder/"native-step.json",{"job":job,"node":node,"state":"unavailable",
                                               "reason":"could not confirm owning batch allocation"})
        return dispatch.INCOMPATIBLE
    for name in ("step-ready.ndjson","step-control.ndjson"):mailbox.create(folder/name)
    cmd=["srun","--jobid="+job,"--nodelist="+node,"--nodes=1","--ntasks=1","--immediate=1","--exact",
         "--cpus-per-task="+str(spec["cpus"]),"--gres=gpu:"+str(gpus),"--export=ALL",
         sys.executable,"-m","v2.offers","step-body","--folder",str(folder),"--job",job,"--node",node]
    started=time.monotonic()
    info={"job":job,"node":node,"gpus":gpus,"command":cmd,"startup_limit_s":STEP_START_SECONDS,
          "log":"native-step.log"}
    proof=folder/"native-step.json"
    proc=None
    admitted=False
    with (folder/"native-step.log").open("x") as log:
        try:
            proc=subprocess.Popen(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT)
            with relay_signals(proc):
                while proc.poll() is None and time.monotonic()-started<STEP_START_SECONDS:
                    ready=mailbox.state(folder/"step-ready.ndjson").get("ready")
                    if (ready and ready.get("job")==job and ready.get("node")==node
                            and str(ready.get("step","")).isdigit() and re.fullmatch(r"[0-9a-f]{32}",ready.get("challenge",""))):
                        info.update(step=ready["step"],startup_s=time.monotonic()-started,state="admitted")
                        atomic_json(proof,info)
                        mailbox.put(folder/"step-control.ndjson","go",ready)
                        admitted=True
                        rc=proc.wait()  # The deadline applies to step creation only.
                        atomic_json(proof,{**info,"state":"finished","returncode":rc})
                        return rc
                    time.sleep(.05)
            info["reason"]="srun exited before step proof" if proc.poll() is not None else "native step startup deadline"
        except OSError as exc:
            if admitted:raise
            info["reason"]=dispatch.concise(exc)
        finally:
            if proc is not None and not admitted:stop_step_launcher(proc)
    atomic_json(proof,{**info,"state":"unavailable","elapsed_s":time.monotonic()-started,
                       "launcher_returncode":proc.returncode if proc else None})
    return dispatch.INCOMPATIBLE


def on_node(root,folder):
    task=await_assignment(folder)
    rc=dispatch.UNAVAILABLE
    if task is not None:
        spec=task["work"]
        atomic_json(folder/"node-work.json",spec)
        gpu_count=2 if spec["stage"]=="scaling" else int(spec["gpus"])
        current=slurm_job(task["job"])
        if dispatch.gres_count(current.get("AllocTRES") or current.get("TRES",""))!=gpu_count:
            raise ValueError("The granted GPU count changed")
        if task.get("native_step_node"):
            rc=native_step(root,folder,spec,task["job"],task["native_step_node"],gpu_count)
        else:
            proc=subprocess.Popen(model_command(root,folder,spec),cwd=root)
            with relay_signals(proc):
                rc=proc.wait()
    announce(folder,"finished",{"job":os.environ.get("SLURM_JOB_ID"),"rc":rc,"time":time.time()})
    return 128-rc if rc<0 else rc

def now_prediction(text,node,now):
    hit=re.search(r"to start at ([0-9:T-]+).*?on nodes (\S+)",text)
    if not hit or hit.group(2)!=node: return False
    try:
        estimate=datetime.fromisoformat(hit.group(1))
    except ValueError:
        return False
    return -5 <= (estimate-now).total_seconds() <= 1


def flags(root,spec,offer,tag,folder):
    # The generic job receives only its resource class, experiment root and neutral token.
    minutes=dispatch.duration_minutes(spec["time"])
    latest=(datetime.now()+timedelta(minutes=minutes,seconds=4)).strftime("%Y-%m-%dT%H:%M:%S")
    gpu=2 if spec["stage"]=="scaling" else int(spec["gpus"])
    return ["--parsable","--export=NONE","--nodes=1","--ntasks=1","--no-requeue","--signal=B:USR1@90",
            "--chdir="+str(root),"--partition="+offer["partition"],"--qos="+offer["qos"],
            "--nodelist="+offer["node"],"--gres=gpu:"+str(gpu),"--mem="+spec["mem"],
            "--cpus-per-task="+str(spec["cpus"]),"--time="+spec["time"],"--deadline="+latest,
            "--job-name="+tag,"--output="+str(folder/"slurm-%j.out"),str(root/"scripts/offer_idle.sh"),
            str(root),str(folder)]


def free_slot(spec,node,partition,qos):
    nodes=dispatch.query("scontrol","show","node",node,"-o")
    parts=dispatch.query("scontrol","show","partition",partition,"-o")
    return any(r["node"]==node and r["partition"]==partition and r["qos"]==qos
               for r in dispatch.candidates(spec,nodes,parts,[node]))


def resources(spec):
    dispatch.no_offload(spec)
    # A reservation contains no repo, model family, run ID, interpreter, question or shard.
    return {"stage":"smoke","partition":spec["partition"],"gpus":2 if spec["stage"]=="scaling" else int(spec["gpus"]),
            "cpus":int(spec["cpus"]),"mem":spec["mem"],"time":spec["time"]}


def recover_receipt(folder,tag):
    until=time.monotonic()+1.5
    while time.monotonic()<until:
        try:
            jobs=named_jobs(tag)
            if len(jobs)==1:
                job,state=jobs[0]
                if state=="PENDING":cancel_pending(tag,job)
                return job
            if event(folder,"rejected"):
                return event(folder,"rejected").get("job")
        except (RuntimeError,OSError,subprocess.TimeoutExpired):
            pass
        time.sleep(.1)
    return None


def reconciled(root,tag):
    folder=root/"manifests/offers"/tag
    if event(folder,"finished") or event(folder,"rejected"):
        return True
    # A delayed submission must never be retried while its queue outcome is unknown.
    try:
        rows=named_jobs(tag)
    except (RuntimeError,OSError,subprocess.TimeoutExpired):
        return False
    for j,state in rows:
        if state=="PENDING": cancel_pending(tag,j)
    if rows:return False
    if not event(folder,"closed"):return False
    return time.time()-event(folder,"closed")["time"]>WATCHDOG_SECONDS


FORECAST_TTL = 180


def route(offer):
    return (offer["node"], offer["partition"], offer["qos"])


def quota_key(req,offer):
    # Keep the historical key so pre-upgrade cooldowns/uncertain submissions still apply.
    return hashlib.sha256(json.dumps([req,*route(offer)],sort_keys=True).encode()).hexdigest()


def route_shape(req,offer):
    # The preferred partition is model policy. The actual offer and requested SLURM resources
    # determine whether two forecasts concern the same allocation.
    return (*route(offer),int(req["gpus"]),int(req["cpus"]),dispatch.mem_mib(req["mem"]),dispatch.duration_minutes(req["time"]))


@lru_cache(maxsize=256)
def completed_forecast(path):
    # Only cache successful reads. The unique neutral tag makes each report immutable.
    return read(path), path.stat().st_mtime


def route_history(root,state,now):
    routes={}
    shapes={}
    for record in state.get("profiles",{}).values():
        tried=record["time"]
        r=tuple(record.get("route",()))
        exact=tuple(record.get("shape",()))
        signal=None
        if 0<=now-tried<=FORECAST_TTL:
            try:
                report,stamp=completed_forecast(root/"manifests/offers"/record["tag"]/"forecast.json")
                r=route(report)
                checked=report.get("checked_unix_s",stamp)
                if 0<=now-checked<=FORECAST_TTL:
                    immediate=report.get("immediate",now_prediction(report["text"],r[0],datetime.fromtimestamp(checked)))
                    signal=(checked,bool(immediate))
            except (OSError,ValueError,KeyError):
                pass
        if r:
            info=routes.setdefault(r,{"tried":0,"signal":None})
            info["tried"]=max(info["tried"],tried)
            if signal and (info["signal"] is None or signal[0]>info["signal"][0]):
                info["signal"]=signal
        if exact:
            entry=shapes.setdefault(exact,{"tried":0,"signal":None})
            entry["tried"]=max(entry["tried"],tried)
            if signal and (entry["signal"] is None or signal[0]>entry["signal"][0]):
                entry["signal"]=signal
    return routes,shapes


def ranking(root,req,options,state,now,cooldown):
    routes,shapes=route_history(root,state,now)
    # The sequence counts issued tokens, not scheduler seconds or concurrent callers. Every
    # third credit explores the least recently sampled compatible route (including deferred ones).
    explore=(state.get("sequence",len(state.get("times",[])))+1)%3==0
    def order(c):
        shape_req={**req,"gpus":c.get("requested_gpus",req["gpus"])}
        exact=shapes.get(route_shape(shape_req,c),{})
        info=routes.get(route(c),{})
        legacy=state.get("profiles",{}).get(quota_key(shape_req,c),{}).get("time",0)
        last=max(exact.get("tried",0),legacy)
        cooling=last>0 and now-last<cooldown
        signal=exact.get("signal") or info.get("signal")
        rank=0 if signal and signal[1] else 2 if signal else 1
        before=(int(cooling),c.get("storage_floor_rank",0),shape_req["gpus"])
        # Alternate among usable nodes/partitions even if several shapes have the same hint.
        return (*before, 0 if explore else rank, info.get("tried",0),last)
    return sorted(options,key=order)


def rank_candidates(root,spec,options):
    if len(options)<2:return options
    policy=root/"manifests/fleet/neutral-offers.json"
    ledger=policy.with_name("neutral-probe-ledger.json")
    if not policy.is_file() or not ledger.is_file():return options
    config=read(policy)
    if config.get("enabled") is not True:return options
    return ranking(root,resources(spec),options,read(ledger),time.time(),max(30,float(config.get("per_profile_interval_s",75))))


def bounded_tag(root,req,offer,remaining=None):
    # One token pool shared by all fleet processes. Serialize the decision so contenders
    # cannot spend the exploration token using a stale copy of the budget.
    config=root/"manifests/fleet/neutral-offers.json"
    if not config.is_file():return None
    policy=read(config)
    if policy.get("enabled") is not True:return None
    rate=min(9,max(1,int(policy.get("max_forecasts_per_minute",9))))
    cooldown=max(30,float(policy.get("per_profile_interval_s",75)))
    folder=config.parent
    statepath=folder/"neutral-probe-ledger.json"
    key=quota_key(req,offer)
    if statepath.is_file():
        # The common full-budget case needs no distributed lock, fsync or Slurm query.
        # Every grant still rechecks the shared ledger under exclusive ownership below.
        seen=time.time()
        visible=read(statepath)
        if sum(0<=seen-t<60 for t in visible["times"])>=rate:return None
    with lock(folder/"neutral-offers.lock"):
        state=read(statepath) if statepath.exists() else {"times":[],"profiles":{}}
        now=time.time()
        times=[t for t in state["times"] if now-t<60]
        if len(times)>=rate:return None
        last=state["profiles"].get(key)
        if last:
            if now-last["time"]<cooldown:return None
            old=root/"manifests/offers"/last["tag"]
            if (old/"uncertain.json").exists() and not reconciled(root,last["tag"]):return None
        # Equivalent hardware/resource shape may also be requested by a model whose preferred
        # partition differs. Do not spend a second token on the identical actual opportunity.
        shape=route_shape(req,offer)
        for row in state["profiles"].values():
            if tuple(row.get("shape",()))==shape:
                if now-row["time"]<cooldown:return None
                if row.get("tag")!=(last or {}).get("tag"):
                    old=root/"manifests/offers"/row["tag"]
                    if (old/"uncertain.json").exists() and not reconciled(root,row["tag"]):return None
        if remaining and len(remaining)>1:
            best=ranking(root,req,remaining,state,now,cooldown)[0]
            if (route(best),best.get("requested_gpus",req["gpus"]))!=(route(offer),req["gpus"]):return None
        tag="v2-off-"+uuid4().hex[:16]
        state["sequence"]=state.get("sequence",len(state["times"]))+1
        state["profiles"][key]={"tag":tag,"time":now,"route":route(offer),"shape":shape}
        state["times"]=times+[now]
        atomic_json(statepath,state)
        return tag


def try_after_denial(root,spec,offer,*,choose=None,remaining=None):
    req=resources(spec)
    tag=bounded_tag(root,req,offer,remaining)
    if not tag:return dispatch.UNAVAILABLE
    def choose_ready():
        candidate=choose() if choose else spec
        if candidate and dispatch.stage_ready(root,candidate)[0]:return candidate
        return None
    return attempt(root,req,offer,enabled=True,choose_work=choose_ready,tag=tag)


def attempt(root,spec,offer,*,enabled=False,choose_work=None,tag=None):
    if not enabled: raise ValueError("Neutral batch offers require explicit enablement")
    root=Path(root).resolve()
    if not re.fullmatch(r"slurm-client[12]",socket.gethostname().split(".")[0]) or os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Use the Apuana login node")
    dispatch.no_offload(spec)
    use_step=step_enabled(root,offer["node"])
    if choose_work is None: raise ValueError("An on-admission work selector is required")
    if not free_slot(spec,offer["node"],offer["partition"],offer["qos"]): return dispatch.UNAVAILABLE
    tag=tag or "v2-off-"+uuid4().hex[:16]
    folder=root/"manifests"/"offers"/tag
    folder.mkdir(parents=True,mode=0o700)
    prepare(folder)
    args=flags(root,spec,offer,tag,folder)
    test=exec_cmd(["sbatch","--test-only",*args])
    forecast=(test.stdout+test.stderr).strip()
    checked=time.time()
    immediate=test.returncode==0 and now_prediction(forecast,offer["node"],datetime.fromtimestamp(checked))
    atomic_json(folder/"forecast.json",{"text":forecast,"node":offer["node"],"partition":offer["partition"],"qos":offer["qos"],
                                       "checked_unix_s":checked,"immediate":immediate})
    if not immediate:
        return dispatch.UNAVAILABLE
    with lock(folder/"owner.lock"):
        with (folder/"watchdog.log").open("x") as log:
            watcher=subprocess.Popen([sys.executable,"-m","v2.offers","watchdog","--folder",str(folder)],cwd=root,
                             stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        until=time.monotonic()+2
        while not event(folder,"watchdog") and time.monotonic()<until:
            time.sleep(.03)
        if not event(folder,"watchdog"): return dispatch.UNAVAILABLE
        job=None
        accepted=False
        try:
            if not free_slot(spec,offer["node"],offer["partition"],offer["qos"]): return dispatch.UNAVAILABLE
            # Generate the start deadline against the actual submission clock.
            atomic_json(folder/"intent.json",{"tag":tag,"node":offer["node"],"time":time.time()})
            try:
                submit=exec_cmd(["sbatch",*flags(root,spec,offer,tag,folder)],seconds=4)
                if submit.returncode and "Batch job submission failed" in submit.stderr:
                    atomic_json(folder/"submit.json",{"error":submit.stderr})
                    return dispatch.UNAVAILABLE
                receipt=submit.stdout.strip().split(";")[0]
                job=receipt if submit.returncode==0 and receipt.isdigit() else None
            except (OSError,subprocess.TimeoutExpired):
                job=None
            if job is None:
                atomic_json(folder/"uncertain.json",{"tag":tag,"time":time.time()})
                job=recover_receipt(folder,tag)
                if job is None:return dispatch.UNAVAILABLE
            atomic_json(folder/"submit.json",{"job":job,"time":time.time()})
            until=time.monotonic()+IDLE_SECONDS
            while time.monotonic()<until:
                if event(folder,"rejected"): return dispatch.UNAVAILABLE
                ack=event(folder,"accepted")
                if ack and ack.get("job")==job and event(folder,"go"):
                    accepted=True
                    break
                states=named_jobs(tag)
                if (job,"PENDING") in states:
                    cancel_pending(tag,job)
                    return dispatch.UNAVAILABLE
                proof=event(folder,"running")
                if proof and proof.get("job")==job and proof.get("node")==offer["node"] and (job,"RUNNING") in states and running(job,tag,offer["node"]):
                    if not event(folder,"assignment"):
                        chosen=choose_work()
                        if not chosen or resources(chosen)!=spec or not dispatch.stage_ready(root,chosen)[0]:
                            return dispatch.UNAVAILABLE
                        atomic_json(folder/"work.json",chosen)
                        announce(folder,"assignment",{"job":job,"time":time.time(),"challenge":proof["challenge"],"work":chosen,
                                                     "native_step_node":offer["node"] if use_step else None})
                    ready=event(folder,"ready")
                    if ready and ready["job"]==job and not event(folder,"go"):
                        announce(folder,"go",{"job":job,"token":ready["token"]})
                time.sleep(.08)
            if not accepted: return dispatch.UNAVAILABLE
            # Once the assignment is accepted the compute node owns its result.
            while not event(folder,"finished"):
                if not named_jobs(tag):
                    if not event(folder,"finished"):return 1
                    break
                time.sleep(5)
            return int(event(folder,"finished")["rc"])
        finally:
            if not accepted:
                announce(folder,"closed",{"time":time.time()})
                cancel_pending(tag,job if job and job.isdigit() else None)
            try:
                watcher.wait(timeout=2)
            except subprocess.TimeoutExpired:
                # The detached guard remains responsible for a delayed scheduler response.
                pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("watchdog","on-node","step-body"):
        s=sub.add_parser(cmd)
        s.add_argument("--folder",required=True,type=Path)
        if cmd=="step-body":
            s.add_argument("--job",required=True)
            s.add_argument("--node",required=True)
    s=sub.add_parser("try")
    s.add_argument("--spec",required=True,type=Path)
    s.add_argument("--stage",choices=sorted(dispatch.GPU_STAGES))
    s.add_argument("--node",required=True);s.add_argument("--partition",required=True);s.add_argument("--qos",required=True)
    s.add_argument("--enable-neutral-offer",action="store_true")
    a=p.parse_args()
    if a.command=="try":
        spec=read(a.spec)
        if not a.enable_neutral_offer: p.error("Explicit neutral-offer enablement is required")
        if a.stage:spec["stage"]=a.stage
        root=Path(spec["root"])
        # Share the ordinary immediate dispatch lock for calibration of this model.
        guard=root/"manifests/dispatch"/spec["campaign"]/(spec["slug"]+"-"+spec["stage"]+".lock")
        try:
            with lock(guard,blocking=False):
                return try_after_denial(root,spec,{"node":a.node,"partition":a.partition,"qos":a.qos})
        except BlockingIOError:
            return dispatch.UNAVAILABLE
    folder=a.folder.resolve()
    if not re.fullmatch(r"v2-off-[0-9a-f]{16}",folder.name): raise ValueError("Invalid neutral tag")
    if a.command=="step-body":return step_body(Path.cwd(),folder,a.job,a.node)
    return watchdog(folder) if a.command=="watchdog" else on_node(Path.cwd(),folder)


if __name__=="__main__":
    raise SystemExit(main())
