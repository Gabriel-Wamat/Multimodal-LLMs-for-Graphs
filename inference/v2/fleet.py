"""Drive the frozen V2 roster from an Apuana login host. Model work always runs via Slurm."""
import argparse
import hashlib
import uuid
import shutil
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from .models import atomic_json, lock, manifest_path, read
from .scheduler import missing_shards
from . import distributed_fleet


PILOTS = {"qwen3-5-0-8b": "apuana-pilot-01", "llava-ov-0-5b": "apuana-pilot-01",
          "gemma-4-e2b": "apuana-gemma-pilot-01"}


def cpu_commands(root, name, python, arguments, partition, duration, mem):
    # Keep weights, packages and the result converter off the GPU partitions' GRES.
    return ["sbatch", "--parsable", "--job-name="+name, "--partition="+partition, "--qos=simple",
            "--time="+duration, "--mem="+mem, "--cpus-per-task=2", "--chdir="+str(root),
            "--output="+str(root/"logs"/"%x-%j.log"), str(root/"scripts"/"fleet_cpu.sh"),
            str(root), str(python), *arguments]


def state_of_job(job):
    p = subprocess.run(["scontrol","show","job",str(job),"-o"],text=True,capture_output=True,timeout=15)
    match = re.search(r"\bJobState=(\w+)",p.stdout)
    return match.group(1) if match else "UNKNOWN"


def resource_plan(root, item, registry):
    slug = item["slug"]
    cells = root/"manifests"/"fleet"/"overrides.json"
    overrides = read(cells).get(slug,{}) if cells.exists() else {}
    from .topology import continuation
    group=overrides.get("campaign", PILOTS.get(slug,"apuana-v2-main"))
    campaign,retired=continuation(root,group,slug,registry.get("revision"))
    repo = item["repo_id"]
    home = Path.home()
    control = str(home/"sistemas-inteligentes-hibridos/.venv-control/bin/python")
    modern = str(home/"visior-v145-sam-20261124/.venv/bin/python")
    data_python = (root/"profiles/data-python.txt").read_text().strip()
    path = root/"runs"/campaign/slug/"bench/profile.json"
    spec = dict(root=str(root),campaign=campaign,slug=slug,repo_id=repo,revision=registry.get("revision"),
                python=modern,fetch_python=control,data_python=data_python,
                partition="short-simple",qos="simple",node=None,cpus=4,mem="24G",time="1-00:00:00",
                gpus=1,concurrency=1,campaign_gpus=2,afterok=None,afterany=None,
                reserve_gib=4,quota_free_gib=None,retain_weights=False,next_repo_id=None,
                cpu_partition="short-simple",fetch_partition="install",fetch_time="00:30:00",
                batches=[1,2],repeats=3,dtype="auto",attention=None,max_new_tokens=48,
                max_batch_tokens=0,trust_remote_code=False,cpu_offload_gib=0,gpu_weight_gib=0)
    if slug not in PILOTS and repo!="Qwen/Qwen-VL-Chat":
        spec.update(batches=[1,2,4,8,16],adaptive_batches=True)
    if item["family"]=="LLaVA" or registry.get("model_type") in ("qwen2_vl","qwen2_5_vl"):
        spec["python"]=control
    if "OneVision-1.5" in repo:
        spec.update(python=str(root/"envs/custom/bin/python"),trust_remote_code=True)
    if repo=="Qwen/Qwen-VL-Chat":
        spec.update(python=str(root/"envs/legacy/bin/python"),trust_remote_code=True,batches=[1])
    gb=item["weights_gb"]
    if gb>30:
        spec.update(mem="60G")
    if gb>42:
        spec.update(partition="short-complex",qos="complex",mem="120G")
    if gb>96:
        spec.update(gpus=2,partition="short-complex",qos="complex",mem="180G")
    if gb>180:
        spec.update(gpus=4,partition="short-complex",qos="complex",mem="300G")
    if spec["gpus"]>1 and spec["python"]==modern:
        spec["python"]=str(root/"envs/modern/bin/python")
    base=path.parent.parent
    # Existing canonical smoke and pilot runs keep their original environment/hardware.
    # A resumed automatic trial has only a calibration/ directory until promotion.
    legacy_scope=(slug in PILOTS and not retired) or ((base/"smoke").exists() and not (base/"smoke").is_symlink()) or ((base/"bench").is_dir() and not (base/"bench").is_symlink())
    auto=not legacy_scope and not path.exists() and "gpus" not in overrides
    spec.update(auto_hardware=auto,weights_gb=gb,calibration_gpus_max=4,
                campaign_gpus=4 if auto else max(spec["gpus"],spec["campaign_gpus"]))
    if spec["python"] in (modern,str(root/"envs/modern/bin/python")):
        # Accelerate-enabled overlay for resident multi-device loading.
        balanced=root/"envs/modern/bin/python"
        if balanced.is_file():spec["balanced_python"]=str(balanced)
        elif spec["python"]==modern:spec["calibration_gpus_max"]=1
    spec.update(overrides)
    spec.update(campaign=campaign,fleet_group=group,excluded_shapes=[r["shape"] for r in retired],
                retired_campaigns=[r["campaign"] for r in retired])
    if path.exists():
        spec["auto_hardware"]=False
        profile=read(path)["inputs"]["profile"]
        if profile.get("revision")!=registry.get("revision") or profile.get("repo_id")!=repo:
            raise ValueError("Calibration profile disagrees with frozen model")
        spec.update(profile)
        spec["campaign_gpus"]=max(spec["gpus"],spec["campaign_gpus"])
    if spec["gpus"]<1 or spec.get("cpu_offload_gib") or spec.get("gpu_weight_gib"):
        raise ValueError("V2 requires GPU-resident model inference")
    return spec


def wait_reason(root, spec, item, pin):
    if pin.get("state")!="pinned":
        return "checkpoint revision unavailable"
    if item["repo_id"]==distributed_fleet.REPO:
        return distributed_fleet.admission(root,spec)
    if not Path(spec["python"]).is_file():
        return "missing model environment "+spec["python"]
    # Published node capacity bound; override only when the controller's inventory is updated.
    topo=root/"profiles/gpu-capacity.json"
    bound=read(topo).get("max_single_node_vram_gib",160) if topo.exists() else 160
    if item["weights_gb"] * 10**9 >= bound * 2**30:
        return "weights exceed documented resident single-node VRAM; requires verified distributed GPU profile"
    return None


UNAVAILABLE = (75, 78)
FAILURES = {"FAILED", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED", "TIMEOUT", "DEADLINE"}
TASKS = Path("manifests/fleet/tasks")


def read_if(path, default=None):
    return read(path) if path.exists() else ({} if default is None else default)


def finalize(root, slug):
    from .milestones import run
    from .models import cleanup
    from .storage import consolidate
    item = next(i for i in read(root/"data/catalog.json") if i["slug"] == slug)
    pin = read(root/"manifests/registry.json")["models"][slug]
    spec = resource_plan(root, item, pin)
    out = root/"runs"/spec["campaign"]/slug
    validated = out/"validated"
    marker = validated/"complete.json"
    with lock(root/"manifests/fleet/finalize"/(slug+".lock")):
        consolidate(out/"production", validated, root/"data", slug)
        status = run(root)
        source = str(validated.relative_to(root))
        record = read(root/"reports/marcos/ledger.json")["checks"].get(source, {}).get("proof", {})
        alerts = {a["source"] for a in status["integrity_alerts"]}
        if (slug in status["not_yet_verified"] or source in alerts or
                record.get("revision") != pin["revision"] or record.get("slug") != slug):
            raise ValueError("Production result failed milestone audit for "+slug)
        from .runtime_stats import report
        report(root,spec["campaign"],slug)
        timing="reports/production/"+spec["campaign"]+"/"+slug+"/timing.json"
        if not spec["retain_weights"] and manifest_path(root, spec["repo_id"]).is_file():
            from .topology import release_retired
            release_retired(root,spec)
            cleanup(root, spec["repo_id"], marker, slug)
        atomic_json(out/"fleet-finalized.json", {"revision":pin["revision"],"marker_sha256":record["marker_sha256"],"timing_report":timing})


def dispatch_one(root, token):
    """The dispatch lease outlives a login supervisor restart; the result file survives a reboot."""
    if not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("Invalid task token")
    from .dispatch import supervise
    directory = root/TASKS/token
    spec = read(directory/"spec.json")
    with lock(directory/"owner.lock", blocking=False):
        if (directory/"result.json").is_file():
            return read(directory/"result.json")["code"]
        rc = 1
        error = None
        try:
            rc = (distributed_fleet.execute(root,spec) if spec.get("repo_id")==distributed_fleet.REPO
                  else supervise(root, spec, wait_seconds=0))
            return rc
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            atomic_json(directory/"result.json", dict(code=rc, error=error, ended=time.time()))


def task_state(root, task, now):
    directory = root/TASKS/task["token"]
    if (directory/"result.json").is_file():
        return read(directory/"result.json")["code"]
    if now-task["created"] < 60:
        return None
    try:
        with lock(directory/"owner.lock", blocking=False):
            return 75
    except BlockingIOError:
        return None


def walltime(root,spec,indices):
    import math
    from .capacity import production_rate
    from .dispatch import duration_minutes
    bench=root/"runs"/spec["campaign"]/spec["slug"]/"bench"
    profile=read(bench/"profile.json")
    chosen=profile["selected"]["batch_size"]
    directory=bench/f"batch-{chosen:03d}"
    point=read(directory/"metrics.json")
    rate,rate_source=production_rate(profile,point,directory)
    from .shard_index import question_count
    questions=question_count(root,indices)
    # Each shard starts a worker. Include the measured load and warm-up for each,
    # a 35% variation allowance and two minutes for node and interpreter startup.
    setup=len(indices)*(float(point["load_s"])+float(point["warmup_s"]))
    expected=questions/rate+setup
    cap=duration_minutes(spec["time"])
    padded=expected*1.35+120
    minutes=max(1,min(cap,max(10,5*math.ceil(padded/300))))
    minutes=int(minutes)
    return dict(requested=f"{minutes//60:02d}:{minutes%60:02d}:00",estimated_s=expected,questions=questions,
                shards=len(indices),calibration_questions_s=rate,calibration_rate_source=rate_source,
                load_and_warmup_s=setup,safety_factor=1.35,
                startup_allowance_s=120,upper_bound=spec["time"],exceeds_upper_bound=expected>cap*60,
                estimated_with_margin_s=padded,fits_with_margin=padded<=cap*60)


def production_window(root, spec, indices, solo, prefer_short):
    """Size a dynamic leader on measured work; leave explicit replicas and distributed runs intact."""
    if solo and not prefer_short:
        remaining=missing_shards(root,spec)
        if remaining:
            estimate=walltime(root,spec,remaining)
            if estimate["fits_with_margin"]:
                return None, estimate, "full"

    bounded=solo or prefer_short
    if bounded:
        indices=indices[:8]
    estimate=walltime(root,spec,indices)
    while len(indices)>1:
        fits=estimate["fits_with_margin"] if bounded else not estimate["exceeds_upper_bound"]
        if fits:
            break
        indices=indices[:-1]
        estimate=walltime(root,spec,indices)
    return indices, estimate, "short" if solo else None


def launch_gpu(root, fleet, spec, stage, indices):
    row = fleet["models"][spec["slug"]]
    scope = [spec["campaign"],spec.get("revision")]
    window = None
    prefer_short = False
    if stage=="production" and indices:
        single=spec["gpus"]==1 and spec["repo_id"]!=distributed_fleet.REPO
        solo=single and not active_tasks(fleet,spec["slug"])
        prefer_short=solo and row.get("short_after_leader")==scope
        indices,estimate,window=production_window(root,spec,indices,solo,prefer_short)
        spec={**spec,"time":estimate["requested"],"walltime_basis":estimate}
    token = uuid.uuid4().hex
    created = time.time()
    task = dict(token=token, slug=spec["slug"], stage=stage, indices=indices, created=created,
                campaign=spec["campaign"], gpus=spec["gpus"])
    if window:
        task.update(production_window=window, revision=spec.get("revision"))
    directory = root/TASKS/token
    atomic_json(directory/"spec.json", {**spec,"indices":indices,"concurrency":1,"stage":stage,"fleet_token":token})
    fleet["tasks"][token] = task
    if prefer_short:
        row.pop("short_after_leader")
    # Reserve and persist before Popen. A lost launch can be reclaimed after the lease grace.
    atomic_json(root/"manifests/fleet/state.json", fleet)
    with (root/"logs"/("fleet-"+spec["slug"]+"-"+stage+".log")).open("a") as stream:
        args = [sys.executable, "-B", "-m", "v2.fleet", "dispatch-one", "--root", str(root), "--token", token]
        try:
            proc = subprocess.Popen(args, cwd=root, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            atomic_json(directory/"result.json", dict(code=75, ended=time.time()))
            raise
    task["pid"] = proc.pid
    row.update(state="seeking_or_running_gpu", process_pid=proc.pid, stage=stage, last_offer=created)
    return proc


def reap(root, fleet, children, now, interval):
    for token, task in list(fleet["tasks"].items()):
        proc = children.get(token)
        if proc is not None and proc.poll() is None:
            continue
        code = task_state(root, task, now)
        if code is None:
            continue
        row = fleet["models"][task["slug"]]
        stage = task["stage"]
        row.update(last_gpu_exit=code, last_gpu_stage=stage, process_pid=None)
        if code in UNAVAILABLE:
            row.update(next_try=now+interval, state="search_next_gpu")
            if task.get("production_window")=="full":
                row["short_after_leader"]=[task["campaign"],task["revision"]]
        elif code:
            row[stage+"_failures"] = row.get(stage+"_failures", 0)+1
            row.update(next_try=now+120, state="check_error")
        else:
            row.update(next_try=0, state="advanced")
        fleet["tasks"].pop(token)
        children.pop(token, None)


def choose_indices(stage, missing, running, chunk):
    if stage == "model":
        return None
    reserved = {i for t in running for i in (t.get("indices") or [])}
    available = [i for i in missing if i not in reserved]
    # Leaders start at the low end. A second replica claims distinct shards from the tail.
    if any(t.get("indices") is None or t.get("production_window")=="short" for t in running):
        available.reverse()
    return available[:chunk]


def cpu_submit(root, row, arguments, kind, spec, active_names, now):
    state_dir = root/"manifests/fleet"
    identity = "|".join([str(root), spec["campaign"], spec["slug"], kind])
    tag = hashlib.sha256(identity.encode()).hexdigest()[:8]
    label = "v2-"+kind+"-"+spec["slug"][:25]+"-"+tag
    stamp = state_dir/(spec["slug"]+"-"+kind+".submission.json")
    previous = read_if(stamp)
    # Also recover previously launched CPU jobs after a supervisor upgrade.
    old_label = "v2-"+kind+"-"+spec["slug"][:30]
    job = active_names.get(label) or active_names.get(old_label)
    if not job and previous.get("job") and str(previous["job"])!=str(row.get("last_cpu_job")):
        job = str(previous["job"])
    if job:
        row.update(cpu_job=job,cpu_stage=kind,state=kind)
        return
    if previous.get("outcome")=="unknown" and now-previous["at"]<300:
        row.update(state="confirming_cpu_submission",next_try=now+30)
        return
    fetching = kind=="fetch"
    cmd = cpu_commands(root, label, spec["fetch_python" if fetching else "data_python"], arguments,
                       spec["fetch_partition" if fetching else "cpu_partition"],
                       spec["fetch_time"] if fetching else "1-00:00:00", "8G")
    atomic_json(stamp,dict(at=now,outcome="unknown",name=label))
    result = subprocess.run(cmd,capture_output=True,text=True,timeout=25)
    jid = result.stdout.strip().split(";")[0]
    if result.returncode or not jid.isdigit():
        if result.returncode:
            atomic_json(stamp,dict(at=now,outcome="rejected",error=result.stderr.strip()))
        raise RuntimeError("CPU submission failed: "+result.stderr.strip())
    atomic_json(stamp,dict(at=now,outcome="accepted",job=jid))
    row.update(cpu_job=jid,cpu_stage=kind,state=kind)


def poll_cpu(row, active, now):
    job = row.get("cpu_job")
    if not job or str(job) in active:
        return
    state = state_of_job(job)
    if state in {"PENDING","RUNNING","COMPLETING","CONFIGURING","SUSPENDED"}:
        return
    if state in FAILURES:
        key=row["cpu_stage"]+"_failures"
        row[key]=row.get(key,0)+1
        row["next_try"]=now+120
    row.update(last_cpu_job=job,last_cpu_state=state,cpu_job=None)


def available_space(root, spec, item):
    free = shutil.disk_usage(root).free
    if spec.get("quota_free_gib") is not None:
        free = min(free, spec["quota_free_gib"]*2**30)
    return item["weights_gb"]*10**9 + spec["reserve_gib"]*2**30 <= free


def audit_progress(root, catalog, fleet, status):
    ledger = read_if(root/"reports/marcos/ledger.json").get("recognized", {})
    missing = set(status.get("not_yet_verified", ()))
    result = set()
    for item in catalog:
        slug = item["slug"]
        proof = ledger.get(slug,{})
        if slug in missing or not proof or not status.get("scanned_utc"):
            continue
        final = root/proof["source"]
        if (final/"complete.json").is_file():
            result.add(slug)
    return result


def active_tasks(fleet, slug):
    return [t for t in fleet["tasks"].values() if t["slug"]==slug]


def priority_view():
    # Keep only a digest of the scheduler's visible pending jobs. A cleared job,
    # a changed reason or a recalculated priority can make immediate admission possible.
    try:
        output = subprocess.check_output(
            ["squeue", "--noheader", "--states=PENDING", "--format=%i|%P|%q|%Q|%r|%j"],
            text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    rows = sorted(line for line in output.splitlines() if line and
                  not line.rsplit("|", 1)[-1].startswith(("v2-now-", "v2-off-")))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def supervisor(root, interval):
    if not re.fullmatch("slurm-client[12]",socket.gethostname().split(".")[0]) or os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Start the controller on an Apuana login node")
    state_dir = root/"manifests/fleet"
    (root/"logs").mkdir(parents=True,exist_ok=True)
    with lock(state_dir/"controller.lock",blocking=False):
        state_path=state_dir/"state.json"
        fleet=read_if(state_path,{"models":{}})
        fleet.setdefault("tasks",{})
        fleet["controller"]={"host":socket.gethostname(),"pid":os.getpid()}
        children={}
        catalog=sorted(read(root/"data/catalog.json"),key=lambda r:(r["stage"],r["weights_gb"],r["slug"]))
        while True:
            try:
                done = sweep(root, fleet, catalog, children, interval)
                if time.time()-fleet.get("last_accounting",0)>=120:
                    from .accounting import collect
                    try:
                        collect(root)
                        fleet["last_accounting"]=time.time()
                        fleet.pop("accounting_error",None)
                    except (OSError,ValueError,subprocess.SubprocessError) as exc:
                        fleet["accounting_error"]=str(exc)
                fleet["last_error"]=None
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
                done=False
                fleet["last_error"]=str(exc)
            fleet["heartbeat"]=time.time()
            atomic_json(state_path,fleet)
            if done:return
            time.sleep(interval)


def audit(root, full=False):
    from .milestones import run
    status = run(root, full=full)
    if full and status["verified_count"]==37 and not status["integrity_alerts"]:
        atomic_json(root/"manifests/fleet/full-audit.json",dict(scanned_utc=status["scanned_utc"],verified_count=37))
    return status


def sweep(root, fleet, catalog, children, interval):
    now=time.time()
    state_dir=root/"manifests/fleet"
    reg=read(root/"manifests/registry.json")["models"]
    out=subprocess.check_output(["squeue","--me","-h","-o","%A|%T|%j"],text=True,timeout=15)
    jobs=[line.split("|",2) for line in out.splitlines() if line.count("|")>=2]
    active={j for j,_,_ in jobs}
    by_name={name:j for j,_,name in jobs}
    external=read_if(state_dir/"external-calibration.json")
    settings=read_if(state_dir/"settings.json")
    slots=max(1,int(settings.get("dispatch_slots",3)))
    replicas=max(1,int(settings.get("replicas_per_model",2)))
    chunk=max(1,int(settings.get("shards_per_offer",4)))
    fetch_window=max(1,int(settings.get("prefetched_models",4)))
    status=read_if(root/"reports/marcos/estado.json")
    verified=audit_progress(root,catalog,fleet,status)
    fleet.update(verified_count=len(verified),pending_delivery=status.get("pending_delivery",[]),
                 integrity_alerts=status.get("integrity_alerts",[]))
    reap(root,fleet,children,now,interval)
    gpu_options=[]
    fetch_options=[]
    ready_count=0
    audit_spec=None
    need_audit=False
    for item in catalog:
        slug=item["slug"]
        row=fleet["models"].setdefault(slug,{})
        try:
            poll_cpu(row,active,now)
            pin=reg.get(slug,{})
            spec=resource_plan(root,item,pin)
            audit_spec=spec
            run=root/"runs"/spec["campaign"]/slug
            row.update(campaign=spec["campaign"],revision=pin.get("revision"))
            peers=active_tasks(fleet,slug)
            mark=run/"validated/complete.json"
            sealed=run/"fleet-finalized.json"
            if row.get("cpu_job"):
                if row.get("cpu_stage")=="fetch":ready_count+=1
                continue
            if slug in verified and (sealed.exists() or not mark.exists()):
                row.update(state="validated",next_try=0)
                continue
            if row.get("next_try",0)>now:
                # A ready, usable checkpoint still consumes a prefetch slot while its
                # allocation is outside Slurm waiting to retry immediate admission.
                snapshot = read_if(manifest_path(root, spec["repo_id"]))
                if (snapshot.get("state")=="ready" and snapshot.get("revision")==pin.get("revision")
                        and row.get("state") not in ("needs_resource","needs_diagnosis","validation_error")):
                    ready_count += 1
                continue
            if mark.is_file() or (peers==[] and (run/"production").is_dir() and
                                   (run/"bench/profile.json").is_file() and
                                   list((root/"data/shards").glob("*.jsonl")) and not missing_shards(root,spec)):
                if peers:
                    row["state"]="finishing_shards"
                    continue
                if row.get("reconcile_failures",0)>=3:
                    row["state"]="validation_error"
                    need_audit=True
                    continue
                args=["-m","v2.fleet","finalize","--root",str(root),"--slug",slug]
                cpu_submit(root,row,args,"reconcile",spec,by_name,now)
                continue
            reason=wait_reason(root,spec,item,pin)
            if reason:
                row.update(state="needs_resource",reason=reason)
                continue
            row.pop("reason",None)
            snapshot=read_if(manifest_path(root,spec["repo_id"]))
            ready=(snapshot.get("state")=="ready" and snapshot.get("revision")==pin["revision"] and
                   (root/snapshot.get("snapshot","_absent_")).is_dir())
            if not ready:
                if row.get("fetch_failures",0)>=3:
                    row["state"]="fetch_error"
                    continue
                if not available_space(root,spec,item):
                    row["state"]="waiting_for_disk"
                    continue
                fetch_options.append((item,spec))
                row["state"]="awaiting_prefetch"
                continue
            profile=(run/"bench/profile.json").is_file()
            operator=external.get(slug,{})
            if not profile and (operator.get("owner_active") or any(str(j) in active for j in operator.get("jobs",[]))):
                row["state"]="existing_calibration"
                ready_count+=1
                continue
            stage="production" if profile else "model"
            if row.get(stage+"_failures",0)>=3:
                row["state"]="needs_diagnosis"
                continue
            ready_count+=1
            if len(peers)>=replicas or (peers and (not profile or item["repo_id"]==distributed_fleet.REPO)):
                row["state"]="seeking_or_running_gpu"
                continue
            missing=missing_shards(root,spec)
            if not missing:
                row["state"]="awaiting_completed_shard_set"
                continue
            indices=choose_indices(stage,missing,peers,chunk)
            if indices==[]:continue
            # A model with one productive replica must eventually receive another offer
            # even when other ready models repeatedly seek their first allocation.
            gpu_options.append((row.get("last_offer",0),len(peers),item["stage"],item["weights_gb"],slug,spec,stage,indices))
            row["state"]="seeking_or_running_gpu" if peers else "ready_outside_slurm"
        except (OSError,ValueError,KeyError,TypeError,RuntimeError,subprocess.SubprocessError) as exc:
            row.update(state="control_error",reason=str(exc),next_try=now+max(60,interval))
    view = priority_view() if gpu_options and len(fleet["tasks"])<slots else None
    for _,_,_,_,slug,spec,stage,indices in sorted(gpu_options,key=lambda opt:opt[:5]):
        if len(fleet["tasks"])>=slots:break
        job=launch_gpu(root,fleet,{**spec,"priority_view":view},stage,indices)
        token=next(reversed(fleet["tasks"]))
        children[token]=job
    if fetch_options and ready_count<fetch_window and not any(
            row.get("cpu_stage")=="fetch" and row.get("cpu_job") for row in fleet["models"].values()):
        item,spec=fetch_options[0]
        if item["weights_gb"]>18:spec.update(fetch_partition="short-simple",fetch_time="1-00:00:00")
        args=["-m","v2.models","fetch","--repo-id",spec["repo_id"],"--revision",spec["revision"],
              "--reserve-gib",str(spec["reserve_gib"])]
        if spec.get("quota_free_gib") is not None:args+=["--quota-free-gib",str(spec["quota_free_gib"])]
        cpu_submit(root,fleet["models"][item["slug"]],args,"fetch",spec,by_name,now)
    if audit_spec:
        audit_row=fleet.setdefault("audit",{})
        poll_cpu(audit_row,active,now)
        complete=len(verified)==len(catalog)==37 and not status.get("integrity_alerts")
        full_record=read_if(state_dir/"full-audit.json")
        if complete and full_record.get("scanned_utc")==status.get("scanned_utc") and not fleet["tasks"] and all(
                fleet["models"][m["slug"]].get("state")=="validated" for m in catalog):
            return True
        # An imported result may live under a different campaign. A cheap periodic audit
        # also notices changes to previously validated files between model completions.
        periodic=(need_audit or any((root/"runs").glob("*/*/validated/complete.json"))) and now-audit_row.get("last_scheduled",0)>=3600
        if (complete or periodic) and not audit_row.get("cpu_job") and audit_row.get("next_try",0)<=now:
            args=["-m","v2.fleet","audit","--root",str(root)]
            if complete:args.append("--full")
            cpu_submit(root,audit_row,args,"audit",{**audit_spec,"slug":"experiment"},by_name,now)
            audit_row["last_scheduled"]=now
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["run","finalize","status","audit","dispatch-one"])
    p.add_argument("--root",default=Path.cwd(),type=Path)
    p.add_argument("--interval",type=int,default=45)
    p.add_argument("--slug")
    p.add_argument("--token")
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    root=a.root.resolve()
    if a.action=="run":
        supervisor(root,max(10,a.interval))
    elif a.action=="dispatch-one":
        if not a.token:p.error("--token is required")
        return dispatch_one(root,a.token)
    elif a.action=="finalize":
        if not a.slug:p.error("--slug is required")
        finalize(root,a.slug)
    elif a.action=="audit":
        print(json.dumps(audit(root,a.full),ensure_ascii=False))
    else:
        print(json.dumps(read(root/"manifests/fleet/state.json"),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    sys.exit(main())
