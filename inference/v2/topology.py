"""Observed per-allocation CUDA memory, single-node calibration choices and promotion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

from .models import atomic_json, manifest_path, read

GIB = 2**30
CUDA_OOM = 86


def runtime(torch):
    from importlib.metadata import PackageNotFoundError,version
    packages={}
    for name in ("torch","transformers","accelerate","Pillow","tokenizers","flash-attn"):
        try:packages[name]=version(name)
        except PackageNotFoundError:pass
    return dict(packages=packages,cuda=torch.version.cuda)


def memory_sample(torch, devices):
    result = []
    for idx, device in enumerate(devices):
        free, total = torch.cuda.mem_get_info(idx)
        result.append({**device, "free_bytes":int(free), "driver_total_bytes":int(total),
                       "utilized_fraction":1-int(free)/max(1,int(total))})
    return result


def observed(root, node, devices, job):
    # One sample describes exposed CUDA devices in this allocation, never unseen devices.
    if not re.fullmatch(r'cluster-node\d+', node):return
    group=root/"manifests/hardware"/"nodes"/node
    row=dict(node=node,job=str(job),at=time.time(),devices=devices)
    atomic_json(group/"latest.json",row)


def weight_bytes(root, spec):
    mp = manifest_path(root,spec["repo_id"])
    if mp.exists():
        shards=[f["size"] for f in read(mp).get("files",[]) if f["name"].endswith((".safetensors",".bin"))]
        if shards:return sum(shards)
    if spec.get("weights_gb"):return round(spec["weights_gb"]*10**9)
    model=next(m for m in read(root/"data/catalog.json") if m["repo_id"]==spec["repo_id"])
    return round(model["weights_gb"]*10**9)


def key_for(root,spec,devices):
    from .scheduler import scientific_inputs
    science=scientific_inputs(root,spec)
    signature=[(d["name"],int(d["bytes"])) for d in devices]
    payload={"science":science,"runtime":spec.get("calibration_runtime"),"gpus":signature,"batches":spec["batches"],"repeats":spec["repeats"]}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:24]


def path_for(root,spec,key):
    if not re.fullmatch("[a-f0-9]{24}",key):raise ValueError("Invalid calibration identity")
    return root/"runs"/spec["campaign"]/spec["slug"]/"calibration"/key


def history(root,node):
    filename=root/"manifests/hardware/nodes"/node/"latest.json"
    return read(filename) if filename.exists() else {}


def variants(root,spec,nodes,partitions,preferred,candidates):
    """Rank offers with Slurm free resources; a previous CUDA sample only guides priority."""
    weights=weight_bytes(root,spec)
    max_count=1 if spec["repo_id"]=="Qwen/Qwen-VL-Chat" else min(4,int(spec.get("calibration_gpus_max",4)),int(spec["campaign_gpus"]))
    ranked=[]
    samples={}
    for count in range(1,max_count+1):
        cfg={**spec,"gpus":count}
        if count>1 and spec.get("balanced_python"):cfg["python"]=spec["balanced_python"]
        for offer in candidates(cfg,nodes,partitions,preferred):
            node=offer["node"]
            if node not in samples:samples[node]=history(root,node)
            sample=samples[node]
            sizes=[s["bytes"] for s in sample.get("devices",[])]
            likely=max(sizes)*count if sizes else None
            # Put measured-capacity fits first, followed by unknown classes. A sample
            # may be old or describe a different device on a heterogeneous node.
            rank=0 if likely and likely>weights else 1 if likely is None else 2
            entry={**offer,"requested_gpus":count,"weight_bytes":weights,"storage_floor_rank":rank,
                   "observed_capacity_estimate_bytes":likely,"sample_utc_epoch":sample.get("at")}
            ranked.append((rank,count,offer["partition"]!=spec["partition"],-offer["free_gpus"],node,entry))
    return [x[-1] for x in sorted(ranked,key=lambda r:r[:-1])]


def preflight(root,spec,devices):
    weights=weight_bytes(root,spec)
    free=sum(d["free_bytes"] for d in devices)
    if resident_shape(devices) in spec.get("excluded_shapes",[]):return "configuration previously exhausted production CUDA memory"
    if free<=weights:return "available VRAM below resident checkpoint bytes"
    if len(devices)>1 and any("MIG" in d["name"].upper() for d in devices):
        return "multi-device MIG inference requires an explicitly validated backend"
    key=key_for(root,spec,devices)
    rej=path_for(root,spec,key)/"memory-rejection.json"
    if rej.is_file():
        previous=read(rej)
        # A hardware fingerprint rejected under less favorable transient memory pressure
        # can be retried when free memory actually increases. Account for sub-MiB noise.
        prior=previous["available_per_device_bytes"]
        current=sorted(d["free_bytes"] for d in devices)
        if len(prior)==len(current) and all(b<=a+64*2**20 for a,b in zip(prior,current)):
            return "same configuration previously exhausted CUDA memory"
    return None


def reject(root,spec,key,devices,stage):
    trial=path_for(root,spec,key)
    atomic_json(trial/"memory-rejection.json",dict(stage=stage,reason="cuda_out_of_memory",
                available_per_device_bytes=sorted(d["free_bytes"] for d in devices),
                devices=devices,job=os.environ.get("SLURM_JOB_ID"),at=time.time()))


def promote(root,spec,key):
    from .scheduler import scientific_inputs
    trial=path_for(root,spec,key)
    base=trial.parent.parent
    profile=read(trial/"bench/profile.json")
    if profile["inputs"]!=scientific_inputs(root,spec):
        raise ValueError("Calibration inputs changed before hardware promotion")
    chosen=profile["selected"]["batch_size"]
    point=trial/"bench"/f"batch-{chosen:03d}"
    from .scaling import load_point,assert_equivalent
    from .storage import read_jsonl
    rows,metrics=load_point(point)
    golden=trial/"bench"/("native-reference" if spec.get("dtype","auto")!="auto" or spec.get("attention") else "batch-001")
    reference=rows if golden==point else load_point(golden)[0]
    expected={r["id"] for r in read_jsonl(root/"data/benchmark.jsonl")}
    assert_equivalent(rows,reference,rows,expected)
    if (len(expected)!=846 or metrics["throughput_questions_s"]<=0 or metrics["n"]!=846 or
            any(row["model_id"]!=spec["repo_id"] or row["revision"]!=spec["revision"] for row in rows.values()) or
            not (trial/"smoke/complete.json").is_file()):
        raise ValueError("Incomplete hardware calibration")
    # Called under the campaign's calibration lock. Publishing bench last makes
    # bench/profile.json the single commit point for the production dispatcher.
    for stage in ("smoke","bench"):
        target=base/stage
        if target.exists() or target.is_symlink():
            if target.resolve()!=(trial/stage).resolve():
                # A crash can leave only the smoke link from an unpublished trial.
                old=target.resolve()
                if (stage=="smoke" and target.is_symlink() and not (base/"bench").exists() and
                        old.parent.parent==(base/"calibration").resolve() and old.name=="smoke"):
                    from tempfile import TemporaryDirectory
                    with TemporaryDirectory(dir=base) as scratch:
                        link=Path(scratch)/"smoke"
                        link.symlink_to(Path("calibration")/key/stage,target_is_directory=True)
                        os.replace(link,target)
                else:
                    raise ValueError("Another calibration already owns this campaign")
        else:
            target.symlink_to(Path("calibration")/key/stage,target_is_directory=True)
    atomic_json(base/"hardware-profile.json",dict(key=key,revision=spec["revision"],
                machine=profile["machine"],selected=profile["selected"],calibration=str(trial.relative_to(root))))


def inventory(root):
    from .dispatch import fields,gres_count,query
    result=[]
    for line in query("scontrol","show","node","-o").splitlines():
        n=fields(line);node=n.get("NodeName","")
        if not re.fullmatch(r"cluster-node\d+",node):continue
        sample=history(root,node)
        result.append(dict(node=node,state=n.get("State"),partitions=n.get("Partitions"),
             total_gres_gpu=gres_count(n.get("CfgTRES","")),allocated_gres_gpu=gres_count(n.get("AllocTRES","")),
             ram_mib=int(n.get("RealMemory",0)),allocated_ram_mib=int(n.get("AllocMem",0)),
             observed_free_host_ram_mib=n.get("FreeMem"),
             last_cuda_allocation=sample or None))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["inventory"])
    p.add_argument("--root",type=Path,default=Path.cwd())
    a=p.parse_args()
    print(json.dumps(inventory(a.root.resolve()),ensure_ascii=False,indent=2))


def resident_shape(devices):
    return sorted([d["name"],int(d["bytes"])] for d in devices)


def measured_pressure(base,devices):
    profile=read(base/"bench/profile.json")
    chosen=profile["selected"]["batch_size"]
    metrics=read(base/"bench"/f"batch-{chosen:03d}"/"metrics.json")
    used=metrics.get("per_gpu_peak_reserved_bytes",[])
    old_names=metrics.get("resources",{}).get("gpus",[])
    old_sizes=metrics.get("resources",{}).get("vram_bytes",[])
    if old_names and old_names!=[d["name"] for d in devices]:
        return "CUDA ordinal assignment differs from the measured hardware profile"
    if old_sizes and old_sizes!=[d["bytes"] for d in devices]:
        return "CUDA ordinal capacity differs from the measured hardware profile"
    if len(used)!=len(devices):
        return None
    # Preserve ordinal order since balanced device maps can place asymmetric layers.
    if any(d["free_bytes"]<needed for d,needed in zip(devices,used)):
        return "available memory below the calibrated peak reservation"
    return None


def record_production_oom(root,spec,devices):
    """A transiently full device can retry elsewhere. A pristine failure retires this production scope."""
    if not spec.get("fleet_group"):return CUDA_OOM
    base=root/"runs"/spec["campaign"]/spec["slug"]
    state=dict(campaign=spec["campaign"],revision=spec["revision"],repo_id=spec["repo_id"],shape=resident_shape(devices),
               devices=devices,job=os.environ.get("SLURM_JOB_ID"),shard=os.environ.get("SLURM_ARRAY_TASK_ID"),
               at=time.time(),reason="unrecoverable_cuda_oom_on_production")
    if not all(d["free_bytes"]>=.95*d["bytes"] for d in devices):
        atomic_json(base/"production-memory-pressure.json",state)
        return 78
    from .models import lock
    path=base/"hardware-restart.json"
    with lock(path.with_suffix(".lock")):
        if not path.exists() and not (base/"validated/complete.json").exists():
            # A deterministic successor receives a fresh full corpus; no old shard or
            # reference is copied across hardware profiles.
            identity=json.dumps([spec["campaign"],spec["revision"],state["shape"]],separators=(",",":"))
            token=hashlib.sha256(identity.encode()).hexdigest()[:12]
            state["next_campaign"]=spec["fleet_group"]+"-hw-"+token
            atomic_json(path,state)
    return 75


def continuation(root,group,slug,pin):
    campaign=group
    retired=[]
    while True:
        path=root/"runs"/campaign/slug/"hardware-restart.json"
        if not path.is_file():return campaign,retired
        rec=read(path)
        if (rec["revision"]!=pin or rec["campaign"]!=campaign or not
                re.fullmatch(re.escape(group)+r"-hw-[a-f0-9]{12}",rec["next_campaign"]) or
                rec["next_campaign"] in {r["campaign"] for r in retired}):
            raise ValueError("Invalid hardware continuation chain")
        retired.append(rec)
        campaign=rec["next_campaign"]


def release_retired(root,spec):
    from .models import lock,lock_path,model_key
    if not spec.get("retired_campaigns"):return
    campaign,chain=continuation(root,spec["fleet_group"],spec["slug"],spec["revision"])
    if campaign!=spec["campaign"] or spec["retired_campaigns"]!=[r["campaign"] for r in chain]:
        raise ValueError("Hardware continuation changed before cleanup")
    with lock(lock_path(root,spec["repo_id"]),blocking=False):
        for rec in chain:
            if rec["repo_id"]!=spec["repo_id"]:raise ValueError("Foreign checkpoint claim")
            path=root/"manifests/consumers"/model_key(spec["repo_id"])/(rec["campaign"]+".json")
            path.unlink(missing_ok=True)


if __name__=="__main__":main()
