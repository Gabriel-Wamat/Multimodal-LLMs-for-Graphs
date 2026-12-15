"""Exclude a node only when Slurm's complete set of free registered indices is proven faulty."""
import os
from pathlib import Path
import re
import subprocess
import time

from . import mailbox
from .models import atomic_json,lock,read

CONFIRMATION_S=1800
CACHE_S=5
POLICY="manifests/fleet/gres-index-health.json"


def load(path):
    try:
        value=read(path)
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError):return {}


def query_indices(*cmd):
    return subprocess.check_output(cmd,text=True,timeout=2,stderr=subprocess.DEVNULL)


def indices(value):
    """Only explicit numeric IDs or closed integer ranges. Unspecified, shared or MIG => unknown."""
    if not isinstance(value,str) or not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*",value):return None
    out=set()
    for item in value.split(","):
        lo,_,hi=item.partition("-")
        start,end=int(lo),int(hi or lo)
        if end<start or end>1023:return None
        subset=set(range(start,end+1))
        if out & subset:return None
        out.update(subset)
    return out


def members(text,node):
    rows=[line.strip() for line in text.splitlines() if re.match(r"^\s*Nodes="+re.escape(node)+r"(?:\s|$)",line)]
    if len(rows)!=1:return None
    found=re.search(r"(?:^|\s)GRES=(\S+)",rows[0])
    if not found:return None
    value=found.group(1)
    if value in {"(null)","NONE","N/A"}:return set()
    # The binding validated for this site is homogeneous, untyped Slurm GPU GRES.
    m=re.fullmatch(r"gpu:(\d+)\(IDX:([0-9,-]+)\)",value)
    if not m:return None
    ids=indices(m[2])
    return ids if ids is not None and len(ids)==int(m[1]) else None


def occupied(root,node,record,total,count,rpc,now):
    base=root/"manifests/dispatch-cache/gres-index-occupancy"
    path=base/(node+".json")
    key=[record.get(k) for k in ("BootTime","SlurmdStartTime","CfgTRES","AllocTRES","Gres")]
    def valid(row):return row.get("snapshot")==key and 0<=now-row.get("at",0)<CACHE_S
    cached=load(path)
    if valid(cached):return cached.get("indices")
    # All trials, partitions, interpreters and supervisors share this one five-second sample.
    # A concurrent observer can proceed optimistically while the first fills an empty cache.
    try:
        with lock(path.with_suffix(".lock"),blocking=False):
            cached=load(path)
            if valid(cached):return cached.get("indices")
            union=set()
            try:
                deadline=time.monotonic()+3
                jobs=rpc("squeue","--noheader","--nodelist="+node,"--states=RUNNING,COMPLETING,SUSPENDED,CONFIGURING",
                         "--format=%i").splitlines()
                if len(jobs)>12:raise ValueError("ambiguous occupancy")
                for raw in jobs:
                    if time.monotonic()>=deadline:raise ValueError("index sampling budget expired")
                    job=raw.strip()
                    if not re.fullmatch(r"[0-9]+(?:_[0-9]+)?",job):raise ValueError("ambiguous job identifier")
                    used=members(rpc("scontrol","-d","show","job",job),node)
                    if used is None or union & used:raise ValueError("ambiguous GPU allocation")
                    union.update(used)
                known=sorted(union) if len(union)==count and union<=set(range(total)) else None
            except (OSError,RuntimeError,subprocess.SubprocessError,ValueError):
                known=None
            # Persist no identities, descriptions, names, commands or job IDs.
            atomic_json(path,{"at":now,"snapshot":key,"indices":known})
            return known
    except (OSError,ValueError):return None


def mapping(root,node,cfg):
    relative=Path(cfg["inventory"])
    if relative.is_absolute() or ".." in relative.parts:return {}
    inv=load(root/relative)
    if inv.get("node")!=node or str(inv.get("job"))!=str(cfg["inventory_job"]):return {}
    rules=[line for line in inv["gres"] if re.search(r"(?:^| )NodeName="+re.escape(node)+r"(?: |$)",line) and "Name=gpu " in line]
    if len(rules)!=1 or " AutoDetect=off " not in (" "+rules[0]+" "):return {}
    files=re.search(r"(?:^| )File=/dev/nvidia\[([0-9]+)-([0-9]+)\](?: |$)",rules[0])
    if not files or int(files[1])>int(files[2]) or int(files[2])>1023:return {}
    pci={}
    for gpu in inv["driver"]:
        minor=int(gpu["Device Minor"])
        value=gpu["Bus Location"].lower()
        if minor in pci or not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]",value):return {}
        pci[minor]=value
    # Files not registered in gres.conf are deliberately absent from this mapping.
    return {idx:pci[minor] for idx,minor in enumerate(range(int(files[1]),int(files[2])+1))}


def confirmed_index(event,known):
    if event.get("category")!="cuda_access" or event.get("state")!="incompatible" or event.get("allocated_gpus")!=1:return None
    env=event.get("visibility_env",{})
    assigned=indices(env.get("SLURM_JOB_GPUS"))
    if not assigned or len(assigned)!=1 or ("SLURM_STEP_GPUS" in env and indices(env["SLURM_STEP_GPUS"])!=assigned):return None
    idx=next(iter(assigned))
    fault=re.search(r"Unable to determine the device handle for GPU\d+:\s*([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]):",event.get("smi",{}).get("output",""),re.I)
    return idx if fault and known.get(idx)==fault[1].lower() else None


def event_at(root,node,event_file):
    p=Path(event_file)
    if p.parent!=Path("manifests/hardware/nodes")/node/"cuda-access-events":return {}
    event=load(root/p)
    return event if event.get("host")==node else {}


def known_mapping(root,node,cfg):
    registered=mapping(root,node,cfg)
    known={}
    for raw,fault in cfg["faults"].items():
        idx=int(raw)
        if registered.get(idx)!=fault["pci"].lower():return {},{}
        # Confirm the initial assertion from an actual immutable receipt for this exact IDX/BDF.
        if confirmed_index(event_at(root,node,fault["evidence"]),{idx:registered[idx]})!=idx:return {},{}
        known[idx]=registered[idx]
    return registered,known


def record_repair(root,node,torch):
    # A successful preflight on exactly the registered, previously faulty GPU supersedes
    # older negative observations. A later failure can re-establish a fresh confirmation.
    cfgs=load(root/POLICY).get("nodes",{})
    cfg=cfgs.get(node) if isinstance(cfgs,dict) else None
    if not isinstance(cfg,dict):return
    assigned=indices(os.environ.get("SLURM_JOB_GPUS"))
    if not assigned or len(assigned)!=1:return
    if "SLURM_STEP_GPUS" in os.environ and indices(os.environ["SLURM_STEP_GPUS"])!=assigned:return
    idx=next(iter(assigned))
    try:
        if str(idx) not in cfg["faults"]:return
        _,known=known_mapping(root,node,cfg)
        if idx not in known:return
        inventory=load(root/cfg["inventory"])
        expected=[g["GPU UUID"].lower().removeprefix("gpu-") for g in inventory["driver"]
                  if g["Bus Location"].lower()==known[idx]]
        observed=str(getattr(torch.cuda.get_device_properties(0),"uuid","")).lower().removeprefix("gpu-")
        if len(expected)==1 and observed and observed==expected[0]:
            atomic_json(root/"manifests/hardware/nodes"/node/"cuda-access-repairs"/f"{idx}.json",
                        {"at":time.time(),"index":idx,"pci":known[idx],"uuid":observed,"job":os.environ.get("SLURM_JOB_ID")})
    except (ValueError,TypeError,KeyError,OSError,RuntimeError,AttributeError):return


def evaluate(root,offers,node_rows,rpc=query_indices,now=None):
    from .dispatch import fields,gres_count
    cfgs=load(root/POLICY).get("nodes",{})
    if not isinstance(cfgs,dict) or not cfgs:return set(),{}
    now=time.time() if now is None else now
    wanted={c["node"] for c in offers}
    blocked=set();attributed={}
    for row in map(fields,node_rows.splitlines()):
        node=row.get("NodeName")
        if node not in wanted or node not in cfgs:continue
        try:
            cfg=cfgs[node]
            if (row.get("Gres")!=cfg["gres"] or row.get("BootTime")!=cfg["boot_time"]
                    or row.get("SlurmdStartTime")!=cfg["slurmd_start_time"]):continue
            registered,known=known_mapping(root,node,cfg)
            total=gres_count(row.get("CfgTRES","")); used=gres_count(row.get("AllocTRES",""))
            if not known or len(registered)!=total or not 0<=used<total:continue
            base=root/"manifests/hardware/nodes"/node
            events={f["evidence"] for f in cfg["faults"].values()}
            channel=base/"cuda-access.ndjson"
            if channel.is_file():events.update(r["event"] for r in mailbox.state(channel).values() if 0<=now-r["at"]<CONFIRMATION_S)
            bad=set()
            for file in events:
                event=event_at(root,node,file)
                idx=confirmed_index(event,known)
                if idx is None or not 0<=now-event["at"]<CONFIRMATION_S:continue
                repair=load(base/"cuda-access-repairs"/f"{idx}.json")
                if repair.get("pci")!=known[idx] or repair["at"]<event["at"]:bad.add(idx)
            attributed[node]=known
            if total-used>len(bad):continue  # Any newly released healthy slot is eligible on this very snapshot.
            ids=occupied(root,node,row,total,used,rpc,now) if used else []
            if ids is not None and set(registered).difference(ids)<=bad:blocked.add(node)
        except (KeyError,TypeError,ValueError,AttributeError,OSError):
            continue
    return blocked,attributed
