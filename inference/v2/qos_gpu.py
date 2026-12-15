"""Short-lived, per-UID GPU headroom from the Apuana Slurm controller."""
import os
import re
import subprocess
import time

from .models import atomic_json,lock,read


TTL_S=5


def parse(text,uid):
    """Return only explicit numeric (limit, use) pairs for this UID's exact QoS section."""
    scope=None
    user_limits=False
    own=False
    records={}
    for raw in text.splitlines():
        line=raw.strip()
        if line.startswith("QOS="):
            header=re.fullmatch(r"QOS=(simple|complex)\([0-9]+\)",line)
            scope=header[1] if header else None
            user_limits=own=False
        elif line.endswith(" Limits"):
            user_limits=line=="User Limits"
            own=False
        elif user_limits and line.isdecimal():
            own=line==str(uid)
        elif scope and own and line.startswith("MaxTRESPU="):
            terms=[v for v in line.partition("=")[2].split(",") if v.startswith("gres/gpu=")]
            pair=re.fullmatch(r"gres/gpu=([0-9]+)\(([0-9]+)\)",terms[0]) if len(terms)==1 else None
            # Duplicate records under one QoS are ambiguous, even if their numbers match.
            if scope in records or pair is None:
                records[scope]=None
            else:
                records[scope]={"limit":int(pair[1]),"used":int(pair[2])}
    return {scope:v for scope,v in records.items() if v is not None}


def controller_view():
    return subprocess.check_output(["scontrol","show","assoc_mgr","flags=qos"],
                                   text=True,timeout=2,stderr=subprocess.DEVNULL)


def cached(path,now):
    try:
        row=read(path)
        if not isinstance(row,dict) or not 0<=now-row["at"]<TTL_S:return None
        by_qos=row["by_qos"]
        if not isinstance(by_qos,dict):return None
        for data in by_qos.values():
            if not isinstance(data,dict) or not all(type(data.get(k)) is int and data[k]>=0 for k in ("limit","used")):
                return None
        return by_qos
    except (KeyError,OSError,TypeError,ValueError):return None


def snapshot(root):
    """One controller call per short window across the experiment's independent login searches."""
    uid=os.getuid()
    path=root/"manifests/dispatch-cache"/f"gpu-qos-{uid}.json"
    current=cached(path,time.time())
    if current is not None:return current
    try:
        with lock(path.with_suffix(".lock"),blocking=False):
            now=time.time()
            current=cached(path,now)
            if current is not None:return current
            try:
                data=parse(controller_view(),uid)
            except (OSError,subprocess.SubprocessError,UnicodeError):
                data={}
            # Store only this UID's counters. Raw controller replies include other accounts.
            atomic_json(path,{"at":now,"by_qos":data})
            return data
    except BlockingIOError:
        # Give a concurrent live refresh a brief opportunity to publish. No unbounded
        # lock wait and no second RPC if the controller's first response is slow.
        for _ in range(3):
            time.sleep(.04)
            current=cached(path,time.time())
            if current is not None:return current
    except OSError:
        pass
    return {}


def eligible(root,spec,offers):
    if not offers:return offers
    limits=snapshot(root)
    if not limits:return offers
    result=[]
    for offer in offers:
        counter=limits.get(offer["qos"])
        requested=2 if spec["stage"]=="scaling" else offer.get("requested_gpus",spec["gpus"])
        if counter is None or counter["used"]+requested<=counter["limit"]:
            result.append(offer)
    return result
