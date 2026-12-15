"""Round-trip timing with a real zero-GRES Slurm compute peer and login controller."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
from uuid import uuid4

from . import mailbox
from .models import atomic_json

POLL=.025


def wait(get, timeout):
    end=time.monotonic()+timeout
    while True:
        val=get()
        if val is not None:return val
        if time.monotonic()>=end:return None
        time.sleep(POLL)


def disk_read(f):
    try:return json.loads(f.read_bytes())
    except FileNotFoundError:return None


def peer(f,timeout,mode):
    root=f.parent
    nonce=uuid4().hex
    if mode=="compute":
        host=socket.gethostname().split(".")[0]
        jid=os.environ["SLURM_JOB_ID"]
        if not re.fullmatch(r"cluster-node\d+",host):raise RuntimeError("Expected SLURM compute host")
        job=subprocess.check_output(["scontrol","show","job",jid,"-o"],text=True)
        tres=[x for x in job.split() if x.startswith(("AllocTRES=","TRES=","TresPerNode="))]
        if any(re.search(r"gres[/:]gpu(?:=|:)[1-9]",x) for x in tres):raise RuntimeError("This probe must request zero GPUs")
        mailbox.put(f,"compute",dict(host=host,job=jid,tres=tres))
    else:
        host=socket.gethostname().split(".")[0]
        if not re.fullmatch("slurm-client[12]",host):raise RuntimeError("Expected SLURM login host")
        mailbox.put(f,"login",dict(host=host))
        if wait(lambda:mailbox.state(f).get("compute"),3600) is None:raise RuntimeError("Compute peer unavailable")
    if wait(lambda:mailbox.state(f).get("login"),120) is None:raise RuntimeError("Login peer unavailable")
    rows=[]
    def mb(k): return mailbox.state(f).get(k)
    for method,n in (("stable",12),("atomic",6)):
        for initiator in ("login","compute"):
            for i in range(n):
                prefix=f"{method}-{initiator}-{i}"
                ask,reply=prefix+"-req",prefix+"-ack"
                reqfile=root/(ask+".json");ackfile=root/(reply+".json")
                if mode==initiator:
                    if method=="atomic" and disk_read(ackfile) is not None:raise RuntimeError("Not a fresh target")
                    if wait(lambda:mb(prefix+"-armed"),2*timeout+4) is None:raise RuntimeError("Peer synchronization timed out: "+prefix)
                    t0=time.monotonic_ns()
                    if method=="stable":mailbox.put(f,ask,nonce)
                    else:atomic_json(reqfile,nonce)
                    answer=wait((lambda:mb(reply)) if method=="stable" else (lambda:disk_read(ackfile)),timeout)
                    elapsed=(time.monotonic_ns()-t0)/1e6
                    if answer is not None and answer!=nonce:raise ValueError("Corrupt nonce")
                    rows.append({"method":method,"initiator":initiator,"trial":i,"rtt_ms":elapsed,"ok":answer==nonce})
                    mailbox.put(f,prefix+"-done",True)
                else:
                    if method=="atomic" and disk_read(reqfile) is not None:raise RuntimeError("Not a fresh target")
                    mailbox.put(f,prefix+"-armed",True)
                    value=wait((lambda:mb(ask)) if method=="stable" else (lambda:disk_read(reqfile)),timeout)
                    if value is not None:
                        if method=="stable":mailbox.put(f,reply,value)
                        else:atomic_json(ackfile,value)
                    if wait(lambda:mb(prefix+"-done"),timeout+4) is None:raise RuntimeError("No trial completion")
    mailbox.put(f,"rows-"+mode,rows)
    if mode=="login":
        other=wait(lambda:mb("rows-compute"),timeout+10)
        if other is None:raise RuntimeError("Missing compute measurements")
        raw=rows+other
        summary=[]
        for method in ("stable","atomic"):
            for side in ("login","compute"):
                obs=[r["rtt_ms"] for r in raw if r["method"]==method and r["initiator"]==side and r["ok"]]
                total=sum(1 for r in raw if r["method"]==method and r["initiator"]==side)
                s=sorted(obs)
                summary.append(dict(method=method,initiator=side,n=total,ok=len(s),
                                    p50_ms=statistics.median(s) if s else None,
                                    p95_ms=s[math.ceil(len(s)*.95)-1] if s else None,max_ms=max(s) if s else None))
        result={"login":mb("login"),"compute":mb("compute"),"poll_s":POLL,"timeout_s":timeout,
                "filesystem":subprocess.check_output(["findmnt","-T",str(root),"-n","-o","FSTYPE,SOURCE"],text=True).strip(),
                "summary":summary,"observations":raw}
        atomic_json(root/"report.json",result)
        print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("init","login","compute"))
    p.add_argument("folder",type=Path);p.add_argument("--timeout",type=float,default=10)
    a=p.parse_args(); path=a.folder.resolve()/"mailbox.ndjson"
    if a.mode=="init":mailbox.create(path)
    else:peer(path,a.timeout,a.mode)


if __name__=="__main__":
    main()
