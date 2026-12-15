"""Cross-host lock, crash recovery and per-writer mailbox tests. No model or GPU is used."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time
from uuid import uuid4
from . import mailbox,nfs_lock
from .models import atomic_json


def wait(get,timeout=20):
    start=time.monotonic()
    while time.monotonic()-start < timeout:
        value=get()
        if value is not None:return value
        time.sleep(.025)
    raise TimeoutError("NFS peer did not acknowledge within "+str(timeout))


def exchange(folder,mode):
    me=folder/(mode+".ndjson")
    peer=folder/(("compute" if mode=="login" else "login")+".ndjson")
    def put(k,v=True):mailbox.put(me,k,v)
    def seen(k,timeout=20):return wait(lambda:mailbox.state(peer).get(k),timeout)
    host=socket.gethostname().split(".")[0]
    job=os.environ.get("SLURM_JOB_ID","")
    tres=None
    if mode=="compute":
        if not job.isdecimal() or not re.fullmatch(r"cluster-node[0-9]+",host):raise ValueError("Expected compute allocation")
        info=subprocess.check_output(["scontrol","show","job",job,"-o"],text=True)
        tres=[x for x in info.split() if x.startswith(("TRES=","AllocTRES=","TresPerNode=","ReqTRES="))]
        if not any("cpu=" in x for x in tres) or any("gpu" in x for x in tres):raise ValueError("Expected confirmed zero GRES")
    put("hello",dict(host=host,job=job,tres=tres,options=subprocess.check_output(["findmnt","-T",str(folder),"-no","OPTIONS"],text=True).strip()))
    other=seen("hello",90)
    path=folder/"shard.lock"
    def blocked(shared=False):
        try:
            with nfs_lock.lock(path,shared=shared,blocking=False):pass
        except BlockingIOError:
            return True
        return False
    if mode=="login":
        with (folder/"legacy.lock").open("a+") as f:
            fcntl.flock(f,fcntl.LOCK_EX);put("oldheld");old=seen("legacy-cross-host-success")
        with nfs_lock.lock(path):
            put("writer");e=seen("writer-fenced")
            if e!=[True,True]:raise ValueError("Exclusive lock failed to fence readers or writers")
        put("writer-released")
        with nfs_lock.lock(path,shared=True):
            put("reader");v=seen("shared-fenced")
            if v!=[True,True]:raise ValueError("Shared lock failed to allow shared and fence exclusive")
        put("reader-released")
        for direction in ("login","compute"):
            for i in range(6):
                k=f"{direction}-{i}"
                if direction=="login":
                    a=uuid4().hex;start=time.monotonic_ns();put(k+"-running",a)
                    b=seen(k+"-assignment")
                    if b[0]!=a:raise ValueError("challenge mismatch")
                    put(k+"-ready",b[1]);go=seen(k+"-go")
                    if go!=b[1]:raise ValueError("controller did not commit")
                    elapsed=(time.monotonic_ns()-start)/1e6;put(k+"-accepted",elapsed)
                else:
                    a=seen(k+"-running");b=uuid4().hex;put(k+"-assignment",[a,b])
                    if seen(k+"-ready")!=b:raise ValueError("peer did not prove ownership")
                    put(k+"-go",b);seen(k+"-accepted")
        seen("crashed-holder")
        # Real peer exits while holding the server gate. Terminal Slurm status proves death.
        deadline=time.monotonic()+45
        while True:
            try:
                with nfs_lock.lock(path,blocking=False):pass
                break
            except BlockingIOError:
                if time.monotonic()>deadline:raise TimeoutError("Orphaned compute lease could not be reclaimed")
                time.sleep(.5)
        channels=[mailbox.state(folder/(m+".ndjson")) for m in ("login","compute")]
        groups=[[ch[f"{m}-{i}-accepted"] for i in range(6)] for ch,m in zip(channels,("login","compute"))]
        result=dict(login=mailbox.state(me)["hello"],compute=other,legacy_flock_cross_host_acquired=old,
                    exclusive_blocked_reader_writer=e,shared_allowed_reader_blocked_writer=v,
                    recovered_after_compute_exit=True,handshake_rtt_ms=dict(zip(("login","compute"),groups)))
        atomic_json(folder/"report.json",result);print(json.dumps(result),flush=True)
    else:
        seen("oldheld")
        with (folder/"legacy.lock").open("a+") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);old=True
            except BlockingIOError:old=False
        put("legacy-cross-host-success",old)
        seen("writer");put("writer-fenced",[blocked(),blocked(shared=True)]);seen("writer-released")
        seen("reader")
        with nfs_lock.lock(path,shared=True,blocking=False): shared_ok=True
        put("shared-fenced",[shared_ok,blocked()])
        seen("reader-released")
        for direction in ("login","compute"):
            for i in range(6):
                k=f"{direction}-{i}"
                if direction=="compute":
                    a=uuid4().hex;start=time.monotonic_ns();put(k+"-running",a)
                    b=seen(k+"-assignment")
                    if b[0]!=a:raise ValueError("challenge mismatch")
                    put(k+"-ready",b[1]);go=seen(k+"-go")
                    if go!=b[1]:raise ValueError("controller did not commit")
                    put(k+"-accepted",(time.monotonic_ns()-start)/1e6)
                else:
                    a=seen(k+"-running");b=uuid4().hex;put(k+"-assignment",[a,b])
                    if seen(k+"-ready")!=b:raise ValueError("peer did not prove ownership")
                    put(k+"-go",b);seen(k+"-accepted")
        with nfs_lock.lock(path):
            put("crashed-holder",job)
            os._exit(0)  # Intentional crash of this synthetic zero-GRES process, bypassing finally.


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("side",choices=["init","login","compute"]);p.add_argument("folder",type=Path)
    a=p.parse_args()
    if a.side=="init":
        for name in ("login","compute"):mailbox.create(a.folder/(name+".ndjson"))
    else:exchange(a.folder,a.side)
