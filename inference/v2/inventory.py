"""Capture SLURM resources on the Apuana login and networking/storage on a CPU compute allocation."""
import argparse
from datetime import datetime, timezone
import getpass
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

from .dispatch import fields
from .models import atomic_json, require_cpu_job


def observe(*args):
    exe = shutil.which(args[0])
    if not exe:
        return {"available": False, "reason": "command unavailable"}
    try:
        run = subprocess.run([exe, *args[1:]], text=True, capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": str(exc)}
    return {"available": run.returncode == 0, "stdout": run.stdout.strip(), "stderr": run.stderr.strip()}


def selected(command, keys):
    if not command["available"]:
        return command
    rows = (fields(line) for line in command["stdout"].splitlines())
    return [{k: row[k] for k in keys if k in row} for row in rows]


def capture(root, mode):
    host = socket.gethostname().split(".")[0]
    when = datetime.now(timezone.utc)
    out = dict(host=host, observed_utc=when.isoformat(), mode=mode)
    if mode == "login":
        if not re.fullmatch(r"slurm-client[12]", host):
            raise RuntimeError("Run login inventory on the Apuana")
        out["nodes"] = selected(observe("scontrol", "show", "node", "-o"),
            ("NodeName", "Partitions", "State", "Gres", "CfgTRES", "AllocTRES", "CPUTot", "CPUAlloc", "RealMemory", "AllocMem", "FreeMem", "TmpDisk"))
        out["partitions"] = selected(observe("scontrol", "show", "partition", "-o"),
            ("PartitionName", "Nodes", "MaxTime", "MaxNodes", "AllowQos", "State", "TRES", "AllowAccounts"))
        cfg = observe("scontrol", "show", "config")
        out["controller"] = [l.strip() for l in cfg.get("stdout", "").splitlines()
                             if l.strip().split(" ",1)[0] in {"MaxArraySize","SchedulerType","SelectType","SelectTypeParameters","SLURM_VERSION","SlurmctldHost[0]","MinJobAge","AccountingStorageType"}]
        assocs = observe("scontrol", "show", "assoc_mgr", "flags=assoc")
        out["account_partitions"] = [l for l in assocs.get("stdout","").splitlines() if f"UserName={getpass.getuser()}(" in l]
        qos = observe("scontrol", "show", "assoc_mgr", "flags=qos")
        limits = {}
        current = None
        in_user_limits = False
        uid = ""
        for line in qos.get("stdout","").splitlines():
            line = line.strip()
            if line.startswith("QOS="):
                current = line[4:].split("(")[0]
                in_user_limits = False
                uid = ""
            if line=="User Limits":
                in_user_limits = True
            if line.isdigit() and in_user_limits:
                uid = line
            if current in ("simple","complex") and in_user_limits and "MaxTRESPU=" in line:
                sample = limits.get(current, {})
                if not sample or uid == str(os.getuid()):
                    limits[current] = {"limits": re.sub(r"\([^)]*\)", "", line),
                                       "scope": "observed for this user" if uid==str(os.getuid()) else "QoS user-limit record"}
        out["qos_per_user_limits"] = limits
    else:
        require_cpu_job()
        out["job"] = os.environ["SLURM_JOB_ID"]
        out["allocation"] = selected(observe("scontrol","show","job",out["job"],"-o"),
            ("JobId","Partition","QOS","NodeList","NumCPUs","TRES","AllocTRES","MinMemoryNode"))
        out["network_interfaces"] = observe("ip","-brief","link","show","up")
        rates = {}
        physical = {}
        for nic in Path("/sys/class/net").iterdir():
            try:
                mbps = int((nic/"speed").read_text().strip())
                if mbps > 0 and (nic/"operstate").read_text().strip()=="up":
                    rates[nic.name] = mbps
                    if (nic/"device").exists():
                        physical[nic.name] = mbps
            except (OSError, ValueError):
                continue
        out["physical_link_mbps"] = physical
        out["reported_link_mbps"] = rates
        out["network_note"] = "Negotiated interface rate only; NCCL and model transfer results are measured separately."
    out["storage"] = {}
    for kind, p in (("project",root), ("job_tmp",Path(os.environ.get("SLURM_TMPDIR","/tmp")))):
        space = shutil.disk_usage(p)
        out["storage"][kind] = dict(path=str(p),total_bytes=space.total,free_bytes=space.free,
                                    mount=observe("findmnt","-T",str(p),"-n","-o","SOURCE,FSTYPE,TARGET"))
    out["user_quota"] = observe("quota","-s")
    path=root/"reports/inventario"/(mode+"-"+host+"-"+when.strftime("%Y%m%dT%H%M%SZ")+".json")
    atomic_json(path,out)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["login","cpu"])
    p.add_argument("--root",type=Path,default=Path.cwd())
    args=p.parse_args()
    print(capture(args.root.resolve(),args.mode))
