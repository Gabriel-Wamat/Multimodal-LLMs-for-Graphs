"""Start a V2.1 GPU job only where Slurm starts it now; a job is never left pending.

For each eligible (node, partition) the launcher asks ``sbatch --test-only`` for a start
forecast and submits only when the forecast is immediate on that node. The submission carries
a ``--deadline`` equal to its walltime plus a few seconds, so Slurm itself removes a job that
does not start at once; the launcher also cancels a job at the first PENDING observation.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

GRACE_S = 3.0
# Per-user QoS limits observed on Apuana (QOSMaxGRESPerUser / QOSMaxJobsPerUserLimit).
# They are shared with every other project of the same account.
LIMITS = json.loads(os.environ.get("V21_QOS_LIMITS", '{"simple": {"gpus": 2}, "complex": {"jobs": 1}}'))
# cluster-node3 exposes a faulty RTX 3090 (PCI 0000:2c:00.0, "CUDA unknown error") through its GRES.
EXCLUDED = set(filter(None, os.environ.get("V21_EXCLUDE_NODES", "cluster-node3").split(",")))


def sh(cmd, timeout=20):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def fields(line):
    return {w.split("=", 1)[0]: w.split("=", 1)[1] for w in line.split() if "=" in w}


def gres(text):
    hit = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", text or "")
    return int(hit.group(1)) if hit else 0


def minutes(value):
    value = str(value)
    if value.upper() in ("INFINITE", "UNLIMITED"):
        return float("inf")
    day, sep, clock = value.partition("-")
    days, clock = (int(day), clock) if sep else (0, day)
    parts = [int(x) for x in clock.split(":")]
    if len(parts) == 3:
        return days * 1440 + parts[0] * 60 + parts[1] + parts[2] / 60
    if len(parts) == 2:
        return days * 1440 + (parts[0] * 60 + parts[1] if sep else parts[0] + parts[1] / 60)
    return days * 1440 + (parts[0] * 60 if sep else parts[0])


def mem_mib(value):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", str(value), re.I)
    scale = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2, "": 1}[match.group(2).upper()]
    return int(float(match.group(1)) * scale)


def candidates(gpus, cpus, mem, walltime, nodes=None, partitions=None):
    node_rows = sh(["scontrol", "show", "node", "-o"]).stdout.splitlines()
    part_rows = sh(["scontrol", "show", "partition", "-o"]).stdout.splitlines()
    parts = {f["PartitionName"]: f for f in map(fields, part_rows) if "PartitionName" in f}
    need_mem = mem_mib(mem)
    want = minutes(walltime)
    offers = []
    for line in node_rows:
        n = fields(line)
        name = n.get("NodeName", "")
        if not re.fullmatch(r"cluster-node\d+", name) or (nodes and name not in nodes) or name in EXCLUDED:
            continue
        if not set(n.get("State", "").split("+")) <= {"IDLE", "MIXED"}:
            continue
        free_gpu = gres(n.get("CfgTRES")) - gres(n.get("AllocTRES"))
        free_cpu = int(n.get("CPUEfctv", n.get("CPUTot", 0))) - int(n.get("CPUAlloc", 0))
        free_mem = int(n.get("RealMemory", 0)) - int(n.get("AllocMem", 0))
        if free_gpu < gpus or free_cpu < cpus or free_mem < need_mem:
            continue
        for part in n.get("Partitions", "").split(","):
            if partitions and part not in partitions:
                continue
            if not part.startswith(("short-", "long-")):
                continue
            meta = parts.get(part, {})
            if meta.get("State") != "UP" or want > minutes(meta.get("MaxTime", "0")):
                continue
            qos = "complex" if part.endswith("complex") else "simple"
            if gpus > {"simple": 2, "complex": 4}[qos]:
                continue
            offers.append({"node": name, "partition": part, "qos": qos, "free_gpus": free_gpu})
    # Prefer short partitions (shorter queues) and nodes that the request fills best.
    return sorted(offers, key=lambda o: (not o["partition"].startswith("short-"), o["free_gpus"], o["node"]))


def usage():
    """GPUs and jobs this account holds now, per QoS (running jobs count against the limits)."""
    out = sh(["squeue", "--me", "-h", "-t", "RUNNING,CONFIGURING,COMPLETING", "-o", "%q|%b|%D"]).stdout
    held = {}
    for line in out.splitlines():
        qos, tres, nodes = (line.split("|") + ["", "", "1"])[:3]
        hit = re.search(r"gpu(?::[^:,]+)?[:=](\d+)", tres or "")
        gpus = int(hit.group(1)) * int(nodes or 1) if hit else 0
        entry = held.setdefault(qos, {"gpus": 0, "jobs": 0})
        entry["gpus"] += gpus
        entry["jobs"] += 1
    return held


def fits_quota(qos, gpus, held):
    limit = LIMITS.get(qos, {})
    now = held.get(qos, {"gpus": 0, "jobs": 0})
    if "gpus" in limit and now["gpus"] + gpus > limit["gpus"]:
        return False
    if "jobs" in limit and now["jobs"] + 1 > limit["jobs"]:
        return False
    return True


def immediate(text, node, now):
    hit = re.search(r"to start at ([0-9:T-]+).*?on nodes (\S+)", text)
    if not hit or hit.group(2) != node:
        return False
    try:
        start = datetime.fromisoformat(hit.group(1))
    except ValueError:
        return False
    return -10 <= (start - now).total_seconds() <= 2


def state(job):
    out = sh(["squeue", "-h", "-j", str(job), "-o", "%T|%r"]).stdout.strip()
    return out.split("|") if out else ["GONE", ""]


def try_offer(root, offer, a, tag, log):
    latest = (datetime.now() + timedelta(minutes=minutes(a.time), seconds=8)).strftime("%Y-%m-%dT%H:%M:%S")
    flags = ["--parsable", "--nodes=1", "--ntasks=1", "--no-requeue", "--signal=B:USR1@180",
             f"--chdir={root}", f"--partition={offer['partition']}", f"--qos={offer['qos']}",
             f"--nodelist={offer['node']}", f"--gres=gpu:{a.gpus}", f"--mem={a.mem}",
             f"--cpus-per-task={a.cpus}", f"--time={a.time}", f"--deadline={latest}",
             f"--job-name={tag}", f"--output={log}", str(root / "scripts/v21_gpu.sh"), str(root), *a.command]
    forecast = sh(["sbatch", "--test-only", *flags])
    text = (forecast.stdout + forecast.stderr).strip()
    if forecast.returncode or not immediate(text, offer["node"], datetime.now()):
        return None, "forecast: " + " ".join(text.split())[:200]
    submit = sh(["sbatch", *flags])
    job = submit.stdout.strip().split(";")[0]
    if submit.returncode or not job.isdigit():
        return None, "submit: " + " ".join((submit.stderr or submit.stdout).split())[:200]
    until = time.monotonic() + GRACE_S
    while True:
        st, reason = state(job)
        if st in ("RUNNING", "COMPLETING", "COMPLETED", "GONE"):
            return job, st
        if st == "PENDING" or time.monotonic() >= until:
            sh(["scancel", job])
            return None, f"pending ({reason}), cancelled"
        time.sleep(0.25)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--mem", default="48G")
    p.add_argument("--time", default="02:00:00")
    p.add_argument("--nodes", help="Comma-separated nodes allowed (one GPU class per model)")
    p.add_argument("--partitions", help="Comma-separated partitions allowed")
    p.add_argument("--name", default="v21")
    p.add_argument("--retry-seconds", type=int, default=0, help="Keep trying from the login node this long")
    p.add_argument("--receipt", type=Path, help="Write the admitted job id here")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.command and a.command[0] == "--":
        a.command = a.command[1:]
    if not a.command:
        p.error("command required")
    if os.environ.get("SLURM_JOB_ID") or not re.fullmatch(r"slurm-client[12]", socket.gethostname().split(".")[0]):
        raise SystemExit("Launch from an Apuana login node")
    root = a.root.resolve()
    (root / "logs/v21").mkdir(parents=True, exist_ok=True)
    nodes = set(a.nodes.split(",")) if a.nodes else None
    partitions = set(a.partitions.split(",")) if a.partitions else None
    deadline = time.monotonic() + a.retry_seconds
    attempts = []
    blocked_note = None
    while True:
        held = usage()
        offers = [o for o in candidates(a.gpus, a.cpus, a.mem, a.time, nodes, partitions)
                  if fits_quota(o["qos"], a.gpus, held)]
        note = json.dumps({"waiting_for": "account quota" if not offers else None, "held": held})
        if not offers and note != blocked_note:
            print(json.dumps({"at": time.time(), "state": "waiting", "held": held}), flush=True)
            blocked_note = note
        refused = set()
        for offer in offers:
            if offer["qos"] in refused:
                continue
            tag = f"{a.name}-{uuid4().hex[:10]}"
            log = root / "logs/v21" / f"{tag}-%j.out"
            job, why = try_offer(root, offer, a, tag, log)
            attempts.append({**offer, "tag": tag, "result": why, "job": job, "at": time.time()})
            print(json.dumps(attempts[-1]), flush=True)
            if "QOSMax" in why:
                refused.add(offer["qos"])
            if job:
                if a.receipt:
                    a.receipt.parent.mkdir(parents=True, exist_ok=True)
                    a.receipt.write_text(json.dumps({"job": job, "tag": tag, **offer,
                                                     "log": str(log).replace("%j", job)}) + "\n")
                return 0
        if time.monotonic() >= deadline:
            return 75
        time.sleep(20 if not offers else 45)


if __name__ == "__main__":
    sys.exit(main())
