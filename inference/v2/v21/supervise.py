"""Login-node supervisor of campaign V2.1: keeps GPU runners and CPU downloads going.

* A GPU runner is submitted only when the account quota has room and Slurm forecasts an
  immediate start; a submitted job observed pending is cancelled (never
  left in the queue). The runner then takes model after model inside its allocation.
* Downloads run in one CPU-only job at a time, in queue order, a bounded number ahead.
* New four-model milestones are appended to ``reports/v21/eventos.jsonl``.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from . import launch

NODE_CLASS = {"cluster-node2": "3090", "cluster-node4": "3090", "cluster-node5": "3090",
              "cluster-node7": "A100", "cluster-node9": "A100"}
CONTROL_PYTHON = Path.home() / "sistemas-inteligentes-hibridos/.venv-control/bin/python"


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def my_jobs():
    out = launch.sh(["squeue", "--me", "-h", "-o", "%i|%j|%T|%N"]).stdout
    return [dict(zip(("job", "name", "state", "node"), line.split("|"))) for line in out.splitlines() if line]


def ready(root, repo_id, revision):
    sys.path.insert(0, str(root))
    from v2.models import manifest_path
    rec = read(manifest_path(root, repo_id), {})
    return rec.get("state") == "ready" and rec.get("revision") == revision


def pending_models(root, queue):
    campaign = queue["campaign"]
    rows = []
    for m in queue["models"]:
        home = root / "runs" / campaign / m["slug"] / "production"
        if m.get("deferred") or (home / "complete.json").exists():
            continue
        failures = read(home / "failures.json", {})
        run = read(home / "run.json")
        rows.append(dict(m, ready=ready(root, m["repo_id"], m["revision"]),
                         pinned_class=(run or {}).get("scientific", {}).get("gpu_class"),
                         failures=failures))
    return rows


def wanted_runners(root, queue, jobs):
    """(class, gpus) runner shapes still needed: ready, unclaimed models minus live runners.

    A100 first (fastest, fits every model); a class without nodes here is never asked for.
    """
    runners = [j for j in jobs if j["name"].startswith("v21-run")]
    live = {}
    for j in runners:
        key = (NODE_CLASS.get(j["node"]), int(j["name"].split("-")[2][1:]))
        live[key] = live.get(key, 0) + 1
    demand = {}
    for m in pending_models(root, queue):
        if not m["ready"]:
            continue
        holder = read(root / "runs" / queue["campaign"] / m["slug"] / "production/claim.json", {})
        if holder and any(j["job"] == str(holder.get("job")) for j in jobs):
            continue
        classes = [c for c in ("A100", "3090") if c in m["classes"] and m["failures"].get(c, 0) < 2]
        if m["pinned_class"]:
            classes = [c for c in classes if any(c in name for name in m["pinned_class"])]
        if classes:
            demand.setdefault((classes[0], m["gpus"]), []).append(classes)
    shapes = []
    for (cls, gpus), models in demand.items():
        for _ in range(max(0, len(models) - live.get((cls, gpus), 0))):
            shapes.append((cls, gpus))
    # Models that can also use a 3090 fall back to it when no A100 is offered.
    shapes.sort(key=lambda s: (s[0] != "A100", s[1]))
    return shapes


def start_runner(root, cls, gpus, hours, log):
    held = launch.usage()
    nodes = [n for n, c in NODE_CLASS.items() if c == cls]
    if not nodes:
        return None
    mem = "60G" if gpus == 1 else "180G"
    args = argparse.Namespace(gpus=gpus, cpus=8 * gpus, mem=mem, time=f"{hours:02d}:00:00",
                              command=["envs/vllm/bin/python", "-m", "v2.v21.runner", "--root", str(root),
                                       "--python", "envs/vllm/bin/python"])
    for offer in launch.candidates(gpus, args.cpus, mem, args.time, set(nodes), None):
        if not launch.fits_quota(offer["qos"], gpus, held):
            continue
        tag = f"v21-run-g{gpus}-{uuid4().hex[:8]}"
        job, why = launch.try_offer(root, offer, args, tag, root / "logs/v21" / f"{tag}-%j.out")
        log(event="runner offer", cls=cls, gpus=gpus, **offer, result=why, job=job)
        if job:
            return job
        if "QOSMax" in why:
            held = launch.usage()
    return None


def fetch_running(jobs):
    return any(j["name"].startswith("v21-fetch") for j in jobs)


def start_fetch(root, queue, ahead_gb, log):
    todo, budget = [], 0.0
    for m in pending_models(root, queue):
        if m["ready"]:
            continue
        if budget + m["weights_gb"] > ahead_gb and todo:
            break
        todo.append(m["repo_id"])
        budget += m["weights_gb"]
    if not todo:
        return None
    for part, limit in (("long-simple", "1-00:00:00"), ("install", "00:30:00")):
        deadline = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + (86400 if part == "long-simple" else 1800) + 180))
        flags = ["--parsable", f"--job-name=v21-fetch-{uuid4().hex[:6]}", f"--partition={part}", "--qos=simple",
                 f"--time={limit}", f"--deadline={deadline}", "--mem=8G", "--cpus-per-task=4", f"--chdir={root}",
                 f"--output={root}/logs/v21/%x-%j.log", str(root / "scripts/v21_fetch.sh"), str(root),
                 str(CONTROL_PYTHON), *(todo if part == "long-simple" else todo[:1])]
        test = launch.sh(["sbatch", "--test-only", *flags[1:]])
        text = test.stdout + test.stderr
        hit = re.search(r"to start at (\S+)", text)
        if not hit or abs(time.mktime(time.strptime(hit.group(1), "%Y-%m-%dT%H:%M:%S")) - time.time()) > 30:
            continue
        sub = launch.sh(["sbatch", *flags])
        job = sub.stdout.strip().split(";")[0]
        log(event="fetch", partition=part, repos=todo, job=job, err=sub.stderr.strip()[-300:])
        return job
    log(event="fetch not immediate", repos=todo)
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--ahead-gb", type=float, default=250)
    p.add_argument("--once", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"slurm-client[12]", socket.gethostname().split(".")[0]):
        raise SystemExit("Run on an Apuana login node")
    root = a.root.resolve()
    events = root / "logs/v21/supervisor.jsonl"
    events.parent.mkdir(parents=True, exist_ok=True)
    (root / "manifests/v21").mkdir(parents=True, exist_ok=True)
    (root / "reports/v21").mkdir(parents=True, exist_ok=True)
    (root / "manifests/v21/supervisor.pid").write_text(f"{socket.gethostname()} {os.getpid()}\n")

    def log(**fields):
        with events.open("a") as out:
            out.write(json.dumps({"at": time.time(), **fields}, default=str) + "\n")

    seen = set(read(root / "reports/v21/estado.json", {}).get("order", []))
    log(event="start", pid=os.getpid())
    while True:
        try:
            if (root / "manifests/v21/PAUSE").exists():
                log(event="paused")
            else:
                queue = read(root / "manifests/v21/queue.json")
                jobs = my_jobs()
                if not fetch_running(jobs):
                    start_fetch(root, queue, a.ahead_gb, log)
                launched = 0
                for cls, gpus in wanted_runners(root, queue, jobs):
                    if launched >= 2:
                        break  # at most two submissions per cycle; the next cycle re-reads the state
                    job = start_runner(root, cls, gpus, a.hours, log)
                    if not job and cls == "A100" and gpus == 1:
                        job = start_runner(root, "3090", 1, a.hours, log)
                    launched += bool(job)
                state = read(root / "reports/v21/estado.json", {})
                order = state.get("order", [])
                for slug in order:
                    if slug not in seen:
                        seen.add(slug)
                        log(event="model validated", slug=slug, count=len(order))
                with (root / "reports/v21/eventos.jsonl").open("a") as out:
                    for count in state.get("new_milestones", []):
                        marker = root / "reports/v21" / f".sent-{count:02d}"
                        if not marker.exists():
                            marker.write_text("")
                            out.write(json.dumps({"milestone": count, "at": time.time()}) + "\n")
                if len(order) >= sum(1 for m in queue["models"]):
                    log(event="all models validated")
                    return 0
        except Exception as exc:  # keep supervising; the error is logged
            log(event="error", error=f"{type(exc).__name__}: {exc}")
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
