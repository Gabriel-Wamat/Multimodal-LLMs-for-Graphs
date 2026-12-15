"""Inside one GPU allocation, run queued V2.1 models one after another.

A model is taken only if its checkpoint is downloaded, nobody else holds it, it fits this
allocation (GPU count, class, memory) and, once started, only on the GPU class that started
it. Each model runs in its own process so every engine starts on a clean GPU. SIGUSR1 (sent
by Slurm before the walltime) and SIGTERM are forwarded; the producer finishes its block and
the runner stops. Completed models are scored by a separate CPU-only process.
"""
import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

STATE = {"stop": False, "child": None}


def forward(signum, _frame):
    STATE["stop"] = True
    child = STATE["child"]
    if child and child.poll() is None:
        child.send_signal(signal.SIGUSR1 if signum == signal.SIGUSR1 else signal.SIGTERM)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def gpus_here():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout
    rows = [line.rsplit(",", 1) for line in out.strip().splitlines() if line.strip()]
    return [(name.strip(), int(mem) / 1024) for name, mem in rows]


def job_alive(job):
    if not job or not str(job).isdigit():
        return False
    out = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True,
                         timeout=30).stdout.strip()
    return out in ("RUNNING", "COMPLETING", "CONFIGURING", "PENDING")


def snapshot_ready(root, repo_id, revision):
    sys.path.insert(0, str(root))
    from v2.models import manifest_path
    record = read(manifest_path(root, repo_id), {})
    return (record.get("state") == "ready" and record.get("revision") == revision
            and (root / record.get("snapshot", "/nonexistent")).is_dir())


def claim(path, job):
    """Exclusive claim of a model; a claim held by a finished job is taken over."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mine = {"job": job, "host": socket.gethostname(), "pid": os.getpid(), "at": time.time()}
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as out:
            json.dump(mine, out)
        return True
    except FileExistsError:
        holder = read(path, {})
        if job_alive(holder.get("job")) and holder.get("job") != job:
            return False
        stale = path.with_name(path.name + f".stale-{int(time.time())}")
        try:
            os.replace(path, stale)
        except OSError:
            return False
        return claim(path, job)


def eligible(root, entry, gpus, campaign, job):
    slug = entry["slug"]
    home = root / "runs" / campaign / slug / "production"
    if entry.get("engine") not in ("vllm", "hf21") or entry.get("deferred"):
        return False, "engine or deferred"
    if (home / "complete.json").exists():
        return False, "complete"
    if len(gpus) != entry["gpus"]:
        return False, "gpu count"
    names = {n for n, _ in gpus}
    if len(names) != 1:
        return False, "mixed GPU classes"
    name = next(iter(names))
    if not any(c in name for c in entry["classes"]):
        return False, "GPU class not allowed"
    if min(m for _, m in gpus) < entry.get("min_mem_gib", 0):
        return False, "GPU memory"
    run = read(home / "run.json")
    if run and run["scientific"]["gpu_class"] != [name]:
        return False, "started on another GPU class"
    failures = read(home / "failures.json", {})
    if failures.get(name, 0) >= 2:
        return False, "failed twice on this class"
    holder = read(home / "claim.json", {})
    if holder and holder.get("job") != job and job_alive(holder.get("job")):
        return False, "held by another job"
    pin = read(root / "manifests/registry.json")["models"][slug]
    if not snapshot_ready(root, entry["repo_id"], pin["revision"]):
        return False, "checkpoint not downloaded"
    return True, name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--queue", type=Path, default=Path("manifests/v21/queue.json"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--max-models", type=int, default=0)
    p.add_argument("--only", action="append", help="Restrict to these slugs")
    a = p.parse_args(argv)
    root = a.root.resolve()
    signal.signal(signal.SIGUSR1, forward)
    signal.signal(signal.SIGTERM, forward)
    job = os.environ.get("SLURM_JOB_ID", "local")
    gpus = gpus_here()
    log = root / "logs/v21" / f"runner-{job}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(**fields):
        with log.open("a") as out:
            out.write(json.dumps({"at": time.time(), **fields}, default=str) + "\n")
        print(json.dumps(fields, default=str), flush=True)

    note(event="start", job=job, host=socket.gethostname(), gpus=gpus)
    ran = 0
    while not STATE["stop"]:
        queue = read(root / a.queue)
        campaign = queue["campaign"]
        chosen, skipped = None, {}
        for entry in queue["models"]:
            if a.only and entry["slug"] not in a.only:
                continue
            ok, why = eligible(root, entry, gpus, campaign, job)
            if ok:
                chosen = entry
                break
            skipped[entry["slug"]] = why
        if not chosen:
            note(event="nothing eligible", skipped=skipped)
            break
        slug = chosen["slug"]
        home = root / "runs" / campaign / slug / "production"
        if not claim(home / "claim.json", job):
            continue
        module = "v2.v21.hfproduce" if chosen["engine"] == "hf21" else "v2.v21.produce"
        cmd = [a.python, "-m", module, "--root", str(root), "--slug", slug,
               "--campaign", campaign, "--prompt-version", queue["prompt_version"], *chosen.get("args", [])]
        note(event="model start", slug=slug, cmd=cmd)
        t0 = time.time()
        child = subprocess.Popen(cmd, cwd=root)
        STATE["child"] = child
        while True:
            try:
                rc = child.wait()
                break
            except InterruptedError:
                continue
        STATE["child"] = None
        note(event="model end", slug=slug, rc=rc, seconds=time.time() - t0)
        try:
            (home / "claim.json").unlink()
        except FileNotFoundError:
            pass
        if rc == 0:
            ran += 1
            fin = subprocess.run([sys.executable, "-m", "v2.v21.finalize", "--root", str(root), "--campaign", campaign,
                                  "--slug", slug], cwd=root, capture_output=True, text=True)
            note(event="finalize", slug=slug, rc=fin.returncode, out=fin.stdout[-2000:], err=fin.stderr[-2000:])
            if a.max_models and ran >= a.max_models:
                break
        elif rc == 75:
            break
        else:
            name = gpus[0][0]
            failures = read(home / "failures.json", {})
            failures[name] = failures.get(name, 0) + 1
            failures.setdefault("history", []).append({"job": job, "rc": rc, "at": time.time()})
            atomic_json(home / "failures.json", failures)
    note(event="stop", ran=ran, stop=STATE["stop"])
    return 75 if STATE["stop"] else 0


if __name__ == "__main__":
    sys.exit(main())
