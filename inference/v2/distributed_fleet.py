"""Admit and route the Qwen 122B workflow on its verified two-node topology."""

import re
import subprocess

from .models import atomic_json, read
from .worker import file_sha

REPO = "Qwen/Qwen3.5-122B-A10B"


def overlay(root, name):
    path = root / "envs" / name
    return (path / "bin/python").is_file() and (path / "ready.json").is_file()


def admission(root, spec):
    if not overlay(root, "zero"):
        return "waiting for verified CPU-prepared zero runtime"
    caps = root / "profiles/122b-topology.json"
    if not caps.exists() or read(caps)["revision"] != spec["revision"]:
        return "waiting for the pinned CPU checkpoint inventory"
    for node in ("cluster-node7", "cluster-node9"):
        out = subprocess.run(["scontrol", "show", "node", node, "-o"], capture_output=True, text=True, timeout=10)
        if out.returncode:
            return "Slurm could not verify " + node
        info = dict(w.split("=", 1) for w in out.stdout.split() if "=" in w)
        if not set(info.get("State", "").split("+")) <= {"IDLE", "MIXED"}:
            return node + " unavailable for two full A100 GPUs"

        def gpus(tres):
            m = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", tres)
            return int(m.group(1)) if m else 0

        if gpus(info.get("CfgTRES", "")) - gpus(info.get("AllocTRES", "")) < 2:
            return node + " has fewer than two available GPUs"
    return None


def native_reason(root, spec, oracle, bench):
    route = bench / "native-route.json"
    reference = read(oracle / "run.json")["run_digest"]
    if route.exists():
        state = read(route)
        if state["revision"] != spec["revision"] or state["reference_run"] != reference:
            raise ValueError("Native route receipt belongs to a different reference")
        return state["reason"]
    reason = None
    proof = None
    for name in ("input-mismatch.json", "diagnostic.json", "backend-unsupported.json"):
        path = bench / name
        if not path.is_file():
            continue
        report = read(path)
        if (
            report.get("revision") == spec["revision"]
            and report.get("production_approved") is False
            and report.get("artifact_sha256") == file_sha(root / "data/benchmark.jsonl")
            and report.get("hf_run_digest", report.get("reference_run")) == reference
        ):
            reason = "vLLM did not qualify on the pinned HF reference"
            proof = file_sha(path)
            break
    if reason is None and not overlay(root, "vllm"):
        reason = "verified vLLM environment unavailable"
    if reason is not None:
        atomic_json(route, dict(reason=reason, revision=spec["revision"], reference_run=reference, proof=proof))
    return reason


def execute(root, spec):
    reason = admission(root, spec)
    if reason:
        print(reason, flush=True)
        return 75
    home = root / "runs" / spec["campaign"] / spec["slug"]
    oracle = home / "hf-zero-b1"
    repeats = [home / "hf-zero-repeat-2", home / "hf-zero-repeat-3"]
    bench = home / "bench"
    zero = [root / "envs/zero/bin/python", "-m", "v2.zero_reference"]
    vllm = [root / "envs/vllm/bin/python", "-m", "v2.distributed_probe"]
    if not (oracle / "complete.json").is_file():
        cmd = [*zero, "run", "--root", root, "--out", oracle]
    elif not (bench / "profile.json").is_file():
        if native_reason(root, spec, oracle, bench):
            missing = [r for r in repeats if not (r / "complete.json").is_file()]
            if not missing:
                from .native_store import publish

                publish(root, oracle, repeats, bench)
                return 0
            cmd = [*zero, "run", "--root", root, "--out", missing[0]]
        else:
            cmd = [*vllm, "benchmark", "--root", root, "--reference", oracle, "--out", bench]
    else:
        indices = spec.get("indices")
        if not indices:
            return 0
        canonical = read(bench / "profile.json")
        if canonical.get("native_profile_sha256"):
            if canonical["native_profile_sha256"] != file_sha(bench / "native-profile.json"):
                raise ValueError("Canonical native backend checksum failed")
            backend, profile = zero, bench / "native-profile.json"
        else:
            backend, profile = vllm, bench / "distributed-profile.json"
        cmd = [
            *backend,
            "production",
            "--root",
            root,
            "--profile",
            profile,
            "--time",
            spec["time"],
            "--shards",
            ",".join(map(str, indices)),
            "--out",
            home / "production",
        ]
    code = subprocess.run(list(map(str, cmd)), cwd=root).returncode
    if not (bench / "profile.json").exists() and (oracle / "complete.json").is_file():
        if code == 0 and all((r / "complete.json").is_file() for r in repeats):
            from .native_store import publish

            publish(root, oracle, repeats, bench)
        elif code not in (0, 75) and "benchmark" in cmd and native_reason(root, spec, oracle, bench):
            # A documented comparison has selected the baseline for subsequent allocations.
            return 0
    return code
