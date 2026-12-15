"""Inspect the pinned 122B metadata and simulate a two-node Slurm request in a CPU allocation."""

import json
import os
from pathlib import Path
import subprocess

from .environments import fetch_bytes, guard_cpu, write_json


def main():
    guard_cpu()
    from huggingface_hub import HfApi

    root = Path.cwd()
    repo = "Qwen/Qwen3.5-122B-A10B"
    item = next(
        v
        for v in json.loads((root / "manifests/registry.json").read_text())["models"].values()
        if v["repo_id"] == repo
    )
    rev = item["revision"]
    meta = HfApi().model_info(repo, revision=rev, files_metadata=True)
    if meta.sha != rev:
        raise ValueError("Registry revision changed")
    weights = json.loads(fetch_bytes(f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json"))
    write_json((root / item["config_path"]).with_name("model.safetensors.index.json"), weights)
    shards = set(weights["weight_map"].values())
    sizes = {s.rfilename: s.size for s in meta.siblings if s.rfilename in shards}
    if sizes.keys() != shards or not all(sizes.values()):
        raise ValueError("Incomplete shard metadata")
    cfg = json.loads((root / item["config_path"]).read_text())["text_config"]
    exact = [
        "sbatch",
        "--test-only",
        "-p",
        "short-complex",
        "--qos=complex",
        "--nodes=2",
        "--ntasks-per-node=2",
        "--gres=gpu:2",
        "-c2",
        "--mem=120G",
        "-w",
        "cluster-node7,cluster-node9",
        "-t00:10:00",
        "--wrap=true",
    ]
    forecast = subprocess.run(exact, text=True, capture_output=True)
    env = root / "envs/modern/bin/python"
    probe = "import importlib.metadata as m,json; mods=('torch','transformers','accelerate','vllm','ray','sglang');d={p.metadata['Name'].lower():p.version for p in m.distributions() if p.metadata.get('Name')};print(json.dumps({k:d.get(k) for k in mods}))"
    packages = json.loads(subprocess.check_output([env, "-c", probe], text=True))
    keys = (
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_experts",
        "num_experts_per_tok",
    )
    report = dict(
        repo_id=repo,
        revision=rev,
        cpu_job=os.environ["SLURM_JOB_ID"],
        weights_downloaded=False,
        shard_bytes=sum(sizes.values()),
        tensor_bytes=weights["metadata"].get("total_size"),
        weight_shards=sizes,
        config={k: cfg[k] for k in keys},
        installed_packages=packages,
        node_states=subprocess.check_output(
            ["sinfo", "-N", "-h", "-p", "short-complex", "-n", "cluster-node7,cluster-node9", "-o", "%n|%T|%G|%E"],
            text=True,
        ).splitlines(),
        slurm_test_only={
            "argv": exact,
            "returncode": forecast.returncode,
            "response": (forecast.stdout + forecast.stderr).strip(),
        },
        measured_nccl=False,
        calibrated_backend=False,
    )
    write_json(root / "profiles/122b-topology.json", report)


if __name__ == "__main__":
    main()
