"""Build the V2.1 model queue (smallest first) with a resource class per checkpoint.

Overrides in ``manifests/v21/overrides.json`` ({slug: {field: value}}) are applied last.
"""
import argparse
import json
import os
from pathlib import Path

# Checkpoints whose architecture or remote code is not served by vLLM 0.32 here; they keep
# the Transformers reference engine with the V2.1 prompt.
HF_ONLY = {"qwen-vl-chat", "llava-ov-1-5-4b", "llava-ov-1-5-8b"}


def resources(item):
    gb = item["weights_gb"]
    if gb <= 10.5:
        return dict(gpus=1, classes=["3090", "5090", "A100"], min_mem_gib=22, args=[])
    if gb <= 17.6:
        return dict(gpus=1, classes=["3090", "5090", "A100"], min_mem_gib=22,
                    args=["--max-model-len", "8192", "--gpu-memory-utilization", "0.93"])
    if gb <= 24:
        return dict(gpus=1, classes=["5090", "A100"], min_mem_gib=30,
                    args=["--max-model-len", "8192", "--gpu-memory-utilization", "0.92"])
    if gb <= 60:
        return dict(gpus=1, classes=["A100"], min_mem_gib=75, args=["--max-model-len", "8192",
                                                                     "--gpu-memory-utilization", "0.92"])
    if gb <= 75:
        return dict(gpus=1, classes=["A100"], min_mem_gib=75,
                    args=["--max-model-len", "8192", "--gpu-memory-utilization", "0.95",
                          "--max-num-batched-tokens", "4096", "--max-num-seqs", "128"])
    if gb <= 150:
        return dict(gpus=2, classes=["A100"], min_mem_gib=75,
                    # Weights stay on the GPUs (V2 forbids CPU offload): 2 x 80 GB for ~147 GB.
                    args=["--tensor-parallel-size", "2", "--max-model-len", "8192",
                          "--gpu-memory-utilization", "0.965", "--max-num-batched-tokens", "2048",
                          "--max-num-seqs", "64"])
    return dict(gpus=4, classes=["A100"], min_mem_gib=75, deferred=True,
                args=["--tensor-parallel-size", "4", "--max-model-len", "8192"])


def build(root):
    catalog = json.loads((root / "data/catalog.json").read_text())
    registry = json.loads((root / "manifests/registry.json").read_text())["models"]
    overrides_path = root / "manifests/v21/overrides.json"
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
    models = []
    for item in sorted(catalog, key=lambda r: (r["weights_gb"], r["slug"])):
        slug = item["slug"]
        entry = dict(slug=slug, repo_id=item["repo_id"], weights_gb=item["weights_gb"],
                     revision=registry[slug]["revision"],
                     engine="hf21" if slug in HF_ONLY else "vllm", **resources(item))
        if item["repo_id"].startswith("Qwen/Qwen3.5-"):
            # Gated DeltaNet has no batch-invariant kernel in vLLM 0.32: isolation by construction.
            entry["args"] = [*entry.get("args", []), "--no-batch-invariance", "--no-prefix-caching",
                             "--max-num-seqs", "1"]
        if slug in HF_ONLY:
            # Sealed Transformers worker at batch 1: fits a 24 GB card for these three.
            entry.update(classes=["3090", "A100"], min_mem_gib=22, args=[])
        entry.update(overrides.get(slug, {}))
        models.append(entry)
    return {"campaign": "apuana-v21", "prompt_version": "v21", "models": models}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    a = p.parse_args(argv)
    root = a.root.resolve()
    queue = build(root)
    out = root / "manifests/v21/queue.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(queue, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    for m in queue["models"]:
        print(m["slug"], m["engine"], m["gpus"], ",".join(m["classes"]), "deferred" if m.get("deferred") else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
