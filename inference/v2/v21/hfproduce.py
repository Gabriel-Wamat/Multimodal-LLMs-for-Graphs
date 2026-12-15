"""V2.1 for the checkpoints vLLM does not serve here: the sealed Transformers worker, batch 1.

The V2.1 prompt differs from V2.0 only in the format description, so the sealed worker
receives the same questions with the V2.1 description in ``formato``. Its journal is then
converted into the V2.1 layout (original ``formato`` restored) for scoring.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .engine import digest, file_sha
from .produce import CAMPAIGN, EXPECTED_N, atomic_json, corpus, read_jsonl
from . import protocol

PYTHONS = {"qwen-vl-chat": "envs/legacy/bin/python", "llava-ov-1-5-4b": "envs/custom/bin/python",
           "llava-ov-1-5-8b": "envs/custom/bin/python"}
CHILD = {"proc": None}


def forward(signum, _frame):
    proc = CHILD["proc"]
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGUSR1 if signum == signal.SIGUSR1 else signal.SIGTERM)


def gpu_class():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=60).stdout.split("\n")
    return sorted({line.strip() for line in out if line.strip()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--campaign", default=CAMPAIGN)
    p.add_argument("--prompt-version", default="v21")
    a, _unused = p.parse_known_args(argv)
    signal.signal(signal.SIGUSR1, forward)
    signal.signal(signal.SIGTERM, forward)
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    from v2.models import manifest_path, read
    entry = {r["slug"]: r for r in read(root / "data/catalog.json")}[a.slug]
    pin = read(root / "manifests/registry.json")["models"][a.slug]
    snapshot = read(manifest_path(root, entry["repo_id"]))
    home = root / "runs" / a.campaign / a.slug / "production"
    hf = home / "hf"
    hf.mkdir(parents=True, exist_ok=True)
    items = home / "items-v21.jsonl"
    if not items.exists():
        tmp = items.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            for row in corpus(root):
                fmt = protocol.FORMATS_V21.get(row["formato"], row["formato"])
                out.write(json.dumps({**row, "formato": fmt}, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tmp, items)
    scientific = {"campaign": a.campaign, "repo_id": entry["repo_id"], "revision": pin["revision"],
                  "prompt": protocol.describe(a.prompt_version), "engine": "transformers-sealed-v2-batch1",
                  "items_sha256": file_sha(items), "gpu_class": gpu_class(), "python": PYTHONS[a.slug]}
    run_path = home / "run.json"
    if run_path.exists() and read(run_path)["scientific"] != scientific:
        print(json.dumps({"slug": a.slug, "refused": "protocol changed"}), flush=True)
        return 3
    if not run_path.exists():
        atomic_json(run_path, {"scientific": scientific, "protocol_digest": digest(scientific),
                               "created_unix_s": time.time()})
    protocol_digest = digest(scientific)
    cmd = [str(root / PYTHONS[a.slug]), "-m", "v2.worker", "--mode", "production",
           "--snapshot", str(root / snapshot["snapshot"]), "--items", str(items),
           "--images", str(root / "data/images"), "--out", str(hf), "--batch-size", "1",
           "--verified-batches", "1", "--model-id", entry["repo_id"], "--revision", pin["revision"],
           "--dtype", "auto", "--max-new-tokens", "48", "--max-batch-tokens", "0", "--device-map", "single",
           "--trust-remote-code"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    CHILD["proc"] = subprocess.Popen(cmd, cwd=root, env=env)
    while True:
        try:
            rc = CHILD["proc"].wait()
            break
        except InterruptedError:
            continue
    if rc != 0 or not (hf / "complete.json").exists():
        return 75 if rc in (0, 75) else rc
    original = {r["id"]: r["formato"] for r in corpus(root)}
    journal = home / "predictions.jsonl"
    tmp = journal.with_suffix(".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as out:
        for rec in read_jsonl(hf / "predictions.jsonl"):
            rec = {**rec, "formato": original[rec["id"]], "hf_protocol_digest": rec["protocol_digest"],
                   "protocol_digest": protocol_digest, "prompt_version": a.prompt_version,
                   "engine": scientific["engine"], "gpu": scientific["gpu_class"][0]}
            out.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
        out.flush()
        os.fsync(out.fileno())
    if n != EXPECTED_N:
        raise RuntimeError(f"{a.slug}: sealed worker journal holds {n} answers")
    os.replace(tmp, journal)
    atomic_json(home / "complete.json", {"state": "complete", "slug": a.slug, "n": n,
                                         "protocol_digest": protocol_digest,
                                         "predictions_sha256": file_sha(journal), "completed_unix_s": time.time()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
