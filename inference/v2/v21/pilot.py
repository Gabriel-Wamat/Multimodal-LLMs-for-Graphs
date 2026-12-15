"""Engine pilot inside a GPU allocation: isolation proof, HF input/output parity and throughput.

Passes over the same questions:
  production  leaders-then-followers per block of charts, prefix cache on (the production order)
  perturbed   reversed chart order, another block size, fresh caches (different neighbours)
  isolated    one request at a time with prefix and multimodal caches reset before each
An answer is isolated from the other questions iff its tokens agree across the three passes.
"""
import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

from .engine import VLLMEngine, chart_order, digest, file_sha
from . import protocol

CLOCK = time.perf_counter


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def load_rows(root, sample):
    rows = []
    for part in sample.split("+"):
        if part == "benchmark":
            rows += read_jsonl(root / "data/benchmark.jsonl")
        elif part == "smoke":
            rows += read_jsonl(root / "data/smoke.jsonl")
        elif part.startswith("shards:"):
            for idx in part.split(":", 1)[1].split(","):
                rows += read_jsonl(root / "data/shards" / f"{int(idx):05d}.jsonl")
        else:
            raise ValueError(f"Unknown sample {part}")
    seen = set()
    unique = []
    for row in rows:
        if row["id"] not in seen:
            seen.add(row["id"])
            unique.append(row)
    if any("resposta" in r or "valor" in r for r in unique):
        raise ValueError("Use only public question rows")
    return unique


def run_pass(engine, rows, images, group, reverse=False):
    blocks = chart_order(list(reversed(rows)) if reverse else rows, group)
    results = {}
    timings = []
    t0 = CLOCK()
    for block in blocks:
        b0 = CLOCK()
        outs = engine.generate(block, images)
        b1 = CLOCK()
        timings.append({"n": len(block), "s": b1 - b0})
        for row, out in zip(block, outs):
            results[row["id"]] = out
    return results, {"elapsed_s": CLOCK() - t0, "blocks": timings, "group": group}


def run_isolated(engine, rows, images):
    results = {}
    t0 = CLOCK()
    for row in rows:
        engine.reset_caches()
        results[row["id"]] = engine.generate([row], images)[0]
    return results, {"elapsed_s": CLOCK() - t0}


def compare(a, b):
    ids = sorted(set(a) & set(b))
    diff = [i for i in ids if a[i]["output_token_ids"] != b[i]["output_token_ids"]]
    inputs = [i for i in ids if a[i]["input_ids_hash"] != b[i]["input_ids_hash"]]
    return {"n": len(ids), "different_outputs": len(diff), "different_inputs": len(inputs),
            "examples": diff[:10]}


def hf_references(root, slug):
    """HF batch-1 records for this slug from any earlier campaign (V2.0 prompt)."""
    refs = {}
    sources = []
    for validated in sorted((root / "runs").glob(f"*/{slug}/validated/predictions.jsonl")):
        sources.append(validated)
    if not sources:
        sources += sorted((root / "runs").glob(f"*/{slug}/production/*/predictions.jsonl"))
        sources += sorted((root / "runs").glob(f"*/{slug}/bench/batch-001/predictions.jsonl"))
    for path in sources:
        for rec in read_jsonl(path):
            if rec.get("status", "ok") == "ok" and rec.get("batch_size", 1) == 1:
                refs.setdefault(rec["id"], rec)
    return refs, [str(p.relative_to(root)) for p in sources]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--sample", default="benchmark")
    p.add_argument("--isolated-sample", default="benchmark", help="Subset run one at a time (or 'none')")
    p.add_argument("--prompt-version", default="v20", choices=sorted(protocol.VERSIONS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--group", type=int, default=0, help="Charts per block; 0 = from KV capacity")
    p.add_argument("--no-batch-invariant", action="store_true")
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--attention-backend")
    p.add_argument("--trust-remote-code", action="store_true")
    a = p.parse_args(argv)

    root = a.root.resolve()
    sys.path.insert(0, str(root))
    from v2.models import lease, read
    catalog = {r["slug"]: r for r in read(root / "data/catalog.json")}
    entry = catalog[a.slug]
    pin = read(root / "manifests/registry.json")["models"][a.slug]
    a.out.mkdir(parents=True, exist_ok=True)
    stopping = [False]
    signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__(0, True))
    rows = load_rows(root, a.sample)
    iso_rows = [] if a.isolated_sample == "none" else load_rows(root, a.isolated_sample)
    images = root / "data/images"
    report = {"slug": a.slug, "repo_id": entry["repo_id"], "revision": pin["revision"], "sample": a.sample,
              "n": len(rows), "isolated_n": len(iso_rows), "prompt": protocol.describe(a.prompt_version),
              "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID"),
              "pilot_sha256": file_sha(__file__), "engine_sha256": file_sha(Path(__file__).with_name("engine.py"))}
    with lease(root, entry["repo_id"]) as record:
        if record["revision"] != pin["revision"]:
            raise RuntimeError("Snapshot revision differs from the frozen registry")
        snapshot = root / record["snapshot"]
        t0 = CLOCK()
        engine = VLLMEngine(snapshot, entry["repo_id"], protocol.VERSIONS[a.prompt_version],
                            batch_invariant=not a.no_batch_invariant, prefix_caching=not a.no_prefix_caching,
                            max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_num_batched_tokens,
                            gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len,
                            tensor_parallel_size=a.tensor_parallel_size, enforce_eager=a.enforce_eager,
                            attention_backend=a.attention_backend, trust_remote_code=a.trust_remote_code,
                            # Against V2.0 references, reproduce Transformers' stop rule exactly.
                            stop_at_tokenizer_eos=a.prompt_version != "v20")
        report["load_s"] = CLOCK() - t0
        import torch
        report["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        report["provenance"] = engine.provenance()
        capacity = report["provenance"]["kv_capacity_tokens"]
        # Warm-up on one chart outside every measured pass.
        warm = CLOCK()
        engine.generate(rows[:1], images)
        report["warmup_s"] = CLOCK() - warm
        engine.reset_caches()
        group = a.group or max(4, min(96, int(0.4 * (capacity or 40000) / 2048)))
        passes = {}
        prod, prod_t = run_pass(engine, rows, images, group)
        passes["production"] = prod_t
        write_jsonl(a.out / "production.jsonl", [dict(id=k, **v) for k, v in sorted(prod.items())])
        atomic(a.out / "report.json", {**report, "passes": passes, "state": "running"})
        if not stopping[0]:
            engine.reset_caches()
            pert, pert_t = run_pass(engine, rows, images, max(2, group // 2 + 1), reverse=True)
            passes["perturbed"] = pert_t
            write_jsonl(a.out / "perturbed.jsonl", [dict(id=k, **v) for k, v in sorted(pert.items())])
        iso = {}
        if iso_rows and not stopping[0]:
            iso, iso_t = run_isolated(engine, iso_rows, images)
            passes["isolated"] = iso_t
            write_jsonl(a.out / "isolated.jsonl", [dict(id=k, **v) for k, v in sorted(iso.items())])
        report["passes"] = passes
        report["throughput_questions_s"] = len(rows) / prod_t["elapsed_s"]
        report["isolation"] = {"production_vs_perturbed": compare(prod, pert) if "perturbed" in passes else None,
                               "production_vs_isolated": compare(prod, iso) if iso else None}
        # Template/processor fidelity on CPU for a few questions of the first charts.
        fidelity = []
        for row in rows[:24]:
            from .engine import image_path, rgb_image
            ref = engine.reference_inputs(row, rgb_image(image_path(row, images)))
            fidelity.append(digest(ref) == prod[row["id"]]["input_ids_hash"])
        report["hf_processor_input_match"] = {"checked": len(fidelity), "equal": sum(fidelity)}
        if a.prompt_version == "v20":
            refs, sources = hf_references(root, a.slug)
            shared = [i for i in prod if i in refs]
            report["hf_reference"] = {
                "sources": sources, "n": len(shared),
                "input_ids_equal": sum(refs[i].get("input_ids_hash") == prod[i]["input_ids_hash"] for i in shared),
                "output_tokens_equal": sum(refs[i]["output_token_ids"] == prod[i]["output_token_ids"] for i in shared),
                "response_equal": sum(refs[i]["response"] == prod[i]["response"] for i in shared)}
        report["state"] = "complete" if not stopping[0] else "interrupted"
        atomic(a.out / "report.json", report)
        print(json.dumps({k: report.get(k) for k in ("slug", "n", "throughput_questions_s", "isolation",
                                                       "hf_processor_input_match", "hf_reference")},
                         default=str), flush=True)
    return 0 if not stopping[0] else 75


if __name__ == "__main__":
    sys.exit(main())
