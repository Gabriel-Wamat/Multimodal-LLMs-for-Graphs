"""Answer all 58,607 questions of one model under protocol V2.1 inside a GPU allocation.

* The journal ``runs/<campaign>/<slug>/production/predictions.jsonl`` is append-only and
  fsynced after every block; a torn last line from a hard kill is truncated on resume.
* ``run.json`` freezes the protocol of the model (checkpoint, prompt, engine, sampling,
  numerics, GPU class). A resume under any other protocol is refused.
* Every attempt starts with an isolation canary: a few questions answered one at a time with
  empty caches must equal the same questions answered in a shared block with prefix reuse,
  and must equal what the journal already holds for them.
* SIGUSR1/SIGTERM finish the current block and exit 75 (resumable).
"""
import argparse
import json
import os
import signal
import socket
import sys
import time
from collections import OrderedDict
from pathlib import Path

from .engine import ENGINE, VLLMEngine, digest, file_sha
from . import protocol

CAMPAIGN = "apuana-v21"
EXPECTED_N = 58607
CLOCK = time.perf_counter
STOP = {"flag": False, "signal": None}


def on_signal(signum, _frame):
    STOP.update(flag=True, signal=signum)


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_json(path, value):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def corpus(root):
    rows = []
    for shard in sorted((root / "data/shards").glob("*.jsonl")):
        rows += read_jsonl(shard)
    ids = [r["id"] for r in rows]
    if len(ids) != EXPECTED_N or len(set(ids)) != EXPECTED_N:
        raise RuntimeError("The frozen corpus does not hold 58,607 unique questions")
    if any("resposta" in r or "valor" in r for r in rows):
        raise RuntimeError("Inference rows must not carry answers")
    return rows


def recover(journal, expected_digest):
    done = {}
    if not journal.exists():
        return done
    with journal.open("rb+") as stream:
        data = stream.read()
        end = data.rfind(b"\n") + 1
        if end != len(data):
            stream.truncate(end)
            stream.flush()
            os.fsync(stream.fileno())
    for line in journal.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["protocol_digest"] != expected_digest:
            raise RuntimeError("Journal holds answers of another protocol")
        if rec["id"] in done:
            raise RuntimeError(f"Duplicate answer for {rec['id']}")
        done[rec["id"]] = rec
    return done


def gpu_names():
    import torch
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def scientific_protocol(engine, entry, pin, prompt_spec, gpus, args, dataset_sha):
    prov = engine.provenance()
    return {"campaign": args.campaign, "repo_id": entry["repo_id"], "revision": pin["revision"],
            "dataset_sha256": dataset_sha, "prompt": prompt_spec, "engine": ENGINE,
            "engine_sha256": file_sha(Path(__file__).with_name("engine.py")),
            "packages": {k: prov[k] for k in ("vllm", "torch", "transformers")},
            "processor_class": prov["processor_class"], "template_sha256": prov["template_sha256"],
            "eos_token_ids": prov["eos_token_ids"], "sampling": prov["sampling"],
            "generation_config": prov["generation_config"], "model_dtype": prov["model_dtype"],
            "batch_invariant": prov["batch_invariant"], "attention_backend": prov["attention_backend"],
            "tensor_parallel_size": args.tensor_parallel_size, "cpu_offload_gb": args.cpu_offload_gb,
            "gpu_class": sorted(set(gpus)), "gpu_count": len(gpus)}


def canary_rows(rows, charts):
    """First two questions of a fixed, spread-out set of charts (leader and one follower)."""
    by_chart = OrderedDict()
    for row in rows:
        by_chart.setdefault(row["grafico"], []).append(row)
    names = list(by_chart)
    step = max(1, len(names) // charts)
    chosen = [names[i] for i in range(0, len(names), step)][:charts]
    return [r for name in chosen for r in by_chart[name][:2]]


def blocks(rows, first_group, sizer):
    """Yield blocks of whole charts, leaders first; the block size may adapt between blocks."""
    by_chart = OrderedDict()
    for row in rows:
        by_chart.setdefault(row["grafico"], []).append(row)
    names = list(by_chart)
    i, group = 0, first_group
    while i < len(names):
        chosen = names[i:i + group]
        i += len(chosen)
        yield [by_chart[c][0] for c in chosen] + [r for c in chosen for r in by_chart[c][1:]]
        group = sizer(group)


def record(row, out, meta):
    public = {k: row[k] for k in ("id", "grafico", "image", "image_sha256", "pergunta", "formato", "tipo",
                                  "faixa", "lado", "par") if k in row}
    return {**public, **out, **meta, "status": "ok"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--campaign", default=CAMPAIGN)
    p.add_argument("--prompt-version", default="v21", choices=sorted(protocol.VERSIONS))
    p.add_argument("--group", type=int, default=0, help="Charts per block (0 = from KV capacity)")
    p.add_argument("--canary-charts", type=int, default=6)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=12288)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--cpu-offload-gb", type=float, default=0.0)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--no-batch-invariance", action="store_true",
                   help="For kernels without a batch-invariant mode (e.g. GDN): one question at a time, "
                        "no prefix cache, so every answer is still computed in isolation")
    p.add_argument("--attention-backend")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--limit-blocks", type=int, default=0, help="Stop after this many blocks (testing)")
    a = p.parse_args(argv)
    signal.signal(signal.SIGUSR1, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    root = a.root.resolve()
    sys.path.insert(0, str(root))
    from v2.models import lease, read
    entry = {r["slug"]: r for r in read(root / "data/catalog.json")}[a.slug]
    pin = read(root / "manifests/registry.json")["models"][a.slug]
    if pin.get("state") != "pinned":
        raise SystemExit(f"{a.slug} is not pinned in the registry")
    dataset = read(root / "data/manifest.json")
    home = root / "runs" / a.campaign / a.slug / "production"
    (home / "attempts").mkdir(parents=True, exist_ok=True)
    journal = home / "predictions.jsonl"
    if (home / "complete.json").exists():
        print(json.dumps({"slug": a.slug, "state": "already complete"}))
        return 0
    rows = corpus(root)
    images = root / "data/images"
    job = os.environ.get("SLURM_JOB_ID", "local")
    attempt_path = home / "attempts" / f"{job}-{int(time.time())}.json"
    attempt = {"job": job, "host": socket.gethostname(), "started_unix_s": time.time(), "slug": a.slug,
               "argv": sys.argv, "produce_sha256": file_sha(__file__)}

    if a.no_batch_invariance and (a.max_num_seqs != 1 or not a.no_prefix_caching):
        raise SystemExit("--no-batch-invariance requires --max-num-seqs 1 and --no-prefix-caching")
    with lease(root, entry["repo_id"]) as snapshot_record:
        if snapshot_record["revision"] != pin["revision"]:
            raise RuntimeError("Snapshot revision differs from the frozen registry")
        t0 = CLOCK()
        engine = VLLMEngine(root / snapshot_record["snapshot"], entry["repo_id"], protocol.VERSIONS[a.prompt_version],
                            prefix_caching=not a.no_prefix_caching, max_num_seqs=a.max_num_seqs,
                            batch_invariant=not a.no_batch_invariance,
                            max_num_batched_tokens=a.max_num_batched_tokens,
                            gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len,
                            tensor_parallel_size=a.tensor_parallel_size, cpu_offload_gb=a.cpu_offload_gb,
                            enforce_eager=a.enforce_eager, attention_backend=a.attention_backend,
                            trust_remote_code=a.trust_remote_code)
        attempt["load_s"] = CLOCK() - t0
        gpus = gpu_names()
        scientific = scientific_protocol(engine, entry, pin, protocol.describe(a.prompt_version), gpus, a,
                                         dataset["dataset_sha256"])
        protocol_digest = digest(scientific)
        run_path = home / "run.json"
        if run_path.exists():
            frozen = read(run_path)
            if frozen["protocol_digest"] != protocol_digest:
                changed = sorted(k for k in set(frozen["scientific"]) | set(scientific)
                                 if frozen["scientific"].get(k) != scientific.get(k))
                atomic_json(attempt_path, {**attempt, "state": "refused", "protocol_changes": changed})
                print(json.dumps({"slug": a.slug, "refused": changed}), flush=True)
                return 3
        else:
            atomic_json(run_path, {"scientific": scientific, "protocol_digest": protocol_digest,
                                   "created_unix_s": time.time(), "runtime": engine.provenance()["engine_args"]})
        done = recover(journal, protocol_digest)
        capacity = engine.kv_capacity_tokens()
        attempt.update(gpus=gpus, kv_capacity_tokens=capacity, protocol_digest=protocol_digest,
                       already_done=len(done), provenance=engine.provenance())

        # Isolation canary for this attempt.
        canary = canary_rows(rows, a.canary_charts)
        w0 = CLOCK()
        engine.reset_caches()
        isolated = {}
        for row in canary:
            engine.reset_caches()
            isolated[row["id"]] = engine.generate([row], images)[0]
        # Chart-grouped batch on empty caches (prefix reuse inside one call), then a reversed
        # batch that finds every prefix already cached by the previous call.
        engine.reset_caches()
        shared = dict(zip([r["id"] for r in canary], engine.generate(canary, images)))
        backwards = list(reversed(canary))
        reordered = dict(zip([r["id"] for r in backwards], engine.generate(backwards, images)))
        mismatch = [i for i in isolated if not (isolated[i]["output_token_ids"] == shared[i]["output_token_ids"]
                                                == reordered[i]["output_token_ids"]
                                                and isolated[i]["input_ids_hash"] == shared[i]["input_ids_hash"])]
        journal_mismatch = [i for i in isolated if i in done
                            and done[i]["output_token_ids"] != isolated[i]["output_token_ids"]]
        attempt["canary"] = {"n": len(canary), "seconds": CLOCK() - w0, "isolation_mismatch": mismatch,
                             "journal_mismatch": journal_mismatch,
                             "answers": {i: isolated[i]["output_token_ids"] for i in isolated}}
        if mismatch or journal_mismatch:
            attempt["state"] = "isolation_failed"
            atomic_json(attempt_path, attempt)
            print(json.dumps({"slug": a.slug, "isolation_failed": mismatch, "journal": journal_mismatch}), flush=True)
            return 4
        engine.reset_caches()
        atomic_json(attempt_path, {**attempt, "state": "running"})

        todo = [r for r in rows if r["id"] not in done]
        prompt_tokens = [rec["input_tokens"] for rec in isolated.values()]
        mean_prompt = sum(prompt_tokens) / max(1, len(prompt_tokens))

        def sizer(_previous):
            if a.group:
                return a.group
            per_chart = mean_prompt + 12 * 120
            return max(4, min(160, int(0.55 * (capacity or 60000) / per_chart)))

        meta = {"model_id": entry["repo_id"], "revision": pin["revision"], "protocol_digest": protocol_digest,
                "prompt_version": a.prompt_version, "engine": ENGINE, "job": job, "node": socket.gethostname(),
                "gpu": gpus[0]}
        written = 0
        p0 = CLOCK()
        with journal.open("a", encoding="utf-8") as out:
            for index, block in enumerate(blocks(todo, sizer(None), sizer)):
                if STOP["flag"] or (a.limit_blocks and index >= a.limit_blocks):
                    break
                b0 = CLOCK()
                answers = engine.generate(block, images)
                service = CLOCK() - b0
                for row, ans in zip(block, answers):
                    out.write(json.dumps(record(row, ans, {**meta, "block_size": len(block),
                                                            "block_service_s": service}),
                                         ensure_ascii=False, sort_keys=True) + "\n")
                out.flush()
                os.fsync(out.fileno())
                written += len(block)
                total = len(done) + written
                rate = written / max(1e-9, CLOCK() - p0)
                print(json.dumps({"slug": a.slug, "block": index, "n": len(block), "done": total,
                                  "q_per_s": round(rate, 2),
                                  "eta_min": round((EXPECTED_N - total) / max(rate, 1e-9) / 60, 1)}), flush=True)
        attempt.update(written=written, production_s=CLOCK() - p0, finished_unix_s=time.time(),
                       stop_signal=STOP["signal"])
        final = recover(journal, protocol_digest)
        for i, tokens in attempt["canary"]["answers"].items():
            if i in final and final[i]["output_token_ids"] != tokens:
                attempt["state"] = "isolation_failed_in_production"
                atomic_json(attempt_path, attempt)
                return 4
        if len(final) == EXPECTED_N and set(final) == {r["id"] for r in rows}:
            attempt["state"] = "complete"
            atomic_json(attempt_path, attempt)
            atomic_json(home / "complete.json", {"state": "complete", "slug": a.slug, "n": len(final),
                                                 "protocol_digest": protocol_digest,
                                                 "predictions_sha256": file_sha(journal),
                                                 "completed_unix_s": time.time()})
            return 0
        attempt["state"] = "interrupted" if STOP["flag"] else "partial"
        atomic_json(attempt_path, attempt)
        return 75


if __name__ == "__main__":
    sys.exit(main())
