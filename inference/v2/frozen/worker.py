"""SLURM worker. One exclusive output directory per model, mode, profile and shard."""
import argparse
import fcntl
import hashlib
import importlib.metadata as md
import json
import math
import os
import platform
import random
import signal
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .adapters import load_adapter, PROMPT

CLOCK = time.perf_counter


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     default=str).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def publish(path, value):
    tmp = path.with_suffix(".tmp." + str(os.getpid()))
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def recover(path, run_id):
    records = {}
    if not path.exists():
        return records
    with path.open("rb+") as f:
        while True:
            at = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(at)
                f.flush()
                os.fsync(f.fileno())
                break
            rec = json.loads(line)
            if rec["run_digest"] != run_id or rec["id"] in records or rec["status"] != "ok":
                raise ValueError("Journal contains foreign, duplicate or uncommitted record")
            records[rec["id"]] = rec
    return records


def quantiles(values):
    data = sorted(values)
    if not data:
        return {}
    return {"p50": data[math.ceil(len(data)*.50)-1], "p95": data[math.ceil(len(data)*.95)-1]}


def sync(torch):
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def execute(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _execute(args)


def _execute(args):
    import torch

    verified = {int(b) for b in args.verified_batches.split(",")} if args.verified_batches else {1}
    if min(verified) < 1 or (args.mode == "production"
                             and (1 not in verified or args.batch_size not in verified)):
        raise ValueError("Production requires validated --verified-batches including 1 and --batch-size")
    if bool(args.cpu_offload_gib) != bool(args.gpu_weight_gib) or min(args.cpu_offload_gib, args.gpu_weight_gib) < 0:
        raise ValueError("Explicit CPU offload needs positive --cpu-offload-gib and --gpu-weight-gib")
    with args.items.open() as stream:
        rows = [json.loads(line) for line in stream]
    if args.limit:
        rows = rows[:args.limit]
    ids = {r["id"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Empty input or duplicate question IDs")
    if any("resposta" in r or "valor" in r for r in rows):
        raise ValueError("Use only public question rows")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_batch_tokens < 0 or args.warmup < 0 or min(args.batch_size, args.repeats, args.max_new_tokens) < 1:
        raise ValueError("Invalid inference profile")
    if getattr(args, "barrier_dir", None) and (args.out/"complete.json").exists():
        raise ValueError("Concurrent measurement requires fresh output per rank")
    if args.mode != "benchmark" and args.repeats != 1:
        raise ValueError("--repeats is only valid in benchmark mode")
    args.out.mkdir(parents=True, exist_ok=True)
    journal = args.out / "predictions.jsonl"
    complete = args.out / "complete.json"
    metric_path = args.out / "metrics.json"
    revision = args.revision or args.snapshot.resolve().name
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Pass the immutable Hugging Face 40-character --revision SHA")
    versions = {}
    for package in ("transformers", "torch", "torchvision", "Pillow", "tokenizers", "accelerate",
                    "flash-attn", "causal-conv1d", "flash-linear-attention", "kernels", "qwen-vl-utils"):
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            continue
    contract = {"revision": revision, "model_id": args.model_id, "seed": args.seed, "prompt": PROMPT,
                "max_new_tokens": args.max_new_tokens, "generate": "greedy", "enable_thinking": False,
                "adapter_sha256": file_sha(Path(__file__).with_name("adapters.py"))}
    parity_key = digest(contract)
    protocol = dict(contract, dtype=args.dtype, attention=args.attention, backend="transformers",
                    packages=versions, device_map=args.device_map, trust_remote_code=args.trust_remote_code,
                    cpu_offload_gib=args.cpu_offload_gib, gpu_weight_gib=args.gpu_weight_gib)
    protocol_id = digest(protocol)
    resources = {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                 "vram_bytes": [torch.cuda.get_device_properties(i).total_memory
                                for i in range(torch.cuda.device_count())], "cuda": torch.version.cuda,
                 "python": platform.python_version()}
    run_config = dict(protocol=protocol, mode=args.mode, items_sha256=file_sha(args.items),
                      limit=args.limit, batch_size=args.batch_size, max_batch_tokens=args.max_batch_tokens,
                      warmup=args.warmup, repeats=args.repeats, worker_sha256=file_sha(__file__),
                      reference_sha256=file_sha(args.reference) if args.reference else None, resources=resources,
                      verified_batches=sorted(verified))
    run_id = digest(run_config)
    if complete.exists():
        done = json.loads(complete.read_text())
        if (done["run_digest"] != run_id or done["sha256"] != file_sha(journal)
                or done["metrics_sha256"] != file_sha(metric_path)):
            raise RuntimeError("Completed run has changed")
        print(f"Already complete: {len(rows)} IDs", flush=True)
        return
    config_path = args.out / "run.json"
    if config_path.exists() and json.loads(config_path.read_text())["run_digest"] != run_id:
        raise RuntimeError("Output already belongs to another profile")
    publish(config_path, dict(run_digest=run_id, protocol_digest=protocol_id, **run_config))
    done = recover(journal, run_id)
    if not set(done).issubset(ids):
        raise RuntimeError("Journal contains unexpected IDs")
    stopping = [False]
    def stop(signum, frame):
        stopping[0] = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGUSR1, stop)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    began = CLOCK()
    adapter = load_adapter(args)
    sync(torch)
    load_s = CLOCK() - began
    from socket import gethostname
    attempt = uuid.uuid4().hex
    node = gethostname()
    publish(args.out / ("attempt-" + attempt + ".json"), {
        "run_digest": run_id, "attempt": attempt, "hostname": node,
        "pid": os.getpid(), "job": os.getenv("SLURM_JOB_ID"), **adapter.provenance()})
    print(f"Loaded {args.model_id} in {load_s:.2f}s; {len(rows)} questions; batch={args.batch_size}",
          flush=True)
    warm = CLOCK()
    for _ in range(args.warmup):
        adapter.generate(adapter.prepare(rows[:1]))
    sync(torch)
    warm_s = CLOCK() - warm
    expected = {}
    expected_inputs = {}
    comparison_s = 0.
    if args.mode == "benchmark":
        ref_t0 = CLOCK()
        if args.reference:
            for line in args.reference.read_text().splitlines():
                rec = json.loads(line)
                if rec["parity_key"] != parity_key or rec["id"] in expected:
                    raise ValueError("Invalid benchmark reference")
                if rec["id"] in ids:
                    expected[rec["id"]] = rec["output_token_ids"]
                    expected_inputs[rec["id"]] = rec["input_ids_hash"]
            if set(expected) != ids:
                raise ValueError("Reference doesn't cover exactly the benchmark IDs")
        elif args.batch_size > 1:
            for row in rows:
                if stopping[0]:
                    raise SystemExit(75)
                expected[row["id"]] = adapter.generate(adapter.prepare([row]))[0]["output_token_ids"]
        comparison_s = CLOCK()-ref_t0
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)

    barrier = getattr(args, "barrier_dir", None)
    if barrier:
        rank = getattr(args, "barrier_rank", None)
        if args.mode != "benchmark" or rank is None or rank < 0 or not barrier.is_dir():
            raise ValueError("Concurrent benchmarks require an existing barrier directory and a unique rank")
        publish(barrier / f"ready-{rank}.json", {"host": node, "attempt": attempt})
        deadline = CLOCK() + 600
        while not (barrier / "go.json").is_file():
            if stopping[0] or CLOCK() > deadline:
                raise TimeoutError("Timed out waiting for benchmark peers")
            time.sleep(0.05)
    mismatches = set()
    windows = []
    oom = []
    for repeat in range(args.repeats):
        t0 = CLOCK()
        if repeat == 0 and args.mode != "benchmark":
            selected = [r for r in rows if r["id"] not in done]
        else:
            selected = rows
        batch_width = args.batch_size
        first = {}
        last = {}
        latencies = []
        generated_tokens = 0
        inference_s = 0.
        session_rows = 0
        with journal.open("a", buffering=1) as stream, ThreadPoolExecutor(max_workers=1) as producer:
            def handle(group, prepared, arrived, slot, can_split=False):
                nonlocal batch_width, generated_tokens, inference_s, session_rows
                if stopping[0]:
                    raise SystemExit(75)
                shape = prepared["input_ids"].shape
                budget_exceeded = args.max_batch_tokens and shape[0]*(shape[1]+args.max_new_tokens) > args.max_batch_tokens
                if args.mode == "production" and len(group) not in verified and len(group) > 1:
                    offset = 0
                    while offset < len(group):
                        width = max(b for b in verified if b <= min(batch_width, len(group)-offset))
                        part = group[offset:offset+width]
                        handle(part, adapter.prepare(part), arrived, slot, True)
                        offset += width
                    return
                if (budget_exceeded or (can_split and len(group) > batch_width)) and len(group) > 1:
                    for sub in (group[:len(group)//2], group[len(group)//2:]):
                        handle(sub, adapter.prepare(sub), arrived, slot, True)
                    return
                input_lengths = prepared["attention_mask"].sum(1).tolist()
                inputs_hash = []
                for j in range(len(group)):
                    mask = prepared["attention_mask"][j].bool()
                    inputs_hash.append(digest(prepared["input_ids"][j][mask].tolist()))
                failed = False
                gpu_t = CLOCK()
                try:
                    generated = adapter.generate(prepared)
                except torch.cuda.OutOfMemoryError:
                    if len(group) == 1 or args.mode != "production":
                        raise
                    failed = True
                if failed:
                    # A failed .to() may leave entries in BatchFeature on CUDA.
                    prepared.clear()
                    torch.cuda.empty_cache()
                    # B=1 is the measured reference for every approved profile.
                    batch_width = 1
                    oom.append({"ids": [r["id"] for r in group], "next_batch_size": batch_width})
                    for pos in range(0, len(group), batch_width):
                        sub = group[pos:pos+batch_width]
                        handle(sub, adapter.prepare(sub), arrived, slot, True)
                    return
                sync(torch)
                completed = CLOCK()
                gpu_s = completed-gpu_t
                inference_s += gpu_s
                if len(generated) != len(group):
                    raise RuntimeError("Batch cardinality mismatch")
                for j, (row, result) in enumerate(zip(group, generated)):
                    qid, chart = row["id"], row["grafico"]
                    if qid in expected_inputs and expected_inputs[qid] != inputs_hash[j]:
                        mismatches.add(qid)
                    if qid in expected and expected[qid] != result["output_token_ids"]:
                        mismatches.add(qid)
                    if qid in done and done[qid]["output_token_ids"] != result["output_token_ids"]:
                        mismatches.add(qid)
                    first[chart] = min(first.get(chart, arrived), arrived)
                    last[chart] = max(last.get(chart, completed), completed)
                    latency = completed-arrived
                    latencies.append(latency)
                    generated_tokens += result["output_tokens"]
                    session_rows += 1
                    if repeat == 0 and qid not in done:
                        record = dict(row, **result, model_id=args.model_id, revision=revision,
                                      protocol_digest=protocol_id, parity_key=parity_key, run_digest=run_id,
                                      status="ok", attempt=attempt, job=os.getenv("SLURM_JOB_ID"),
                                      input_tokens=input_lengths[j], input_ids_hash=inputs_hash[j],
                                      latency_s=latency, batch_size=len(group), batch_service_s=gpu_s,
                                      admitted_s=arrived-t0, completed_s=completed-t0,
                                      node=node, batch_index=slot)
                        stream.write(json.dumps(record, ensure_ascii=False)+"\n")
                        done[qid] = record
                if repeat == 0:
                    stream.flush()
                    os.fsync(stream.fileno())

            pos = 0
            def schedule():
                nonlocal pos
                if pos >= len(selected):
                    return None
                group = selected[pos:pos+batch_width]
                pos += len(group)
                admitted = CLOCK()
                return group, producer.submit(adapter.prepare, group), admitted, pos
            current = schedule()
            while current is not None:
                group, future, admitted, slot = current
                tensor_batch = future.result()
                current = schedule()
                handle(group, tensor_batch, admitted, slot, True)
        sync(torch)
        end = CLOCK()
        elapsed = end-t0
        if session_rows:
            windows.append({"repeat": repeat, "n": session_rows, "elapsed_s": elapsed,
                            "host_begin_s": t0, "host_end_s": end,
                            "throughput_questions_s": session_rows/elapsed,
                            "output_tokens_s": generated_tokens/elapsed,
                            "graphs_started_and_finished": len(first),
                            "latency_question_s": quantiles(latencies),
                            "latency_graph_s": quantiles([last[k]-first[k] for k in first]),
                            "batch_service_sum_s": inference_s})
    for qid, tokens in expected.items():
        if done[qid]["output_token_ids"] != tokens:
            mismatches.add(qid)
    if set(done) != ids:
        raise ValueError("Incomplete shard")
    throughput = None
    timing_samples = [w for w in windows if w["n"] == len(rows)]
    if timing_samples:
        throughput = sum(w["n"] for w in timing_samples) / sum(w["elapsed_s"] for w in timing_samples)
    peaks_alloc = [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
    peaks_res = [torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())]
    attempt_windows = {}
    for record in done.values():
        key = record["attempt"]
        attempt_windows[key] = max(attempt_windows.get(key, 0.), record["completed_s"])
    committed_inference_s = sum(attempt_windows.values())
    metrics = {"n": len(rows), "graphs": len({r["grafico"] for r in rows}), "mode": args.mode,
               "resources": resources, "batch_size": args.batch_size, "repeats": args.repeats,
               "run_digest": run_id, "protocol_digest": protocol_id,
               "load_s": load_s, "warmup_s": warm_s, "reference_s": comparison_s,
               "elapsed_s": sum(w["elapsed_s"] for w in windows), "windows": windows,
               "committed_attempt_windows_s": committed_inference_s,
               "invocation_wall_s": CLOCK()-began, "throughput_questions_s": throughput,
               "peak_allocated_bytes": max(peaks_alloc), "peak_reserved_bytes": max(peaks_res),
               "per_gpu_peak_allocated_bytes": peaks_alloc, "per_gpu_peak_reserved_bytes": peaks_res,
               "parity_passed": (not mismatches) if args.mode == "benchmark" else None,
               "reference_kind": ("external" if args.reference else "serial_internal" if expected else "serial_baseline"),
               "mismatching_ids": sorted(mismatches), "oom_reductions": oom}
    publish(metric_path, metrics)
    print(json.dumps({k: metrics[k] for k in ("n", "elapsed_s", "throughput_questions_s",
                                               "peak_allocated_bytes", "parity_passed")}), flush=True)
    if mismatches:
        raise SystemExit(3)
    publish(complete, {"n": len(done), "run_digest": run_id, "sha256": file_sha(journal),
                       "metrics_sha256": file_sha(metric_path), "attempt": attempt})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("smoke", "benchmark", "production"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--verified-batches", help="Comma-separated measured and parity-approved production sizes")
    parser.add_argument("--max-batch-tokens", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--attention", choices=("sdpa", "eager", "flash_attention_2"))
    parser.add_argument("--device-map", choices=("single", "balanced"), default="single")
    parser.add_argument("--cpu-offload-gib", type=int, default=0, help="Explicit host RAM budget for weights")
    parser.add_argument("--gpu-weight-gib", type=int, default=0, help="Per-GPU weight budget for CPU offload")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--barrier-dir", type=Path, help="Fresh shared directory for same-host concurrent benchmarks")
    parser.add_argument("--barrier-rank", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    execute(args)


if __name__ == "__main__":
    main()
