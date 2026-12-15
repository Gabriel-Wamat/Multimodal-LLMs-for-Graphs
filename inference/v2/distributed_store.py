"""Rank-zero journaling and verified shard publication for the four-GPU V2 worker."""

from collections import defaultdict
import json
import os
from datetime import datetime
import subprocess

from .models import atomic_json, read
from .worker import digest, file_sha


def allocation_end():
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value and value.isdigit():
        return float(value)
    info = subprocess.check_output(
        ["scontrol", "show", "job", os.environ["SLURM_JOB_ID"], "-o"], text=True, timeout=10
    )
    fields = dict(w.split("=", 1) for w in info.split() if "=" in w)
    return datetime.fromisoformat(fields["EndTime"]).timestamp()


def shard_numbers(value):
    if value == "all":
        return list(range(32))
    values = sorted({int(x) for x in value.split(",")})
    if not values or any(v < 0 or v >= 32 for v in values):
        raise ValueError("Expected V2 shard numbers 0 through 31")
    return values


def rows_from(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or len({r["id"] for r in rows}) != len(rows) or any("resposta" in r or "valor" in r for r in rows):
        raise ValueError("Invalid public V2 shard")
    return rows


def runtime_identity(root):
    files = (
        "v2/distributed_probe.py",
        "v2/distributed_store.py",
        "v2/pass_journal.py",
        "v2/backend_probe.py",
        "v2/frozen/adapters.py",
        "v2/offline.py",
        "scripts/pp_tp_node.sh",
        "profiles/vllm-pip/dedicated-requirements.txt",
    )
    return {n: file_sha(root / n) for n in files}


def valid_profile(path, root, revision):
    profile = read(path)
    canonical = read(path.parent / "profile.json")
    if canonical.get("distributed_profile_sha256") != file_sha(path):
        raise ValueError("Distributed profile is pending canonical publication")
    for candidate in canonical["candidates"]:
        point = (root / candidate["metrics"]).parent
        mark = read(point / "complete.json")
        if mark["metrics_sha256"] != file_sha(point / "metrics.json") or mark["sha256"] != file_sha(
            point / "predictions.jsonl"
        ):
            raise ValueError("Incomplete distributed calibration point")
    payload = {k: v for k, v in profile.items() if k != "digest"}
    if (
        digest(payload) != profile["digest"]
        or profile["revision"] != revision
        or profile["dataset_sha256"] != read(root / "data/manifest.json")["dataset_sha256"]
        or profile["sources"] != runtime_identity(root)
        or not profile["independent_hf_output_parity"]
        or profile["benchmark_sha256"] != file_sha(root / "data/benchmark.jsonl")
        or file_sha(path.parent / "diagnostic.json") != profile["calibration_sha256"]
    ):
        raise ValueError("Distributed calibration differs from the pinned campaign")
    return profile


def begin(out, item, rows, profile):
    out.mkdir(parents=True, exist_ok=True)
    journal = out / "predictions.jsonl"
    complete = out / "complete.json"
    proto = profile["digest"]
    run = dict(
        mode="production",
        items_sha256=file_sha(item),
        limit=None,
        protocol_digest=proto,
        protocol=profile,
        revision=profile["revision"],
        model_id=profile["repo_id"],
        batch_size=profile["selected_batch"],
    )
    run["run_digest"] = digest(run)
    rp = out / "run.json"
    if rp.exists() and read(rp) != run:
        raise RuntimeError("Existing shard belongs to a different distributed profile")
    atomic_json(rp, run)
    if complete.exists():
        done = read(complete)
        if (
            done["sha256"] != file_sha(journal)
            or done["metrics_sha256"] != file_sha(out / "metrics.json")
            or done["run_digest"] != run["run_digest"]
            or done["n"] != len(rows)
        ):
            raise RuntimeError("Completed shard checksum or coverage mismatch")
    allowed = {r["id"] for r in rows}
    previous = {}
    if journal.exists():
        with journal.open("r+b") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.seek(-len(line), 1)
                    stream.truncate()
                    stream.flush()
                    os.fsync(stream.fileno())
                    break
                r = json.loads(line)
                if r["id"] not in allowed or r["id"] in previous or r["run_digest"] != run["run_digest"]:
                    raise RuntimeError("Foreign or duplicate distributed checkpoint row")
                previous[r["id"]] = r
    if complete.exists() and set(previous) != allowed:
        raise ValueError("Incomplete shard IDs")
    return run, previous, complete.exists()


def append(out, records):
    with (out / "predictions.jsonl").open("a") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def finish(out, run, previous, rows, peaks, load_s, warmup_s):
    if set(previous) != {r["id"] for r in rows}:
        raise ValueError("Distributed shard coverage failed")
    attempts = defaultdict(float)
    windows = defaultdict(list)
    for record in previous.values():
        a = record["attempt"]
        attempts[a] = max(attempts[a], record["completed_s"])
        windows[(a, record["grafico"])].append((record["admitted_s"], record["completed_s"]))
    elapsed = sum(attempts.values())
    graph = defaultdict(float)
    for (_, chart), spans in windows.items():
        graph[chart] += max(x[1] for x in spans) - min(x[0] for x in spans)
    metrics = dict(
        mode="production",
        n=len(rows),
        run_digest=run["run_digest"],
        protocol_digest=run["protocol_digest"],
        load_s=load_s,
        warmup_s=warmup_s,
        committed_attempt_windows_s=elapsed,
        throughput_questions_s=len(rows) / elapsed if elapsed else None,
        latency_graph_s=dict(graph),
        peak_allocated_bytes=max(p[0] for p in peaks),
        peak_reserved_bytes=max(p[1] for p in peaks),
        per_gpu_peak_allocated_bytes=[p[0] for p in peaks],
        per_gpu_peak_reserved_bytes=[p[1] for p in peaks],
    )
    atomic_json(out / "metrics.json", metrics)
    atomic_json(
        out / "complete.json",
        dict(
            n=len(rows),
            run_digest=run["run_digest"],
            sha256=file_sha(out / "predictions.jsonl"),
            metrics_sha256=file_sha(out / "metrics.json"),
        ),
    )


def decoded_fields(sequence, processor):
    ids = list(sequence.token_ids)
    raw = processor.batch_decode([ids], skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
    return dict(
        response=sequence.text,
        response_with_special_tokens=raw,
        output_token_ids=ids,
        output_tokens=len(ids),
        stop_reason=sequence.finish_reason,
        engine_stop_token=sequence.stop_reason,
    )


def publish_calibration(
    bench, root, profile, rows, single, batched, times1, times2, expected, timings, peaks, loaded, warm, processor
):
    """Publish the standard receipts consumed by the V2 capacity and milestone auditors."""
    resources = {
        "gpus": [r["devices"][r["local"]]["name"] for r in profile["ranks"]],
        "vram_bytes": [r["devices"][r["local"]]["bytes"] for r in profile["ranks"]],
        "ranks": profile["ranks"],
    }
    candidates = []
    for width, output, clock in ((1, single, times1), (2, batched, times2)):
        if width not in profile["verified_batches"]:
            continue
        point = bench / f"batch-{width:03d}"
        point.mkdir(parents=True, exist_ok=True)
        run = dict(
            mode="benchmark",
            protocol=profile,
            protocol_digest=profile["digest"],
            batch_size=width,
            limit=None,
            items_sha256=profile["benchmark_sha256"],
            resources=resources,
        )
        run["run_digest"] = digest(run)
        atomic_json(point / "run.json", run)
        pending = point / "predictions.jsonl.tmp"
        with pending.open("w") as f:
            for row, out, clock_info, official in zip(rows, output, clock, expected):
                seq = out.outputs[0]
                record = dict(
                    row,
                    **clock_info,
                    mode="benchmark",
                    status="ok",
                    job=os.environ["SLURM_JOB_ID"],
                    attempt=os.environ["SLURM_JOB_ID"],
                    model_id=profile["repo_id"],
                    revision=profile["revision"],
                    **decoded_fields(seq, processor),
                    input_ids_hash=official["input_ids_hash"],
                    protocol_digest=profile["digest"],
                    run_digest=run["run_digest"],
                    parity_key=profile["reference_run"],
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(pending, point / "predictions.jsonl")
        distances = [t[f"b{width}_s"] for t in timings]
        rate = len(rows) * len(distances) / sum(distances)
        atomic_json(
            point / "metrics.json",
            dict(
                n=len(rows),
                mode="benchmark",
                batch_size=width,
                run_digest=run["run_digest"],
                protocol_digest=profile["digest"],
                resources=resources,
                parity_passed=True,
                throughput_questions_s=rate,
                peak_allocated_bytes=max(x[width - 1][0] for x in peaks),
                peak_reserved_bytes=max(x[width - 1][1] for x in peaks),
                load_s=loaded,
                warmup_s=warm,
                windows=[dict(n=len(rows), repeat=i, elapsed_s=s) for i, s in enumerate(distances)],
            ),
        )
        atomic_json(
            point / "complete.json",
            dict(
                n=len(rows),
                run_digest=run["run_digest"],
                sha256=file_sha(point / "predictions.jsonl"),
                metrics_sha256=file_sha(point / "metrics.json"),
            ),
        )
        candidates.append(
            dict(batch_size=width, rate=rate, metrics=str((point / "metrics.json").relative_to(root)))
        )
    config = dict(
        repo_id=profile["repo_id"],
        revision=profile["revision"],
        gpus=4,
        dtype="auto",
        attention=None,
        python=str(root / "envs/vllm/bin/python"),
        cpu_offload_gib=0,
        gpu_weight_gib=0,
    )
    chosen = next(c for c in candidates if c["batch_size"] == profile["selected_batch"])
    atomic_json(
        bench / "profile.json",
        dict(
            inputs={"profile": config, "dataset_sha256": profile["dataset_sha256"], "sources": profile["sources"]},
            selected=chosen,
            candidates=candidates,
            measured_replicas=1,
            distributed_profile_sha256=file_sha(bench / "distributed-profile.json"),
            machine={"gpus": list(zip(resources["gpus"], resources["vram_bytes"]))},
        ),
    )
