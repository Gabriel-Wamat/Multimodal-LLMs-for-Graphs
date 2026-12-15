"""Wall-clock and service-time accounting for a validated model run."""
from collections import defaultdict
from math import ceil
from pathlib import Path

from .data import file_hash, read_jsonl
from .models import atomic_json, manifest_path, read


def union_seconds(intervals):
    total = 0.0
    last = None
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Clock interval ends before its start")
        total += max(0.0, end - (start if last is None else max(start, last)))
        last = end if last is None else max(last, end)
    return total


def percentiles(values):
    values = sorted(values)
    if not values:
        return None
    return {name: values[max(0, ceil(len(values) * q) - 1)] for name, q in (("p50", .5), ("p95", .95), ("p99", .99))}


def acquisition(root, repo_id):
    path = manifest_path(root, repo_id)
    if not path.is_file():
        return {}
    rec = read(path)
    dest = root / "reports" / "acquisition" / (path.stem + ".json")
    if dest.exists():
        proof = read(dest)
        if proof["revision"] != rec["revision"]:
            raise ValueError("Acquisition timing belongs to another revision")
        return proof
    if rec.get("state") != "ready" or rec.get("fetch_verify_seconds") is None:
        return {}
    finish = rec.get("acquisition_finished_unix_s", path.stat().st_mtime)
    info = dict(repo_id=repo_id, revision=rec["revision"], bytes=rec["bytes"],
                started=rec.get("acquisition_started_unix_s", finish - rec["fetch_verify_seconds"]),
                finished=finish, duration_s=rec["fetch_verify_seconds"],
                source="wall_clock" if "acquisition_started_unix_s" in rec else "ready_manifest_mtime_minus_measured_duration",
                slurm_job=rec.get("acquisition_job"), metadata_s=rec.get("metadata_s"),
                transfer_s=rec.get("transfer_s"), verify_s=rec.get("verify_s"))
    atomic_json(dest, info)
    return info


def report(root, campaign, slug):
    home = root / "runs" / campaign / slug
    validated = home / "validated"
    marker_file = validated / "complete.json"
    marker = read(marker_file)
    raw = validated / "predictions.jsonl"
    if marker["files"]["predictions.jsonl"] != file_hash(raw):
        raise ValueError("Production timing requires the validated raw journal")
    predictions = 0
    latencies = []
    by_graph = defaultdict(dict)
    for row in read_jsonl(raw):
        a, b = row["admitted_s"], row["completed_s"]
        if b < a:
            raise ValueError("Invalid question interval")
        bounds = by_graph[row["grafico"]].setdefault(row["attempt"], [a, b])
        bounds[0], bounds[1] = min(bounds[0], a), max(bounds[1], b)
        latencies.append(row["latency_s"])
        predictions += 1
    if predictions != marker["n"]:
        raise ValueError("Incomplete model timing journal")
    timings = [read(f) for f in sorted((home/"production").glob("*/clock-*.json"))]
    windows = [(rec["started"], rec["finished"]) for rec in timings if "finished" in rec]
    provenance = read(validated / "provenance.json")
    metrics = [p["metrics"] for p in provenance]
    pending = [rec for rec in timings if "finished" not in rec]
    proof = acquisition(root, marker["repo_id"])
    chart_records = []
    for chart, attempts in sorted(by_graph.items()):
        active = sum(end-start for start, end in attempts.values())
        chart_records.append(dict(chart=chart, attempts=len(attempts), active_s=active,
                                  wall_s=active if len(attempts)==1 else None))
    done = marker_file.stat().st_mtime
    summary = dict(model=slug, campaign=campaign, revision=marker["revision"], n=predictions,
                   validated_marker_sha256=file_hash(marker_file), acquisition=proof or None,
                   validated_artifacts_published_unix_s=done,
                   acquisition_to_validated_s=done - proof["started"] if proof else None,
                   first_production_to_validated_s=done - min(rec["started"] for rec in timings) if timings else None,
                   production_worker_intervals_measured=len(windows),
                   production_wall_with_live_worker_s=union_seconds(windows) if windows else None,
                   production_worker_process_s=sum(b-a for a,b in windows) if windows else None,
                   unclosed_worker_observations=len(pending),
                   load_s_completed_shard_runs=sum(m["load_s"] for m in metrics),
                   warmup_s_completed_shard_runs=sum(m["warmup_s"] for m in metrics),
                   max_gpu_allocated_bytes=max(m["peak_allocated_bytes"] for m in metrics),
                   max_gpu_reserved_bytes=max(m["peak_reserved_bytes"] for m in metrics),
                   question_latency_s=percentiles(latencies),
                   chart_latency_single_attempt_s=percentiles(g["wall_s"] for g in chart_records if g["wall_s"] is not None),
                   charts_spanning_retries=sum(g["wall_s"] is None for g in chart_records),
                   note="Chart active_s sums the intervals of observed attempts. For a chart spanning retries the raw clocks are attempt-relative; a cross-attempt wall value is omitted. Worker intervals overlap across replicas.")
    target = root / "reports" / "production" / campaign / slug
    atomic_json(target/"graphs.json", chart_records)
    atomic_json(target/"timing.json", summary)
    return summary
