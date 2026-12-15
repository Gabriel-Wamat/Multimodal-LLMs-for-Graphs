"""Promote three independent, token-identical native 122B GPU benchmark executions."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .adapters import PROMPT
from .calibration import SEALS
from .data import XLS_HASH, ZIP_HASH
from .distributed_store import rows_from
from .distributed_probe import REPO
from .models import atomic_json, lock, read
from .scaling import load_point
from .worker import digest, file_sha

N = 846
FILES = ("run.json", "predictions.jsonl", "metrics.json", "complete.json")
SOURCES = (
    "v2/zero_reference.py",
    "v2/native_generation.py",
    "v2/native_store.py",
    "v2/distributed_store.py",
    "v2/distributed_probe.py",
    "v2/adapters.py",
    "v2/worker.py",
    "v2/frozen/adapters.py",
    "v2/frozen/worker.py",
    "v2/calibration.py",
    "v2/offline.py",
    "v2/dispatch.py",
    "v2/nccl_probe.py",
    "scripts/pp_tp_node.sh",
    "envs/zero/ready.json",
    "envs/zero/freeze.txt",
)
PARITY = (
    "input_ids_hash",
    "input_tokens",
    "output_token_ids",
    "response",
    "response_with_special_tokens",
    "stop_reason",
)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _campaign(root):
    manifest = read(root / "data/manifest.json")
    item = root / "data/benchmark.jsonl"
    if (manifest["dataset_sha256"], manifest["workbook_sha256"], manifest["benchmark_questions"]) != (
        ZIP_HASH,
        XLS_HASH,
        N,
    ):
        raise ValueError("Unexpected 122B benchmark manifest")
    if manifest["files"]["benchmark.jsonl"] != file_sha(item):
        raise ValueError("Benchmark differs from the pinned manifest")
    rows = rows_from(item)
    if len(rows) != N:
        raise ValueError("Expected 846 unique benchmark questions")
    registry = read(root / "manifests/registry.json")
    pins = [m for m in registry["models"].values() if m["repo_id"] == REPO]
    if (
        len(pins) != 1
        or pins[0]["state"] != "pinned"
        or not re.fullmatch(r"[0-9a-f]{40}", pins[0]["revision"])
    ):
        raise ValueError("Missing immutable registry revision for " + REPO)
    return manifest, {r["id"]: r for r in rows}, pins[0]["revision"]


def _hashes(directory, filenames):
    return {name: file_sha(directory / name) for name in filenames}


def _protocol(run, revision, sources):
    from .zero_reference import ze_config

    p = run["protocol"]
    expected = dict(
        model_id=REPO,
        revision=revision,
        seed=42,
        prompt=PROMPT,
        max_new_tokens=48,
        generate="greedy",
        enable_thinking=False,
        adapter_sha256=SEALS["adapters.py"],
        dtype="auto",
        attention=None,
        backend="transformers",
        cpu_offload_gib=0,
        gpu_weight_gib=0,
        trust_remote_code=False,
        reference_execution="deepspeed-zero3",
        loader_sha256=sources["v2/zero_reference.py"],
        deepspeed=ze_config(),
    )
    if (
        any(k not in p or digest(p[k]) != digest(v) for k, v in expected.items())
        or sources["v2/frozen/adapters.py"] != p["adapter_sha256"]
        or sources["v2/frozen/worker.py"] != SEALS["worker.py"]
    ):
        raise ValueError("Native execution differs from the pinned Transformers/ZeRO protocol")
    for package in ("torch", "transformers", "deepspeed", "Pillow", "tokenizers"):
        if not isinstance(p["packages"].get(package), str) or not p["packages"][package]:
            raise ValueError("Missing native runtime package " + package)
    ranks = run["resources"]
    topology = [(r["host"], r["local"]) for r in ranks]
    if (
        len(ranks) != 4
        or [r["rank"] for r in ranks] != list(range(4))
        or len({r["uuid"] for r in ranks}) != 4
        or set(topology) != {(h, i) for h in ("cluster-node7", "cluster-node9") for i in (0, 1)}
        or any(
            not r["uuid"] or "A100" not in r["name"] or "MIG" in r["name"] or r["bytes"] < 75 * 2**30
            for r in ranks
        )
    ):
        raise ValueError("Expected four distinct full A100 GPUs on cluster-node7 and cluster-node9")


def _execution(directory, benchmark, revision, items_sha, sources):
    run = read(directory / "run.json")
    base = {k: v for k, v in run.items() if k not in ("protocol_digest", "run_digest")}
    if (
        run["run_digest"] != digest(base)
        or run["protocol_digest"] != digest(run["protocol"])
        or run["items_sha256"] != items_sha
        or run["mode"] != "benchmark"
        or run["batch_size"] != 1
        or run["limit"] is not None
    ):
        raise ValueError(f"Invalid native benchmark run at {directory}")
    _protocol(run, revision, sources)
    rows, m = load_point(directory)
    if (
        rows.keys() != benchmark.keys()
        or m["n"] != N
        or m["run_digest"] != run["run_digest"]
        or m["protocol_digest"] != run["protocol_digest"]
        or m["parity_passed"] is not True
        or m["reference_kind"] != "independent_native_hf_zero3_b1"
    ):
        raise ValueError(f"Wrong native benchmark coverage or receipt at {directory}")
    windows = m["attempt_windows_s"]
    jobs = {}
    counts = Counter()
    last = {}
    for qid, r in rows.items():
        if (
            any(r.get(k) != v for k, v in benchmark[qid].items())
            or "resposta" in r
            or "valor" in r
            or (
                r["status"],
                r["mode"],
                r["batch_size"],
                r["model_id"],
                r["revision"],
                r["run_digest"],
                r["protocol_digest"],
            )
            != ("ok", "benchmark", 1, REPO, revision, run["run_digest"], run["protocol_digest"])
        ):
            raise ValueError(f"Foreign native benchmark row {qid}")
        tokens = r["output_token_ids"]
        if (
            not isinstance(tokens, list)
            or not 0 < len(tokens) <= 48
            or r["output_tokens"] != len(tokens)
            or not all(type(x) is int and x >= 0 for x in tokens)
            or not re.fullmatch(r"[0-9a-f]{64}", r["input_ids_hash"])
            or type(r["input_tokens"]) is not int
            or r["input_tokens"] < 1
            or any(
                not isinstance(r[k], str) for k in ("response", "response_with_special_tokens", "stop_reason")
            )
        ):
            raise ValueError(f"Invalid native token record {qid}")
        attempt = r["attempt"]
        job = str(r["job"])
        latency, completed = r["latency_s"], r["completed_s"]
        if (
            not isinstance(attempt, str)
            or not re.fullmatch(r"[0-9a-f]{32}", attempt)
            or not job.isdecimal()
            or jobs.setdefault(attempt, job) != job
            or not _positive(latency)
            or not _positive(completed)
            or completed - latency + 1e-6 < last.get(attempt, 0)
            or not _positive(windows.get(attempt))
            or windows[attempt] < completed
        ):
            raise ValueError(f"Invalid native timing window at {qid}")
        last[attempt] = completed
        counts[attempt] += 1
    if windows.keys() != jobs.keys() or not all(_positive(m[k]) for k in ("load_s", "warmup_s")):
        raise ValueError("Incomplete native attempt timing")
    peak_fields = (
        "resident_weight_bytes_per_rank",
        "allocated_peak_bytes_per_rank",
        "reserved_peak_bytes_per_rank",
    )
    for k in peak_fields:
        if len(m[k]) != 4 or any(type(x) is not int or x <= 0 for x in m[k]):
            raise ValueError("Invalid native GPU evidence " + k)
    if not math.isclose(m["throughput_questions_s"], N / sum(windows.values()), rel_tol=1e-9):
        raise ValueError("Native throughput differs from the measured windows")
    window_files = [f"windows/{a}.json" for a in windows]
    window_hashes = _hashes(directory, window_files)
    peak_records = []
    for a in windows:
        receipt = read(directory / "windows" / (a + ".json"))
        if (
            receipt["n"] != counts[a]
            or str(receipt["job"]) != jobs[a]
            or receipt["elapsed_s"] != windows[a]
            or len(receipt["peaks"]) != 4
            or any(len(v) != 2 for v in receipt["peaks"])
        ):
            raise ValueError("Native attempt receipt disagrees with journal or metrics")
        peak_records.append(receipt["peaks"])
    for i, rank in enumerate(run["resources"]):
        resident, allocated, reserved = (m[k][i] for k in peak_fields)
        if [allocated, reserved] != [
            max(peaks[i][k] for peaks in peak_records) for k in (0, 1)
        ] or not resident <= allocated <= reserved <= rank["bytes"]:
            raise ValueError("Inconsistent per-rank resident, allocated or reserved bytes")
    return run, rows, m, jobs, window_hashes


def _build(root, directories):
    ds, benchmark, revision = _campaign(root)
    items_sha = ds["files"]["benchmark.jsonl"]
    sources = _hashes(root, SOURCES)
    seen_jobs, seen_attempts = set(), set()
    evidence, metrics = [], []
    for i, directory in enumerate(directories):
        hashes = _hashes(directory, FILES)
        run, rows, measurement, jobs, window_hashes = _execution(
            directory, benchmark, revision, items_sha, sources
        )
        if i == 0:
            oracle_run, oracle_rows = run, rows
        elif run != oracle_run:
            raise ValueError("Native repetitions have different protocols, resources or manifests")
        else:
            for qid, row in rows.items():
                for key in PARITY:
                    if row[key] != oracle_rows[qid][key]:
                        raise ValueError(f"Native repetition {i} differs at {qid}: {key}")
        job_ids = set(jobs.values())
        if seen_jobs & job_ids or seen_attempts & jobs.keys():
            raise ValueError("Native executions must have disjoint Slurm jobs and attempt IDs")
        seen_jobs.update(job_ids)
        seen_attempts.update(jobs)
        hashes.update(window_hashes)
        if hashes != _hashes(directory, hashes):
            raise ValueError(f"Native evidence changed during audit at {directory}")
        evidence.append(dict(path=str(directory.relative_to(root)), hashes=hashes, jobs=sorted(job_ids)))
        metrics.append(measurement)

    profile = dict(
        kind="native_hf_zero3_b1",
        production_approved=True,
        repo_id=REPO,
        revision=revision,
        selected_batch=1,
        verified_batches=[1],
        dataset_sha256=ds["dataset_sha256"],
        manifest_sha256=file_sha(root / "data/manifest.json"),
        benchmark_sha256=items_sha,
        reference_run=oracle_run["run_digest"],
        protocol=oracle_run["protocol"],
        resources=oracle_run["resources"],
        native_repetition_parity=True,
        sources=sources,
        executions=evidence,
    )
    profile["digest"] = digest(profile)
    return profile, oracle_rows, metrics


def _write_point(point, profile, rows, metrics):
    point.mkdir()
    ranks = profile["resources"]
    hardware = dict(gpus=[r["name"] for r in ranks], vram_bytes=[r["bytes"] for r in ranks], ranks=ranks)
    run = dict(
        mode="benchmark",
        protocol=profile,
        protocol_digest=profile["digest"],
        batch_size=1,
        limit=None,
        items_sha256=profile["benchmark_sha256"],
        resources=hardware,
    )
    run["run_digest"] = digest(run)
    atomic_json(point / "run.json", run)
    windows = []
    for i, m in enumerate(metrics):
        elapsed = sum(m["attempt_windows_s"].values())
        windows.append(
            dict(
                n=len(rows),
                repeat=i,
                elapsed_s=elapsed,
                attempt_windows_s=m["attempt_windows_s"],
                load_s=m["load_s"],
                warmup_s=m["warmup_s"],
            )
        )
    # For a resumed benchmark concatenate only measured attempt time, keeping real per-question latency.
    starts = {}
    offset = 0.0
    with (point / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for r in rows.values():
            a = r["attempt"]
            if a not in starts:
                starts[a] = offset
                offset += windows[0]["attempt_windows_s"][a]
            completed = starts[a] + r["completed_s"]
            row = dict(
                r,
                completed_s=completed,
                admitted_s=completed - r["latency_s"],
                protocol_digest=profile["digest"],
                run_digest=run["run_digest"],
                parity_key=profile["reference_run"],
            )
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    rate = sum(w["n"] for w in windows) / sum(w["elapsed_s"] for w in windows)
    allocated = [max(m["allocated_peak_bytes_per_rank"][i] for m in metrics) for i in range(4)]
    reserved = [max(m["reserved_peak_bytes_per_rank"][i] for m in metrics) for i in range(4)]
    atomic_json(
        point / "metrics.json",
        dict(
            mode="benchmark",
            n=len(rows),
            batch_size=1,
            parity_passed=True,
            run_digest=run["run_digest"],
            protocol_digest=profile["digest"],
            resources=hardware,
            windows=windows,
            throughput_questions_s=rate,
            load_s=metrics[0]["load_s"],
            warmup_s=metrics[0]["warmup_s"],
            peak_allocated_bytes=max(allocated),
            peak_reserved_bytes=max(reserved),
            per_gpu_peak_allocated_bytes=allocated,
            per_gpu_peak_reserved_bytes=reserved,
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
    return rate


def _selected(root, bench, profile, point, rate, profile_hash):
    cfg = dict(
        repo_id=REPO,
        revision=profile["revision"],
        gpus=4,
        dtype="auto",
        attention=None,
        python=str(root / "envs/zero/bin/python"),
        backend="transformers",
        reference_execution="deepspeed-zero3",
        cpu_offload_gib=0,
        gpu_weight_gib=0,
        max_new_tokens=48,
        max_batch_tokens=0,
    )
    chosen = dict(batch_size=1, rate=rate, metrics=str((bench / "batch-001/metrics.json").relative_to(root)))
    return dict(
        inputs=dict(profile=cfg, dataset_sha256=profile["dataset_sha256"], sources=profile["sources"]),
        selected=chosen,
        candidates=[chosen],
        measured_replicas=1,
        native_profile_sha256=profile_hash,
        point_hashes=_hashes(point, FILES),
        machine=dict(gpus=[[r["name"], r["bytes"]] for r in profile["resources"]]),
    )


def _commit_file(source, target):
    # A hard link commits a fully fsynced immutable file without replacing a racing publisher.
    try:
        os.link(source, target)
    except FileExistsError:
        if file_sha(source) != file_sha(target):
            raise ValueError(f"Refusing to replace existing calibration evidence at {target}") from None
    fd = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(root, oracle_dir, repeats, bench_dir):
    """Audit an oracle and two fresh full GPU runs. Commit profile.json last as the visibility marker."""
    root, bench = Path(root).resolve(), Path(bench_dir).resolve()
    dirs = [Path(p).resolve() for p in (oracle_dir, *repeats)]
    if len(dirs) != 3 or len(set(dirs)) != 3 or any(not d.is_relative_to(root) for d in [bench, *dirs]):
        raise ValueError(
            "Expected three distinct source directories and benchmark destination within the campaign"
        )
    with lock(bench / ".calibration-publish.lock"):
        if (bench / "distributed-profile.json").is_file() and read(bench / "distributed-profile.json").get(
            "independent_hf_output_parity"
        ):
            raise ValueError("An approved vLLM calibration already exists")
        if (bench / "diagnostic.json").is_file() and read(bench / "diagnostic.json").get(
            "production_approved"
        ):
            raise ValueError("An approved vLLM diagnostic already exists")
        if (bench / "profile.json").is_file() and not read(bench / "profile.json").get(
            "native_profile_sha256"
        ):
            raise ValueError("A different canonical calibration is already selected")
        profile, rows, metrics = _build(root, dirs)
        with TemporaryDirectory(prefix=".native-", dir=bench) as temporary:
            stage = Path(temporary)
            point = stage / "batch-001"
            rate = _write_point(point, profile, rows, metrics)
            atomic_json(stage / "native-profile.json", profile)
            selected = _selected(root, bench, profile, point, rate, file_sha(stage / "native-profile.json"))
            atomic_json(stage / "profile.json", selected)
            target = bench / "batch-001"
            if target.exists():
                if _hashes(target, FILES) != selected["point_hashes"]:
                    raise ValueError("A different benchmark batch-001 already exists")
            else:
                point.rename(target)
            _commit_file(stage / "native-profile.json", bench / "native-profile.json")
            _commit_file(stage / "profile.json", bench / "profile.json")
        return profile


def valid_profile(path, root, revision):
    """Check the pinned runtime, all three source receipts, and the committed canonical benchmark."""
    root, path = Path(root).resolve(), Path(path).resolve()
    bench = path.parent
    profile = read(path)
    ds, _, pinned = _campaign(root)
    if (
        path.name != "native-profile.json"
        or profile["digest"] != digest({k: v for k, v in profile.items() if k != "digest"})
        or profile["kind"] != "native_hf_zero3_b1"
        or profile["production_approved"] is not True
        or profile["native_repetition_parity"] is not True
        or profile["repo_id"] != REPO
        or profile["revision"] != revision
        or revision != pinned
        or profile["selected_batch"] != 1
        or profile["verified_batches"] != [1]
        or profile["dataset_sha256"] != ds["dataset_sha256"]
        or profile["manifest_sha256"] != file_sha(root / "data/manifest.json")
        or profile["benchmark_sha256"] != ds["files"]["benchmark.jsonl"]
        or profile["sources"] != _hashes(root, SOURCES)
    ):
        raise ValueError("Native calibration differs from the pinned campaign or runtime")
    proofs = profile["executions"]
    if len(proofs) != 3 or len({p["path"] for p in proofs}) != 3:
        raise ValueError("Missing native repetition receipts")
    for proof in proofs:
        source = (root / proof["path"]).resolve()
        names = proof["hashes"].keys()
        if (
            not source.is_relative_to(root)
            or not set(FILES) < names
            or any(not re.fullmatch(r"windows/[0-9a-f]{32}\.json", k) for k in names - set(FILES))
            or proof["hashes"] != _hashes(source, names)
        ):
            raise ValueError(f"Changed native calibration evidence at {source}")
    point = bench / "batch-001"
    rows, m = load_point(point)
    run = read(point / "run.json")
    if (
        len(rows) != N
        or m["protocol_digest"] != profile["digest"]
        or run["protocol"] != profile
        or run["protocol_digest"] != profile["digest"]
        or run["run_digest"] != m["run_digest"]
        or run["run_digest"] != digest({k: v for k, v in run.items() if k != "run_digest"})
    ):
        raise ValueError("Changed native canonical benchmark run")
    selected = _selected(root, bench, profile, point, m["throughput_questions_s"], file_sha(path))
    if selected != read(bench / "profile.json"):
        raise ValueError("Native calibration is not the committed canonical profile")
    return profile
