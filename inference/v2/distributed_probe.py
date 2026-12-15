"""Fixed Qwen3.5-122B PP2 x TP2 diagnostic using vLLM's offline external launcher."""

import argparse
from contextlib import nullcontext
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

from .adapters import PROMPT, rgb_image
from .backend_probe import compare, reference_bundle, stratified_pairs
from .models import atomic_json, lease, read
from .worker import digest, file_sha
from .dispatch import duration_minutes
from . import distributed_store as storage
from .models import lock

REPO = "Qwen/Qwen3.5-122B-A10B"
RELEASE = "0.32.0"
CONTEXT = 16384


def backend_version():
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return None


def slurm_cmd(root, python, out, reference, phase="diagnostic", profile=None, shards="all", time_limit=None):
    limit = time_limit or ("00:45:00" if phase == "diagnostic" else "1-00:00:00")
    if not 0 < duration_minutes(limit) <= 2 * 24 * 60:
        raise ValueError("Invalid short-complex time limit")
    cmd = [
        "srun",
        "--immediate=1",
        "--kill-on-bad-exit=1",
        "--partition=short-complex",
        "--qos=complex",
        "--nodes=2",
        "--ntasks-per-node=1",
        "--gres=gpu:2",
        "--nodelist=cluster-node7,cluster-node9",
        "--cpus-per-task=8",
        "--mem=235G" if phase == "reference" else "--mem=120G",
        "--time=" + limit,
        str(root / "scripts/pp_tp_node.sh"),
        str(python),
        str(root),
        str(out),
    ]
    if phase == "reference":
        return [*cmd, "--zero-reference", *(["--profile", str(profile), "--shards", shards] if profile else [])]
    cmd += ["--phase", phase, "--shards", shards]
    if reference:
        cmd += ["--reference", str(reference)]
    if profile:
        cmd += ["--profile", str(profile)]
    return cmd


def fingerprint(tensor):
    import torch

    x = tensor.detach().cpu().contiguous()
    return dict(
        dtype=str(x.dtype),
        shape=list(x.shape),
        sha256=hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest(),
    )


def model_input(row, root, proc):
    path = root / row["image"]
    if file_sha(path) != row["image_sha256"]:
        raise ValueError(f"Changed image for {row['id']}")
    image = rgb_image(str(path))
    chat = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT.format(question=row["pergunta"], fmt=row["formato"])},
            ],
        }
    ]
    canonical = proc.apply_chat_template(
        [chat],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        padding=True,
        return_tensors="pt",
        return_dict=True,
    )
    text = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not all(k in canonical for k in ("pixel_values", "input_ids", "image_grid_thw")):
        raise ValueError("Official Qwen processor did not supply the expected inputs")
    return {"prompt": text, "multi_modal_data": {"image": image}}, {
        "input_ids_hash": digest(canonical["input_ids"][0].tolist()),
        "input_tokens": canonical["input_ids"].shape[-1],
        "pixel_values": fingerprint(canonical["pixel_values"]),
        "image_grid_thw": fingerprint(canonical["image_grid_thw"].reshape(-1, 3)),
        "prompt_hash": digest(text),
    }


def visual_audit(llm, row, request, expected, params):
    p = llm.llm_engine.input_processor.process_inputs(
        "v2-input-audit-" + row["id"], request, params, ("generate",)
    )
    if len(p.mm_features) != 1 or p.mm_features[0].data is None:
        raise ValueError("vLLM cannot expose the image tensors for independent verification")
    data = p.mm_features[0].data.get_data()
    actual = {
        "pixel_values": fingerprint(data["pixel_values"]),
        "image_grid_thw": fingerprint(data["image_grid_thw"].reshape(-1, 3)),
        "input_ids_hash": digest(list(p.prompt_token_ids)),
    }
    return {"matches": all(actual[k] == expected[k] for k in actual), "engine": actual, "official": expected}


def validate_inputs(args, root):
    item = root / "data/benchmark.jsonl"
    rows = [json.loads(line) for line in item.read_text().splitlines()]
    subset = rows if getattr(args, "phase", None) == "benchmark" else stratified_pairs(rows, 42)
    registry = next(m for m in read(root / "manifests/registry.json")["models"].values() if m["repo_id"] == REPO)
    ref_run, refs = None, None
    if args.reference:
        ref_run, refs = reference_bundle(args.reference, item, REPO)
        protocol = ref_run["protocol"]
        if any(
            (
                protocol["revision"] != registry["revision"],
                protocol["prompt"] != PROMPT,
                protocol["enable_thinking"] is not False,
                protocol["generate"] != "greedy",
                protocol["max_new_tokens"] != 48,
                protocol["seed"] != 42,
                protocol["dtype"] != "auto",
                protocol.get("cpu_offload_gib", 0) != 0,
                protocol.get("attention") is not None,
            )
        ):
            raise ValueError("The reference generation protocol differs")
        from .calibration import scientific_source

        if protocol["adapter_sha256"] != file_sha(scientific_source("adapters.py")):
            raise ValueError("The reference used a different HF adapter")
    return item, subset, registry, ref_run, refs


def grouped(engine, rows, root, processor, params, width, torch):
    outputs = []
    clocks = []
    began = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for index in range(0, len(rows), width):
        chunk = rows[index : index + width]
        start = time.monotonic() - began
        payload = [model_input(r, root, processor)[0] for r in chunk]
        outputs.extend(engine.generate(payload, params, use_tqdm=False))
        torch.cuda.synchronize()
        end = time.monotonic() - began
        clocks.extend(
            [dict(admitted_s=start, completed_s=end, latency_s=end - start, batch_size=len(chunk))] * len(chunk)
        )
    return outputs, clocks, (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())


def production(args, root, engine, processor, params, rank, controls, torch, ranks, loaded, loading_started):
    import torch.distributed as dist
    from uuid import uuid4

    revision = next(
        r["revision"] for r in read(root / "manifests/registry.json")["models"].values() if r["repo_id"] == REPO
    )
    profile = storage.valid_profile(args.profile, root, revision)
    if profile["ranks"] != ranks:
        raise ValueError("GPU/driver or rank placement differs from the calibrated setup")
    oom_events = args.out / ".oom"
    width = (
        1
        if oom_events.is_dir() and any(oom_events.glob(profile["digest"] + "-*.json"))
        else profile["selected_batch"]
    )
    warmup = None
    ending = storage.allocation_end()
    last_latency = 0.0
    for idx in storage.shard_numbers(args.shards):
        item = root / f"data/shards/{idx:05d}.jsonl"
        if file_sha(item) != read(root / "data/manifest.json")["files"][f"shards/{idx:05d}.jsonl"]:
            raise ValueError("Shard differs from frozen dataset")
        rows = storage.rows_from(item)
        out = args.out / f"{idx:05d}"
        # Only the leader writes, and all ranks consume the same committed ID set.
        with lock(out / "production.lock") if rank == 0 else nullcontext():
            info = [None]
            if rank == 0:
                run, previous, complete = storage.begin(out, item, rows, profile)
                info[0] = (set(previous), complete)
            dist.broadcast_object_list(info, src=0, group=controls)
            done, skip = info[0]
            if skip:
                continue
            left = [r for r in rows if r["id"] not in done]
            first_shard = warmup is None
            attempt = uuid4().hex
            clock_path = out / f"clock-{attempt}.json"
            clock = dict(
                started=loading_started if first_shard else time.time(),
                attempt=attempt,
                job=os.environ["SLURM_JOB_ID"],
                load_s=loaded if first_shard else 0.0,
            )
            if rank == 0:
                atomic_json(clock_path, clock)
            if first_shard:
                sample, _ = model_input(rows[0], root, processor)
                start = time.monotonic()
                engine.generate([sample], params, use_tqdm=False)
                torch.cuda.synchronize()
                warmup = time.monotonic() - start
            torch.cuda.reset_peak_memory_stats()
            clock["warmup_s"] = warmup if first_shard else 0.0
            if rank == 0:
                atomic_json(clock_path, clock)
            began = time.monotonic()
            for start in range(0, len(left), width):
                decision = [time.time() + max(180, 2 * last_latency) > ending if rank == 0 else None]
                dist.broadcast_object_list(decision, src=0, group=controls)
                if decision[0]:
                    if rank == 0:
                        atomic_json(clock_path, dict(clock, finished=time.time()))
                        atomic_json(
                            args.out / (".resume-" + os.environ["SLURM_JOB_ID"]),
                            {"reason": "walltime", "resume": True},
                        )
                    dist.barrier(group=controls)
                    return 75
                group = left[start : start + width]
                admitted = time.monotonic() - began
                inputs = [model_input(r, root, processor) for r in group]
                if any(c["input_tokens"] + 48 > CONTEXT for _, c in inputs):
                    raise ValueError("Uncalibrated context length")
                device_start = time.monotonic()
                outputs = engine.generate([p for p, _ in inputs], params, use_tqdm=False)
                torch.cuda.synchronize()
                end = time.monotonic() - began
                last_latency = end - admitted
                if len(outputs) != len(group):
                    raise ValueError("Incomplete vLLM response")
                signatures = []
                records = []
                for row, (_, expected), result in zip(group, inputs, outputs):
                    if (
                        digest(list(result.prompt_token_ids)) != expected["input_ids_hash"]
                        or len(result.outputs) != 1
                    ):
                        raise ValueError("Production input token mapping changed")
                    seq = result.outputs[0]
                    tokens = list(seq.token_ids)
                    signatures.append((row["id"], tokens, seq.text))
                    if rank == 0:
                        records.append(
                            dict(
                                row,
                                model_id=REPO,
                                revision=revision,
                                **storage.decoded_fields(seq, processor),
                                input_ids_hash=expected["input_ids_hash"],
                                input_tokens=expected["input_tokens"],
                                protocol_digest=profile["digest"],
                                run_digest=run["run_digest"],
                                status="ok",
                                attempt=attempt,
                                job=os.environ["SLURM_JOB_ID"],
                                latency_s=end - admitted,
                                admitted_s=admitted,
                                completed_s=end,
                                batch_size=len(group),
                                batch_service_s=began + end - device_start,
                            )
                        )
                signatures_per_rank = [None] * 4
                dist.all_gather_object(signatures_per_rank, digest(signatures), group=controls)
                if len(set(signatures_per_rank)) != 1:
                    raise ValueError("Rank output mismatch")
                if rank == 0:
                    storage.append(out, records)
                    previous.update({r["id"]: r for r in records})
            peaks = [None] * 4
            dist.all_gather_object(
                peaks, (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()), group=controls
            )
            if rank == 0:
                atomic_json(clock_path, dict(clock, finished=time.time()))
                clocks = [read(p) for p in out.glob("clock-*.json")]
                storage.finish(
                    out,
                    run,
                    previous,
                    rows,
                    peaks,
                    sum(c.get("load_s", 0) for c in clocks),
                    sum(c.get("warmup_s", 0) for c in clocks),
                )
            dist.barrier(group=controls)
    return 0


def rank_main(args, root):
    import torch
    from .dispatch import require_allocation
    from .offline import allow_compute_peers, disable_downloads

    devices = require_allocation(torch, gpu_count=2)
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    minimum = 580 if int(torch.version.cuda.split(".")[0]) >= 13 else 525
    if not drivers or any(int(v.split(".")[0]) < minimum for v in drivers):
        raise RuntimeError(f"GPU driver below the CUDA runtime requirement for {torch.version.cuda}")
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
    ).splitlines()
    if (
        (int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_WORLD_SIZE"])) != (4, 2)
        or set(nodes) != {"cluster-node7", "cluster-node9"}
        or any("A100" not in d["name"] or "MIG" in d["name"] or d["bytes"] < 75 * 1024**3 for d in devices)
    ):
        raise RuntimeError("The distributed profile requires 2 full A100 80GB on each of nodes 7 and 9")
    allow_compute_peers(nodes)
    disable_downloads()
    if backend_version() != RELEASE:
        raise RuntimeError(f"Inspect vLLM {RELEASE} before acquiring this allocation")
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    os.environ.update(
        VLLM_HOST_IP=socket.gethostbyname(socket.gethostname()),
        VLLM_NO_USAGE_STATS="1",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        DO_NOT_TRACK="1",
    )
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from vllm.distributed.parallel_state import get_pp_group, get_tp_group, get_world_group
    import torch.distributed as dist

    item, rows, registry, reference, refs = validate_inputs(args, root)
    with lease(root, REPO) as saved:
        if saved["revision"] != registry["revision"]:
            raise ValueError("Different snapshot revision")
        snap = str((root / saved["snapshot"]).resolve(strict=True))
        loading_started = time.time()
        proc = AutoProcessor.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
        requests = []
        expected = []
        for row in [] if args.phase == "production" else rows:
            payload, canonical = model_input(row, root, proc)
            if canonical["input_tokens"] + 48 > CONTEXT:
                raise ValueError("Request exceeds fixed diagnostic context")
            requests.append(payload)
            expected.append(canonical)
        start = time.monotonic()
        engine = LLM(
            model=snap,
            tokenizer=snap,
            trust_remote_code=False,
            dtype="auto",
            seed=42,
            distributed_executor_backend="external_launcher",
            pipeline_parallel_size=2,
            tensor_parallel_size=2,
            enable_expert_parallel=False,
            cpu_offload_gb=0,
            enable_prefix_caching=False,
            mm_processor_cache_gb=0,
            limit_mm_per_prompt={"image": 1},
            gpu_memory_utilization=0.90,
            max_num_seqs=2,
            max_model_len=CONTEXT,
            enforce_eager=True,
        )
        torch.cuda.synchronize()
        loaded = time.monotonic() - start
        controls = get_world_group().cpu_group
        rank_info = dict(
            rank=rank,
            hostname=socket.gethostname().split(".")[0],
            local=local,
            drivers=drivers,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            packages={k: metadata.version(k) for k in ("transformers", "tokenizers", "Pillow", "vllm")},
            uuid=str(torch.cuda.get_device_properties(local).uuid),
            tp_group=list(get_tp_group().ranks),
            pp_group=list(get_pp_group().ranks),
            devices=devices,
        )
        ranks = [None] * 4
        dist.all_gather_object(ranks, rank_info, group=controls)
        if len({(r["hostname"], r["uuid"]) for r in ranks}) != 4:
            raise RuntimeError("Duplicated CUDA device")
        for r in ranks:
            by_rank = {v["rank"]: v for v in ranks}
            if (
                len(r["tp_group"]) != 2
                or len(r["pp_group"]) != 2
                or {by_rank[x]["hostname"] for x in r["tp_group"]} != {r["hostname"]}
                or {by_rank[x]["hostname"] for x in r["pp_group"]} != set(nodes)
            ):
                raise RuntimeError("Actual TP and PP groups differ from the approved placement")
        params = SamplingParams(n=1, temperature=0, max_tokens=48, seed=42)
        if args.phase == "production":
            return production(
                args, root, engine, proc, params, rank, controls, torch, ranks, loaded, loading_started
            )
        audits = [visual_audit(engine, r, p, c, params) for r, p, c in zip(rows, requests, expected)]
        if not all(a["matches"] for a in audits):
            if rank == 0:
                atomic_json(
                    args.out / "input-mismatch.json",
                    dict(
                        production_approved=False,
                        revision=saved["revision"],
                        artifact_sha256=file_sha(item),
                        reference_run=reference["run_digest"] if reference else None,
                        audits=audits,
                    ),
                )
            raise ValueError("vLLM inputs differ from the official HF processor")
        start = time.monotonic()
        engine.generate(requests[:1], params, use_tqdm=False)
        torch.cuda.synchronize()
        warmup_s = time.monotonic() - start
        timings = []
        stable = [True, True]
        first_signature = None
        peak_by_width = [[0, 0], [0, 0]]
        from . import pass_journal

        pass_identity = dict(
            revision=saved["revision"],
            reference_run=reference["run_digest"] if reference else None,
            captures=file_sha(item),
            runtime=storage.runtime_identity(root),
            ranks=ranks,
            context=CONTEXT,
            seed=42,
            max_new_tokens=48,
        )
        deadline = storage.allocation_end()
        for repeat in range(3 if args.phase == "benchmark" else 1):
            points = []
            signature = []
            for width in (1, 2):
                cached = [
                    pass_journal.load_pass(args.out, pass_identity, repeat, width, rows, phase=args.phase)
                    if rank == 0
                    else None
                ]
                dist.broadcast_object_list(cached, src=0, group=controls)
                result = cached[0]
                if result is None:
                    previous = [t[f"b{width}_s"] for t in timings]
                    margin = max(240, 1.25 * max(previous)) if previous else 240
                    pause = [time.time() + margin > deadline if rank == 0 else None]
                    dist.broadcast_object_list(pause, src=0, group=controls)
                    if pause[0]:
                        if rank == 0:
                            atomic_json(
                                args.out / (".resume-" + os.environ["SLURM_JOB_ID"]),
                                {"resume": True, "reason": "timed pass"},
                            )
                        dist.barrier(group=controls)
                        return 75
                    dist.barrier(group=controls)
                    started = time.monotonic()
                    outputs, clocks, peak = grouped(engine, rows, root, proc, params, width, torch)
                    torch.cuda.synchronize()
                    dist.barrier(group=controls)
                    elapsed = time.monotonic() - started
                    details = [None] * 4
                    dist.all_gather_object(
                        details, (elapsed, peak, pass_journal.output_signature(outputs)), group=controls
                    )
                    duration = max(t[0] for t in details)
                    peaks = [t[1] for t in details]
                    signatures = [t[2] for t in details]
                    if rank == 0 and args.phase == "benchmark":
                        pass_journal.save_pass(
                            args.out,
                            pass_identity,
                            repeat,
                            width,
                            rows,
                            outputs,
                            clocks,
                            duration,
                            peaks,
                            signatures,
                            phase=args.phase,
                        )
                else:
                    outputs, clocks, duration, peaks, signatures = result
                signature.append(signatures[rank])
                points.append((outputs, clocks, duration))
                for i, observed in enumerate(peaks[rank]):
                    peak_by_width[width - 1][i] = max(peak_by_width[width - 1][i], observed)
            (single, times1, b1_s), (batched, times2, b2_s) = points
            timings.append(dict(b1_s=b1_s, b2_s=b2_s))
            if repeat == 0:
                first_points = (single, batched, times1, times2)
            if first_signature is None:
                first_signature = signature
            stable = [s and current == first for s, current, first in zip(stable, signature, first_signature)]
        if len(single) != len(rows) or len(batched) != len(rows):
            raise ValueError("Inconsistent output coverage")
        results = []
        for row, expected_input, one, many in zip(rows, expected, single, batched):
            sample = {
                "input_ids_hash": expected_input["input_ids_hash"],
                "response": one.outputs[0].text,
                "output_token_ids": list(one.outputs[0].token_ids),
            }
            check = compare(row, sample, many)
            b1_input = list(one.prompt_token_ids)
            check.update(
                b1_input_matches_hf=digest(b1_input) == expected_input["input_ids_hash"],
                b1_output_ids=sample["output_token_ids"],
                b1_response=sample["response"],
            )
            if refs:
                check["independent_hf"] = compare(row, refs[row["id"]], one)
            results.append(check)
        signatures = [None] * 4
        dist.all_gather_object(signatures, (digest(results), tuple(signature), tuple(stable)), group=controls)
        peaks = [None] * 4
        dist.all_gather_object(peaks, peak_by_width, group=controls)
        match = all(
            all(c[k] for k in ("same_input_ids", "same_output_ids", "same_decoded_text", "b1_input_matches_hf"))
            for c in results
        )
        oracle = (
            all(
                all(c["independent_hf"][k] for k in ("same_input_ids", "same_output_ids", "same_decoded_text"))
                for c in results
            )
            if refs
            else None
        )
        serial_valid = (
            all(r["b1_input_matches_hf"] for r in results)
            and all(s[2][0] for s in signatures)
            and len({s[1][0] for s in signatures}) == 1
        )
        batch_valid = serial_valid and match and all(s[2][1] for s in signatures) and len(set(signatures)) == 1
        approved = args.phase == "benchmark" and serial_valid and oracle is True
        if rank == 0:
            atomic_json(
                args.out / "diagnostic.json",
                dict(
                    revision=saved["revision"],
                    repo_id=REPO,
                    job=os.environ["SLURM_JOB_ID"],
                    production_approved=approved,
                    status="measured",
                    vllm=RELEASE,
                    backend="external_launcher",
                    artifact_sha256=file_sha(item),
                    resources=ranks,
                    load_s=loaded,
                    b1_s=b1_s,
                    b2_s=b2_s,
                    timings=timings,
                    serial_stable=serial_valid,
                    batch_stable=batch_valid,
                    warmup_s=warmup_s,
                    per_rank_peaks=peaks,
                    measure_scope="PNG, official processor, vLLM generation, synchronization",
                    same_answers_across_ranks=len(set(signatures)) == 1,
                    batch_parity=match,
                    independent_hf_output_parity=oracle,
                    hf_run_digest=reference["run_digest"] if reference else None,
                    input_audits=audits,
                    results=results,
                ),
            )
            if approved:
                # Prefer B1 when its throughput is within 5% of B2's.
                chosen = (
                    1
                    if not batch_valid or sum(t["b2_s"] for t in timings) >= 0.95 * sum(t["b1_s"] for t in timings)
                    else 2
                )
                profile = dict(
                    repo_id=REPO,
                    revision=saved["revision"],
                    ranks=ranks,
                    seed=42,
                    enable_thinking=False,
                    max_new_tokens=48,
                    generation="greedy",
                    max_model_len=CONTEXT,
                    dtype="auto",
                    vllm=RELEASE,
                    selected_batch=chosen,
                    verified_batches=[1, 2] if batch_valid else [1],
                    reference_run=reference["run_digest"],
                    independent_hf_output_parity=True,
                    dataset_sha256=read(root / "data/manifest.json")["dataset_sha256"],
                    sources=storage.runtime_identity(root),
                    benchmark_sha256=file_sha(item),
                    calibration_sha256=file_sha(args.out / "diagnostic.json"),
                )
                profile["digest"] = digest(profile)
                with lock(args.out / ".calibration-publish.lock"):
                    existing = args.out / "profile.json"
                    if existing.exists():
                        if read(existing).get("distributed_profile_sha256") != file_sha(
                            args.out / "distributed-profile.json"
                        ):
                            raise ValueError("The selected canonical backend is already published")
                        storage.valid_profile(args.out / "distributed-profile.json", root, saved["revision"])
                        return 0
                    atomic_json(args.out / "distributed-profile.json", profile)
                    storage.publish_calibration(
                        args.out,
                        root,
                        profile,
                        rows,
                        *first_points,
                        expected,
                        timings,
                        peaks,
                        loaded,
                        warmup_s,
                        proc,
                    )
        return 0 if approved or (args.phase == "diagnostic" and batch_valid and oracle is not False) else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "run", "benchmark", "production", "_rank"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--shards", default="all")
    parser.add_argument("--time", help="Slurm walltime for the immediate allocation")
    parser.add_argument("--phase", choices=("diagnostic", "benchmark", "production"))
    args = parser.parse_args()
    root = args.root.resolve()
    if args.out:
        args.out = args.out.resolve()
    if args.reference:
        args.reference = args.reference.resolve()
    if args.profile:
        args.profile = args.profile.resolve()
    if args.action == "inspect":
        print(
            json.dumps(
                {
                    "python": sys.executable,
                    "vllm": backend_version(),
                    "target": RELEASE,
                    "diagnostic_only": True,
                    "requires": "two full A100 80GB each on two allocated Apuana nodes",
                }
            )
        )
        return 0
    if args.out is None:
        parser.error("--out is required")
    if args.action != "_rank":
        args.phase = args.action if args.action in ("benchmark", "production") else "diagnostic"
    if args.phase == "benchmark" and not args.reference:
        parser.error("An intact HF B1 reference is required for promotion")
    if args.phase == "production" and not args.profile:
        parser.error("A parity-approved distributed profile is required")
    if args.phase == "production":
        storage.shard_numbers(args.shards)
    if args.action == "_rank":
        try:
            return rank_main(args, root)
        except Exception as e:
            torch = sys.modules.get("torch")
            optional_import = isinstance(e, ImportError) and str(getattr(e, "name", "")).split(".")[0] in {
                "vllm",
                "flashinfer",
                "triton",
                "torch",
            }
            if (
                args.phase == "benchmark"
                and torch
                and (
                    isinstance(e, (torch.cuda.OutOfMemoryError, NotImplementedError))
                    or optional_import
                    or str(e).startswith("GPU driver below the CUDA runtime requirement")
                )
            ):
                from .dispatch import require_allocation

                require_allocation(torch, gpu_count=2)
                ref = read(args.reference / "run.json")
                atomic_json(
                    args.out / "backend-unsupported.json",
                    dict(
                        job=os.environ["SLURM_JOB_ID"],
                        production_approved=False,
                        revision=ref["protocol"]["revision"],
                        reference_run=ref["run_digest"],
                        artifact_sha256=file_sha(root / "data/benchmark.jsonl"),
                        error=repr(e),
                        vllm=backend_version(),
                    ),
                )
            if (
                args.phase == "production"
                and torch
                and isinstance(e, torch.cuda.OutOfMemoryError)
                and "cuda" in str(e).lower()
            ):
                profile = read(args.profile)["digest"]
                attempt = os.environ.get("SLURM_JOB_ID", "unknown") + "-" + os.environ.get("RANK", "unknown")
                atomic_json(args.out / ".oom" / f"{profile}-{attempt}.json", dict(error=str(e), profile=profile))
            raise
    if platform.system() != "Linux" or socket.gethostname().split(".")[0] not in {
        "slurm-client1",
        "slurm-client2",
        "slurm-manager1",
    }:
        raise RuntimeError("Launch from an Apuana Slurm login host")
    args.out.mkdir(parents=True, exist_ok=args.phase in ("benchmark", "production"))
    if backend_version() != RELEASE:
        atomic_json(
            args.out / "unavailable.json",
            dict(
                reason="compatible vLLM interpreter unavailable",
                found=backend_version(),
                required=RELEASE,
                production_approved=False,
            ),
        )
        return 78
    _, _, registry, _, _ = validate_inputs(args, root)
    if args.phase == "production":
        storage.valid_profile(args.profile, root, registry["revision"])
    with lease(root, REPO):
        return subprocess.run(
            slurm_cmd(
                root, sys.executable, args.out, args.reference, args.phase, args.profile, args.shards, args.time
            ),
            env={**os.environ, "SLURM_EXIT_IMMEDIATE": "75"},
            cwd=root,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
