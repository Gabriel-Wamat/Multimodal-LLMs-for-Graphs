"""Independent native Transformers batch-one reference using GPU-resident DeepSpeed ZeRO-3."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from importlib import metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

from .adapters import PROMPT
from .calibration import adapter_implementation, scientific_source
from .distributed_probe import REPO, slurm_cmd
from .distributed_store import allocation_end, append, rows_from
from .models import atomic_json, lease, lock, read
from .worker import digest, file_sha


def ze_config():
    return {
        "train_batch_size": 4,
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "bf16": {"enabled": True},
        "fp16": {"enabled": False},
        "zero_optimization": {
            "stage": 3,
            "offload_param": {"device": "none"},
            "offload_optimizer": {"device": "none"},
            "stage3_param_persistence_threshold": 0,
            "stage3_prefetch_bucket_size": 0,
            "stage3_max_reuse_distance": 0,
            "stage3_max_live_parameters": 1_600_000_000,
        },
    }


def restore_native_rope(model, torch, device):
    # DeepSpeed 0.18 calls module.bfloat16() after loading weights. The pinned
    # HF architecture uses nonpersistent FP32 frequencies in both RoPE modules.
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeTextRotaryEmbedding,
        Qwen3_5MoeVisionRotaryEmbedding,
    )

    found = set()
    for m in model.modules():
        if isinstance(m, Qwen3_5MoeTextRotaryEmbedding) and m.rope_type == "default":
            kind = "text"
            fn = m.compute_default_rope_parameters
        elif isinstance(m, Qwen3_5MoeVisionRotaryEmbedding) and m.rope_type == "axial":
            kind = "vision"
            fn = m.compute_axial_rope_parameters
        else:
            continue
        canonical, scale = fn(m.config, device=device)
        if canonical.dtype != torch.float32 or canonical.device != device or kind in found:
            raise ValueError("Cannot establish the exact native rotary parameters")
        m.register_buffer("inv_freq", canonical, persistent=False)
        m.register_buffer("original_inv_freq", canonical.clone(), persistent=False)
        m.attention_scaling = scale
        if not torch.equal(m.inv_freq, m.original_inv_freq):
            raise ValueError("Native rotary frequencies differ after restoring the official values")
        found.add(kind)
    if found != {"text", "vision"}:
        raise ValueError("Native RoPE reconstruction requires the pinned Qwen text and vision configurations")


def open_journal(out, run, rows):
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "run.json"
    journal = out / "predictions.jsonl"
    if rp.is_file() and run != read(rp):
        raise ValueError("A different HF reference exists in this directory")
    atomic_json(rp, run)
    ids = {r["id"] for r in rows}
    attempts = {}
    counts = {}
    done = {}
    if journal.exists():
        with journal.open("r+b") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.seek(-len(line), 1)
                    f.truncate()
                    f.flush()
                    os.fsync(f.fileno())
                    break
                rec = json.loads(line)
                if rec["id"] not in ids or rec["id"] in done or rec["run_digest"] != run["run_digest"]:
                    raise ValueError("Invalid ZeRO reference journal")
                a = rec["attempt"]
                if a not in counts:
                    proof = out / "windows" / f"{a}.json"
                    attempts[a] = read(proof)["n"] if proof.exists() else 0
                    counts[a] = 0
                counts[a] += 1
                if counts[a] > attempts[a]:
                    if (out / "complete.json").exists() or f.read(1):
                        raise ValueError("A missing benchmark time receipt precedes another committed row")
                    f.seek(-len(line), 1)
                    f.truncate()
                    f.flush()
                    os.fsync(f.fileno())
                    break
                done[rec["id"]] = rec
    if (out / "complete.json").is_file():
        mark = read(out / "complete.json")
        if (
            set(done) != ids
            or mark["sha256"] != file_sha(journal)
            or mark["metrics_sha256"] != file_sha(out / "metrics.json")
            or mark["run_digest"] != run["run_digest"]
        ):
            raise ValueError("Invalid committed reference")
    return done


def run_rank(root, out, profile_path=None, shards="all"):
    import torch
    import torch.distributed as dist
    from .dispatch import require_allocation
    from .offline import allow_compute_peers, configure

    devices = require_allocation(torch, gpu_count=2)
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
    ).splitlines()
    if (
        set(nodes) != {"cluster-node7", "cluster-node9"}
        or int(os.environ["WORLD_SIZE"]) != 4
        or int(os.environ["LOCAL_WORLD_SIZE"]) != 2
        or any("A100" not in d["name"] or "MIG" in d["name"] or d["bytes"] < 75 * 1024**3 for d in devices)
    ):
        raise RuntimeError("HF ZeRO reference needs the target 2 x 2 full A100 allocation")
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    allow_compute_peers(nodes)
    pin = next(
        r["revision"] for r in read(root / "manifests/registry.json")["models"].values() if r["repo_id"] == REPO
    )
    configure(root, REPO, pin)
    from transformers import AutoProcessor, Qwen3_5MoeForConditionalGeneration, set_seed
    from transformers.integrations.deepspeed import HfDeepSpeedConfig
    import deepspeed

    dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    set_seed(42)
    try:
        parts = [None] * 4
        props = torch.cuda.get_device_properties(local)
        dist.all_gather_object(
            parts,
            dict(
                rank=rank,
                host=socket.gethostname().split(".")[0],
                uuid=str(props.uuid),
                name=props.name,
                bytes=props.total_memory,
                local=local,
                drivers=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                ).splitlines(),
                cuda=torch.version.cuda,
            ),
        )
        if len({(p["host"], p["uuid"]) for p in parts}) != 4:
            raise ValueError("Expected four distinct GPUs")
        from .nccl_probe import collect_timings

        timings = collect_timings(torch, dist, rank, 4, local)
        if rank == 0:
            atomic_json(
                out / ("nccl-" + os.environ["SLURM_JOB_ID"] + ".json"),
                dict(job=os.environ["SLURM_JOB_ID"], ranks=parts, all_reduce=timings),
            )
        item = root / "data/benchmark.jsonl"
        manifest = read(root / "data/manifest.json")
        rows = rows_from(item)
        if file_sha(item) != manifest["files"]["benchmark.jsonl"]:
            raise ValueError("Modified benchmark")
        protocol = dict(
            revision=pin,
            model_id=REPO,
            seed=42,
            prompt=PROMPT,
            max_new_tokens=48,
            generate="greedy",
            enable_thinking=False,
            adapter_sha256=file_sha(scientific_source("adapters.py")),
            dtype="auto",
            attention=None,
            backend="transformers",
            cpu_offload_gib=0,
            gpu_weight_gib=0,
            trust_remote_code=False,
            reference_execution="deepspeed-zero3",
            loader_sha256=file_sha(Path(__file__)),
            deepspeed=ze_config(),
            packages={
                k: metadata.version(k) for k in ("torch", "transformers", "deepspeed", "Pillow", "tokenizers")
            },
        )
        run = dict(
            protocol=protocol,
            batch_size=1,
            mode="benchmark",
            resources=parts,
            items_sha256=file_sha(item),
            limit=None,
        )
        run_id = digest(run)
        run.update(run_digest=run_id, protocol_digest=digest(protocol))
        native_profile = None
        if profile_path:
            from .native_store import valid_profile

            native_profile = valid_profile(profile_path, root, pin)
            if native_profile["protocol"] != protocol or native_profile["resources"] != parts:
                raise ValueError("Native production differs from the calibrated model or rank placement")
        with lock(out / ".reference.lock") if rank == 0 else nullcontext(), lease(root, REPO) as snapshot:
            if snapshot["revision"] != pin:
                raise ValueError("Different checkpoint revision")
            state = [None]
            if native_profile:
                state[0] = (set(), False)
            elif rank == 0:
                done = open_journal(out, run, rows)
                state[0] = (set(done), (out / "complete.json").is_file())
            dist.broadcast_object_list(state, src=0)
            committed, finished = state[0]
            if finished:
                return 0
            snap = str((root / snapshot["snapshot"]).resolve(strict=True))
            loading_start = time.time()
            started = time.monotonic()
            # Keep this object alive: the native HF loader consults it during init and loading.
            ds_cfg = HfDeepSpeedConfig(ze_config())
            model, loading = Qwen3_5MoeForConditionalGeneration.from_pretrained(
                snap,
                dtype="auto",
                local_files_only=True,
                trust_remote_code=False,
                output_loading_info=True,
                disable_mmap=False,
            )
            if (
                loading.get("missing_keys")
                or loading.get("mismatched_keys")
                or loading.get("error_msgs")
                or any(not k.startswith("mtp.") for k in loading.get("unexpected_keys", []))
            ):
                raise ValueError(f"HF failed to match checkpoint keys: {loading}")
            # Native ZeRO loading reports a reduced set of key diagnostics. Compare
            # parameter names independently against the immutable safetensors index.
            checkpoint_keys = set(read(Path(snap) / "model.safetensors.index.json")["weight_map"])
            checkpoint_keys = {k for k in checkpoint_keys if not k.startswith("mtp.")}
            state_keys = set(model.state_dict())
            if checkpoint_keys != state_keys:
                raise ValueError(
                    f"HF state/index differ: missing={sorted(state_keys - checkpoint_keys)[:8]}, "
                    f"unexpected={sorted(checkpoint_keys - state_keys)[:8]}"
                )
            engine, _, _, _ = deepspeed.initialize(model=model, config=ds_cfg.config, dist_init_required=False)
            model = engine.module.eval()
            restore_native_rope(model, torch, torch.device("cuda", local))
            partitioned = 0
            resident = 0
            expert_tensors = 0
            for name, p in model.named_parameters():
                shard = getattr(p, "ds_tensor", None)
                if shard is None or shard.device.type != "cuda":
                    raise ValueError(f"Parameter {name} does not have a resident ZeRO CUDA partition")
                partitioned += int(p.ds_numel)
                resident += shard.numel() * shard.element_size()
                if ".mlp.experts." in name and name.endswith(("gate_up_proj", "down_proj")):
                    if p.ds_shape[0] != model.config.text_config.num_experts:
                        raise ValueError("Incomplete expert bank")
                    expert_tensors += 1
            if expert_tensors != 2 * model.config.text_config.num_hidden_layers or not resident:
                raise ValueError("Incomplete MoE parameters")
            if any(b.device.type != "cuda" for b in model.buffers()):
                raise ValueError("Model buffer found outside CUDA")
            resident_all = [None] * 4
            dist.all_gather_object(resident_all, resident)
            adapter_args = SimpleNamespace(model_id=REPO, revision=pin, cpu_offload_gib=0, gpu_weight_gib=0)
            native = adapter_implementation(adapter_args).HFAdapter
            adapter = native.__new__(native)
            adapter.model = model
            adapter.processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
            adapter.processor.tokenizer.padding_side = "left"
            if adapter.processor.tokenizer.pad_token_id is None:
                adapter.processor.tokenizer.pad_token = adapter.processor.tokenizer.eos_token
            adapter.pad_id = adapter.processor.tokenizer.pad_token_id
            eos = model.generation_config.eos_token_id
            adapter.eos = set(eos if isinstance(eos, list) else [eos])
            adapter.torch = torch
            adapter.images = root / "data/images"
            adapter.ov15 = False
            adapter.device = torch.device("cuda", local)
            adapter.image_dtype = None
            adapter.max_new_tokens = 48
            torch.cuda.synchronize()
            load_s = time.monotonic() - started

            checked_images = set()
            last_peaks = []

            def generate(row):
                begin = time.monotonic()
                if (row["image"], row["image_sha256"]) not in checked_images:
                    if file_sha(root / row["image"]) != row["image_sha256"]:
                        raise ValueError(f"Frozen image mismatch for {row['id']}")
                    checked_images.add((row["image"], row["image_sha256"]))
                prepared = adapter.prepare([row])
                ids = prepared["input_ids"][0][prepared["attention_mask"][0].bool()].tolist()
                # Runs the frozen native HFAdapter.generate / official model.generate on all four ranks.
                generated = adapter.generate(prepared)[0]
                torch.cuda.synchronize()
                r = dict(row, **generated, input_tokens=len(ids), input_ids_hash=digest(ids))
                checks = [None] * 4
                dist.all_gather_object(
                    checks, (digest(r), torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
                )
                last_peaks[:] = [(v[1], v[2]) for v in checks]
                if len({v[0] for v in checks}) != 1:
                    raise ValueError("Unequal official HF reference across ranks")
                return r, time.monotonic() - begin

            smoke_path = root / "data/smoke.jsonl"
            if file_sha(smoke_path) != manifest["files"]["smoke.jsonl"]:
                raise ValueError("Modified smoke sample")
            start = time.monotonic()
            warm_rows = rows_from(smoke_path)
            smoke_file = out / "smoke.json"
            repeat_smoke = [False]
            if rank == 0 and not native_profile:
                if smoke_file.exists():
                    proof = read(smoke_file)
                    if (
                        proof["protocol_digest"] != run["protocol_digest"]
                        or proof["items_sha256"] != file_sha(smoke_path)
                        or proof["digest"] != digest(proof["rows"])
                        or [r["id"] for r in proof["rows"]] != [r["id"] for r in warm_rows]
                    ):
                        raise ValueError("Changed native smoke receipt")
                else:
                    repeat_smoke[0] = True
            dist.broadcast_object_list(repeat_smoke, src=0)
            smoke = [generate(r)[0] for r in (warm_rows if repeat_smoke[0] else warm_rows[:1])]
            warmup_s = time.monotonic() - start
            if native_profile:
                from .native_generation import produce
                from .distributed_store import shard_numbers

                return produce(
                    root,
                    out,
                    shard_numbers(shards),
                    native_profile,
                    generate,
                    rank,
                    torch,
                    dist,
                    loading_start,
                    load_s,
                    warmup_s,
                )
            if rank == 0 and repeat_smoke[0]:
                atomic_json(
                    smoke_file,
                    dict(
                        rows=smoke,
                        revision=pin,
                        seconds=warmup_s,
                        protocol_digest=run["protocol_digest"],
                        items_sha256=file_sha(smoke_path),
                        digest=digest(smoke),
                    ),
                )
            attempt = uuid4().hex
            committed_this_attempt = 0
            start = time.monotonic()
            ending = allocation_end()
            last_latency = warmup_s / max(1, len(smoke))
            for row in rows:
                if row["id"] in committed:
                    continue
                decision = [time.time() + max(180, 2 * last_latency) > ending if rank == 0 else None]
                dist.broadcast_object_list(decision, src=0)
                if decision[0]:
                    if rank == 0:
                        atomic_json(
                            out / (".resume-" + os.environ["SLURM_JOB_ID"]), {"reason": "walltime", "resume": True}
                        )
                    dist.barrier()
                    return 75
                result, latency = generate(row)
                last_latency = latency
                if rank == 0:
                    completed = time.monotonic() - start
                    result.update(
                        admitted_s=completed - latency,
                        status="ok",
                        mode="benchmark",
                        job=os.environ["SLURM_JOB_ID"],
                        attempt=attempt,
                        model_id=REPO,
                        revision=pin,
                        protocol_digest=run["protocol_digest"],
                        run_digest=run_id,
                        latency_s=latency,
                        completed_s=completed,
                        batch_size=1,
                    )
                    append(out, [result])
                    committed_this_attempt += 1
                    atomic_json(
                        out / "windows" / f"{attempt}.json",
                        dict(
                            n=committed_this_attempt,
                            elapsed_s=time.monotonic() - start,
                            job=os.environ["SLURM_JOB_ID"],
                            peaks=last_peaks,
                        ),
                    )
                    done[row["id"]] = result
            peaks = [None] * 4
            dist.all_gather_object(peaks, (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
            if rank == 0:
                if set(done) != {r["id"] for r in rows}:
                    raise ValueError("Incomplete HF oracle")
                windows = {r["attempt"] for r in done.values()}
                proofs = {a: read(out / "windows" / f"{a}.json") for a in windows}
                peaks = [[max(v["peaks"][r][i] for v in proofs.values()) for i in (0, 1)] for r in range(4)]
                windows = {a: v["elapsed_s"] for a, v in proofs.items()}
                elapsed = sum(windows.values())
                atomic_json(
                    out / "metrics.json",
                    dict(
                        run_digest=run_id,
                        protocol_digest=run["protocol_digest"],
                        mode="benchmark",
                        n=len(rows),
                        parity_passed=True,
                        reference_kind="independent_native_hf_zero3_b1",
                        load_s=load_s,
                        warmup_s=warmup_s,
                        throughput_questions_s=len(rows) / elapsed,
                        resident_weight_bytes_per_rank=resident_all,
                        allocated_peak_bytes_per_rank=[p[0] for p in peaks],
                        reserved_peak_bytes_per_rank=[p[1] for p in peaks],
                        attempt_windows_s=windows,
                    ),
                )
                atomic_json(
                    out / "complete.json",
                    dict(
                        n=len(done),
                        run_digest=run_id,
                        sha256=file_sha(out / "predictions.jsonl"),
                        metrics_sha256=file_sha(out / "metrics.json"),
                    ),
                )
            return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "production", "_rank"))
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", type=Path)
    p.add_argument("--shards", default="all")
    p.add_argument("--time")
    a = p.parse_args()
    if (a.action == "production" and not a.profile) or (a.action == "run" and a.profile):
        p.error("Native production requires a promoted native B1 --profile")
    if a.profile:
        a.profile = a.profile.resolve()
        from .distributed_store import shard_numbers

        shard_numbers(a.shards)
    root = a.root.resolve()
    out = a.out.resolve()
    if a.action == "_rank":
        return run_rank(root, out, a.profile, a.shards)
    if socket.gethostname().split(".")[0] not in {"slurm-client1", "slurm-client2", "slurm-manager1"}:
        raise RuntimeError("Launch the HF reference from an Apuana login")
    out.mkdir(parents=True, exist_ok=True)
    with lease(root, REPO) as snap:
        if a.profile:
            from .native_store import valid_profile

            valid_profile(a.profile, root, snap["revision"])
        cmd = slurm_cmd(
            root,
            sys.executable,
            out,
            None,
            phase="reference",
            profile=a.profile,
            shards=a.shards,
            time_limit=a.time,
        )
        return subprocess.run(cmd, cwd=root, env={**os.environ, "SLURM_EXIT_IMMEDIATE": "75"}).returncode


if __name__ == "__main__":
    raise SystemExit(main())
