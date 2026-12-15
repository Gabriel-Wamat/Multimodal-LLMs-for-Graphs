"""Write production shards with the calibrated native ZeRO-3 batch-one generator."""

from contextlib import nullcontext
import os
import time
from uuid import uuid4

from . import distributed_store as store
from .models import atomic_json, lock, read
from .worker import file_sha


def produce(root, out, indices, profile, generate, rank, torch, dist, loading_start, load_s, warmup_s):
    manifest = read(root / "data/manifest.json")
    deadline = store.allocation_end()
    charge_startup = True
    last_latency = warmup_s
    for i in indices:
        item = root / f"data/shards/{i:05d}.jsonl"
        if file_sha(item) != manifest["files"][f"shards/{i:05d}.jsonl"]:
            raise ValueError("Production shard changed")
        rows = store.rows_from(item)
        part = out / f"{i:05d}"
        with lock(part / "production.lock") if rank == 0 else nullcontext():
            state = [None]
            if rank == 0:
                run, previous, complete = store.begin(part, item, rows, profile)
                state[0] = (set(previous), complete)
            dist.broadcast_object_list(state, src=0)
            committed, complete = state[0]
            if complete:
                continue
            attempt = uuid4().hex
            clock_path = part / f"clock-{attempt}.json"
            clock = dict(
                started=loading_start if charge_startup else time.time(),
                load_s=load_s if charge_startup else 0.0,
                warmup_s=warmup_s if charge_startup else 0.0,
                job=os.environ["SLURM_JOB_ID"],
                attempt=attempt,
            )
            charge_startup = False
            if rank == 0:
                atomic_json(clock_path, clock)
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            for row in rows:
                if row["id"] in committed:
                    continue
                stop = [time.time() + max(180, 2 * last_latency) > deadline if rank == 0 else None]
                dist.broadcast_object_list(stop, src=0)
                if stop[0]:
                    if rank == 0:
                        atomic_json(clock_path, dict(clock, finished=time.time()))
                        atomic_json(out / (".resume-" + os.environ["SLURM_JOB_ID"]), {"resume": True})
                    dist.barrier()
                    return 75
                admitted = time.monotonic() - started
                result, last_latency = generate(row)
                if rank == 0:
                    end = time.monotonic() - started
                    result.update(
                        model_id=profile["repo_id"],
                        revision=profile["revision"],
                        status="ok",
                        mode="production",
                        batch_size=1,
                        attempt=attempt,
                        job=clock["job"],
                        run_digest=run["run_digest"],
                        protocol_digest=profile["digest"],
                        admitted_s=admitted,
                        completed_s=end,
                        latency_s=end - admitted,
                        batch_service_s=last_latency,
                    )
                    store.append(part, [result])
                    previous[row["id"]] = result
            peaks = [None] * 4
            dist.all_gather_object(peaks, (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()))
            if rank == 0:
                atomic_json(clock_path, dict(clock, finished=time.time()))
                clocks = [read(x) for x in part.glob("clock-*.json")]
                store.finish(
                    part,
                    run,
                    previous,
                    rows,
                    peaks,
                    sum(c["load_s"] for c in clocks),
                    sum(c["warmup_s"] for c in clocks),
                )
            dist.barrier()
    return 0
