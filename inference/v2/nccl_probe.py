"""Measure four allocated A100 ranks (two nodes, two GPUs/node) without loading a model."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import socket
import subprocess
import time

from .models import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist
    from .dispatch import require_allocation

    require_allocation(torch)
    nnodes = int(os.environ["SLURM_NNODES"])
    world = int(os.environ["SLURM_NTASKS"])
    rank = int(os.environ["SLURM_PROCID"])
    local = int(os.environ["SLURM_LOCALID"])
    if (nnodes, world) != (2, 4) or local not in (0, 1):
        raise RuntimeError("Two compute hosts with two ranks on each host are required")
    visible = torch.cuda.device_count()
    if visible not in (1, 2):
        raise RuntimeError("Unexpected CUDA rank visibility")
    device = 0 if visible == 1 else local
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    if "A100" not in props.name or "MIG" in props.name or props.total_memory < 75 * 1024**3:
        raise RuntimeError(f"Each rank needs a full 80GB A100; received {props.name}, {props.total_memory} bytes")
    nodes = subprocess.check_output(
        ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]], text=True
    ).splitlines()
    os.environ.update(MASTER_ADDR=nodes[0], MASTER_PORT=str(20000 + int(os.environ["SLURM_JOB_ID"]) % 30000))
    dist.init_process_group("nccl", rank=rank, world_size=world, timeout=timedelta(seconds=120))
    try:
        host = socket.gethostname().split(".")[0]
        gpu_uuid = getattr(props, "uuid", None)
        info = dict(
            host=host,
            rank=rank,
            local_rank=local,
            device=props.name,
            total_bytes=props.total_memory,
            uuid=str(gpu_uuid) if gpu_uuid is not None else None,
        )
        ranks = [None] * world
        dist.all_gather_object(ranks, info)
        if any(sum(r["host"] == h for r in ranks) != 2 for h in nodes):
            raise RuntimeError("Ranks are split unevenly between hosts")
        if any(not r["uuid"] for r in ranks) or len({(r["host"], r["uuid"]) for r in ranks}) != world:
            raise RuntimeError("Four unique allocated devices could not be verified")
        timings = []
        for nbytes in (4096, 4 * 1024**2, 64 * 1024**2):
            vector = torch.full((nbytes // 4,), float(rank + 1), dtype=torch.float32, device=device)
            dist.all_reduce(vector)
            if vector[0].item() != sum(range(1, world + 1)):
                raise RuntimeError("NCCL result failed verification")
            torch.cuda.synchronize()
            dist.barrier()
            started = time.perf_counter()
            for _ in range(8):
                dist.all_reduce(vector)
            torch.cuda.synchronize()
            elapsed = torch.tensor([time.perf_counter() - started], dtype=torch.float64, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            seconds = elapsed.item() / 8
            timings.append(dict(bytes=nbytes, all_reduce_s=seconds, algorithm_bytes_s=nbytes / seconds))
        if rank == 0:
            atomic_json(
                args.output,
                dict(
                    job_id=os.environ["SLURM_JOB_ID"],
                    ranks=ranks,
                    torch=str(torch.__version__),
                    nccl=torch.cuda.nccl.version(),
                    cuda=torch.version.cuda,
                    timings=timings,
                    weights_loaded=False,
                ),
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
