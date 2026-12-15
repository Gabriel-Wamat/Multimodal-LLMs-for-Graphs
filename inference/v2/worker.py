"""Run the calibrated V2 inference worker in an Apuana SLURM GPU allocation."""
import argparse
import os
import time
import socket
import sys
import traceback
from pathlib import Path

from .calibration import require_gpu, worker_implementation


digest = worker_implementation().digest
file_sha = worker_implementation().file_sha


def execute(args):
    require_gpu(args)
    from .models import lock
    from . import mailbox
    out=Path(args.out)
    guard=out/".writer-interhost.lock"
    with lock(guard, blocking=False):
        # Reopen the stable inode after acquiring the server lease. A committed previous
        # writer's marker must become visible before the frozen worker can inspect its paths.
        prior=mailbox.state(guard,local_guard=False).get("completion")
        complete=out/"complete.json"
        if prior:
            if prior["host"]!=socket.gethostname():
                until=time.monotonic()+65
                while not complete.is_file() and time.monotonic()<until:
                    time.sleep(.2)
            if complete.is_file() and file_sha(complete)!=prior["sha256"]:
                raise RuntimeError("Previous worker completion marker changed")
        # O_CREAT without truncation asks the server for the actual journal, even when
        # another NFS client created it during this client's negative lookup cache interval.
        with (out/"predictions.jsonl").open("ab"):
            pass
        result=worker_implementation().execute(args)
        if complete.is_file():
            mailbox.put(guard,"completion",{"sha256":file_sha(complete),"host":socket.gethostname()},local_guard=False)
        return result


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
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--barrier-dir", type=Path, help="Fresh shared directory for same-host concurrent benchmarks")
    parser.add_argument("--barrier-rank", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.cpu_offload_gib = args.gpu_weight_gib = 0
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    try:
        execute(args)
    except Exception as exc:
        torch = sys.modules.get("torch")
        # Recent PyTorch aliases cuda.OutOfMemoryError to the generic allocator error.
        # Only a typed CUDA allocation failure can trigger a switch of GPU profile.
        if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError) and "cuda" in str(exc).lower():
            traceback.print_exc()
            raise SystemExit(86) from exc
        raise


if __name__ == "__main__":
    main()
