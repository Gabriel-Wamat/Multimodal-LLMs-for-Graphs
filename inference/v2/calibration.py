"""Load the recorded inference implementation with its scientific identity intact."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from functools import lru_cache
from pathlib import Path


SEALS = {
    "worker.py": "11e915cfdf7d9ff0e7366e4c8dbe1b1d101fbbd51d22b205191889bac8785c55",
    "adapters.py": "9fc17fffd30da78c61f201940c51598ae7e5c9fa36697e124bd07a885153e454",
}


def scientific_source(name, root=None):
    if name not in SEALS:
        raise ValueError(f"Unknown inference source {name}")
    base = Path(root) / "v2" if root is not None else Path(__file__).resolve().parent
    frozen = base / "frozen"
    return (frozen if frozen.is_dir() else base) / name


@lru_cache(maxsize=2)
def _load(name):
    path = scientific_source(name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SEALS[name]:
        raise RuntimeError(f"The calibrated implementation changed: {path}")
    # The archived worker's ".adapters" now resolves to the guarded public v2.adapters.
    # Preserve __file__ so its recorded source hashes still identify the exact original code.
    spec = spec_from_file_location("v2._recorded_" + path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_gpu(args):
    if getattr(args, "cpu_offload_gib", 0) or getattr(args, "gpu_weight_gib", 0):
        raise ValueError("V2 model weights and inference must stay on Apuana GPUs; CPU offload is forbidden")
    from .dispatch import require_allocation
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("V2 inference requires PyTorch inside a running Apuana SLURM GPU allocation") from exc
    require_allocation(torch)
    from .offline import configure
    configure(Path(__file__).resolve().parent.parent, str(getattr(args,"model_id","")), getattr(args,"revision",None))


def worker_implementation():
    # Importing this pure Python module provides hashing/JSON helpers for offline reports.
    # All actual loads inside its execute() pass through v2.adapters.require_gpu.
    return _load("worker.py")


def processor_helpers():
    # The sealed module only defines functions/classes at import. Expose CPU-only preparation
    # helpers independently of the guarded model constructors.
    src = _load("adapters.py")
    return src.PROMPT, src.rgb_image


def adapter_implementation(args):
    require_gpu(args)
    return _load("adapters.py")
