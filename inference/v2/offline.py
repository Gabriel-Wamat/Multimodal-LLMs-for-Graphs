"""Restrict Python network I/O at the model entry point; Slurm and NCCL keep their native transports."""

from functools import lru_cache
import hashlib
import ipaddress
import json
import os
import socket
import sys

_compute_peers = set()


def allow_compute_peers(nodes):
    """Allow only the numeric peer addresses from an already verified Slurm allocation."""
    import re

    if any(not re.fullmatch(r"cluster-node\d+", n) for n in nodes):
        raise ValueError("Invalid allocation node")
    for node in nodes:
        _compute_peers.add(node)
        _compute_peers.update(addr[4][0] for addr in socket.getaddrinfo(node, None))


def reject_external(event, args):
    if event in ("http.client.connect", "urllib.Request"):
        if event == "urllib.Request" and not str(args[0]).lower().startswith(("http:", "https:", "ftp:")):
            return
        raise RuntimeError("Network downloads are forbidden inside V2 GPU workers")
    if event != "socket.connect" or not args or args[0].family not in (socket.AF_INET, socket.AF_INET6):
        return
    host = str(args[1][0]).split("%")[0]
    if host == "localhost" or host in _compute_peers:
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise RuntimeError("External Python socket connections are forbidden inside V2 GPU workers")


@lru_cache(maxsize=1)
def disable_downloads():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    sys.addaudithook(reject_external)


@lru_cache(maxsize=8)
def configure(root, model_id, revision):
    disable_downloads()
    cache = root / ".v2-cache"
    os.environ.update(
        HF_MODULES_CACHE=str(cache / "modules"),
        MPLCONFIGDIR=str(cache / "matplotlib"),
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
    )
    if model_id.lower() != "qwen/qwen-vl-chat":
        return
    font = json.loads((root / "profiles/legacy-font.json").read_text())
    local = cache / "legacy-hub" / "models--Qwen--Qwen-VL-Chat"
    resolved = (local / "refs/main").read_text().strip()
    filename = local / "snapshots" / resolved / "SimSun.ttf"
    if (
        (revision and revision != resolved)
        or font["revision"] != resolved
        or hashlib.sha256(filename.read_bytes()).hexdigest() != font["sha256"]
    ):
        raise RuntimeError("The legacy font must match the pinned CPU acquisition receipt")
    os.environ.update(HF_HUB_CACHE=str(cache / "legacy-hub"), HUGGINGFACE_HUB_CACHE=str(cache / "legacy-hub"))
