"""Archive the exact deployed Python/SLURM sources and link them to frozen experimental inputs."""
import argparse
import hashlib
import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

from .data import file_hash
from .models import atomic_json, lock, read


def capture(root):
    root = root.resolve()
    files = sorted(p for folder in ("v2", "scripts", "tests") for p in (root/folder).rglob("*")
                   if p.is_file() and p.suffix in (".py", ".sh", ".sbatch"))
    source = {p.relative_to(root).as_posix():file_hash(p) for p in files}
    if "v2/frozen/worker.py" not in source or "v2/storage.py" not in source:
        raise ValueError("Incomplete V2 code tree")
    inputs = {name:file_hash(root/name) for name in ("data/manifest.json","manifests/registry.json")}
    for name in ("manifests/fleet/settings.json", "manifests/fleet/overrides.json",
                 "manifests/fleet/neutral-offers.json", "manifests/fleet/gres-index-health.json",
                 "profiles/shard-costs.json"):
        if (root/name).is_file():
            inputs[name] = file_hash(root/name)
    health = root/"manifests/fleet/gres-index-health.json"
    if health.is_file():
        for node, config in read(health)["nodes"].items():
            evidence = [config["inventory"], *(fault["evidence"] for fault in config["faults"].values())]
            for name in evidence:
                path = (root/name).resolve()
                allowed = (root/"reports/inventario", root/"manifests/hardware/nodes"/node/"cuda-access-events")
                if path.parent not in allowed or not path.is_relative_to(root):
                    raise ValueError("Unknown GPU inventory evidence path")
                inputs[path.relative_to(root).as_posix()] = file_hash(path)
    for item in sorted((root/"profiles").glob("*")):
        if item.suffix==".txt" or item.name.startswith("overlay-") and item.suffix==".json":
            inputs[item.relative_to(root).as_posix()] = file_hash(item)
    binding = {"sources":source, "input_manifests":inputs}
    key = hashlib.sha256(json.dumps(binding,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    folder = root/"reports/reproducao"/key
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"source.tar.gz"
    with lock(root/"manifests/locks/release.lock"):
        if not (folder/"manifest.json").exists():
            with tempfile.NamedTemporaryFile(dir=folder,delete=False) as temp:
                with tarfile.open(fileobj=temp,mode="w:gz") as tar:
                    for name, expected in {**source,**inputs}.items():
                        content = (root/name).read_bytes()
                        if hashlib.sha256(content).hexdigest()!=expected:
                            raise ValueError("Release files changed during capture: "+name)
                        info=tarfile.TarInfo(name)
                        info.size=len(content)
                        info.mode=(root/name).stat().st_mode & 0o777
                        tar.addfile(info,io.BytesIO(content))
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name,path)
            atomic_json(folder/"manifest.json",{**binding,"release":key,"archive_sha256":file_hash(path)})
        proof=read(folder/"manifest.json")
        if proof["release"]!=key or file_hash(path)!=proof["archive_sha256"]:
            raise ValueError("Release archive checksum mismatch")
        atomic_json(root/"profiles/release-current.json",{"release":key,"manifest":str((folder/"manifest.json").relative_to(root))})
    return key


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    print(capture(parser.parse_args().root))
