"""Measure cross-revision weight reuse in read-only Hugging Face hub directories."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import time

from .models import atomic_json,manifest_path,model_key,read,require_cpu_job,select_files,stamp,verify_object

REPOS=("llava-hf/llava-1.5-7b-hf","Qwen/Qwen2-VL-2B-Instruct")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        before=stamp(os.fstat(stream.fileno()))
        for b in iter(lambda:stream.read(8<<20),b""):h.update(b)
        if before!=stamp(os.fstat(stream.fileno())) or before!=stamp(path.stat()):
            raise ValueError("Source changed during read")
    return h.hexdigest()


def inside(path,base):
    return path==base or base in path.parents


def audit_one(root,repo,hubs,prior_hashes):
    pins=read(root/"manifests/registry.json")["models"]
    revision=next(row["revision"] for row in pins.values() if row["repo_id"]==repo and row["state"]=="pinned")
    dest=manifest_path(root,repo)
    record=read(dest) if dest.exists() else {}
    if record.get("revision")==revision and record.get("files"):
        objects=record["files"]
        # An existing record contains the exact pinned per-file HF checksums.
        metadata="existing_pinned_manifest"
    else:
        from huggingface_hub import HfApi
        info=HfApi().model_info(repo,revision=revision,files_metadata=True)
        if info.sha!=revision:raise ValueError("HF revision mismatch")
        objects=select_files(info.siblings)
        metadata="hf_model_info_at_pinned_commit"
    weights=[o for o in objects if o["name"].endswith((".safetensors",".bin"))]
    if not weights or any(not o.get("sha256") for o in weights):raise ValueError("Unverifiable weight metadata")
    matches=defaultdict(list)
    scanned={}
    exact_snapshots=[]
    for hub in hubs:
        base=(hub/("models--"+model_key(repo))).resolve()
        snaps=base/"snapshots"
        for rev in sorted(snaps.glob("*")):
            if not rev.is_dir():continue
            sources=[]
            for path in sorted(rev.rglob("*")):
                if not path.name.endswith((".safetensors",".bin")):continue
                try:
                    real=path.resolve(strict=True)
                    if not inside(real,base) or not stat.S_ISREG(real.stat().st_mode):continue
                    file_stat=stamp(real.stat())
                    key=(str(real),tuple(file_stat))
                    if key not in prior_hashes:prior_hashes[key]=digest(real)
                    sha=prior_hashes[key]
                    entry=dict(snapshot_revision=rev.name,snapshot_file=str(path),blob=str(real),
                               bytes=file_stat[0],sha256=sha)
                    matches[(sha,file_stat[0])].append(entry)
                    sources.append(entry)
                except (OSError,ValueError) as e:sources.append(dict(snapshot_file=str(path),error=str(e)))
            scanned[str(rev)]=sources
            if rev.name==revision:
                defects=[]
                for obj in objects:
                    try:
                        link=rev/obj["name"];real=link.resolve(strict=True)
                        if not inside(real,base):raise ValueError("Source outside read-only cache repository")
                        shape=stamp(real.stat())
                        if shape[0]!=obj["size"]:raise ValueError("Size differs")
                        key=(str(real),tuple(shape))
                        if obj.get("sha256") and key in prior_hashes:
                            if prior_hashes[key]!=obj["sha256"]:raise ValueError("SHA-256 differs")
                        else:
                            verify_object(real,obj,shape)
                    except (OSError,ValueError) as e:defects.append(dict(file=obj["name"],error=str(e)))
                exact_snapshots.append(dict(path=str(rev),eligible_for_existing_readonly_reuse=not defects,
                    expected_files=len(objects),expected_bytes=sum(o["size"] for o in objects),defects=defects))
    rows=[]
    for o in weights:
        candidates=matches[(o["sha256"],o["size"])]
        rows.append(dict(file=o["name"],bytes=o["size"],sha256=o["sha256"],matched=bool(candidates),
                         matched_another_revision=any(c["snapshot_revision"]!=revision for c in candidates),sources=candidates))
    total=sum(o["size"] for o in weights)
    reusable=sum(row["bytes"] for row in rows if row["matched"])
    return dict(repo_id=repo,revision=revision,target_metadata=metadata,
                isolated_snapshot_state=record.get("state"),weight_bytes=total,matching_weight_bytes=reusable,
                matched_weight_files=sum(r["matched"] for r in rows),weight_files=len(rows),
                files=rows,inspected_snapshots=scanned,exact_snapshots=exact_snapshots,
                cross_revision_weight_bytes=sum(r["bytes"] for r in rows if r["matched_another_revision"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    a=p.parse_args()
    require_cpu_job()
    root=a.root.resolve()
    hubs=[Path(s).expanduser() for s in os.environ["V2_REUSE_HF_HUBS"].split(os.pathsep) if s]
    start=time.monotonic()
    hashes={}
    result=[audit_one(root,repo,hubs,hashes) for repo in REPOS]
    out=dict(job=os.environ["SLURM_JOB_ID"],node=socket.gethostname(),sources_readonly=True,
             seconds=time.monotonic()-start,source_bytes_hashed=sum(k[1][0] for k in hashes),repos=result,
             interpretation="Matching SHA-256 is a verified redundant payload. No network-transfer gain is claimed for checkpoints already downloaded.")
    atomic_json(root/"reports/blob-reuse-audit.json",out)
    for row in result:print(row["repo_id"],row["matched_weight_files"],row["matching_weight_bytes"],row["weight_bytes"],row["exact_snapshots"])


if __name__=="__main__":main()
