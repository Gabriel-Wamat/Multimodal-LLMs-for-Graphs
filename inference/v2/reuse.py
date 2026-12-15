"""Stage audited HF blobs as independently owned files, under the fixed model lock."""
import hashlib
import os
from pathlib import Path
import stat
import time

from .models import atomic_json,model_key,read,safe_file,stamp,verify_object


def sources(root,record):
    audit=root/"reports/blob-reuse-audit.json"
    if not audit.is_file():return {}
    repo=record["repo_id"]
    report=next((r for r in read(audit)["repos"] if r["repo_id"]==repo and r["revision"]==record["revision"]),None)
    if not report or not report.get("matching_weight_bytes"):return {}
    roots=[(Path(h).expanduser()/("models--"+model_key(repo))).resolve()
           for h in os.environ.get("V2_REUSE_HF_HUBS","").split(os.pathsep) if h]
    matched={r["file"]:r for r in report["files"] if r["matched"]}
    result={}
    for obj in record["files"]:
        name=obj["name"];rel=safe_file(name)
        row=matched.get(name,{})
        options=[Path(s["blob"]) for s in row.get("sources",[]) if s.get("sha256")==obj.get("sha256") and s.get("bytes")==obj["size"]]
        for existing in report.get("exact_snapshots",[]):
            options.append(Path(existing["path"])/rel)
        valid=[]
        for p in options:
            try:real=p.resolve(strict=True)
            except (OSError,RuntimeError):continue
            if any(base in real.parents for base in roots) and real not in valid:valid.append(real)
        if valid:result[name]=valid
    return result


def partial_path(dest):
    return dest/".v2-verified-copy.partial"


def check_owned(root,record,dest):
    expected=root.resolve()/".v2-cache/models"/model_key(record["repo_id"])/record["revision"]
    if dest.resolve()!=expected:raise ValueError("Private model directory is a symlink or outside V2")
    for obj in record["files"]:
        target=dest/safe_file(obj["name"])
        resolved_parent=target.parent.resolve()
        if target.is_symlink() or not (resolved_parent==expected or expected in resolved_parent.parents):
            raise ValueError("External symlink in an owned V2 snapshot")


def clean_partial(dest):
    partial=partial_path(dest)
    if partial.exists() or partial.is_symlink():
        if not stat.S_ISREG(partial.lstat().st_mode):
            raise ValueError("Invalid private copy checkpoint")
        partial.unlink()


def copy_verified(src,target,obj,partial):
    expected=obj.get("sha256") or obj["git_blob"]
    digest=hashlib.sha256() if obj.get("sha256") else hashlib.sha1(f"blob {obj['size']}\0".encode())
    with src.open("rb") as inp:
        before=stamp(os.fstat(inp.fileno()))
        if before[0]!=obj["size"]:raise ValueError("Source size changed")
        with partial.open("xb") as out:
            for block in iter(lambda:inp.read(8<<20),b""):
                digest.update(block)
                if out.write(block)!=len(block):raise OSError("Short private file write")
            if digest.hexdigest()!=expected or stamp(os.fstat(inp.fileno()))!=before or stamp(src.stat())!=before:
                raise ValueError("Source digest or file identity changed")
            out.flush();os.fsync(out.fileno())
    verify_object(partial,obj,stamp(partial.stat()))
    os.replace(partial,target)
    fd=os.open(target.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def stage(root,record,dest):
    candidates=sources(root,record)
    receipt=root/"manifests/blob-reuse"/model_key(record["repo_id"])/(record["revision"]+".json")
    old=read(receipt).get("files",{}) if receipt.is_file() else {}
    verified={}
    copied=0
    stats={}
    errors=[]
    started=time.monotonic()
    for obj in record["files"]:
        name=obj["name"]
        if name not in candidates and name not in old:continue
        target=dest/safe_file(name)
        if target.parent.resolve()!=dest.resolve() and dest.resolve() not in target.parent.resolve().parents:
            raise ValueError("Private destination escaped V2 snapshot")
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_symlink():raise ValueError("External symlink in an owned V2 snapshot")
        identity=obj.get("sha256") or obj["git_blob"]
        previous=old.get(name,{})
        if target.is_file():
            try:
                current=stamp(target.stat())
                if current[0]!=obj["size"]:raise ValueError("Private file incomplete")
                if previous.get("digest")!=identity or previous.get("stamp")!=current:
                    verify_object(target,obj,current)
                verified[name]=dict(source=previous.get("source","verified_existing_owned_file"),digest=identity,stamp=current)
                stats[name]=current
                continue
            except (OSError,ValueError):pass
        for src in candidates.get(name,[]):
            try:
                copy_verified(src,target,obj,partial_path(dest))
            except (OSError,ValueError) as exc:
                errors.append(dict(file=name,source=str(src),error=str(exc)))
                continue
            finally:
                clean_partial(dest)
            copied+=obj["size"]
            stats[name]=stamp(target.stat())
            verified[name]=dict(source=str(src),digest=identity,stamp=stats[name])
            # Retain successful earlier copies across a killed CPU job or a failed HF call.
            atomic_json(receipt,dict(files={**old,**verified},revision=record["revision"],repo_id=record["repo_id"]))
            break
    external={name for name,val in verified.items() if val["source"]!="verified_existing_owned_file"}
    total=sum(o["size"] for o in record["files"] if o["name"] in external)
    weight=sum(o["size"] for o in record["files"] if o["name"] in external and o["name"].endswith((".safetensors",".bin")))
    return stats,dict(seconds=time.monotonic()-started,bytes_copied_this_attempt=copied,
                      verified_source_read_payload_bytes_this_attempt=copied,private_write_payload_bytes_this_attempt=copied,
                      verified_private_readback_payload_bytes_this_attempt=copied,physical_nfs_traffic_bytes=None,
                      verified_shared_payload_bytes=total,verified_shared_weight_bytes=weight,
                      source_errors=errors,files_skipped_in_hf_request=sorted(verified))
