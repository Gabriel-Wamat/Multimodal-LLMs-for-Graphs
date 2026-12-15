"""Pin, acquire, lease and release the exact Hugging Face snapshot for one checkpoint."""
import argparse
import contextlib
from .nfs_lock import lock, replace_empty
from functools import lru_cache
import hashlib
import json
import os
import re
import shutil
import socket
import stat
import tempfile
import time
import warnings
from pathlib import Path, PurePosixPath


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def model_key(repo_id):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
        raise ValueError("Invalid repository identifier")
    return repo_id.replace("/", "--")


def manifest_path(root, repo_id):
    return root / "manifests" / "models" / (model_key(repo_id) + ".json")


def lock_path(root, repo_id):
    return root / "manifests" / "locks" / (model_key(repo_id) + ".lock")


def read(path):
    return json.loads(path.read_text())


def safe_file(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"Unsafe model filename {name}")
    return p


def select_files(files):
    # Prefer the native single set of Transformer weights. Some repositories also ship
    # alternative formats and training checkpoints that do not participate in inference.
    skip = {"onnx","openvino","original","gguf",".git","mlx","flax","tf"}
    files = [f for f in files if not (set(safe_file(f.rfilename).parts[:-1]) & skip)]
    st = any(f.rfilename.endswith(".safetensors") for f in files)
    result = []
    for f in files:
        name = f.rfilename
        if name.endswith((".msgpack",".onnx",".h5",".gguf",".tflite",".ot",".ckpt")):
            continue
        if st and name.endswith((".bin",".bin.index.json")):
            continue
        if name.endswith((".safetensors",".bin",".json",".py",".txt",".model",".tiktoken",".jinja",".jinja2",".bpe",".vocab",".spm",".j2",".ttf")):
            lfs = getattr(f, "lfs", None)
            sha256 = getattr(lfs,"sha256",None) if lfs else None
            blob = getattr(f, "blob_id",None)
            if f.size is None or (not sha256 and not blob):
                raise RuntimeError(f"No verifiable metadata for {name}")
            result.append({"name":name, "size":f.size, "sha256":sha256, "git_blob":blob})
    if not any(x["name"].endswith((".safetensors",".bin")) for x in result):
        raise RuntimeError("No model weights found")
    return result


def stamp(info):
    # Inode/ctime also catch replacement or changes followed by restoration of the old mtime.
    # st_dev is mount-local and can change between nodes for the same NFS export.
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]


def snapshot_stats(path, objects):
    result = {}
    for obj in objects:
        name = obj["name"]
        info = (path / safe_file(name)).stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != obj["size"]:
            raise ValueError(f"Missing regular file or size mismatch: {name}")
        result[name] = stamp(info)
    return result


def verify_object(path, obj, expected_stamp):
    expected_digest = obj.get("sha256") or obj["git_blob"]
    h = hashlib.sha256() if obj.get("sha256") else hashlib.sha1(f"blob {obj['size']}\0".encode())
    with path.open("rb") as stream:
        if stamp(os.fstat(stream.fileno())) != expected_stamp:
            raise ValueError(f"File changed before verification: {obj['name']}")
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
        if stamp(os.fstat(stream.fileno())) != expected_stamp or stamp(path.stat()) != expected_stamp:
            raise ValueError(f"File changed during verification: {obj['name']}")
    if h.hexdigest() != expected_digest:
        raise ValueError(f"Hash mismatch: {obj['name']}")


def verify(path, objects):
    """Fully check an explicit snapshot and return its size, without keeping a proof."""
    stats = snapshot_stats(path, objects)
    for obj in objects:
        verify_object(path / safe_file(obj["name"]), obj, stats[obj["name"]])
    if snapshot_stats(path, objects) != stats:
        raise ValueError("Snapshot changed during verification")
    return sum(item[0] for item in stats.values())


def verify_snapshot(root, record, path, verified_stats=None):
    """Rehash only changed files. Mutable bookkeeping is confined to the V2 root."""
    objects = record["files"]
    key = model_key(record["repo_id"])
    proof = root / "manifests" / "verification" / (key + ".json")
    binding = {"revision": record["revision"], "snapshot": str(path.resolve(strict=True)),
               "objects_sha256": hashlib.sha256(json.dumps(objects, sort_keys=True).encode()).hexdigest()}

    def previous():
        if proof.is_file():
            saved = read(proof)
            if saved.get("binding") == binding:
                return saved.get("stats", {})
        return {}

    stats = snapshot_stats(path, objects)
    if previous() == stats:
        return
    # Independent of the shared model lease: no read-to-write upgrade and no interruption
    # to existing users. Concurrent new readers share the first successful revalidation.
    with lock(root / "manifests" / "locks" / (key + ".verify.lock")):
        old = previous()
        stats = snapshot_stats(path, objects)
        if old == stats:
            return
        for obj in objects:
            name = obj["name"]
            if old.get(name) != stats[name] and (verified_stats or {}).get(name)!=stats[name]:
                verify_object(path / safe_file(name), obj, stats[name])
        if snapshot_stats(path, objects) != stats:
            raise ValueError(f"Snapshot changed while verifying {record['repo_id']}")
        atomic_json(proof, {"binding": binding, "stats": stats})


def reuse_candidates(repo_id, revision):
    key = "models--" + model_key(repo_id)
    for location in os.environ.get("V2_REUSE_HF_HUBS", "").split(os.pathsep):
        if location:
            path = Path(location).expanduser() / key / "snapshots" / revision
            if path.is_dir():
                yield path


def ready(root, record, revision):
    if record and revision and record["revision"] != revision:
        raise ValueError("Pinned revision differs; create a new campaign")
    if record.get("state") != "ready":
        return False
    path = root / record["snapshot"]
    if not path.is_dir():
        return False
    verify_snapshot(root, record, path)
    return True


def registry_revision(root, repo_id, revision=None):
    registry=root/"manifests/registry.json"
    if not registry.exists():
        return revision
    matches=[row for row in read(registry)["models"].values() if row["repo_id"]==repo_id]
    if len(matches)!=1 or matches[0].get("state")!="pinned":
        reason=matches[0].get("reason") if matches else "missing"
        raise ValueError(f"Checkpoint {repo_id} is not pinned by the campaign registry: {reason}")
    pin=matches[0]["revision"]
    if not re.fullmatch("[0-9a-f]{40}",pin) or (revision is not None and revision!=pin):
        raise ValueError("Requested revision differs from the campaign registry")
    return pin


def require_cpu_job():
    """Permit external model I/O only on an Apuana compute node assigned zero GPU resources."""
    host = socket.gethostname().split(".")[0]
    job = os.environ.get("SLURM_JOB_ID", "")
    if not re.fullmatch(r"cluster-node[0-9]+", host) or not job.isdecimal():
        raise RuntimeError("Checkpoint/network acquisition requires an Apuana SLURM CPU-only job")
    # A literal "0" in a device-ID list is a GPU. In a *count* variable it means no GPUs.
    ids = ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
    empty = {"", "-1", "none", "void", "(null)", "nodevfiles"}
    if any(os.environ.get(k, "").lower() not in empty for k in ids):
        raise RuntimeError("Checkpoint/network acquisition refused in a GPU allocation")
    counts = [os.environ[k] for k in ("SLURM_GPUS", "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE",
                                       "SLURM_GPUS_PER_TASK") if k in os.environ]
    if any(v.lower() not in empty and v != "0" for v in counts):
        raise RuntimeError("Checkpoint/network acquisition refused in a GPU allocation")
    explicit_zero = "0" in counts
    _confirm_cpu_job(job, host, explicit_zero)


@lru_cache(maxsize=8)
def _confirm_cpu_job(job, host, explicit_zero):
    # Step and job allocations are immutable for this process. Metadata probing can make
    # dozens of requests for a registry, so reuse the controller's successful response.
    from .dispatch import allocation_record, query
    info = allocation_record(job)
    if info.get("JobState") != "RUNNING":
        raise RuntimeError("No running Apuana job for checkpoint/network acquisition")
    nodes = info.get("NodeList", "")
    if not nodes or (nodes != host and host not in query("scontrol", "show", "hostnames", nodes).splitlines()):
        raise RuntimeError("Apuana CPU job does not include this host")
    for name in ("AllocTRES", "TRES", "ReqTRES", "TresPerNode", "TresPerTask", "TresPerJob", "Gres"):
        value = info.get(name, "").lower()
        for resource in value.split(","):
            if re.match(r"(?:gres/)?gpu(?:[:=/]|$)", resource):
                count = re.search(r"(?:=|:)([0-9]+)(?:\(.*\))?$", resource)
                if count is None or int(count.group(1)) > 0:
                    raise RuntimeError(f"Checkpoint/network acquisition refused: {name}={value}")
    # If Slurm omitted allocated TRES, an explicit zero count may attest CPU-only execution.
    if not any("cpu=" in info.get(k, "").lower() for k in ("AllocTRES", "TRES")) and not explicit_zero:
        raise RuntimeError("Cannot confirm that the Apuana job was assigned zero GPUs")


def fetch(root, repo_id, revision=None, reuse=None, reserve_gib=2, quota_free_gib=None):
    revision=registry_revision(root,repo_id,revision)
    key = model_key(repo_id)
    mp = manifest_path(root,repo_id)
    cache = root / ".v2-cache" / "models"
    cache.mkdir(parents=True, exist_ok=True)
    # A ready model can be checked even while inference workers hold long shared leases.
    with lock(lock_path(root, repo_id), shared=True):
        record = read(mp) if mp.exists() else {}
        if ready(root, record, revision):
            return record
    with lock(lock_path(root,repo_id)), lock(root/"manifests/locks/download-budget.lock"):
        record = read(mp) if mp.exists() else {}
        if ready(root, record, revision):
            return record
        acquisition_started = time.time()
        start = time.monotonic()
        metadata_s = None
        transfer_s = 0.0
        verify_s = 0.0
        local_complete_file_bytes = None

        reuse_metrics=None
        def timed_verify(target,verified_stats=None):
            nonlocal verify_s
            before = time.monotonic()
            try:
                verify_snapshot(root, record, target,verified_stats)
            finally:
                verify_s += time.monotonic() - before

        if not record:
            require_cpu_job()
            from huggingface_hub import HfApi
            before = time.monotonic()
            info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
            metadata_s = time.monotonic() - before
            if not re.fullmatch("[0-9a-f]{40}",info.sha) or (revision and info.sha != revision):
                raise ValueError("A full commit SHA is required")
            files = select_files(info.siblings)
            record = {"repo_id":repo_id,"revision":info.sha,"files":files,"bytes":sum(f["size"] for f in files),"state":"pinned"}
            atomic_json(mp,record)
        dest = cache / key / record["revision"]
        borrowed = None
        if reuse is not None:
            borrowed = Path(reuse).resolve(strict=True)
            timed_verify(borrowed)
            origin = "explicit_readonly_snapshot"
        else:
            for candidate in reuse_candidates(repo_id, record["revision"]):
                try:
                    timed_verify(candidate)
                except (OSError, ValueError) as exc:
                    warnings.warn(f"Skipping incomplete or invalid shared snapshot {candidate}: {exc}")
                    continue
                borrowed = candidate.resolve(strict=True)
                origin = "shared_hf_hub_snapshot"
                break
        if borrowed is not None:
            snapshot = str(borrowed)
        else:
            from . import reuse as blob_reuse
            blob_reuse.check_owned(root,record,dest)
            dest.mkdir(parents=True,exist_ok=True)
            blob_reuse.clean_partial(dest)
            existing = sum((dest/o["name"]).stat().st_size for o in record["files"] if (dest/o["name"]).is_file() and (dest/o["name"]).stat().st_size==o["size"])
            local_complete_file_bytes = existing
            budget = shutil.disk_usage(cache).free
            if quota_free_gib is not None:
                budget=min(budget, int(quota_free_gib * 2**30))
            need = record["bytes"]-existing + int(reserve_gib * 2**30)
            if need > budget:
                raise RuntimeError(f"Storage budget requires {need} bytes; {budget} available")
            # Keep the HF metadata cache and downloaded files inside this dedicated snapshot.
            adopted=False
            if existing==record["bytes"]:
                try:
                    timed_verify(dest)
                    origin = "existing_owned_snapshot"
                    adopted=True
                except (OSError,ValueError):
                    pass
            if not adopted:
                require_cpu_job()
                from huggingface_hub import snapshot_download
                trusted,reuse_metrics=blob_reuse.stage(root,record,dest)
                pending=[o for o in record["files"] if o["name"] not in trusted]
                reuse_metrics["hub_requested_payload_bytes"]=sum(o["size"] for o in pending)
                before = time.monotonic()
                if pending:
                    snapshot_download(repo_id=repo_id,revision=record["revision"],local_dir=str(dest),
                                      allow_patterns=[o["name"] for o in pending],max_workers=4)
                transfer_s = time.monotonic() - before if pending else 0.0
                origin = "verified_blobs_plus_hf" if reuse_metrics["verified_shared_payload_bytes"] else "hf_snapshot_download"
                timed_verify(dest,trusted)
            snapshot = str(dest.relative_to(root))
        record.update(
            snapshot=snapshot, owned=borrowed is None, state="ready", origin=origin,
            metadata_s=metadata_s, transfer_s=transfer_s, verify_s=verify_s, blob_reuse=reuse_metrics,
            fetch_verify_seconds=time.monotonic() - start,
            acquisition_started_unix_s=acquisition_started, acquisition_finished_unix_s=time.time(),
            acquisition_job=os.environ.get("SLURM_JOB_ID"),
            metadata_source="model_info" if metadata_s is not None else "existing_pinned_manifest",
            local_matching_size_bytes_before_fetch=local_complete_file_bytes,
            network_bytes=None,
            measurement_scope="Current acquisition after lock admission. transfer_s times the snapshot_download "
                              "call including hub cache checks, resumes, disk writes and any actual download; "
                              "zero means the call was skipped. Payload or local bytes do not measure wire bytes.",
        )
        atomic_json(mp,record)
        return record


@contextlib.contextmanager
def lease(root, repo_id):
    with lock(lock_path(root,repo_id),shared=True):
        record=read(manifest_path(root,repo_id))
        if not ready(root, record, None):
            raise RuntimeError("Snapshot is not ready")
        yield record


def claim(root, repo_id, campaign):
    with lock(lock_path(root,repo_id)):
        path=root/"manifests"/"consumers"/model_key(repo_id)/(campaign+".json")
        atomic_json(path,{"campaign":campaign,"repo_id":repo_id})


def cleanup(root, repo_id, complete, slug):
    with lock(lock_path(root,repo_id),blocking=False):
        mp=manifest_path(root,repo_id)
        model=read(mp)
        from .storage import check_marker
        if complete.relative_to(root/"runs").parts[1:] != (slug,"validated","complete.json"):
            raise ValueError("Expected final result for the current campaign")
        proof=check_marker(complete.parent,slug)
        # Require read-back hashes plus a completed filesystem flush before releasing weights.
        for name in [*proof["files"],"complete.json"]:
            with (complete.parent/name).open("rb") as stream:
                os.fsync(stream.fileno())
        fd=os.open(complete.parent,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        if proof.get("dataset_sha256")!=read(root/"data/manifest.json")["dataset_sha256"]:
            raise ValueError("Completion marker has a different dataset")
        if (proof.get("state")!="complete" or proof.get("model")!=slug or proof.get("repo_id")!=repo_id or
                model["revision"]!=proof.get("revision") or not proof.get("protocol_digest") or proof.get("n")!=58607):
            raise ValueError("No validated V2 completion marker for this model")
        claims=root/"manifests"/"consumers"/model_key(repo_id)
        (claims/(complete.relative_to(root/"runs").parts[0]+".json")).unlink(missing_ok=True)
        claims.parent.mkdir(parents=True, exist_ok=True)
        if not replace_empty(claims):  # Server-side emptiness test despite negative lookup caches.
            return model
        if model["state"]=="released":
            return model
        if model["state"] not in ("ready","releasing"):
            raise ValueError("Only ready snapshots can be released")
        if model["owned"]:
            expected=root/".v2-cache"/"models"/model_key(repo_id)/model["revision"]
            path=root/model["snapshot"]
            if path != expected or path.resolve()!=expected or not re.fullmatch("[0-9a-f]{40}", model["revision"]):
                raise ValueError("Refusing removal outside the owned snapshot")
            model["state"]="releasing"
            atomic_json(mp,model)
            if path.exists():
                shutil.rmtree(path)
        model.update(state="released",validated_result=str(complete.relative_to(root)))
        atomic_json(mp,model)
        return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fetch","show"])
    p.add_argument("--repo-id",required=True)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--revision")
    p.add_argument("--reuse")
    p.add_argument("--reserve-gib",type=float,default=2)
    p.add_argument("--quota-free-gib",type=float)
    a=p.parse_args()
    root=a.root.resolve()
    if a.reserve_gib<0 or (a.quota_free_gib is not None and a.quota_free_gib<0):
        p.error("Storage budgets must be non-negative")
    m=fetch(root,a.repo_id,a.revision,a.reuse,a.reserve_gib,a.quota_free_gib) if a.action=="fetch" else read(manifest_path(root,a.repo_id))
    print(json.dumps({k:v for k,v in m.items() if k!="files"},indent=2))

if __name__=="__main__":
    main()
