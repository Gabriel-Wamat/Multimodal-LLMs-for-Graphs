"""Build reusable shard-size measurements in a CPU array and verify its coverage."""
import argparse
import os
from pathlib import Path
from .data import file_hash, read_jsonl
from .models import atomic_json, read, require_cpu_job


def measure(root, lane, lanes):
    data=root/"data"
    manifest=read(data/"manifest.json")
    image_index=data/"images.json"
    if not 0<=lane<lanes:
        raise ValueError("Expected a contiguous CPU array starting at zero")
    if file_hash(image_index)!=manifest["files"]["images.json"]:
        raise ValueError("Image manifest changed")
    images=read(image_index)
    for i in range(lane, manifest["shards"], lanes):
        key=f"shards/{i:05d}.jsonl"
        if file_hash(data/key)!=manifest["files"][key]:
            raise ValueError("Shard changed: "+key)
        ids=set()
        charts=set()
        pairs=set()
        size=0
        for r in read_jsonl(data/key):
            if r["id"] in ids:
                raise ValueError("Duplicate question "+r["id"])
            ids.add(r["id"])
            chart=r["grafico"]
            if chart not in charts:
                path=data/"images"/(chart+".png")
                if file_hash(path)!=images[chart]["sha256"] or images[chart]["sha256"]!=r["image_sha256"]:
                    raise ValueError("Image changed: "+chart)
                size+=path.stat().st_size
                charts.add(chart)
            pairs.add(r["par"])
        atomic_json(root/"manifests/dataset-shards"/os.environ["SLURM_ARRAY_JOB_ID"]/f"{i:05d}.json",dict(
            index=i, sha256=manifest["files"][key], questions=len(ids), pairs=sorted(pairs), charts=len(charts),
            png_bytes=size,job=os.environ["SLURM_JOB_ID"],array=os.environ["SLURM_ARRAY_JOB_ID"],lane=lane))


def combine(root, array):
    if not array or not array.isdigit():
        raise ValueError("Expected the numeric Slurm array ID")
    data=root/"data"
    manifest=read(data/"manifest.json")
    pairs=set()
    parts=[]
    for i in range(manifest["shards"]):
        record=read(root/"manifests/dataset-shards"/array/f"{i:05d}.json")
        if (record["index"]!=i or record["array"]!=array or record["sha256"]!=manifest["files"][f"shards/{i:05d}.jsonl"]
                or pairs.intersection(record["pairs"])):
            raise ValueError("Shard proof does not match the CPU array or data: "+str(i))
        pairs.update(record["pairs"])
        parts.append({k:v for k,v in record.items() if k!="pairs"})
    if (sum(p["questions"] for p in parts),sum(p["charts"] for p in parts),len(pairs))!=(manifest["questions"],manifest["graphs"],manifest["pairs"]):
        raise ValueError("Array did not cover the complete corpus")
    atomic_json(root/"profiles/shard-costs.json", dict(manifest_sha256=file_hash(data/"manifest.json"),
                array=array,dependency_job=os.environ["SLURM_JOB_ID"],shards=parts))
    return len(parts)


def question_count(root, indices):
    index=root/"profiles/shard-costs.json"
    if index.exists():
        costs=read(index)
        if costs["manifest_sha256"]!=file_hash(root/"data/manifest.json"):
            raise ValueError("Cached shard sizes belong to a different corpus")
        mapping={p["index"]:p["questions"] for p in costs["shards"]}
        return sum(mapping[i] for i in indices)
    count=0
    for i in indices:
        with (root/"data/shards"/f"{i:05d}.jsonl").open("rb") as stream:
            count+=sum(1 for line in stream if line.strip())
    return count


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("measure","combine"))
    p.add_argument("--array")
    a=p.parse_args()
    require_cpu_job()
    if a.action=="measure":
        measure(Path.cwd(),int(os.environ["SLURM_ARRAY_TASK_ID"]),int(os.environ["SLURM_ARRAY_TASK_COUNT"]))
    else:
        print(combine(Path.cwd(),a.array),"shards verified")
