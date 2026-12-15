"""Persist Slurm job timings before the controller expires its records."""
import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .models import atomic_json, lock


def elapsed_seconds(value):
    if not value or value in {"Unknown", "N/A", "UNLIMITED"}:
        return None
    days, sep, clock = value.partition("-")
    if not sep:
        clock, days = days, "0"
    fields = clock.split(":")
    if len(fields) == 2:
        fields.insert(0, "0")
    if len(fields) != 3 or not all(x.isdigit() for x in [days, *fields]):
        return None
    hours, minutes, seconds = map(int, fields)
    return int(days) * 86400 + hours * 3600 + minutes * 60 + seconds


def gpu_count(tres):
    for item in (tres or "").split(","):
        name, _, value = item.partition("=")
        if name == "gres/gpu" and value.isdigit():
            return int(value)
    return None


def collect(root):
    output = root / "reports" / "slurm-jobs.json"
    with lock(root / "manifests" / "locks" / "accounting.lock"):
        previous = json.loads(output.read_text()) if output.exists() else {"jobs": {}}
        placeholders = previous.setdefault("array_placeholders", {})
        for key, row in list(previous["jobs"].items()):
            index = row.get("ArrayTaskId")
            if index and not index.isdigit():
                placeholders[key] = previous["jobs"].pop(key)
        now = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(["scontrol", "-o", "show", "jobs"], capture_output=True, text=True, check=True)
        # WorkDir can follow a multiline Command in scontrol's one-line format.
        for line in re.split(r"(?m)(?=^JobId=\d+\s)", result.stdout):
            props = dict(re.findall(r"(?:^|\s)(\w+)=([^\s]*)", line))
            if not props.get("JobName", "").startswith("v2-") or props.get("WorkDir") != str(root):
                continue
            index = props.get("ArrayTaskId")
            key = props["JobId"] if not index else f"{props['ArrayJobId']}_{index}"
            if index and not index.isdigit():
                placeholders[key] = {k:props.get(k) for k in ("JobId","ArrayJobId","ArrayTaskId","JobState","JobName")}
                placeholders[key]["observed_utc"] = now
                continue
            duration = elapsed_seconds(props.get("RunTime"))
            resources = props.get("AllocTRES") or props.get("TRES", "")
            gpus = gpu_count(resources)
            if gpus is None and "cpu=" in resources:
                gpus = 0
            rec = {k: props.get(k) for k in (
                "JobId", "ArrayJobId", "ArrayTaskId", "JobName", "JobState", "ExitCode",
                "SubmitTime", "EligibleTime", "StartTime", "EndTime", "Partition", "NodeList",
                "NumCPUs", "RunTime", "TRES", "AllocTRES", "ReqTRES", "Restarts", "Reason",
            )}
            rec["elapsed_s"] = duration
            rec["gpu_hours"] = gpus * duration / 3600 if gpus is not None and duration is not None else None
            if rec["JobState"] in {"PENDING", "CONFIGURING"}:
                rec["gpu_hours"] = 0.0
            rec["observed_utc"] = now
            previous["jobs"][key] = rec
        for supplement in sorted((root/"reports/slurm-observations").glob("*.json")):
            observation = json.loads(supplement.read_text())
            key = observation["JobId"]
            row = previous["jobs"].get(key)
            if row and row["JobState"] not in {"COMPLETED","FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","PREEMPTED","NODE_FAIL"}:
                if row["JobName"]!=observation["JobName"] or row["StartTime"]!=observation["StartTime"]:
                    raise ValueError("Slurm observation belongs to a different job")
                row.update({k: observation[k] for k in ("JobState","EndTime","RunTime","ExitCode")})
                row["elapsed_s"] = elapsed_seconds(row["RunTime"])
                count = gpu_count(row.get("AllocTRES") or row.get("TRES"))
                row["gpu_hours"] = count*row["elapsed_s"]/3600 if count is not None else None
                row["terminal_source"] = str(supplement.relative_to(root))
        previous.update(updated_utc=now, source="scontrol", partial=True,
                        coverage="Jobs observed while retained by the controller; running durations are provisional.")
        atomic_json(output, previous)
        return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(collect(parser.parse_args().root.resolve()))
