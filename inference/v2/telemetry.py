"""Sample Slurm GPU and cgroup memory into an attempt-local JSONL journal."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time


FIELDS = ["index", "uuid", "name", "memory.total", "memory.used", "utilization.gpu",
          "clocks.current.sm", "temperature.gpu", "pstate", "power.draw"]
KEYS = ["index", "uuid", "name", "vram_total_mib", "vram_used_mib", "utilization_pct",
        "sm_clock_mhz", "temperature_c", "pstate", "power_w"]
FORWARD = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR2)


def number(value):
    try:
        x = float(value)
        return (int(x) if x.is_integer() else x) if math.isfinite(x) else None
    except (ValueError, OverflowError):
        return None


def targets(env):
    for key in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"):
        raw = env.get(key, "").strip()
        if not raw:
            continue
        ids = []
        for item in raw.split(","):
            item = item.strip()
            match = re.fullmatch(r"(\d+)-(\d+)", item)
            if match:
                ids.extend(str(n) for n in range(int(match[1]), int(match[2])+1))
            elif re.fullmatch(r"(\d+|GPU-[a-fA-F0-9-]+|MIG-[a-zA-Z0-9/._-]+)", item):
                ids.append(item)
            else:
                return key, []
        return key, ids
    return None, []


def gpu_readings(env, timeout):
    source, ids = targets(env)
    if source and not ids:
        return {"source":"nvidia-smi", "scope":source, "error":"unrecognized device IDs", "devices":[]}
    if not ids and env.get("SLURM_JOB_ID"):
        return {"source":"nvidia-smi", "scope":"unresolved", "error":"no assigned GPU IDs visible in this step", "devices":[]}
    if any(i.startswith("MIG-") for i in ids):
        return mig_readings(source, ids)
    cmd = ["nvidia-smi", "--query-gpu="+",".join(FIELDS), "--format=csv,noheader,nounits"]
    if ids:
        cmd += ["-i", ",".join(ids)]
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
        rows = []
        for row in csv.reader(run.stdout.splitlines(), skipinitialspace=True):
            if len(row) != len(KEYS):
                raise ValueError("Unexpected nvidia-smi columns")
            rec = dict(zip(KEYS, row))
            for key in ("index","vram_total_mib","vram_used_mib","utilization_pct","sm_clock_mhz","temperature_c","power_w"):
                rec[key] = number(rec[key])
            rows.append(rec)
        return {"source":"nvidia-smi", "scope":source or "visible devices", "level":"physical GPU", "devices":rows}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"source":"nvidia-smi", "scope":source, "devices":[], "error":str(exc)[:500]}


def mig_readings(source, ids):
    # Memory belongs to the instance; clocks, temperature and utilization may not be exposed.
    result = {"source":"NVML", "scope":source, "level":"MIG instance", "devices":[]}
    try:
        import pynvml as nv
        nv.nvmlInit()
        try:
            for gpu_id in ids:
                handle = nv.nvmlDeviceGetHandleByUUID(gpu_id)
                info = nv.nvmlDeviceGetMemoryInfo(handle)
                record = {"uuid":gpu_id, "vram_total_mib":info.total/2**20, "vram_used_mib":info.used/2**20}
                for key, query in (
                    ("sm_clock_mhz", lambda: nv.nvmlDeviceGetClockInfo(handle,nv.NVML_CLOCK_SM)),
                    ("temperature_c", lambda: nv.nvmlDeviceGetTemperature(handle,nv.NVML_TEMPERATURE_GPU)),
                    ("utilization_pct", lambda: nv.nvmlDeviceGetUtilizationRates(handle).gpu),
                ):
                    try:
                        record[key] = query()
                    except nv.NVMLError:
                        record[key] = None
                result["devices"].append(record)
        finally:
            nv.nvmlShutdown()
    except (ImportError, OSError, RuntimeError) as exc:
        result["error"] = str(exc)[:500]
    except Exception as exc:
        # pynvml declares its own NVMLError outside the built-in hierarchy.
        result["error"] = str(exc)[:500]
    return result


def proc_cgroup(pid, mounts=None, memberships=None, job=None):
    mounts = Path("/proc/self/mountinfo").read_text().splitlines() if mounts is None else mounts
    memberships = Path(f"/proc/{pid}/cgroup").read_text().splitlines() if memberships is None else memberships
    for line in memberships:
        _, controllers, path = line.split(":",2)
        if controllers and "memory" not in controllers.split(","):
            continue
        version = 1 if controllers else 2
        process = Path(path)
        for mount in mounts:
            left, right = mount.split(" - ",1)
            parts = right.split()
            if parts[0] != ("cgroup" if version==1 else "cgroup2") or (version==1 and "memory" not in parts[2].split(",")):
                continue
            prefix, point = (Path(s.replace(r"\040"," ")) for s in left.split()[3:5])
            try:
                loc = process.relative_to(prefix)
            except ValueError:
                continue
            if job:
                for i, piece in enumerate(loc.parts):
                    if re.search(r"(?:^|[-_.])job[-_]?"+re.escape(str(job))+r"(?:$|[._-])",piece):
                        return point / Path(*loc.parts[:i+1]), version, "job"
            return point / loc, version, "visible cgroup" if process==prefix else "process cgroup"
    return None


def memory_readings(cgroup):
    if not cgroup:
        return {"error":"Memory cgroup unavailable"}
    path, version, level = cgroup
    result = {"path":str(path),"version":version,"scope":level}
    files = {"current_bytes":"memory.current","peak_bytes":"memory.peak","limit_bytes":"memory.max"} if version==2 else {
        "current_bytes":"memory.usage_in_bytes","peak_bytes":"memory.max_usage_in_bytes","limit_bytes":"memory.limit_in_bytes"}
    for label, name in files.items():
        try:
            raw = (path/name).read_text().strip()
            result[label] = int(raw) if raw.isdigit() else None
        except OSError:
            result[label] = None
    return result


def default_output(folder):
    ids = [os.environ.get(k,"na") for k in ("SLURM_JOB_ID","SLURM_ARRAY_TASK_ID","SLURM_STEP_ID","SLURM_RESTART_COUNT")]
    filename = "-".join([*ids,socket.gethostname(),str(os.getpid()),str(time.time_ns())])+".jsonl"
    return folder / filename


def write_row(file, event, **values):
    row = {"event":event,"utc":datetime.now(timezone.utc).isoformat(),"monotonic_s":time.monotonic(),**values}
    file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    file.flush()


def sampling(file, stopped, interval, pid):
    try:
        group = proc_cgroup(pid,job=os.environ.get("SLURM_JOB_ID"))
    except (OSError,ValueError):
        group = None
    while not stopped.is_set():
        start = time.monotonic()
        gpu = gpu_readings(os.environ, min(4.,interval))
        write_row(file,"sample",gpu=gpu,memory=memory_readings(group))
        stopped.wait(max(0.,interval-(time.monotonic()-start)))


@contextmanager
def monitor(output_dir=Path("logs/telemetry"), interval=None):
    """Collect resource samples in-process without installing signal handlers."""
    file=None
    thread=None
    stopped=threading.Event()
    try:
        seconds=float(os.environ.get("V2_TELEMETRY_INTERVAL","3")) if interval is None else float(interval)
        if seconds<.1 or not math.isfinite(seconds):
            raise ValueError("Invalid sampling interval")
        path=default_output(Path(output_dir))
        path.parent.mkdir(parents=True,exist_ok=True)
        file=path.open("x",encoding="utf-8")
        write_row(file,"start",job_id=os.environ.get("SLURM_JOB_ID"),array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                  step=os.environ.get("SLURM_STEP_ID"),host=socket.gethostname(),pid=os.getpid(),mode="in_process",interval_s=seconds)
        thread=threading.Thread(target=sampling,args=(file,stopped,seconds,os.getpid()),daemon=True)
        thread.start()
    except (OSError,ValueError) as exc:
        print(f"Telemetry initialization failed: {exc}",file=sys.stderr)
    success=False
    try:
        yield
        success=True
    finally:
        stopped.set()
        if thread:
            thread.join()
        if file:
            try:
                write_row(file,"finish",completed=success)
                os.fsync(file.fileno())
                file.close()
            except OSError as exc:
                print(f"Telemetry finish failed: {exc}",file=sys.stderr)


def supervise(args, file):
    command = args.command
    if command[:1]==["--"]:
        command=command[1:]
    child=None
    pending=[]
    stopped=threading.Event()
    received=[]
    original={}

    def send(sig):
        if child is not None and child.poll() is None:
            try:
                # USR1 is the Slurm warning; the scheduler directly forwards it to its worker.
                if sig in (signal.SIGUSR1, signal.SIGUSR2):
                    child.send_signal(sig)
                else:
                    os.killpg(child.pid,sig)
            except ProcessLookupError:
                pass

    def handle(sig, _):
        received.append(sig)
        if args.mode=="sample":
            stopped.set()
        elif child is None:
            pending.append(sig)
        else:
            send(sig)

    for sig in FORWARD:
        original[sig] = signal.signal(sig,handle)
    thread=None
    try:
        if args.mode=="run":
            child=subprocess.Popen(command,start_new_session=True)
            for sig in pending:
                send(sig)
        target=args.pid or (child.pid if child else os.getpid())
        if file is not None:
            try:
                write_row(file,"start",job_id=os.environ.get("SLURM_JOB_ID"),array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
                      step=os.environ.get("SLURM_STEP_ID"),host=socket.gethostname(),pid=target,mode=args.mode,interval_s=args.interval)
            except OSError as exc:
                if args.mode=="sample":
                    raise
                print(f"Telemetry start failed: {exc}",file=sys.stderr)
                file=None
            if file is not None:
                thread=threading.Thread(target=sampling,args=(file,stopped,args.interval,target),daemon=True)
                thread.start()
        if child:
            result=child.wait()
        else:
            start=time.monotonic()
            while not stopped.wait(min(args.interval,.5)):
                if args.seconds is not None and time.monotonic()-start>=args.seconds:
                    break
                if args.pid and not Path(f"/proc/{args.pid}").exists():
                    break
            result=0
        stopped.set()
        if thread:
            thread.join()
        if file is not None:
            try:
                write_row(file,"finish",returncode=result,signals_received=received)
                os.fsync(file.fileno())
            except OSError as exc:
                if args.mode=="sample":
                    raise
                print(f"Telemetry finish failed: {exc}",file=sys.stderr)
        return 128-result if result<0 else result
    finally:
        stopped.set()
        for sig, handler in original.items():
            signal.signal(sig,handler)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="mode",required=True)
    for mode in ("sample","run"):
        sp=subs.add_parser(mode)
        sp.add_argument("--interval",type=float,default=3)
        sp.add_argument("--output",type=Path)
        sp.add_argument("--output-dir",type=Path,default=Path("logs/telemetry"))
        if mode=="run":
            sp.add_argument("command",nargs=argparse.REMAINDER)
            sp.set_defaults(pid=None,seconds=None)
        else:
            sp.add_argument("--pid",type=int,help="Node-local application process for cgroup and liveness")
            sp.add_argument("--seconds",type=float,help="Duration limit for a standalone sampler")
            sp.set_defaults(command=[])
    args=p.parse_args()
    if args.interval < .1 or (args.seconds is not None and args.seconds<=0):
        p.error("Interval must be at least 0.1 seconds; duration must be positive")
    if args.mode=="run" and args.command in ([],["--"]):
        p.error("A command is required after --")
    path=args.output or default_output(args.output_dir)
    file=None
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        file=path.open("x",encoding="utf-8")
    except OSError as exc:
        if args.mode=="sample":
            raise
        print(f"Telemetry sink unavailable; continuing workload: {exc}",file=sys.stderr)
    try:
        status=supervise(args,file)
    finally:
        if file:
            try:
                file.close()
            except OSError as exc:
                if args.mode=="sample":
                    raise
                print(f"Telemetry close failed: {exc}",file=sys.stderr)
    raise SystemExit(status)


if __name__=="__main__":
    main()
