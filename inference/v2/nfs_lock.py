"""Server-arbitrated leases for the experiment filesystem, including NFSv3 local_lock=all."""
from contextlib import contextmanager
import errno
import fcntl
from functools import lru_cache
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from uuid import uuid4

BUSY = {errno.ENOTEMPTY, errno.EEXIST}
TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
            "DEADLINE", "PREEMPTED", "BOOT_FAIL", "REVOKED", "SPECIAL_EXIT"}


def host():
    return socket.gethostname().split(".")[0]


def process(pid):
    """Kernel boot ID, pid start tick and state. A dead/reused pid is conclusive on its own host."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return boot, stat[19], stat[0]
    except FileNotFoundError:
        if Path("/proc/self/stat").is_file():
            return "", "", "gone"
    if not Path("/proc/self/stat").is_file():
        # A sandboxed Darwin process may not inspect start times. A reused live pid is
        # deliberately retained until it exits. Production Linux uses full boot/start checks.
        try:
            os.kill(pid,0)
            return "local","0","active"
        except ProcessLookupError:
            return "","","gone"
        except PermissionError:
            pass
    return "", "", "unknown"


def identity():
    pid = os.getpid()
    boot, start, state = process(pid)
    if not boot or not start or not re.fullmatch(r"[A-Za-z0-9-]+", host()):
        raise RuntimeError("Cannot identify lock owner")
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal(): job = "-"
    return "~".join((host(), str(os.getuid()), str(pid), boot, start, job, uuid4().hex))


def parse(marker):
    bits = marker.split("~")
    if (len(bits) != 7 or not re.fullmatch(r"[A-Za-z0-9-]+", bits[0])
            or not all(bits[i].isdecimal() for i in (1,2,4))
            or not re.fullmatch(r"(?:-|[0-9]+)", bits[5]) or not re.fullmatch(r"[0-9a-f]{32}", bits[6])):
        return None
    return bits


def dead(marker):
    bits=parse(marker)
    if not bits:return False
    if bits[0]==host():return _dead(marker)
    return _remote_dead(marker,int(time.monotonic()//10))


@lru_cache(maxsize=256)
def _remote_dead(marker, time_bucket):
    # Bound scheduler/SSH probes under repeated work stealing. Time alone never grants a lease.
    return _dead(marker)


def _dead(marker):
    bits = parse(marker)
    if not bits: return False
    node, uid, pid, boot, start, job, _ = bits
    if int(uid) != os.getuid(): return False
    if node == host():
        current_boot, current_start, state = process(int(pid))
        return state in ("gone","Z","X") or (state != "unknown" and (current_boot,current_start)!=(boot,start))
    if job != "-":
        try:
            result = subprocess.run(["scontrol","show","job",job,"-o"],capture_output=True,text=True,timeout=2)
            fields = dict(s.split("=",1) for s in result.stdout.split() if "=" in s)
            if (result.returncode == 0 and fields.get("JobId")==job and
                    fields.get("UserId","").endswith("("+uid+")")):
                # Active remote job retains its claim conservatively, including a requeued job.
                return fields.get("JobState","").split("+")[0] in TERMINAL
        except (OSError,subprocess.TimeoutExpired):
            pass
        try:
            result=subprocess.run(["sacct","-X","-j",job,"--noheader","--parsable2","--format=JobIDRaw,UID,State"],
                                  capture_output=True,text=True,timeout=2)
            if result.returncode==0:
                for line in result.stdout.splitlines():
                    fields=line.strip().split("|")
                    if len(fields)>=3 and fields[:2]==[job,uid]:
                        return fields[2].split()[0].rstrip("+") in TERMINAL
        except (OSError,subprocess.TimeoutExpired):
            pass
    # Only an authenticated positive result from the owning host proves a process ended.
    # An inaccessible host, unknown allocation or transient scheduler error retains the lease.
    if not re.fullmatch(r"(?:slurm-client[12]|cluster-node[0-9]+)",node): return False
    if not re.fullmatch(r"[a-f0-9-]{36}",boot): return False
    check = ('test "$(hostname -s)" = '+node+' && test "$(id -u)" = '+uid+
             ' && test -r /proc/sys/kernel/random/boot_id && { if [ "$(cat /proc/sys/kernel/random/boot_id)" != '+boot+
             ' ]; then echo gone; elif [ ! -d /proc/'+pid+' ]; then echo gone; else '+
             "sed 's/^.*) //' /proc/"+pid+"/stat | awk '$1 ~ /^[ZX]$/ || (NF >= 20 && $20 != "+start+") {print \"gone\"}'; fi; }")
    try:
        out = subprocess.run(["ssh","-oBatchMode=yes","-oStrictHostKeyChecking=yes","-oConnectTimeout=2",
                              node,check],capture_output=True,text=True,timeout=4)
        return out.returncode==0 and out.stdout.strip()=="gone"
    except (OSError,subprocess.TimeoutExpired):
        return False


def unmark(directory, marker):
    """A competing reaper cannot unlink a later holder: each owner filename is unique."""
    try:
        (directory/marker).unlink()
    except FileNotFoundError:
        pass
    try:
        directory.rmdir()  # Server rejects removal of any new owner's nonempty directory.
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno not in BUSY: raise


def reap(directory):
    try:
        owners = list(directory.iterdir())
    except FileNotFoundError:
        return
    for item in owners:
        if dead(item.name):
            unmark(directory, item.name)
    # Owner may have died immediately after unlinking its marker.
    try:
        directory.rmdir()
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno not in BUSY: raise


def install(prepared, gate):
    try:
        prepared.rename(gate)  # Both directories are nonempty. POSIX replacement must fail if occupied.
        return True
    except OSError as exc:
        if exc.errno in BUSY: return False
        raise


def replace_empty(directory):
    """An RENAME with a fresh positive source must reach the NFS server, unlike a cached ENOENT."""
    empty = directory.with_name(".empty-"+uuid4().hex)
    empty.mkdir()
    try:
        return install(empty,directory)  # Nonempty target => ENOTEMPTY, including invisible readers.
    finally:
        try:
            empty.rmdir()
        except FileNotFoundError:
            pass


@contextmanager
def lock(path, shared=False, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep a same-host bridge with old binaries during rollout. Cross-host exclusion is below.
    with path.open("a+") as local:
        operation = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        fcntl.flock(local, operation if blocking else operation | fcntl.LOCK_NB)
        owner = identity()
        base = path.with_name(path.name+".nfs")
        base.mkdir(exist_ok=True)
        gate, readers = base/"gate", base/"readers"
        prepared = base/("p-"+owner)
        prepared.mkdir()
        (prepared/owner).touch(exist_ok=False)
        held = None
        next_reap = time.monotonic() + (1 if blocking else 0)
        try:
            while not install(prepared, gate):
                if time.monotonic() >= next_reap:
                    reap(gate)
                    next_reap=time.monotonic()+10
                    if install(prepared,gate): break
                if not blocking: raise BlockingIOError(errno.EAGAIN, "NFS lease busy", str(path))
                time.sleep(.1)
            held = gate
            if shared:
                readers.mkdir(exist_ok=True)
                # Gate serializes registration and the move is one server operation.
                reader = readers/owner
                gate.rename(reader)
                held = reader
            else:
                while not replace_empty(readers):
                    if time.monotonic() >= next_reap:
                        try:
                            for reader in readers.iterdir(): reap(reader)
                        except FileNotFoundError:
                            pass
                        next_reap=time.monotonic()+10
                        if replace_empty(readers): break
                    if not blocking: raise BlockingIOError(errno.EAGAIN, "NFS readers active", str(path))
                    time.sleep(.1)
            yield
        finally:
            if held is not None: unmark(held, owner)
            else: unmark(prepared, owner)
