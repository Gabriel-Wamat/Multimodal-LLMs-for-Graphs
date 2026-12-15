"""Append-only stable NFS inode. Assign one writer per file or hold a server-arbitrated lease."""
import fcntl
import json
import os
from pathlib import Path


def create(path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put(path,key,value,*,local_guard=True):
    frame=json.dumps([key,value],separators=(",",":"),allow_nan=False).encode()
    with Path(path).open("r+b",buffering=0) as f:
        if local_guard: fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0,2)
        # A newline prefix recovers from a writer interrupted before its last newline.
        data=b"\n"+frame+b"\n"
        written=0
        while written<len(data):
            n=f.write(data[written:])
            if not n:raise OSError("Incomplete NFS mailbox write")
            written+=n
        os.fsync(f.fileno())


def state(path,*,local_guard=True):
    result={}
    with Path(path).open("rb") as f:
        if local_guard: fcntl.flock(f,fcntl.LOCK_SH)
        for line in f:
            if not line.endswith(b"\n") or not line.strip():
                continue
            try:
                key,value=json.loads(line)
                if isinstance(key,str):
                    result[key]=value
            except (ValueError,UnicodeError,TypeError):
                # An interrupted final append is not a committed event.
                continue
    return result
