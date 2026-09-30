"""
Single-writer guards for analysis outputs.

Why this exists: a duplicate `task39_report.py` was started by accident and two
processes were briefly writing the same JSON. Interactively that is caught by noticing
the odd output; unattended it silently produces a truncated or interleaved file that
looks plausible. Every script that writes a result should therefore hold a lock on that
result for the duration.

The lock is a file created with O_CREAT|O_EXCL next to the output. That is atomic on
POSIX local filesystems. **It is not reliable on NFS**, which is what `/bigtemp` is, so
the holder's identity is written into the lock and a lock whose holder is provably gone
is reclaimed. This is a guard against accident, not a distributed mutex: it stops the
duplicate-process mistake, and it is not proof against two hosts racing in the same
microsecond.
"""

from __future__ import annotations

import json
import os
import socket
import time
from contextlib import contextmanager
from pathlib import Path


class LockHeld(RuntimeError):
    """Raised when another live process holds the lock."""


def _holder_alive(info: dict) -> bool:
    """Is the recorded holder still running? Only decidable on the same host."""
    if info.get("host") != socket.gethostname():
        return True                      # cannot check a remote pid; assume alive
    pid = info.get("pid")
    if not isinstance(pid, int):
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                      # exists, owned by someone else


@contextmanager
def single_writer(out_path, stale_after_s: float = 6 * 3600):
    """
    Hold an exclusive lock on `out_path` for the life of the block.

        with single_writer(RUNS / "t39_report.json"):
            ...compute...
            path.write_text(json.dumps(result))

    Raises `LockHeld` if a live process already holds it. A lock is reclaimed only if
    its holder is provably dead (same host, pid gone) or older than `stale_after_s` --
    never merely because it exists, because "the file is there so it must be stale" is
    how the guard gets defeated.
    """
    out_path = Path(out_path)
    lock = out_path.with_suffix(out_path.suffix + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    me = {"pid": os.getpid(), "host": socket.gethostname(), "t": time.time(),
          "out": str(out_path)}

    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(fd, json.dumps(me).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                info = json.loads(lock.read_text())
            except Exception:
                info = {}
            age = time.time() - float(info.get("t", 0))
            if _holder_alive(info) and age < stale_after_s:
                raise LockHeld(
                    f"{out_path.name} is locked by pid {info.get('pid')} on "
                    f"{info.get('host')} since {age/60:.1f} min ago. Refusing to write. "
                    f"If that process is genuinely gone, remove {lock}.")
            # provably dead or older than the staleness bound -- reclaim, noisily
            print(f"[lock] reclaiming stale lock on {out_path.name} "
                  f"(holder pid {info.get('pid')} on {info.get('host')}, "
                  f"age {age/60:.1f} min)", flush=True)
            try:
                lock.unlink()
            except FileNotFoundError:
                pass
    try:
        yield lock
    finally:
        try:
            if json.loads(lock.read_text()).get("pid") == os.getpid():
                lock.unlink()
        except Exception:
            pass


def write_json_guarded(out_path, obj) -> None:
    """Write JSON atomically: temp file in the same directory, then rename."""
    out_path = Path(out_path)
    tmp = out_path.with_suffix(out_path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, default=float))
    os.replace(tmp, out_path)            # atomic within a filesystem
