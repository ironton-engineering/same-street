"""The project's one-GPU-job-at-a-time lock, taken from inside Python so weights can be read first."""
import contextlib
import fcntl
import os
import subprocess
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / ".gpu.lock"
_held = 0


def _others() -> int:
    """MiB on the card that belong to other processes."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return sum(int(mem) for pid, mem in (r.split(",") for r in out.strip().splitlines()) if int(pid) != os.getpid())
    except Exception:
        return 0


@contextlib.contextmanager
def gpu_lock(quiet: bool = False):
    """May be nested: a job that holds the card can call something that takes it too."""
    global _held
    if _held:
        _held += 1
        try:
            yield
        finally:
            _held -= 1
        return
    say = (lambda s: None) if quiet else (lambda s: print(s, flush=True))
    with open(LOCK, "a") as f:
        t = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        _held = 1
        say(f"[gpu lock after {time.time() - t:.0f}s]")
        t = time.time()
        while (left := _others()) > 3000 and time.time() - t < 45:         # the job before lets go of the lock a moment before its memory
            time.sleep(1)
        if left > 3000:
            say(f"[{left / 1024:.0f} GB of the card is still in use by someone else]")
        t = time.time()
        try:
            yield
        finally:
            _held = 0
            fcntl.flock(f, fcntl.LOCK_UN)
            say(f"[gpu lock held {time.time() - t:.0f}s]")
