"""The project's one-GPU-job-at-a-time lock, taken from inside Python so weights can be read first."""
import contextlib
import fcntl
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / ".gpu.lock"


@contextlib.contextmanager
def gpu_lock():
    with open(LOCK, "a") as f:
        t = time.time()
        fcntl.flock(f, fcntl.LOCK_EX)
        print(f"[gpu lock after {time.time() - t:.0f}s]", flush=True)
        t = time.time()
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
            print(f"[gpu lock held {time.time() - t:.0f}s]", flush=True)
