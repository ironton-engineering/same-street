"""The project's one-GPU-job-at-a-time lock, taken from inside Python so weights can be read first."""
import contextlib
import fcntl
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / ".gpu.lock"
_held = 0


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
        try:
            yield
        finally:
            _held = 0
            fcntl.flock(f, fcntl.LOCK_UN)
            say(f"[gpu lock held {time.time() - t:.0f}s]")
