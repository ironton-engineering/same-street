"""Things that must be refused, and one thing that must not.   neural/.venv/bin/python -m eval.test_checks"""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .capture import Capture, Unfit, look_pose, read_video, same_route
from .fetch_reference import check

rng = np.random.default_rng(0); pic = rng.integers(0, 255, (48, 90, 160, 3), np.uint8); K = np.array([[100., 0, 80], [0, 100, 45], [0, 0, 1]])
cams = lambda deg=0., m=0.: np.stack([look_pose((m, 0.1 * i, 1.65), 90 + i + deg) for i in range(48)])
good = lambda **k: Capture(**{**dict(name="good", frames=pic, c2w=cams(), K=K), **k})


def refused(what, fn, kinds=(Unfit,)):
    try: fn()
    except kinds as e: print(f"ok    refused {what}: {e}"); return
    raise SystemExit(f"FAIL  accepted {what}")


good().check(); same_route(good(), good(name="other")); same_route(good(), good(name="tiny drift", c2w=cams(.05, .005))); print("ok    accepted a good capture and a matching route")
refused("too few frames", good(frames=pic[:5], c2w=cams()[:5]).check)
refused("blank frames", good(frames=np.zeros_like(pic)).check)
refused("missing cameras", good(c2w=cams()[:40]).check)
refused("nan in a camera", good(c2w=np.where(np.arange(48)[:, None, None] == 7, np.nan, cams())).check)
refused("a mirrored camera", good(c2w=cams() * np.array([-1, 1, 1, 1.])).check)
refused("K of another size", good(K=K * np.array([[9], [9], [1]])).check)
refused("a return pair from two places", good(pairs=[[0, 10]]).check)
refused("a pair outside the video", good(pairs=[[0, 99]]).check)
refused("routes 1 degree apart", lambda: same_route(good(), good(name="b", c2w=cams(1.))))
refused("routes 10 cm apart", lambda: same_route(good(), good(name="b", c2w=cams(0, .1))))
refused("another length", lambda: same_route(good(), good(name="b", frames=pic[:40], c2w=cams()[:40])))
refused("another field of view", lambda: same_route(good(), good(name="b", K=K * np.array([[1.2], [1.2], [1]]))))
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "empty.mp4"; subprocess.run(["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "color=s=1280x704:r=24", "-frames:v", "0", str(f)])          # what the first downloader left behind
    f.exists() or f.write_bytes(b""); refused("a video file with no frames", lambda: check(f), (IOError,)); refused("the same file when scoring", lambda: read_video(f), (ValueError,))
    s = Path(d) / "short.mp4"; subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=1280x704:r=24", "-frames:v", "119", "-pix_fmt", "yuv420p", str(s)], check=True); refused("119 frames of 120", lambda: check(s), (IOError,))
print("all checks hold")
