"""What gets scored: a video plus the camera the game asked for at every frame. Nothing about how the picture was made.

A capture is a folder with
  video.mp4      the frames exactly as shown to the player
  camera.npz     c2w (N 4 4, OpenCV camera, metres, Z up), K (3 3), fps
  pairs.json     optional [[i, j], ...]: frames that show the same place from the same camera at different times
  start.png      optional: the picture the world was started from, at frame 0
Any engine can write one. `saved()` rebuilds captures for videos made before this format existed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def look_pose(pos, yaw_deg, pitch_deg=0.0):
    """Same convention as neural.memory.look_pose, without needing the GPU libraries it imports."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)]); right = np.array([np.sin(y), -np.cos(y), 0.0])
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(fwd, right), fwd, pos
    return m


def read_video(path, start=0, stop=None) -> np.ndarray:
    cap, out, i = cv2.VideoCapture(str(path)), [], 0
    while stop is None or i < stop:
        ok, f = cap.read()
        if not ok: break
        if i >= start: out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return np.stack(out)


@dataclass
class Capture:
    name: str
    frames: np.ndarray                       # u8 N H W 3
    c2w: np.ndarray | None = None            # f64 N 4 4, what the player's input asked for
    K: np.ndarray | None = None
    fps: float = 24.0
    pairs: list = field(default_factory=list)
    start: np.ndarray | None = None

    def yaw(self):
        return np.degrees(np.unwrap(np.arctan2(self.c2w[:, 1, 2], self.c2w[:, 0, 2])))

    def cut(self, a, b):
        return Capture(self.name, self.frames[a:b], None if self.c2w is None else self.c2w[a:b], self.K, self.fps, [], None)

    def save(self, folder):
        import imageio.v2 as iio
        f = Path(folder); f.mkdir(parents=True, exist_ok=True)
        iio.mimwrite(f / "video.mp4", list(self.frames), fps=self.fps, codec="libx264", quality=9, macro_block_size=None)
        np.savez(f / "camera.npz", c2w=self.c2w, K=self.K, fps=self.fps); (f / "pairs.json").write_text(json.dumps(self.pairs))
        if self.start is not None: iio.imwrite(f / "start.png", self.start)

    @classmethod
    def load(cls, folder):
        f = Path(folder); c = np.load(f / "camera.npz"); p, s = f / "pairs.json", f / "start.png"
        fr = read_video(f / "video.mp4"); assert len(fr) == len(c["c2w"]), f"{len(fr)} frames but {len(c['c2w'])} cameras"
        return cls(f.name, fr, c["c2w"], c["K"], float(c["fps"]), json.loads(p.read_text()) if p.exists() else [], cv2.imread(str(s))[..., ::-1].copy() if s.exists() else None)


# ---------------------------------------------------------------- videos that already exist
ease = lambda t: t * t * (3 - 2 * t)


def _station_walk(turn, far):
    """bench/exp15 and exp17: out, half turn, back, turn to the shop."""
    head, n = 90 + turn, int(far / 1.4 * 24); d = look_pose((0, 0, 0), head)[:2, 2]; at = lambda s: (d[0] * s, -20 + d[1] * s, 1.65)
    path = [(far * i / n, head) for i in range(n)] + [(far, head + 180 * i / 96) for i in range(96)] + [(far * (1 - i / n), head + 180) for i in range(n)] + [(0, head + 180 - (180 + turn) * i / 72) for i in range(73)]
    return np.stack([look_pose(at(s), y) for s, y in path])


def _live_walk(n, per=240):
    """live/walk.py pose(), looped every `per` frames."""
    k = np.array([[0, 90, 0], [.2, 30, 0], [.45, 60, 2.5], [.6, 120, 2.5], [.85, 110, 0], [.95, 90, 0], [1, 90, 0]], float); out = []
    for j in range(n):
        u = (j / per) % 1; i = min(np.searchsorted(k[:, 0], u, "right") - 1, len(k) - 2); a, b = k[i], k[i + 1]; q = a + (b - a) * ease((u - a[0]) / (b[0] - a[0]))
        out.append(look_pose((0.4 * q[2], -20 + 0.9 * q[2], 1.65), q[1]))
    return np.stack(out)


def saved(name: str) -> Capture:
    first = lambda m: np.load(ROOT / m / "kf_00000.npz")
    turn = {"day_a": -32, "day_b": -32, "dusk_a": 110, "dusk_b": 110, "miami_dusk": -50}
    if name in turn or name == "exp15":
        d = ROOT / "bench/out" / (name if name == "exp15" else f"exp17/{name}"); k = first(d.relative_to(ROOT) / "mem")
        fr = read_video(d / "walk.mp4"); c = _station_walk(-50 if name == "exp15" else turn[name], 15. if name == "exp15" else 10.)
        assert len(fr) == len(c), (len(fr), len(c)); return Capture(name, fr, c, k["K"].astype(float))
    if ":" in name:                                      # "step400:output" or ":memory", halves of a side-by-side video at half size
        run, half = name.split(":"); v = read_video(ROOT / f"live/out/walk/{run}.mp4"); w = v.shape[2] // 2; fr = (v[:, :, w:] if half == "output" else v[:, :, :w]).copy()
        K = first("live/out/miami/dusk/mem")["K"].astype(float); K[:2] *= .5       # the long_ runs keep lap 1 and lap 12, which join up in the route
        return Capture(name.replace(":", "_"), fr, _live_walk(len(fr)), K, pairs=[[i, i + 240] for i in range(1, len(fr) - 240)])
    f = ROOT / f"live/out/walk/{name}_full.mp4"; k = first("live/out/miami/dusk/mem"); fr = read_video(f); c = _live_walk(len(fr))
    return Capture(name, fr, c, k["K"].astype(float), pairs=[[i, i + 240] for i in range(1, len(fr) - 240)], start=k["rgb"])
