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
    if not out: raise ValueError(f"{path}: no frames could be decoded")
    return np.stack(out)


class Unfit(ValueError):
    """This capture, or this comparison, would give a number that means nothing."""


def apart(a, b):
    """Two cameras -> metres, degrees between them."""
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(np.degrees(2 * np.arcsin(min(1, np.linalg.norm(a[:3, :3] - b[:3, :3]) / np.sqrt(8)))))


def same_route(a, b, pos_tol=0.02, deg_tol=0.2):
    """Two builds may only be compared place by place if both were asked for the same cameras."""
    if a.c2w is None or b.c2w is None: raise Unfit("both captures need cameras")
    if len(a.c2w) != len(b.c2w) or a.fps != b.fps: raise Unfit(f"{a.name} has {len(a.c2w)} frames at {a.fps}, {b.name} {len(b.c2w)} at {b.fps}")
    ka, kb = (c.K[0] / c.frames.shape[2] for c in (a, b))
    if np.abs(ka - kb).max() > .005: raise Unfit(f"{a.name} and {b.name} have different fields of view")
    d = np.array([apart(x, y) for x, y in zip(a.c2w, b.c2w)]); w = d.argmax(0)
    if d[:, 0].max() > pos_tol or d[:, 1].max() > deg_tol: raise Unfit(f"{a.name} and {b.name} were not asked for the same route: {d[:, 0].max():.2f} m apart at frame {w[0]}, {d[:, 1].max():.1f} degrees at frame {w[1]}")


@dataclass
class Capture:
    name: str
    frames: np.ndarray                       # u8 N H W 3
    c2w: np.ndarray | None = None            # f64 N 4 4, what the player's input asked for
    K: np.ndarray | None = None
    fps: float = 24.0
    pairs: list = field(default_factory=list)
    start: np.ndarray | None = None

    def check(self, pos_tol=0.02, deg_tol=0.2):
        """Refuse to score anything broken: empty or odd video, missing or impossible cameras, 'same place' pairs that are not."""
        f, bad = self.frames, []
        if f.ndim != 4 or f.dtype != np.uint8 or f.shape[-1] != 3 or len(f) < 24: raise Unfit(f"{self.name}: needs at least 24 frames of u8 RGB, got {f.dtype} {f.shape}")
        if np.mean([x[::16, ::16].std() < 2 for x in f[::max(1, len(f) // 12)]]) > .25: bad.append("a quarter or more of the frames are blank")
        if self.c2w is not None:
            if self.c2w.shape != (len(f), 4, 4) or not np.isfinite(self.c2w).all(): raise Unfit(f"{self.name}: {len(f)} frames but cameras {self.c2w.shape}, or not finite")
            R = self.c2w[:, :3, :3]
            if np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() > 1e-3 or (np.linalg.det(R) < 0).any(): bad.append("cameras are not rotations")
            if self.K is None or not (0.2 < self.K[0, 0] / f.shape[2] < 5) or not (0 < self.K[0, 2] < f.shape[2]): bad.append("K does not fit the picture size")
            for i, j in self.pairs:
                if not (0 <= i < len(f) and 0 <= j < len(f)): bad.append(f"pair {i}, {j} is outside the video"); break
                m, a = apart(self.c2w[i], self.c2w[j])
                if m > pos_tol or a > deg_tol: bad.append(f"pair {i}, {j} is not one camera: {m:.2f} m and {a:.1f} degrees apart"); break
        elif self.pairs: bad.append("pairs need cameras")
        if bad: raise Unfit(f"{self.name}: " + "; ".join(bad))
        return self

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
    if name.startswith("draw/"):                         # live/try_draw.py: look round while walking 3 m; "_back" returns over the same cameras
        f = ROOT / f"live/out/{name}.mp4"; fr = read_video(f); N = len(fr); street = "live/out/miami/day--level/mem" if "day--level" in name else "live/out/streets/day/mem"
        if name.endswith("_back"): v = [ease(1 - abs(2 * j / (N - 1) - 1)) for j in range(N)]; c = [look_pose((0, -20 + 3 * u, 1.65), 90 - 40 * np.sin(2 * np.pi * u)) for u in v]
        else: c = [look_pose((0, -20 + 3 * np.sin(np.pi * j / N) ** 2, 1.65), 90 - 40 * np.sin(4 * np.pi * j / N)) for j in range(N)]
        return Capture(f.stem, fr, np.stack(c), first(street)["K"].astype(float), pairs=[[j, N - 1 - j] for j in range(8, N // 2 - 24)] if name.endswith("_back") else [])
    if name.startswith(("exp25/", "noise/")):            # 10 m straight down the daytime street
        f = ROOT / ("bench/out" if name[0] == "e" else "live/out") / f"{name}.mp4"; fr = read_video(f); N = len(fr); d = look_pose((0, 0, 0), 58)[:2, 2]
        return Capture(f.stem, fr, np.stack([look_pose((d[0] * 10 * j / N, -20 + d[1] * 10 * j / N, 1.65), 58) for j in range(N)]), first("bench/out/exp17/day_b/mem")["K"].astype(float))
    if name.startswith("exp27"):                         # bench/exp27_film.py, 10 m: out, back over the same cameras, out again
        f = ROOT / f"bench/out/{name}.mp4"; fr = read_video(f); N = len(fr) // 3; d = look_pose((0, 0, 0), 58)[:2, 2]; way = lambda t: 10 * (t if t < N else 2 * N - 1 - t if t < 2 * N else t - 2 * N) / N
        return Capture(name.replace("/", "_"), fr, np.stack([look_pose((d[0] * way(t), -20 + d[1] * way(t), 1.65), 58) for t in range(3 * N)]), first("bench/out/exp17/day_b/mem")["K"].astype(float), pairs=[[t, 2 * N + t] for t in range(8, N)])
    if name.startswith("exp28"):                         # bench/exp28_there_and_back.py: out, turn, back a metre to the side, turn, out again
        fr = read_video(ROOT / f"bench/out/{name}/walk.mp4"); T, far = len(fr), {1029: 15., 1805: 30.}[len(fr)]; m = look_pose((0, 0, 0), 58); n, path = int(far / 1.4 * 24), []
        P = lambda a, l, y: look_pose((*(np.array([0, -20.]) + m[:2, 2] * a - m[:2, 0] * l), 1.65), 58 + y); leg = lambda k, fn: path.extend(fn(i / k) for i in range(k)); out = lambda x: P(far * x, 1.5 * ease(min(1, x * 3)), 0)
        leg(24, lambda x: P(0, 0, 0)); leg(n, out); leg(96, lambda x: P(far, 1.5 + ease(x), 180 * ease(x))); leg(n, lambda x: P(far * (1 - x), 2.5 - 2.5 * ease(max(0, x * 3 - 2)), 180)); leg(96, lambda x: P(0, 0, 180 + 180 * ease(x))); leg(48, lambda x: P(0, 0, 360)); leg(n, out)
        again = 264 + 2 * n; return Capture(name, fr, np.stack(path[:T]), first("bench/out/exp17/day_b/mem")["K"].astype(float), pairs=[[24 + i, again + i] for i in range(T - again)])
    if ":" in name:                                      # "step400:output" or ":memory", halves of a side-by-side video at half size
        run, half = name.split(":"); v = read_video(ROOT / f"live/out/walk/{run}.mp4"); w = v.shape[2] // 2; fr = (v[:, :, w:] if half == "output" else v[:, :, :w]).copy()
        K = first("live/out/miami/dusk/mem")["K"].astype(float); K[:2] *= .5       # the long_ runs keep lap 1 and lap 12, which join up in the route
        return Capture(name.replace(":", "_"), fr, _live_walk(len(fr)), K, pairs=[[i, i + 240] for i in range(1, len(fr) - 240)])
    f = ROOT / f"live/out/walk/{name}_full.mp4"; k = first("live/out/miami/dusk/mem"); fr = read_video(f); c = _live_walk(len(fr))
    return Capture(name, fr, c, k["K"].astype(float), pairs=[[i, i + 240] for i in range(1, len(fr) - 240)], start=k["rgb"])
