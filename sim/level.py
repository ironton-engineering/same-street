"""One correction to the engine's distances, made without the truth: the fronts across the street stand on ground as high as the ground the player stands on.
The engine lays all ground near the player on one level, so a road that lies a kerb lower comes out 7% too near, and with it everything behind it. The far pavement
then seems to rise by h, and h says by how much: distances there are EYE / (EYE - h) times larger, from the road on if the rise is a kerb, else only close to the front. Per direction, the median of 40 degrees.

CUDA_VISIBLE_DEVICES= neural/.venv/bin/python sim/level.py <folder with <scene>_dist.npz> [scene ...]     what is kept 8 m on, before and after, as in sim/between.py"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import score
EYE, H, W = 1.65, score.H, score.W


def rises(dist):
    """Per direction: how far away the front stands (metres on the ground) and how high the ground at its foot seems to be. And is there a kerb before it, a step within 0.7 m?
    nan = no front, or its foot is hidden."""
    d = score.dirs(); far = np.where(np.isfinite(dist), dist, np.nan); z = far * d[..., 2] + EYE; r = far * np.hypot(d[..., 0], d[..., 1])
    out = np.full((3, W), np.nan)
    for x in range(W):
        body = (z[:, x] > 1.0) & (z[:, x] < 3.2) & (r[:, x] < 45)
        if body.sum() < 12: continue
        wall = np.median(r[body, x]); foot = np.flatnonzero((np.abs(r[:, x] / wall - 1) < 0.05) & (z[:, x] < 0.45))     # the front is seen down to the ground
        if wall < 4 or not len(foot): continue
        y = foot.max() + 1; q = np.s_[y:y + 4]                                                                     # and this is the ground right before it
        if y < H - 6 and np.all(np.abs(z[q, x]) < 0.35) and np.all(r[q, x] < wall * 1.02) and np.all(r[q, x] > 0.7 * wall):
            up = z[y:y + 60, x]; step = (up[:-4] - up[4:] > 0.07) & (up[4:] > -0.1) & (up[:-4] < 0.35) & (r[y:y + 56, x] - r[y + 4:y + 60, x] < 0.7)
            out[:, x] = wall, np.median(z[q, x]), bool(step.any())
    return out


def level(dist, half=160):
    """half: columns to each side that share one answer (8 columns per degree)."""
    wall, h, kerb = rises(dist); ring = lambda a: np.concatenate([a[-half:], a, a[:half]]); R, Q, S = ring(wall), ring(h), ring(kerb); k, w0, road = np.ones(W), np.full(W, 12.0), np.zeros(W)
    for x in range(W):
        w = np.s_[x:x + 2 * half + 1]; m = np.isfinite(Q[w])
        if m.sum() > 24: k[x], w0[x], road[x] = EYE / (EYE - np.clip(np.median(Q[w][m]), 0, 0.25)), np.median(R[w][m]), np.mean(S[w][m]) > 0.3
    az = 180 - (np.arange(W) + 0.5) / 8; beside = lambda s: np.nan_to_num(np.nanmedian(np.where((s * az > 40) & (s * az < 140), h, np.nan)))
    if min(beside(1), beside(-1)) > 0.05: k[:] = 1.0                            # up on both sides: the player stands on the road, and the pavements really are higher
    soft = lambda a: cv2.blur(np.tile(a, 3)[None].astype(np.float64), (41, 1))[0, W:2 * W]; k, w0, road = soft(k), soft(w0), soft(road)
    d = score.dirs(); r = np.where(np.isfinite(dist), dist, 1e3) * np.hypot(d[..., 0], d[..., 1]) / w0; ramp = lambda a, b: np.clip((r - a) / (b - a), 0, 1)
    w = road * ramp(0.2, 0.35) + (1 - road) * ramp(0.8, 1.0)                    # behind a kerb everything lies lower, from the road on. Without one, only what the ground drifts up to
    return dist * (1 + (k - 1) * w), k, h


if __name__ == "__main__":
    import types, warnings; warnings.simplefilter("ignore"); HERE = Path(__file__).parent; src, names = Path(sys.argv[1]), sys.argv[2:] or ("deira", "bristol", "shanghai")
    code = types.ModuleType("between"); code.__file__ = str(HERE / "between.py"); exec((HERE / "between.py").read_text().split("\nHERE = ")[0], code.__dict__)        # its carry(), not its run
    cols = ("signs kept", "walls kept", "trunks kept", "cars kept"); print(f"{'scene':10}{'walked':8}{'distances':20}" + "".join(f"{n:>14}" for n in cols))
    for name in names:
        score.CITY = HERE / "out" / name; t0, _, p0 = score.truth(0.); mine = np.load(src / f"{name}_dist.npz")["dist"]; s = mine.shape[0] // H; mine = mine[s // 2::s, s // 2::s].astype(np.float32)
        for what, q in (("engine's", mine), ("engine's, levelled", level(mine)[0].astype(np.float32)), ("true", t0)):
            pic, known = code.carry(p0, q, 8.0); o = score.picture(pic, 8.0, known)
            print(f"{name:10}{8:4.0f} m  {what:20}" + "".join(f"{o.get(n, np.nan):13.0f}%" for n in cols), flush=True)
