"""What does a player see away from a painted place? Measured in the simulated streets, where the true picture further on is known.
CUDA_VISIBLE_DEVICES= neural/.venv/bin/python sim/between.py [scene ...]      deira, bristol, shanghai (the realistic ones, default), city (the first plain one)
The panorama at 0 m is carried 8 m on (city: 4 and 8), once with the true distances and once with the engine's own, and compared with the true picture there. Processor only."""
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent)); import score
H, W = score.H, score.W; OUT = Path(__file__).parent / "out/between"; OUT.mkdir(exist_ok=True)


def carry(rgb, dist, step, k=3):
    """Every point goes where it is seen from `step` metres on; the nearest wins. Drawn k times as dense, but never across a jump in distance."""
    h, w = dist.shape; hh, ww = h * k, w * k; near = lambda a: cv2.resize(a, (ww, hh), interpolation=cv2.INTER_NEAREST); d = np.where(np.isfinite(dist), dist, 500.).astype(np.float32)
    smooth = cv2.resize(d, (ww, hh), interpolation=cv2.INTER_LINEAR); n = near(d); d = np.where(np.abs(smooth - n) < .03 * n, smooth, n); c = cv2.resize(rgb, (ww, hh), interpolation=cv2.INTER_LINEAR)
    P = d[..., None] * score.dirs(hh, ww) - np.array([step, 0, 0.]); r = np.linalg.norm(P, axis=-1); _, _, u, v = score.place(P); ok = (v >= 0) & (v < H)
    o = np.argsort(-r[ok]); out = np.zeros((H, W, 3), np.uint8); known = np.zeros((H, W), bool); y, x = v[ok][o], u[ok][o]; out[y, x] = c[ok][o]; known[y, x] = True
    return out, known


HERE = Path(__file__).parent / "out"; COLS = ("signs kept", "walls kept", "trunks kept", "cars kept")
print(f"{'scene':10}{'walked':8}{'distances':12}" + "".join(f"{n:>14}" for n in COLS))
for scene in sys.argv[1:] or ("deira", "bristol", "shanghai"):
    score.CITY = HERE / scene; t0, _, p0 = score.truth(0.); mine = np.load(HERE / (f"w1/{scene}_dist.npz" if scene == "city" else f"m2/{scene}_dist.npz"))["dist"]; s = mine.shape[0] // H; mine = mine[s // 2::s, s // 2::s]
    for step in ((4., 8.) if scene == "city" else (8.,)):
        real = score.truth(step)[2]; rows = [real]
        for name, d in (("true", t0), ("engine's", mine)):
            pic, known = carry(p0, d, step); o = score.picture(pic, step, known); rows.append(pic)
            print(f"{scene:10}{step:4.0f} m  {name:12}" + "".join(f"{o.get(n, np.nan):13.0f}%" for n in COLS), flush=True)
        Image.fromarray(np.concatenate([r[200:760, 720:2160] for r in rows])).save(OUT / f"{scene}_{step:.0f}m.jpg", quality=92)
