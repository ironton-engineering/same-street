"""Depth agreement of one spot's views with n depth layers: python bench/exp23_layers.py <mem at one spot>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
import neural.station as st
from neural.lift import Lifter
from neural.memory import Memory
mem = Memory.load(sys.argv[1]); L = Lifter(); K = mem.frames[0].K; fov = float(2 * torch.rad2deg(torch.atan(640 / K[0, 0])))
z = torch.stack([L(f.rgb, fov)["depth"] for f in mem.frames]); cams = torch.stack([f.c2w for f in mem.frames])
m = torch.isfinite(z) & (z < 200)
for n, k in ((1, 0), (9, 1), (9, 4), (9, 16), (9, 64)):
    st.LAYERS, st.STIFF = n, k; print('stiffness', k, end=': '); t = time.time(); o, i = st.solve_depths(z, cams, K, 1.65); torch.cuda.synchronize(); t = time.time() - t
    a, b = torch.log(z), torch.log(o); sl = []
    for k in range(len(z)):
        x, y = a[k][m[k]][::50], b[k][m[k]][::50]; x, y = x - x.mean(), y - y.mean(); sl.append(float((x * y).sum() / (x * x).sum()))
    step = (b - a)[m][::500]
    print(f"{n} layers, {len(z)} views: {t:.1f}s", {k: round(v, 1) for k, v in i.items()}, f"depth range kept: median {sorted(sl)[len(sl) // 2]:.2f}, worst {min(sl):.2f}..{max(sl):.2f}; scale spread p5 {float(step.quantile(.05)):.2f} p95 {float(step.quantile(.95)):.2f}", flush=True)
