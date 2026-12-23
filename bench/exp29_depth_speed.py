"""How fast can depth be read from a finished frame before it changes? Compared with the full setting on frames of a saved walk.
python bench/exp29_depth_speed.py <film dir>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from live.gpu import gpu_lock
from neural.lift import Lifter
fr = [np.load(p)["rgb"] for p in sorted(Path(sys.argv[1]).glob("kf_*.npz"))[4::12]]
with gpu_lock(), torch.no_grad():
    L = Lifter(); m = L.model; pics = [torch.from_numpy(f).cuda().permute(2, 0, 1).float() / 255 for f in fr]; ref = None; fov = 60.
    print("tokens", m.num_tokens_range, len(pics), "frames")
    for name, kw in (("level 9, 3 refine (now)", {}), ("same, fp16", dict(use_fp16=True)), ("fp16, 1 refine", dict(use_fp16=True, refine_steps=1)), ("fp16, 0 refine", dict(use_fp16=True, refine_steps=0)),
                     ("fp16, level 5, 1 refine", dict(use_fp16=True, resolution_level=5, refine_steps=1)), ("fp16, level 5, 0 refine", dict(use_fp16=True, resolution_level=5, refine_steps=0)), ("fp16, level 2, 0 refine", dict(use_fp16=True, resolution_level=2, refine_steps=0))):
        m.infer(pics[0], fov_x=fov, **kw); torch.cuda.synchronize(); t = time.perf_counter(); o = [m.infer(p, fov_x=fov, **kw) for p in pics]; torch.cuda.synchronize(); dt = (time.perf_counter() - t) / len(pics) * 1000
        z = [torch.where(x["mask"].bool(), x["depth"].float(), torch.inf) for x in o]; ref = ref or z; e, sky, edge = [], [], []
        for a, b in zip(ref, z):
            ok = torch.isfinite(a) & torch.isfinite(b); r = torch.log(b[ok] / a[ok]); r = (r - r.median()).abs(); e.append([float(torch.quantile(r[::7], q)) for q in (.5, .9)]); sky.append(float((torch.isfinite(a) != torch.isfinite(b)).float().mean()))
        print(f"{name}: {dt:.0f} ms; relative depth differs by {np.mean([x[0] for x in e]) * 100:.1f}% median, {np.mean([x[1] for x in e]) * 100:.1f}% p90; sky mask differs on {np.mean(sky) * 100:.1f}%", flush=True)
