"""Full turn from one plan (live/plan360.py): every full-size view is one step from the plan, not a link in a chain."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from live.plan360 import PLAIN, plan
from neural.imagine import SHARPEN, Imaginer, Painter
from neural.lift import Lifter, ground_scale
from neural.memory import Memory, look_pose
OUT = ROOT / "bench/out/exp13"; OUT.mkdir(parents=True, exist_ok=True)
H, W, STEP, seed = 704, 1280, 30, int(sys.argv[1]) if len(sys.argv) > 1 else 0
SC = ("A wet asphalt town street with tram tracks and yorkstone pavements in a small northern English mill town, dark red brick terraces and small shops, "
      "overhead tram wires, heavy overcast sky, light drizzle, muted natural colours. Unedited documentary photograph.")
rgb = torch.from_numpy(np.asarray(Image.open(ROOT / "specs/calder_bend/references/01_tram_street_hardware.png").convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy(); mem = Memory(); pos, yaw0 = (0., -20., 1.65), 90.
c0 = look_pose(pos, yaw0); mem.add(rgb, g["depth"] * (ground_scale(g["depth"], g["K"], mem._t(c0), 1.65) or 1), c0, K)
P = Painter(fast=True); P.encode([PLAIN + SC, SHARPEN + SC]); P.load(); I = Imaginer(mem, K, H, W, painter=P, lifter=L)
fine = lambda x: float((x.float() - F.avg_pool2d(F.pad(x.float().permute(2, 0, 1)[None], (2,) * 4, mode="replicate"), 5, 1)[0].permute(1, 2, 0)).abs().mean())
sat = lambda x: float((x.float().amax(-1) - x.float().amin(-1)).mean())
torch.cuda.synchronize(); t = time.time(); pl = plan(P, mem, pos, yaw0, SC, seed=seed); torch.cuda.synchronize()
print(f"plan {tuple(pl.rgb.shape)} {time.time() - t:.1f}s | photo: fine {fine(rgb):.1f} sat {sat(rgb):.0f} std {float(rgb.float().mean(-1).std()):.0f}")
Image.fromarray((pl.rgb * 255).byte().cpu().numpy()).save(OUT / f"plan_{seed}.jpg", quality=92)
t0 = time.time()
for a in [s * STEP * k for k in range(1, 180 // STEP + 1) for s in (-1, 1)][:360 // STEP - 1]:
    c = look_pose(pos, yaw0 + a); o = I.look(c, SC, seed=seed, guide=pl.guide(c, K, H, W))
    if o["painted"]:
        n = o["new"]
        print(f"yaw {a:+4d}: missing {o['missing']:.2f} {o['seconds']:.1f}s scale {o['scale']:.3f} ruler {o['ruler'] or 0:.3f} resid {o['resid_pct'] or 0:.1f}% p90 {o['p90_pct'] or 0:.0f}% | fine {fine(n):.1f} sat {sat(n):.0f} std {float(n.float().mean(-1).std()):.0f}", flush=True)
print(f"full turn: {len(mem.frames)} pictures, {time.time() - t0:.0f}s after the plan, memory {mem.bytes() / 2**20:.0f} MiB"); mem.save(OUT / f"mem_{seed}")
f = W / 2 / np.tan(np.radians(15)); Kp = np.array([[f, 0, W / 2], [0, f, 1000], [0, 0, 1]], np.float32)
strip = []
for k in range(12):
    r = mem.render(look_pose(pos, yaw0 + 180 - 15 - 30 * k), Kp, 2000, W)
    strip.append(F.interpolate(torch.where(r["known"][..., None], r["rgb"], .5).permute(2, 0, 1)[None], scale_factor=.25, mode="area")[0].permute(1, 2, 0))
s = (torch.cat(strip, 1) * 255).byte().cpu().numpy(); n = s.shape[1] // 2
Image.fromarray(np.vstack([s[:, :n], s[:, n:]])).save(OUT / f"pano_{seed}.jpg", quality=92)
