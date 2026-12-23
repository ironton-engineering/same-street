"""Photo + a description -> a street memory you can stand in. Claude's exp13 recipe with any photo. Args: photo out_dir "scene" [seed]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from live.gpu import gpu_lock
from live.level import camera_tilt
from live.plan360 import PLAIN, plan
from neural import imagine
from neural.lift import Lifter, ground_scale
from neural.memory import Memory, look_pose
imagine.EMB_CACHE = ROOT / "live/out/prompt_cache"
photo, out, SC, seed = sys.argv[1], Path(sys.argv[2]), sys.argv[3], 0
out.mkdir(parents=True, exist_ok=True); H, W, STEP, pos, yaw0 = 704, 1280, 30, (0., -20., 1.65), 90.
with gpu_lock():
    rgb = torch.from_numpy(np.asarray(ImageOps.fit(Image.open(photo).convert("RGB"), (W, H), Image.LANCZOS)).copy()).cuda()
    L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy(); mem = Memory(); tilt, roll, flat = camera_tilt(g["depth"], g["K"]); LEVEL = "--as-is" not in sys.argv; c0 = look_pose(pos, yaw0, tilt if LEVEL else 0.)
    print(f"camera pointed {tilt:+.1f} deg up, rolled {roll:+.1f}, from {flat:.0%} of the lower half; corrected: {LEVEL}")
    sc = ground_scale(g["depth"], g["K"], mem._t(c0), 1.65); mem.add(rgb, g["depth"] * (sc or 1), c0, K)
    print(f"photo: scale {sc}, field of view {2 * np.degrees(np.arctan(W / 2 / K[0, 0])):.0f} deg", flush=True)
    P = imagine.Painter(fast=True); P.encode([PLAIN + SC, imagine.SHARPEN + SC]); P.load(); I = imagine.Imaginer(mem, K, H, W, painter=P, lifter=L)
    t = time.time(); pl = plan(P, mem, pos, yaw0, SC, seed=seed); torch.cuda.synchronize(); print(f"plan {time.time() - t:.1f}s", flush=True)
    Image.fromarray((pl.rgb * 255).byte().cpu().numpy()).save(out / "plan.jpg", quality=92); t = time.time()
    # The plan paints its own sky, so the photo gives its sky up and gets it repainted from the plan. Otherwise it ends in a straight line.
    f0 = mem.frames[0]; mem.frames = []; mem.add(rgb, f0.depth, c0, K, own=~imagine._dilate(torch.isinf(f0.depth), 2))
    for a in [0] + [s * STEP * k for k in range(1, 180 // STEP + 1) for s in (-1, 1)][:360 // STEP - 1]:
        c = c0 if a == 0 else look_pose(pos, yaw0 + a); o = I.look(c, SC, seed=seed, guide=pl.guide(c, K, H, W))
        if o["painted"]: print(f"yaw {a:+4d}: missing {o['missing']:.2f} scale {o['scale']:.3f} ruler {o['ruler'] or 0:.3f} p90 {o['p90_pct'] or 0:.0f}%", flush=True)
    print(f"{len(mem.frames)} pictures {time.time() - t:.0f}s after the plan"); mem.save(out / "mem"); (out / "scene.txt").write_text(SC)
    f = W / 2 / np.tan(np.radians(15)); Kp = np.array([[f, 0, W / 2], [0, f, 1000], [0, 0, 1]], np.float32); strip = []
    for k in range(12):
        r = mem.render(look_pose(pos, yaw0 + 165 - 30 * k), Kp, 2000, W)
        strip.append(F.interpolate(torch.where(r["known"][..., None], r["rgb"], .5).permute(2, 0, 1)[None], scale_factor=.25, mode="area")[0].permute(1, 2, 0))
    s = (torch.cat(strip, 1) * 255).byte().cpu().numpy(); n = s.shape[1] // 2
    Image.fromarray(np.vstack([s[:, :n], s[:, n:]])).save(out / "pano.jpg", quality=92)
