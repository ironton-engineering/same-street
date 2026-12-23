"""A whole spot as one picture: plan, tidy, enlarge. python bench/exp32_one_picture.py <photo> <scene.txt> <out folder> <plan seed>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from live.level import camera_tilt
from live.plan360 import PLAIN, Plan, paint_round, seen_from
from neural.imagine import Painter, _erode
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.pano import ENLARGE, TIDY, enlarge, redraw
photo, SC, out, seed = sys.argv[1], open(sys.argv[2]).read().strip(), Path(sys.argv[3]), int(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
pos, yaw0, H, W = (0., -20., 1.65), 90., 704, 1280; RUNS = "The same avenue passes straight through this spot: in one direction it runs away to a far vanishing point, and in the exact opposite direction it also runs away to a far vanishing point, with rows of buildings, pavements and palms along both sides. "
save = lambda x, n: Image.fromarray((x * 255 + .5).clamp(0, 255).byte().cpu().numpy()).save(out / n, quality=93)
with gpu_lock(), torch.no_grad():
    rgb = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda(); L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy()
    P = Painter(fast=True); P.encode([PLAIN + RUNS + SC, TIDY + SC, ENLARGE]); P.load(); tilt = camera_tilt(g["depth"], g["K"])[0]; mem = Memory(); mem.add(rgb, torch.full((H, W), 10., device="cuda"), look_pose(pos, yaw0, tilt), K, sky=False)
    img, known, _ = seen_from(mem, pos, yaw0, 960, 2880, 120.); b = paint_round(P, img, _erode(known, 2), PLAIN + RUNS + SC, seed); save(b, "1_plan.jpg")
    t = time.time(); b = redraw(P, b, TIDY + SC, start=1.0, seed=seed, win=(60, 180)); print(f"tidy {time.time() - t:.1f} s"); save(b, "2_tidy.jpg")
    for s in (0.5, 0.7, 0.9):
        t = time.time(); x = enlarge(P, b, 2, s, seed); print(f"enlarge from {s}: {time.time() - t:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True); save(x, f"3_big_{s}.jpg")
        v = [Plan(x, yaw0, pos, 120.).guide(look_pose(pos, yaw0 + a, p), K, H, W) for a, p in ((0, 0), (-50, 0), (95, 0), (180, 20))]; save(torch.cat([torch.cat(v[:2], 1), torch.cat(v[2:], 1)]), f"4_views_{s}.jpg")
