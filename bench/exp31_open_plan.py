"""Can one 360 plan hold a street that runs on both ways? Paints several and measures how far one can see along the street in each.
python bench/exp31_open_plan.py <photo> <scene.txt> <heading of the street, from the photo's> <out folder> [seeds]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.level import camera_tilt
from live.plan360 import PLAIN, Plan, paint_round, seen_from
from neural.imagine import Painter, _erode
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.station import EMPTY, _seam
photo, SC, turn, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), Path(sys.argv[4]); seeds = int((sys.argv[5:] or [6])[0]); out.mkdir(parents=True, exist_ok=True)
RUNS = "The same avenue passes straight through this spot: in one direction it runs away to a far vanishing point, and in the exact opposite direction it also runs away to a far vanishing point, with rows of buildings, pavements and palms along both sides. "
pos, yaw0, H, W = (0., -20., 1.65), 90., 704, 1280
with gpu_lock(), torch.no_grad():
    rgb = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda(); L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy(); fov = float(2 * np.degrees(np.arctan(W / 2 / K[0, 0])))
    P = Painter(fast=True); P.encode([PLAIN + SC, PLAIN + RUNS + SC, EMPTY]); P.load(); tilt = camera_tilt(g["depth"], g["K"])[0]; mem = Memory(); mem.add(rgb, torch.full((H, W), 10., device="cuda"), look_pose(pos, yaw0, tilt), K, sky=False)
    img, known, _ = seen_from(mem, pos, yaw0, 960, 2880, 120.); rows = []
    for name, text in (("plain", PLAIN + SC), ("runs on", PLAIN + RUNS + SC)):
        for s in range(seeds):
            t = time.time(); b = paint_round(P, img, _erode(known, 2), text, s); t = time.time() - t; pl = Plan(b, yaw0, pos, 120.); see = []
            for y in (yaw0 + turn, yaw0 + turn + 180):
                z = L((pl.guide(look_pose(pos, y), K, H, W) * 255).byte(), fov)["depth"]; z = z * (1.65 / 1.65); m = z[H // 2 - 40:H // 2 + 20, W // 2 - 160:W // 2 + 160]; see.append(float(torch.where(torch.isfinite(m), m, 300.).median()))
            print(f"{name:8s} seed {s}: seam {_seam(b, known):.2f}, sees {see[0]:.0f} m ahead, {see[1]:.0f} m behind, {t:.1f} s", flush=True)
            im = Image.fromarray((b * 255).byte().cpu().numpy()).resize((1200, 400), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), f"{name} {s}: seam {_seam(b, known):.2f} ahead {see[0]:.0f} behind {see[1]:.0f}", fill=(255, 0, 0)); rows.append(np.asarray(im))
    n = len(rows) // 2; Image.fromarray(np.hstack([np.vstack(rows[:n]), np.vstack(rows[n:])])).save(out / "plans.jpg", quality=88)
