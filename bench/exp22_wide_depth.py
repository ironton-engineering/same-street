"""Do wider views of one spot give depths that agree better? python bench/exp22_wide_depth.py <mem at one spot> <out.jpg>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.lift import Lifter
from neural.memory import Memory, look_pose, fill_holes
from neural.station import solve_depths
mem = Memory.load(sys.argv[1]); L = Lifter(); pos = mem.frames[0].c2w[:3, 3].cpu().numpy(); rows = []
for fov, w, h, step in ((64.6, 1280, 704, 30), (90, 1280, 1024, 45), (90, 1280, 1024, 30), (105, 1280, 1024, 45), (120, 1280, 1024, 45)):
    f = w / 2 / np.tan(np.radians(fov / 2)); K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32); Kt = torch.tensor(K, device="cuda")
    cams, z, t = [], [], 0
    for y in np.arange(0, 360, step):
        c = look_pose(pos, 90 + y); r = mem.render(c, K, h, w, limit=40); u8 = (fill_holes(r["rgb"], r["known"], r["depth"]) * 255).clamp(0, 255).byte()
        torch.cuda.synchronize(); t0 = time.time(); z.append(L(u8, fov)["depth"]); torch.cuda.synchronize(); t += time.time() - t0; cams.append(mem._t(c))
        if y == 0 or (len(z) == 3): rows.append(np.hstack([np.asarray(Image.fromarray(u8.cpu().numpy()).resize((960, int(960 * h / w)))), np.asarray(Image.fromarray(((1 / z[-1]).clamp(0, .25) * 4 * 255).byte().cpu().numpy()).convert("RGB").resize((960, int(960 * h / w))))]))
    _, i = solve_depths(torch.stack(z), torch.stack(cams), Kt, 1.65); print(f"fov {fov} {w}x{h} every {step}: {len(z)} views {t:.1f}s", {k: round(v, 1) for k, v in i.items()}, flush=True)
Image.fromarray(np.vstack(rows)).save(sys.argv[2], quality=88)
