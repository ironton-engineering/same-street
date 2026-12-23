"""The dome on an existing memory: python bench/exp19_sky.py <mem> <out folder>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.memory import Memory, look_pose, fill_holes
mem = Memory.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); K = mem.frames[0].K
torch.cuda.synchronize(); t = time.time(); mem.sky.settle(); torch.cuda.synchronize(); print(f"settle {1e3 * (time.time() - t):.0f} ms; settled share {float((mem.sky.have > 127).float().mean()):.2f}; {mem.sky.bytes() / 2**20:.0f} MiB")
Image.fromarray(mem.sky.rgb.cpu().numpy()[::4, ::4]).save(out / "dome.png")
Image.fromarray((torch.where((mem.sky.have > 127)[..., None], mem.sky.rgb, 0)).cpu().numpy()[::4, ::4]).save(out / "dome_settled.png")
rows = []
for s in (0, 5, 10):
    d = look_pose((0, 0, 0), 200)[:2, 2]; row = []
    for y in (200, 90, 0):
        r = mem.render(look_pose((d[0] * s, -20 + d[1] * s, 1.65), y), K, 704, 1280); row.append((fill_holes(r["rgb"], r["known"], r["depth"]) * 255).clamp(0, 255).byte().cpu().numpy()[::2, ::2])
    rows.append(np.hstack(row))
Image.fromarray(np.vstack(rows)).save(out / "views.jpg", quality=92)
ts = []
for i in range(30):
    torch.cuda.synchronize(); t = time.time(); mem.render(look_pose((0, -20, 1.65), 12 * i), K, 704, 1280); torch.cuda.synchronize(); ts.append(time.time() - t)
print(f"render {1e3 * np.mean(ts[3:]):.1f} ms with {len(mem.frames)} pictures")
mem.save(out / "m"); b = Memory.load(out / "m"); p = look_pose((1, -19, 1.65), 60)
print("reload difference:", float((mem.render(p, K, 704, 1280)["rgb"] - b.render(p, K, 704, 1280)["rgb"]).abs().max()))
