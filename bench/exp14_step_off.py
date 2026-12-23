"""Leave the painted spot without painting anything new: does the lifted geometry hold up?"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from neural.memory import Memory, look_pose, fill_holes
OUT = ROOT / "bench/out/exp14"; OUT.mkdir(parents=True, exist_ok=True)
m = Memory.load(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "bench/out/exp13/mem_0")); K = m.frames[0].K; rows = []
for yaw in (90, 40, -60, 180):
    row = []
    for f, s in ((0, 0), (0, 1.5), (2, 0), (5, 0)):       # forward, sideways, metres
        c = look_pose((0, -20, 1.65), yaw); c[:3, 3] += c[:3, 2] * f + c[:3, 0] * s
        r = m.render(c, K, 704, 1280); row.append(fill_holes(r["rgb"], r["known"], r["depth"]))
        print(f"yaw {yaw} forward {f} side {s}: known {float(r['known'].float().mean()):.3f} sharp>0.5 {float((r['sharp'] > .5).float().mean()):.2f}")
    rows.append(torch.cat(row, 1))
Image.fromarray((torch.cat(rows)[::2, ::2] * 255).clamp(0, 255).byte().cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
