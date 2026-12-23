"""Which stored pictures make up a view: python bench/exp20_trace.py <mem> <heading> <metres> <yaw> <out.jpg>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.memory import Memory, look_pose, fill_holes
mem = Memory.load(sys.argv[1]); h, s, y = (float(v) for v in sys.argv[2:5]); K = mem.frames[0].K; d = look_pose((0, 0, 0), h)[:2, 2]
r = mem.render(look_pose((d[0] * s, -20 + d[1] * s, 1.65), y), K, 704, 1280)
u8 = lambda x: (x * 255).clamp(0, 255).byte().cpu().numpy()[::2, ::2]
g = lambda x: u8(torch.nan_to_num(x, nan=0, posinf=0)[..., None].expand(-1, -1, 3).float())
pal = torch.rand(len(mem.frames) + 1, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(3)); tiles = [u8(fill_holes(r["rgb"], r["known"], r["depth"])), u8(pal[r["src"].long()]), g(r["sharp"]), g((1 / r["depth"]).clamp(0, 1))]
ids, n = r["src"].unique(return_counts=True); top = [int(i) for i in ids[n.argsort(descending=True)] if i >= 0][:4]
for i in ids[n.argsort(descending=True)][:8]:
    m = r["src"] == i; f = mem.frames[int(i)] if i >= 0 else None; yy, xx = torch.nonzero(m, as_tuple=True)
    print(int(i), f"{float(m.float().mean()):.3f}", "sky/none" if f is None else [round(float(v), 1) for v in f.c2w[:3, 3]], "" if f is None else round(float(torch.rad2deg(torch.atan2(f.c2w[1, 2], f.c2w[0, 2]))), 0), f"centre {int(xx.float().mean())},{int(yy.float().mean())} depth {float(r['depth'][m].nanmedian()):.2f} sharp {float(r['sharp'][m].median()):.2f}")
for i in top: tiles += [mem.frames[i].rgb.cpu().numpy()[::2, ::2], g((1 / mem.frames[i].depth).clamp(0, 1) * mem.frames[i].own)]
Image.fromarray(np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, 12, 4)])).save(sys.argv[5], quality=90)
