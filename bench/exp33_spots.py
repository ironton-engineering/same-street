"""One panorama per spot, then the next one down the street. python bench/exp33_spots.py <photo> <scene.txt> <out folder> [metres to the next spot ...]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, fill_holes, look_pose
from neural.spot import Spots
photo, SC, out, gaps = sys.argv[1], open(sys.argv[2]).read().strip(), Path(sys.argv[3]), [float(x) for x in sys.argv[4:]] or [8.]; out.mkdir(parents=True, exist_ok=True)
save = lambda x, n: Image.fromarray((x * 255 + .5).clamp(0, 255).byte().cpu().numpy()).save(out / n, quality=92); H, W, p0, yaw0 = 704, 1280, np.array([0., -20.]), 90.
with gpu_lock(), torch.no_grad():
    rgb = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda(); L = Lifter(); K = L(rgb)["K"].cpu().numpy(); mem = Memory(); S = Spots(Imaginer(mem, K, H, W, painter=Painter(fast=True), lifter=L), print)
    tell = lambda o: print({k: round(v, 1) if isinstance(v, float) else v for k, v in o.items() if k not in ("plan", "pano", "torn")}, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    o = S.first(rgb, (*p0, 1.65), yaw0, SC); tell(o); save(o["plan"], "plan_0.jpg"); save(o["pano"], "pano_0.jpg"); mem.save(out / "mem_0"); way = yaw0 + (o["ways"][0] if abs((o["ways"][0] + 180) % 360 - 180) < abs((o["ways"][1] + 180) % 360 - 180) else o["ways"][1])
    d = look_pose((0, 0, 0), way)[:2, 2]; at = lambda s: (*(p0 + d * s), 1.65); s = 0.; print("down the street:", way)
    def show(name, places): save(torch.cat([torch.cat([fill_holes(*(lambda r: (r["rgb"], r["known"], r["depth"]))(mem.render(look_pose(at(a), way + y), K, H, W)))[::2, ::2] for y in (0, 60, 180, 240)], 1) for a in places]), name)
    show("walk_0.jpg", (0, 2, 4, 6, 8))
    for i, g in enumerate(gaps, 1):
        s += g; o = S.along(at(s), way, SC, seed=i); tell(o); [save(o[k], f"{k}_{i}.jpg") for k in ("torn", "plan", "pano")]; show(f"walk_{i}.jpg", (s - g, s - .6 * g, s - .4 * g, s, s + 3)); mem.save(out / f"mem_{i}")
(out / "way.txt").write_text(str(way))
