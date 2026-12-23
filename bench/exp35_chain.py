"""Spots in a row down the street: does each stay whole, and is it still the same street? python bench/exp35_chain.py <photo> <scene.txt> <out folder>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.spot import Spots
photo, SC, out = sys.argv[1], open(sys.argv[2]).read().strip(), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); H, W, p0, yaw0 = 704, 1280, np.array([0., -20.]), 90.
save = lambda x, n: Image.fromarray((x * 255 + .5).clamp(0, 255).byte().cpu().numpy()).save(out / n, quality=92)
tell = lambda n, o: print(n, {k: round(v, 1) if isinstance(v, float) else v for k, v in o.items() if k not in ("plan", "pano", "torn")}, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
with gpu_lock(), torch.no_grad():
    rgb = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda(); L = Lifter(); K = L(rgb)["K"].cpu().numpy(); mem = Memory(); P = Painter(fast=True); S = Spots(Imaginer(mem, K, H, W, painter=P, lifter=L), print)
    o = S.first(rgb, (*p0, 1.65), yaw0, SC); tell("first", o); save(o["pano"], "pano_0.jpg"); mem.save(out / "mem_0"); first = o["pano"]
    way = yaw0 + min(o["ways"][:2], key=lambda a: abs((a + 180) % 360 - 180)); (out / "way.txt").write_text(str(way)); d = look_pose((0, 0, 0), way)[:2, 2]
    for name, gap, passes, sure in (("8m_1", 8, 1, .35), ("8m_2", 8, 2, .35), ("4m_1", 4, 1, .35), ("4m_2", 4, 2, .35), ("4m_2_strict", 4, 2, .55)):
        m = Memory.load(out / "mem_0"); S = Spots(Imaginer(m, K, H, W, painter=P, lifter=L), print); S.made = [((*p0, 1.65), yaw0, first)]
        for i in range(1, 16 // gap + 1):
            q = S.along((*(p0 + d * gap * i), 1.65), way, SC, seed=i, passes=passes, sure=sure, fine=False); tell(f"{name} at {gap * i} m", q); save(q["plan"], f"{name}_at{gap * i:02d}.jpg"); save(q["torn"], f"{name}_torn{gap * i:02d}.jpg")
        m.save(out / f"mem_{name}")
