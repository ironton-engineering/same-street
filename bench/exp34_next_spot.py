"""A first spot that is whole, then four ways to paint the next one 8 m on. python bench/exp34_next_spot.py <photo> <scene.txt> <out folder>"""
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
with gpu_lock(), torch.no_grad():
    judge = None
    if (ROOT / "eval/weights/broken.pt").exists():
        from eval.broken import Broken
        judge = Broken().pano
    rgb = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda(); L = Lifter(); K = L(rgb)["K"].cpu().numpy(); mem = Memory(); S = Spots(Imaginer(mem, K, H, W, painter=Painter(fast=True), lifter=L), print, judge)
    tell = lambda n, o: print(n, {k: round(v, 1) if isinstance(v, float) else v for k, v in o.items() if k not in ("plan", "pano", "torn")}, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    o = S.first(rgb, (*p0, 1.65), yaw0, SC); tell("first", o); save(o["plan"], "plan_0.jpg"); save(o["pano"], "pano_0.jpg"); mem.save(out / "mem_0")
    way = yaw0 + min(o["ways"][:2], key=lambda a: abs((a + 180) % 360 - 180)); (out / "way.txt").write_text(str(way)); p1 = p0 + 8 * look_pose((0, 0, 0), way)[:2, 2]
    save(S.turned(o["plan"], way - yaw0), "plan_0_turned.jpg")
    for n, kw in dict(old=dict(sure=.05, like=False), sure=dict(like=False), like=dict(sure=.05), both=dict()).items():
        q = S.along((*p1, 1.65), way, SC, seed=1, store=False, **kw); tell(n, q); save(q["torn"], f"torn_{n}.jpg"); save(q["plan"], f"plan_{n}.jpg")
