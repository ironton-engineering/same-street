"""The chain of exp35 again, with one shared depth per spot and a check that it stays the same street.
python bench/exp36_shared_depth.py <first panorama.jpg> <heading> <way> <scene.txt> <photo for the lens> <out folder> [gap m ...], gap 0 = only store and warp"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, fill_holes, look_pose
from neural.spot import PH, PW, Spots, surround
pano, yaw0, way, SC, photo, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), open(sys.argv[4]).read().strip(), sys.argv[5], Path(sys.argv[6]); gaps = [int(g) for g in sys.argv[7:]] or [8, 4]
out.mkdir(parents=True, exist_ok=True); H, W, p0 = 704, 1280, np.array([0., -20.])
save = lambda x, n: Image.fromarray((x * 255 + .5).clamp(0, 255).byte().cpu().numpy()).save(out / n, quality=92)
tell = lambda n, o: print(n, {k: round(v, 1) if isinstance(v, float) else v for k, v in o.items() if k not in ("plan", "pano", "torn", "dist", "firm")}, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
load = lambda p, s=None: torch.from_numpy(np.asarray(Image.open(p).convert("RGB") if s is None else Image.open(p).convert("RGB").resize(s, Image.LANCZOS)).copy()).cuda()
with gpu_lock(), torch.no_grad():
    judge = None
    if (ROOT / "eval/weights/broken.pt").exists():
        from eval.broken import Broken
        judge = Broken().pano
    L = Lifter(); K = L(load(photo, (W, H)))["K"].cpu().numpy(); P = Painter(fast=True); mem = Memory(); im = Imaginer(mem, K, H, W, painter=P, lifter=L); S = Spots(im, print, judge); first = load(pano).float() / 255; d = look_pose((0, 0, 0), way)[:2, 2]
    # everything finished is on disk: run it again after a crash and it goes on from there
    if (out / "mem_0/edits.json").exists():
        mem = Memory.load(out / "mem_0"); print("mem_0 already there", flush=True)
    else:
        t = time.time(); o = S.put(first, (*p0, 1.65), yaw0, SC); tell(f"stored in {time.time() - t:.0f} s", o); mem.save(out / "mem_0")
    for x in (4, 8, 12):
        a, k, _, g = surround(mem, (*(p0 + d * x), 1.65), way, floor=0., firm=.6); a = fill_holes(a, k); save(a, f"warp_{x:02d}.jpg"); save(torch.where(g[..., None], a * .5 + a.new_tensor([0., .5, 0.]), a), f"firm_{x:02d}.jpg")
    for gap in [g for g in gaps if g > 0]:
        mark = out / f"mem_{gap}m_steps.txt"; done = int(mark.read_text()) if mark.exists() else 0
        m = Memory.load(out / (f"mem_{gap}m" if done else "mem_0")); S.im = Imaginer(m, K, H, W, painter=P, lifter=L)
        for i in range(done + 1, 16 // gap + 1):
            q = S.along((*(p0 + d * gap * i), 1.65), way, SC); tell(f"{gap}m steps, at {gap * i} m", q); save(q["plan"], f"{gap}m_at{gap * i:02d}.jpg"); save(q["torn"], f"{gap}m_torn{gap * i:02d}.jpg")
            m.save(out / f"mem_{gap}m"); mark.write_text(str(i))
