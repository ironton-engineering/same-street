"""How well does the first plan continue the photo? python bench/exp24_first_plan.py <photo> <scene.txt> <out folder>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from neural.imagine import Painter, _erode
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from live.plan360 import PLAIN, paint_round, seen_from
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); scene = open(sys.argv[2]).read().strip()
rgb = torch.from_numpy(np.asarray(Image.open(sys.argv[1]).convert("RGB")).copy()).cuda(); K = Lifter()(rgb)["K"].cpu().numpy(); print("fov", 2 * np.degrees(np.arctan(640 / K[0, 0])))
mem = Memory(); mem.add(rgb, torch.full((704, 1280), 10.0, device="cuda"), look_pose((0, -20, 1.65), 90), K)
UP = "Look high enough to see the tops of the buildings. "
P = Painter(fast=True); P.encode([PLAIN + scene, PLAIN + UP + scene]); P.load()
def seam(x, k):
    """Colour step across the photo's border, against the usual step at that distance inside the photo."""
    a = F.avg_pool2d(x.permute(2, 0, 1)[None], 5, 1, 2)[0]; m = F.max_pool2d(1 - k[None, None].float(), 25, 1, 12)[0, 0] < .5; o = F.max_pool2d(k[None, None].float(), 25, 1, 12)[0, 0] < .5; s = []
    for dy, dx in ((0, 26), (0, -26), (26, 0), (-26, 0)):
        b = torch.roll(a, (dy, dx), (1, 2)); s.append((torch.roll(m, (dy, dx), (0, 1)) & o, (a - b).abs().mean(0)))
    e = torch.cat([d[j] for j, d in s]).mean(); u = torch.stack([d[m].mean() for _, d in s]).mean(); return float(e / u)
rows = []
for tall in (90., 120.):
    img, known, _ = seen_from(mem, (0, -20, 1.65), 90, int(8 * tall), 2880, tall, None, True, 0.1); keep = _erode(known, 2)
    for steps in (4, 8):
        for sd in range(3):
            t = time.time(); b = paint_round(P, img, keep, PLAIN + scene, sd, steps=steps); print(f"tall {tall:.0f} steps {steps} seed {sd}: seam {seam(b, known):.2f} {time.time() - t:.1f}s", flush=True)
            Image.fromarray((b * 255).byte().cpu().numpy()).save(out / f"p{tall:.0f}_{steps}_{sd}.jpg", quality=92)
            c = (b * 255).byte().cpu().numpy()[:, 700:2180]; rows.append((tall, steps, sd, np.asarray(Image.fromarray(c).resize((640, int(640 * c.shape[0] / c.shape[1]))))))
for tall in (90., 120.):
    r = [x[3] for x in rows if x[0] == tall]; Image.fromarray(np.vstack([np.hstack(r[:3]), np.hstack(r[3:])])).save(out / f"sheet_{tall:.0f}.jpg", quality=90)
