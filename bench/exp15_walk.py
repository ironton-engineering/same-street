"""Walk down the street and back. Paint only what is new or too coarse. Is the shop the same on return?"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, lpips, imageio.v2 as iio
import torch.nn.functional as F
from PIL import Image
from live.plan360 import PLAIN, plan
from neural.imagine import SHARPEN, SPREAD, Imaginer, Painter
from neural.memory import Memory, look_pose, fill_holes
OUT = ROOT / "bench/out/exp15"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280; far = float(sys.argv[1]) if len(sys.argv) > 1 else 15.; HEAD = 40.
SC = ("A wet asphalt town street with tram tracks and yorkstone pavements in a small northern English mill town, dark red brick terraces and small shops, "
      "overhead tram wires, heavy overcast sky, light drizzle, muted natural colours. Unedited documentary photograph.")
mem = Memory.load(ROOT / "bench/out/exp13/mem_0"); K = mem.frames[0].K.cpu().numpy(); start = np.array([0, -20, 1.65])
P = Painter(fast=True); P.encode([PLAIN + SC, SHARPEN + SC, SPREAD + SC]); P.load(); I = Imaginer(mem, K, H, W, painter=P)
d = look_pose((0, 0, 0), HEAD)[:2, 2]; at = lambda s: (float(start[0] + d[0] * s), float(start[1] + d[1] * s), 1.65)
view = lambda c: (lambda r: (fill_holes(r["rgb"], r["known"], r["depth"]), r))(mem.render(c, K, H, W))
home = [look_pose(at(0), 90), look_pose(at(0), HEAD), look_pose(at(0), 180)]
before = [view(c)[0] for c in home]; n0 = len(mem.frames); t0 = time.time(); pl, busy = None, 0.
def cover(s, yaws, tag):
    global pl, busy
    for y in yaws:
        c = look_pose(at(s), y); r = mem.render(c, K, H, W); hole = float((~r["known"]).float().mean())
        g = None
        if hole > .06:
            if pl is None or np.hypot(*(pl.pos[:2] - np.array(at(s)[:2]))) > 5:
                t = time.time(); pl = plan(P, mem, at(s), HEAD, SC, seed=len(mem.frames)); busy += time.time() - t; print(f"  {s:4.1f} m: new plan {time.time() - t:.1f}s", flush=True)
            g = pl.guide(c, K, H, W)
        o = I.look(c, SC, seed=len(mem.frames), guide=g, enough=.05)
        if o["painted"]:
            busy += o["seconds"]
            print(f"  {tag} {s:4.1f} m yaw {y:4.0f}: repaint {o['missing']:.2f} (unseen {o['unseen']:.2f}) {o['seconds']:.1f}s scale {o['scale']:.3f} ruler {o['ruler'] or 0:.3f} resid {o['resid_pct'] or 0:.1f}% p90 {o['p90_pct'] or 0:.0f}% rejected {o['ghost']:.2f}{'' if o['trust'] else ' NEW SHAPES NOT STORED'}", flush=True)
for s in np.arange(2.5, far + .1, 2.5): cover(s, (HEAD, HEAD - 40, HEAD + 40), "out")
cover(far, (HEAD + 90, HEAD + 135, HEAD + 180), "turn")
for s in np.arange(far - 2.5, -.1, -2.5): cover(s, (HEAD + 180, HEAD + 140, HEAD - 140), "back")
print(f"{len(mem.frames) - n0} pictures for {2 * far:.0f} m, {busy:.0f}s painting = {2 * far / max(busy, 1e-3):.2f} m/s sustainable, memory {mem.bytes() / 2**30:.2f} GiB, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
net = lpips.LPIPS(net="alex", verbose=False).cuda(); prep = lambda x: x.permute(2, 0, 1)[None] * 2 - 1; rows = []
for c, b, n in zip(home, before, ("shop", "ahead", "behind")):
    a, r = view(c); print(f"home view '{n}': LPIPS before/after {float(net(prep(a), prep(b))):.3f}, mean change {float((a - b).abs().mean()) * 255:.1f}/255, from later pictures {float((r['src'] >= n0).float().mean()):.2f}")
    rows.append(torch.cat([b, a], 1))
Image.fromarray((torch.cat(rows)[::2, ::2] * 255).clamp(0, 255).byte().cpu().numpy()).save(OUT / "home.jpg", quality=90)
mem.save(OUT / "mem")
with iio.get_writer(OUT / "walk.mp4", fps=24, codec="libx264", quality=8, macro_block_size=None) as wr:
    n = int(far / 1.4 * 24)
    path = [(far * i / n, HEAD) for i in range(n)] + [(far, HEAD + 180 * i / 96) for i in range(96)] + [(far * (1 - i / n), HEAD + 180) for i in range(n)] + [(0, HEAD + 180 - 130 * i / 72) for i in range(73)]
    for s, y in path: wr.append_data((view(look_pose(at(s), y))[0] * 255).clamp(0, 255).byte().cpu().numpy())
