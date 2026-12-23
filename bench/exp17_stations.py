"""Walk made of stations: python bench/exp17_stations.py <photo> <scene.txt> <name> [metres] [spacing] [heading offset]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, lpips, imageio.v2 as iio
import torch.nn.functional as F
from PIL import Image
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, look_pose, fill_holes
from neural.station import Stations
photo, scene, name = sys.argv[1:4]; far, gap, turn = (float(v) for v in (sys.argv[4:7] + ["10", "5", "-50"][len(sys.argv) - 4:]))
SEED = int(__import__("os").environ.get("SEED", "0")); OUT = ROOT / f"bench/out/exp17/{name}"; OUT.mkdir(parents=True, exist_ok=True); H, W = 704, 1280; SC = open(scene).read().strip()
START = Path(photo).is_dir()                     # a saved memory instead of a photo: skip the first station
if START: photo = Path(photo); m0 = Memory.load(photo); rgb = m0.frames[0].rgb
else: rgb = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
L = Lifter(); K = m0.frames[0].K.cpu().numpy() if START else L(rgb)["K"].cpu().numpy(); mem = m0 if START else Memory(); P = Painter(fast=True); I = Imaginer(mem, K, H, W, painter=P, lifter=L); S = Stations(I)
UP = eval(__import__('os').environ.get('UP', '()')); yaw0 = 90.; HEAD = yaw0 + turn; d = look_pose((0, 0, 0), HEAD)[:2, 2]; at = lambda s: (float(d[0] * s), float(-20 + d[1] * s), 1.65)
def show(o, tag): print(f"{tag}: {o['new']} pictures in {o['seconds']:.1f}s (plan {o['plan_s']:.1f}s) hole {o['hole']:.2f} " + " ".join(f"{k} {v:.1f}%" for k, v in o.items() if k[-3:] in ("p50", "p90")) + f" rejected {o.get('ghost', 0):.3f}", flush=True)
def pano(s, f):
    fk = W / 2 / np.tan(np.radians(15)); Kp = np.array([[fk, 0, W / 2], [0, fk, 1000], [0, 0, 1]], np.float32); st = []
    for k in range(12):
        r = mem.render(look_pose(at(s), yaw0 + 165 - 30 * k), Kp, 2000, W); st.append(F.interpolate(fill_holes(r["rgb"], r["known"], r["depth"]).permute(2, 0, 1)[None], scale_factor=.25, mode="area")[0].permute(1, 2, 0))
    x = (torch.cat(st, 1) * 255).clamp(0, 255).byte().cpu().numpy(); n = x.shape[1] // 2; Image.fromarray(np.vstack([x[:, :n], x[:, n:]])).save(OUT / f, quality=92)
view = lambda c: (lambda r: (fill_holes(r["rgb"], r["known"], r["depth"]), r))(mem.render(c, K, H, W))
if not START: o = S.build(at(0), yaw0, SC, photo=rgb, up=UP, seed=SEED); show(o, "station 0 m"); print(f"camera tilt {o['tilt']:.1f} deg"); Image.fromarray((o["plan"].rgb * 255).byte().cpu().numpy()).save(OUT / "plan_0.jpg"); mem.save(OUT / "mem_start")
pano(0, "pano_0.jpg")
home = [(n, look_pose(at(0), y)) for n, y in (("shop", yaw0), ("ahead", HEAD), ("behind", yaw0 + 180))]; before = [view(c)[0] for _, c in home]; n0 = len(mem.frames)
t0 = time.time()
for s in np.arange(gap, far + .1, gap): o = S.build(at(s), HEAD, SC, seed=int(s * 10), up=UP); show(o, f"station {s:.0f} m"); "plan" in o and Image.fromarray((o["plan"].rgb * 255).byte().cpu().numpy()).save(OUT / f"plan_{s:.0f}.jpg")
print(f"{len(mem.frames)} pictures; {far:.0f} m of new street in {time.time() - t0:.0f}s = {far / (time.time() - t0):.2f} m/s; memory {mem.bytes() / 2**30:.2f} GiB, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
pano(far, "pano_far.jpg"); net = lpips.LPIPS(net="alex", verbose=False).cuda(); pr = lambda x: x.permute(2, 0, 1)[None] * 2 - 1
for (n, c), b in zip(home, before): a, r = view(c); print(f"home '{n}': LPIPS {float(net(pr(a), pr(b))):.3f}, change {float((a - b).abs().mean()) * 255:.1f}/255, from later pictures {float((r['src'] >= n0).float().mean()):.2f}")
mem.save(OUT / "mem"); n = int(far / 1.4 * 24)
with iio.get_writer(OUT / "walk.mp4", fps=24, codec="libx264", quality=8, macro_block_size=None) as wr:
    for s, y in [(far * i / n, HEAD) for i in range(n)] + [(far, HEAD + 180 * i / 96) for i in range(96)] + [(far * (1 - i / n), HEAD + 180) for i in range(n)] + [(0, HEAD + 180 - (180 + turn) * i / 72) for i in range(73)]:
        wr.append_data((view(look_pose(at(s), y))[0] * 255).clamp(0, 255).byte().cpu().numpy())
