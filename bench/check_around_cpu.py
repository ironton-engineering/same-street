"""The shared depth on a real panorama, without the GPU: takes the views a finished spot stored, solves them again and shows the street from further on.
CUDA_VISIBLE_DEVICES= python bench/check_around_cpu.py <mem folder> <panorama.jpg> <heading> <way> <out folder> [metres ...] [threads=12]
-> dist.npy, uprights.jpg (what was taken for a palm or a post), at_08.jpg ... (whole circles) and views_08.jpg ... (normal pictures, sprint/views.py)."""
import subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.around import directions, whole
from neural.memory import pixel_rays
arg = [a for a in sys.argv[1:] if "=" not in a]; opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a); torch.set_num_threads(int(opt.get("threads", 12)))
mem, pano, head, way, out = arg[0], arg[1], float(arg[2]), float(arg[3]), Path(arg[4]); steps = [float(v) for v in arg[5:]] or [4., 8.]; out.mkdir(parents=True, exist_ok=True)
z, n, C = [], [], []
for p in sorted(Path(mem).glob("kf_*.npz"))[:28]:
    d = np.load(p); K = torch.from_numpy(d["K"]).float(); c = torch.from_numpy(d["c2w"]).float(); t = torch.from_numpy(d["depth"]).float(); h, w = t.shape
    q = torch.where(torch.isfinite(t), t, torch.nan)[..., None] * pixel_rays(K, h, w); a = torch.zeros(h, w, 3); b = torch.zeros(h, w, 3); s = 4
    a[:, s:-s], b[s:-s] = q[:, 2 * s:] - q[:, :-2 * s], q[2 * s:] - q[:-2 * s]
    n.append(torch.nn.functional.normalize(torch.nan_to_num(torch.linalg.cross(a, b, dim=-1)), dim=-1)); z.append(t); C.append(c)
z, n, C = torch.stack(z), torch.stack(n), torch.stack(C); C[:, :3, 3] -= C[0, :3, 3].clone(); t0 = time.time()
rgb = torch.from_numpy(np.asarray(Image.open(pano).convert("RGB"))).float() / 255; H, W = rgb.shape[:2]; D = directions(H, W, head, 120., "cpu")
if "old" in opt: dist = torch.from_numpy(np.load(out / "dist.npy"))
else:
    dist, info = whole(z, n, C, K, head, 1.65, h=H, w=W); foot = info.pop("foot"); stand = info.pop("stand")
    print({k: round(v, 3) for k, v in info.items()}, f"{time.time() - t0:.0f} s", flush=True); np.save(out / "dist.npy", dist.numpy())
    print("uprights (degrees left of heading, metres, foot width, top):", [(round(180 - c / W * 360), round(r, 1), round(v, 2), round(t, 1)) for c, r, v, t in sorted(stand, key=lambda q: q[1])])
    pic = rgb.clone(); m = torch.isfinite(foot); pic[m] = pic[m] * .4 + torch.tensor([1., 0., .6]) * .6; Image.fromarray((pic[::4, ::4] * 255).byte().numpy()).save(out / "uprights.jpg", quality=88)

def go(far, h=960, w=2880):
    """Every pixel of the panorama moved to where it is seen from `far` metres down the street; nearest wins."""
    a = np.radians(way); p = dist[..., None] * D - torch.tensor([np.cos(a) * far, np.sin(a) * far, 0.]).float(); r = p.norm(dim=-1); ok = torch.isfinite(r)
    u = ((((np.radians(way) - torch.atan2(p[..., 1], p[..., 0])) / (2 * np.pi) + .5) % 1) * w).long().clamp(0, w - 1); v = ((.5 - torch.asin((p[..., 2] / r).clamp(-1, 1)) / np.radians(120.)) * h).long(); ok &= (v >= 0) & (v < h)
    i, q, c = (v * w + u)[ok], r[ok], rgb[ok]; o = torch.argsort(q, descending=True); img = torch.full((h * w, 3), .5); img[i[o]] = c[o]; return img.view(h, w, 3)
for s in steps:
    f = out / f"at_{s:02.0f}.jpg"; Image.fromarray((go(s) * 255).byte().numpy()).save(f, quality=90); subprocess.run([sys.executable, str(ROOT / "sprint/views.py"), str(f), str(out / f"views_{s:02.0f}.jpg")], check=True)
