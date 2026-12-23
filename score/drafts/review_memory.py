"""Read-only checks of neural/memory.py on the real exp08 full-turn memory. Writes only to the scratchpad."""
import sys, time, tempfile
from pathlib import Path
ROOT = Path("/home/ironton/coding/same-street"); sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "review"; OUT.mkdir(exist_ok=True)
import numpy as np, torch
from PIL import Image
from neural.memory import Memory, look_pose, pixel_rays
H, W = 704, 1280
m = Memory.load(sys.argv[1]); N = len(m.frames)
K = m.frames[0].K; pos = m.frames[0].c2w[:3, 3].cpu().numpy()
def yaw_of(c): return float(np.degrees(np.arctan2(float(c[1, 2]), float(c[0, 2]))))
yaw0 = yaw_of(m.frames[0].c2w)
rel = lambda y: (y - yaw0 + 180) % 360 - 180
save = lambda r, n: Image.fromarray((torch.where(r["known"][..., None], r["rgb"], .5) * 255).clamp(0, 255).byte().cpu().numpy()).save(OUT / n)
print(f"{N} frames, start pose {pos}, yaw0 {yaw0:.1f}, {m.bytes()/2**20:.0f} MiB")

print("\n[1] floor height per picture (true floor z=0): ground pixels = up-facing points in the lower part of the picture")
for i, f in enumerate(m.frames):
    p = (pixel_rays(f.K, H, W) * torch.where(torch.isfinite(f.depth), f.depth, 0.)[..., None]) @ f.c2w[:3, :3].T + f.c2w[:3, 3]
    n = torch.cross(p[2:, 1:-1] - p[:-2, 1:-1], p[1:-1, 2:] - p[1:-1, :-2], dim=-1); n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    ok = torch.isfinite(f.depth)[1:-1, 1:-1] & (n[..., 2].abs() > .95) & (p[1:-1, 1:-1, 2] < 1.0) & (f.depth[1:-1, 1:-1] < 15)
    z = p[1:-1, 1:-1, 2][ok]
    q = torch.quantile(z[torch.randperm(z.numel(), device=z.device)[:200000]], torch.tensor([.1, .5, .9], device=z.device)).tolist() if z.numel() > 500 else None
    print(f"  kf{i:02d} yaw {rel(yaw_of(f.c2w)):+6.0f} own {float(f.own.float().mean()):.2f} ground px {int(ok.sum()):6d} z p10/50/90 {None if q is None else [round(v, 2) for v in q]}")

print("\n[2] depth agreement between neighbouring pictures where both see the same direction (same centre, so rays coincide)")
def sample(f, dirs):
    c = dirs @ f.c2w[:3, :3]; z = c[..., 2]; u = c[..., 0] / z.clamp(min=1e-4) * f.K[0, 0] + f.K[0, 2]; v = c[..., 1] / z.clamp(min=1e-4) * f.K[1, 1] + f.K[1, 2]
    ok = (z > 1e-3) & (u > 1) & (u < W - 1) & (v > 1) & (v < H - 1)
    iu, iv = u.long().clamp(0, W - 1), v.long().clamp(0, H - 1)
    return torch.where(ok, f.depth[iv, iu] / z.clamp(min=1e-4), torch.nan), f.rgb[iv, iu].float(), ok     # range along the ray
order = sorted(range(N), key=lambda i: rel(yaw_of(m.frames[i].c2w)))
for a, b in zip(order, order[1:] + order[:1]):
    fa, fb = m.frames[a], m.frames[b]
    d = pixel_rays(fa.K, H, W) @ fa.c2w[:3, :3].T; d = d / d.norm(dim=-1, keepdim=True)
    ra, ca, _ = sample(fa, d); rb, cb, ok = sample(fb, d); both = ok & torch.isfinite(ra) & torch.isfinite(rb)
    if both.sum() < 2000: print(f"  kf{a:02d}/kf{b:02d}: no overlap"); continue
    lr = torch.log(rb[both] / ra[both]); sky = (ok & (torch.isfinite(ra) != torch.isfinite(rb))).float().sum() / ok.float().sum()
    print(f"  kf{a:02d}/kf{b:02d} yaw {rel(yaw_of(fa.c2w)):+5.0f}/{rel(yaw_of(fb.c2w)):+5.0f}: median ratio {float(lr.median().exp()):.3f}, |err| p50 {float(lr.abs().median())*100:.1f}% p90 {float(torch.quantile(lr.abs()[torch.randperm(lr.numel(), device=lr.device)[:200000]], .9))*100:.0f}%, colour diff {float((ca-cb).abs().mean(-1)[ok].mean()):.1f}/255, sky mismatch {float(sky)*100:.1f}%")

print("\n[3] candidate limit: limit=16 vs every frame")
worst = []
for pitch in (0, 25, 50):
    for dy in range(0, 360, 15):
        c = look_pose(pos, yaw0 + dy, pitch); a, b = m.render(c, K, H, W), m.render(c, K, H, W, limit=999)
        lost = float((b["known"] & ~a["known"]).float().mean()); both = a["known"] & b["known"]
        diff = float(((a["rgb"] - b["rgb"]).abs().mean(-1) * 255)[both].mean()) if both.any() else 0
        worst.append((lost, diff, pitch, dy, float(b["known"].float().mean())))
print("  worst lost coverage:", [f"{l*100:.1f}% (pitch {p}, yaw +{y}, known {k:.2f})" for l, d, p, y, k in sorted(worst, reverse=True)[:4]])
print("  worst colour change:", [f"{d:.1f}/255 (pitch {p}, yaw +{y})" for l, d, p, y, k in sorted(worst, key=lambda t: -t[1])[:3]])

print("\n[4] step away from the painted spot")
for dist in (0, 1, 2, 4):
    for name, a in (("fwd", yaw0), ("right", yaw0 - 90), ("back", yaw0 + 180)):
        if dist == 0 and name != "fwd": continue
        p = pos + dist * np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0]); kn = []
        for dy in range(0, 360, 45):
            r = m.render(look_pose(p, yaw0 + dy), K, H, W); kn.append(float(r["known"].float().mean()))
            if dist in (2, 4) and dy in (0, 180): save(r, f"step_{name}{dist}_yaw{dy}.png")
        print(f"  {name} {dist} m: known mean {np.mean(kn):.2f}, min {min(kn):.2f}")

print("\n[5] below the street (z = -3.5 + 1.65), nothing painted there: should be ~0 known")
for pitch in (-20, 0, 10, 40, 80):
    for sky in (True, False):
        r = [m.render(look_pose(pos + np.array([0, 0, -3.5]), yaw0 + dy, pitch), K, H, W, allow_sky=sky) for dy in range(0, 360, 45)]
        kn = [float(x["known"].float().mean()) for x in r]; print(f"  pitch {pitch:+d} allow_sky={sky}: known mean {np.mean(kn):.3f} max {max(kn):.3f}")
        if pitch == 10 and sky: save(r[int(np.argmax(kn))], "sewer_up10.png")

print("\n[6] save -> load -> render identical?")
with tempfile.TemporaryDirectory(dir=OUT) as t:
    m.save(t); m2 = Memory.load(t); bad = 0
    for dy in range(0, 360, 30):
        a, b = m.render(look_pose(pos, yaw0 + dy), K, H, W), m2.render(look_pose(pos, yaw0 + dy), K, H, W)
        bad = max(bad, float((a["rgb"] - b["rgb"]).abs().max()), float((a["known"] != b["known"]).float().max()))
    print("  max difference:", bad)

print("\n[7] render time at limit 16")
c = look_pose(pos, yaw0 + 90)
for _ in range(5): m.render(c, K, H, W)
torch.cuda.synchronize(); t = time.time()
for _ in range(30): m.render(c, K, H, W)
torch.cuda.synchronize(); print(f"  {(time.time()-t)/30*1000:.1f} ms")
