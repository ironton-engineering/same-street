"""Lift one picture, move the camera, look at the holes. No model paints anything here."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.lift import Lifter
from neural.memory import Memory, look_pose
OUT = ROOT / "bench/out/exp02"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280
im = Image.open(ROOT / "specs/calder_bend/references/01_tram_street_hardware.png").convert("RGB").resize((W, H), Image.LANCZOS)
rgb = torch.from_numpy(np.asarray(im).copy()).cuda()
L = Lifter(); L(rgb); torch.cuda.synchronize(); t = time.time(); g = L(rgb); torch.cuda.synchronize()
K = g["K"].cpu().numpy(); fov = 2 * np.degrees(np.arctan(W / 2 / K[0, 0]))
d = g["depth"]; print(f"lift {1e3*(time.time()-t):.0f} ms, fov_x {fov:.1f}, depth {d[torch.isfinite(d)].min():.2f}..{d[torch.isfinite(d)].max():.1f} m, sky {float((~torch.isfinite(d)).float().mean()):.2f}")
n = g["normal"]; print("normals", None if n is None else n.shape)
# Floor: bottom-centre pixels
c2w = look_pose((0, 0, 1.65), 90)
ray = (torch.tensor([[W/2, H-20.5]]).cuda() - torch.tensor([K[0,2], K[1,2]]).cuda()) / torch.tensor([K[0,0], K[1,1]]).cuda()
print("eye height implied by floor pixel:", float(ray[0,1] * d[H-21, W//2]))
m = Memory(); m.add(rgb, d, c2w, K)
print("tris", m.frames[0].mesh[3].shape[0], "MB", m.bytes() / 1e6)
rows = []
for name, p in {"same": ((0,0,1.65),90), "right1m": ((1,0,1.65),90), "fwd2m": ((0,2,1.65),90), "turn30": ((0,0,1.65),60), "fwd3turn-20": ((-1,3,1.65),100)}.items():
    c = look_pose(*p); m.render(c, K, H, W); torch.cuda.synchronize(); t = time.time(); r = m.render(c, K, H, W); torch.cuda.synchronize()
    print(name, f"render {1e3*(time.time()-t):.1f} ms known {float(r['known'].float().mean()):.3f} sharp>.5 {float((r['sharp']>.5).float().mean()):.3f}")
    v = torch.where(r["known"][..., None], r["rgb"], torch.tensor([1., 0, 1]).cuda())
    rows.append((v * 255).byte()[::2, ::2])
print("psnr same", float(-10 * torch.log10(((rows[0].float() - rgb[::2, ::2].float()) / 255).pow(2).mean())))
rows.append(torch.zeros_like(rows[0]))
Image.fromarray(torch.cat([torch.cat(rows[:3], 1), torch.cat(rows[3:], 1)], 0).cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
