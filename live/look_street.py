"""Look at a stored street: eight views round the spot, and the ground plan seen from above (10 m grid). Arg: folder"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from neural.memory import Memory, look_pose, pixel_rays
s = Path(sys.argv[1]); out = ROOT / "live/out" / f"look_{s.name}.jpg"
with gpu_lock(), torch.no_grad():
    m = Memory.load(s / "mem"); K = m.frames[0].K; print(len(m.frames), "pictures, field of view", round(float(2 * torch.rad2deg(torch.atan(640 / K[0, 0]))), 1)); v = []; top = torch.zeros(1000, 1000, 3, device="cuda"); z = torch.full((1000, 1000), -9., device="cuda")
    for k in range(8):
        c = look_pose((0, -20, 1.65), 90 - 45 * k); r = m.render(c, K, 704, 1280); im = Image.fromarray((r["rgb"].clamp(0, 1) * 255).byte().cpu().numpy()[::2, ::2]); ImageDraw.Draw(im).text((5, 5), f"yaw {90 - 45 * k}", fill=(255, 0, 0)); v.append(np.asarray(im))
        ct = m._t(c); p = (ct[:3, 3] + r["depth"][..., None] * (pixel_rays(K, 704, 1280) @ ct[:3, :3].T))[r["known"] & torch.isfinite(r["depth"]) & (r["depth"] < 40)]; col = r["rgb"][r["known"] & torch.isfinite(r["depth"]) & (r["depth"] < 40)]
        ok = p[:, 2] < 0.6; p, col = p[ok], col[ok]; x, y = ((p[:, 0] + 25) * 20).long(), ((5 - p[:, 1]) * 20).long(); ok = (x >= 0) & (x < 1000) & (y >= 0) & (y < 1000); top[y[ok], x[ok]] = col[ok]; z[y[ok], x[ok]] = p[ok][:, 2]
    t = Image.fromarray((top.clamp(0, 1) * 255).byte().cpu().numpy()); d = ImageDraw.Draw(t)
    for g in range(-25, 26, 5): d.line([((g + 25) * 20, 0), ((g + 25) * 20, 999)], fill=(255, 0, 0)); d.text(((g + 25) * 20 + 2, 2), f"x{g}", fill=(255, 0, 0)); d.line([(0, (5 - g + -20 + 0) * 20 if False else (25 + g) * 20), (999, (25 + g) * 20)], fill=(255, 0, 0)); d.text((2, (25 + g) * 20 + 2), f"y{5 - (25 + g)}", fill=(255, 0, 0))
    near = z > -5; print("ground height within the map: median", round(float(z[near].median()), 3), "10-90%", [round(float(q), 2) for q in torch.quantile(z[near].float(), torch.tensor([.1, .9], device="cuda"))])
g = np.vstack([np.hstack(v[:4]), np.hstack(v[4:])]); Image.fromarray(g).resize((1600, 440)).save(out, quality=88); t.save(str(out).replace(".jpg", "_top.png"))
