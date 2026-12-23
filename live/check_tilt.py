"""Is the ground level? Fits a plane to the road in each stored picture. Args: street folders"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from live.gpu import gpu_lock
from neural.memory import Memory, pixel_rays
with gpu_lock(), torch.no_grad():
    for s in sys.argv[1:]:
        m = Memory.load(Path(s) / "mem"); print(s)
        for i, f in enumerate(m.frames[:12]):
            h, w = f.depth.shape; ray = pixel_rays(f.K, h, w); p = f.c2w[:3, 3] + f.depth[..., None] * (ray @ f.c2w[:3, :3].T)
            ok = torch.isfinite(f.depth) & (f.depth < 25); ok[:h // 2] = False; q = p[ok]; q = q[torch.randperm(len(q), device="cuda")[:20000]]
            tri = q[torch.randint(len(q), (4000, 3), device="cuda")]; n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9); n = n * n[:, 2:].sign()
            d = (n * tri[:, 0]).sum(-1); hit = ((q @ n.T - d).abs() < .06).float().mean(0) * (n[:, 2] > .85); k = int(hit.argmax()); n, d = n[k], d[k]
            fwd, right = f.c2w[:3, 2], f.c2w[:3, 0]; pitch = float(torch.rad2deg(torch.asin(-(n @ fwd) * 1.0))) + float(torch.rad2deg(torch.asin(fwd[2]))) ; roll = float(torch.rad2deg(torch.asin(n @ right)))
            eye = float(f.c2w[:3, 3] @ n - d); yaw = float(torch.rad2deg(torch.atan2(fwd[1], fwd[0])))
            print(f"  picture {i:2d} yaw {yaw:+5.0f}: ground drops {pitch:+5.1f} deg ahead, tilts {roll:+5.1f} deg sideways, eye {eye:.2f} m above it, {100 * float(hit[k]):.0f}% of the lower half fits")
