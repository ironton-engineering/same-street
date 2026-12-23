"""Keeps what the depth model says about a simulated street, so that solving can be tried again and again without it.
neural/.venv/bin/python bench/sim_views.py <scene> ...   -> sim/out/<scene>/views.pt (raw depth and normals of every view of a spot)
A path to a panorama works too: <panorama.jpg>  -> <panorama>.views.pt next to it."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.lift import Lifter
from neural.memory import look_pose
from live.plan360 import Plan
H, W = 704, 1280; f = W / 2 / np.tan(np.radians(37.5)); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)
if __name__ == "__main__":
    from neural.spot import Spots
    with gpu_lock(), torch.no_grad():
        L = Lifter()
        for name in sys.argv[1:]:
            real = name.endswith(".jpg"); to = Path(name).with_suffix(".views.pt") if real else ROOT / f"sim/out/{name}/views.pt"
            pano = torch.from_numpy(np.asarray(Image.open(name if real else ROOT / f"sim/out/{name}/spot_000.0.png").convert("RGB")).copy()).cuda().float() / 255; P = Plan(pano, 0.0, (0, 0, 1.65), 120.0); z, n, c = [], [], []
            for a, p in Spots.rings(K, H):
                C = look_pose((0, 0, 1.65), a, p); g = L((P.guide(C, K, H, W) * 255 + .5).clamp(0, 255).byte(), 75.0); z.append(g["depth"].half().cpu()); n.append(g["normal"].half().cpu()); c.append(torch.as_tensor(C, dtype=torch.float32))
            from types import SimpleNamespace
            im = SimpleNamespace(lifter=L, h=H, w=W, mem=SimpleNamespace(_t=lambda x: torch.as_tensor(x, dtype=torch.float32, device="cuda")))
            wide = [tuple(t.cpu() for t in v) for v in Spots.wide(SimpleNamespace(im=im), pano, (0, 0, 1.65), 0.0)]
            torch.save({"wide": wide, "z": torch.stack(z), "normal": torch.stack(n), "cams": torch.stack(c), "K": torch.from_numpy(K)}, to); print(name, len(z), "views")
