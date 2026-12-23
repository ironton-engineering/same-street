"""Turn away from the first picture: does the painter continue the place, and does the depth join up?"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.imagine import Imaginer
from neural.lift import Lifter
from neural.memory import Memory, look_pose
OUT = ROOT / "bench/out/exp03"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280
im = Image.open(ROOT / "specs/calder_bend/references/01_tram_street_hardware.png").convert("RGB").resize((W, H), Image.LANCZOS)
rgb = torch.from_numpy(np.asarray(im).copy()).cuda()
STREET = ("Tram Street in a small northern English mill town: a wide wet asphalt street with tram tracks, dark red brick "
          "terraces and shopfronts, yorkstone pavements, overhead tram wires, heavy overcast sky, light drizzle. Unedited documentary photograph.")
L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy()
for ref in (True, False):
    m = Memory(); m.add(rgb, g["depth"], look_pose((0, 0, 1.65), 90), K)
    I = Imaginer(m, K, H, W, lifter=L) if ref else Imaginer(m, K, H, W, painter=I.painter, lifter=L)
    rows = []
    for name, p in [("turn right 30", ((0, 0, 1.65), 60)), ("turn right 60", ((0, 0, 1.65), 30))]:
        o = I.look(look_pose(*p), STREET, seed=3, use_ref=ref)
        print(f"ref={ref} {name}: missing {o['missing']:.2f} paint {o['paint_s']:.0f}s lift {o['lift_s']:.2f}s scale {o['scale']:.3f} resid {o['resid_pct']}% vram {torch.cuda.max_memory_allocated()/2**30:.1f}")
        inv = torch.where(torch.isfinite(o["depth"]), 4 / o["depth"].clamp(min=1), 0).clamp(0, 1)
        rows.append(torch.cat([o["shown"], o["new"], (inv[..., None].expand(-1, -1, 3) * 255).byte()], 1))
    Image.fromarray(torch.cat(rows, 0)[::2, ::2].cpu().numpy()).save(OUT / f"ref_{ref}.jpg", quality=90)
