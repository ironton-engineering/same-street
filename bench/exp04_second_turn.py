"""The second turn copied the visible half into the hole. Which conditioning stops that?"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, copy
from PIL import Image
from neural.imagine import Imaginer
from neural.lift import Lifter
from neural.memory import Memory, look_pose
OUT = ROOT / "bench/out/exp04"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280
im = Image.open(ROOT / "specs/calder_bend/references/01_tram_street_hardware.png").convert("RGB").resize((W, H), Image.LANCZOS)
rgb = torch.from_numpy(np.asarray(im).copy()).cuda()
STREET = ("Tram Street in a small northern English mill town: a wide wet asphalt street with tram tracks, dark red brick "
          "terraces and shopfronts, yorkstone pavements, overhead tram wires, heavy overcast sky, light drizzle. Unedited documentary photograph.")
L = Lifter(); g = L(rgb); K = g["K"].cpu().numpy()
m = Memory(); m.add(rgb, g["depth"], look_pose((0, 0, 1.65), 90), K)
I = Imaginer(m, K, H, W, lifter=L)
I.look(look_pose((0, 0, 1.65), 60), STREET, seed=3)
m.save(ROOT / "bench/out/mem_two"); base = list(m.frames)
SIDE = STREET + " The right side of the picture shows the brick frontages directly opposite the hardware shop, seen square on from across the road."
rows = []
for name, scene, kw in [("pins only", STREET, dict(show=False, instruct=False)), ("pins only, no cfg boost", STREET, dict(show=False, instruct=False, cfg=2.5)),
                        ("pins only, side prompt", SIDE, dict(show=False, instruct=False)), ("shown, side prompt", SIDE, dict())]:
    m.frames = list(base)
    o = I.look(look_pose((0, 0, 1.65), 25), scene, seed=5, **kw)
    print(f"{name}: missing {o['missing']:.2f} paint {o['paint_s']:.0f}s scale {o['scale']:.3f} resid {o['resid_pct']:.2f}%")
    rows.append(torch.cat([o["shown"], o["new"]], 1))
Image.fromarray(torch.cat(rows, 0)[::2, ::2].cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
