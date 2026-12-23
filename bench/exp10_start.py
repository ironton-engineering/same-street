"""How much noise lets the guess set the layout but not the detail? The views that failed in exp08."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from neural.imagine import Imaginer, Painter
from neural.memory import Memory, look_pose
OUT = ROOT / "bench/out/exp10"; OUT.mkdir(parents=True, exist_ok=True)
SC = ("Standing in the middle of a wet asphalt town street with tram tracks and yorkstone pavements, small northern English mill town, dark red brick terraces, "
      "overhead tram wires, heavy overcast sky, light drizzle, muted natural colours. Unedited documentary photograph. The street runs away between brick shops and houses.")
m = Memory.load(ROOT / "bench/out/exp08/mem_calder_bend"); allf = list(m.frames); K = m.frames[0].K.cpu().numpy(); pos = m.frames[0].c2w[:3, 3].tolist()
I = Imaginer(m, K, painter=Painter(fast=True)); rows = []
for n, yaw in ((9, 90 - 75), (9, 90 - 90), (10, 90 + 75), (12, 90 + 90)):
    row = []
    for start in (1.0, .95, .9, .85, .75):
        m.frames = allf[:n]
        o = I.look(look_pose(pos, yaw), SC, seed=7, start=start, tries=1)
        print(f"yaw {yaw} start {start}: missing {o['missing']:.2f} {o['seconds']:.2f}s resid {o['resid_pct']:.1f}% p90 {o['p90_pct']:.0f}% split {o['split']:.2f}", flush=True)
        row.append(o["new"])
    rows.append(torch.cat([o["shown"], *row], 1))
Image.fromarray(torch.cat(rows)[::3, ::3].cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
