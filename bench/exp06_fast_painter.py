"""Klein 4B distilled (4 steps, Apache-2.0) against the 9B base (28 steps, 44-51 s) on the same two turns."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.imagine import Imaginer, Painter
from neural.memory import Memory, look_pose
OUT = ROOT / "bench/out/exp06"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280
STREET = ("Tram Street in a small northern English mill town: a wide wet asphalt street with tram tracks, dark red brick "
          "terraces and shopfronts, yorkstone pavements, overhead tram wires, heavy overcast sky, light drizzle. Unedited documentary photograph.")
SIDE = STREET + " The right side of the picture shows the brick frontages directly opposite the hardware shop, seen square on from across the road."
m = Memory.load(ROOT / "bench/out/mem_two"); K = m.frames[0].K.cpu().numpy(); two = list(m.frames)
P = Painter(fast=True); P.encode([]); I = Imaginer(m, K, H, W, painter=P); rows = []
for steps in (4, 6, 8):
    for yaw, scene, base in ((60, STREET, two[:1]), (25, SIDE, two)):
        m.frames = list(base); torch.cuda.reset_peak_memory_stats()
        o = I.look(look_pose((0, 0, 1.65), yaw), scene, seed=3, steps=steps)
        print(f"steps {steps} yaw {yaw}: missing {o['missing']:.2f} paint {o['paint_s']:.2f}s lift {o['lift_s']:.2f}s scale {o['scale']:.3f} resid {o['resid_pct']:.2f}% peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        rows.append(torch.cat([o["shown"], o["new"]], 1))
Image.fromarray(torch.cat(rows, 0)[::2, ::2].cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
