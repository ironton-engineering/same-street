"""What stops the fast painter from painting a split screen? Turn size against hole fill."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.imagine import Imaginer, Painter
from neural.memory import Memory, look_pose
from bench.exp06_scenes import STREET, SIDE
OUT = ROOT / "bench/out/exp07"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280
m = Memory.load(ROOT / "bench/out/mem_two"); K = m.frames[0].K.cpu().numpy(); two = list(m.frames)
I = Imaginer(m, K, H, W, painter=Painter(fast=True)); rows = []
for yaw in (45, 25):
    for name, kw in (("grey", {}), ("spread", dict(fill="spread")), ("pins only", dict(show=False, instruct=False))):
        m.frames = list(two); pair = []
        for seed in (1, 2):
            m.frames = list(two)
            o = I.look(look_pose((0, 0, 1.65), yaw), SIDE, seed=seed, **kw)
            print(f"yaw {yaw} {name} seed {seed}: missing {o['missing']:.2f} paint {o['paint_s']:.2f}s scale {o['scale']:.3f} resid {o['resid_pct']:.2f}%", flush=True)
            pair.append(o["new"])
        rows.append(torch.cat([o["shown"], *pair], 1))
Image.fromarray(torch.cat(rows, 0)[::3, ::3].cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
