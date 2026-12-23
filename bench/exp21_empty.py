"""Take the people out of a reference photo, so none is stored as a statue: python bench/exp21_empty.py <photo> <out folder>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.imagine import Painter
im = Image.open(sys.argv[1]).convert("RGB"); out = Path(sys.argv[2]); H, W = 704, 1280
s = max(W / im.width, H / im.height); im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS); x = (im.width - W) // 2; y = im.height - H
x = torch.from_numpy(np.asarray(im.crop((x, y, x + W, y + H))).copy()).cuda()
P = Painter(fast=True); none = torch.zeros(H, W, dtype=torch.bool, device="cuda")
pr = "Remove every person from this photograph. The pavements, the crossing, the restaurant tables and chairs are empty of people. Keep everything else exactly as it is: buildings, palms, sign, parked cars, shadows, light and framing."
P.encode([pr]); Image.fromarray(x.cpu().numpy()).save(out / "before.png")
for sd in range(3):
    r = P.paint(x, none, pr, seed=sd, show=True); Image.fromarray(r.cpu().numpy()).save(out / f"empty_{sd}.png"); print(sd, "mean change", float((r.float() - x.float()).abs().mean()))
