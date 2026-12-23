"""python bench/kf_sheet.py memdir out.jpg [first last]: every keyframe picture with its depth."""
import sys; from pathlib import Path
import numpy as np
from PIL import Image
d, out, *r = sys.argv[1:]; a, b = (int(r[0]), int(r[1])) if r else (0, 999); cells = []
for p in sorted(Path(d).glob("kf_*.npz"))[a:b]:
    z = np.load(p); dep = z["depth"][::4, ::4]
    v = np.where(np.isfinite(dep), np.clip(1.5 / np.maximum(dep, .3), 0, 1) ** .5, 0)
    im = z["rgb"][::4, ::4].copy(); own = z["own"][::4, ::4]; e = own ^ np.roll(own, 1, 1); im[e] = [255, 0, 255]
    cells.append(np.vstack([im, np.repeat((v * 255).astype(np.uint8)[..., None], 3, 2)]))
while len(cells) % 6: cells.append(np.zeros_like(cells[0]))
Image.fromarray(np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)])).save(out, quality=88)
