"""Does a perspective-correct guess stop split screens? Views that failed in exp08, from clean memory."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from neural.memory import Memory, look_pose
from neural.extend import extend
OUT = ROOT / "bench/out/exp09"; OUT.mkdir(parents=True, exist_ok=True)
m = Memory.load(ROOT / "bench/out/exp08/mem_calder_bend"); allf = list(m.frames); K = m.frames[0].K; pos = m.frames[0].c2w[:3, 3].tolist()
rows = []
for n, yaw in ((3, 90 - 45), (5, 90 - 45), (7, 90 - 60), (9, 90 - 75), (5, 90 + 45), (7, 90 + 60)):
    m.frames = allf[:n]; r = m.render(look_pose(pos, yaw), K, 704, 1280)
    e = extend(r, m._t(look_pose(pos, yaw)), K, 0.0)
    rows.append(torch.cat([torch.where(r["known"][..., None], r["rgb"], .5), e], 1))
Image.fromarray((torch.cat(rows)[::3, ::3] * 255).clamp(0, 255).byte().cpu().numpy()).save(OUT / "guess.jpg", quality=90)
