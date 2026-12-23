"""What a plan is given to start from, a few metres on, at different sharpness limits: python bench/exp18_seen.py <mem> <heading> <metres> <out.jpg>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from neural.memory import Memory, look_pose
from live.plan360 import seen_from
mem = Memory.load(sys.argv[1]); yaw, s = float(sys.argv[2]), float(sys.argv[3]); d = look_pose((0, 0, 0), yaw)[:2, 2]
pos = (float(d[0] * s), float(-20 + d[1] * s), 1.65); rows = []
for q in (0.0, 0.1, 0.25, 0.5):
    img, known, sky = seen_from(mem, pos, yaw, 720, 2880, 90.0, None, True, q)
    print(f"min sharp {q}: known {float(known.float().mean()):.3f}, sky {float(sky.float().mean()):.3f}")
    rows.append((torch.where(known[..., None], img, torch.tensor(0.5, device='cuda')) * 255).byte().cpu().numpy()[::2, ::2])
Image.fromarray(np.vstack(rows)).save(sys.argv[4], quality=90)
