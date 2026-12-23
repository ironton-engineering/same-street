"""Render the saved two-keyframe memory at a side-step pose: time, holes, seams."""
import sys, time; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from neural.memory import Memory, look_pose, fill_holes, FEATHER
from neural.imagine import _dilate
m = Memory.load(ROOT / "bench/out/mem_two"); K = m.frames[0].K
f = m.frames[1]; own = _dilate(f.own, FEATHER); m.frames.pop(); m.add(f.rgb, f.depth, f.c2w, f.K, own, f.prompt, f.state)
ims = []
for pos, yaw in (((.8, 1.4, 1.65), 72), ((0, .2, 1.65), 60)):
    r = m.render(look_pose(pos, yaw), K, 704, 1280); ims.append(fill_holes(r["rgb"], r["known"], r["depth"]))
torch.cuda.synchronize(); t = time.time()
for _ in range(50): r = m.render(look_pose(pos, yaw), K, 704, 1280)
torch.cuda.synchronize(); print(f"render {(time.time() - t) * 20:.2f} ms")
t = time.time()
for _ in range(50): fill_holes(r["rgb"], r["known"], r["depth"])
torch.cuda.synchronize(); print(f"fill {(time.time() - t) * 20:.2f} ms")
Image.fromarray((torch.cat(ims) * 255).clamp(0, 255).byte().cpu().numpy()).save(ROOT / "bench/out/mem_check.png")
if "save" in sys.argv: m.save(ROOT / "bench/out/mem_two")
