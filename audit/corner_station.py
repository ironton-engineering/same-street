"""Paint a second station at a street corner, on top of the first. python audit/corner_station.py <mem> <scene file> <heading> <metres> <out mem> [seed]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.station import Stations
src, scene, head, far, out, seed = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]), int((sys.argv[6:] or ["150"])[0])
with gpu_lock(), torch.no_grad():
    L = Lifter(); mem = Memory.load(src); I = Imaginer(mem, mem.frames[0].K.cpu().numpy(), 704, 1280, painter=Painter(fast=True), lifter=L)
    d = look_pose((0, 0, 0), head)[:2, 2]; t = time.time()
    o = Stations(I).build((float(d[0] * far), float(-20 + d[1] * far), 1.65), head + 90, scene, seed=seed)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items() if k != "plan"}, f"{time.time() - t:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    mem.save(out); Image.fromarray((o["plan"].rgb * 255).byte().cpu().numpy()).save(str(out) + "_plan.jpg", quality=92)
