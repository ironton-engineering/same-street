"""Do the spot painter and the live renderer fit on the card together?  python live/both_memory.py [folder of painted pictures]
Loads both, walks a few steps, then paints one whole panorama while the renderer stays loaded, and walks on."""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from live.render import LiveRenderer, encode_prompt
from neural.film import Painted, Recall, Walker
from neural.imagine import Painter
from neural.lift import Lifter
from neural.memory import look_pose
from neural.pano import TIDY, redraw
src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "bench/out/exp35/mem_0"); scene = (ROOT / "live/out/streets/day/scene.txt").read_text().strip(); G = 2 ** 30
R = LiveRenderer(chunk=2, window=8, sink=2, start=[1000., 625.]); P = Painter(fast=True); out = {}
def note(name): torch.cuda.synchronize(); out[name] = dict(now=round(torch.cuda.memory_allocated() / G, 1), peak=round(torch.cuda.max_memory_allocated() / G, 1), card=round((lambda f, t: (t - f) / G)(*torch.cuda.mem_get_info()), 1)); print(name, out[name], flush=True); torch.cuda.reset_peak_memory_stats()
with gpu_lock(), torch.no_grad():
    P.encode([TIDY + scene]); text = scene + " Unedited documentary video, first-person walking view."; encode_prompt(text); R.set_prompt(text); R.to_gpu(); hint = Painted.load(src); note("renderer and painted pictures")
    L = Lifter(); rec = Recall(hint, L, hint.frames[0].K); W = Walker(R, rec, ""); R.begin(); yaw = float(np.degrees(np.arctan2(*hint.frames[0].c2w[[1, 0], 2].tolist()))); o = hint.frames[0].c2w[:3, 3].cpu().numpy(); d = look_pose((0, 0, 0), yaw)[:3, 2]; at = lambda j: look_pose(o + d * j * 1.4 / 24, yaw); i = 0
    def walk(chunks):
        global i
        for _ in range(chunks): m = 8 - (3 if i == 0 else 0); f, _i = W.step([at(i + q) for q in range(m)], [at(i + m + q) for q in range(3)]); i += m
        return f
    walk(8); note("walking")
    pano = torch.from_numpy(np.asarray(Image.open(ROOT / "bench/out/exp35/pano_0.jpg").convert("RGB").resize((2880, 960), Image.LANCZOS)).copy()).cuda().float() / 255
    try:
        t = time.time(); P.load(); note("painter loaded too"); out["load_s"] = round(time.time() - t, 1); t = time.time(); redraw(P, pano, TIDY + scene, start=1.0, win=(60, 180)); note("painting one place with everything loaded"); out["paint_s"] = round(time.time() - t, 1)
        f = walk(4); note("walking on, painter still loaded"); Image.fromarray(f[-1].cpu().numpy()).save(ROOT / "live/out/both_memory.jpg"); out["fits"] = True
    except torch.cuda.OutOfMemoryError as e:
        out["fits"], out["error"] = False, str(e)[:200]; print("does not fit:", out["error"])
        if P.pipe is not None: t = time.time(); P.pipe.to("cpu"); torch.cuda.empty_cache(); out["painter_to_ram_s"] = round(time.time() - t, 1)
(ROOT / "live/out/both_memory.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
