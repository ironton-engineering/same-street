"""Run the engine on the simulated street and score it. neural/.venv/bin/python sim/measure.py <out folder> [nopaint] [step metres, default 8]
The engine gets one thing: the first picture. Distances, warped views and the painted next spot are its own, and are compared with the truth.
nopaint: distances and warps only, about a minute. The painted spot adds about half a minute."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "sim"))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural.imagine import Imaginer, Painter
from neural.lift import Lifter
from neural.memory import Memory, fill_holes
from neural.spot import Spots, surround
import score
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); paint = "nopaint" not in sys.argv; step = float(next((a for a in sys.argv[2:] if a.replace(".", "").isdigit()), 8))
SCENE = ("A sunny avenue with pastel apartment buildings, shops on the ground floor, palm trees along brick pavements, parked cars and a grey asphalt road. "
         "On the left corner is a shop with a sign that says SOLANO HARDWARE. On the right is a shop with a sign that says MANGO BAKERY. Blue sky with small clouds.")
H, W = 704, 1280; K = np.array([[W / 2 / np.tan(np.radians(37.5)), 0, W / 2], [0, W / 2 / np.tan(np.radians(37.5)), H / 2], [0, 0, 1]], np.float32)
save = lambda x, n: Image.fromarray(x).save(out / n, quality=92); u8 = lambda x: (x * 255 + .5).clamp(0, 255).byte().cpu().numpy()
with gpu_lock(), torch.no_grad():
    t0 = time.time(); L = Lifter(); mem = Memory(); im = Imaginer(mem, K, H, W, painter=Painter(fast=True) if paint else None, lifter=L); S = Spots(im, print)
    first = torch.from_numpy(np.asarray(Image.open(score.CITY / "spot_000.0.png").convert("RGB")).copy()).cuda().float() / 255
    o = S.put(first, (0, 0, 1.65), 0.0, SCENE, eye=1.65); dist = o["dist"].cpu().numpy(); a, known, _ = surround(mem, (step, 0, 1.65), 0.0); known = known.cpu().numpy(); warp = u8(a)
    save(u8(fill_holes(a, torch.from_numpy(known).cuda())), "warp.jpg"); np.savez_compressed(out / "dist.npz", dist=dist.astype(np.float32))
    new = None
    if paint: q = S.along((step, 0, 1.65), 0.0, SCENE); new = u8(q["plan"]); save(new, "painted.jpg")
    print(f"engine done in {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
rows = {"distances": score.geometry(dist, step), "seen from memory": score.picture(warp, step, known)}
if new is not None: rows["painted"] = score.picture(new, step)
(out / "score.txt").write_text(score.report(rows) + "\n"); (out / "score.json").write_text(json.dumps(rows, indent=1))
