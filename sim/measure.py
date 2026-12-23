"""Run the engine on simulated streets and score it. neural/.venv/bin/python sim/measure.py <out folder> [nopaint] [step metres, default 8] [scene ...]
Scenes: city (default), deira, bristol, shanghai, or all. One table per scene, then the worst value of every row over all scenes.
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
TEXT = {"city": ("A sunny avenue with pastel apartment buildings, shops on the ground floor, palm trees along brick pavements, parked cars and a grey asphalt road. "
         "On the left corner is a shop with a sign that says SOLANO HARDWARE. On the right is a shop with a sign that says MANGO BAKERY. Blue sky with small clouds."),
    "deira": ("The paved footpath of a sunny shopping street. On the left, very close, shop windows under a metal canopy, one with a sign that says SOLANO HARDWARE. On the right a kerb, an asphalt road, "
              "parked cars, palm trees and sand coloured plaster apartment blocks with balconies and air conditioners. Street lamps along the kerb. Blue sky with a few clouds."),
    "bristol": ("A wide pedestrian shopping street paved with grey slabs under an even grey sky. Pale stone buildings with metal framed windows and green panels, shops on the ground floor, a long black canopy "
                "with a blue sign that says MARLOW & FINCH. Small autumn trees, white poles, benches and bins. No cars."),
    "shanghai": ("The paved footpath of a city street under big leafy trees, sunlight falling through the leaves. On the right, close by, brick and stone shop fronts and cafe tables. On the left the trees at the kerb, "
                 "a yellow line, an asphalt road, parked cars and buildings behind trees.")}
names = [a for a in sys.argv[2:] if a in TEXT] or (list(TEXT) if "all" in sys.argv else ["city"])
H, W = 704, 1280; K = np.array([[W / 2 / np.tan(np.radians(37.5)), 0, W / 2], [0, W / 2 / np.tan(np.radians(37.5)), H / 2], [0, 0, 1]], np.float32)
save = lambda x, n: Image.fromarray(x).save(out / n, quality=92); u8 = lambda x: (x * 255 + .5).clamp(0, 255).byte().cpu().numpy()
results = {}
with gpu_lock(), torch.no_grad():
    L = Lifter(); P = Painter(fast=True) if paint else object()
    for name in names:
        score.CITY = ROOT / "sim/out" / name; t0 = time.time(); mem = Memory(); im = Imaginer(mem, K, H, W, painter=P, lifter=L); S = Spots(im, print)
        first = torch.from_numpy(np.asarray(Image.open(score.CITY / "spot_000.0.png").convert("RGB")).copy()).cuda().float() / 255
        o = S.put(first, (0, 0, 1.65), 0.0, TEXT[name], eye=1.65); dist = o["dist"].cpu().numpy(); a, known, _ = surround(mem, (step, 0, 1.65), 0.0)
        save(u8(fill_holes(a, known)), f"{name}_warp.jpg"); np.savez_compressed(out / f"{name}_dist.npz", dist=dist.astype(np.float32)); known = known.cpu().numpy(); new = None
        if paint: q = S.along((step, 0, 1.65), 0.0, TEXT[name]); new = u8(q["plan"]); save(new, f"{name}_painted.jpg")
        results[name] = (dist, u8(a), known, new); print(f"{name}: engine done in {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
rows, text = {}, ""
for name, (dist, warp, known, new) in results.items():
    score.CITY = ROOT / "sim/out" / name; rows[name] = {"distances": score.geometry(dist, step), "from memory": score.picture(warp, step, known)}
    if new is not None: rows[name]["painted"] = score.picture(new, step)
    print("\n" + name); text += f"\n{name}\n" + score.report(rows[name]) + "\n"
(out / "score.txt").write_text(text); (out / "score.json").write_text(json.dumps(rows, indent=1))
bad = [f"{n}: {k} {v[k]:.1f}" for n, r in rows.items() for part, v in r.items() for k, lim in score.PASS.items() if k in v and not np.isnan(v[k]) and (v[k] < lim if k.endswith(("kept", "filled", "sharp")) else v[k] > lim)]
print(f"\n{len(bad)} values miss their mark" + "".join("\n  " + b for b in bad))
