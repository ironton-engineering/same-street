"""Can the coarse-to-fine image model photograph the clay stub, with and without the LoRA?"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
import world
from neural.geom import look_pose
from neural.keyframes import Keyframer, scene_caption

OUT = ROOT / "bench/out/exp01"; OUT.mkdir(parents=True, exist_ok=True)
STYLE = "Unedited documentary photograph, overcast northern daylight, damp ground, natural colour."
w = world.load(ROOT / "specs/stub_world")
views = {"street": look_pose((-7.5, 0.5, 1.65), 38, 2), "front": look_pose((0.8, 1.5, 1.65), 90, 3), "along": look_pose((-14, 5.8, 1.65), 4, 0)}
kf = Keyframer(lora="--nolora" not in sys.argv)
items = {}
for n, p in views.items():
    b = w.render_bundle(p, h=704, w=1280)
    items[n] = (w.render_proxy_rgb(b), scene_caption(b, w.instance_captions(), STYLE))
    print(n, "|", items[n][1])
kf.encode([kf.full_prompt(c) for _, c in items.values()])
for n, (clay, cap) in items.items():
    t = time.time(); img = kf.generate(clay, cap, seed=1); torch.cuda.synchronize()
    print(n, f"{time.time()-t:.1f}s", f"{torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
    Image.fromarray(torch.cat([clay, img], 0).cpu().numpy()).save(OUT / f"{n}{'' if kf.lora else '_nolora'}.jpg", quality=92)
