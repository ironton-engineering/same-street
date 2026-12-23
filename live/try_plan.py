"""Full-sphere plans of Tram Street: the fast painter as it is, with the 360 LoRA, and the slow base model with it."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.plan360 import BASE, LORA, PLAIN, TRIGGER, Plan, paint_round, seen_from
from neural import imagine
from neural.memory import Memory, look_pose
OUT = ROOT / "live/out/plan"; OUT.mkdir(parents=True, exist_ok=True)
imagine.EMB_CACHE = ROOT / "live/out/prompt_cache"
SCENE = ("A street corner in a small northern English mill town: wet asphalt street with tram tracks, yorkstone pavements, dark red brick "
         "terraces and small shops on every side, overhead tram wires, overcast white sky, light drizzle, muted natural colours.")
H, W = (int(v) for v in sys.argv[1].split('x')); TALL = 360 * H / W; RH = int(2048 * H / W)
P = imagine.Painter(fast=True); sheet = []
from diffusers import Flux2Transformer2DModel
base = Flux2Transformer2DModel.from_pretrained(BASE / "transformer", torch_dtype=torch.bfloat16) if "base" in sys.argv else None
with gpu_lock():
    P.encode([PLAIN + SCENE, TRIGGER + SCENE]); pipe = P.load()
    m = Memory.load(ROOT / "bench/out/mem_two"); m.frames = m.frames[:1]
    c = m.frames[0].c2w.cpu().numpy(); pos, yaw0, K = c[:3, 3], float(np.degrees(np.arctan2(c[1, 2], c[0, 2]))), m.frames[0].K
    img, known, sky = seen_from(m, pos, yaw0, H, W, TALL); known &= ~sky
    print(f"known {float(known.float().mean()):.3f} of the sphere")
    GREEN = (0., 1., 0.)
    def run(tag, *a, **k):
        torch.cuda.synchronize(); t = time.time(); o = paint_round(P, img, known, *a, **k); torch.cuda.synchronize(); dt = time.time() - t
        print(f"{tag}: {dt:.1f}s", flush=True)
        im = Image.fromarray((o * 255).byte().cpu().numpy()); im.save(OUT / f"{H}x{W}_{tag}.png")
        v = Plan(o, yaw0, pos, TALL)
        views = torch.cat([v.guide(look_pose(pos, yaw0 - a), K, 352 * 2, 640 * 2) for a in (-90, 180, 90)], 1)
        vi = Image.fromarray((views * 255).byte().cpu().numpy()).resize((2048, 375))
        both = Image.new("RGB", (2048, RH + 375)); both.paste(im.resize((2048, RH), Image.LANCZOS), (0, 0)); both.paste(vi, (0, RH))
        ImageDraw.Draw(both).text((10, 10), f"{tag} {dt:.1f}s", fill=(255, 0, 0)); sheet.append(np.asarray(both))
    for s in (0, 1): run(f"fast_plain_{s}", PLAIN + SCENE, seed=s)
    pipe.load_lora_weights(str(LORA.parent), weight_name=LORA.name)
    for s in (0, 1): run(f"fast_lora_{s}", TRIGGER + SCENE, seed=s, blank=GREEN)
    if base is not None:
        pipe.unload_lora_weights(); pipe.transformer.to("cpu"); torch.cuda.empty_cache()
        pipe.transformer = base.to("cuda"); pipe.load_lora_weights(str(LORA.parent), weight_name=LORA.name)
        for s in (0, 1): run(f"base_lora_{s}", TRIGGER + SCENE, seed=s, steps=24, cfg=4.0, blank=GREEN)
    print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
S = np.vstack(sheet); Image.fromarray(S).resize((1400, int(S.shape[0] * 1400 / 2048))).save(OUT / f"sheet_{H}x{W}.jpg", quality=88)
