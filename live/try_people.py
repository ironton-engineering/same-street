"""Do rough figures drawn over memory come out as people? Same walkers and camera, several ways of asking."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, numpy as np, torch
from PIL import Image, ImageDraw
from live.actors import Street as avenue     # was a list of typed-in paths; now needs tend() to find its own
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.memory import Memory, fill_holes, look_pose
S = ROOT / "live/out/streets/day"; OUT = ROOT / "live/out/people"; OUT.mkdir(parents=True, exist_ok=True); ease = lambda t: t * t * (3 - 2 * t)
SCENE = (S / "scene.txt").read_text().replace("The street is quiet and empty.", "").strip() + " People in summer clothes walk along the pavements and cross the road. Unedited documentary video, first-person walking view."
N = 173; cam = lambda j: look_pose((0.8 * ease(j / N), -20 + 1.2 * ease(j / N), 1.65), 90 - 35 * np.sin(2 * np.pi * j / N))
R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock():
    R.set_prompt(SCENE); R.to_gpu(); m = Memory.load(S / "mem"); K = m.frames[0].K; A = avenue(); pics, who, hole = [], [], []; ta = 0
    for j in range(N):
        r = m.render(cam(j), K, 704, 1280); f = fill_holes(r["rgb"], r["known"], r["depth"]).clamp(0, 1); torch.cuda.synchronize(); t = time.perf_counter()
        f, p = A.over(f, r["depth"], cam(j), K, j / 24); torch.cuda.synchronize(); ta += time.perf_counter() - t; pics.append(f.clamp(0, 1)); who.append(p); hole.append(~r["known"])
    pics, who, hole = torch.stack(pics), torch.stack(who), torch.stack(hole); print(f"figures {ta / N * 1000:.1f} ms a frame, cover {float(who.float().mean()):.3f}, holes {float(hole.float().mean()):.3f}")
    rows, at = [], [44, 84, 124, 164]; show = lambda tag, u: rows.append((tag, np.hstack([u[i][100:660, 200:1080].cpu().numpy() for i in at])))
    show("drawn figures", (pics * 255).byte())
    for tag, base, mk in [("all 400", 400, None), ("all 625", 625, None), ("all 833", 833.33, None), ("400, people 625", 400, [(who, .625)]), ("400, people 833", 400, [(who, .83333)]), ("400, people 937", 400, [(who, .9375)]), ("400, people 833, holes 833", 400, [(who, .83333), (hole, .83333)])]:
        R.sig = [base / 1000]; R.begin(); o, i = [], 0; torch.cuda.synchronize(); t = time.perf_counter()
        while i < N:
            n = 8 - (3 if i == 0 else 0); o.append(R.chunk(pics[i:i + n], masks=None if mk is None else [(q[i:i + n], v) for q, v in mk])); i += n
        torch.cuda.synchronize(); o = torch.cat(o); print(f"{tag}: {(time.perf_counter() - t) / N * 8000:.0f} ms per 8 frames, compiling included", flush=True); show(tag, o)
        imageio.mimwrite(OUT / (tag.replace(", ", "_").replace(" ", "") + ".mp4"), list(o.cpu().numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None)
ims = []
for t, a in rows: im = Image.fromarray(a).resize((1760, 280), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), t, fill=(255, 0, 0)); ims.append(np.asarray(im))
Image.fromarray(np.vstack(ims)).save(OUT / "sheet.jpg", quality=90)
