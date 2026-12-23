"""Let the video model redraw whatever memory only holds smeared, and keep what it holds sharply.

the owner's direction (2026-12-22): diffusion draws the pixels, not a scene reconstruction. Memory then only says how far each
patch can be trusted, and that sets its noise level.  python bench/exp25_redraw.py <mem> <scene.txt> <heading> <metres> <out folder>
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.memory import Memory, fill_holes, look_pose
mem, scene, head, far, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
N = 8 * int(far / 1.4 * 24 / 8) + 5; d = look_pose((0, 0, 0), head)[:2, 2]; at = lambda s: look_pose((d[0] * s, -20 + d[1] * s, 1.65), head)
R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock(), torch.no_grad():
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); m = Memory.load(mem); K = m.frames[0].K; pics, sharp = [], []
    for j in range(N):
        r = m.render(at(far * j / N), K, 704, 1280); pics.append(fill_holes(r["rgb"], r["known"], r["depth"]).clamp(0, 1)); sharp.append(torch.where(r["known"], r["sharp"], 0.0))
    pics, sharp = torch.stack(pics), torch.stack(sharp); good = sharp > 0.6
    print(f"share of pixels: sharp {float(good.float().mean()):.2f}, coarse {float(((sharp > .2) & ~good).float().mean()):.2f}, smeared or unseen {float((sharp <= .2).float().mean()):.2f}", flush=True)
    smear, coarse = sharp <= .2, sharp <= .6; graded = [(coarse, .625), (sharp <= .35, .8333), (smear, .9375)]
    # name: (noise levels per pass, [(mask, level)], drop the guide picture from this level up)
    ways = {"memory as stored": None, "all 400 (today)": ([400], [], None), "graded, 1 pass": ([400], graded, None), "graded, 2 passes": ([833.3, 400], [(coarse, .625), (smear, .8333)], None),
            "graded, 4 passes": ([937.5, 833.3, 625, 400], graded, None), "graded, 4 passes, no guide in smears": ([937.5, 833.3, 625, 400], graded, .8), "all from noise, 4 passes": ([1000, 937.5, 833.3, 625], [], None)}
    rows, pick = [], [int(N * q) for q in (.25, .45, .65, .95)]
    for tag, w in ways.items():
        if w is None: o = (pics * 255).byte()
        else:
            R.sig = [v / 1000 for v in w[0]]; R.let_go = w[2]; R.begin(); o, i = [], 0; torch.cuda.synchronize(); t = time.perf_counter()
            while i < N:
                n = 8 - (3 if i == 0 else 0); o.append(R.chunk(pics[i:i + n], masks=[(q[i:i + n], v) for q, v in w[1]] or None)); i += n
            torch.cuda.synchronize(); o = torch.cat(o); e = (o.float() / 255 - pics).abs().mean(-1)
            print(f"{tag}: {(time.perf_counter() - t) / N * 8000:.0f} ms per 8 frames (compiling included); change where memory is sharp {float(e[good].mean()) * 255:.1f}/255, elsewhere {float(e[~good].mean()) * 255:.1f}/255", flush=True)
            imageio.mimwrite(out / ("".join(c if c.isalnum() else "_" for c in tag) + ".mp4"), list(o.cpu().numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None)
        im = Image.fromarray(np.hstack([o[i].cpu().numpy() for i in pick])).resize((1920, 264), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), tag, fill=(255, 0, 0)); rows.append(np.asarray(im))
    Image.fromarray(np.vstack(rows)).save(out / "sheet.jpg", quality=92)
