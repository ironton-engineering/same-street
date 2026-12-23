"""Can the video model draw every pixel from noise and still run live? Speed and looks for fewer passes, on the walk of bench/exp25_redraw.py.

python live/try_noise.py [mem=folder] [scene=file] [head=58] [metres=10]
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.memory import Memory, fill_holes, look_pose
G = dict(a.split("=") for a in sys.argv[1:]); OUT = ROOT / "live/out/noise"; OUT.mkdir(parents=True, exist_ok=True)
head, far = float(G.get("head", 58)), float(G.get("metres", 10)); d = look_pose((0, 0, 0), head)[:2, 2]
N = 24 * int(far / 1.4) - 3                                   # -3 for the short first chunk; whole chunks of both 8 and 12 frames
at = lambda j: look_pose((d[0] * far * j / N, -20 + d[1] * far * j / N, 1.65), head)
LEVELS = {"4: 1000 937 833 625": (1000, 937.5, 833.3, 625), "3: 1000 833 625": (1000, 833.3, 625), "3: 1000 937 833": (1000, 937.5, 833.3), "2: 1000 833": (1000, 833.3), "2: 1000 625": (1000, 625), "2: 937 625": (937.5, 625), "1: 1000": (1000,)}
R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock(), torch.no_grad():
    R.set_prompt(open(G.get("scene", ROOT / "bench/out/exp21/scene.txt")).read().strip() + " Unedited documentary video, first-person walking view."); R.to_gpu()
    m = Memory.load(G.get("mem", ROOT / "bench/out/exp17/day_b/mem")); K = m.frames[0].K; pics = []; torch.cuda.synchronize(); t = time.perf_counter()
    for j in range(N): r = m.render(at(j), K, 704, 1280); pics.append(fill_holes(r["rgb"], r["known"], r["depth"]).clamp(0, 1))
    torch.cuda.synchronize(); draw = (time.perf_counter() - t) / N; pics = torch.stack(pics); print(f"{N} frames; memory picture {draw * 1000:.1f} ms a frame", flush=True)
    rows, pick = [], [int(N * q) for q in (.25, .45, .65, .95)]
    for (n, win, sink) in ((2, 8, 2), (3, 9, 3)):
        R.n, R.window, R.sink = n, win, sink
        for tag, lv in LEVELS.items():
            R.sig = [v / 1000 for v in lv]
            for go in range(2 if tag[0] == "4" else 1):           # the first setting of each size also pays for compiling: run it twice
                R.begin(); o, cost, i = [], [], 0; torch.cuda.reset_peak_memory_stats()
                while i < N:
                    q = 4 * n - (3 if i == 0 else 0); torch.cuda.synchronize(); t = time.perf_counter(); o.append(R.chunk(pics[i:i + q])); torch.cuda.synchronize(); cost.append(time.perf_counter() - t); i += q
            c = np.array(cost[win // n + 1:]) + 4 * n * draw; o = torch.cat(o)       # only once the short-term memory is full
            print(f"{4 * n:2} frames, passes {tag:21}: {c.mean() * 1000:.0f} ms (slowest {c.max() * 1000:.0f}) = {4 * n / c.mean():.1f} fps with the memory picture; {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            imageio.mimwrite(OUT / f"f{4 * n}_{tag.replace(': ', 'p_').replace(' ', '_')}.mp4", list(o.cpu().numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None)
            im = Image.fromarray(np.hstack([o[j].cpu().numpy() for j in pick])).resize((1920, 264), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), f"{4 * n} frames, {tag}, {4 * n / c.mean():.0f} fps", fill=(255, 0, 0)); rows.append(np.asarray(im))
    for k, name in enumerate(("sheet_8", "sheet_12")): Image.fromarray(np.vstack(rows[k * len(LEVELS):(k + 1) * len(LEVELS)])).save(OUT / f"{name}.jpg", quality=92)
