"""Walk out along a new street and back over the same poses, with the live model drawing it. Is it the same street on the way back?
python bench/exp26_draw_and_remember.py <mem at one spot> <scene.txt> <heading> <metres> <out folder> [mode ...]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, lpips, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.lift import Lifter
from neural.memory import Memory, look_pose
from neural.recorder import Recorder
src, scene, head, far, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
N = 4 * (int(far / 1.4 * 24) // 4); T = 2 * N; T += (5 - T) % 8; d = look_pose((0, 0, 0), head)[:2, 2]; way = lambda t: far * (t if t < N else max(2 * N - 1 - t, 0)) / N; pose = lambda t: look_pose((d[0] * way(t), -20 + d[1] * way(t), 1.65), head)
FULL = [1000, 937.5, 833.3, 625]
#        noise levels, level where memory is sharp / coarse / missing (None = same everywhere), store what is drawn
MODES = {"noise": (FULL, None, False), "noise_store": (FULL, None, True), "trust_store": (FULL[:3] + [400], (.4, .8333, 1.0), True)}
R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock(), torch.no_grad():
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); L = Lifter(); net = lpips.LPIPS(net="alex", verbose=False).cuda(); rows = []
    for mode in sys.argv[6:] or MODES:
        sig, lev, store = MODES[mode]; mem = Memory.load(src); rec = Recorder(mem, L, mem.frames[0].K); n0 = len(mem.frames); R.sig = [v / 1000 for v in sig]; R.let_go = None; R.begin()
        o, i, ghosts, need_share = [], 0, [], []; torch.cuda.synchronize(); t0 = time.perf_counter(); tr = ts = 0.0
        while i < T:
            m = 8 - (3 if i == 0 else 0); t = time.perf_counter(); g = [rec.guide(pose(j)) for j in range(i, i + m)]; pics = torch.stack([x[0] for x in g]); torch.cuda.synchronize(); tr += time.perf_counter() - t
            masks = None
            if lev: miss = torch.stack([x[1] for x in g]); sh = torch.stack([x[2]["sharp"] * x[2]["known"] for x in g]); masks = [(miss, lev[1]), (miss & (sh < .35), lev[2])]
            f = R.chunk(pics, masks=masks); o.append(f.cpu()); need_share.append(float(g[-1][1].float().mean()))
            if store:
                torch.cuda.synchronize(); t = time.perf_counter(); s = rec.store(f[-1], pose(i + m - 1), g[-1][2], scene); torch.cuda.synchronize(); ts += time.perf_counter() - t
                if s: ghosts.append(s["ghost"])
            i += m
        torch.cuda.synchronize(); dt = time.perf_counter() - t0; o = torch.cat(o)[:T]; pr = lambda x: x.cuda().permute(2, 0, 1)[None].float() / 127.5 - 1; at = [int(N * q) for q in (.1, .3, .5, .7, .9)]
        e = [float(net(pr(o[a]), pr(o[2 * N - 1 - a]))) for a in at]; near = [float(net(pr(o[a]), pr(o[a + 1]))) for a in at]
        print(f"{mode}: {T / dt:.1f} fps all in (guide {tr / T * 8000:.0f} ms, store {ts / T * 8000:.0f} ms per 8 frames); out vs back at the same pose, LPIPS " + " ".join(f"{far * q:.0f}m {v:.2f}" for q, v in zip((.1, .3, .5, .7, .9), e)) + f" mean {np.mean(e):.3f} (neighbouring frames {np.mean(near):.3f}); stored {len(mem.frames) - n0} pictures, misfit {np.mean(ghosts or [0]):.3f}; not held sharply: out {np.mean(need_share[:len(need_share) // 2]):.2f}, back {np.mean(need_share[len(need_share) // 2:]):.2f}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        imageio.mimwrite(out / f"{mode}.mp4", list(o.numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None)
        for tag, ix in (("out", at), ("back", [2 * N - 1 - a for a in at])):
            im = Image.fromarray(np.hstack([o[a].numpy() for a in ix])).resize((2000, 220), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), f"{mode} {tag}", fill=(255, 0, 0)); rows.append(np.asarray(im))
        if store: mem.save(out / f"mem_{mode}")
        del mem, rec; torch.cuda.empty_cache()
    Image.fromarray(np.vstack(rows)).save(out / "sheet.jpg", quality=92)
