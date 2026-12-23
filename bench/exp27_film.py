"""Keep whole finished frames and start from the nearest one. Out, back over the same poses, then out again.
python bench/exp27_film.py <mem at one spot> <scene.txt> <heading> <metres> <out folder> [mode ...]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, lpips, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.film import Recall, draw, levels
from neural.lift import Lifter
from neural.memory import Memory, look_pose
src, scene, head, far, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
N = 8 * (int(far / 1.4 * 24) // 8); T = 3 * N + 5; d = look_pose((0, 0, 0), head)[:2, 2]
way = lambda t: far * (t if t < N else 2 * N - 1 - t if t < 2 * N else min(t - 2 * N, N)) / N
pose = lambda t: look_pose((d[0] * way(t), -20 + d[1] * way(t), 1.65), head)
#        first visit: everything from noise, guided by the stations only / by the player's own frames too; "trust" = no difference between visits
MODES = {"hint_first": "hint", "film_first": "film", "film_833": "film"}
R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock(), torch.no_grad():
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); L = Lifter(); net = lpips.LPIPS(net="alex", verbose=False).cuda(); rows = []
    for mode in sys.argv[6:] or MODES:
        hint = Memory.load(src); rec = Recall(hint, L, hint.frames[0].K); R.let_go = None; R.begin()
        o, i, offs, passes, ms, lv = [], 0, [], [], [], []
        while i < T:
            m = 8 - (3 if i == 0 else 0); torch.cuda.synchronize(); t0 = time.perf_counter()
            new = i < N and MODES.get(mode, mode) != "trust"; g = [rec.guide(pose(j), film=not new or MODES[mode] == "film") for j in range(i, i + m)]; torch.cuda.synchronize(); t1 = time.perf_counter()
            level = levels(g, i == 0)
            if new: level = torch.full_like(level, .8333 if mode.endswith("833") else 1.0)
            f = draw(R, g, level); torch.cuda.synchronize(); t2 = time.perf_counter()
            if i == 0: rec.store(f[0], pose(0), g[0], scene, force=True)
            s = rec.store(f[-1], pose(i + m - 1), g[-1], scene); torch.cuda.synchronize(); t3 = time.perf_counter()
            if s: offs.append(s["off"])
            o.append(f.cpu()); passes.append(len(R.sig)); ms.append((t1 - t0, t2 - t1, t3 - t2)); lv.append(float(level.mean())); i += m
        o = torch.cat(o)[:3 * N]; pr = lambda x: x.cuda().permute(2, 0, 1)[None].float() / 127.5 - 1; at = [int(N * q) for q in (.1, .3, .5, .7, .9)]; k = N // 8; ms = np.array(ms) * 1000
        e = lambda f: [float(net(pr(o[a]), pr(o[f(a)]))) for a in at]; back, again, near = e(lambda a: 2 * N - 1 - a), e(lambda a: 2 * N + a), e(lambda a: a + 1)
        R.begin(); x, i = [], 0                                             # floor: started from the very frames that were shown
        while i < N:
            m = 8 - (3 if i == 0 else 0); x.append(draw(R, [{"rgb": f.cuda().float() / 255} for f in o[i:i + m]], torch.full((2, 22, 40), .4, device="cuda")).cpu()); i += m
        x = torch.cat(x); floor = [float(net(pr(o[a]), pr(x[a]))) for a in at]
        fmt = lambda v: " ".join(f"{x:.2f}" for x in v) + f" mean {np.mean(v):.3f}"
        print(f"{mode}: LPIPS at the same pose at {', '.join(f'{far * q:.0f}' for q in (.1, .3, .5, .7, .9))} m: out/back {fmt(back)}; out/out again {fmt(again)}; floor {fmt(floor)}; neighbouring frames {np.mean(near):.3f}. " + "; ".join(f"{n}: {np.mean(passes[a:b]):.1f} passes, level {np.mean(lv[a:b]):.2f}, guide/draw/store {'/'.join(f'{x:.0f}' for x in np.median(ms[a:b], 0))} ms per 8" for n, a, b in (("out", 1, k), ("back", k + 1, 2 * k), ("again", 2 * k + 1, 3 * k))) + f"; {len(rec.film.frames)} frames kept, depth off {np.mean(offs):.3f}; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        imageio.mimwrite(out / f"{mode}.mp4", list(o.numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None)
        for tag, ix in (("out", at), ("back", [2 * N - 1 - a for a in at]), ("again", [2 * N + a for a in at])):
            im = Image.fromarray(np.hstack([o[a].numpy() for a in ix])).resize((2000, 220), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), f"{mode} {tag}", fill=(255, 0, 0)); rows.append(np.asarray(im))
        rec.film.save(out / f"film_{mode}"); del hint, rec; torch.cuda.empty_cache()
    Image.fromarray(np.vstack(rows)).save(out / "sheet.jpg", quality=92)
