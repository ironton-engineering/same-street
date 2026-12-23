"""Is it the same street from the other side? Out, turn round, back a metre to the side. What was drawn on the way out is moved to the poses
of the way back and compared there, next to a wrong place on the same walk as the yardstick.
python bench/exp30_other_side.py <mem at one spot> <scene.txt> <heading> <metres> <out folder> [hold levels, or none ...]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, lpips, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.film import Recall, Walker
from neural.lift import Lifter
from neural.memory import Memory, look_pose
src, scene, head, far, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
f_, l_ = look_pose((0, 0, 0), head)[:2, 2], -look_pose((0, 0, 0), head)[:2, 0]; ease = lambda x: x * x * (3 - 2 * x); n = int(far / 1.4 * 24); path, tag = [], []
P = lambda along, left, yaw: look_pose((*(np.array([0, -20.]) + f_ * along + l_ * left), 1.65), head + yaw)
def leg(name, k, fn): path.extend(fn(i / k) for i in range(k)); tag.extend([name] * k)
leg("stand", 24, lambda x: P(0, 0, 0)); leg("out", n, lambda x: P(far * x, 1.5 * ease(min(1, x * 3)), 0)); leg("turn", 96, lambda x: P(far, 1.5 + ease(x), 180 * ease(x)))
leg("back", n, lambda x: P(far * (1 - x), 2.5 - 2.5 * ease(max(0, x * 3 - 2)), 180)); leg("turn2", 96, lambda x: P(0, 0, 180 + 180 * ease(x))); leg("home", 24, lambda x: P(0, 0, 360))
T = 5 + 8 * ((len(path) - 5) // 8); path, tag = path[:T], tag[:T]; R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock(), torch.no_grad():
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); L = Lifter(); net = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda(); pr = lambda x: x.cuda().permute(2, 0, 1)[None].float() * 2 - 1; hint = Memory.load(src); K = hint.frames[0].K; rows = []
    def agree(frame, mem, c, want=None):
        r = mem.render(c, K, 704, 1280, allow_sky=False); ok = r["known"] & (r["sharp"] > .35) & (r["depth"] < 40); x = frame.cuda().float() / 255
        return float(ok.float().mean()), float(net(pr(x), pr(torch.where(ok[..., None], r["rgb"].clamp(0, 1), x)))[0, 0][ok].mean()) if float(ok.float().mean()) > .04 else np.nan, torch.where(ok[..., None], r["rgb"].clamp(0, 1), .1)
    for mode in sys.argv[6:] or ("none", "0.4"):
        rec = Recall(hint, L, K); W = Walker(R, rec, scene, hold=None if mode == "none" else float(mode)); R.begin(); o, info, i = [], [], 0
        while i < T:
            m = 5 if i == 0 else 8; torch.cuda.synchronize(); t = time.perf_counter(); f, s = W.step(path[i:i + m], (path[i + m:i + m + 3] + [path[-1]] * 3)[:3]); torch.cuda.synchronize(); s["ms"] = (time.perf_counter() - t) * 1000; o.append(f.cpu()); info += [s] * m; i += m
        o = torch.cat(o); imageio.mimwrite(out / f"walk_{mode}.mp4", list(o.numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None); rec.film.save(out / f"film_{mode}")
        a0, b0 = tag.index("out"), tag.index("back"); past = Memory()                       # only what the way out drew, seen with the usual z-buffer
        near = lambda f: min(range(a0, a0 + n, 4), key=lambda i: float(np.abs(path[i] - f.c2w.cpu().numpy()).sum())); fr = [f for f in rec.film.frames if float(f.c2w[:2, 2] @ torch.tensor(f_, device="cuda", dtype=torch.float32)) > .98][::2]
        for f in fr: past.add(f.rgb.cuda(), f.depth.cuda().float(), f.c2w, f.K, f.own.cuda(), sky=False)
        at = [b0 + int(n * q) for q in np.linspace(.05, .95, 10)]; got = [agree(o[a], past, path[a]) for a in at]; wrong = [agree(o[at[(j + 5) % 10]], past, path[a]) for j, a in enumerate(at)]; sta = [agree(o[a], hint, path[a]) for a in at]; sout = [agree(o[a0 + int(n * q)], hint, path[a0 + int(n * q)]) for q in np.linspace(.05, .95, 10)]
        ms = lambda t: np.median([info[i]["ms"] for i in range(T) if tag[i] == t]); held = lambda t: np.mean([info[i].get("held", 0) for i in range(T) if tag[i] == t]); mean = lambda v: f"{np.nanmean([x[1] for x in v]):.2f}"
        print(f"hold {mode}: way back against what the way out drew: {mean(got)} on {np.mean([x[0] for x in got]) * 100:.0f}% of the view (wrong place {mean(wrong)}); against the station: back {mean(sta)}, out {mean(sout)}; held out {held('out'):.2f}, back {held('back'):.2f}; ms per 8: out {ms('out'):.0f}, turn {ms('turn'):.0f}, back {ms('back'):.0f}; {len(rec.film.frames)} frames; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        ev = lambda t, k=6: [int(x) for x in np.linspace(tag.index(t), T - 1 - tag[::-1].index(t), k)]
        strip = lambda t, pics: rows.append(np.asarray((lambda im: (ImageDraw.Draw(im).text((6, 6), t, fill=(255, 0, 0)), im)[1])(Image.fromarray(np.hstack(pics)).resize((2400, 220), Image.LANCZOS))))
        strip(f"{mode} out", [o[i].numpy() for i in ev("out")]); strip(f"{mode} turn", [o[i].numpy() for i in ev("turn")]); strip(f"{mode} back", [o[a].numpy() for a in at[::2] + at[-1:]]); strip("the way out, seen from there", [(got[j][2] * 255).byte().cpu().numpy() for j in (0, 2, 4, 6, 8, 9)])
        del past, rec, W; torch.cuda.empty_cache()
    Image.fromarray(np.vstack(rows)).save(out / "sheet.jpg", quality=92)
