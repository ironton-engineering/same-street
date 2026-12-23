"""Out, turn round, back a metre to the side, turn round again, then save, reload and look again. Nothing is told what is new.
python bench/exp28_there_and_back.py <mem at one spot> <scene.txt> <heading> <metres> <out folder>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, lpips, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.film import Film, Recall, Walker
from neural.lift import Lifter
from neural.memory import Memory, look_pose
src, scene, head, far, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
f_, l_ = look_pose((0, 0, 0), head)[:2, 2], -look_pose((0, 0, 0), head)[:2, 0]                 # forward, left
P = lambda along, left, yaw: look_pose((*(np.array([0, -20.]) + f_ * along + l_ * left), 1.65), head + yaw)
ease = lambda x: x * x * (3 - 2 * x); n = int(far / 1.4 * 24); path, tag = [], []
def leg(name, k, fn): path.extend(fn(i / k) for i in range(k)); tag.extend([name] * k)
leg("stand", 24, lambda x: P(0, 0, 0)); leg("out", n, lambda x: P(far * x, 1.5 * ease(min(1, x * 3)), 0)); leg("turn", 96, lambda x: P(far, 1.5 + ease(x), 180 * ease(x)))
leg("back", n, lambda x: P(far * (1 - x), 2.5 - 2.5 * ease(max(0, x * 3 - 2)), 180)); leg("turn2", 96, lambda x: P(0, 0, 180 + 180 * ease(x))); leg("home", 48, lambda x: P(0, 0, 360)); leg("out2", n, lambda x: P(far * x, 1.5 * ease(min(1, x * 3)), 0))
T = 5 + 8 * ((len(path) - 5) // 8); R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
def walk(W, poses):
    R.begin(); o, info, i = [], [], 0
    while i < len(poses):
        m = 8 - (3 if i == 0 else 0); torch.cuda.synchronize(); t = time.perf_counter(); f, s = W.step(poses[i:i + m], (list(poses[i + m:i + m + 3]) + [poses[-1]] * 3)[:3]); torch.cuda.synchronize(); s["ms"] = (time.perf_counter() - t) * 1000; o.append(f.cpu()); info += [s] * m; i += m
    return torch.cat(o), info
with gpu_lock(), torch.no_grad():
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); L = Lifter(); net = lpips.LPIPS(net="alex", verbose=False).cuda(); pr = lambda x: x.cuda().permute(2, 0, 1)[None].float() / 127.5 - 1; d = lambda a, b: float(net(pr(a), pr(b)))
    hint = Memory.load(src); rec = Recall(hint, L, hint.frames[0].K); o, info = walk(Walker(R, rec, scene), path[:T]); tag = tag[:T]
    for name in dict.fromkeys(tag):
        ix = [i for i in range(T) if tag[i] == name]; print(f"{name}: {len(ix)} frames, recalled {np.mean([info[i]['recalled'] for i in ix]):.2f}, passes {np.mean([info[i]['passes'] for i in ix]):.1f}, median {np.median([info[i]['ms'] for i in ix]):.0f} ms per 8", flush=True)
    s0, s1 = tag.index("out"), tag.index("out2"); at = [int(n * q) for q in (.05, .25, .5, .75, .95) if s1 + int(n * q) < T]
    print("out vs out2, same poses, after turning round and coming back: LPIPS " + " ".join(f"{far * a / n:.0f}m {d(o[s0 + a], o[s1 + a]):.2f}" for a in at) + f"; home vs start {d(o[20], o[tag.index('home') + 40]):.2f}")
    small = o[:, ::4, ::4].short(); mv = (small[1:] - small[:-1]).abs().float().mean((1, 2, 3)).numpy()
    for name in ("out", "out2"):
        ix = np.array([i for i in range(T - 1) if tag[i] == name]); print(f"{name}: change from the frame before, by place in the chunk: " + " ".join(f"{np.median(mv[ix[(ix + 1 - 5) % 8 == k]]):.1f}" for k in range(8)))
    rec.film.save(out / "film"); film = Film.load(out / "film"); rec2 = Recall(hint, L, hint.frames[0].K); rec2.film = film; cold = []
    for a in at:
        x, inf = walk(Walker(R, rec2, scene), [path[s0 + a]] * 13); cold.append(x[-1])
    print("saved, reloaded, new session, same poses: LPIPS " + " ".join(f"{far * a / n:.0f}m {d(o[s0 + a], c):.2f}" for a, c in zip(at, cold)) + f"; {len(film.frames)} frames, {film.bytes() / 2**20:.0f} MiB on the GPU, {sum(p.stat().st_size for p in (out / 'film').iterdir()) / 2**20:.0f} MiB on disk; peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    imageio.mimwrite(out / "walk.mp4", list(o.numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None); rows = []
    ev = lambda name: [int(x) for x in np.linspace(tag.index(name), T - 1 - tag[::-1].index(name), 5)]
    for name, pics in (("out", [o[s0 + a] for a in at]), ("turn", [o[i] for i in ev("turn")]), ("back", [o[i] for i in ev("back")]), ("turn2", [o[i] for i in ev("turn2")]), ("out2", [o[s1 + a] for a in at]), ("reloaded", cold)):
        im = Image.fromarray(np.hstack([p.numpy() for p in pics + [torch.zeros_like(pics[0])] * (5 - len(pics))])).resize((2000, 220), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), name, fill=(255, 0, 0)); rows.append(np.asarray(im))
    Image.fromarray(np.vstack(rows)).save(out / "sheet.jpg", quality=92)
