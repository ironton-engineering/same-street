"""Drawing every pixel from noise with only one small guide picture per 4 frames: speed, looks, people, and whether it holds steady.

python live/try_draw.py [street=folder] [people=9] [secs=20] [passes=1000,625] [chunk=2] [name=tag] [refs=1] [back=1]

refs=1 keeps the stored pictures nearest to the view in the model's own memory. back=1 walks out and returns over the same poses and scores how
alike the two visits are (LPIPS, lower is better), so use it with people=0.
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, numpy as np, torch
from PIL import Image
from live.actors import Street as avenue     # was a list of typed-in paths; now needs tend() to find its own
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.memory import Memory, fill_holes, look_pose
G = dict(a.split("=", 1) for a in sys.argv[1:]); OUT = ROOT / "live/out/draw"; OUT.mkdir(parents=True, exist_ok=True); H, W = 480, 832
street, crowd, n = Path(G.get("street", ROOT / "live/out/streets/day")), int(G.get("people", 9)), int(G.get("chunk", 2)); N = int(float(G.get("secs", 20)) * 24) // (4 * n) * 4 * n - 3
name = G.get("name", f"{street.name}_{G.get('passes', '1000,625').replace(',', '_')}_f{4 * n}" + ("" if crowd else "_empty")); ease = lambda t: t * t * (3 - 2 * t)
back, refs = G.get("back") == "1", G.get("refs") == "1"; name += ("_refs" if refs else "") + ("_back" if back else "")
def cam(j):                                                    # look round to both sides while walking 3 m on, then come back
    u = j / N
    if back: v = ease(1 - abs(2 * j / (N - 1) - 1)); return look_pose((0, -20 + 3 * v, 1.65), 90 - 40 * np.sin(2 * np.pi * v))
    return look_pose((0, -20 + 3 * np.sin(np.pi * u) ** 2, 1.65), 90 - 40 * np.sin(4 * np.pi * u))
R = LiveRenderer(chunk=n, window={2: 8, 3: 9}[n], sink={2: 2, 3: 3}[n], start=[float(v) for v in G.get("passes", "1000,625").split(",")])
with gpu_lock(), torch.no_grad():
    scene = (street / "scene.txt").read_text().strip()
    if crowd: scene = scene.replace("The street is quiet and empty.", "").strip() + " People in summer clothes walk along the pavements and cross the road."
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); m = Memory.load(street / "mem"); K = m.frames[0].K; k = torch.as_tensor(K).clone().float(); k[0] *= W / 1280; k[1] *= H / 704
    folk = avenue(crowd) if crowd else None
    def guide(j, K=k, h=H, w=W):
        r = m.render(cam(j), K, h, w); f = fill_holes(r["rgb"], r["known"], r["depth"])
        return (folk.over(f, r["depth"], cam(j), K, j / 24)[0] if folk else f).clamp(0, 1)
    stored = [m.render(f.c2w, f.K, 704, 1280) for f in m.frames] if refs else []; stored = [fill_holes(r["rgb"], r["known"], r["depth"]).clamp(0, 1) for r in stored]
    def near(j):
        """The stored pictures that share most of the view: closest in direction, then in place. The first photo wins ties."""
        c = cam(j); s = [float(c[:3, 2] @ np.asarray(f.c2w.cpu())[:3, 2]) - .05 * np.linalg.norm(c[:3, 3] - np.asarray(f.c2w.cpu())[:3, 3]) - 1e-3 * i for i, f in enumerate(m.frames)]
        out = []
        for i in np.argsort(s)[::-1]:
            if all(float((stored[i] - stored[q]).abs().mean()) > .02 for q in out): out.append(int(i))
            if len(out) == R.sink: return sorted(out)
    for go in range(2):                                          # the first round pays for compiling
        R.begin(); R.t, o, cost, gs, i, have, swaps = {}, [], [], [], 0, None, 0; torch.cuda.reset_peak_memory_stats()
        while i < (N if go else 85):
            q = 4 * n - (3 if i == 0 else 0); torch.cuda.synchronize(); t = time.perf_counter()
            if refs and i and i >= 4 * R.sink and (want := near(i + q - 1)) != have: R.show(torch.stack([stored[w] for w in want])); have, swaps = want, swaps + 1
            g = torch.stack([guide(j) for j in (range(0, q, 4) if i == 0 else range(i + 3, i + q, 4))]); o.append(R.draw(g, guide(0, K, 704, 1280) if i == 0 else None)); torch.cuda.synchronize(); cost.append(time.perf_counter() - t); gs.append(g); i += q
    if back:
        import lpips
        L = lpips.LPIPS(net="alex", verbose=False).cuda(); v = torch.cat(o); f = lambda x: x.permute(0, 3, 1, 2).float().cuda() / 127.5 - 1; js = range(8, N // 2 - 24, 12)
        two = [float(L(f(v[j:j + 1]), f(v[N - 1 - j:N - j]))) for j in js]; print(f"{name}: two visits to the same pose differ by LPIPS {np.mean(two):.3f} (worst {max(two):.3f}, {len(two)} poses)")
    if refs: print(f"stored pictures swapped {swaps} times")
    c = np.array(cost[8:]); o = torch.cat(o).cpu().numpy(); gs = (torch.cat(gs) * 255).byte().cpu().numpy()
    print(f"{name}: {c.mean() * 1000:.0f} ms per {4 * n} frames, slowest {c.max() * 1000:.0f} = {4 * n / c.mean():.1f} fps, all included; {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
imageio.mimwrite(OUT / f"{name}.mp4", list(o), fps=24, codec="libx264", quality=8, macro_block_size=None)
small = lambda a: np.asarray(Image.fromarray(a).resize((640, 352), Image.LANCZOS)); at = [int(len(o) * q) // 4 * 4 for q in (.06, .13, .25, .38, .5, .63, .75, .87, .98)]
Image.fromarray(np.vstack([np.hstack([np.vstack([small(gs[j // 4]), small(o[j])]) for j in at[a:a + 3]]) for a in (0, 3, 6)])).save(OUT / f"{name}.jpg", quality=88)
