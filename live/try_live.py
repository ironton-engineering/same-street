"""Run the live renderer over the test walk. Args: one or more tag:key=value,key=value | street=folder | latents=60 loops=1
Per setting: speed with everything but display, likeness to the memory, and a video of memory | output."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from live.gpu import gpu_lock
from live.render import LiveRenderer
from live.walk import MIAMI, Memory, pictures
OUT = ROOT / "live/out/walk"; OUT.mkdir(parents=True, exist_ok=True)
G = dict(a.split("=") for a in sys.argv[1:] if ":" not in a); L, loops = int(G.get("latents", 60)), int(G.get("loops", 1)); street = Path(G.get("street", MIAMI))
CFG = {a.split(":")[0]: dict(p.split("=") for p in a.split(":")[1].split(",") if p) for a in sys.argv[1:] if ":" in a}
PEOPLE = "First-person video walking down a busy street. Many pedestrians in summer clothes stroll along the pavements and cross the road, cars drive past. "
R = LiveRenderer(); import lpips
fine = lambda x: float((x - F.avg_pool2d(x, 5, 1, 2)).abs().mean())
with gpu_lock():
    R.set_prompt((street / "scene.txt").read_text()); R.to_gpu(); m = Memory.load(street / "mem"); K = m.frames[0].K; net = lpips.LPIPS(net="alex", verbose=False).cuda(); fix = R.tae.fix
    for tag, c in CFG.items():
        R.fast = None; R.set_prompt((PEOPLE if c.get("people") else "") + (street / "scene.txt").read_text())
        R.n, R.window, R.sink = int(c.get("chunk", 3)), int(c.get("window", 18)), int(c.get("sink", 6)); R.commit, R.quick, R.compile = c.get("commit", "step"), c.get("fast", "1") == "1", c.get("compile", "1") == "1"
        R.sig = [float(v) / 1000 for v in c.get("start", "400").split("+")]; R.tae.fix = fix if c.get("fix", "1") == "1" else None; peek = c.get("peek", "0") == "1"
        per = L * 4; N = per * loops; R.cache = R.fast = None; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); R.timed = True; R.begin(); R.t.clear(); u = lambda j: (j / per) % 1
        i, outs, mems, lp, fr = 0, [], [], [], []
        while i + 4 * R.n <= N:
            n = 4 * R.n - (3 if i == 0 else 0); torch.cuda.synchronize(); t = time.perf_counter()
            rgb, _ = pictures(m, K, [u(j) for j in range(i, i + n + (3 if peek else 0))]); R._tick("memory", t)
            o = R.chunk(rgb[:n], rgb[n:] if peek else None); i += n
            a, b = (x.permute(2, 0, 1)[None].float() for x in (rgb[n - 1], o[-1] / 255)); lp.append(float(net(a * 2 - 1, b * 2 - 1))); fr.append(fine(b) / fine(a))
            if loops == 1 or i > N - per or i <= per: outs.append(o.cpu()); mems.append((rgb[:n] * 255).byte().cpu())
        ms = {k: round(float(np.mean(v[-8:])) * 1000, 1) for k, v in R.t.items()}; tot = sum(ms.values()); q = len(lp) // loops
        res = dict(fps=round(4 * R.n / tot * 1000, 1), ms=ms, peak=round(torch.cuda.max_memory_allocated() / 2**30, 1), lpips=[round(float(np.mean(lp[k * q:(k + 1) * q])), 3) for k in range(loops)], fine=[round(float(np.mean(fr[k * q:(k + 1) * q])), 2) for k in range(loops)])
        print(tag, c, res, flush=True); (OUT / f"{tag}.json").write_text(json.dumps(res))
        o, g = (torch.cat(x).numpy() for x in (outs, mems))
        if G.get("full"): imageio.mimwrite(OUT / f"{tag}_full.mp4", o, fps=24, codec="libx264", quality=8, macro_block_size=None)
        with imageio.get_writer(OUT / f"{tag}.mp4", fps=24, codec="libx264", quality=8, macro_block_size=None) as w:
            for a, b in zip(g, o): w.append_data(np.hstack([a[::2, ::2], b[::2, ::2]]))
        Image.fromarray(np.vstack([np.hstack([g[j][::2, ::2], o[j][::2, ::2]]) for j in np.linspace(10, len(o) - 10, 6).astype(int)])).save(OUT / f"{tag}.jpg", quality=88)
