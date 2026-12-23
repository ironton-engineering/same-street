"""One load, many looks: walks the same camera path with different settings and lays the pictures side by side.
python live/bench_look.py <folder of painted pictures> [heading] [variant ...]   -> live/out/look/<variant>.jpg, table.json"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from live.render import LiveRenderer, encode_prompt
from live.weather import Air
from neural.film import Painted, Recall, Walker
from neural.lift import Lifter
from neural.memory import look_pose
src, head = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
SETS = dict(plain=dict(true=False, sky=0.0), sky=dict(true=False, sky=.55), all=dict(true="all", sky=.55), broad=dict(true="broad", sky=.55), low=dict(true="all", sky=.55, sure=.35))
want = sys.argv[3:] or ["plain", "sky", "all"]; OUT = ROOT / "live/out/look"; OUT.mkdir(parents=True, exist_ok=True)
meta = json.loads(str(np.load(next(iter(sorted(src.glob("kf_*.npz")))))["meta"])); scene = meta["prompt"] + (" Unedited documentary video, first-person walking view." if "Unedited" not in meta["prompt"] else "")
R = LiveRenderer(chunk=2, window=8, sink=2, start=[1000., 625.])
def route(o):
    """8 m out, half a turn at 60 degrees a second, 8 m back -> poses"""
    d = np.array([np.cos(np.radians(head)), np.sin(np.radians(head)), 0]); p, a, out = o.copy(), head, []
    for n, go, turn in ((8, 0, 0), (17 * 8, 1, 0), (9 * 8, 0, -2.5), (17 * 8, -1, 0)):
        for _ in range(n): p = p + d * go * 1.4 / 24; a += turn; out.append(look_pose(p, a))
    return out
table = {}
with gpu_lock(), torch.no_grad():
    encode_prompt(scene); R.set_prompt(scene); R.to_gpu(); hint = Painted.load(src); L = Lifter(); path = route(hint.frames[0].c2w[:3, 3].cpu().numpy())
    for name in want:
        s = SETS[name]; rec = Recall(hint, L, hint.frames[0].K); W = Walker(R, rec, scene); W.true = s["true"]; rec.sky_hold = s["sky"]; air = Air(hint.sky, blows=head + 70)
        if "sure" in s: rec.sure = s["sure"]
        R.begin(); i, shots, cost, info, col = 0, [], [], [], []
        when = {}
        W.air = lambda rgb, depth, p: air(rgb, depth, p, rec.K, when[id(p)])
        while i + 11 <= len(path):
            m = 8 - (3 if i == 0 else 0); when = {id(p): (i + k) / 24 for k, p in enumerate(path[i:i + m + 3])}
            g = rec.guide(path[i + m - 1], hold=True) if (i // 8) % 4 == 0 else None
            torch.cuda.synchronize(); t = time.perf_counter(); f, q = W.step(path[i:i + m], path[i + m:i + m + 3]); torch.cuda.synchronize(); cost.append(time.perf_counter() - t); info.append(q)
            if g is not None:
                b = hint.render(path[i + m - 1], rec.K, 704, 1280); k = b["known"] & torch.isfinite(b["depth"]); a = f[-1].float() / 255
                col.append([round(float(v), 3) for v in ((a - b["rgb"])[k].mean(0).tolist() + [a.mean(-1).std() / max(float(b["rgb"].mean(-1).std()), 1e-3)])])
                shots.append(torch.cat([f[-1][::3, ::3], (g["rgb"][::3, ::3] * 255).byte()], 0).cpu().numpy())
            i += m
        while len(shots) % 7: shots.append(np.zeros_like(shots[0]))
        Image.fromarray(np.vstack([np.hstack(shots[j:j + 7]) for j in range(0, len(shots), 7)])).save(OUT / f"{name}.jpg", quality=88)
        c = np.array(col); table[name] = dict(colour_minus_painted=c[:, :3].mean(0).round(3).tolist(), last=c[-3:, :3].mean(0).round(3).tolist(), contrast=float(c[:, 3].mean().round(2)), ms_new=round(1000 * float(np.median([x for x, q in zip(cost, info) if not q["recalled"]]))), refused=rec.refused, twice=sum(q.get("tries", 1) > 1 for q in info), held=round(float(np.mean([q.get("held", 0) for q in info])), 2))
        print(name, json.dumps(table[name]), flush=True)
(OUT / "table.json").write_text(json.dumps(table, indent=1))
