"""What tears the shapes on the way between painted places? The same moment of a recorded run, its guide drawn in several ways on the processor.

python live/torn.py <street folder> <run folder> <out.jpg> <versions, e.g. abcd> <frame> <frame> ...
a  the painted guide as in the game (without what was walked before, which a recording does not hold)
b  the nearest place alone, no second place fills in
c  as b, nothing drawn where neighbouring pixels jump in distance: holes, dark, instead of stretched skin
d  as b, building fronts moved onto flat upright planes fitted to the distances (live/flat.py)
e  as a, with the flat fronts in every place
g  the game's whole guide: the frames shown on the way here, as the game stored them, and the painting over them where it is sharp. The game measures
   their distances with a network; here they get the painting's own.   m  the same picture, blue what comes from walked frames, dark what starts from pure noise"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import cpu_card  # noqa: F401  before the memory is loaded
import cv2
import numpy as np
import torch
import torch.nn.functional as F

import neural.memory as M
from live import flat
from neural.film import SKY, Door, Painted, Recall
from neural.memory import fill_holes
from world.emergent import EmergentWorld


def read(p, near):
    with np.load(p) as z:
        m = json.loads(str(z["meta"]))
        return (m, {k: z[k] for k in ("rgb", "depth", "own", "c2w", "K")}) if m["spot"] in near else None


def load(street, near):
    """Only these places, unpacked by several hands at once."""
    with ThreadPoolExecutor(8) as pool: got = [r for r in pool.map(lambda p: read(p, near), sorted((street / "mem").glob("kf_*.npz"))) if r]
    return got


def build(got, street, change=None):
    mem = Painted("cpu", 9999)
    for m, d in got:
        depth = d["depth"] if change is None else change[id(d)]
        mem.add(torch.from_numpy(d["rgb"]), torch.from_numpy(depth).float(), d["c2w"], d["K"], torch.from_numpy(d["own"]), m["prompt"], m["state"], m.get("zone"), sky=False, spot=m["spot"])
    s = np.load(street / "mem/sky.npz"); mem.sky.rgb, mem.sky.have = torch.from_numpy(s["rgb"]), torch.from_numpy(s["have"]); mem.sky.height = None if np.isnan(s["height"]) else float(s["height"]); mem.sky._build()
    return mem


def cut(mem, limit=0.006):
    """Every triangle whose corners differ in distance more than a flat piece of wall seen at that slant would."""
    for f in mem.frames:
        pts, uv, tris = f.mesh; z = (pts - f.c2w[:3, 3]).norm(dim=-1); t = z[tris.long()]; a, b, c = (pts[tris[:, j].long()] for j in range(3))
        n = torch.cross(b - a, c - a, dim=-1); n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9); v = a - f.c2w[:3, 3]; slant = ((n * v).sum(-1) / v.norm(dim=-1).clamp(min=1e-6)).abs()
        jump = (t.amax(1) - t.amin(1)) / t.amin(1).clamp(min=.1); ground = n[:, 2].abs() > .8
        f.mesh = pts, uv, tris[(jump < limit) | (slant > .17) | ground & (slant > .02)]


@torch.no_grad()
def main():
    torch.set_num_threads(4); street, run, out, ways, want = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], [int(v) for v in sys.argv[5:]]
    log = np.fromfile(run / "frames.f64"); log = log[:len(log) // 18 * 18].reshape(-1, 18); poses, K = log[:, :16].reshape(-1, 4, 4), np.array(json.loads((run / "K.json").read_text()))
    spots, doors = json.loads((street / "spots.json").read_text()), json.loads((street / "doors.json").read_text()); rooms = {d["target_zone"] for d in doors}; outside = [q for q in spots if q["zone"] not in rooms]
    far = lambda n: sorted(outside, key=lambda q: np.hypot(*(np.array(q["pos"][:2]) - poses[n][:2, 3])))
    t = time.time(); got = load(street, {q["spot"] for n in want for q in far(n)[:3]}); print(f"{len(got)} pictures read, {time.time() - t:.0f} s", flush=True)
    w = EmergentWorld.from_spec(ROOT / "specs/coral_mile", device="cpu", memory=None); w.add_doors(doors); w.player.room_id = None; pics = {}
    def draw(name, mem, most, lean, holes):
        rec = Recall(mem, None, K); rec.faint, rec.sky_hold = True, .55
        for n in want:
            t, p = time.time(), poses[n]; w.player.pos[:] = p[:3, 3] - [0, 0, 1.65]; rec.doors = [Door(d, mem._t) for d in w.doorways()]; z, sky, ds = rec.side(p, w.own_zone_ids(), True)
            by = M.Memory._by_spot; Painted._by_spot = (lambda s, *a, **k: by(s, *a[:7], most)) if most == 1 else FULL
            b = rec.painted(p, 704, 1280, dict(w.state), sky, z, ds, limit=8); r = fill_holes(b["rgb"], b["known"], b["depth"]).clamp(0, 1)
            if holes: r = torch.where(b["known"][..., None], r, torch.tensor([.12, .12, .14]))
            pics[name, n] = (r.numpy() * 255).astype(np.uint8); np.savez(ROOT / f"live/out/jobs/torn/{name}_{n}.npz", rgb=pics[name, n], depth=b["depth"].numpy(), known=b["known"].numpy(), src=b["src"].numpy(), sharp=b["sharp"].numpy())
            print(f"{name} frame {n}: open {100 * float((~b['known']).float().mean()):.0f}%, {time.time() - t:.0f} s", flush=True)
    def walked(mem, many=8):
        """The guide with the frames shown before it in the film."""
        from live.show_detail import shown
        for n in want:
            t, start = time.time(), n - (n - 5) % 8; c = poses[n]; dist = np.linalg.norm(poses[:start, :3, 3] - c[:3, 3], axis=1); same = poses[:start, :3, 2] @ c[:3, 2]
            at = [k for k in np.argsort(dist + 2 * (1 - same)) if log[k, 17] == 0 and (k - 5) % 8 in (3, 7) and same[k] > .3 and dist[k] < 5]; use = []
            for k in at:
                if len(use) < many and all(np.linalg.norm(poses[k][:3, 3] - poses[j][:3, 3]) >= .3 or poses[k][:3, 2] @ poses[j][:3, 2] < .9 for j in use): use.append(int(k))
            f, rec = shown(run, set(use)), Recall(mem, None, K); rec.faint, rec.sky_hold, rec.spare, rec.home = True, .55, True, 1.0; kw = dict(state=dict(w.state), allow_sky=True, zones=w.own_zone_ids())
            for k in sorted(use):
                w.player.pos[:] = poses[k][:3, 3] - [0, 0, 1.65]; rec.doors = [Door(d, mem._t) for d in w.doorways()]; z, sky, ds = rec.side(poses[k], kw["zones"], True); b = rec.painted(poses[k], 704, 1280, kw["state"], sky, z, ds, limit=8)
                rec.film.add(torch.from_numpy(f[k]), torch.where(b["known"], b["depth"], torch.nan).nan_to_num(SKY, posinf=SKY).clamp(max=SKY), poses[k], K, b["known"], "", kw["state"], None)
            w.player.pos[:] = c[:3, 3] - [0, 0, 1.65]; rec.doors = [Door(d, mem._t) for d in w.doorways()]; g = rec.guide(c, hold=True, **kw); a = rec.film.recall(mem._t(c), rec.K, 704, 1280, kw["state"], kw["zones"])
            paint = g["hold"] > 0; pics["g", n] = (g["rgb"].numpy() * 255).astype(np.uint8); m = g["rgb"].clone(); film = a["known"] & ~paint; m[film] = m[film] * .5 + torch.tensor([0, .1, .5]); m[g["hold"] <= .25] *= .6
            for name, x in (("g", g["rgb"]), ("m", m)): np.savez(ROOT / f"live/out/jobs/torn/{name}_{n}.npz", rgb=(x.clamp(0, 1).numpy() * 255).astype(np.uint8), hold=g["hold"].numpy(), seen=g["seen"].numpy(), film=a["rgb"].numpy(), filmed=a["known"].numpy())
            h = torch.nn.functional.avg_pool2d(g["hold"][None, None], 32)[0, 0]
            print(f"g frame {n}: walked frames {sorted(use)}, held by the painting {100 * float(paint.float().mean()):.0f}%, by walked frames {100 * float(film.float().mean()):.0f}%; patches that start at .4 {100 * float((h > .7).float().mean()):.0f}%, .625 {100 * float(((h > .4) & (h <= .7)).float().mean()):.0f}%, .83 {100 * float(((h > .25) & (h <= .4)).float().mean()):.0f}%, from noise {100 * float((h <= .25).float().mean()):.0f}%, {time.time() - t:.0f} s", flush=True)
    FULL = Painted._by_spot; (ROOT / "live/out/jobs/torn").mkdir(parents=True, exist_ok=True); mem = None
    if set(ways) & set("abcg"):
        t = time.time(); mem = build(got, street); print(f"built, {time.time() - t:.0f} s", flush=True)
    if "a" in ways: draw("a", mem, 3, True, False)
    if "g" in ways: walked(mem)
    if "b" in ways: draw("b", mem, 1, False, False)
    if "c" in ways: cut(mem); draw("c", mem, 1, False, True)
    if set(ways) & set("de"):
        t = time.time(); mem = build(got, street, flat.straighten(got)); print(f"straightened, {time.time() - t:.0f} s", flush=True)
        if "d" in ways: draw("d", mem, 1, False, False)
        if "e" in ways: draw("e", mem, 3, True, False)
    from live.show_detail import shown
    f, rows = shown(run, set(want)), []
    for n in want:
        row = []
        for name, title in (("s", "shown"), ("a", "a as in the game"), ("b", "b nearest place only"), ("c", "c holes at jumps"), ("d", "d flat fronts"), ("e", "e as a, flat fronts"), ("g", "the game's guide"), ("m", "its sources")):
            q = ROOT / f"live/out/jobs/torn/{name}_{n}.npz"
            if name != "s" and not q.exists(): continue
            x = cv2.resize(f[n] if name == "s" else np.load(q)["rgb"], (640, 352), interpolation=cv2.INTER_AREA); cv2.rectangle(x, (0, 0), (12 + 11 * len(title), 26), (0, 0, 0), -1); row.append(cv2.putText(x, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 1, cv2.LINE_AA))
        rows.append(np.hstack(row))
    cv2.imwrite(str(out), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
