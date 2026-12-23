"""Is the street the same street when you walk back along it? A same-pose revisit score cannot tell. This compares the frames
drawn on the way back with what was already known sharply before the player turned: the painted start station.

Same walk, same seed, one run per kind. `nearest` = Recall as it is. `cover` = other stored frames that saw these surfaces fill
its gaps. `station` = for a view being drawn for the first time, what the station holds sharply goes over the film, not under it.
`hold6`, `hold4` = the same, and those patches start from the station's picture at noise 0.625 or 0.4, everything else from noise.
python audit/other_side.py <mem at one spot> <scene.txt> <heading> <metres> <out folder> [kinds]"""
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio, lpips, numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.imagine import _dilate, _erode
from neural.lift import Lifter
from neural.memory import Memory, look_pose, pixel_rays
ROUTE = os.environ.get("ROUTE", "straight")
from audit.used import SKY, Film, Recall, Walker

src, scene, head, far, out = sys.argv[1], open(sys.argv[2]).read().strip(), float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
fwd, left = look_pose((0, 0, 0), head)[:2, 2], -look_pose((0, 0, 0), head)[:2, 0]
P = lambda along, side, yaw: look_pose((*(np.array([0, -20.]) + fwd * along + left * side), 1.65), head + yaw)
ease = lambda x: x * x * (3 - 2 * x); n = int(far / 1.4 * 24); path, tag = [], []
def leg(name, k, fn): path.extend(fn(i / k) for i in range(k)); tag.extend([name] * k)
leg("stand", 24, lambda x: P(0, 0, 0)); leg("out", n, lambda x: P(far * x, 1.5 * ease(min(1, x * 3)), 0))
leg("turn", 96, lambda x: P(far, 1.5 + ease(x), 180 * ease(x))); leg("back", n, lambda x: P(far * (1 - x), 2.5 - 2.5 * ease(max(0, x * 3 - 2)), 180))
if ROUTE == "corner":                                # out, left into the side street, back out of it, and home the way we came
    path, tag, m = [], [], int(12 / 1.4 * 24); Q = lambda s, yaw: (lambda p: (p.__setitem__((slice(0, 2), 3), p[:2, 3] + left * s), p)[1])(P(far, 0, yaw))
    leg("stand", 24, lambda x: P(0, 0, 0)); leg("out", n, lambda x: P(far * x, 0, 0)); leg("left", 72, lambda x: P(far, 0, 90 * ease(x))); leg("side", m, lambda x: Q(12 * x, 90))
    leg("turn", 96, lambda x: Q(12, 90 + 180 * ease(x))); leg("side_back", m, lambda x: Q(12 * (1 - x), 270)); leg("right", 72, lambda x: P(far, 0, 270 - 90 * ease(x))); leg("back", n, lambda x: P(far * (1 - x), 0, 180))
T = 5 + 8 * ((len(path) - 5) // 8); path, tag = path[:T], tag[:T]


class Cover(Film):
    """Nearest frames first; then whatever other frames saw these surfaces, z-buffered together."""

    def recall(self, c2w, K, h, w, state=None, zones=None):
        a = super().recall(c2w, K, h, w, state, zones)
        if not self.frames or float(a["known"].float().mean()) > 0.995:
            return a
        r = Memory.render(self, c2w, K, h, w, state, limit=24, allow_sky=False, zones=zones)
        new = r["known"] & ~a["known"]
        c, every = self._t(c2w), self.frames
        rays = pixel_rays(self._t(K), h, w) @ c[:3, :3].T
        self.frames = [every[i] for i in np.argsort(self.distance(c))[:self.nearest]]
        new &= ~self.seen_empty(c[:3, 3] + rays * torch.where(new, r["depth"], 1e4)[..., None])
        self.frames = every
        return {k: torch.where(new[..., None] if v.dim() == 3 else new, r[k], v) for k, v in a.items()}


class StationFirst(Recall):
    """The model's own fresh inventions may not cover what was known before them."""

    def guide(self, c2w, h=704, w=1280, state=None, allow_sky=True, zones=None, film=True, quick=False):
        g = super().guide(c2w, h, w, state, allow_sky, zones, film, quick)
        if quick:
            return g
        b = self.hint.render(c2w, self.K, h, w, state, allow_sky=allow_sky, zones=zones)
        take = _dilate(_erode(b["known"] & (b["sharp"] > 0.45), 3), 3) & b["known"]
        return {"rgb": torch.where(take[..., None], b["rgb"].clamp(0, 1), g["rgb"]), "depth": torch.where(take, b["depth"], g["depth"]),
                "seen": torch.where(take, b["sharp"], g["seen"]), "known": g["known"] | take, "hold": torch.where(take & torch.isfinite(b["depth"]), b["sharp"], 0.0)}


class Hold(Walker):
    """First visits start from noise only where nothing was known sharply."""
    low = 0.4

    def step(self, poses, ahead):
        R, first, m = self.R, self.R.at == 0, len(poses)
        if self.known(poses) <= self.near:
            return super().step(poses, ahead)
        at = list(poses) + ahead if first else list(poses[3:]) + ahead
        g = [self.rec.guide(p) for p in at]; pics = torch.stack([x["rgb"] for x in g])
        if not first:
            g, pics = [g[0]] * 3 + g, torch.cat([pics[:1]] * 3 + [pics])                 # the encoder never uses these three
        s = torch.nn.functional.avg_pool2d(torch.stack([x["hold"] for x in g[:m]])[:, None], 32)[:, 0]
        s = torch.cat([s[:1], s[1:].unflatten(0, (-1, 4)).amin(1)]) if first else s.unflatten(0, (-1, 4)).amin(1)
        level = torch.where(s > 0.7, self.low, torch.where(s > 0.4, 0.625, 1.0))
        R.sig = [1.0, 0.625] + ([self.low] if self.low < 0.6 else [])
        f = R.tae.decode(R.step(R.tae.encode(pics[:m], pics[m:]), R.control(pics[:m]), level))
        for k in range(0 if first else 3, m, 4):
            self.rec.store(f[k], poses[k], g[k], self.scene)
        return f, {"held": float((level < 1).float().mean())}


def walk(kind):
    rec = (StationFirst if kind in ("station", "hold4", "hold6") else Recall)(hint, L, hint.frames[0].K)
    if kind == "cover":
        rec.film = Cover("cuda", 3)
    W, o, kept, i = (Hold if kind.startswith("hold") else Walker)(R, rec, scene), [], [], 0
    W.low = {"hold6": 0.625}.get(kind, 0.4)
    R.begin()
    while i < T:
        m = 5 if i == 0 else 8
        f, s = W.step(path[i:i + m], (path[i + m:i + m + 3] + [path[-1]] * 3)[:3])
        o.append(f.cpu()); i += m
        kept += [tag[i - 1]] * (len(rec.film.frames) - len(kept))
    return torch.cat(o), rec.film, kept


def judge(film, kept, name):
    """Stored frames against what the start station holds sharply, sky left out."""
    pr = lambda x: x.permute(2, 0, 1)[None] * 2 - 1
    def evidence(c):
        r = hint.render(c, K, 704, 1280)
        return r, r["known"] & (r["depth"] < 60) & (r["sharp"] > 0.45)
    def compare(f, r, ok):
        x = f.rgb.float() / 255; z = torch.where(torch.isfinite(f.depth), f.depth, SKY)
        m = net(pr(x), pr(torch.where(ok[..., None], r["rgb"].clamp(0, 1), x)))[0, 0]      # differs from the frame only where there is evidence
        return float(ok.float().mean()), float(m[ok].mean()), float(((torch.log(z) - torch.log(r["depth"])).abs() > 0.25)[ok].float().mean())
    print(name)
    for what in dict.fromkeys(t for t in tag if t != "stand"):
        legs = ("stand", "out") if what == "out" else (what,)
        fr = [f for f, t in zip(film.frames, kept) if t in legs]; ev = [evidence(f.c2w) for f in fr]; use = [i for i, e in enumerate(ev) if float(e[1].float().mean()) > 0.05]
        if len(use) < 2:
            print(f"   {what}: {len(fr)} frames stored, nothing to compare", flush=True); continue
        v = np.array([compare(fr[i], *ev[i]) for i in use]); c = np.array([compare(fr[(i + len(fr) // 2) % len(fr)], *ev[i]) for i in use])
        print(f"   {what}: {len(use)} of {len(fr)} frames, station sharp on {v[:, 0].mean() * 100:.0f}% of the view. LPIPS there {v[:, 1].mean():.2f} (frame from elsewhere {c[:, 1].mean():.2f}); depth off by over 25% on {v[:, 2].mean() * 100:.0f}% ({c[:, 2].mean() * 100:.0f}%)", flush=True)
    return [(fr[k].rgb.cpu().numpy(), (torch.where(ev[k][1][..., None], ev[k][0]["rgb"].clamp(0, 1), 0.1) * 255).byte().cpu().numpy()) for k in np.linspace(0, len(fr) - 1, 6).astype(int)]


with gpu_lock(), torch.no_grad():
    t0 = time.time(); R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
    R.set_prompt(scene + " Unedited documentary video, first-person walking view."); R.to_gpu(); L = Lifter()
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda()
    hint = Memory.load(src); K = hint.frames[0].K; rows = []
    for kind in sys.argv[6:] or ("nearest", "station"):
        o, film, kept = walk(kind); film.save(out / f"film_{kind}")
        for tag_, col in zip((f"{kind}: drawn on the way back", "what the start station holds sharply"), zip(*judge(film, kept, kind))):
            im = Image.fromarray(np.hstack(col)).resize((2400, 220), Image.LANCZOS); ImageDraw.Draw(im).text((6, 6), tag_, fill=(255, 0, 0)); rows.append(np.asarray(im))
        imageio.mimwrite(out / f"walk_{kind}.mp4", list(o.numpy()), fps=24, codec="libx264", quality=8, macro_block_size=None)
    Image.fromarray(np.vstack(rows)).save(out / "sheet.jpg", quality=92)
    print(f"{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
