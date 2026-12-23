"""Remember finished frames, whole, and recall the nearest ones.

What the player has seen is the only fact. Every step or so the frame the video model just drew is kept complete, with its
depth. At a later pose the closest frames are moved over by the small distance between the two cameras and the model starts
from that. Painted stations are only a hint for places nobody has seen yet.
"""
from __future__ import annotations

import contextlib
import threading

import numpy as np
import torch

from .imagine import _dilate, _erode
from .lift import align_depth, ground_scale
from .memory import Keyframe, Memory, _push_pull, fill_holes, pixel_rays
from .station import _blur, _smooth_dist, _smooth_fill

SKY = 1500.0        # sky is a surface this far away, so it moves with the camera like everything else
TURN = 2.0          # metres that a turn of one radian counts for
NEAR, EMPTY = 0.05, 0.20    # share of the view that may be an invented thing in the player's face, or stand where there was only air


class Paged(Memory):
    """Memory that keeps only the pictures in use ready on the GPU (25 MB each). The rest wait in RAM (6 MB each)."""

    def __init__(self, device: str = "cuda", hot: int = 48):
        super().__init__(device)
        self.hot, self._ready = hot, {}

    def _warm(self, f: Keyframe) -> Keyframe:
        """This picture, ready to draw. The one unused for longest makes room."""
        if f.mesh is None:
            f.rgb, f.depth = f.rgb.to(self.device), f.depth.to(self.device).float()
            f.own = f.own.to(self.device)
            f.mesh = self._mesh(f)
            f.tex = torch.cat([f.rgb.permute(2, 0, 1).float() / 255, self._weight(f)[None]])[None].half()
        self._ready.pop(id(f), None)
        self._ready[id(f)] = f
        while len(self._ready) > self.hot:
            old = self._ready.pop(next(iter(self._ready)))
            old.rgb, old.depth, old.own = old.rgb.cpu(), old.depth.half().cpu(), old.own.cpu()
            old.mesh = old.tex = None
        return f

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for f in self._ready.values() for t in (f.rgb, f.depth, f.own, f.tex, *f.mesh))


class Painted(Paged):
    """The painted spots of a whole block. A spot is 28 pictures, and the nearest three are looked at together."""

    def __init__(self, device: str = "cuda", hot: int = 112):
        super().__init__(device, hot)
        self.lock = threading.RLock()               # a place may be painted while the game is looking at others (live/beyond.py)

    def add(self, *a, **k) -> int:
        with self.lock:
            i = super().add(*a, **k)
            if len(self._probe) == i:               # while it is still on the GPU
                self._probe.append(self._make_probe(self.frames[i]))
            self._warm(self.frames[i])
            return i

    def render(self, *a, **k) -> dict:
        with self.lock:
            return super().render(*a, **k)

    def _candidates(self, *a, **k) -> list[int]:
        use = super()._candidates(*a, **k)
        for i in use:
            self._warm(self.frames[i])
        return use

    MEET = 3.0          # metres: how much further the next place may be for its light and colour to count

    def _by_spot(self, c2w, K, h, w, state, allow_sky, zones, most: int = 3):
        """Two paintings are never quite equally bright. What the second place fills in takes on the light and colour of the first, and halfway
        between them, where they change over, both have leaned towards each other. Only broadly: their details would not lie on top of each other."""
        out = super()._by_spot(c2w, K, h, w, state, allow_sky, zones, most)
        at = {}
        for f in self.frames:
            if f.spot is not None and (zones is None or f.zone is None or f.zone in zones):
                at.setdefault(f.spot, f.c2w[:3, 3])
        far = sorted(zip((torch.stack(list(at.values())) - c2w[:3, 3]).norm(dim=-1).tolist() if at else (), at))[:2]
        if len(far) < 2:
            return out
        x = max(0.0, 1 - (far[1][0] - far[0][0]) / self.MEET)
        lean, second = 0.5 * x * x * (3 - 2 * x), torch.tensor([f.spot == far[1][1] for f in self.frames], device=self.device)[out["src"].long().clamp(min=0)] & (out["src"] >= 0)
        if lean == 0 and not bool(second.any()):
            return out
        k, pair = K.clone(), []
        k[:2] /= 8
        try:
            for _, s in far:
                self._only = s
                pair.append(self.render(c2w, k, h // 8, w // 8, state, 10, False, zones))
        finally:
            self._only = None
        a, b = pair
        both = (a["known"] & b["known"] & ((a["depth"] - b["depth"]).abs() < 0.1 * a["depth"]))[None, None].float()
        soft = lambda t: torch.nn.functional.avg_pool2d(torch.nn.functional.avg_pool2d(t, 25, 1, 12), 25, 1, 12)
        off = soft((b["rgb"] - a["rgb"]).permute(2, 0, 1)[None] * both) / (soft(both) + 0.05)        # fades out where they show different things
        off = torch.nn.functional.interpolate(off.clamp(-0.25, 0.25), (h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        ground = out["known"] & torch.isfinite(out["depth"])
        out["rgb"] = torch.where(ground[..., None], (out["rgb"] + torch.where(second[..., None], lean - 1, lean) * off).clamp(0, 1), out["rgb"])
        return out

    def seen_empty(self, pts, slack: float = 0.08, zones=None):
        with self.lock:
            for f in self.frames:
                if (zones is None or f.zone is None or f.zone in zones) and (self._only is None or f.spot == self._only):
                    self._warm(f)
            return super().seen_empty(pts, slack, zones)


class Film(Paged):
    """Memory whose pictures are taken nearest first instead of oldest first."""

    def __init__(self, device: str = "cuda", nearest: int = 3, hot: int = 48):
        super().__init__(device, hot)
        self.nearest, self._poses = nearest, torch.zeros(0, 4, 4, device=device)
        self._sees: dict = {}       # (frame, door) -> could the frame show that door

    def add(self, rgb, depth, c2w, K, own=None, prompt="", state=None, zone=None, sky=False, spot=None) -> int:
        i = super().add(rgb, depth, c2w, K, own, prompt, state, zone, sky=False, spot=spot)
        self._poses = torch.cat([self._poses, self.frames[i].c2w[None]])
        self._touch(i)
        return i

    def _touch(self, i: int) -> Keyframe:
        return self._warm(self.frames[i])

    def fits(self, i: int, state: dict | None, zones=None) -> tuple[bool, bool]:
        """(right place, right state). A door in the other position only matters to frames that could show it."""
        f, state = self.frames[i], state or {}
        for key, ed in self.edits.items():
            if f.state.get(key, ed.base) == state.get(key, ed.base):
                continue
            if (i, key) not in self._sees:
                lo, hi = np.array(ed.aabb[0]), np.array(ed.aabb[1])
                c, K, (h, w) = f.c2w.cpu().numpy(), f.K.cpu().numpy(), f.depth.shape
                g = np.stack(np.meshgrid(*[np.linspace(lo[k], hi[k], 5) for k in range(3)]), -1).reshape(-1, 3)
                q = (g - c[:3, 3]) @ c[:3, :3]
                front = q[:, 2] > 0.05
                u, v = q[front, 0] / q[front, 2] * K[0, 0] + K[0, 2], q[front, 1] / q[front, 2] * K[1, 1] + K[1, 2]
                self._sees[i, key] = bool(((u > -w * 0.05) & (u < w * 1.05) & (v > -h * 0.05) & (v < h * 1.05)).any())
            if self._sees[i, key]:
                return zones is None or f.zone is None or f.zone in zones, False
        return zones is None or f.zone is None or f.zone in zones, True

    def distance(self, c2w, state: dict | None = None, zones=None) -> np.ndarray:
        """Metres from every frame to this pose; infinite in another zone, 100 more with a door in the other position."""
        if not self.frames:
            return np.zeros(0)
        C, c2w = self._poses, self._t(c2w)
        turn = torch.arccos(((C[:, :3, 2] * c2w[:3, 2]).sum(-1)).clamp(-1, 1))
        d = ((C[:, :3, 3] - c2w[:3, 3]).norm(dim=-1) + TURN * turn).cpu().numpy()
        if self.edits or zones is not None:
            found = 0
            for i in np.argsort(d):
                place, same = self.fits(int(i), state, zones)
                d[i] = np.inf if not place else d[i] + 100 * (not same)
                found += place and same
                if found >= 8:
                    break
        return d

    def closest(self, c2w, state=None, zones=None) -> list[int]:
        d = self.distance(c2w, state, zones)
        return [int(i) for i in np.argsort(d, kind="stable")[:self.nearest] if np.isfinite(d[i])]

    @torch.no_grad()
    def recall(self, c2w, K, h, w, state=None, zones=None) -> dict:
        """The nearest frame moved to this pose. The next ones fill what it could not see, but never put anything in space it
        looked through: two versions of the same trunk side by side are worse than a gap."""
        c2w = self._t(c2w)
        order, every = self.closest(c2w, state, zones), self.frames
        out, rays = None, pixel_rays(self._t(K), h, w) @ c2w[:3, :3].T
        for n, i in enumerate(order):
            self.frames = every
            self.frames = [self._touch(i)]
            r = self.render(c2w, K, h, w, state, allow_sky=False)
            # A frame taken t metres away misplaces a surface z metres away by about t/z of its depth error.
            t = float((every[i].c2w[:3, 3] - c2w[:3, 3]).norm())
            r["sharp"] = r["sharp"] * (1.25 - 1.5 * t / torch.where(r["known"], r["depth"], 1.0).clamp(min=0.1)).clamp(0, 1)
            if out is None:
                out = r
                continue
            new = r["known"] & ~out["known"]
            if bool(new.any()):
                self.frames = [every[j] for j in order[:n]]
                new &= ~self.seen_empty(c2w[:3, 3] + rays * torch.where(new, r["depth"], 1e4)[..., None])
            out = {k: torch.where(new[..., None] if v.dim() == 3 else new, r[k], v) for k, v in out.items()}
        self.frames = every
        return out or {"rgb": torch.zeros(h, w, 3, device=self.device), "depth": torch.full((h, w), torch.nan, device=self.device),
                       "known": torch.zeros(h, w, dtype=torch.bool, device=self.device), "sharp": torch.zeros(h, w, device=self.device)}


class Door:
    """A door as it is drawn: the opening in the wall, the leaf turned on its hinge, and the place behind it."""

    SWING = 92.0        # degrees a leaf turns when it opens, always into the room
    WIDE = 0.75         # a door wider than this share of its height has two leaves

    def __init__(self, d: dict, t, turn=None):
        """d: one entry of EmergentWorld.doorways(). turn: id(pose) -> how far the leaf has turned, 0 shut to 1 open, while it moves."""
        self.key, self.open, self.inside, self.zones, self.sky, self.turn = d["key"], d["open"], d["inside"], list(d["zones"]), d["sky"], turn or {}
        a, b, _, top = (t(c) for c in d["leaf"])
        self.glass = bool(d.get("glass"))
        self.p, self.w, self.h = a, float((b - a)[:2].norm()), float(top[2] - a[2])
        self.own = {False: torch.stack([t(c) for c in d["leaf"]]), True: torch.stack([t(c) for c in d["inner"]]) if d.get("inner") else None}     # as painted from outside and from inside
        self.u = torch.cat([(b - a)[:2] / self.w, a.new_zeros(1)])
        n = torch.stack([self.u[1], -self.u[0], a.new_zeros(())])
        self.n = n if float(n @ t([*d["into"], 0.0])) > 0 else -n       # into the room

    def _hit(self, eye, rays, u, n, p=None, w=None):
        """Where each ray meets the upright rectangle that starts at the hinge and runs along u: depth, across 0..1, up 0..1, is it on it."""
        p, den = self.p if p is None else p, rays @ n
        k = ((p - eye) @ n) / torch.where(den.abs() < 1e-5, 1e-5, den)
        x = eye + rays * k.clamp(-1e4, 1e4)[..., None] - p
        s, v = (x @ u) / (w or self.w), x[..., 2] / self.h
        return k, s, v, (k > 0.01) & (s >= 0) & (s <= 1) & (v >= 0) & (v <= 1)

    def depth(self, eye) -> float:
        """Metres from the door's plane, positive in the room."""
        return float((eye - self.p) @ self.n)

    def before(self, eye, side: float = 0.0) -> bool:
        s = float((eye - self.p) @ self.u)
        return -side <= s <= self.w + side

    def gap(self, eye, rays):
        return self._hit(eye, rays, self.u, self.n)

    def leaf(self, eye, rays, turned: float):
        """-> depth, across 0..1, up 0..1, is it on a leaf, is it the face that points into the room when shut"""
        a = np.radians(self.SWING * turned)
        def one(way, p, w):
            u = self.u * float(way * np.cos(a)) + self.n * float(np.sin(a))
            face = float((eye - p) @ (self.n * float(np.cos(a)) - self.u * float(way * np.sin(a)))) > 0
            z, s, v, on = self._hit(eye, rays, u, torch.stack([u[1], -u[0], u.new_zeros(())]), p, w)
            return z, s, v, on, torch.full_like(on, face)
        if self.w <= self.WIDE * self.h:
            return one(1, self.p, self.w)
        (z, s, v, on, f), (z2, s2, v2, on2, f2) = one(1, self.p, self.w / 2), one(-1, self.p + self.u * self.w, self.w / 2)
        two = on2 & (~on | (z2 < z))
        return torch.where(two, z2, z), torch.where(two, 1 - s2 / 2, s / 2), torch.where(two, v2, v), on | on2, torch.where(two, f2, f)

    def pane(self, s, v, edge: float = 0.11):
        """Which part of the leaf is glass: all but a hand's width along its edges. s, v as `leaf` gives them."""
        x = (s if self.w <= self.WIDE * self.h else (s * 2) % 1) * (self.w if self.w <= self.WIDE * self.h else self.w / 2)
        w = self.w if self.w <= self.WIDE * self.h else self.w / 2
        return (x > edge) & (x < w - edge) & (v * self.h > 1.5 * edge) & (v * self.h < self.h - edge)

    def turned(self, pose) -> float:
        return self.turn.get(id(pose), 1.0 if self.open else 0.0)


class Recall:
    """hint: painted stations (Memory). film: what the player has seen. doors: those of the place the player is in, set by the game."""

    faint = False       # True: a painted surface near the eye, or in a room, keeps its layout even where it is too blurred to be held to, and an open glass door is seen through
    spare = False       # True: where the painted pictures show a new place whole, the walked ones aren't looked at
    home = 0.0          # metres round a painted place in which its painted pictures go over the walked ones on every visit. Each walked one has drifted a little

    kept = None            # a dict, while somebody wants the painted pictures of a chunk's guides afterwards (live/detail.py): id(pose) -> `painted`

    def __init__(self, hint: Memory, lifter, K, eye: float = 1.65, every: float = 0.3, nearest: int = 3):
        self.hint, self.lifter, self.K = hint, lifter, hint._t(K)
        self.film = Film(hint.device, nearest)
        self.eye, self.every, self.refused = eye, every, 0
        self.doors, self._leaves, self._rounds, self._spots = [], {}, {}, None
        self.sure = 0.35            # how sharply a painted picture must show something to be held to it
        self.sky_hold = 0.0         # how firmly a new place keeps to the shared sky: 0 lets the model make up its own clouds
        self.fov = float(2 * torch.rad2deg(torch.atan(self.K[0, 2] / self.K[0, 0])))

    @property
    def film(self) -> Film:
        return self._film

    @film.setter
    def film(self, f: Film):
        """Both memories share one list of doors, also after loading a saved film."""
        self._film = f
        self.hint.edits.update(f.edits)
        f.edits = self.hint.edits

    # ------------------------------------------------------------ doors
    def side(self, c2w, zones=None, allow_sky=True):
        """Which place this pose stands in. `zones` counts for the end of a chunk, and the player may step through a door within it.
        -> zones, sky, [(door, is the pose in the room, what is behind it, is there sky behind it)]"""
        eye = self.hint._t(c2w)[:3, 3]
        for d in self.doors:
            if d.open and abs(d.depth(eye)) < 0.8 and d.before(eye) and (d.depth(eye) > 0) != d.inside:
                return d.zones, d.sky, [(d, not d.inside, zones, allow_sky)]
        return zones, allow_sky, [(d, d.inside, d.zones, d.sky) for d in self.doors]

    def changed(self, c2w, state, zones, doors) -> list:
        """Doors that stood differently in the finished frames this pose is recalled from, or are moving now."""
        out = []
        for d, *_ in doors:
            now = (state or {}).get(d.key, "closed")
            if d.turn or any(self.film.frames[i].state.get(d.key, "closed") != now for i in self.film.closest(c2w, state, zones)):
                out.append(d)
        return out

    @torch.no_grad()
    def _picture(self, d: Door, inner: bool = False):
        """One face of the shut door, cut out of the best stored picture of it, the player's own or a painted one, and how many
        pixels a metre of it had there. A face nobody has seen looks like the other."""
        if (d.key, inner) not in self._leaves:
            self._leaves[d.key, inner] = self._face(d, inner)
        return self._leaves[d.key, inner] if self._leaves[d.key, inner] is not None or not inner else self._picture(d)

    def _face(self, d: Door, inner: bool):
        at = d.own[inner] if d.own[inner] is not None else d.own[False]
        H, W = 896, max(64, min(1024, int(896 * d.w / d.h)))
        v, s = torch.meshgrid(1 - (torch.arange(H, device=self.hint.device) + 0.5) / H, (torch.arange(W, device=self.hint.device) + 0.5) / W, indexing="ij")
        s, v = s[..., None], v[..., None]
        pts = (1 - v) * ((1 - s) * at[0] + s * at[1]) + v * ((1 - s) * at[3] + s * at[2])
        few, best = pts[8::H // 8, W // 12::W // 6].reshape(-1, 3), None
        for mem in (self.film, self.hint):
            use = [f for f in mem.frames if f.state.get(d.key, "closed") == "closed"]
            if not use:
                continue
            C, K = torch.stack([f.c2w for f in use]), torch.stack([f.K for f in use])
            c = torch.einsum("nij,npi->npj", C[:, :3, :3], few[None] - C[:, None, :3, 3])
            z = c[..., 2].clamp(min=1e-3)
            x, y = c[..., 0] / z * K[:, None, 0, 0] + K[:, None, 0, 2], c[..., 1] / z * K[:, None, 1, 1] + K[:, None, 1, 2]
            fh, fw = use[0].depth.shape
            seen = ((c[..., 2] > 0.3) & (x > 2) & (x < fw - 2) & (y > 2) & (y < fh - 2)).float().mean(1)
            face = torch.nn.functional.normalize(C[:, :3, 3] - pts.mean((0, 1)), dim=-1) @ d.n
            score = seen ** 3 * (K[:, 0, 0] * d.h / z.mean(1) / H).clamp(max=1) * (face if inner else -face).clamp(0, 1)
            for i in score.argsort(descending=True)[:6].tolist():
                if float(score[i]) < 0.02:
                    break
                f = mem._warm(use[i]) if isinstance(mem, Paged) else use[i]
                q = (pts - f.c2w[:3, 3]) @ f.c2w[:3, :3]
                g = torch.stack([(q[..., 0] / q[..., 2].clamp(min=1e-3) * f.K[0, 0] + f.K[0, 2]) / fw, (q[..., 1] / q[..., 2].clamp(min=1e-3) * f.K[1, 1] + f.K[1, 2]) / fh], -1) * 2 - 1
                look = lambda m, how: torch.nn.functional.grid_sample(m[None], g[None], mode=how, align_corners=False)[0]
                near = look(torch.stack([torch.nan_to_num(f.depth, posinf=1e4), f.own.float()]), "nearest")
                ok = (near[0] > q[..., 2] * 0.85) & (near[1] > 0.5) & (g.abs().amax(-1) < 1) & (q[..., 2] > 0.3)      # nothing stands in front, and it was his to show
                val = float(score[i]) * float(ok.float().mean()) ** 2 * (1.0 if mem is self.film else 0.7)       # what the player saw comes first, if it was as clear
                if best is None or val > best[0]:
                    best = (val, fill_holes(look(f.rgb.permute(2, 0, 1).float() / 255, "bilinear").permute(1, 2, 0), ok), float(ok.float().mean()), float(K[i, 0, 0] / z[i].mean()))
            if best is not None and best[0] > 0.7:
                break
        return None if best is None or best[2] < 0.3 else (best[1], best[3])

    def _round(self, zones):
        """Everything the painter showed of a room from its spot, as one full circle: centre, colours, metres to the surface. None if it has no spot."""
        key = tuple(sorted(zones))
        use = [f for f in self.hint.frames if f.zone in zones and getattr(f, "spot", None) is not None]
        if not use:
            return None
        if key not in self._rounds:
            use, H, W = [f for f in use if f.spot == use[0].spot], 768, 1536
            up, turn = torch.meshgrid((0.5 - (torch.arange(H, device=self.hint.device) + 0.5) / H) * np.pi, ((torch.arange(W, device=self.hint.device) + 0.5) / W * 2 - 1) * np.pi, indexing="ij")
            ray = torch.stack([up.cos() * turn.cos(), up.cos() * turn.sin(), up.sin()], -1)
            rgb, far, best = torch.zeros(H, W, 3, device=ray.device), torch.zeros(H, W, device=ray.device), torch.zeros(H, W, device=ray.device)
            for f in use:
                f = self.hint._warm(f) if isinstance(self.hint, Paged) else f
                q, (h, w) = ray @ f.c2w[:3, :3], f.depth.shape
                z = q[..., 2].clamp(min=1e-3)
                g = torch.stack([(q[..., 0] / z * f.K[0, 0] + f.K[0, 2]) / w, (q[..., 1] / z * f.K[1, 1] + f.K[1, 2]) / h], -1) * 2 - 1
                look = lambda m, how: torch.nn.functional.grid_sample(m[None], g[None], mode=how, align_corners=False)[0]
                d = look(torch.nan_to_num(f.depth.float(), nan=0.0, posinf=0.0)[None], "nearest")[0] / z
                new = (q[..., 2] > best) & (g.abs().amax(-1) < 0.99) & (d > 0)
                rgb, far, best = torch.where(new[..., None], look(f.rgb.permute(2, 0, 1).float() / 255, "bilinear").permute(1, 2, 0), rgb), torch.where(new, d, far), torch.where(new, q[..., 2], best)
            known = best > 0
            self._rounds[key] = (use[0].c2w[:3, 3], fill_holes(rgb, known), torch.where(known, far, 0.0))
        return self._rounds[key]

    def _behind(self, b, eye, rays, zones, where=None, start=None, steps: int = 72, reach: float = 9.0) -> dict:
        """What the pictures of a room leave open from here, because something stood in front of it there: follow each ray until it goes behind a
        surface the painter showed, and take the colour of that surface. A wall is carried on as a wall instead of a grey smear.
        where, start: only there, and only from this depth on (a room seen through its door begins at the door)."""
        hole = ~b["known"] if where is None else ~b["known"] & where
        spot = self._round(zones) if zones and bool(hole.any()) else None
        if spot is None:
            return b
        o, rgb, far = spot
        d, (H, W) = rays[hole], far.shape
        def at(p):
            v = p - o
            r = v.norm(dim=-1).clamp(min=1e-4)
            y = ((0.5 - torch.asin((v[..., 2] / r).clamp(-1, 1)) / np.pi) * H).long().clamp(0, H - 1)
            return r, y, ((torch.atan2(v[..., 1], v[..., 0]) / np.pi + 1) / 2 * W).long().clamp(0, W - 1)
        a = torch.full((len(d),), 0.2, device=d.device) if start is None else start[hole].clamp(min=0.2) + 0.08
        done, z, gone = torch.zeros(len(d), dtype=torch.bool, device=d.device), a + reach, torch.zeros(len(d), device=d.device)
        for n in range(steps):
            k = a + reach * n / steps                                   # depth along the view, as everywhere here
            r, y, x = at(eye + d * k[:, None])
            f = far[y, x]
            now = ~done & (f > 0) & (r > f)
            z, gone, done = torch.where(now, k, z), torch.where(now, r - f, gone), done | now
            if bool(done.all()):
                break
        _, y, x = at(eye + d * z[:, None])
        out = {k: v.clone() for k, v in b.items() if k in ("rgb", "depth", "known", "sharp", "src")}
        out["rgb"][hole], out["depth"][hole], out["known"][hole] = rgb[y, x], z, True
        out["sharp"][hole] = torch.where(done & (gone < 0.3), 0.45, 0.2)       # met the surface itself, or only the space it hides
        if "src" in out:
            out["src"][hole] = -2
        return {**b, **out}

    @torch.no_grad()
    def touched(self, c2w, h, w, doors) -> torch.Tensor | None:
        """The part of the view that looks different once these doors have moved."""
        if not doors:
            return None
        c = self.hint._t(c2w)
        rays, out = pixel_rays(self.K, h, w) @ c[:3, :3].T, torch.zeros(h, w, dtype=torch.bool, device=self.hint.device)
        for d in doors:
            out |= d.gap(c[:3, 3], rays)[3]
            if d.depth(c[:3, 3]) > 0:
                out |= d.leaf(c[:3, 3], rays, 1.0)[3]
        return _dilate(out, 12)

    @torch.no_grad()
    def painted(self, c2w, h, w, state=None, allow_sky=True, zones=None, doors=(), limit: int = 24) -> dict:
        """The painted pictures of this place, and through each open door only what lies behind it. A room was painted without knowing its door,
        so from inside the shut door is put into the wall there, unless the painter happened to show it (`inner`, live/refit_doors.py)."""
        b = self.hint.render(c2w, self.K, h, w, state, limit=limit, allow_sky=allow_sky, zones=zones)
        c = self.hint._t(c2w)
        eye, rays = c[:3, 3], pixel_rays(self.K, h, w) @ c[:3, :3].T
        if not allow_sky:
            b = self._behind(b, eye, rays, zones)
        if not any(d.turned(c2w) > 0 or inside for d, inside, *_ in doors):
            return b
        mix = lambda m, x, y: {k: torch.where(m[..., None] if v.dim() == 3 else m, x[k], v) for k, v in y.items()}
        for d, inside, beyond, sky in doors:
            turned = d.turned(c2w)
            if turned == 0 and not inside:
                continue
            k, _, _, gap = d.gap(eye, rays)
            gap = gap & ~(b["known"] & (b["depth"] < k - 0.5))                   # something stands in front of the door
            if turned > 0 and bool(gap.any()):
                r = self.hint.render(c2w, self.K, h, w, state, limit=limit, allow_sky=sky, zones=beyond)
                r["known"] = r["known"] & ~(r["depth"] < k - 0.05)
                if not sky:
                    r = self._behind(r, eye, rays, beyond, gap, k)
                b = mix(gap, r, b)
            if turned == 0 and d.own[True] is not None:
                continue
            z, s, v, on, face = d.leaf(eye, rays, turned)
            sides = [q for q in (False, True) if bool((on & (face == q)).any())]
            if not sides or any(self._picture(d, q) is None for q in sides):
                continue
            shown = b["known"] & (b["src"] != -2) if "src" in b else b["known"]       # what was filled in behind things never hides the leaf
            on = on & (gap | inside) & ~(shown & (b["depth"] < z - (0.05 if turned > 0 else 0.3)))       # shut: the painted wall is not exactly where the door is
            if bool(on.any()):
                at, col = torch.stack([s * 2 - 1, 1 - v * 2], -1)[None], torch.zeros_like(b["rgb"])
                sharp = torch.ones_like(z)
                for q in sides:
                    pic, fine = self._picture(d, q)
                    look = torch.nn.functional.grid_sample(pic.permute(2, 0, 1)[None], at, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
                    col, sharp = torch.where((face == q)[..., None], look, col), torch.where(face == q, (fine * z / self.K[0, 0]).clamp(0, 1), sharp)
                if self.faint and d.glass and turned > 0:               # an open glass door hides nothing. Drawn as a dark board half a metre away, it became a yard
                    pane = on & d.pane(s, v) & b["known"]
                    b, on = {**b, "rgb": torch.where(pane[..., None], 0.8 * b["rgb"] + 0.2 * col, b["rgb"])}, on & ~pane
                b = mix(on, {**b, "rgb": col, "depth": z, "known": on, "sharp": sharp}, b)
        return b

    @torch.no_grad()
    def guide(self, c2w, h=704, w=1280, state=None, allow_sky=True, zones=None, film=True, quick=False, hold=False, again=False) -> dict:
        """rgb with holes filled, `seen` = how well finished frames cover each pixel (0 never, 1 as sharp as the screen), depth.
        film=False: only the hint, for a place being drawn for the first time, so the model never copies its own slips. quick=True: finished frames only, no hint.
        hold=True, for a place being drawn for the first time: what the painted station shows sharply goes over the film, because
        the film there is only what the model made up a moment ago. `hold` in the result says how sharply (0 where it doesn't).
        again=True, for a place that was drawn before, right at a painted one: what is painted sharply goes over the film as on the first visit."""
        zones, allow_sky, doors = self.side(c2w, zones, allow_sky)
        hold = hold or again
        b = self.painted(c2w, h, w, state, allow_sky, zones, doors) if hold and self.spare else None
        if b is not None and float(self._sure(b).float().mean()) > 0.99:
            film, a = False, {"rgb": b["rgb"], "depth": b["depth"], "known": b["known"], "sharp": b["sharp"]}      # what it shows is laid over these below; none of it counts as walked
        else:
            a = self.film.recall(c2w, self.K, h, w, state, zones)
        moved = self.touched(c2w, h, w, self.changed(c2w, state, zones, doors))
        if moved is not None:                                           # a frame from before the door moved knows nothing about the doorway
            a = {**a, "known": a["known"] & ~moved, "depth": torch.where(moved, torch.nan, a["depth"])}
        if not film:
            a = {**a, "known": torch.zeros_like(a["known"]), "depth": torch.full_like(a["depth"], torch.nan)}
        known = a["known"]
        rgb, depth = a["rgb"], torch.where(a["depth"] > SKY / 2, torch.inf, a["depth"])
        if hold or (not (quick and film) and float(known.float().mean()) < 0.995):
            b = self.painted(c2w, h, w, state, allow_sky, zones, doors) if b is None else b
            if hold and self.kept is not None:
                self.kept[id(c2w)] = b
            # a hairline between two pieces of the same frame is filled from its sides, not from a hint
            wide = _dilate(_erode(~known, 2), 3) & ~known
            take = wide & b["known"]
            near = [i for i in self.film.closest(c2w, state, zones) if self.film.fits(i, state, zones)[1]] if film else []
            if near:                                                    # nor may a hint stand where a finished frame saw through
                rays, all_ = pixel_rays(self.K, h, w) @ self.hint._t(c2w)[:3, :3].T, self.film.frames
                self.film.frames = [self.film._touch(i) for i in near]
                take &= ~self.film.seen_empty(self.hint._t(c2w)[:3, 3] + rays * torch.where(take & torch.isfinite(b["depth"]), b["depth"], 1e4)[..., None])
                self.film.frames = all_
            rgb, depth = torch.where(take[..., None], b["rgb"], rgb), torch.where(take, b["depth"], depth)
            known = known | take
            if allow_sky and self.hint.sky.height is not None and bool((~known).any()):
                # An opening whose surroundings are partly sky is sky, never a smear of leaf colours.
                rays = pixel_rays(self.K, h, w) @ self.hint._t(c2w)[:3, :3].T
                near_sky = _push_pull((known & torch.isinf(depth)).float()[..., None], known[None, None].float(), 12)[..., 0]
                up = ~known & (near_sky > 0.3) & (rays[..., 2] > 0.02)
                rgb, depth = torch.where(up[..., None], self.hint.sky.look(rays)[0], rgb), torch.where(up, torch.inf, depth)
                known = known | up
        seen = torch.where(a["known"], a["sharp"], 0.0)
        if hold:
            over = self._sure(b, 0.6) if again else self._sure(b) | self._close(b, allow_sky) & (b["src"] != -2) if self.faint and "src" in b else self._sure(b)
            rgb, depth = torch.where(over[..., None], b["rgb"], rgb), torch.where(over, b["depth"], depth)
            seen, known = torch.where(over, b["sharp"], seen), known | over
        rgb = fill_holes(rgb, known, depth).clamp(0, 1)
        if moved is not None and not hold:
            sure = self._sure(b) & ~(a["known"]) & moved if b is not None else torch.zeros_like(known)
            return {"rgb": rgb, "seen": seen, "depth": depth, "known": known, "hold": torch.where(sure, b["sharp"], 0.0) if b is not None else torch.zeros_like(seen)}
        if hold and not again:
            return {"rgb": rgb, "seen": seen, "depth": depth, "known": known, "hold": self._held(b, self._sure(b), allow_sky), "paint": (b["rgb"], b["known"])}
        return {"rgb": rgb, "seen": seen, "depth": depth, "known": known}

    def at_home(self, c2w, zones=None) -> bool:
        """Does this pose stand right at a painted place?"""
        if not self.home:
            return False
        if self._spots is None or self._spots[0] != len(self.hint.frames):
            at = {(f.spot, f.zone): f.c2w[:3, 3] for f in reversed(self.hint.frames) if f.spot is not None}
            self._spots = len(self.hint.frames), [z for _, z in at], torch.stack(list(at.values())).cpu().numpy() if at else np.zeros((0, 3))
        _, zone, p = self._spots
        near = np.linalg.norm(p - np.asarray(c2w.cpu() if torch.is_tensor(c2w) else c2w, float)[:3, 3], axis=-1) < self.home
        return any(n and (zones is None or z is None or z in zones) for n, z in zip(near, zone))

    def _held(self, b, sure, allow_sky=True) -> torch.Tensor:
        x = torch.where(torch.isinf(b["depth"]), torch.where(b["known"], self.sky_hold, 0.0), torch.where(sure, b["sharp"], 0.0))
        return torch.where(self._close(b, allow_sky) & (x < FAINT), FAINT, x) if self.faint else x

    @staticmethod
    def _close(b, allow_sky, near: float = 8.0) -> torch.Tensor:
        """Painted, but perhaps blurred only because the eye is so close to it. Drawn from noise, a shut door seen from 60 cm became a street.
        The pavement in front of the feet comes into view 4 m ahead, so 8 m."""
        return b["known"] & torch.isfinite(b["depth"]) & ((b["depth"] < near) | (not allow_sky))

    def _sure(self, b, least: float | None = None) -> torch.Tensor:
        return _dilate(_erode(b["known"] & (b["sharp"] > (self.sure if least is None else least)), 3), 3) & b["known"]

    @torch.no_grad()
    def station(self, c2w, h=704, w=1280, state=None, allow_sky=True, zones=None) -> dict:
        """The painted station alone, for the frames between two guides."""
        zones, allow_sky, doors = self.side(c2w, zones, allow_sky)
        b = self.painted(c2w, h, w, state, allow_sky, zones, doors, limit=8)
        return {"rgb": fill_holes(b["rgb"], b["known"], b["depth"]).clamp(0, 1), "depth": b["depth"], "hold": self._held(b, self._sure(b), allow_sky)}

    @torch.no_grad()
    def between(self, c2w, near) -> dict:
        """What `station` would show, moved over from pictures one or two frames away: near = [(pose, its station or guide)], closest first."""
        c, out, done = self.hint._t(c2w), None, None
        h, w = near[0][1]["depth"].shape
        rays, K = pixel_rays(self.K, h, w) @ c[:3, :3].T, self.K
        for pose, r in near:
            s = self.hint._t(pose)
            deep = torch.where(torch.isfinite(r["depth"]), r["depth"], torch.where(torch.isinf(r["depth"]), 1e4, 30.0))
            z = torch.full((h, w), 1e4, device=c.device)
            for k in range(4):                                          # where does this ray meet what that picture shows? Three rounds settle it
                q = (c[:3, 3] + rays * z[..., None] - s[:3, 3]) @ s[:3, :3]
                u, v = q[..., 0] / q[..., 2].clamp(min=1e-3) * K[0, 0] + K[0, 2], q[..., 1] / q[..., 2].clamp(min=1e-3) * K[1, 1] + K[1, 2]
                there = deep[v.long().clamp(0, h - 1), u.long().clamp(0, w - 1)]
                if k == 3:
                    break
                p = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1) * there[..., None]
                z = ((p @ s[:3, :3].T + s[:3, 3] - c[:3, 3]) @ c[:3, 2]).clamp(min=0.05)
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (q[..., 2] > 0.05) & ((there - q[..., 2]).abs() < 0.06 * there + 0.05)
            g = torch.stack([u / w, v / h], -1)[None] * 2 - 1
            f = torch.nn.functional.grid_sample(r["rgb"].permute(2, 0, 1)[None], g, mode="bicubic", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
            hold = torch.nn.functional.grid_sample(r["hold"][None, None], g, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            new = {"rgb": f, "depth": torch.where(there > 5e3, torch.inf, z), "hold": torch.where(ok, hold, 0.0)}
            if out is None:
                out, done = new, ok
            else:
                take = ok & ~done
                out = {k: torch.where(take[..., None] if x.dim() == 3 else take, new[k], x) for k, x in out.items()}
                done = done | ok
            if float(done.float().mean()) > 0.999:
                break
        return out

    def wanted(self, c2w, state=None, zone=None) -> bool:
        d = self.film.distance(self.hint._t(c2w), state, None if zone is None else (zone,))
        return not len(d) or d.min() >= self.every

    @torch.no_grad()
    def shape(self, rgb, c2w, g) -> tuple[torch.Tensor, dict]:
        """Depth of a finished frame, in line with the guide it was drawn from."""
        c = self.hint._t(c2w)
        z = self.lifter(rgb, self.fov, quick=True)["depth"]
        old = torch.where(g["known"], g["depth"], torch.nan)
        ok = torch.isfinite(old)
        good = ok & (g["seen"] > 0.3) if float((ok & (g["seen"] > 0.3)).float().mean()) > 0.1 else ok
        z, fit = align_depth(z, old, good, ground_scale(z, self.K, c, self.eye))
        off = torch.where(good & torch.isfinite(z), torch.log(old.clamp(min=0.05)) - torch.log(z.clamp(min=0.05)), 0.0)
        same = good & torch.isfinite(z) & (off.abs() < 0.2)
        if float(same.float().mean()) > 0.05:                            # lean towards what is stored, smoothly
            field = _blur(_smooth_fill(off, same.float())[..., None], 24)[..., 0]
            z = z * torch.exp(field.clamp(-0.2, 0.2) * _smooth_dist(same, 200))
        return z, {"off": float(off[same].abs().mean()) if bool(same.any()) else 1.0, **fit}

    @torch.no_grad()
    def doubt(self, z, c2w, g, zones=None, own=None, indoors=False) -> dict:
        """What speaks against a finished frame, from what was known before it. Shares of the view.

        near:  something solid right at the eye that no guide put there. A wall the player walked up to is in the guide.
        empty: something solid where a station, or a stored frame from elsewhere, looked straight through.
        """
        s, c = 4, self.hint._t(c2w)
        z, was, known = z[s // 2::s, s // 2::s], g["depth"][s // 2::s, s // 2::s], g["known"][s // 2::s, s // 2::s]
        rays = pixel_rays(self.K, *g["depth"].shape)[s // 2::s, s // 2::s]
        ray = rays * torch.where(torch.isfinite(z), z, 1e4)[..., None]
        pts = c[:3, 3] + ray @ c[:3, :3].T
        solid = torch.isfinite(z) & (z < 60) & (pts[..., 2] > c[2, 3] - self.eye + 0.3)
        if own is not None:
            solid &= own[s // 2::s, s // 2::s]
        backed = known & (torch.log(was.clamp(min=0.05) / z.clamp(min=0.05)).abs() < 0.25)
        close = (pts[..., :2] - c[:2, 3]).norm(dim=-1) < 0.35 if indoors else ray.norm(dim=-1) < 1.5     # rooms are small: only what the body would touch
        out = {"near": float((solid & close & ~backed).float().mean())}
        fits, old = ([f for f in fs if zones is None or f.zone is None or f.zone in zones] for fs in (self.hint.frames, list(self.film._ready.values())))
        def by_distance(fs, least=0.0):                                 # all distances in one question to the card, not one for each of 800 pictures
            if not fs:
                return []
            far = (torch.stack([f.c2w[:3, 3] for f in fs]) - c[:3, 3]).norm(dim=-1).cpu().numpy()
            return [fs[i] for i in np.argsort(far, kind="stable") if far[i] > least]
        air = torch.zeros_like(solid)
        for mem, frames in ((self.hint, by_distance(fits, -1.0)[:24]), (self.film, by_distance(old, 1.0)[:8])):
            with getattr(mem, "lock", None) or contextlib.nullcontext():
                every, mem.frames = mem.frames, frames
                air |= mem.seen_empty(pts, slack=0.25)
                mem.frames = every
        return {**out, "empty": float((air & solid & ~backed).float().mean())}

    @staticmethod
    def bad(d: dict) -> float:
        """How far over the limits, 0 = fine."""
        return max(0.0, d["near"] / NEAR - 1, d["empty"] / EMPTY - 1)

    @torch.no_grad()
    def store(self, rgb, c2w, g, prompt="", state=None, zone=None, force=False, own=None, zones=None, indoors=False, made=None) -> dict | None:
        """rgb u8: the finished frame at c2w, g: the guide it was drawn from, own: False where people stand. Kept if no stored
        frame is near this pose and nothing known before speaks against it. made: its depth, if `shape` has run already."""
        if not force and not self.wanted(c2w, state, zone):
            return None
        c = self.hint._t(c2w)
        z, fit = made or self.shape(rgb, c2w, g)
        if not force and self.bad(self.doubt(z, c2w, g, zones, own, indoors)) > 0:
            self.refused += 1
            return None
        i = self.film.add(rgb, torch.where(torch.isfinite(z), z, SKY).clamp(max=SKY), c, self.K, own, prompt, state, zone)
        return {"id": i, **fit}


def levels(guides, first: bool, low: float = 0.4) -> torch.Tensor:
    """Noise level per patch: low where a finished frame shows the place sharply, 1 where nobody has seen it."""
    s = torch.stack([g["seen"] for g in guides])[:, None]
    s = torch.nn.functional.avg_pool2d(s, 32)[:, 0]                       # n h/32 w/32
    s = torch.cat([s[:1], s[1:].unflatten(0, (-1, 4)).amin(1)]) if first else s.unflatten(0, (-1, 4)).amin(1)
    return torch.where(s > 0.75, low, torch.where(s > 0.6, 0.625, torch.where(s > 0.35, 0.8333, 1.0)))


NEW = (1.0, 0.625)          # noise levels for a place nobody has seen
SURE = 0.4                  # and for one that is recalled
FAINT = 0.3                 # how sharp a blurred surface counts that keeps its layout (`Recall.faint`); it starts at the level of PEOPLE
PEOPLE = 0.8333             # and for people drawn into a recalled place


def by_patch(who: torch.Tensor, wider: int = 0) -> torch.Tensor:
    """n H W noise levels of figures, 0 where nobody is -> n H/32 W/32: the highest level in every patch a figure covers a tenth of, else 0."""
    x = who[:, None]
    if wider:
        x = torch.nn.functional.max_pool2d(x, 2 * wider + 1, 1, wider)
    return torch.where(torch.nn.functional.avg_pool2d((x > 0).float(), 32) > 0.1, torch.nn.functional.max_pool2d(x, 32), 0.0)[:, 0]


class Walker:
    """The live loop: a place shown before is recalled, anything else is drawn from noise and remembered.

    Only frames drawn from noise are stored. A frame that was itself recalled is a copy, and copies of copies fade.
    """

    def __init__(self, R, rec: Recall, scene: str = "", near: float = 0.35, hold: float | None = SURE):
        """hold: noise level for what a painted station shows sharply in a new place. None draws all of it from noise."""
        self.hold, self.R, self.rec, self.scene, self.near, self.wait = hold, R, rec, scene, near, []
        self.last = None            # the last frames shown, when the encoder hasn't followed them
        self.true = True            # hold new places to the painted colours
        self.cuts = set()           # what a new place may do without: "film" (Recall.spare), "look" (the last look ahead is moved over on a straight way), "pass" (one pass if nearly all is painted)
        self.quick = True           # pictures between two full ones are moved over instead of drawn
        self.air = None             # air(rgb, depth, pose) -> rgb: wind in the clouds and leaves of what the model starts from

    def known(self, poses, state=None, zones=None) -> float:
        """Distance from the worst of these poses to the nearest stored frame of the same place, doors as they are now."""
        film = self.rec.film
        return float(max(film.distance(p, state, self.rec.side(p, zones)[0]).min() for p in poses)) if film.frames else 99.0

    @torch.no_grad()
    def step(self, poses, ahead=None, state=None, zone=None, zones=None, allow_sky=True, later=False, over=None, tries: int = 2) -> tuple[torch.Tensor, dict]:
        """One chunk, as `_step` describes. A new place that comes out damaged is drawn once more, because the model carries on
        from its own last frames: leaving a bad one out of memory is not enough. later=True puts storing off until `settle()`."""
        R, last, waiting = self.R, self.last, len(self.wait)
        m = R.mark()
        for k in range(tries):
            f, info = self._step(poses, ahead, state, zone, zones, allow_sky, over)
            if info["recalled"] or len(self.wait) == waiting:
                break
            j = self.wait[-1]
            j["made"] = self.rec.shape(j["rgb"], j["c2w"], j["g"])
            why = self.rec.doubt(j["made"][0], j["c2w"], j["g"], zones, j["own"], j["indoors"])
            info = {**info, **why, "tries": k + 1, "bad": self.rec.bad(why)}
            if info["bad"] == 0 or k + 1 == tries:          # the last try is shown even if it is no better: the model's own memory holds that one
                break
            R.back(m)
            self.last, self.wait = last, self.wait[:waiting]
        if not info["recalled"]:
            info["kept"] = self.settle(len(self.wait) - 6) if later else self.settle()          # a frame that is never stored is a place forgotten
        return f, info

    def moving(self, g, p, allow_sky: bool):
        """The guide with the wind in it. From a room only the sky seen through an open door moves, nothing that is green on a shelf."""
        if not self.air or not (allow_sky or any(d.sky and d.turned(p) > 0 for d in self.rec.doors)):
            return g["rgb"]
        pic = self.air(g["rgb"], g["depth"], p)
        return pic if allow_sky else torch.where(torch.isinf(g["depth"])[..., None], pic, g["rgb"])

    def _step(self, poses, ahead=None, state=None, zone=None, zones=None, allow_sky=True, over=None) -> tuple[torch.Tensor, dict]:
        """poses: one per frame, 8 (5 the first time). ahead: the next 3 expected poses.

        over(rgb, depth, pose) -> (picture, mask) draws people on a guide; the mask
        covers them and their shadows. Those pixels are never stored: the next frame that sees the spot free fills it.
        """
        R, first = self.R, self.R.at == 0
        far, kw = self.known(poses, state, zones), dict(state=state, zones=zones, allow_sky=allow_sky)
        ahead = list(ahead) if ahead is not None else [poses[-1]] * 3
        whole = getattr(R.tae, "whole", False)                          # the full codec (live/codec.py) reads all pictures of this chunk and none ahead
        skip = 0 if first or whole else 3
        folk = {}                                                       # frame -> where people are
        def paint(g, p, k=None):
            pic = self.moving(g, p, allow_sky)
            pic = over(pic, g["depth"], p) if over else pic
            if isinstance(pic, tuple):
                pic, who = pic
                folk[k] = who.float() * PEOPLE if who.dtype == torch.bool else who       # the noise level each figure needs, 0 where nobody is
            return pic
        # Known, but a door stands differently now or is moving: all of it is recalled except the doorway.
        moved = 100 <= far <= 100 + self.near or far <= self.near and any(d.turn for d in self.rec.doors)
        if far <= self.near or moved:
            # The encoder looks 3 frames ahead, so after the first chunk it never uses this chunk's first 3 pictures.
            at = list(poses[skip:]) + ([] if whole else ahead)
            see = lambda p: self.rec.guide(p, quick=not moved, again=not moved and self.rec.at_home(p, self.rec.side(p, zones)[0]), **kw)
            g = [see(p) for p in at]
            if not moved:
                self._mend(g, at, kw)
            pics = torch.stack([paint(x, p, k) for k, (x, p) in enumerate(zip(g, at))])
            n = len(poses)
            if not first and self.last is not None:                     # coming from drawn frames: let the encoder catch up
                lead = None if whole else torch.stack([paint(see(p), p) for p in poses[:3]])
                R.tae.follow(self.last, lead)
            self.last = None
            z = R.tae.encode(pics) if whole else R.tae.encode(pics[:n], pics[n:]) if first else R.tae.encode(torch.cat([pics[:3], pics[:5]]), pics[5:])
            c = R.control(pics[:n] if not skip else torch.cat([pics[:3], pics[:5]]))
            own = g[:n] if not skip else [g[0]] * 3 + g[:5]
            level = levels(own, first, SURE)
            # A few unsure patches are not worth another pass over the whole picture.
            top = 0.625 if float((level > 0.5).float().mean()) > 0.05 else SURE
            R.sig, level = (list(NEW), level) if moved else ([top], level.clamp(max=top))
            if moved:                                                   # what the painted pictures show in the doorway is only drawn over
                t = torch.nn.functional.avg_pool2d(torch.stack([x.get("hold", torch.zeros_like(x["seen"])) for x in own])[:, None], 32)[:, 0]
                t = torch.cat([t[:1], t[1:].unflatten(0, (-1, 4)).amin(1)]) if first else t.unflatten(0, (-1, 4)).amin(1)
                level = torch.where(t > 0.7, level.clamp(max=SURE), torch.where(t > 0.4, level.clamp(max=0.625), level))
            if folk:                                                    # figures become people only from a high noise level
                m = by_patch(torch.stack([folk[k] for k in range(len(at))])[: n - skip])
                m = torch.cat([m[:1], m[1:].unflatten(0, (-1, 4)).amax(1)]) if first else m.unflatten(0, (-1, 4)).amax(1) if whole else torch.stack([m[0], m[1:5].amax(0)])
                level = torch.where(m > 0, m, level)
            f = R.tae.decode(R.step(z, c, level))
            if not moved:
                return f, {"recalled": True, "far": far, "passes": 1, "kept": 0}
            self._keep([(k, g[k - skip]) for k in (range(0, n, 4) if first else range(3, n, 4))], f, poses, {k + skip: m for k, m in folk.items() if k is not None}, state, zone, zones, allow_sky, over)
            return f, {"recalled": False, "far": far - 100 if far >= 100 else far, "passes": len(NEW), "kept": 0, "moved": True}
        n, at = len(poses), list(range(0, len(poses), 4) if first else range(3, len(poses), 4))
        g = [self.rec.guide(poses[k], hold=self.hold is not None, **kw) for k in at]
        R.sig, look = list(NEW), torch.stack([paint(x, poses[k], k) for x, k in zip(g, at)])
        self._anchor([(x, q, folk.get(k)) for x, q, k in zip(g, look, at)])
        # What a station holds sharply starts from its picture, all else from noise. Only the station is ever copied, never a drawn frame.
        if self.hold is not None and max(float((x["hold"] > (0.25 if self.rec.faint else 0.45)).float().mean()) for x in g) > 0.02:
            every, need = list(poses) + ahead, range(0 if whole or first or self.last is not None else 3, n + 3 * (not whole))
            full = dict(zip(at, zip(g, look)))
            b = {k: full[k][0] for k in full}
            straight = "look" in self.cuts and float((np.asarray(every[at[-1]])[:3, 2] * np.asarray(every[-1])[:3, 2]).sum()) > np.cos(np.radians(1.5))
            for k in sorted(need, key=lambda k: -k):                     # the last one is drawn in full, those between two are moved over
                if k not in b:
                    near = sorted((j for j in b if j in full or j == need[-1]), key=lambda j: abs(j - k))
                    b[k] = self.rec.station(every[k], **kw) if k == need[-1] and not straight or not self.quick or abs(near[0] - k) > 3 or self._doorway(every[k], zones) \
                        else self.rec.between(every[k], [(every[j], b[j]) for j in near[:2]])
            pic = {k: full[k][1] if k in full else paint(b[k], every[k], k) for k in need}
            stack = lambda ks: torch.stack([pic[k] for k in ks])
            if not first and self.last is not None:
                R.tae.follow(self.last, None if whole else stack(range(3)))
            z = R.tae.encode(stack(range(n) if not skip else [3] * 3 + list(range(3, n))), None if whole else stack(range(n, n + 3)))
            t = torch.nn.functional.avg_pool2d(torch.stack([b[k]["hold"] for k in range(skip, n)])[:, None], 32)[:, 0]
            t = torch.cat([t[:1], t[1:].unflatten(0, (-1, 4)).amin(1)]) if first else t.unflatten(0, (-1, 4)).amin(1) if whole else torch.stack([t[0], t[1:].amin(0)])
            level = torch.where(t > 0.7, self.hold, torch.where(t > 0.4, 0.625, torch.where(t > 0.25, PEOPLE, 1.0) if self.rec.faint else 1.0))
            if folk:
                m = by_patch(torch.stack([torch.stack([folk[k] for k in ks if k in folk]).amax(0) for ks in ([range(1), range(1, 5)] if first else [range(skip, 4), range(4, 8)])]), 12)
                level = torch.where(m > 0, m, level)
            free = float((level > 0.625).float().mean())                # the share nobody has painted, or where a rough figure stands
            if "pass" in self.cuts and not first and free < 0.05 and not (folk and float(m.max()) > 0.625):
                R.sig, level = [0.625], level.clamp(max=0.625)
            z = R.step(z, R.control(look, 1), level)
            f, held = R.tae.decode(z), float((level < 1).float().mean())
            R.learn(z, f)
            self.last = None
        else:
            f, held, free = R.draw(look, g[0]["rgb"] if first else None), 0.0, 1.0
            self.last = f[-5:].float() / 255
        R.anchor = None
        self._keep(list(zip(at, g)), f, poses, folk, state, zone, zones, allow_sky, over)
        return f, {"recalled": False, "far": far, "passes": len(R.sig), "kept": 0, "held": held, "free": free}

    def _mend(self, g, at, kw):
        """Where somebody stood when a place was first drawn, nothing was stored. The painted pictures fill that, not a blur."""
        gaps = [_dilate(_erode(~x["known"], 4), 5) & ~x["known"] for x in g]
        if max(float(m.float().mean()) for m in gaps) < 0.002:
            return
        ends = {k: self.rec.station(at[k], **kw) for k in {0, len(at) // 2, len(at) - 1}}
        for k, (x, m) in enumerate(zip(g, gaps)):
            near = sorted(ends, key=lambda j: abs(j - k))[:2]
            b = ends[k] if k in ends else self.rec.between(at[k], [(at[j], ends[j]) for j in near])
            edge = _blur(m.float()[..., None], 4).clamp(0, 1) if bool(m.any()) else None
            if edge is not None:
                edge = torch.maximum(edge, m.float()[..., None])
                x["rgb"], x["depth"] = torch.lerp(x["rgb"], b["rgb"], edge), torch.where(m, b["depth"], x["depth"])

    def _doorway(self, pose, zones) -> bool:
        """Is a door moving, or is the player in one? Then no two frames show the same place."""
        eye = self.rec.hint._t(pose)[:3, 3]
        return any(d.turn or d.open and abs(d.depth(eye)) < 1.0 and d.before(eye, 0.5) for d in self.rec.doors)

    def _anchor(self, shown):
        """The painted pictures' broad colours, for the model to keep to in a new place. shown: [(guide, picture given, where people are)]"""
        if not self.true or any("paint" not in g for g, *_ in shown):
            return
        small = lambda x: torch.nn.functional.avg_pool2d(x[None], 16)[0]
        want, w = [], []
        for g, pic, folk in shown:
            rgb, known = g["paint"]
            sky = torch.isinf(g["depth"])
            m = (known | sky) & (folk == 0) if folk is not None else known | sky
            m = m.float()[None]
            k = small(m)
            want.append(small(torch.where(sky[..., None], pic, rgb).permute(2, 0, 1) * m) / k.clamp(min=1e-3)); w.append(k * (k > 0.5))
        self.R.anchor = torch.stack(want), torch.stack(w), self.true if isinstance(self.true, str) else "all"

    def _keep(self, pairs, f, poses, folk, state, zone, zones, allow_sky, over):
        """Line up finished frames for storing. Not those with a door still moving, nor those from the other side of the door just passed."""
        if over and not folk:
            return
        for k, g in pairs:
            if any(d.turn and d.turned(poses[k]) not in (0.0, 1.0) for d in self.rec.doors) or self.rec.side(poses[k], zones, allow_sky)[0] is not zones:
                continue
            own = ~_dilate(folk[k] > 0, 16) if k in folk else None          # the model draws people a little wider than the figure
            self.wait.append(dict(rgb=f[k].clone(), c2w=np.array(poses[k], dtype=np.float32), g=g, state=dict(state or {}), zone=zone, own=own, zones=zones, indoors=not allow_sky))

    def settle(self, most: int = 99) -> int:
        """Store what is waiting, newest first. Call it when there is time to spare."""
        kept = 0
        while self.wait and most > 0:
            kept += self.rec.store(prompt=self.scene, **self.wait.pop()) is not None
            most -= 1
        return kept
