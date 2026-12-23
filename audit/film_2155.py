"""Remember finished frames, whole, and recall the nearest ones.

What the player has seen is the only fact. Every step or so the frame the video model just drew is kept complete, with its
depth. At a later pose the closest frames are moved over by the small distance between the two cameras and the model starts
from that. Painted stations are only a hint for places nobody has seen yet.
"""
from __future__ import annotations

import numpy as np
import torch

from .imagine import _dilate, _erode
from .lift import align_depth, ground_scale
from .memory import Memory, _push_pull, fill_holes, pixel_rays
from .station import _blur, _smooth_dist, _smooth_fill

SKY = 1500.0        # sky is a surface this far away, so it moves with the camera like everything else
TURN = 2.0          # metres that a turn of one radian counts for


class Film(Memory):
    """Memory whose pictures are taken nearest first instead of oldest first."""

    def __init__(self, device: str = "cuda", nearest: int = 3):
        super().__init__(device)
        self.nearest = nearest

    def distance(self, c2w) -> np.ndarray:
        if not self.frames:
            return np.zeros(0)
        C = torch.stack([f.c2w for f in self.frames])
        turn = torch.arccos(((C[:, :3, 2] * c2w[:3, 2]).sum(-1)).clamp(-1, 1))
        return ((C[:, :3, 3] - c2w[:3, 3]).norm(dim=-1) + TURN * turn).cpu().numpy()

    @torch.no_grad()
    def recall(self, c2w, K, h, w, state=None, zones=None) -> dict:
        """The nearest frame moved to this pose. The next ones fill what it could not see, but never put anything in space it
        looked through: two versions of the same trunk side by side are worse than a gap."""
        c2w = self._t(c2w)
        d, every = self.distance(c2w), self.frames
        order = sorted((i for i, f in enumerate(every) if zones is None or f.zone is None or f.zone in zones), key=lambda i: d[i])[:self.nearest]
        out, rays = None, pixel_rays(self._t(K), h, w) @ c2w[:3, :3].T
        for n, i in enumerate(order):
            self.frames = [every[i]]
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


class Recall:
    """hint: painted stations (Memory). film: what the player has seen."""

    def __init__(self, hint: Memory, lifter, K, eye: float = 1.65, every: float = 0.3, nearest: int = 3):
        self.hint, self.film, self.lifter, self.K = hint, Film(hint.device, nearest), lifter, hint._t(K)
        self.eye, self.every = eye, every
        self.fov = float(2 * torch.rad2deg(torch.atan(self.K[0, 2] / self.K[0, 0])))

    @torch.no_grad()
    def guide(self, c2w, h=704, w=1280, state=None, allow_sky=True, zones=None, film=True, quick=False) -> dict:
        """rgb with holes filled, `seen` = how well finished frames cover each pixel (0 never, 1 as sharp as the screen), depth.
        film=False: only the hint, for a place being drawn for the first time, so the model never copies its own slips. quick=True: finished frames only, no hint."""
        a = self.film.recall(c2w, self.K, h, w, state, zones)
        if not film:
            a = {**a, "known": torch.zeros_like(a["known"]), "depth": torch.full_like(a["depth"], torch.nan)}
        known = a["known"]
        rgb, depth = a["rgb"], torch.where(a["depth"] > SKY / 2, torch.inf, a["depth"])
        if not (quick and film) and float(known.float().mean()) < 0.995:
            b = self.hint.render(c2w, self.K, h, w, state, allow_sky=allow_sky, zones=zones)
            # a hairline between two pieces of the same frame is filled from its sides, not from a hint
            wide = _dilate(_erode(~known, 2), 3) & ~known
            take = wide & b["known"]
            if film and self.film.frames:                                # nor may a hint stand where a finished frame saw through
                rays, all_ = pixel_rays(self.K, h, w) @ self.hint._t(c2w)[:3, :3].T, self.film.frames
                near = np.argsort(self.film.distance(self.hint._t(c2w)))[:self.film.nearest]
                self.film.frames = [all_[i] for i in near]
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
        rgb = fill_holes(rgb, known, depth).clamp(0, 1)
        return {"rgb": rgb, "seen": torch.where(a["known"], a["sharp"], 0.0), "depth": depth, "known": known}

    @torch.no_grad()
    def store(self, rgb, c2w, g, prompt="", state=None, zone=None, force=False) -> dict | None:
        """rgb u8: the finished frame at c2w, g: the guide it was drawn from. Kept if no stored frame is near this pose."""
        c = self.hint._t(c2w)
        d = self.film.distance(c)
        if not force and len(d) and d.min() < self.every:
            return None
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
        i = self.film.add(rgb, torch.where(torch.isfinite(z), z, SKY), c, self.K, None, prompt, state, zone, sky=False)
        return {"id": i, "off": float(off[same].abs().mean()) if bool(same.any()) else 1.0, **fit}


def levels(guides, first: bool, low: float = 0.4) -> torch.Tensor:
    """Noise level per patch: low where a finished frame shows the place sharply, 1 where nobody has seen it."""
    s = torch.stack([g["seen"] for g in guides])[:, None]
    s = torch.nn.functional.avg_pool2d(s, 32)[:, 0]                       # n h/32 w/32
    s = torch.cat([s[:1], s[1:].unflatten(0, (-1, 4)).amin(1)]) if first else s.unflatten(0, (-1, 4)).amin(1)
    return torch.where(s > 0.75, low, torch.where(s > 0.6, 0.625, torch.where(s > 0.35, 0.8333, 1.0)))


NEW = (1.0, 0.625)          # noise levels for a place nobody has seen
SURE = 0.4                  # and for one that is recalled


class Walker:
    """The live loop: a place shown before is recalled, anything else is drawn from noise and remembered.

    Only frames drawn from noise are stored. A frame that was itself recalled is a copy, and copies of copies fade.
    """

    def __init__(self, R, rec: Recall, scene: str = "", near: float = 0.35):
        self.R, self.rec, self.scene, self.near, self.wait = R, rec, scene, near, []
        self.last = None            # the last frames shown, when the encoder hasn't followed them

    def known(self, poses) -> float:
        """Distance from the worst of these poses to the nearest stored frame."""
        film = self.rec.film
        return max(film.distance(film._t(p)).min() for p in poses) if film.frames else 99.0

    @torch.no_grad()
    def step(self, poses, ahead=None, state=None, zone=None, zones=None, allow_sky=True, later=False, over=None) -> tuple[torch.Tensor, dict]:
        """poses: one per frame, 8 (5 the first time). ahead: the next 3 expected poses.

        later=True puts storing off until `settle()`. over(rgb, depth, pose) draws people on a guide; they are never stored,
        so frames drawn with people in them are not stored either.
        """
        R, first = self.R, self.R.at == 0
        far, kw = self.known(poses), dict(state=state, zones=zones, allow_sky=allow_sky)
        ahead = list(ahead) if ahead is not None else [poses[-1]] * 3
        paint = (lambda g, p: over(g["rgb"], g["depth"], p)) if over else (lambda g, p: g["rgb"])
        if far <= self.near:
            # The encoder looks 3 frames ahead, so after the first chunk it never uses this chunk's first 3 pictures.
            at = list(poses) + ahead if first else list(poses[3:]) + ahead
            g = [self.rec.guide(p, quick=True, **kw) for p in at]
            pics = torch.stack([paint(x, p) for x, p in zip(g, at)])
            n = len(poses)
            if not first and self.last is not None:                     # coming from drawn frames: let the encoder catch up
                lead = torch.stack([paint(self.rec.guide(p, quick=True, **kw), p) for p in poses[:3]])
                R.tae._enc, R.tae._enc_first, R.tae._last = {}, True, None
                R.tae.encode(self.last, lead)
            self.last = None
            z = R.tae.encode(pics[:n], pics[n:]) if first else R.tae.encode(torch.cat([pics[:3], pics[:5]]), pics[5:])
            c = R.control(pics[:n] if first else torch.cat([pics[:3], pics[:5]]))
            level = levels(g[:n] if first else [g[0]] * 3 + g[:5], first, SURE)
            # A few unsure patches are not worth another pass over the whole picture.
            top = 0.625 if float((level > 0.5).float().mean()) > 0.05 else SURE
            R.sig = [top]
            return R.tae.decode(R.step(z, c, level.clamp(max=top))), {"recalled": True, "far": far, "passes": 1, "kept": 0}
        at = range(0, len(poses), 4) if first else range(3, len(poses), 4)
        g = [self.rec.guide(poses[k], **kw) for k in at]
        R.sig = list(NEW)
        f = R.draw(torch.stack([paint(x, poses[k]) for x, k in zip(g, at)]), g[0]["rgb"] if first else None)
        self.last = f[-5:].float() / 255
        jobs = [] if over else [(f[k], poses[k], x) for k, x in zip(at, g)]
        self.wait += jobs
        kept = 0 if later else self.settle()
        return f, {"recalled": False, "far": far, "passes": len(NEW), "kept": kept}

    def settle(self, most: int = 99) -> int:
        """Store what is waiting, newest first. Call it when there is time to spare."""
        kept = 0
        while self.wait and most > 0:
            f, p, g = self.wait.pop()
            kept += self.rec.store(f, p, g, self.scene) is not None
            most -= 1
        return kept
