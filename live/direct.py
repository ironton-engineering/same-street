"""The painting itself on the screen, wherever the finished frame shows the same thing. As seen from where the player stands the painted guide is crisp and
whole; the small codec alone, without the video model, tears it to shreds as soon as the camera turns or walks. But two neighbouring places can
contradict each other, and there the model's frame is right, because it also knows the pictures walked before. So both are compared blurred, where shreds don't
count: where they agree the painting is shown, all of it, with one slow colour factor for each place. The model's frame stays everywhere else, and always for
people and cars with their shadows, water, wide holes and what a room's painting guesses behind things. Clouds and leaves move with the wind the guide has already.

Direct(rec, air)(frames, poses, ...) -> frames. Runs after the decoder and before the lens, like live/detail.py. Memory keeps the model's own frames."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from live.detail import Detail, gauss, moved, ramp, wide
from neural.film import _dilate, _erode
from neural.memory import fill_holes, pixel_rays

EDGE = 3.0              # blur of the borders between the two: about 8 pixels from one to the other
COARSE, BROAD, ROUND = 8.0, 60.0, 32.0      # pixels: shapes between these two sizes are compared, in windows of the third
ALIKE = (.42, .62)      # 1 = the same shapes, 0 = nothing in common: no painting, all painting
APART = (.24, .16)      # and how far the colours may be apart (0..1, mean of the three)
HOLE = 10               # pixels: half the width of a hole that is filled from the far side and not left to the model
OVER = 14               # frames it takes to go over to the next painted place
NEARER = 0.4            # metres the next place has to be nearer before that starts, or it would go to and fro


class Direct(Detail):
    def __init__(self, rec, air=None):
        super().__init__(rec, air)
        self.when = {}              # id(pose) -> clock, for the wind
        self.place = None           # the painted place the picture comes from
        self.old = None             # (the place before, frames since)
        self.light = {}             # place -> model / painting, one factor for each colour
        self.last = {}              # place -> (share, pose) of the frame before

    # ------------------------------------------------------------ places
    def _places(self, zones):
        hint = self.rec.hint
        if getattr(self, "_known", None) is None or self._known[0] != len(hint.frames):
            at = {}
            for f in hint.frames:
                if f.spot is not None: at.setdefault(f.spot, (f.zone, f.c2w[:3, 3].cpu().numpy()))
            self._known = len(hint.frames), at
        return {s: q for s, (z, q) in self._known[1].items() if zones is None or z is None or z in zones}

    def _from(self, s, p, b, state, zones, sky):
        """The painting of place `s` where it shows something, else `b`; sky where `s` looked straight through."""
        hint, (h, w) = self.rec.hint, b["depth"].shape; c = hint._t(p)
        with hint.lock:
            hint._only = s
            try:
                r = hint.render(p, self.rec.K, h, w, state, 10, False, zones); rays = pixel_rays(self.rec.K, h, w) @ c[:3, :3].T
                there = b["known"] & torch.isfinite(b["depth"]) & ~r["known"]
                gone = there & hint.seen_empty(c[:3, 3] + rays * torch.where(there, b["depth"], 1e4)[..., None], zones=zones)
            finally:
                hint._only = None
        # two paintings are never equally bright: this one takes on the broad light of the picture it stands in for, or it would show where they change over
        both = (r["known"] & b["known"] & ((r["depth"] - b["depth"]).abs() < .1 * b["depth"]))[None, None].float()
        if float(both.mean()) > .02:
            off = wide((b["rgb"] - r["rgb"]).nan_to_num(0).permute(2, 0, 1)[None] * both, 64, 8) / (wide(both, 64, 8) + .05); r["rgb"] = (r["rgb"] + off[0].permute(1, 2, 0).clamp(-.25, .25)).clamp(0, 1)
        out = {k: torch.where(r["known"][..., None] if v.dim() == 3 else r["known"], r[k], v) for k, v in b.items() if k in r}
        if sky and hint.sky.height is not None and bool(gone.any()):
            out["rgb"] = torch.where(gone[..., None], hint.sky.look(rays)[0], out["rgb"]); out["depth"] = torch.where(gone, torch.inf, out["depth"]); out["sharp"] = torch.where(gone, 1.0, out["sharp"])
        return out

    def _pictures(self, p, b, state, zones, allow_sky):
        """-> [(place, painting, share)]: one, or two while the picture goes over from one place to the next."""
        z, sky, doors = self.rec.side(p, zones, allow_sky); at = self._places(z)
        if not at:
            return [(None, b, 1.0)]
        eye = self.rec.hint._t(p)[:3, 3].cpu().numpy(); far = {s: float(np.linalg.norm(q - eye)) for s, q in at.items()}; near = min(far, key=far.get)
        if self.place not in far or far[self.place] > 15:               # through a door, or set down somewhere else: that is a cut
            self.place, self.old = near, None
        elif far[near] < far[self.place] - NEARER and self.old is None:
            self.place, self.old = near, (self.place, 0)
        show = lambda s: b if s == near else self._from(s, p, b, state, z, sky)
        if self.old is None:                                            # the model's guide comes from the nearest place at once: where only that one fits its frame, it is shown at once too
            return [(self.place, show(self.place), 1.0)] + ([(near, b, .01)] if near != self.place else [])
        s, k = self.old; x = (k + 1) / (OVER + 1); x = x * x * (3 - 2 * x); self.old = (s, k + 1) if k + 1 < OVER else None
        return [(self.place, show(self.place), x), (s, show(s), 1 - x)] if s in far else [(self.place, show(self.place), 1.0)]

    # ------------------------------------------------------------ pictures
    @torch.no_grad()
    def __call__(self, frames, poses, state=None, zones=None, allow_sky=True, kept=None, people=None):
        self.size, out = frames.shape[1:3], []; self.pushed = None
        for k, (f, p) in enumerate(zip(frames, poses)):
            b = self.painting(p, state, zones, allow_sky, kept); who = None if people is None else people(k, b); y = total = shown = 0.0
            x = f.permute(2, 0, 1)[None].float() / 255
            if who is not None:                                         # the model draws people a little wider than the figure
                who = F.max_pool2d((who > 0)[None, None].float(), 25, 1, 12)
            x, bare = self._catch_up(x, b)
            pics = self._pictures(p, b, state, zones, allow_sky); keep = {}
            for s, q, much in pics:
                z, w = self.blend(x, q, p, s, who, keep, bare); much = much * w; y, total, shown = y + much * z, total + much, shown + much * w
            y = torch.where(total > 1e-4, y / total.clamp(min=1e-4), x); self.last = keep; self.share.append(float((shown / total.clamp(min=1e-4)).mean()))
            out.append((y[0].clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0))
        return torch.stack(out)

    def _whole(self, b, p):
        """One painting with its small holes filled and the wind in it, and where it may be shown -> h w 3, h w"""
        known = b["known"]; rgb = (b["rgb"] if bool(known.all()) else fill_holes(b["rgb"], known, b["depth"])).clamp(0, 1)
        gap = _dilate(_erode(~known, HOLE), HOLE + 1) & ~known; ok = ~gap
        if "src" in b: ok = ok & (b["src"] != -2)
        far = torch.isinf(b["depth"]); fine = torch.where(known & ~far, ramp(b["sharp"], .06, .16), 1.0)
        # Water moves, and a painting of it doesn't: low, flat, blue-green, and not right at the feet. A shop front of that colour stands higher.
        c = self.rec.hint._t(p); rays = pixel_rays(self.rec.K, *known.shape) @ c[:3, :3].T; z = torch.where(known & ~far, b["depth"], 0.0); high = z * rays[..., 2] + 1.65; r, g, u = rgb.unbind(-1)
        water = _erode(known & ~far & (high < .4) & (z > 4) & (u - r > .08) & (g - r > .05), 2); ok = ok & ~_dilate(water, 4)
        if self.air is not None and id(p) in self.when:
            rgb = self.air(rgb, torch.where(gap, torch.nan, b["depth"]), p, self.rec.K, self.when[id(p)]).clamp(0, 1)
        return rgb, ok.float() * fine

    def _catch_up(self, x, b):
        """In a turn the first frames of a chunk hang behind the camera, by up to 80 pixels: the small codec smears time as well. The whole frame is pushed to where the
        painting for this very pose has the same shapes, if it clearly has. -> frame, what of it came from outside its border (None if nothing moved)"""
        ok = (b["known"])[None, None].float(); y = torch.where(ok > 0, b["rgb"].permute(2, 0, 1)[None].float().nan_to_num(0), .5)
        A, B = (F.avg_pool2d(t, 8) for t in (x, y)); m = F.avg_pool2d(ok, 8); h, w = m.shape[-2:]
        A, B = ((t - gauss(t, 7.0)) * m for t in (A, B)); size = (h * 2, w * 2)
        c = torch.fft.irfft2((torch.fft.rfft2(A, s=size) * torch.fft.rfft2(B, s=size).conj()).sum(1), s=size)[0] / (A.square().sum() * B.square().sum()).sqrt().clamp(min=1e-6)
        V, U = 6, 24; near = torch.roll(c, (V, U), (0, 1))[:2 * V + 1, :2 * U + 1]; at = int(near.argmax()); v, u = at // (2 * U + 1), at % (2 * U + 1); best, here = float(near[v, u]), float(near[V, U])
        if best < .35 or best < here + .08 or not (0 < v < 2 * V and 0 < u < 2 * U):
            return x, None
        peak = lambda l, m, r: float((l - r) / (2 * (l - 2 * m + r)).clamp(max=-1e-6)) if float(l - 2 * m + r) < 0 else 0.0
        s = x.new_tensor([u - U + peak(near[v, u - 1], near[v, u], near[v, u + 1]), v - V + peak(near[v - 1, u], near[v, u], near[v + 1, u])]) * 8
        flow = s.view(1, 2, 1, 1).expand(1, 2, *x.shape[-2:]); self.pushed = tuple(round(q, 1) for q in s.tolist())
        return moved(x, flow, "bilinear"), self._beyond(x, s)

    @staticmethod
    def _beyond(x, s):
        h, w = x.shape[-2:]; v, u = torch.meshgrid(torch.arange(h, device=x.device) + .5 + s[1], torch.arange(w, device=x.device) + .5 + s[0], indexing="ij")
        return ((u < 2) | (u > w - 2) | (v < 2) | (v > h - 2))[None, None].float()

    def blend(self, x, b, p, s, who, keep, bare=None):
        """The frame x (1 3 h w) with the painting b of place s in it, and how much of it that is."""
        rgb, ok = self._whole(b, p); y, ok = rgb.permute(2, 0, 1)[None], ok[None, None]
        if who is not None:
            ok = ok * (1 - who)
        a, c = wide(x, COARSE), wide(y, COARSE); light = self.light.get(s)
        if light is None:                                               # a first guess from the whole picture, then from what agrees
            light = self._ratio(a, c, ok); light = self._ratio(a, c, self._agree(x, y, a, c, light, ok))
        w = self._agree(x, y, a, c, light, ok)
        self.light[s] = light = torch.lerp(light, self._ratio(a, c, (w > .5).float(), light), .05)
        if bare is not None: w = torch.maximum(w, bare * ok)              # beyond the frame's border there is only the painting
        w = wide(w, 6.0)
        # What a surface had a moment ago counts, so nothing flickers between the two
        z = torch.where(b["known"] & torch.isfinite(b["depth"]), b["depth"], 60.0)[None, None]; self.was = self.last.get(s); last = self._before(z, z[0, 0] > 0, p)
        if last is not None:
            w = torch.where(last[1] & (w > last[0] - .3), last[0] + .5 * (w - last[0]), w)          # but the model may change its mind from one chunk to the next: out at once
        keep[s] = w, p
        w = gauss(ramp(w, .42, .58), EDGE); w = torch.minimum(w, gauss(-F.max_pool2d(-ok, 9, 1, 4), EDGE))
        y = y * light.view(1, 3, 1, 1)                                  # what is left between the two is broad, and goes over without a border: the seam would show on every even road
        y = y + (wide((x - y) * w, 40.0, 8) / (wide(w, 40.0, 8) + .02)).clamp(-.15, .15)
        return x + w * (y.clamp(0, 1) - x), w

    @staticmethod
    def _agree(x, y, a, c, light, ok):
        """0..1: do the frame x and the painting y show the same shapes here? a, c: both blurred. Shreds are smaller than what is compared."""
        l = light.view(1, 3, 1, 1); p, q = a - wide(x, BROAD, 8), (c - wide(y, BROAD, 8)) * l
        near = lambda t: wide(t.sum(1, keepdim=True) * ok, ROUND, 8); even = 3 * .02 ** 2          # two even walls agree
        same = (2 * near(p * q) + even) / (near(p * p) + near(q * q) + even)
        off = wide((a - c * l).abs().mean(1, keepdim=True) * ok, 14) / wide(ok, 14).clamp(min=.05)
        return ok * ramp(same, *ALIKE) * ramp(-off, -APART[0], -APART[1])

    @staticmethod
    def _ratio(a, c, m, else_=None):
        """How much brighter the model's frame is than the painting where m is set, for each colour."""
        if float(m.mean()) < .03: return else_ if else_ is not None else a.new_ones(3)
        return ((a * m).sum((0, 2, 3)) / (c * m).sum((0, 2, 3)).clamp(min=1e-3)).clamp(.6, 1.6)
