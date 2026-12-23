"""Fine detail from the painting on the finished frame. The video model gives the light, the broad colours and everything that moves, but it smears what is
smaller than a few pixels: letters, chairs, shelves. The painting is crisp and lies within half a pixel of the frame that was drawn from it, and
detail tied to it cannot morph. So, where the two show the same thing:

    frame = low(frame) + painting - low(painting)            low: a blur of 3 pixels

Detail(rec)(frames, poses, ...) -> frames. Runs after the decoder and before the lens. Memory keeps the model's own frames, as before."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from neural.memory import pixel_rays

LOW = 3.0           # pixels: smaller than this comes from the painting
SHIFT = 5.0         # pixels: how far a walked picture may have drifted from the painting and still be brought together with it


def gauss(x: torch.Tensor, s: float) -> torch.Tensor:
    """n c h w, blurred."""
    r = int(3 * s + .5); k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s)); k = k / k.sum(); c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def wide(x: torch.Tensor, s: float, by: int = 4) -> torch.Tensor:
    """The same for a wide blur, on a smaller picture."""
    return F.interpolate(gauss(F.avg_pool2d(x, by), s / by), size=x.shape[-2:], mode="bilinear", align_corners=False)


def ramp(x, a, b):
    return ((x - a) / (b - a)).clamp(0, 1)


def moved(x: torch.Tensor, flow: torch.Tensor, mode: str = "bicubic") -> torch.Tensor:
    """n c h w, each pixel fetched from `flow` (n 2 h w, x y in pixels) further on."""
    h, w = x.shape[-2:]
    v, u = torch.meshgrid(torch.arange(h, device=x.device) + .5, torch.arange(w, device=x.device) + .5, indexing="ij")
    return F.grid_sample(x, torch.stack([(u + flow[:, 0]) / w, (v + flow[:, 1]) / h], -1) * 2 - 1, mode=mode, padding_mode="border", align_corners=False)


def drift(a: torch.Tensor, b: torch.Tensor, ok: torch.Tensor, most: float = SHIFT) -> torch.Tensor:
    """Where to fetch from b (1 1 h w, grey) what a shows here, smooth over some 50 pixels; 0 where there is nothing to hold on to."""
    flow = None
    for by, rounds in ((8, 3), (4, 2), (2, 2)):
        A, B, m = F.avg_pool2d(a, by), F.avg_pool2d(b, by), F.avg_pool2d(ok, by)
        A, B, r = gauss(A, 1.0), gauss(B, 1.0), max(3, 28 // by)
        flat = lambda x: (lambda y: y / (gauss(y * y, r).sqrt() + .02))(x - gauss(x, r))
        A, B, size = flat(A), flat(B), A.shape[-2:]
        flow = torch.zeros(1, 2, *size, device=a.device) if flow is None else F.interpolate(flow, size=size, mode="bilinear", align_corners=False) * (size[1] / flow.shape[-1])
        for _ in range(rounds):
            C, k = moved(B, flow, "bilinear"), moved(m, flow, "bilinear") * m
            gx = (F.pad(C, (1, 1, 0, 0), mode="replicate")[..., 2:] - F.pad(C, (1, 1, 0, 0), mode="replicate")[..., :-2]) / 2
            gy = (F.pad(C, (0, 0, 1, 1), mode="replicate")[..., 2:, :] - F.pad(C, (0, 0, 1, 1), mode="replicate")[..., :-2, :]) / 2
            t = (A - C).clamp(-1, 1)
            xx, yy, xy, xt, yt = gauss(torch.cat([gx * gx, gy * gy, gx * gy, gx * t, gy * t], 1) * k, r).unbind(1)
            xx, yy = xx + .01, yy + .01
            det = (xx * yy - xy * xy).clamp(min=1e-6)
            flow = (flow + torch.stack([(yy * xt - xy * yt) / det, (xx * yt - xy * xt) / det], 1).clamp(-1, 1)).clamp(-most / by, most / by)
    return gauss(F.interpolate(flow, size=a.shape[-2:], mode="bilinear", align_corners=False) * by, 6.0) if by <= 2 else flow


class Detail:
    def __init__(self, rec, air=None):
        self.rec, self.air = rec, air
        self.was = None             # (share, depth, pose) of the frame before
        self.gain = None
        self.still = None           # (pose, painting) while the player stands
        self.share = []             # how much of each frame took its detail from the painting

    def painting(self, p, state, zones, allow_sky, kept):
        """The painted pictures as the guide of this pose had them: nothing walked, nothing filled in."""
        z, sky, doors = self.rec.side(p, zones, allow_sky)
        if kept is not None and id(p) in kept:
            return kept[id(p)]
        key = (np.asarray(p).tobytes(), str(state), z, sky)
        if self.still is None or self.still[0] != key or any(d.turn for d in self.rec.doors):
            self.still = key, self.rec.painted(p, *self.size, state, sky, z, doors, limit=8)
        return self.still[1]

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor, poses, state=None, zones=None, allow_sky=True, kept=None, people=None) -> torch.Tensor:
        """frames: u8 n H W 3. people(k, painting) -> h w, above 0 where a person or a car or their shadow is; None if nobody is about."""
        self.size, out = frames.shape[1:3], []
        for k, (f, p) in enumerate(zip(frames, poses)):
            b = self.painting(p, state, zones, allow_sky, kept)
            out.append(self.one(f, b, p, None if people is None else people(k, b)))
        return torch.stack(out)

    def one(self, f, b, p, who=None):
        x, y = f.permute(2, 0, 1)[None].float() / 255, b["rgb"].permute(2, 0, 1)[None].float().clamp(0, 1)
        # ---- what the painting shows here, sharp enough and whole
        solid = b["known"] & torch.isfinite(b["depth"])
        if "src" in b:
            solid = solid & (b["src"] != -2)                            # filled in from the room's circle
        ok = solid[None, None].float()
        if float(ok.mean()) < .02:
            self.was = None; self.share.append(0.0)
            return f
        z = torch.where(solid, b["depth"], 0.0)[None, None]
        fits = 1 - F.max_pool2d(1 - ok, 9, 1, 4)                        # not along a tear
        fits = fits * ramp(b["sharp"][None, None], .35, .6)
        leaf = self._leaves(b, p)
        if leaf is not None:
            fits = fits * (1 - leaf)
        if who is not None:                                             # the model draws people a little wider than the figure
            fits = fits * (1 - F.max_pool2d((who > 0)[None, None].float(), 25, 1, 12))
        grey = lambda t: t.mean(1, keepdim=True)
        y = torch.where(ok > 0, y, wide(y * ok, 24, 8) / wide(ok, 24, 8).clamp(min=1e-3))       # so that a hole does not pull at the blurs beside it
        flow = drift(grey(x), grey(y), ok)
        y, fits = moved(y, flow).clamp(0, 1), moved(fits, flow, "bilinear")
        # ---- do both show the same thing?
        a4, b4 = gauss(x, 4.0), gauss(y, 4.0)
        a40, b40 = wide(x, 40, 8), wide(y, 40, 8)
        off = (a4 - b4 * (a40 / (b40 + .004)).clamp(.4, 2.5)).abs().mean(1, keepdim=True)
        A, B = grey(gauss(x, 2.0)), grey(gauss(y, 2.0))
        A, B = A - wide(A, 12), B - wide(B, 12)
        ab, aa, bb = (wide(t, 10) for t in (A * B, A * A, B * B))
        like = ab / (aa * bb).sqrt().clamp(min=1e-6)
        plain = 1 - ramp(torch.maximum(aa, bb).sqrt(), .012, .03)       # nothing to compare: neither shows more than an even wall
        w = fits * ramp(-off, -.157, -.078) * torch.maximum(ramp(like, .45, .75), plain)
        w = -F.max_pool2d(-w, 5, 1, 2)
        w = gauss(w, 3.0)
        # ---- steady: what this surface had a moment ago counts, but nothing stays that has stopped fitting
        last = self._before(z, solid, p)
        if last is not None:
            old, there = last
            w = torch.where(there, torch.minimum(old + .25 * (w - old), w + .3), w)
        self.was = w, p
        w = torch.minimum(w, gauss(fits, 2.0))
        # ---- as strong as the frame's own middle detail against the painting's
        band = lambda t: ((t * w).sum() / w.sum().clamp(min=1)).clamp(min=1e-6)
        now = float((band(aa) / band(bb)).sqrt().clamp(.8, 1.3)) if float(w.mean()) > .02 else 1.0
        self.gain = now if self.gain is None else self.gain + .1 * (now - self.gain)
        self.share.append(float(w.mean()))
        out = x + w * (gauss(x, LOW) - x + self.gain * (y - gauss(y, LOW)))
        return (out[0].clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0)

    def _leaves(self, b, p):
        """Leaves the wind moves (live/weather.py)."""
        if self.air is None or not self.air.leaves:
            return None
        m = self.air.swaying(b["rgb"], b["depth"], p, self.rec.K)
        return None if m is None else F.interpolate(F.max_pool2d(m[None, None], 5, 1, 2), size=b["depth"].shape, mode="bilinear", align_corners=False)

    def _before(self, z, solid, p):
        """The share each surface in view had in the frame before. -> share, was it in view"""
        c = torch.as_tensor(np.asarray(p), dtype=torch.float32, device=z.device)
        if self.was is None:
            return None
        old, q = self.was
        q = torch.as_tensor(np.asarray(q), dtype=torch.float32, device=z.device)
        if float((c[:3, 3] - q[:3, 3]).norm()) > .5 or float((c[:3, 2] * q[:3, 2]).sum()) < .9:
            return None
        if torch.equal(c, q):
            return old, torch.ones_like(old, dtype=torch.bool)
        h, w = z.shape[-2:]; K = self.rec.K
        s = (c[:3, 3] + (pixel_rays(K, h, w) * z[0, 0][..., None]) @ c[:3, :3].T - q[:3, 3]) @ q[:3, :3]
        u, v = s[..., 0] / s[..., 2].clamp(min=1e-3) * K[0, 0] + K[0, 2], s[..., 1] / s[..., 2].clamp(min=1e-3) * K[1, 1] + K[1, 2]
        there = solid & (s[..., 2] > .05) & (u > 0) & (u < w) & (v > 0) & (v < h)
        got = F.grid_sample(old, (torch.stack([u / w, v / h], -1) * 2 - 1)[None], mode="bilinear", padding_mode="border", align_corners=False)
        return got, there[None, None]
