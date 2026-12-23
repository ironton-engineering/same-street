"""People for the live picture. Rough walking figures are drawn over each memory frame; the video model makes them look real.

Nothing here is ever written to memory, so a person can walk past without becoming part of the street.
"""
from __future__ import annotations

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F

from neural.memory import pixel_rays

SKIN = [(.86, .66, .53), (.55, .37, .26), (.74, .53, .40), (.36, .24, .18), (.92, .74, .62)]
HAIR = [(.10, .07, .05), (.32, .20, .11), (.62, .47, .27), (.05, .05, .05), (.45, .44, .43)]
TOPS = [(.92, .92, .90), (.15, .35, .62), (.90, .48, .40), (.20, .22, .25), (.55, .75, .62), (.93, .80, .42), (.65, .20, .25)]
LEGS = [(.20, .26, .40), (.72, .66, .54), (.12, .12, .14), (.45, .52, .60), (.86, .84, .80)]


def _capsule(n=14, m=5):
    """Unit capsule along +z from 0 to 1. `end` says which joint a vertex follows, `nrm` is its direction."""
    lat = np.concatenate([np.linspace(-np.pi / 2, 0, m), np.linspace(0, np.pi / 2, m)])
    end = np.repeat([0.0, 1.0], m)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nrm = np.stack([np.outer(np.cos(lat), np.cos(th)), np.outer(np.cos(lat), np.sin(th)), np.repeat(np.sin(lat)[:, None], n, 1)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(2 * m - 1), np.arange(n), indexing="ij")
    a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    return nrm.astype(np.float32), np.repeat(end, n).astype(np.float32), np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)]).astype(np.int32)


class Walker:
    def __init__(self, path, seed: int, speed: float = 1.25, offset: float = 0.0):
        g = np.random.default_rng(seed)
        self.path = np.asarray(path, dtype=float)
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.at, self.length = np.concatenate([[0], np.cumsum(seg)]), seg.sum()
        self.speed, self.offset, self.size = speed * g.uniform(.88, 1.12), offset, g.uniform(.92, 1.05)
        pick = lambda c: np.array(c[g.integers(len(c))])
        self.skin, self.hair, self.top, self.leg = pick(SKIN), pick(HAIR), pick(TOPS), pick(LEGS)
        self.short, self.long_hair = g.random() < .6, g.random() < .5
        self.shoe = np.array([.93, .93, .92]) if g.random() < .5 else np.array([.16, .13, .12])

    def pose(self, t: float):
        """Capsules at time t: (start, end, radius at start, radius at end, colour). There and back along the path."""
        s = (t * self.speed + self.offset) % (2 * self.length)
        back = s > self.length
        s = 2 * self.length - s if back else s
        k = min(np.searchsorted(self.at, s, "right") - 1, len(self.path) - 2)
        d = self.path[k + 1] - self.path[k]
        d = d / np.linalg.norm(d)
        p = self.path[k] + d * (s - self.at[k])
        d = -d if back else d
        fwd, side, up = np.array([*d, 0]), np.array([d[1], -d[0], 0]), np.array([0, 0, 1.0])
        w = 2 * np.pi * (t * self.speed + self.offset) / 1.42        # one full stride is about 1.42 m
        h = self.size
        hip = np.array([*p, 0]) + up * (.93 + .018 * np.cos(2 * w)) * h
        chest, neck, head = hip + up * .36 * h + fwd * .02, hip + up * .54 * h + fwd * .02, hip + up * .70 * h + fwd * .045
        parts = [(hip, chest, .125, .135, self.top), (chest, neck - up * .05, .14, .10, self.top), (neck - up * .06, head, .05, .05, self.skin),
                 (head - up * .03, head + up * .055, .078, .088, self.skin), (head + up * .05 - fwd * .025, head + up * .07 - fwd * .02, .092, .09, self.hair)]
        if self.long_hair:
            parts.append((head + up * .03 - fwd * .05, neck - fwd * .07, .075, .055, self.hair))
        parts.append((hip - up * .02 + side * .06, hip - up * .02 - side * .06, .115, .115, self.leg))
        bend = lambda a: -up * np.cos(a) + fwd * np.sin(a)
        for sgn, ph in ((1, 0), (-1, np.pi)):
            a = .42 * np.sin(w + ph); knee = .12 + .75 * max(0.0, np.cos(w + ph)) ** 2 * (1 if np.cos(w + ph) > 0 else 0)
            j0 = hip + side * sgn * .085; j1 = j0 + bend(a) * .43 * h; j2 = j1 + bend(a - knee) * .42 * h
            j2[2] = max(j2[2], .07)
            parts += [(j0, j1, .088, .062, self.leg), (j1, j2, .056, .042, self.skin if self.short else self.leg),
                      (j2 - up * .03, j2 - up * .035 + fwd * .15, .042, .036, self.shoe)]
            b = -.45 * np.sin(w + ph); s0 = neck - up * .07 + side * sgn * .175; s1 = s0 + bend(b) * .29 * h + side * sgn * .03; s2 = s1 + bend(b + .35) * .26 * h
            parts += [(s0, s1, .052, .042, self.top), (s1, s2, .038, .03, self.skin), (s2, s2 + bend(b + .35) * .07, .035, .028, self.skin)]
        return parts


class Actors:
    def __init__(self, walkers, sun=(-.35, .25, 1.0), device="cuda"):
        self.w, self.ctx, self.dev = walkers, dr.RasterizeCudaContext(device=device), device
        n, e, f = _capsule()
        self.nrm, self.end, self.tri = (torch.as_tensor(v, device=device) for v in (n, e, f))
        s = torch.tensor(sun, device=device, dtype=torch.float32)
        self.sun, self.slide = s / s.norm(), s / s[2]

    def _mesh(self, t):
        parts = [p for w in self.w for p in w.pose(t)]
        f = lambda i: torch.as_tensor(np.stack([np.atleast_1d(p[i]) for p in parts]).astype(np.float32), device=self.dev)
        a, b, ra, rb, col = (f(i) for i in range(5))
        z = F.normalize(b - a, dim=-1)
        x = F.normalize(torch.linalg.cross(z, torch.where(z[:, 2:].abs() > .9, z.new_tensor([[1., 0, 0]]), z.new_tensor([[0, 0, 1.]]))), dim=-1)
        n = torch.einsum("pij,vj->pvi", torch.stack([x, torch.linalg.cross(z, x), z], -1), self.nrm)
        e = self.end[None, :, None]
        v = a[:, None] * (1 - e) + b[:, None] * e + n * (ra[:, None] * (1 - e) + rb[:, None] * e)
        tri = self.tri[None] + (torch.arange(len(parts), device=self.dev, dtype=torch.int32) * len(self.nrm))[:, None, None]
        return v.reshape(-1, 3), n.reshape(-1, 3), col[:, None].expand(-1, len(self.nrm), -1).reshape(-1, 3), tri.reshape(-1, 3)

    def _draw(self, v, att, tri, w2c, K, h, w):
        c = v @ w2c[:3, :3].T + w2c[:3, 3]
        n, f = .1, 200.0
        clip = torch.stack([2 * K[0, 0] / w * c[:, 0] + (2 * K[0, 2] / w - 1) * c[:, 2], 2 * K[1, 1] / h * c[:, 1] + (2 * K[1, 2] / h - 1) * c[:, 2],
                            (f + n) / (f - n) * c[:, 2] - 2 * f * n / (f - n), c[:, 2]], -1)[None]
        r, _ = dr.rasterize(self.ctx, clip.contiguous(), tri.contiguous(), (h, w))
        out, _ = dr.interpolate(torch.cat([att, c[:, 2:], torch.ones_like(c[:, 2:])], -1)[None], r, tri)
        return dr.antialias(out, r, clip, tri)[0], r[0, ..., 3] > 0

    @torch.no_grad()
    def over(self, rgb, depth, c2w, K, t: float, shadows: bool = False):
        """Memory picture (f32 H W 3) and its depth -> the picture with people and their shadows, and a mask of the people.
        shadows: the mask covers their shadows too, for a picture that will be stored."""
        h, w = depth.shape
        c2w, K = (torch.as_tensor(m, device=self.dev, dtype=torch.float32) for m in (c2w, K))
        w2c = torch.linalg.inv(c2w)
        v, n, col, tri = self._mesh(t)
        far = torch.nan_to_num(depth, nan=1e4, posinf=1e4)
        flat = v - v[:, 2:] * self.slide
        flat = torch.cat([flat[:, :2], torch.full_like(v[:, 2:], .01)], -1)
        s, hit = self._draw(flat, v[:, :0], tri, w2c, K, h, w)
        height = (c2w[:3, 3] + far[..., None] * (pixel_rays(K, h, w) @ c2w[:3, :3].T))[..., 2]
        on_ground = hit & (height.abs() < .35) & (s[..., 0] < far * 1.1 + .3)
        dark = F.avg_pool2d(on_ground[None, None].float(), 5, 1, 2)[0, 0, ..., None]
        rgb = rgb * (1 - .55 * dark)
        light = (.42 + .62 * (n @ self.sun).clamp(min=0) + .12 * n[:, 2:3].squeeze(-1)).clamp(0, 1.1)[:, None]
        o, hit = self._draw(v, col * light, tri, w2c, K, h, w)
        m = (o[..., 4] * (o[..., 3] / o[..., 4].clamp(min=1e-3) < far + .25)).clamp(0, 1)[..., None]
        return rgb * (1 - m) + (o[..., :3] / o[..., 4:].clamp(min=1e-3)).clamp(0, 1) * m, (m[..., 0] > .3) | (dark[..., 0] > .1 if shadows else False)


def avenue(n: int = 9) -> Actors:
    """Walkers for Claude's daytime street: across the junction, along the pavement by the shop, and past the cafe."""
    paths = [[(-6, -12.6), (4.5, -13.4), (7, -11.5)], [(-3.2, -10.4), (1.6, -10.2), (6.5, -2.5)], [(8.5, .5), (2.6, -9.6), (-2.4, -10.6)], [(4.2, -23.2), (5.4, -19.5), (9.5, -18.7)],
             [(-5.2, -24), (-5.4, -17.5), (-7.5, -13.5)], [(5.6, -14.6), (-4.2, -14.2)]]
    return Actors([Walker(paths[i % len(paths)], seed=i + 3, offset=3.7 * i) for i in range(n)])
