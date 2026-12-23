"""People and cars for the live picture. Rough figures are drawn over each memory frame; the video model makes them look real.

Nothing here is ever written to memory, so a person can walk past without becoming part of the street.
"""
from __future__ import annotations

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F

from live.ground import Ground
from neural.memory import pixel_rays

ROUGH, PAINTED, ALIVE = .8333, .42, .55      # noise levels the video model starts a rough figure from, a car that is a picture already, and a painted person, whose steps it has to join
SKIN = [(.86, .66, .53), (.55, .37, .26), (.74, .53, .40), (.36, .24, .18), (.92, .74, .62)]
HAIR = [(.10, .07, .05), (.32, .20, .11), (.62, .47, .27), (.05, .05, .05), (.45, .44, .43)]
TOPS = [(.76, .76, .74), (.15, .30, .52), (.68, .18, .16), (.20, .22, .25), (.30, .44, .38), (.16, .42, .50), (.55, .17, .21)]     # nothing pale: on a sunlit road it turns into a ghost. Nothing like skin either
LEGS = [(.20, .26, .40), (.40, .43, .46), (.12, .12, .14), (.30, .36, .45), (.42, .36, .28)]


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
    def __init__(self, path, seed: int, speed: float = 1.25, offset: float = 0.0, floor=lambda p: 0.0):
        self.floor = floor
        g = np.random.default_rng(seed)
        self.path = np.asarray(path, dtype=float)
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.at, self.length = np.concatenate([[0], np.cumsum(seg)]), seg.sum()
        self.speed, self.offset, self.size = speed * g.uniform(.88, 1.12), offset, g.uniform(.92, 1.05)
        pick = lambda c: np.array(c[g.integers(len(c))])
        self.skin, self.hair, self.top, self.leg = pick(SKIN), pick(HAIR), pick(TOPS), pick(LEGS)
        self.short, self.long_hair = g.random() < .6, g.random() < .5
        self.shoe = np.array([.93, .93, .92]) if g.random() < .5 else np.array([.16, .13, .12])
        self.seed, self.side = seed, None

    def spot(self, t: float, offset: float | None = None):
        """Where on the ground."""
        s = (t * self.speed + (self.offset if offset is None else offset)) % (2 * self.length)
        s = 2 * self.length - s if s > self.length else s
        k = min(np.searchsorted(self.at, s, "right") - 1, len(self.path) - 2)
        return self.path[k] + (self.path[k + 1] - self.path[k]) * (s - self.at[k]) / (self.at[k + 1] - self.at[k])

    def stand(self, t: float, eye=None):
        """Place on the ground, direction, and moment of the stride at time t. There and back along the path, bending around `eye`."""
        s = (t * self.speed + self.offset) % (2 * self.length)
        back = s > self.length
        s = 2 * self.length - s if back else s
        k = min(np.searchsorted(self.at, s, "right") - 1, len(self.path) - 2)
        d = self.path[k + 1] - self.path[k]
        d = d / np.linalg.norm(d)
        p = self.path[k] + d * (s - self.at[k])
        d = -d if back else d
        if eye is not None:                                           # nobody walks into the player's face
            away = p - np.asarray(eye[:2]); r = max(float(np.hypot(*away)), 1e-3)
            if r < 5.0:                                               # never closer than 2.5 m: from nearer one sees a rough body, not a person
                p = p + (away / r if r > .05 else np.array([d[1], -d[0]])) * (5.0 - r) ** 2 / 10
        return p, d, 2 * np.pi * (t * self.speed + self.offset) / 1.42        # one full stride is about 1.42 m

    def pose(self, t: float, eye=None):
        """Capsules at time t: (start, end, radius at start, radius at end, colour). Only for a street without painted people."""
        p, d, w = self.stand(t, eye)
        fwd, side, up = np.array([*d, 0]), np.array([d[1], -d[0], 0]), np.array([0, 0, 1.0])
        h = self.size
        hip = np.array([*p, self.floor(p)]) + up * (.93 + .018 * np.cos(2 * w)) * h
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
            j2[2] = max(j2[2], hip[2] - .93 * h + .07)
            parts += [(j0, j1, .088, .062, self.leg), (j1, j2, .056, .042, self.skin if self.short else self.leg),
                      (j2 - up * .03, j2 - up * .035 + fwd * .15, .042, .036, self.shoe)]
            b = -.45 * np.sin(w + ph); s0 = neck - up * .07 + side * sgn * .175; s1 = s0 + bend(b) * .29 * h + side * sgn * .03; s2 = s1 + bend(b + .35) * .26 * h
            parts += [(s0, s1, .052, .042, self.top), (s1, s2, .038, .03, self.skin), (s2, s2 + bend(b + .35) * .07, .035, .028, self.skin)]
        return parts


def _car():
    """A plain hatchback standing at the origin and facing +x: points, normals, kind (0 paint, 1 glass, 2 tyre, 3 tail light, 4 head light, 5 rim), triangles."""
    V, N, C, T, count = [], [], [], [], 0

    def tube(xs, half, low, high, kind, power=.45, n=28):
        """Rounded sections along x. half, low, high: width and height at each x; kind(p) -> colour of a point."""
        nonlocal count
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        y, z = np.sign(np.cos(th)) * np.abs(np.cos(th)) ** power, np.sign(np.sin(th)) * np.abs(np.sin(th)) ** power
        p = np.stack([np.stack([np.full(n, x), y * w * (1 - .16 * np.maximum(z, 0) * (kind == "cabin")), (a + b) / 2 + z * (b - a) / 2], -1) for x, w, a, b in zip(xs, half, low, high)])
        i, j = np.meshgrid(np.arange(len(xs) - 1), np.arange(n), indexing="ij")
        a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
        t = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([b, d, c], -1).reshape(-1, 3)])
        q = p.reshape(-1, 3); f = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]); m = np.zeros_like(q)
        for k in range(3): np.add.at(m, t[:, k], f)
        m /= np.linalg.norm(m, axis=1, keepdims=True).clip(1e-9); mid = np.stack([q[:, 0], np.zeros(len(q)), np.full(len(q), q[:, 2].mean())], -1)
        m = np.where(((q - mid) * m).sum(1, keepdims=True) < 0, -m, m)
        if kind == "body": c_ = np.where((q[:, 0] < -2.0) & (np.abs(q[:, 1]) > .5) & (q[:, 2] > .55) & (q[:, 2] < .95), 3, np.where((q[:, 0] > 1.95) & (np.abs(q[:, 1]) > .45) & (q[:, 2] > .5), 4, 0))
        else: c_ = np.where(q[:, 2] > 1.38, 0, 1)
        V.append(q); N.append(m); C.append(c_); T.append(t + count); count += len(q)
    x = np.array([-2.12, -2.1, -2.0, -1.7, -1.2, 0, 1.0, 1.5, 1.9, 2.08, 2.12])
    tube(x, np.interp(x, [-2.12, -2.1, -2.0, -1.5, 1.4, 1.9, 2.12], [.02, .7, .82, .89, .89, .8, .5]), np.interp(x, [-2.1, -1.8, 1.8, 2.1], [.38, .24, .24, .34]), np.interp(x, [-2.12, -1.9, -1.2, .9, 1.9, 2.12], [.92, .98, .98, .96, .78, .62]), "body")
    x = np.array([-1.95, -1.9, -1.5, -1.0, -.3, .2, .6, .95, 1.0])
    tube(x, np.interp(x, [-1.95, -1.6, .6, 1.0], [.6, .76, .76, .66]), np.full(9, .88), np.interp(x, [-1.95, -1.5, -.9, .1, 1.0], [.95, 1.38, 1.46, 1.44, .95]), "cabin")
    th = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    for cx in (-1.3, 1.32):
        for s in (-1, 1):
            ring = lambda r, y: np.stack([cx + r * np.cos(th), np.full(20, s * y), .32 + r * np.sin(th)], -1)
            q = np.concatenate([ring(.32, .70), ring(.32, .90), ring(.32, .905), ring(.20, .905), ring(.20, .91), ring(.001, .91)]); rad = np.stack([np.cos(th), 0 * th, np.sin(th)], -1); side = np.tile([0, s, 0.], (20, 1))
            a = np.concatenate([np.arange(20) + 20 * k for k in range(5)]); b = np.concatenate([(np.arange(20) + 1) % 20 + 20 * k for k in range(5)])
            V.append(q); N.append(np.concatenate([rad, rad, side, side, side, side])); C.append(np.repeat([2, 2, 2, 2, 5, 5], 20)); T.append(np.concatenate([np.stack([a, b, a + 20], -1), np.stack([b, b + 20, a + 20], -1)]) + count); count += len(q)
    return np.concatenate(V).astype(np.float32), np.concatenate(N).astype(np.float32), np.concatenate(C), np.concatenate(T).astype(np.int32)


PAINT = [(.70, .71, .72), (.40, .43, .47), (.55, .57, .60), (.60, .14, .13), (.36, .48, .60), (.70, .64, .52)]      # dark paint comes out as a flat black box


class Car:
    """Drives along a line, there and gone, and starts again. Waits for whoever stands in its way. Its place is a straight line in time
    within one chunk, so every frame of a chunk, and those looked at ahead of time, agree."""

    LONG, CRUISE, ROOM = 4.3, 5.5, 9.0      # ROOM: metres it leaves in front of the player. Any closer and it is all there is to see

    def __init__(self, line, seed: int = 0, offset: float = 0.0):
        g = np.random.default_rng(seed)
        self.line = np.asarray(line, dtype=float)
        self.u = (self.line[1] - self.line[0]) / np.linalg.norm(self.line[1] - self.line[0])
        self.length, self.s, self.v, self.t = float(np.linalg.norm(self.line[1] - self.line[0])), -offset, 0.0, 0.0
        self.paint, self.seed, self.side = np.array(PAINT[g.integers(len(PAINT))]), seed, None

    def tend(self, t: float, others, player=None):
        """Start of a chunk at time t. others: places on the ground to keep clear of. player: keeps further from this one, and backs away."""
        self.s, self.t = self.s + self.v * (t - self.t), t
        if self.s > self.length:
            self.s = -6.0
        gap = 1e3
        for o in others:
            d = np.asarray(o[:2]) - self.line[0]
            along, beside = float(d @ self.u) - self.s, abs(float(d[0] * self.u[1] - d[1] * self.u[0]))
            if beside < 1.7 and along > 0:
                gap = min(gap, along - self.LONG / 2 - 2.0)
        if player is not None:
            d = np.asarray(player[:2]) - self.line[0]
            along, beside = float(d @ self.u) - self.s, abs(float(d[0] * self.u[1] - d[1] * self.u[0]))
            if beside < 3.0 and along > -self.LONG:
                gap = min(gap, along - self.LONG / 2 - self.ROOM)
                if gap < -1.0:
                    self.v = max(-2.2, self.v - .8) if self.s > 0.5 else 0.0
                    return
        want = np.clip(np.sqrt(max(0.0, 2 * 2.5 * gap)), 0, self.CRUISE)
        self.v = float(np.clip(want, self.v - 3.0 if gap > 1 else 0.0, self.v + .8))

    def place(self, t: float):
        s = self.s + self.v * (t - self.t)
        return (self.line[0] + self.u * s, s) if 0 <= s <= self.length else None


class Actors:
    def __init__(self, walkers, sun=(-.35, .25, 1.0), device="cuda", cars=(), shapes=(), folk=(), alive=ALIVE):
        self.shapes, self.folk, self.alive = list(shapes), list(folk), alive      # painted cars (live/car_shop.py) and people (live/people_shop.py)
        self.w, self.cars, self.ctx, self.dev = walkers, list(cars), dr.RasterizeCudaContext(device=device), device
        self.car = tuple(torch.as_tensor(v, device=device) for v in _car())
        n, e, f = _capsule()
        self.nrm, self.end, self.tri = (torch.as_tensor(v, device=device) for v in (n, e, f))
        self.shine(sun)

    def shine(self, sun):
        """sun: which way it stands (live/sun.py finds it from the painted shadows)."""
        s = torch.tensor(sun, device=self.dev, dtype=torch.float32)
        self.sun, self.slide = s / s.norm(), s / s[2]

    def _mesh(self, t, eye=None):
        """Points, normals, colours, triangles and noise levels of everyone in the street at time t, or None."""
        out = []
        for c in self.cars:
            at = c.place(t)
            if at is None:
                continue
            u = torch.tensor([[c.u[0], c.u[1], 0], [-c.u[1], c.u[0], 0], [0, 0, 1]], device=self.dev, dtype=torch.float32)
            if self.shapes:                                             # painted by the engine: its light is already in the picture
                d = np.asarray(eye[:2]) - at[0] if eye is not None else -c.u
                c.side, (v, col, tri) = self.shapes[c.seed % len(self.shapes)].seen(float(np.degrees(np.arctan2(d[1] * c.u[0] - d[0] * c.u[1], -d @ c.u))), c.side)
                out.append((v @ u + v.new_tensor([*at[0], 0.0]), self._as_painted(v), col, tri, v.new_full((len(v), 1), PAINTED)))
                continue
            v, n, kind, tri = self.car
            look = torch.tensor(np.array([c.paint, (.10, .13, .15), (.05, .05, .05), (.65, .05, .04), (.95, .95, .90), (.6, .6, .62)]), device=self.dev, dtype=torch.float32)
            out.append((v @ u + v.new_tensor([*at[0], 0.0]), n @ u, look[kind], tri, v.new_full((len(v), 1), ROUGH)))
        for q in self.w if self.folk else ():
            (at, d, w), who = q.stand(t, eye), self.folk[q.seed % len(self.folk)]
            e = np.asarray(eye[:2]) - at if eye is not None else -d
            q.side, (v, col, tri) = who.seen(float(np.degrees(np.arctan2(e[1] * d[0] - e[0] * d[1], -e @ d))), w, q.side)
            u = torch.tensor([[d[0], d[1], 0], [-d[1], d[0], 0], [0, 0, 1]], device=self.dev, dtype=torch.float32)
            out.append((v @ u + v.new_tensor([*at, float(q.floor(at))]), self._as_painted(v), col, tri, v.new_full((len(v), 1), self.alive)))
        if self.w and not self.folk:
            p = self._people(t, eye); out.append((*p, p[0].new_full((len(p[0]), 1), ROUGH)))
        if not out:
            return None
        at = np.cumsum([0] + [len(o[0]) for o in out])
        return (*(torch.cat([o[k] for o in out]) for k in range(3)), torch.cat([o[3] + int(a) for o, a in zip(out, at)]), torch.cat([o[4] for o in out]))

    def _as_painted(self, v):
        """The slope at which `over` leaves a colour as it is: its light is already in the picture."""
        return (self.sun * ((1 - .42) / (.62 + .12 * float(self.sun[2])))).expand_as(v)

    def _people(self, t, eye=None):
        parts = [p for w in self.w for p in w.pose(t, eye)]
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
        """Memory picture (f32 H W 3) and its depth -> the picture with people and their shadows, and how much noise every pixel of theirs needs:
        a rough figure becomes a person only from a high level, a painted car keeps its shape from a low one. 0 where nobody is.
        shadows: their shadows count too, for a picture that will be stored."""
        h, w = depth.shape
        c2w, K = (torch.as_tensor(m, device=self.dev, dtype=torch.float32) for m in (c2w, K))
        w2c = torch.linalg.inv(c2w)
        every = self._mesh(t, c2w[:3, 3].cpu().numpy())
        if every is None:
            return rgb, torch.zeros(h, w, device=self.dev)
        v, n, col, tri, wish = every
        far = torch.nan_to_num(depth, nan=1e4, posinf=1e4)
        flat = v - v[:, 2:] * self.slide
        flat = torch.cat([flat[:, :2], torch.full_like(v[:, 2:], .01)], -1)
        s, hit = self._draw(flat, wish, tri, w2c, K, h, w)
        cast = (s[..., 0] / s[..., 2].clamp(min=1e-3)).clamp(0, ROUGH)
        height = (c2w[:3, 3] + far[..., None] * (pixel_rays(K, h, w) @ c2w[:3, :3].T))[..., 2]
        on_ground = hit & (height.abs() < .35) & (s[..., 1] < far * 1.1 + .3)
        dark = F.avg_pool2d(on_ground[None, None].float(), 5, 1, 2)[0, 0, ..., None]
        rgb = rgb * (1 - .55 * dark)
        light = (.42 + .62 * (n @ self.sun).clamp(min=0) + .12 * n[:, 2:3].squeeze(-1)).clamp(0, 1.1)[:, None]
        o, hit = self._draw(v, torch.cat([col * light, wish], -1), tri, w2c, K, h, w)
        one = o[..., 5:].clamp(min=1e-3)
        m = (o[..., 5] * (o[..., 4] / one[..., 0] < far + .25)).clamp(0, 1)[..., None]
        who = torch.where(m[..., 0] > .3, (o[..., 3] / one[..., 0]).clamp(0, ROUGH), torch.where(dark[..., 0] > .1, cast, 0.0) if shadows else 0.0)
        return rgb * (1 - m) + (o[..., :3] / one).clamp(0, 1) * m, who


class Street(Actors):
    """Passers-by and cars on ways found in the engine's own walls and floors (live/ground.py). New ones come as the player moves on."""

    GROWN = 0.01        # how much the walls must have grown for a new map: a painted place adds some 3% to a block

    def __init__(self, people: int = 5, cars: int = 1, seed: int = 0, far: float = 20.0, shapes=(), folk=(), alive=ALIVE):
        super().__init__([], shapes=shapes, folk=folk, alive=alive)
        self.people, self.many, self.seed, self.far, self.at, self.job, self.pool, self.n = people, cars, seed, far, None, None, None, 0
        self.map = None         # ((whose walls, how many), Ground)

    def _look(self, voxels, eye, known):
        """Runs beside the game: ways for whoever is missing. The map of a whole block takes two seconds of plain Python, in which the game's own thread
        gets its turn only now and then, so it is made at the start, before anything is drawn, and again only when a new place was painted."""
        if voxels is not None:
            self.map = voxels.which, Ground(voxels)
        g = self.map[1]
        return g, g.strolls(known, eye, self.far, self.seed + self.n), g.lane(eye) if self.many else None

    def tend(self, field, eye, t: float, wait: bool = False):
        """Once per chunk. eye: the player."""
        eye = np.asarray(eye[:2], dtype=float)
        if self.pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(1, thread_name_prefix="street")
        if self.job is None and (self.at is None or np.hypot(*(eye - self.at)) > 6.0):
            self.w = [w for w in self.w if np.hypot(*(np.asarray(w.path) - eye).T).min() < self.far]            # they have walked out of sight
            which, old = (id(field), len(field._voxels)), self.map and self.map[0]
            copy = None
            if old is None or old[0] != which[0] or abs(which[1] - old[1]) > self.GROWN * old[1]:
                copy = type("Walls", (), dict(voxel_size=field.voxel_size, occ_threshold=field.occ_threshold, which=which, _voxels=dict(field._voxels)))()
            self.at, self.job = eye, self.pool.submit(self._look, copy, eye, self.people - len(self.w))
        if self.job is not None and (wait or self.job.done()):
            (g, strolls, lane), self.job = self.job.result(), None
            for p in strolls:
                self.n += 1
                w = Walker(p, seed=self.seed + self.n, floor=g.floor)
                w.offset = next((o for o in (float(v) for v in np.random.default_rng(self.n).uniform(0, 2 * w.length, 12)) if np.hypot(*(w.spot(t, o) - eye)) > 7.0), 0.0)      # nobody appears next to the player
                self.w.append(w)
            busy = [c for c in self.cars if c.place(t) and np.hypot(*(c.place(t)[0] - eye)) < 45]
            self.cars = busy if busy or lane is None else [Car(lane[::(-1) ** k], self.seed + self.n + k, 6.0 + 25.0 * k) for k in range(self.many)]
        for c in self.cars:
            c.tend(t, [*(w.spot(t) for w in self.w), *(o.place(t)[0] for o in self.cars if o is not c and o.place(t))], eye)
