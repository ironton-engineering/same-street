"""Persistent appearance memory: write-once pictures with depth, re-rendered at any pose.

Memory starts empty and grows only where the player looks. Each keyframe is a picture the model
painted plus the depth read back from that picture; there is no authored geometry anywhere. A
keyframe owns only the pixels nothing earlier had covered, so the first good look at a place is the
one that is kept. The same holds for space: a new surface may not appear where an earlier picture saw
straight through (`seen_empty`).

Retrieval depends on where a point is, never on when it was seen (P4) or which process saw it (P5).
Visibility is resolved by the z-buffer, so nothing leaks through a wall. Every keyframe carries the
state it was painted in ({"door:3": "open"}), and an edit region hides the frames painted under a
different state, so toggling a door brings back the same two pictures each time (P3).
"""
from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr

from .sky import Sky

STRIDE = 2      # mesh vertex spacing in keyframe pixels
FEATHER = 48    # pixels over which one keyframe hands over to the next
NEAR, FAR = 0.05, 2000.0


def pixel_rays(K: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Camera-space rays with z = 1, at pixel centres."""
    ys = torch.arange(h, device=K.device, dtype=torch.float32) + 0.5
    xs = torch.arange(w, device=K.device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], torch.ones_like(xx)], -1)


def look_pose(pos, yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """OpenCV c2w (x right, y down, z forward) in a Z-up world. yaw 0 faces +x, 90 faces +y."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    right = np.array([np.sin(y), -np.cos(y), 0.0])
    m = np.eye(4, dtype=np.float32)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, np.cross(fwd, right), fwd, pos
    return m


def fill_holes(rgb: torch.Tensor, known: torch.Tensor, depth: torch.Tensor | None = None, levels: int = 12) -> torch.Tensor:
    """Spread known colours smoothly into unknown pixels (push-pull). Exact where known.

    Holes open up behind near objects, so with a depth map the far side of the hole fills it.
    """
    m = known[None, None].float()
    if depth is not None:
        inv = torch.where(known & torch.isfinite(depth), 1 / depth.clamp(min=0.05), 0.0)[None, None]
        near = F.max_pool2d(torch.where(known[None, None], inv, 0.0), 9, 1, 4)
        hole_edge = F.max_pool2d(1 - m, 9, 1, 4) > 0
        far = -F.max_pool2d(torch.where(known[None, None], -inv, -1e9), 65, 1, 32)       # farthest surface nearby
        fg = hole_edge & (near > far * 1.15 + 1e-3) & (inv > far * 1.15 + 1e-3)
        src = torch.where(fg, 0.0, m)
        filled = _push_pull(rgb, src, levels)
        return torch.where(known[..., None], rgb, filled)
    return _push_pull(rgb, m, levels)


def fill_round(rgb: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """fill_holes for a full circle: its left and right ends are neighbours."""
    n = known.shape[1]
    turn = lambda t: torch.cat([t[:, -n // 2:], t, t[:, :n // 2]], 1)
    return torch.where(known[..., None], rgb, fill_holes(turn(rgb), turn(known))[:, n // 2: n // 2 + n])


def _push_pull(rgb: torch.Tensor, m: torch.Tensor, levels: int) -> torch.Tensor:
    v, a = [rgb.permute(2, 0, 1)[None] * m], [m]
    while len(v) <= levels and max(v[-1].shape[-2:]) > 1:
        v.append(F.avg_pool2d(v[-1], 2, ceil_mode=True, count_include_pad=False))
        a.append(F.avg_pool2d(a[-1], 2, ceil_mode=True, count_include_pad=False))
    levels = len(v) - 1
    out = v[-1] / a[-1].clamp(min=1e-9)
    for lv in range(levels - 1, -1, -1):
        up = F.interpolate(out, size=v[lv].shape[-2:], mode="bilinear", align_corners=False)
        conf = (a[lv] * 4).clamp(max=1.0)
        out = conf * v[lv] / a[lv].clamp(min=1e-9) + (1 - conf) * up
    return out[0].permute(1, 2, 0)


@dataclass
class Keyframe:
    rgb: torch.Tensor      # u8 H W 3
    depth: torch.Tensor    # f32 H W, inf = sky
    own: torch.Tensor      # bool H W: pixels this keyframe contributes
    c2w: torch.Tensor
    K: torch.Tensor
    prompt: str = ""
    state: dict = field(default_factory=dict)
    zone: object = None    # place it was painted in, so a sewer never shows the street through the floor
    spot: int | None = None     # which panorama it was cut from. Pictures of one spot agree with each other; two spots never quite do
    mesh: tuple | None = None   # (verts Nx3 world, uv Nx2, tris Mx3)
    tex: torch.Tensor | None = None     # f16 1 4 H W: colour + hand-over weight


@dataclass
class Edit:
    key: str                       # e.g. "door:3"
    aabb: tuple                    # (min xyz, max xyz)
    base: str = "closed"           # value assumed for keyframes painted before the key was discovered


class Memory:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.frames: list[Keyframe] = []
        self.edits: dict[str, Edit] = {}
        self.sky = Sky(device)
        self._probe: list[torch.Tensor] = []
        self._only: int | None = None       # while set, only this spot's pictures are looked at
        self._ctx = dr.RasterizeCudaContext(device=device)

    def _t(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    # ------------------------------------------------------------------ write
    def add(self, rgb, depth, c2w, K, own=None, prompt: str = "", state: dict | None = None, zone=None, sky: bool = True, spot: int | None = None) -> int:
        own = torch.ones_like(depth, dtype=torch.bool) if own is None else own
        kf = Keyframe(rgb.to(self.device, torch.uint8).clone(), depth.clone(), own.clone(),
                      self._t(c2w), self._t(K), prompt, dict(state or {}), zone, spot)
        kf.mesh = self._mesh(kf)
        kf.tex = torch.cat([kf.rgb.permute(2, 0, 1).float() / 255, self._weight(kf)[None]])[None].half()
        self.frames.append(kf)
        if sky:
            self.sky.write(kf.rgb, kf.depth, kf.c2w, kf.K, kf.own)
        return len(self.frames) - 1

    def invalidate(self, aabb, key: str, base: str = "closed") -> None:
        """From now on, frames painted under a different value of `key` are hidden inside `aabb`."""
        self.edits[key] = Edit(key, tuple(tuple(float(v) for v in c) for c in aabb), base)

    def _weight(self, kf: Keyframe) -> torch.Tensor:
        """1 inside, fading to a floor at the picture border and at the edge of what this keyframe owns."""
        h, w = kf.own.shape
        ys = torch.arange(h, device=self.device, dtype=torch.float32)[:, None].expand(h, w)
        xs = torch.arange(w, device=self.device, dtype=torch.float32)[None].expand(h, w)
        edge = torch.minimum(torch.minimum(xs, w - 1 - xs), torch.minimum(ys, h - 1 - ys))
        border = edge / torch.where(torch.isfinite(kf.depth), FEATHER, 6 * FEATHER)     # sky has no edges to hide a join, so it fades slowly
        inner = F.pad((~kf.own)[None, None].float(), (FEATHER // 2,) * 4)      # distance to un-owned, by box blur
        inner = 1 - F.avg_pool2d(inner, FEATHER + 1, 1)[0, 0] * 2
        return torch.minimum(border, inner).clamp(1e-3, 1.0)

    def _mesh(self, kf: Keyframe):
        h, w = kf.depth.shape
        s = STRIDE
        rays = pixel_rays(kf.K, h, w)[s // 2::s, s // 2::s]
        d = kf.depth[s // 2::s, s // 2::s]
        own = kf.own[s // 2::s, s // 2::s]
        ok = torch.isfinite(d)
        gh, gw = d.shape
        inv = torch.where(ok, 1.0 / d.clamp(min=NEAR), 0.0)
        # A plane is linear in 1/z, so an edge is a real surface if either side predicts the step.
        def joined(a, b, before, after):
            step = b - a
            slack = 0.02 * torch.maximum(a, b) + 1e-4
            near = step.abs() < slack
            return near | (((a - before) - step).abs() < slack) & (step.abs() < 0.10 * torch.maximum(a, b)) \
                        | (((after - b) - step).abs() < slack) & (step.abs() < 0.10 * torch.maximum(a, b))
        px = F.pad(inv[None, None], (1, 2, 1, 2), mode="replicate")[0, 0]
        c = px[1:gh + 1, 1:gw + 1]
        horiz = joined(c, px[1:gh + 1, 2:gw + 2], px[1:gh + 1, 0:gw], px[1:gh + 1, 3:gw + 3])
        vert = joined(c, px[2:gh + 2, 1:gw + 1], px[0:gh, 1:gw + 1], px[3:gh + 3, 1:gw + 1])
        idx = torch.arange(gh * gw, device=self.device, dtype=torch.int32).view(gh, gw)
        a, b, e, f = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        o = ok & own
        quad = o[:-1, :-1] & o[:-1, 1:] & o[1:, :-1] & o[1:, 1:]
        quad &= horiz[:-1, :-1] & horiz[1:, :-1] & vert[:-1, :-1] & vert[:-1, 1:]
        tris = torch.cat([torch.stack([a, e, b], -1)[quad], torch.stack([b, e, f], -1)[quad]]).contiguous()
        pts = (rays * torch.where(ok, d, 0.0)[..., None]).view(-1, 3) @ kf.c2w[:3, :3].T + kf.c2w[:3, 3]
        ys, xs = torch.meshgrid(torch.arange(gh, device=self.device), torch.arange(gw, device=self.device), indexing="ij")
        uv = torch.stack([(xs * s + s // 2 + 0.5) / w, (ys * s + s // 2 + 0.5) / h], -1).view(-1, 2).float()
        return pts.float(), uv, tris

    # ------------------------------------------------------------------- read
    def _candidates(self, c2w, K, h, w, limit: int, zones=None) -> list[int]:
        """The keyframes that together cover this view, oldest first.

        Greedy cover on a coarse grid: a cell counts once per keyframe that owns something there, and
        is worth most to whoever sees it sharply. Cost grows with the number kept, not the number stored.
        """
        pool = [i for i, f in enumerate(self.frames) if (zones is None or f.zone is None or f.zone in zones) and (self._only is None or f.spot == self._only)]
        if len(pool) <= limit:
            return pool
        gw, gh, w2c = 40, 22, torch.linalg.inv(c2w)
        while len(self._probe) < len(self.frames):
            self._probe.append(self._make_probe(self.frames[len(self._probe)]))
        P = torch.stack([self._probe[i] for i in pool])                          # N S 4: point, metres per picture pixel
        c = P[..., :3] @ w2c[:3, :3].T + w2c[:3, 3]
        z = c[..., 2].clamp(min=1e-3)
        u, v = (c[..., 0] / z * K[0, 0] + K[0, 2]) / w * gw, (c[..., 1] / z * K[1, 1] + K[1, 2]) / h * gh
        ok = (c[..., 2] > NEAR) & (u >= 0) & (u < gw) & (v >= 0) & (v < gh) & torch.isfinite(P[..., 3])
        sharp = torch.where(ok, (z / K[0, 0] / P[..., 3]).clamp(max=1.0), 0.0)
        cell = (v.long().clamp(0, gh - 1) * gw + u.long().clamp(0, gw - 1))
        near = torch.zeros(len(pool), gh * gw, device=self.device).scatter_reduce_(1, cell, sharp / z.sqrt(), "amax")
        gain = torch.zeros(len(pool), gh * gw, device=self.device).scatter_reduce_(1, cell, sharp, "amax").cpu().numpy()
        near = near.cpu().numpy()
        have, picked = np.zeros((2, gh * gw), np.float32), []
        for _ in range(limit):
            add = np.maximum(gain - have[0], 0).sum(1) + 0.5 * np.maximum(near - have[1], 0).sum(1)
            add[picked] = 0
            k = int(add.argmax())
            if add[k] < 0.5:
                break
            picked.append(k)
            have = np.maximum(have, np.stack([gain[k], near[k]]))
        return sorted(pool[k] for k in picked)

    def _make_probe(self, kf: Keyframe, n: int = 3000) -> torch.Tensor:
        """Points this keyframe owns, each with the size of one of its pixels there."""
        h, w = kf.own.shape
        y, x = torch.nonzero(kf.own & torch.isfinite(kf.depth), as_tuple=True)
        if y.numel() == 0:
            return torch.full((n, 4), torch.inf, device=self.device)
        take = torch.linspace(0, y.numel() - 1, n, device=self.device).long()
        y, x = y[take], x[take]
        d = kf.depth[y, x]
        ray = torch.stack([(x + 0.5 - kf.K[0, 2]) / kf.K[0, 0], (y + 0.5 - kf.K[1, 2]) / kf.K[1, 1], torch.ones_like(d)], -1)
        return torch.cat([(ray * d[:, None]) @ kf.c2w[:3, :3].T + kf.c2w[:3, 3], (d / kf.K[0, 0])[:, None]], -1)

    @torch.no_grad()
    def seen_empty(self, pts: torch.Tensor, slack: float = 0.08, zones=None) -> torch.Tensor:
        """True for points (H W 3) that lie in space an earlier picture looked straight through."""
        out = torch.zeros(pts.shape[:2], dtype=torch.bool, device=self.device)
        for f in self.frames:
            if zones is not None and f.zone is not None and f.zone not in zones or self._only is not None and f.spot != self._only:
                continue
            c = (pts - f.c2w[:3, 3]) @ f.c2w[:3, :3]
            z = c[..., 2]
            h, w = f.depth.shape
            u = (c[..., 0] / z.clamp(min=1e-3) * f.K[0, 0] + f.K[0, 2]).long()
            v = (c[..., 1] / z.clamp(min=1e-3) * f.K[1, 1] + f.K[1, 2]).long()
            ok = (z > 0.05) & (u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2)
            u, v = u.clamp(2, w - 3), v.clamp(2, h - 3)
            # nearest thing seen around that pixel, so an outline is not mistaken for a gap
            d = torch.stack([f.depth[v + a, u + b] for a, b in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))]).amin(0)
            out |= ok & f.own[v, u] & (z < d * (1 - slack) - 0.1)
        return out

    @torch.no_grad()
    def render(self, c2w, K, h: int, w: int, state: dict | None = None, limit: int = 24, allow_sky: bool = True, zones=None) -> dict:
        """Memory as seen from here. Pass allow_sky=False in enclosed places, zones = places in sight.

        rgb f32 0..1, depth f32 (inf = sky, nan = never seen), known bool, sharp f32 0..1 (picture
        pixels per screen pixel in the worst direction), src i32 keyframe index.
        """
        c2w, K, state = self._t(c2w), self._t(K), state or {}
        if self._only is None and any(f.spot is not None for f in self.frames):
            return self._by_spot(c2w, K, h, w, state, allow_sky, zones)
        dev = self.device
        w2c = torch.linalg.inv(c2w)
        proj = torch.zeros(4, 4, device=dev)
        proj[0, 0], proj[0, 2] = 2 * K[0, 0] / w, 2 * K[0, 2] / w - 1
        proj[1, 1], proj[1, 2] = 2 * K[1, 1] / h, 2 * K[1, 2] / h - 1
        proj[2, 2], proj[2, 3] = (FAR + NEAR) / (FAR - NEAR), -2 * FAR * NEAR / (FAR - NEAR)
        proj[3, 2] = 1
        mvp = proj @ w2c
        cand = self._candidates(c2w, K, h, w, limit, zones)
        zbest = torch.full((h, w), torch.inf, device=dev)
        layers = []
        for i in cand:
            kf = self.frames[i]
            pts, uv, tris = kf.mesh
            if tris.shape[0] == 0:
                continue
            clip = torch.cat([pts, torch.ones_like(pts[:, :1])], -1) @ mvp.T
            rast, db = dr.rasterize(self._ctx, clip[None].contiguous(), tris, (h, w))
            hit = rast[0, ..., 3] > 0
            if not bool(hit.any()):
                continue
            attr, da = dr.interpolate(torch.cat([uv, pts], -1)[None].contiguous(), rast, tris, rast_db=db, diff_attrs=[0, 1])
            attr, da = attr[0], da[0]
            # The back of a surface was never seen: it hides what is behind it but shows nothing.
            a, b, c = (pts[tris[:, j].long()] for j in range(3))
            nrm = torch.cross(b - a, c - a, dim=-1)
            back = ((nrm * (c2w[:3, 3] - a)).sum(-1) * (nrm * (kf.c2w[:3, 3] - a)).sum(-1)) < 0
            facing = ~back[(rast[0, ..., 3].long() - 1).clamp(min=0)]
            for key, ed in self.edits.items():
                if kf.state.get(key, ed.base) != state.get(key, ed.base):
                    lo, hi = self._t(ed.aabb[0]), self._t(ed.aabb[1])
                    hit = hit & ~((attr[..., 2:] > lo) & (attr[..., 2:] < hi)).all(-1)
            z = torch.where(hit, (attr[..., 2:] - c2w[:3, 3]) @ c2w[:3, 2], torch.inf)
            col = F.grid_sample(kf.tex.float(), attr[None, ..., :2] * 2 - 1, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
            kh, kw = kf.depth.shape
            ux, uy, vx, vy = da[..., 0] * kw, da[..., 1] * kw, da[..., 2] * kh, da[..., 3] * kh
            fro, det = ux * ux + uy * uy + vx * vx + vy * vy, (ux * vy - uy * vx).abs()
            q = torch.sqrt(((fro - torch.sqrt((fro * fro - 4 * det * det).clamp(min=0))) / 2).clamp(min=1e-8)).clamp(max=1.0)
            layers.append([i, z, col, torch.where(hit & facing, q, 0.0)])
        # A shape guessed from far away is only a placeholder. Where a clearly sharper look at about the same
        # depth exists, the coarse one neither shows nor hides anything.
        if layers:
            best_q, best_z = torch.zeros(h, w, device=dev), torch.full((h, w), torch.inf, device=dev)
            for _, z, _, q in layers:
                up = (q > 0.55) & ((q > best_q + 0.15) | ((q > best_q - 0.15) & (z < best_z)))
                best_q, best_z = torch.where(up, q, best_q), torch.where(up, z, best_z)
            for L in layers:
                stale = (L[3] < 0.45 * best_q) & ((L[1] > best_z * 0.6) | (L[3] < 0.3 * best_q))     # a very coarse sheet in front: the sharp look saw through it
                L[1], L[3] = torch.where(stale, torch.inf, L[1]), torch.where(stale, 0.0, L[3])
            # The first sharp look settles the depth too: later ones may not creep in front of it.
            settled = torch.full((h, w), torch.inf, device=dev)
            for L in layers:
                creep = (L[1] < settled) & (L[1] > settled * 0.9)
                L[1] = torch.where(creep, settled, L[1])
                settled = torch.where((L[3] > 0.75) & (L[1] < settled * 0.9), L[1], settled)
                zbest = torch.minimum(zbest, L[1])
        acc, wsum = torch.zeros(h, w, 3, device=dev), torch.zeros(h, w, device=dev)
        rgb, left = torch.zeros(h, w, 3, device=dev), torch.ones(h, w, device=dev)
        sharp = torch.zeros(h, w, device=dev)
        src = torch.full((h, w), -1, dtype=torch.int32, device=dev)
        # Oldest first. The first picture that is sharp enough here settles the pixel; the rest only fill in.
        for i, z, col, q in layers:
            q = torch.where(z < zbest * 1.03 + 0.02, q, 0.0)
            a = ((q - 0.45) / 0.3).clamp(0, 1) * col[..., 3]
            rgb = rgb + (left * a)[..., None] * col[..., :3]
            src = torch.where((left > 0.5) & (q > 0) & ((left * (1 - a) <= 0.5) | (q > sharp)), i, src)
            left = left * (1 - a)
            wt = q ** 6 * col[..., 3]
            acc, wsum = acc + col[..., :3] * wt[..., None], wsum + wt
            sharp = torch.maximum(sharp, q)
        known = wsum > 0
        rgb = rgb + left[..., None] * acc / wsum.clamp(min=1e-20)[..., None]
        depth = torch.where(known, zbest, torch.nan)
        out = {"rgb": rgb, "depth": depth, "known": known, "sharp": sharp, "src": src}
        return self._with_sky(out, c2w, K, ~known & ~torch.isfinite(zbest)) if allow_sky else out

    def _by_spot(self, c2w, K, h, w, state, allow_sky, zones, most: int = 3):
        """The nearest panorama is the picture. The next ones only show what it could not see, and nothing where it saw through:
        a street mixed from two paintings of itself is torn everywhere they differ."""
        at = {}
        for f in self.frames:
            if f.spot is not None and (zones is None or f.zone is None or f.zone in zones):
                at.setdefault(f.spot, f.c2w[:3, 3])
        order = sorted(at, key=lambda s: float((at[s] - c2w[:3, 3]).norm()))[:most]
        out, rays = None, pixel_rays(K, h, w) @ c2w[:3, :3].T
        try:
            for n, s in enumerate(order):
                self._only = s
                r = self.render(c2w, K, h, w, state, 10, False, zones)
                if out is None:
                    out = r
                else:
                    new = r["known"] & ~out["known"]
                    pts = c2w[:3, 3] + rays * torch.where(new, r["depth"], 1e4)[..., None]
                    for t in order[:n]:
                        self._only = t
                        new &= ~self.seen_empty(pts, zones=zones)
                    out = {k: torch.where(new[..., None] if v.dim() == 3 else new, r[k], v) for k, v in out.items()}
                if float(out["known"].float().mean()) > 0.995:
                    break
        finally:
            self._only = None
        if out is None:
            z = lambda *a, v=0.0, t=torch.float32: torch.full(a, v, dtype=t, device=self.device)
            out = {"rgb": z(h, w, 3), "depth": z(h, w, v=torch.nan), "known": z(h, w, v=False, t=torch.bool), "sharp": z(h, w), "src": z(h, w, v=-1, t=torch.int32)}
        return self._with_sky(out, c2w, K, ~out["known"]) if allow_sky else out

    def _with_sky(self, r, c2w, K, todo):
        """Sky has no depth, so it is recalled by direction, from one dome shared by all pictures."""
        (h, w), (rgb, depth, known, sharp, src) = todo.shape, (r[k] for k in ("rgb", "depth", "known", "sharp", "src"))
        if self.sky.height is not None and self.sky.height - float(c2w[2, 3]) < 2.2 and bool(todo.any()):
            col, there = self.sky.look(pixel_rays(K, h, w) @ c2w[:3, :3].T)
            take = todo & there
            rgb = torch.where(todo[..., None], col, rgb)
            depth = torch.where(take, torch.inf, depth)
            sharp = torch.where(take, 1.0, sharp)
            known = known | take
        return {"rgb": rgb, "depth": depth, "known": known, "sharp": sharp, "src": src}

    # -------------------------------------------------------------- save, load
    def save(self, path) -> None:
        from atomic_save import memory_file, staged_save

        with staged_save(path, allowed=memory_file) as out:
            # Only the caller touches CUDA. Bound host copies to twelve frames
            # and propagate all compression failures before publishing.
            pending = deque()
            with ThreadPoolExecutor(max_workers=12, thread_name_prefix="save") as pool:
                for k, f in enumerate(self.frames):
                    if len(pending) == 12:
                        pending.popleft().result()
                    pending.append(pool.submit(
                        np.savez_compressed, out / f"kf_{k:05d}.npz",
                        rgb=f.rgb.cpu().numpy(), depth=f.depth.cpu().numpy(), own=f.own.cpu().numpy(),
                        c2w=f.c2w.cpu().numpy(), K=f.K.cpu().numpy(),
                        meta=json.dumps({"prompt": f.prompt, "state": f.state, "zone": f.zone, "spot": getattr(f, "spot", None)}),
                    ))
                for future in pending:
                    future.result()
            if len(list(out.glob("kf_*.npz"))) != len(self.frames):
                raise OSError("Incomplete keyframe save")
            if self.sky._tex is None and self.sky.height is not None:
                self.sky.settle()                   # so the guessed part of the sky is saved too, not black
            np.savez_compressed(out / "sky.npz", rgb=self.sky.rgb.cpu().numpy(), have=self.sky.have.cpu().numpy(),
                                height=np.nan if self.sky.height is None else self.sky.height)
            (out / "edits.json").write_text(json.dumps([[e.key, e.aabb, e.base] for e in self.edits.values()]))

    @classmethod
    def load(cls, path, device: str = "cuda") -> "Memory":
        mem = cls(device)
        dome = Path(path) / "sky.npz"
        for p in sorted(Path(path).glob("kf_*.npz")):
            d = np.load(p)
            meta = json.loads(str(d["meta"]))
            t = lambda k: torch.from_numpy(d[k]).to(device)
            mem.add(t("rgb"), t("depth").float(), d["c2w"], d["K"], t("own"), meta["prompt"], meta["state"], meta.get("zone"), sky=not dome.exists(), spot=meta.get("spot"))
        if dome.exists():
            d = np.load(dome)
            mem.sky.rgb, mem.sky.have = (torch.from_numpy(d[k]).to(device) for k in ("rgb", "have"))
            mem.sky.height = None if np.isnan(d["height"]) else float(d["height"])
            blank = bool(((mem.sky.have == 0) & (mem.sky.rgb.amax(-1) == 0)).any()) and mem.sky.height is not None
            mem.sky.settle() if blank else mem.sky._build()
        for key, aabb, *base in json.loads((Path(path) / "edits.json").read_text()):
            mem.invalidate(aabb, key, *base)
        return mem

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for f in self.frames for t in (f.rgb, f.depth, f.own, f.tex, *f.mesh)) + self.sky.bytes()
