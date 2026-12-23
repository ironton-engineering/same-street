"""One distance map for a whole panorama.

Its views used to be measured one by one, and each kept its own answer: a palm's trunk came from the level view and its crown
from the slanted one, a few metres apart, so it snapped in two as soon as the camera moved. Window glass was measured a little too far or too near,
so shopfronts leaned. Here every pair of neighbouring pixels takes its difference in distance from the one view that sees it best,
and all pixels are solved together. Points above each other on one wall are tied so that the wall stands upright, and the road is held flat at the
depth of the eye. Relief, such as a balcony, a recess or a kerb, is kept.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .memory import pixel_rays

H, W, TALL = 1920, 5760, 120.0      # 16 pixels per degree
EDGE = 0.006                        # a step in log distance from one pixel to the next that is an edge, not a slope


def directions(h: int, w: int, yaw0: float, tall: float, device) -> torch.Tensor:
    from live.plan360 import sphere_dirs
    return sphere_dirs(h, w, yaw0, tall, device)


def _sample(x: torch.Tensor, g: torch.Tensor, jump: float = 0.02) -> torch.Tensor:
    """x h w, nan and inf allowed: smooth on surfaces, never an average across an edge."""
    near = F.grid_sample(x[None, None], g[None], mode="nearest", padding_mode="border", align_corners=False)[0, 0]
    ok = torch.isfinite(x)
    s = F.grid_sample(torch.stack([torch.where(ok, x, 0.0), ok.float()])[None], g[None], mode="bilinear", padding_mode="border", align_corners=False)[0]
    return torch.where((s[1] > 0.999) & ((s[0] - near).abs() < jump), s[0], near)


def _best_links(z, normal, cams, K, d, old=None):
    """For every pixel, from the view that looks at it most directly: log distance, slope of the surface, sky, and the steps to its right and lower neighbour."""
    n, h, w = z.shape
    dev, S = z.device, d.shape[:2]
    ray = pixel_rays(K, h, w).norm(dim=-1)
    nan = lambda: torch.full(S, torch.nan, device=dev)
    best, L0, up, gx, gy, sky = torch.zeros(S, device=dev), nan(), nan(), nan(), nan(), torch.zeros(S, dtype=torch.bool, device=dev)
    was = None if old is None else nan()
    for i in range(n):
        c = d @ cams[i][:3, :3]
        front = c[..., 2]
        g = torch.stack([(c[..., 0] / front.clamp(min=1e-3) * K[0, 0] + K[0, 2]) / w, (c[..., 1] / front.clamp(min=1e-3) * K[1, 1] + K[1, 2]) / h], -1) * 2 - 1
        g = torch.where((front > 0.2)[..., None], g, 5.0)
        inside = g.abs().amax(-1) < 0.99
        if not bool((inside & (front > best)).any()):
            continue
        L = torch.where(inside, _sample(torch.log(z[i].clamp(min=0.05) * ray), g), torch.nan)       # sky: inf
        lift = (normal[i] @ cams[i][:3, :3].T)[..., 2].abs()
        nz = _sample(lift, g, 0.3)
        right, down = torch.roll(L, -1, 1), torch.cat([L[1:], torch.full((1, S[1]), torch.nan, device=dev)])
        take = inside & (front > best)
        fin = lambda t: torch.where(torch.isfinite(t), t, torch.nan)
        best = torch.where(take, front, best)
        sky = torch.where(take, torch.isinf(L), sky)
        L0, up = torch.where(take, fin(L), L0), torch.where(take, nz, up)
        gx, gy = torch.where(take, fin(right - L), gx), torch.where(take, fin(down - L), gy)
        if old is not None:
            was = torch.where(take, fin(_sample(torch.log(old[i].clamp(min=0.05) * ray), g)), was)
    return L0, up, sky, gx, gy, best > 0, was


def lean(x: torch.Tensor, wall: torch.Tensor, lat: torch.Tensor, span: int = 32) -> tuple[float, float]:
    """How far walls are from upright, in degrees over two degrees of picture: middle value and 90th percentile."""
    r = x + torch.log(torch.cos(lat))[:, None]                                      # log of the distance over the ground
    solid = (F.max_pool2d((~wall)[None, None].float(), (span + 1, 1), 1, (0, 0))[0, 0] < 0.5)
    s = (r[span:] - r[:-span]) / (lat[:-span] - lat[span:])[:, None]
    ok = solid & torch.isfinite(s)
    if int(ok.sum()) < 100:
        return float("nan"), float("nan")
    a = torch.rad2deg(torch.atan(s * (torch.cos(lat[span // 2:-(span // 2)]) ** 2)[: s.shape[0], None]))[ok].abs()
    a = a[:: max(1, a.numel() // 500000)]
    return float(a.median()), float(torch.quantile(a, 0.9))


@torch.no_grad()
def whole(z: torch.Tensor, normal: torch.Tensor, cams: torch.Tensor, K: torch.Tensor, yaw0: float, eye: float, old: torch.Tensor | None = None,
          h: int = H, w: int = W, tall: float = TALL, iters: int = 800) -> tuple[torch.Tensor, dict]:
    """z N H W: depth of each view, camera-z metres, inf = sky, already roughly on one scale (station.solve_depths). normal N H W 3 in camera axes.
    old N H W: what earlier spots say these views should measure, nan elsewhere.
    -> metres along each ray of the panorama (inf = sky, nan = no view looked there), and what was found."""
    dev = z.device
    d = directions(h, w, yaw0, tall, dev)
    lat = (h / 2 - torch.arange(h, device=dev) - 0.5) / h * math.radians(tall)
    L0, up, sky, gx, gy, seen, lo = _best_links(z, normal, cams, K, d, old)
    del d
    down = lambda t: torch.cat([t[1:], t[-1:]])
    on = torch.isfinite(L0)
    wall, ground = up < 0.25, (up > 0.95) & (lat < -0.02)[:, None]
    c, s = torch.log(torch.cos(lat)), torch.log(torch.sin(-lat).clamp(min=1e-4))
    wx, wy = torch.isfinite(gx).float(), torch.isfinite(gy).float()
    gx, gy = torch.nan_to_num(gx), torch.nan_to_num(gy)
    wx, wy = wx * torch.where(gx.abs() > EDGE, 0.05, 1.0), wy * torch.where(gy.abs() > EDGE + (s - down(s)).abs()[:, None] * 2, 0.05, 1.0)
    wy[-1] = 0
    # An upright wall: two of its points above each other are equally far away over the ground. Asked of points 3 and 9 degrees apart, not of
    # neighbours, because a front has balconies and ledges: forcing every pixel upright adds their errors up into a lean.
    ties = []
    for deg, slack in ((3.0, 0.035), (9.0, 0.07)):
        k = round(deg / tall * h)
        flat = (c[:-k] - c[k:])[:, None]                                    # log distance grows by this much from row y to row y + k
        both = wall[:-k] & wall[k:] & on[:-k] & on[k:] & ((torch.nan_to_num(L0[k:] - L0[:-k]) - flat).abs() < slack)
        ties.append((k, both * (4.0 / k), flat))
    # what is held on to: a little of every view's own answer, more of what memory knows, and the ground at eye height
    want, hold = torch.where(on, L0, 0.0), torch.where(on, 1e-4, 1.0)
    if old is not None:
        same = on & torch.isfinite(lo) & ((lo - L0).abs() < 0.2)
        want, hold = torch.where(same, lo, want), torch.where(same, 1e-3, hold)
    floor = torch.where(lat < -0.05, math.log(eye) - s, torch.nan)[:, None].expand(h, w)
    near = on & ground & ((L0 - floor).abs() < 0.04) & (floor < math.log(15.0))
    want, hold = torch.where(near, floor, want), torch.where(near, 1e-2, hold)

    pad = lambda f, k: torch.cat([f.new_zeros(k, w), f]) - torch.cat([f, f.new_zeros(k, w)])       # what a tie between rows y and y + k adds to each

    def A(x):
        fx, fy = wx * (torch.roll(x, -1, 1) - x), wy[:-1] * (x[1:] - x[:-1])
        out = hold * x - fx + torch.roll(fx, 1, 1) + pad(fy, 1)
        for k, t, _ in ties:
            out += pad(t * (x[k:] - x[:-k]), k)
        return out
    fx, fy = wx * gx, (wy * gy)[:-1]
    b = hold * want - fx + torch.roll(fx, 1, 1) + pad(fy, 1)
    D = hold + wx + torch.roll(wx, 1, 1)
    both_ends = lambda t, k: torch.cat([t.new_zeros(k, w), t]) + torch.cat([t, t.new_zeros(k, w)])
    D = D + both_ends(wy[:-1], 1)
    for k, t, flat in ties:
        b += pad(t * flat, k)
        D = D + both_ends(t, k)
    x = want.clone()
    r = b - A(x)
    y = r / D
    p, rz, first = y.clone(), (r * y).sum(dtype=torch.float64), None
    for _ in range(iters):
        q = A(p)
        a = (rz / (p * q).sum(dtype=torch.float64)).float()
        x += a * p
        r -= a * q
        y = r / D
        new = (r * y).sum(dtype=torch.float64)
        first = first or float(rz)
        if float(new) < 1e-7 * first:
            break
        p, rz = y + (new / rz).float() * p, new
    before, after = lean(torch.where(on, L0, torch.nan), wall & on, lat), lean(torch.where(on, x, torch.nan), wall & on, lat)
    out = torch.where(sky, torch.inf, torch.where(on & seen, torch.exp(x), torch.nan))
    moved = (x - L0)[on].abs()
    moved = moved[:: max(1, moved.numel() // 500000)]
    return out, {"lean_was": before[0], "lean_was_p90": before[1], "lean": after[0], "lean_p90": after[1], "moved_p90": float(torch.quantile(moved, 0.9)) * 100,
                 "left": (float(rz) / first) ** 0.5 if first else 0.0}


def as_view(dist: torch.Tensor, c2w: torch.Tensor, K: torch.Tensor, h: int, w: int, yaw0: float, tall: float = TALL) -> torch.Tensor:
    """The shared map as one camera at its centre sees it: camera-z metres, inf = sky, nan = nobody looked there."""
    ray = pixel_rays(K, h, w)
    far = ray.norm(dim=-1)
    d = (ray / far[..., None]) @ c2w[:3, :3].T
    right = (math.radians(yaw0) - torch.atan2(d[..., 1], d[..., 0])) / (2 * math.pi)
    v = 0.5 - torch.asin(d[..., 2].clamp(-1, 1)) / math.radians(tall)
    pad, W0 = 4, dist.shape[1]
    x = torch.log(torch.cat([dist[:, -pad:], dist, dist[:, :pad]], 1))
    g = torch.stack([(((right + 0.5) % 1.0) * W0 + pad) / (W0 + 2 * pad), v], -1) * 2 - 1
    out = torch.exp(_sample(x, g)) / far
    return torch.where((v > 0) & (v < 1), out, torch.nan)
