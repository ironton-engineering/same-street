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


def _best_links(z, normal, cams, K, d, old=None, extra=()):
    """For every pixel, from the view that looks at it most directly: log distance, slope of the surface, sky, and the steps to its right and lower neighbour."""
    n, h, w = z.shape
    dev, S = z.device, d.shape[:2]
    ray = pixel_rays(K, h, w).norm(dim=-1)
    nan = lambda: torch.full(S, torch.nan, device=dev)
    best, L0, up, gx, gy, sky = torch.zeros(S, device=dev), nan(), nan(), nan(), nan(), torch.zeros(S, dtype=torch.bool, device=dev)
    was = None if old is None else nan()
    say = torch.zeros(4, *S, device=dev)                    # what all views together think: how many see sky, how many something, its mean log distance and square

    def vote(L, inside):
        some = inside & torch.isfinite(L)
        v = torch.where(some, L, 0.0)
        say[0] += inside & torch.isinf(L); say[1] += some; say[2] += v; say[3] += v * v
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
        vote(L, inside)
        L0, up = torch.where(take, fin(L), L0), torch.where(take, nz, up)
        gx, gy = torch.where(take, fin(right - L), gx), torch.where(take, fin(down - L), gy)
        if old is not None:
            was = torch.where(take, fin(_sample(torch.log(old[i].clamp(min=0.05) * ray), g)), was)
    for zi, ci, Ki in extra:
        eh, ew = zi.shape
        c = d @ ci[:3, :3]
        front = c[..., 2]
        g = torch.stack([(c[..., 0] / front.clamp(min=1e-3) * Ki[0, 0] + Ki[0, 2]) / ew, (c[..., 1] / front.clamp(min=1e-3) * Ki[1, 1] + Ki[1, 2]) / eh], -1) * 2 - 1
        inside = (front > 0.2) & (g.abs().amax(-1) < 0.98)
        near = F.grid_sample(torch.log(zi.clamp(min=0.05) * pixel_rays(Ki, eh, ew).norm(dim=-1))[None, None], g[None], mode="nearest", align_corners=False)[0, 0]
        vote(torch.where(inside, near, torch.nan), inside)
    return L0, up, sky, gx, gy, best > 0, was, say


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


def uprights(L: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor, lat: torch.Tensor, flat: torch.Tensor, eye: float, far: float = 40.0) -> tuple[torch.Tensor, list, int]:
    """Palms, lamp posts, signs, parasols: everything that stands on a thin foot. They are found from distance alone: a narrow upright strip that is
    nearer than what lies to its left and to its right, and whatever hangs on it. flat: surfaces that face up.
    -> for every pixel of one, how far over the ground its foot is (nan elsewhere); a list (column, distance, width of the foot, top, measured
    distance); how many feet could be seen."""
    import numpy as np
    from scipy.ndimage import find_objects, label
    x, la, level = L[::2, ::2].cpu().numpy(), lat[::2].cpu().numpy()[:, None], flat[::2, ::2].cpu().numpy()
    joined = ((gy.abs() < 0.02) & (gy != 0)).cpu().numpy()
    joined = joined[::2, ::2] & joined[1::2, ::2]                           # to the pixel below, without a jump
    h, w = x.shape
    rad = 2 * math.pi / w
    ld = np.nan_to_num(x, nan=9.0) + np.log(np.cos(la))                      # log distance over the ground, 9 = sky
    rho, up = np.exp(ld), eye + np.exp(np.nan_to_num(x, nan=9.0)) * np.sin(la)
    zone = np.isfinite(x) & (up > 1.1) & (up < 4.0) & (rho < far)
    away = np.clip(0.7 / (rho * rad), 3, w // 12).astype(int)               # 70 cm to either side
    yy, xx = np.mgrid[:h, :w]
    back = np.minimum(ld[yy, (xx - away) % w], ld[yy, (xx + away) % w])
    strip = zone & (back - ld > 0.05)
    turn = int(strip.sum(0).argmin())                                       # cut the ring where nothing stands
    R = lambda a: np.roll(a, -turn, 1)
    ld, rho, up, strip, back, joined, level, seen = (R(a) for a in (ld, rho, up, strip, back, joined, level, np.isfinite(x)))
    lab, _ = label(strip, np.ones((3, 3)))
    foot, found, feet, poles = np.full((h, w), np.nan, np.float32), [], 0, []
    for i, box in enumerate(find_objects(lab), 1):
        m = lab[box] == i
        rows = np.flatnonzero(m.any(1))
        if len(rows) < 6:
            continue
        r = float(np.median(rho[box][m]))
        tall, wide = len(rows) * rad * r, float(np.median(m[rows].sum(1))) * rad * r
        if tall < 0.9 or not 0.03 < wide < 0.9 or tall < 2.5 * wide or m.shape[1] * rad * r > 0.5 * tall + 2 * wide:
            continue
        poles.append((r, i, box, m, rows, wide, float(np.median(back[box][m]))))
    for r, i, box, m, rows, wide, behind in sorted(poles, key=lambda p: -p[0]):                    # near ones last: they stand in front
        y0, x0 = box[0].start, box[1].start
        mid = lambda k: x0 + int(round(float(np.mean(np.flatnonzero(m[k])))))
        # Where its foot can be seen the ground tells how far it is, and does so far better than the thing itself: a thin post in front of a
        # street is measured up to half too far, though its foot is right.
        y, half, r0 = y0 + int(rows[-1]), max(1, int(wide / (r * rad) / 6)), r
        c = mid(rows[-1])
        cc, start = np.arange(max(0, c - half), min(w, c + half + 1)), y
        ground = lambda y: y < h - 12 and level[y, cc].mean() > 0.5 and np.median(up[y, cc]) < 0.35 and np.ptp(np.median(up[y + 2: y + 12:3][:, cc], 1)) < 0.05
        while y < h - 1 and not ground(y) and joined[y, cc].mean() > 0.5:
            y += 1
        if r < 15 and ground(y) and (0.5 if r < 6 else 0.88) * r < np.median(rho[y, cc]) < 1.1 * r:
            r0, feet = float(np.median(rho[y, cc])) + wide / 2, feet + 1
            n = max(2, int(wide / (r * rad) * 0.75))
            low = np.zeros((h, w), bool)
            low[start:y, max(0, c - n):c + n + 1] = True
            foot[low & seen & (np.abs(ld - math.log(r)) < 0.6)] = r0        # its lowest part, down to the ground
        # what hangs on it: joined to it, and nearer to it than to what lies behind
        a = int(4.5 / (r * rad))
        c = mid(rows[0])
        q0, q1 = max(0, c - a), min(w, c + a + 1)
        own = np.zeros((h, w), bool)
        own[box] = m
        own = body = own[:, q0:q1]
        gap = min(behind, 9.0) - math.log(r)
        near = seen[:, q0:q1] & (ld[:, q0:q1] > math.log(0.6 * r)) & (up[:, q0:q1] > 2.0)
        for part in (0.5, 0.35, 0.2) if gap > 0.08 else ():
            parts = label(near & (ld[:, q0:q1] < math.log(r) + min(part * gap, 0.35)) | own, np.ones((3, 3)))[0]
            k = np.unique(parts[own])
            t = np.isin(parts, k[k > 0])
            if t[:, :2].sum() + t[:, -2:].sum() < 6:                        # it ends before the edge of this window: not the wall behind it
                body = t
                break
        else:                                                               # at least the stem, all the way up, and a crown as wide as a palm's
            if gap > 0.08:
                stem = own | t & (np.abs(np.arange(q0, q1) - c) * rad * r < max(0.5, wide))
                top = int(np.flatnonzero(stem.any(1))[0])
                around = np.hypot(np.arange(h)[:, None] - top, np.arange(q0, q1) - mid(rows[0])) * rad * r < 2.8
                body = stem | t & around & (np.arange(h)[:, None] < top + 1.5 / (rad * r))
        foot[:, q0:q1][body] = r0
        found.append(((c + turn) % w * 2, r0, wide, float(np.percentile(up[:, q0:q1][body], 99)), r))
    foot = np.roll(foot, turn, 1)
    out = torch.from_numpy(foot).to(L.device).repeat_interleave(2, 0).repeat_interleave(2, 1)
    return torch.where(torch.isfinite(L), out, torch.nan), found, feet


def likeness(pic, sky, solid, passes: int = 4):
    """How much every pixel of a picture (h w 3, 0 to 1) looks like this picture's own sky rather than like what stands in it, by colour and by how smooth it is: log
    odds, None where there is no sky to compare with. What was taken for solid but looks like sky, such as a white cloud, spoils the comparison, so it is
    left out and the comparison made again."""
    import numpy as np
    from scipy.ndimage import sobel, uniform_filter
    if sky.sum() < 500 or solid.sum() < 500:
        return None
    b = (np.clip(pic, 0, 0.999) * 16).astype(int)
    b = b[..., 0] * 256 + b[..., 1] * 16 + b[..., 2]
    grey = pic.mean(-1)
    t = np.clip((np.log(np.hypot(sobel(grey, 0), sobel(grey, 1)) + 3e-3) + 6) * 4, 0, 23).astype(int)
    odds = lambda v, n, a, k: np.log((np.bincount(v[sky], minlength=n) + a) / (sky.sum() + a * n)) - np.log((np.bincount(v[k], minlength=n) + a) / (k.sum() + a * n))
    k = solid
    for _ in range(passes):
        like = uniform_filter(odds(b, 4096, 0.5, k)[b] + 0.7 * odds(t, 24, 5, k)[t], 9, mode=("nearest", "wrap"))
        k = solid & (like < -0.5)
        if k.sum() < 500:
            break
    return like


def clouds(L: torch.Tensor, sky: torch.Tensor, say: torch.Tensor, lat: torch.Tensor, pano: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Looking up at big clouds the depth model often takes the sky for a ceiling a few metres away, which would then hang in the street as a white sheet.
    Its ceilings are never in the same place twice, so doubtful is what one view in four calls sky, and what the views put at very different distances;
    thin edges, where views always differ a little, are left alone. But the views also differ over the upper floors of a house close by and the
    underside of a bridge: doubt is sky only where the painting has the colours of its own sky, and runs into the sky.
    -> sky, and what is solid but was not measured well (see `raised`)."""
    from scipy.ndimage import label
    import numpy as np
    q = lambda t: t[..., ::4, ::4]
    n_sky, n, m, sq = q(say)
    up = q(lat[:, None].expand_as(L))
    spread = (sq / n.clamp(min=1) - (m / n.clamp(min=1)) ** 2).clamp(min=0).sqrt()
    unsure = (n_sky / (n_sky + n).clamp(min=1) > 0.24) | ((n >= 2) & (spread > 0.35))
    grow = lambda t, r: F.max_pool2d(F.pad(t[None, None].float(), (r, r, 0, 0), mode="circular"), 2 * r + 1, 1, (r, 0))[0, 0] > 0.5
    doubt = grow(~grow(~((up > math.radians(8)) & unsure), 3), 3) | (n_sky > n)
    # what is left hanging in the air without touching anything lower, and small, goes too
    solid = (torch.isfinite(q(L)) & ~q(sky) & ~doubt).cpu().numpy()
    lab, k = label(solid)
    if k:
        low = np.full(k + 1, 9.0); np.minimum.at(low, lab.ravel(), np.repeat(lat[::4].cpu().numpy(), lab.shape[1]))
        gone = (low > math.radians(12)) & (np.bincount(lab.ravel(), minlength=k + 1) < 1500); gone[0] = False
        doubt |= torch.from_numpy(gone[lab]).to(L.device)
    walls = torch.zeros_like(doubt)
    if pano is not None:
        pic = F.interpolate(pano.permute(2, 0, 1)[None].float(), size=tuple(doubt.shape), mode="area")[0].permute(1, 2, 0).cpu().numpy()
        sure = ((n_sky > 0) & (n == 0)).cpu().numpy()
        like = likeness(pic, sure & (up > math.radians(3)).cpu().numpy(), ((n > 0) & (n_sky == 0) & ~unsure & (up > math.radians(3)) & (up < math.radians(25))).cpu().numpy())
        asked = (doubt | q(sky)) & (up > math.radians(4))
        if like is None:                                                    # no sky in sight, or nothing but sky: the count of the views decides
            walls = asked & (n > n_sky)
        else:
            blue = (torch.from_numpy(like).to(L.device) > 0.3) & asked
            lab, k = label((blue | torch.from_numpy(sure).to(L.device)).cpu().numpy(), np.ones((3, 3)))
            # a window that mirrors the sky is small and does not run into it
            runs = (np.bincount(lab.ravel(), sure.ravel(), minlength=k + 1) > 60) | (np.bincount(lab.ravel(), minlength=k + 1) > 1600); runs[0] = False
            walls = asked & ~torch.from_numpy(runs[lab]).to(L.device)
        walls = grow(~grow(~walls, 4), 4) & asked                           # palm leaves and wires against the sky stay with it
    full = lambda t: t.repeat_interleave(4, 0).repeat_interleave(4, 1)
    walls = full(walls)
    return (sky | (full(doubt) & (lat > math.radians(4))[:, None])) & ~walls, walls


def raised(dist: torch.Tensor, walls: torch.Tensor, own: torch.Tensor, lat: torch.Tensor) -> torch.Tensor:
    """Upper floors nobody measured well stand on what is under them: every column of such a patch is as far away over the ground as the wall right below it.
    Only what its own view (own, metres) puts further away than that, a tower behind the shops, stays there: the mistake is always a ceiling that is too near."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d, label, percentile_filter
    q = lambda t: t[2::4, 2::4].cpu().numpy()
    fill, c = q(walls), np.cos(q(lat[:, None].expand_as(dist)))
    if not fill.any():
        return dist
    rho = q(dist) * c; rho[~np.isfinite(rho) | fill] = np.nan
    n, w = fill.shape
    turn = int(fill.sum(0).argmin())
    fill, rho = np.roll(fill, -turn, 1), np.roll(rho, -turn, 1)
    lab, k = label(fill, np.ones((3, 3)))
    out = np.full(fill.shape, np.nan, np.float32)
    for i in range(1, k + 1):
        t = lab == i
        cols = np.flatnonzero(t.any(0))
        foot = n - 1 - np.argmax(t[::-1, cols], 0)
        for reach in (6, 40):                                               # 1.5 degrees below it, or else 10
            r = np.full(len(cols), np.nan)
            for j, (x, y) in enumerate(zip(cols, foot)):
                v = rho[y + 1:y + 1 + reach, x]; v = v[np.isfinite(v)]
                if len(v) >= 3:
                    r[j] = np.median(v[:6])
            if np.isfinite(r).sum() >= max(2, 0.03 * len(cols)):
                break
        good = np.isfinite(r)
        if not good.any():
            continue
        r = np.interp(cols, cols[good], r[good])
        wall = gaussian_filter1d(percentile_filter(r, 70, size=min(25, len(r)), mode="nearest"), 3, mode="nearest")       # a lamp or a leaf before the wall is not the wall
        r = np.where(np.abs(np.log(r / wall)) < 0.12, r, wall)
        line = np.zeros(w); line[cols] = r
        out = np.where(t, line[None], out)
    out = torch.from_numpy(np.roll(out, turn, 1)).to(dist)
    out = out.repeat_interleave(4, 0).repeat_interleave(4, 1) / torch.cos(lat)[:, None]
    out = torch.where(torch.isfinite(own) & (own > 1.3 * out), own, out)
    return torch.where(walls, torch.where(torch.isfinite(out), out, torch.inf), dist)


@torch.no_grad()
def whole(z: torch.Tensor, normal: torch.Tensor, cams: torch.Tensor, K: torch.Tensor, yaw0: float, eye: float, old: torch.Tensor | None = None,
          h: int = H, w: int = W, tall: float = TALL, iters: int = 1200, turns: int = 4, extra=(), outside: bool = True, pano: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """z N H W: depth of each view, camera-z metres, inf = sky, already roughly on one scale (station.solve_depths). normal N H W 3 in camera axes.
    old N H W: what earlier spots say these views should measure, nan elsewhere.
    extra: (depth, camera, lens) of more views that only help to tell sky from things. outside: False where there is no sky at all.
    pano: the painting itself, 0 to 1, for telling its sky by colour.
    -> metres along each ray of the panorama (inf = sky, nan = no view looked there), and what was found."""
    dev = z.device
    d = directions(h, w, yaw0, tall, dev)
    lat = (h / 2 - torch.arange(h, device=dev) - 0.5) / h * math.radians(tall)
    L0, up, sky, gx, gy, seen, lo, say = _best_links(z, normal, cams, K, d, old, extra)
    high = torch.zeros_like(sky)
    if outside:
        sky, high = clouds(L0, sky, say, lat, pano)
    L0 = torch.where(sky, torch.nan, L0)
    del d, say
    down = lambda t: torch.cat([t[1:], t[-1:]])
    # what stands on a thin foot stands upright: all of it as far away over the ground as its foot
    foot, stand, feet = uprights(L0, torch.nan_to_num(gx), torch.nan_to_num(gy), lat, up > 0.8, eye)
    tree = torch.isfinite(foot)
    high &= ~tree
    own, L0 = torch.where(high, torch.exp(L0), torch.nan), torch.where(high, torch.nan, L0)
    on = torch.isfinite(L0)
    wall, ground = up < 0.25, (up > 0.95) & (lat < -0.02)[:, None]
    c, s = torch.log(torch.cos(lat)), torch.log(torch.sin(-lat).clamp(min=1e-4))
    wx, wy = (torch.isfinite(gx) & on & torch.roll(on, -1, 1)).float(), (torch.isfinite(gy) & on & down(on)).float()
    gx, gy = torch.nan_to_num(gx), torch.nan_to_num(gy)
    ex, ey = gx.abs() > EDGE, gy.abs() > EDGE + (s - down(s)).abs()[:, None] * 2          # jumps
    wx, wy = wx * torch.where(ex, 0.05, 1.0), wy * torch.where(ey, 0.05, 1.0)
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

    want, hold = torch.where(tree, torch.log(torch.nan_to_num(foot, nan=1.0)) - c[:, None], want), torch.where(tree, 0.02, hold)
    ties = [(k, t * ~(tree[:-k] | tree[k:]), flat) for k, t, flat in ties]
    wx = wx * (tree == torch.roll(tree, -1, 1))                             # and what is behind it stays where it is
    wy = wy * (tree == down(tree))

    pad = lambda f, k: torch.cat([f.new_zeros(k, w), f]) - torch.cat([f, f.new_zeros(k, w)])       # what a tie between rows y and y + k adds to each

    def A(x):
        fx, fy = wx * (torch.roll(x, -1, 1) - x), wy[:-1] * (x[1:] - x[:-1])
        out = hold * x - fx + torch.roll(fx, 1, 1) + pad(fy, 1)
        for k, t, _ in ties:
            out += pad(t * (x[k:] - x[:-k]), k)
        return out
    both_ends = lambda t, k: torch.cat([t.new_zeros(k, w), t]) + torch.cat([t, t.new_zeros(k, w)])
    x, fullx, fully = want.clone(), wx, wy
    for turn in range(turns):
        if turn:                                                            # views that disagree about a jump: let it be a clean break, not a ramp
            wx = torch.where(ex, fullx / (1 + ((torch.roll(x, -1, 1) - x - gx) / 0.05) ** 2), fullx)
            wy = torch.where(ey, fully / (1 + ((down(x) - x - gy) / 0.05) ** 2), fully)
        fx, fy = wx * gx, (wy * gy)[:-1]
        b = hold * want - fx + torch.roll(fx, 1, 1) + pad(fy, 1)
        D = hold + wx + torch.roll(wx, 1, 1) + both_ends(wy[:-1], 1)
        for k, t, flat in ties:
            b += pad(t * flat, k)
            D = D + both_ends(t, k)
        r = b - A(x)
        y = r / D
        p, rz = y.clone(), (r * y).sum(dtype=torch.float64)
        first = float(rz)
        for _ in range(iters // turns):
            q = A(p)
            a = (rz / (p * q).sum(dtype=torch.float64)).float()
            x += a * p
            r -= a * q
            y = r / D
            new = (r * y).sum(dtype=torch.float64)
            if float(new) < 1e-7 * first:
                break
            p, rz = y + (new / rz).float() * p, new
    before, after = lean(torch.where(on, L0, torch.nan), wall & on, lat), lean(torch.where(on, x, torch.nan), wall & on, lat)
    out = torch.where(sky, torch.inf, torch.where(on & seen, torch.exp(x), torch.nan))
    if bool(high.any()):
        out = raised(out, high, own, lat)
    moved = (x - L0)[on].abs()
    moved = moved[:: max(1, moved.numel() // 500000)]
    return out, {"lean_was": before[0], "lean_was_p90": before[1], "lean": after[0], "lean_p90": after[1], "moved_p90": float(torch.quantile(moved, 0.9)) * 100,
                 "left": (float(rz) / first) ** 0.5 if first else 0.0, "uprights": len(stand), "feet": feet, "stand": stand, "foot": foot, "raised": 100 * float(high.float().mean())}


def behind_tables(dist: torch.Tensor, eye: float, stems: torch.Tensor | None = None, tall: float = TALL) -> tuple[torch.Tensor, dict]:
    """The wall seen between a parasol and the tables under it is measured as a slide from the one to the other. The front above them says where it stands: what
    slides below 2.1 m, between the things and the front, goes back to the front; what stands upright by itself, what is as near as the things, and
    trunks (stems h w) stay. dist h w, metres."""
    import numpy as np, warnings
    from scipy.ndimage import binary_closing, binary_dilation, binary_opening, minimum_filter1d
    H, W = dist.shape
    q = 4
    d = dist[q // 2::q, q // 2::q].cpu().numpy().astype(np.float32)
    h, w = d.shape
    lat = ((0.5 - (np.arange(h) + 0.5) / h) * math.radians(tall))[:, None]
    rho = np.where(np.isfinite(d), d, np.nan) * np.cos(lat)
    up = eye + rho * np.tan(lat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        high = np.where((up > 2.6) & (up < 6.0), rho, np.nan)
        front = np.nanmedian(high, 0)
        sure = (np.isfinite(high).sum(0) >= 6) & (np.nanmedian(np.abs(high - front), 0) / front < 0.04) & (front > 3) & (front < 40)
        line = np.where(sure, front, np.nan)                                # a palm or a lamp before the front is not the front
        pad = 12
        near = np.stack([np.roll(line, k) for k in range(-pad, pad + 1)])
        wall = np.where(np.isfinite(near).sum(0) > pad, np.nanmedian(near, 0), np.nan)
        wall = np.where(np.abs(np.log(line / wall)) < 0.08, line, wall)
        u = rho / wall
        low = (up > 0.15) & (up < 2.1) & (u < 0.98)
        things = np.where(low & (up > 0.3), u, np.nan)
        thing = np.nanpercentile(things, 10, axis=0)
    thing = minimum_filter1d(np.where(np.isfinite(thing), thing, 1.0), 9, mode="wrap")
    step = math.radians(tall) / h
    dy = np.abs(np.gradient(u, axis=0)) / np.maximum(np.abs(np.gradient(up, axis=0)), 1e-3)
    dx = np.abs((np.roll(u, -1, 1) - np.roll(u, 1, 1)) / 2) / (rho * step)
    slides = np.nan_to_num(np.maximum(dy, dx)) > 0.12
    go = low & slides & (u > thing + 0.3 * (1 - thing)) & (thing < 0.9)
    go = binary_opening(binary_closing(go, np.ones((3, 3))) & low, np.ones((2, 2)))
    if stems is not None:
        go &= ~binary_dilation(stems[q // 2::q, q // 2::q].cpu().numpy(), np.ones((3, 9)))
    full = lambda t: torch.from_numpy(np.ascontiguousarray(t)).to(dist.device).repeat_interleave(q, -1)
    m, r = full(go).repeat_interleave(q, 0), full(wall.astype(np.float32))
    la = ((0.5 - (torch.arange(H, device=dist.device) + 0.5) / H) * math.radians(tall))[:, None]
    to = torch.minimum(r[None] / torch.cos(la), torch.where(la < -1e-3, eye / torch.sin(-la).clamp(min=1e-3), torch.inf))
    return torch.where(m & torch.isfinite(dist) & torch.isfinite(to) & (to > dist), to, dist), {"behind": 100 * float(go.mean())}


def footings(dist: torch.Tensor, eye: float, tall: float = TALL) -> tuple[torch.Tensor, dict]:
    """A front stands upright down to its foot, and there the ground begins. The depth model rounds that corner off: the last metre of a wall runs towards the
    camera like a skirt, and is painted like one from the next place. Column by column: where the wall between 1.2 and 2.6 m is upright and what is below
    it slides without a step and without another upright part down to the ground, it becomes wall down to its foot and level ground from there.
    A car or a table in front of the wall has a step or an upright side of its own and is left alone. dist h w, metres, on flat ground."""
    import numpy as np
    from scipy.ndimage import median_filter
    H, W = dist.shape
    q = 2
    d = dist[q // 2::q, q // 2::q].cpu().numpy().astype(np.float32)
    h, w = d.shape
    lat = (0.5 - (np.arange(h) + 0.5) / h) * math.radians(tall)
    rho = np.where(np.isfinite(d), d, np.nan) * np.cos(lat)[:, None]
    up = eye + rho * np.tan(lat)[:, None]
    band = (up > 1.2) & (up < 2.6)
    n = band.sum(0)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        r = np.nanmedian(np.where(band, rho, np.nan), 0)
        even = np.nanmedian(np.abs(np.where(band, rho, np.nan) - r), 0) / r < 0.03
    good = (n >= 5) & even & (r > 2.0) & (r < 45.0)
    first = np.where(good, h - 1 - np.argmax(band[::-1], 0), h)             # the lowest row of the wall
    end, state = np.full(w, -1), good.copy()
    was, stem, total, bad = r.copy(), np.zeros(w), np.zeros(w), np.zeros(w, bool)
    ground = np.where(lat < -0.02, eye / np.tan(np.maximum(-lat, 1e-4)), np.inf)
    for y in range(h // 2, h - 4):
        on = state & (y > first)
        if not on.any() and y > h // 2 + 40 and not (state & (first >= y)).any():
            break
        a, z = rho[y], up[y]
        gone = on & (~np.isfinite(a) | (np.abs(np.log(np.maximum(a, 0.1) / was)) > 0.05))
        low = on & ~gone & ((z < 0.08) | (a > 0.97 * ground[y]))
        body = on & ~gone & ~low & (a < 0.93 * r)
        dz, da = np.abs(z - up[y - 1]), np.abs(a - rho[y - 1])
        total += body
        stem += body & (da < 0.35 * dz)
        end[low] = y
        bad |= gone
        state &= ~(gone | low)
        was = np.where(on, a, was)
    skirt = good & (end > 0) & ~bad & (stem < 0.3 * np.maximum(total, 1)) & (total >= np.maximum(3, 0.4 * (end - first)))
    skirt = median_filter(skirt.astype(np.uint8), 9, mode="wrap") > 0
    skirt &= good & (end > 0)
    foot = -np.arctan(eye / np.maximum(r, 0.1))
    t = lambda x: torch.from_numpy(np.asarray(x)).to(dist.device).repeat_interleave(q)
    r_, on, y0, y1, foot = t(r.astype(np.float32)), t(skirt), t(first) * q, t(end) * q + 2 * q, t(foot.astype(np.float32))
    y = torch.arange(H, device=dist.device)[:, None]
    la = ((0.5 - (torch.arange(H, device=dist.device) + 0.5) / H) * math.radians(tall))[:, None]
    # below the foot the ground is level until it meets what was measured there
    last = torch.maximum(y1, ((0.5 - foot / math.radians(tall)) * H).long() + 2)
    part = on[None] & (y > y0[None]) & (y <= last[None]) & torch.isfinite(dist)
    wall, floor = r_[None] / torch.cos(la), eye / torch.sin(-la).clamp(min=1e-3)
    return torch.where(part, torch.where(la > foot[None], wall, floor), dist), {"skirts": 100 * float(skirt.mean())}


def hanging(dist: torch.Tensor, pano: torch.Tensor, stems: torch.Tensor, tall: float = TALL) -> tuple[torch.Tensor, dict]:
    """What is left wrong high up in a finished street panorama: patches of sky taken for a ceiling a few metres away, and things that hang in the air, such as a
    crown whose trunk was lost in front of a bright sky. dist h w, inf = sky; pano f32 of any size.
    stems h w: what was found to stand on a thin foot.
    Patches that have the colours of this picture's own sky become sky. A loose thing gets the distance of what stands right under it, and
    the stem between the two is closed; with nothing under it, it goes to the sky, where it at least stays in its place."""
    import numpy as np
    from scipy.ndimage import binary_dilation, find_objects, label
    h, w = dist.shape
    d = dist[2::4, 2::4].cpu().numpy().astype(np.float32)
    n, m = d.shape
    pic = F.interpolate(pano.permute(2, 0, 1)[None].float(), size=(n, m), mode="area")[0].permute(1, 2, 0).cpu().numpy()
    lat = np.degrees((0.5 - (np.arange(n) + 0.5) / n) * math.radians(tall))[:, None] * np.ones((1, m))
    inf, on = np.isinf(d), np.isfinite(d)
    out, new = d.copy(), {"sheets": 0.0, "joined": 0, "dropped": 0}
    like = likeness(pic, inf, on & (lat > 3) & (lat < 25))
    if like is not None:
        sheet = on & (lat > 18) & (like > 0.3)
        lab, k = label(sheet)
        big = np.bincount(lab.ravel(), minlength=k + 1) > 150
        big &= np.bincount(lab.ravel(), binary_dilation(inf, iterations=3).ravel(), minlength=k + 1) > 20; big[0] = False       # not a window that mirrors the sky
        sheet = big[lab]
        out[sheet] = np.inf
        new["sheets"] = 100 * float(sheet.mean())
    solid = np.isfinite(out)
    roll = int(solid[lat[:, 0] > 5].sum(0).argmin())                        # cut the ring where the sky comes down furthest
    out, solid = np.roll(out, -roll, 1), np.roll(solid, -roll, 1)
    lab, k = label(solid, np.ones((3, 3)))
    ground = np.unique(lab[lat[:, 0] < 0])
    near = label(binary_dilation(solid & ~np.isin(lab, ground), iterations=7))[0]            # a frond a step away from its crown belongs to it
    lab = np.where(np.isin(lab, ground) | ~solid, lab, near + k + 1)
    k = int(lab.max()); size = np.bincount(lab.ravel(), minlength=k + 1)
    c, thin = np.cos(np.radians(lat)), np.roll(stems[2::4, 2::4].cpu().numpy(), -roll, 1) & solid & (lat > 0)
    for i, box in enumerate(find_objects(lab), 1):
        if box is None or i in ground:
            continue
        t = lab[box] == i
        y1, x0, x1 = box[0].stop, box[1].start, box[1].stop
        mid, ys = x0 + int(np.median(np.nonzero(t)[1])), ()
        # first a stem that leads up to it, however much it leans; then anything right under it
        for what, reach, side in ((thin, 20, (x1 - x0) / 2 + 3 / tall * n), (solid, 10, max(4, 3 / tall * n))) if size[i] > 300 else ():
            y0, left = max(0, y1 - round(4 / tall * n)), max(0, int(mid - side))
            part = lab[y0:y1 + round(reach / tall * n), left:int(mid + side) + 1]
            ys, xs = np.nonzero(np.isin(part, ground[ground > 0]) & what[y0:y0 + part.shape[0], left:left + part.shape[1]])
            if len(ys):
                break
        if len(ys):
            j = int((ys + 0.5 * np.abs(xs + left - mid)).argmin())
            y, x = min(n - 1, y0 + ys[j] + 2), xs[j] + left
            r = float(out[y, x] * c[y, 0]) if np.isfinite(out[y, x]) else float("nan")
            if np.isfinite(r):
                v = out[box]
                own = float(np.median(v[t] * c[box][t]))
                v[t] *= r / own
                wide = max(1, int(round(0.2 / r / math.radians(tall) * n)))
                for q in range(y1 - 3, y):
                    cx = int(round(mid + (x - mid) * (q - y1 + 3) / max(1, y - y1 + 3)))
                    s = slice(max(0, cx - wide), cx + wide + 1)
                    out[q, s] = np.where(np.isinf(out[q, s]), r / c[q, 0], out[q, s])
                new["joined"] += 1
                continue
        out[box][t] = np.inf
        new["dropped"] += 1
    out = np.roll(out, roll, 1)
    changed = torch.from_numpy(~((out == d) | (np.isnan(out) & np.isnan(d)))).to(dist.device).repeat_interleave(4, 0).repeat_interleave(4, 1)
    big = torch.from_numpy(out / d).to(dist)                                # what moved keeps its fine relief
    big = big.repeat_interleave(4, 0).repeat_interleave(4, 1)
    full = torch.from_numpy(out).to(dist).repeat_interleave(4, 0).repeat_interleave(4, 1)
    fine = torch.where(torch.isfinite(dist) & torch.isfinite(big), dist * big, full)
    return torch.where(changed, fine, dist), new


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
