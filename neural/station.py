"""Everything around one standing point, made in one go: plan once, paint every view from the plan, solve all depths together.

A walk is a string of stations a few metres apart. Its plan is pinned to what memory holds sharply
and is shown the rest of what memory knows as an even blur, so the layout stays but a stretched old picture is
never copied; full-size views are then painted from the plan. Because all views of a station share one camera centre they can be compared
pixel by pixel, and one solve makes their depths agree with each other, with memory and with the floor.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from .imagine import SHARPEN, Imaginer, _dilate, _erode, borrow_colour
from .lift import _smooth_dist, _smooth_fill
from .memory import FEATHER, fill_holes, look_pose, pixel_rays

G = 8       # depth solve works on every 8th pixel
LAYERS = 9  # and lets this many depth layers move separately,
KERB = 0.035    # log step in height that is no longer the same ground: 6 cm at eye height
STIFF = 4.0 # at this price for squashing or stretching the depth between them
REDRAW = ("Finish this 360 degree street view panorama. The blurred parts show what is really there: redraw them in sharp detail with "
          "exactly the same layout, objects and colours. Replace flat grey areas with the rest of the same place. Keep the sharp parts "
          "exactly as they are. Seamless equirectangular panorama, documentary photo. ")


def _turn(c_from: torch.Tensor, c_to: torch.Tensor, K: torch.Tensor, h: int, w: int, stride: int = 1) -> torch.Tensor:
    """For each pixel of one view, its place in another view from the same point: grid_sample coords, nan behind."""
    d = pixel_rays(K, h, w)[stride // 2::stride, stride // 2::stride] @ (c_from[:3, :3].T @ c_to[:3, :3])
    z = d[..., 2]
    g = torch.stack([(d[..., 0] / z * K[0, 0] + K[0, 2]) / w, (d[..., 1] / z * K[1, 1] + K[1, 2]) / h], -1) * 2 - 1
    return torch.where((z > 0.05)[..., None], g, torch.nan)


def solve_depths(z: torch.Tensor, cams: torch.Tensor, K: torch.Tensor, eye: float, mem_z: torch.Tensor | None = None,
                 steps: int = 400, room: bool = False) -> tuple[torch.Tensor, dict]:
    """z N H W (camera-z metres, inf = sky) -> the same, with one smooth scale field per view chosen so that all
    views, what memory already holds (mem_z, nan = nothing) and the floor `eye` metres down agree.

    room: there is one floor and no kerb, and the views from which it is seen best are the ones looking down: all views count alike.
    The field also varies with depth, so a palm and the wall behind it can each move to where the others see them."""
    n, H, W = z.shape
    dev = z.device
    rays = pixel_rays(K, H, W)[G // 2::G, G // 2::G]
    far = rays.norm(dim=-1)
    zs = z[:, G // 2::G, G // 2::G]
    ld = torch.where(torch.isfinite(zs), torch.log(zs.clamp(min=0.05) * far), torch.nan)
    h, w = ld.shape[1:]
    pairs, grids = [], []
    for i in range(n):
        for j in range(n):
            if i != j and float((cams[i][:3, 2] * cams[j][:3, 2]).sum()) > 0.55:
                g = _turn(cams[i], cams[j], K, H, W, G)
                if float((g.abs().amax(-1) < 1).float().mean()) > 0.05:
                    pairs.append((i, j)); grids.append(g)
    I, J = torch.tensor([p[0] for p in pairs], device=dev), torch.tensor([p[1] for p in pairs], device=dev)
    gr = torch.stack(grids)
    inside = gr.abs().amax(-1) < 0.98
    gr = torch.nan_to_num(gr, nan=5.0)
    pick = lambda x: F.grid_sample(x[J][:, None], gr, mode="nearest", align_corners=False)[:, 0]
    dj = pick(torch.nan_to_num(ld, nan=0.0))
    both = inside & torch.isfinite(ld[I]) & (pick(torch.isfinite(ld).float()) > 0.5)
    diff = torch.where(both, torch.nan_to_num(ld[I]) - dj, 0.0)
    # floor: flat, facing up, near
    p = torch.where(torch.isfinite(zs), zs, torch.nan)[..., None] * rays[None]
    p = torch.einsum("nhwc,nkc->nhwk", p, cams[:, :3, :3])
    dx, dy = F.pad(p[:, :, 2:] - p[:, :, :-2], (0, 0, 1, 1)), F.pad(p[:, 2:] - p[:, :-2], (0, 0, 0, 0, 1, 1))
    nr = torch.cross(dx, dy, dim=-1)
    floor = (nr[..., 2].abs() / nr.norm(dim=-1).clamp(min=1e-9) > 0.97) & (p[..., 2] < -0.3 * eye) & (p[..., :2].norm(dim=-1) < 14)
    fl = torch.where(floor, torch.log((-p[..., 2]).clamp(min=0.05)) - np.log(eye), 0.0)
    fl_ok = floor & (fl.abs() < 0.7)
    # The eye stands `eye` metres above the ground at its feet. A pavement behind a kerb is flat too, but higher: pressing it down onto the road
    # moves every shop on it away by 8 percent. So only what a view puts level with its nearest ground counts as floor.
    flat_r = p[..., :2].norm(dim=-1)
    for i in range(n):
        m = fl_ok[i]
        if int(m.sum()) > 40 and not room:
            close = m & (flat_r[i] <= torch.quantile(flat_r[i][m], 0.3))
            fl_ok[i] = m & ((fl[i] - fl[i][close].median()).abs() < KERB)
    if mem_z is not None:
        mz = mem_z[:, G // 2::G, G // 2::G]
        mk = torch.isfinite(mz) & torch.isfinite(zs)
        md = torch.where(mk, torch.log(zs.clamp(min=0.05)) - torch.log(mz.clamp(min=0.05)), 0.0)
    P = torch.zeros(n, 1, LAYERS, 5, 8, device=dev, requires_grad=True)
    c = torch.zeros(n, 1, 1, 1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [c], "lr": 0.03}, {"params": [P], "lr": 0.01}])
    def cell(ld_):                                      # where each pixel sits in the field: across, down, depth (1 to 150 m)
        a, b = ld_.shape[1:]
        v, u = torch.meshgrid(torch.linspace(-1, 1, a, device=dev), torch.linspace(-1, 1, b, device=dev), indexing="ij")
        return torch.stack([u.expand_as(ld_), v.expand_as(ld_), (torch.nan_to_num(ld_, nan=5.0) / 2.5 - 1).clamp(-1, 1)], -1)[:, None]
    up = lambda at: F.grid_sample(P, at, mode="bilinear", align_corners=True)[:, 0, 0] + c[:, 0]
    small = cell(ld)
    level = (cams[:, 2, 2].abs() < 0.1) & (not room)
    leads, follows = (level[I] & ~level[J])[:, None, None], (level[J] & ~level[I])[:, None, None]      # nobody leads in a room
    rob = lambda e, s: (e * e / (e * e + s * s))
    m = lambda x, k: (x * k).sum() / k.sum().clamp(min=1)
    with torch.enable_grad():
        for it in range(steps):
            s = 0.4 if it < steps // 3 else 0.12
            S = up(small)
            # level views see things down to the ground they stand on; the slanted ones follow them and never pull them along
            a = torch.where(leads, S[I].detach(), S[I])
            b = torch.where(follows, pick(S).detach(), pick(S))
            loss = m(rob(diff + a - b, s), both) + 0.3 * m(rob(fl + S, s), fl_ok)
            if mem_z is not None and bool(mk.any()):
                loss = loss + 1.0 * m(rob(md + S, s), mk)
            loss = loss + 0.5 * ((P[..., 1:] - P[..., :-1]) ** 2).mean() + 0.5 * ((P[..., 1:, :] - P[..., :-1, :]) ** 2).mean() \
                + STIFF * (((P[:, :, 1:] - P[:, :, :-1]) * (LAYERS - 1) / 5) ** 2).mean() + 0.02 * (P ** 2).mean()     # without this all depths would slide together
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        S = up(small)
        e = (diff + S[I] - pick(S)).abs()[both]
        q = lambda x, f: float(torch.quantile(x[:: max(1, x.numel() // 200000)], f)) * 100 if x.numel() else 0.0
        info = {"views_p50": q(e, .5), "views_p90": q(e, .9), "floor_p50": q((fl + S).abs()[fl_ok], .5)}
        if mem_z is not None and bool(mk.any()):
            info["memory_p50"], info["memory_p90"] = q((md + S).abs()[mk], .5), q((md + S).abs()[mk], .9)
        full = pixel_rays(K, H, W).norm(dim=-1)
        out = [torch.where(torch.isfinite(z[i]), z[i] * torch.exp(F.grid_sample(P[i:i + 1], cell(torch.log(z[i:i + 1].clamp(0.05, 1e3) * full)), mode="bilinear", align_corners=True)[0, 0, 0] + c[i, 0]), z[i]) for i in range(n)]
        return torch.stack(out), info


EMPTY = ("Remove every person from this 360 degree street view panorama. The pavements, crossings, chairs and tables are empty of people. "
         "Keep everything else exactly as it is: buildings, trees, signs, furniture, parked cars, shadows and light. ")


def _blur(x: torch.Tensor, r: int) -> torch.Tensor:
    """Even blur of an H W C picture, about r pixels wide."""
    x = x.permute(2, 0, 1)[None]
    for _ in range(3):
        x = F.avg_pool2d(F.pad(x, (r // 2,) * 4, mode="replicate"), r // 2 * 2 + 1, 1)
    return x[0].permute(1, 2, 0)


def _seam(x: torch.Tensor, m: torch.Tensor) -> float:
    """Colour step across the border of m, against the usual step over the same distance inside it. 1 = no visible join."""
    a = F.avg_pool2d(x.permute(2, 0, 1)[None], 5, 1, 2)[0]
    inner, outer = _erode(m, 12), ~_dilate(m, 12)
    across, within = [], []
    for d in ((0, 26), (0, -26), (26, 0), (-26, 0)):
        step = (a - torch.roll(a, d, (1, 2))).abs().mean(0)
        across.append(step[torch.roll(inner, d, (0, 1)) & outer]); within.append(step[inner].mean())
    return float(torch.cat(across).mean() / torch.stack(within).mean())


def fit_to_memory(mem, depth, r, need, c, K, zones=None, base=None):
    """Join a new picture's depth to what memory shows at the same camera (r), and keep new surfaces out of space that is
    known to be empty. `base`: the pictures allowed to object, all by default. Returns the depth and what still doesn't fit."""
    H, W = depth.shape
    base = list(mem.frames) if base is None else base
    if r is not None and bool(torch.isfinite(r["depth"]).any()):
        old = torch.isfinite(r["depth"]) & (r["sharp"] > 0.1)
        keep = old & (r["sharp"] > 0.45)
        off = torch.where(old & torch.isfinite(depth), torch.log(r["depth"].clamp(min=0.05)) - torch.log(depth.clamp(min=0.05)), 0.0)
        same = old & torch.isfinite(depth) & (off.abs() < 0.25)
        field = _blur(_smooth_fill(off, same.float() * (0.1 + r["sharp"]))[..., None], 16)[..., 0]
        depth = depth * torch.exp(field.clamp(-0.25, 0.25) * _smooth_dist(same, 200))     # the join closes without a step
        depth = torch.where(keep | (r["known"] & ~torch.isfinite(r["depth"])), r["depth"], depth)
    place = lambda z_: c[:3, 3] + torch.where(torch.isfinite(z_), z_, 1e4)[..., None] * (pixel_rays(K, H, W) @ c[:3, :3].T)
    tail, mem.frames = mem.frames, base
    ghost = need & mem.seen_empty(place(depth), zones=zones)
    if bool(ghost.any()) and base:
        # The direction of a painted pixel is certain, its distance is not. Move it back along its own ray, onto the
        # old surface if there is one, else to the first distance no earlier picture has looked through.
        if r is not None:
            depth = torch.where(ghost & torch.isfinite(r["depth"]), r["depth"], depth)
        back, far = torch.ones_like(depth), need & mem.seen_empty(place(depth), zones=zones)
        for k in range(1, 13):
            back = torch.where(far, 1.12 ** k, back)
            far = need & mem.seen_empty(place(depth * back), zones=zones)
            if not bool(far.any()):
                break
        depth, ghost = depth * back, far
    mem.frames = tail
    return depth, ghost


def unseen(r):
    """What memory doesn't hold sharply in this view, without slivers and hairlines."""
    seen = r["known"] & (r["sharp"] > 0.6)
    seen = _dilate(_erode(seen, 3), 3) & seen
    return ~(seen | (_erode(_dilate(seen, 3), 3) & ~seen))


class Stations:
    def __init__(self, im: Imaginer, step: float = 30.0, enough: float = 0.03, plan_sharp: float = 0.1):
        self.im, self.step, self.enough, self.plan_sharp = im, step, enough, plan_sharp

    def _canvas(self, pics, cams, c):
        """The station's pictures so far, turned to face this way."""
        im = self.im
        acc, ws = torch.zeros(im.h, im.w, 3, device="cuda"), torch.zeros(im.h, im.w, device="cuda")
        K = im.mem._t(im.K)
        for p, cj in zip(pics, cams):
            if float((c[:3, 2] * cj[:3, 2]).sum()) < 0.3:
                continue
            g = _turn(c, cj, K, im.h, im.w)
            m = torch.nan_to_num(1 - g.abs().amax(-1), nan=-1.0)
            wt = (m * im.w / 2 / FEATHER - 0.2).clamp(0, 1) ** 2
            acc = acc + F.grid_sample(p.permute(2, 0, 1)[None].float() / 255, torch.nan_to_num(g, nan=5.0)[None], mode="bicubic", align_corners=False)[0].permute(1, 2, 0) * wt[..., None]
            ws = ws + wt
        return (acc / ws.clamp(min=1e-6)[..., None]).clamp(0, 1), ws > 1e-3

    @torch.no_grad()
    def build(self, pos, heading: float, scene: str, photo: torch.Tensor | None = None, yaws=None, seed: int = 0, state=None,
              zone=None, zones=None, allow_sky: bool = True, up=()) -> dict:
        """Fill in everything around `pos`. `photo` (u8) is what the first station starts from, facing `heading`.
        `up` lists extra rings of views by pitch, for tall buildings: [(34, 8)] = 8 views round, 34 degrees up."""
        from live.level import camera_tilt
        from live.plan360 import PLAIN, Plan, paint_round, seen_from
        im, mem, t0 = self.im, self.im.mem, time.time()
        K, H, W, tilt = mem._t(im.K), im.h, im.w, 0.0
        prompt = SHARPEN + scene
        im.painter.encode([PLAIN + scene, REDRAW + scene, EMPTY, prompt])
        old_n = len(mem.frames)
        if photo is not None:                       # lend the photo to memory just long enough to draw the plan
            # A photo is seldom level. Its road says how far up the camera pointed; stored as level, the street would run downhill.
            tilt, roll, flat = camera_tilt(im.lifter(photo, im.fov_x)["depth"], K)
            tilt = tilt if flat > 0.4 and abs(tilt) < 15 else 0.0
            shot = look_pose(pos, heading, tilt)
            mem.add(photo, torch.full((H, W), 10.0, device="cuda"), shot, im.K, sky=False)
        tall = 120.0 if up else 90.0
        look = lambda q: seen_from(mem, pos, heading, int(8 * tall), 2880, tall, state, allow_sky, q)
        img, known, _ = look(self.plan_sharp)
        fine = look(0.45)[1] if photo is None else known
        if photo is not None:
            mem.frames.pop(); mem._probe = mem._probe[:len(mem.frames)]
        hole = float((~fine).float().mean())
        if hole < 0.02:
            band = fill_holes(img, known)
        elif photo is not None:
            # The first plan decides the whole street, so it gets three tries. The one that continues the photo best is used.
            band = min((paint_round(im.painter, img, _erode(known, 2), PLAIN + scene, seed + k) for k in range(3)), key=lambda b: _seam(b, known))
        else:
            # A stretched texture reads as motion blur. Blurred evenly it reads as low resolution, which the painter can undo.
            soft = _blur(fill_holes(img, known), 5)
            band = paint_round(im.painter, img, _erode(fine, 2), REDRAW + scene, seed, blank=torch.where(known[..., None], soft, 0.5))
            band = borrow_colour((band * 255).byte(), soft, known & ~fine).float() / 255
        if hole >= 0.02:                            # whoever is painted into memory stands there for ever, so nobody is
            band = paint_round(im.painter, img, _erode(fine, 2), EMPTY, seed, blank=band)
        plan = Plan(band, heading, pos, tall)
        t1 = time.time()
        pics, cams, needs, mems, skies, wide = [], [], [], [], [], []
        half = np.tan(np.radians(self.step / 2)) * float(K[0, 0])
        if photo is not None:
            pics.append(photo); cams.append(mem._t(shot)); needs.append(torch.ones(H, W, dtype=torch.bool, device="cuda")); mems.append(torch.full((H, W), torch.nan, device="cuda")); skies.append(None); wide.append(W)
        n = int(round(360 / self.step))
        ring = lambda n: [heading + s * 360 / n * k for k in range(n // 2 + 1) for s in ((1,) if k in (0, n // 2) else (1, -1))]
        views = [(y, 0.0) for y in (yaws if yaws is not None else ring(n))] + [(y, float(p)) for p, m in up for y in ring(m)]
        for y, pitch in views:
            c = mem._t(look_pose(pos, y, pitch))
            r = mem.render(c, K, H, W, state, allow_sky=allow_sky, zones=zones)
            seen = r["known"] & (r["sharp"] > 0.6)
            seen = _dilate(_erode(seen, 3), 3) & seen                   # no slivers
            crack = _erode(_dilate(seen, 3), 3) & ~seen                 # hairlines are filled, not repainted
            can, can_ok = self._canvas(pics, cams, c)
            need = ~(seen | crack)
            guide = plan.guide(c, K, H, W)
            memory = fill_holes(r["rgb"], r["known"], r["depth"])
            shown = torch.where((seen | crack)[..., None], memory, torch.where(can_ok[..., None], can, guide))
            if float((need & ~can_ok).float().mean()) < self.enough and float(need.float().mean()) < self.enough:
                continue
            fresh = need & ~can_ok
            if float(fresh.float().mean()) > 0.005:
                u8 = (shown * 255 + 0.5).clamp(0, 255).byte()
                new = im.painter.paint(u8, _erode(~fresh, 2), prompt, seed=seed + len(pics), start=0.95)
                new = borrow_colour(new, shown, fresh)
            else:
                new = (shown * 255 + 0.5).clamp(0, 255).byte()
            pics.append(new); cams.append(c); needs.append(need)
            mems.append(torch.where(r["known"] & (r["sharp"] > 0.1), r["depth"], torch.nan)); skies.append(r); wide.append(half if pitch == 0 else W)
        t2 = time.time()
        if not pics:
            return {"new": 0, "plan_s": t1 - t0, "seconds": time.time() - t0, "hole": hole}
        z = torch.stack([im.lifter(p, im.fov_x)["depth"] for p in pics])
        z, info = solve_depths(z, torch.stack(cams), K, im.eye, torch.stack(mems) if old_n else None)
        xs = (torch.arange(W, device="cuda") - W / 2).abs().expand(H, W)
        ghosts, base = [], list(mem.frames)
        for i, (p, c, need, r) in enumerate(zip(pics, cams, needs, skies)):
            depth, ghost = fit_to_memory(mem, z[i], r, need, c, K, zones, base)
            cell = xs < wide[i] + FEATHER
            own = (_dilate(need, FEATHER) & cell & ~_dilate(ghost, 1)) | (~torch.isfinite(depth) & _dilate(need, 200))
            ghosts.append(float(ghost.float().mean()))
            mem.add(p, depth, c, im.K, own, scene, state, zone)
        return {"new": len(pics), "plan_s": t1 - t0, "paint_s": t2 - t1, "seconds": time.time() - t0, "hole": hole, "ghost": float(np.mean(ghosts)), "plan": plan, "tilt": tilt, **info}
