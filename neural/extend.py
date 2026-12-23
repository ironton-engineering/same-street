"""Guess the layout just outside what has been seen, by carrying on the surfaces that reach the edge.

A wall or road that runs out of the known area almost always carries on. This draws that guess in the
right perspective and blurs it, so the painter gets "the shopfronts continue, receding that way" and
still has to invent the detail. It is a hint for one picture and is never stored.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .memory import fill_holes, pixel_rays

S = 4       # work at quarter size


def _wall(pts, nrm, ok, cam):
    """Strongest vertical plane among the marked points: (unit normal xy, offset, inliers) or None."""
    n = nrm[ok][:, :2]
    p = pts[ok]
    if p.shape[0] < 400:
        return None
    n = F.normalize(n, dim=-1)
    n = n * torch.sign((n * (cam[:2] - p[:, :2])).sum(-1, keepdim=True))       # face the camera
    ang = torch.atan2(n[:, 1], n[:, 0])
    pick = torch.randint(0, p.shape[0], (256,), device=p.device)
    cn = torch.stack([torch.cos(ang[pick]), torch.sin(ang[pick])], -1)
    off = (p[pick, :2] * cn).sum(-1)
    dist = (p[None, :, :2] * cn[:, None]).sum(-1) - off[:, None]
    good = (dist.abs() < 0.25) & ((n[None] * cn[:, None]).sum(-1) > 0.94)
    best = int(good.sum(1).argmax())
    inl = good[best]
    if int(inl.sum()) < 300:
        return None
    m = F.normalize(n[inl].mean(0), dim=0)
    return m, float((p[inl][:, :2] * m).sum(-1).median()), inl


@torch.no_grad()
def extend(r: dict, c2w: torch.Tensor, K: torch.Tensor, floor_z: float, blur: int = 9) -> torch.Tensor:
    """r = Memory.render(...). Returns f32 HxWx3: known pixels untouched, the rest a blurred guess."""
    H, W = r["known"].shape
    known, depth = r["known"][S // 2::S, S // 2::S], r["depth"][S // 2::S, S // 2::S]
    rgb = r["rgb"]
    h, w = known.shape
    base = fill_holes(rgb, r["known"], r["depth"])
    rays = pixel_rays(K, H, W)[S // 2::S, S // 2::S] @ c2w[:3, :3].T
    cam = c2w[:3, 3]
    fin = known & torch.isfinite(depth)
    pts = cam + torch.where(fin, depth, 0.0)[..., None] * rays
    dx, dy = F.pad((pts[:, 2:] - pts[:, :-2]).permute(2, 0, 1), (1, 1)).permute(1, 2, 0), F.pad((pts[2:] - pts[:-2]).permute(2, 0, 1), (0, 0, 1, 1)).permute(1, 2, 0)
    nrm = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    solid = F.max_pool2d(-F.max_pool2d(-(~known)[None, None].float(), 5, 1, 2), 5, 1, 2)[0, 0] > 0      # ignore cracks
    out = base.clone()
    w2c = torch.linalg.inv(c2w)
    cols = torch.arange(w, device=known.device).expand(h, w)
    for side in (0, 1):
        area = solid & ((cols < w // 2) if side == 0 else (cols >= w // 2))
        if float(area.float().mean()) < 0.01:
            continue
        near = F.max_pool2d(area[None, None].float(), 81, 1, 40)[0, 0] > 0
        ok = fin & near & (nrm[..., 2].abs() < 0.25) & (pts[..., 2] > floor_z + 0.3)
        wall = _wall(pts, nrm, ok, cam)
        t = torch.where(rays[..., 2] < -1e-4, (floor_z - cam[2]) / rays[..., 2], torch.inf)
        kind = torch.where(torch.isfinite(t), 1, 0)          # 0 sky, 1 floor, 2 wall
        if wall is not None:
            m, off, inl = wall
            tan = torch.stack([-m[1], m[0]])
            wp = pts[ok][inl]
            den = rays[..., :2] @ m
            tw = torch.where(den.abs() > 1e-3, (off - cam[:2] @ m) / den, torch.inf)
            tw = torch.where(tw > 0.2, tw, torch.inf)
            z_at = cam[2] + tw * rays[..., 2]
            top = float(torch.quantile(wp[:, 2], 0.98))
            seen_top = bool(((r["depth"][0::S, 0::S][:4] == torch.inf) & near[:4]).any())
            hit = (tw < t) & (z_at > floor_z) & ((z_at < top) if seen_top else torch.isfinite(z_at))
            t, kind = torch.where(hit, tw, t), torch.where(hit, 2, kind)
        else:
            f = c2w[:2, 0]
            tan = F.normalize(f, dim=0)
        t = t.clamp(max=300.0)
        P = cam + t[..., None] * rays
        s = P[..., :2] @ tan
        ref = pts[fin & near][:, :2] @ tan
        if ref.numel() < 100:
            continue
        lo, hi = torch.quantile(ref[:: max(1, ref.numel() // 50000)], torch.tensor([0.02, 0.98], device=ref.device))
        far = float((s[area & (kind > 0)]).median()) if bool((area & (kind > 0)).any()) else float(hi)
        span = 1.0 if far > float(lo + hi) / 2 else -1.0
        # Slide back along the street until the same height / same distance from the wall has been seen.
        tex = torch.cat([base, r["known"][..., None].float()], -1).permute(2, 0, 1)[None]
        col, got = torch.zeros(h, w, 3, device=rgb.device), torch.zeros(h, w, dtype=torch.bool, device=rgb.device)
        for back in (1.0, 1.5, 2.2, 3.2, 4.5, 6.0, 8.0, 11.0, 15.0, 20.0):
            P2 = P.clone()
            P2[..., :2] = P[..., :2] - span * back * tan
            c = P2 @ w2c[:3, :3].T + w2c[:3, 3]
            z = c[..., 2].clamp(min=1e-3)
            uv = torch.stack([(c[..., 0] / z * K[0, 0] + K[0, 2]) / W, (c[..., 1] / z * K[1, 1] + K[1, 2]) / H], -1)
            smp = F.grid_sample(tex, uv[None] * 2 - 1, align_corners=False, padding_mode="zeros")[0].permute(1, 2, 0)
            dz = F.grid_sample(torch.where(torch.isfinite(r["depth"]), r["depth"], 0.0)[None, None], uv[None] * 2 - 1, mode="nearest", align_corners=False)[0, 0]
            take = ~got & (kind > 0) & (c[..., 2] > 0.1) & (smp[..., 3] > 0.9) & ((dz / z - 1).abs() < 0.15)
            col, got = torch.where(take[..., None], smp[..., :3], col), got | take
        sky = known & ~torch.isfinite(depth)
        small = rgb[S // 2::S, S // 2::S]
        sky_col = small[sky].mean(0) if bool(sky.any()) else torch.full((3,), 0.8, device=rgb.device)
        col = torch.where((area & (kind == 0))[..., None], sky_col, col)
        col = torch.where((known & ~area)[..., None], small, col)
        col = fill_holes(col, got | (area & (kind == 0)) | (known & ~area))
        k = 2 * (blur // 2) + 1
        soft = F.avg_pool2d(F.pad(col.permute(2, 0, 1)[None], (k // 2,) * 4, mode="replicate"), k, 1)
        soft = F.interpolate(soft, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        a = F.interpolate(area[None, None].float(), size=(H, W))[0, 0] > 0.5
        out = torch.where((a & ~r["known"])[..., None], soft, out)
    return out
