"""Building fronts on flat upright planes. The distances of a painting are guessed from the painting alone, and a front that is flat in reality comes out
bent: right from the painted place, but from a few metres beside it the bend shows. For every place, upright planes are fitted to all its distances
(1 / distance along a ray is linear in the ray for a plane, so this is a fit of two numbers), and what lies near such a plane is moved onto it.
Nothing changes as seen from the painted place itself: every point moves only along its own line of sight."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from neural.memory import pixel_rays

NEAR_IT, MOST, LEAST = 0.10, 12, 0.03       # how far off a plane (share of the distance) still counts, planes per place, smallest share of the upright points


def seen(d):
    """-> 1 / distance h w, ray in the world h w 3 (its length is per metre of depth), height above the floor, upright 0/1"""
    z, c = torch.as_tensor(d["depth"]).float(), torch.as_tensor(d["c2w"]).float(); h, w = z.shape
    ray = pixel_rays(torch.as_tensor(d["K"]).float(), h, w) @ c[:3, :3].T; ok = torch.isfinite(z) & (z > .05); inv = torch.where(ok, 1 / z.clamp(min=.05), 0.0)
    pts = ray * torch.where(ok, z, 0.0)[..., None]; s = 6
    a = F.pad((pts[:, 2 * s:] - pts[:, :-2 * s]).permute(2, 0, 1)[None], (s, s, 0, 0), mode="replicate")[0].permute(1, 2, 0); b = F.pad((pts[2 * s:] - pts[:-2 * s]).permute(2, 0, 1)[None], (0, 0, s, s), mode="replicate")[0].permute(1, 2, 0)
    n = torch.cross(a, b, dim=-1); up = n[..., 2].abs() / n.norm(dim=-1).clamp(min=1e-9)
    return inv, ray, pts[..., 2] + 1.65, ok & (up < .45), ok


def planes(pics, seed=0):
    """pics: what `seen` gave for all pictures of one place -> planes (k 2): 1 / distance = a * ray_x + b * ray_y"""
    I, R = [], []
    for inv, ray, high, up, ok in pics:
        m = (up & (high > .3) & (high < 14) & (inv > 1 / 25))[4::8, 4::8]; I.append(inv[4::8, 4::8][m]); R.append(ray[4::8, 4::8][m][:, :2])
    I, R = torch.cat(I), torch.cat(R); g = torch.Generator().manual_seed(seed); out, total = [], len(I)
    if total < 500: return torch.zeros(0, 2)
    pick = torch.randperm(total, generator=g)[:24000]; I, R = I[pick], R[pick]; total = len(I); az = torch.atan2(R[:, 1], R[:, 0]); left = torch.ones(total, dtype=torch.bool)
    off = lambda P: ((R @ P.T) / I[:, None]).sub(1).abs()
    while len(out) < MOST:
        ids = torch.nonzero(left)[:, 0]
        if len(ids) < LEAST * total: break
        i = ids[torch.randint(len(ids), (1500,), generator=g)]; j = ids[torch.randint(len(ids), (1500,), generator=g)]
        apart = torch.remainder(az[i] - az[j] + np.pi, 2 * np.pi) - np.pi; keep = (apart.abs() > .12) & (apart.abs() < 1.6); i, j = i[keep], j[keep]
        A = torch.stack([R[i], R[j]], 1); det = torch.linalg.det(A); fine = det.abs() > 1e-3; P = torch.linalg.solve(A[fine], torch.stack([I[i], I[j]], 1)[fine][..., None])[..., 0]
        score = torch.cat([((off(q) < NEAR_IT * .6) & left[:, None]).float().sum(0) for q in P.split(200)]); p = P[score.argmax()]
        for _ in range(5):
            m = left & (off(p[None])[:, 0] < NEAR_IT * .8)
            if int(m.sum()) < 50: break
            W = 1 / I[m]; p = torch.linalg.lstsq(R[m] * W[:, None], (I[m] * W)[:, None]).solution[:, 0]
        m = left & (off(p[None])[:, 0] < NEAR_IT)
        if int(m.sum()) < LEAST * total: break
        out.append((p, float(m.sum()) / total)); left &= ~m
    return torch.stack([p for p, _ in out]) if out else torch.zeros(0, 2)


def onto(pic, P):
    """The distances of one picture with its fronts on the planes."""
    inv, ray, high, up, ok = pic
    if len(P) == 0: return torch.where(ok, 1 / inv.clamp(min=1e-6), torch.inf)
    want = ray[..., :2] @ P.T; off = (want / inv.clamp(min=1e-6)[..., None] - 1).abs() + (want <= 0) * 9
    best, k = off.min(-1); to = want.gather(-1, k[..., None])[..., 0]
    near = (ok & (best < NEAR_IT * 1.5) & (high > .12) & (inv > 1 / 40))[None, None].float()
    soft = lambda t, r: F.avg_pool2d(F.pad(t, (r,) * 4, mode="replicate"), 2 * r + 1, 1)
    much = soft(near * up[None, None], 12)                                  # mostly upright round here: a front, not a bush beside one
    w = near * ((much - .35) / .3).clamp(0, 1); w = soft(w, 4)[0, 0] * near[0, 0]
    return torch.where(ok, 1 / ((1 - w) * inv + w * to).clamp(min=1e-6), torch.inf), w


def straighten(got):
    """got: [(meta, arrays of the file)] -> {id(arrays): new distances}"""
    places, out = {}, {}
    for m, d in got: places.setdefault(m["spot"], []).append(d)
    for s, ds in sorted(places.items()):
        pics = [seen(d) for d in ds]; P = planes(pics); share = []
        for d, pic in zip(ds, pics):
            z, w = onto(pic, P) if len(P) else (torch.as_tensor(d["depth"]).float(), torch.zeros(1)); z = torch.where(pic[4], z, torch.as_tensor(d["depth"]).float()); out[id(d)] = z.numpy(); share.append(float(w.mean()))
        dist = 1 / P.norm(dim=-1); face = torch.rad2deg(torch.atan2(P[:, 1], P[:, 0]))
        print(f"place {s}: {len(P)} planes, {100 * np.mean(share):.0f}% of the pictures on them: " + ", ".join(f"{a:.1f} m at {b:.0f}" for a, b in zip(dist.tolist(), face.tolist())), flush=True)
    return out
