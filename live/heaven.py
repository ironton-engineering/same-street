"""Clouds where the painters saw none. The shared sky (neural/sky.py) is put together from what each picture sees between houses and palms; where all
of them had something in the way it is a smooth smear, and through a door that smear is all one sees. Those parts take on another part of the same
sky, turned round the zenith, so height, light and colour stay right. Nothing is typed in; what was sharp is left alone.

mend(sky) -> share of the sky that was mended. Once, before play."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SCALE, SOFT = 16, 4.0           # works on one square per degree; degrees over which the old sky passes into the new


def _wrap(x, k):
    """Box filter over 2k+1 degrees, round the full circle."""
    x = F.pad(F.pad(x, (k, k, 0, 0), mode="circular"), (0, 0, k, k), mode="replicate")
    return F.avg_pool2d(x, 2 * k + 1, 1)


@torch.no_grad()
def mend(sky, grain: float = 0.17 / 255, passes: int = 3) -> float:
    if sky.height is None:
        return 0.0
    lum = sky.rgb.permute(2, 0, 1)[None].float().mean(1, keepdim=True) / 255
    near = F.pad(F.pad(lum, (4, 4, 0, 0), mode="circular"), (0, 0, 4, 4), mode="replicate")
    fine = F.avg_pool2d((lum - F.avg_pool2d(near, 9, 1)).abs(), SCALE)                          # 1 x 100 x 360, first row is the zenith
    seen = F.avg_pool2d((sky.have[None, None] > 127).float(), SCALE)
    low = F.avg_pool2d(lum, SCALE)
    cloud = _wrap((low - _wrap(low, 9)).abs(), 4)                                              # a painted sky has grain, a smear has none; and clouds stand against blue
    good = _wrap(((fine > grain) & (seen > 0.5)).float(), 5) * (0.5 + (cloud * 12).clamp(max=1.0))
    c = F.avg_pool2d(sky.rgb.permute(2, 0, 1)[None].float() / 255, SCALE)
    light, tint = c.mean(1, keepdim=True), c[:, 2:] - c[:, :1]                                 # everything in a sky lies between its blue and its white;
    blue, white = tint >= tint[seen > 0.5].quantile(0.85), light >= light[seen > 0.5].quantile(0.97)
    (l0, t0), (l1, t1) = ((float(light[q].median()), float(tint[q].median())) for q in (blue, white))
    dirt = ((tint < t0 + (light - l0) * (t1 - t0) / max(l1 - l0, 1e-3) - 0.07) & (light < l1 - 0.1)).float()     # greyer than that is the rest of a house or a crown
    clean = 1 - F.max_pool2d(F.pad(F.pad(dirt, (4, 4, 0, 0), mode="circular"), (0, 0, 4, 4)), 9, 1)
    good = good * clean
    rows = torch.arange(good.shape[2], device=lum.device)
    use = ((rows > 30) & (rows < 96)).float()[None, None, :, None]                             # nobody looks for clouds near the zenith or below the roofs
    use = F.avg_pool2d(F.pad(use, (0, 0, 5, 5)), (11, 1), 1)
    done, turns = 0.0, list(range(40, 321, 5))
    for _ in range(passes):
        want = lambda t: ((torch.roll(good, t, 3) - good - 0.15).clamp(min=0) * (good < 0.55) + (1 - clean) * (torch.roll(clean, t, 3) - 0.5)) * use
        by = max(turns, key=lambda t: float(want(t).sum()))
        m = (_wrap(_wrap((want(by) > 0).float() * torch.roll(clean, by, 3), int(SOFT)), int(SOFT)) * 1.6 - 0.3).clamp(0, 1) * use
        if float(m.mean()) < 0.005:
            break
        big = F.interpolate(m, scale_factor=SCALE, mode="bilinear", align_corners=False)[0, 0, ..., None]
        sky.rgb = torch.lerp(sky.rgb.float(), torch.roll(sky.rgb, by * SCALE, 1).float(), big).round().clamp(0, 255).byte()
        sky.have = torch.where(big[..., 0] > 0.5, torch.maximum(sky.have, torch.roll(sky.have, by * SCALE, 1)), sky.have)
        good, clean, done = torch.lerp(good, torch.roll(good, by, 3), m), torch.lerp(clean, torch.roll(clean, by, 3), m), done + float(m.mean())
    sky._tex = None
    return done
