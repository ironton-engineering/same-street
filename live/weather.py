"""Clouds that drift and leaves that sway, in the picture the video model starts from.

What is remembered stands still: a recalled street has the same clouds and the same fronds every time. Before a guide is
given to the model, its sky is taken from the shared dome a little further along the wind, and whatever is green, ragged and
above head height is pushed about by the same wind. Nothing here is stored, so nothing adds up: at any time the leaves are
at most a hand's width from where they were painted.

Air(sky)(rgb, depth, c2w, K, t) -> rgb
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from neural.memory import pixel_rays

HIGH = 900.0        # metres up to the clouds
LASTS = 90.0        # seconds a cloud drifts before it has melted into the next one: the sky can run for hours without wandering off
SMALL = 4           # leaves are found on a picture this many times smaller


def _soft(x: torch.Tensor, r: int) -> torch.Tensor:
    """n h w, smoothed over 2r+1 pixels, twice."""
    for _ in range(2):
        x = F.avg_pool2d(F.pad(x[None], (r, r, r, r), mode="replicate"), 2 * r + 1, 1)[0]
    return x


class Air:
    def __init__(self, sky, blows: float = 40.0, clouds: float = 6.0, leaves: float = 1.0):
        """blows: compass degrees the wind blows towards. clouds: m/s. leaves: 1 = a sea breeze, 0 = still."""
        a = np.radians(blows)
        self.sky, self.to, self.clouds, self.leaves = sky, (float(np.cos(a)), float(np.sin(a))), clouds, leaves
        self.rays = {}

    def _rays(self, K, h, w):
        k = (h, w, round(float(K[0, 0]), 2))
        if k not in self.rays:
            self.rays[k] = pixel_rays(K, h, w)
        return self.rays[k]

    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor, depth: torch.Tensor, c2w, K, t: float) -> torch.Tensor:
        c = torch.as_tensor(np.asarray(c2w.cpu() if torch.is_tensor(c2w) else c2w), dtype=torch.float32, device=rgb.device)
        rays = self._rays(K, *depth.shape)
        if self.leaves:
            rgb = self._sway(rgb, depth, c, K, rays, t)
        if self.clouds and self.sky.height is not None:
            rgb = self._drift(rgb, depth, c, rays, t)
        return rgb

    # ------------------------------------------------------------ clouds
    def _drift(self, rgb, depth, c, rays, t):
        far = torch.isinf(depth)
        if float(far.float().mean()) < 1e-3:
            return rgb
        d = F.normalize(rays @ c[:3, :3].T, dim=-1)
        up = d[..., 2].clamp(min=0.02)
        plane = d[..., :2] / up[..., None] * HIGH                           # where this ray meets the clouds
        out = weight = 0.0
        for phase in (0.0, 0.5):                                            # two skies half a life apart, each fading out before it starts again
            s = (t / LASTS + phase) % 1.0
            way = (s - 0.5) * LASTS * self.clouds
            p = torch.stack([plane[..., 0] - self.to[0] * way, plane[..., 1] - self.to[1] * way, torch.full_like(up, HIGH)], -1)
            col, _ = self.sky.look(p)
            k = float(np.sin(np.pi * s) ** 2)
            out, weight = out + col * k, weight + k
        out = out / weight
        # low in the sky the dome is haze and treetops: ease into what is remembered there
        # A treetop taken for sky stays: it is green, and no sky is.
        leaf = F.interpolate(F.max_pool2d((F.avg_pool2d(rgb.permute(2, 0, 1)[None], 2)[:, 1:2] > F.avg_pool2d(rgb.permute(2, 0, 1)[None], 2)[:, 2:3] + 0.015).float(), 5, 1, 2), scale_factor=2)[0, 0]
        far = far & (leaf < 0.5)
        m = _soft(far.float()[None], 1)[0] * far * ((d[..., 2] - 0.03) / 0.09).clamp(0, 1)
        return torch.lerp(rgb, out, m[..., None])

    # ------------------------------------------------------------ leaves
    def _leafy(self, small, z, high):
        """0..1: green, ragged, above head height. small: 3 h w."""
        r, g, b = small
        lum = small.mean(0, keepdim=True)
        rough = (_soft((lum - _soft(lum, 2)) ** 2, 2)[0]).clamp(min=0).sqrt()
        green = torch.minimum((g - r) + 0.02, g - b) / (lum[0] + 0.05)      # beige balconies lose on red, blue shop signs on blue
        return ((green - 0.01) / 0.05).clamp(0, 1) * ((rough - 0.02) / 0.03).clamp(0, 1) * torch.isfinite(z) * ((high - 2.2) / 0.8).clamp(0, 1)

    @torch.no_grad()
    def swaying(self, rgb, depth, c2w, K):
        """What `_sway` moves: 0..1 on a picture SMALL times smaller, None if there is nothing green about."""
        c = torch.as_tensor(np.asarray(c2w.cpu() if torch.is_tensor(c2w) else c2w), dtype=torch.float32, device=rgb.device)
        z = depth[SMALL // 2::SMALL, SMALL // 2::SMALL]
        z = torch.where(torch.isfinite(z) & (z < 80), z, torch.inf)
        ray = self._rays(K, *depth.shape)[SMALL // 2::SMALL, SMALL // 2::SMALL]
        high = (c[:3, 3] + (ray * torch.where(torch.isfinite(z), z, 0.0)[..., None]) @ c[:3, :3].T)[..., 2] - (c[2, 3] - 1.65)
        m = self._leafy(F.avg_pool2d(rgb.permute(2, 0, 1)[None], SMALL)[0], z, high)
        return (_soft(m[None], 2)[0] * 2.5).clamp(0, 1) if float((m > 0.5).float().mean()) >= 1e-3 else None

    def _sway(self, rgb, depth, c, K, rays, t):
        h, w = depth.shape
        small = F.avg_pool2d(rgb.permute(2, 0, 1)[None], SMALL)[0]
        z = depth[SMALL // 2::SMALL, SMALL // 2::SMALL]
        z = torch.where(torch.isfinite(z) & (z < 80), z, torch.inf)
        ray = rays[SMALL // 2::SMALL, SMALL // 2::SMALL]
        pts = c[:3, 3] + (ray * torch.where(torch.isfinite(z), z, 0.0)[..., None]) @ c[:3, :3].T
        high = pts[..., 2] - (c[2, 3] - 1.65)
        m = self._leafy(small, z, high)
        if float((m > 0.5).float().mean()) < 1e-3:
            return rgb
        # Metres along the wind: a slow lean, a sway that runs through the crowns like a wave, a flutter of single fronds.
        x, y = pts[..., 0], pts[..., 1]
        run, across = x * self.to[0] + y * self.to[1], y * self.to[0] - x * self.to[1]
        gust = 0.65 + 0.35 * torch.sin(0.31 * t - 0.12 * run) * float(np.sin(0.117 * t + 1.0))
        stiff = ((high - 2.0) / 5.0).clamp(0, 1.4)
        lean = stiff * gust * (0.035 + 0.055 * torch.sin(2.3 * t - 0.45 * run + 0.2 * across))
        shake = gust * 0.02 * torch.sin(7.9 * t - 1.9 * run + 2.3 * across + 1.3 * high)
        along, lift = self.leaves * (lean + shake), self.leaves * gust * 0.022 * torch.sin(5.1 * t - 1.1 * run + 1.7 * across)
        move = torch.stack([along * self.to[0], along * self.to[1], lift], -1) @ c[:3, :3]
        zz = torch.where(torch.isfinite(z), z, 1e6).clamp(min=1.0)
        px = torch.stack([(move[..., 0] - ray[..., 0] * move[..., 2]) * K[0, 0] / zz, (move[..., 1] - ray[..., 1] * move[..., 2]) * K[1, 1] / zz])
        # the air between the fronds goes with them, walls further off do not
        body = _soft(m[None], 2)
        px = _soft(px * m, 2) / body.clamp(min=1e-3) * (body * 2.5).clamp(0, 1)
        px = F.interpolate(px[None], size=(h, w), mode="bilinear", align_corners=False)[0].clamp(-24, 24)
        v, u = torch.meshgrid(torch.arange(h, device=rgb.device) + 0.5, torch.arange(w, device=rgb.device) + 0.5, indexing="ij")
        g = torch.stack([(u - px[0]) / w, (v - px[1]) / h], -1) * 2 - 1
        return F.grid_sample(rgb.permute(2, 0, 1)[None], g[None], mode="bicubic", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
