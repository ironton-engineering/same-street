"""One sky for the whole place, kept by direction and written once.

A picture's sky has holes shaped like whatever stood in front of it. Recalled picture by picture, those
outlines stay in the air after the palm that made them has moved aside. Here all pictures write into a
single dome: what is written first stays, a later picture is shifted to meet it without a step, and gaps
narrower than `CLOSE` degrees are closed at once, so nothing can be painted into them in another tone.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

PX, LOW, CLOSE, COARSE = 16, -10, 10, 8       # pixels per degree, lowest latitude, widest gap closed, working scale


class Sky:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.h, self.w = (90 - LOW) * PX, 360 * PX
        self.rgb = torch.zeros(self.h, self.w, 3, dtype=torch.uint8, device=device)
        self.have = torch.zeros(self.h, self.w, dtype=torch.uint8, device=device)     # 255 = settled
        self.height, self._tex, self._ramp = None, None, None

    def _dirs(self) -> torch.Tensor:
        yaw = torch.deg2rad((torch.arange(self.w, device=self.device) + 0.5) / PX)
        lat = torch.deg2rad(90 - (torch.arange(self.h, device=self.device) + 0.5) / PX)
        c = torch.cos(lat)[:, None]
        return torch.stack([c * torch.cos(yaw), c * torch.sin(yaw), torch.sin(lat)[:, None].expand(self.h, self.w)], -1).float()

    @staticmethod
    def _spread(val: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Smoothly extend val (H W C) from where m is true, all the way round. Returned at full size."""
        from .memory import _push_pull
        H, W = m.shape
        k = m[None, None].float()
        a = F.avg_pool2d(k, COARSE)
        v = F.avg_pool2d(val.permute(2, 0, 1)[None] * k, COARSE) / a.clamp(min=1e-6)
        n = a.shape[-1]
        turn = lambda x: torch.cat([x[..., -n // 2:], x, x[..., :n // 2]], -1)
        out = _push_pull(turn(v)[0].permute(1, 2, 0), (turn(a) > 0.5).float(), 12)[:, n // 2: n // 2 + n]
        out = F.pad(out.permute(2, 0, 1)[None], (1, 1, 0, 0), mode="circular")
        out = F.interpolate(out, scale_factor=COARSE, mode="bilinear", align_corners=False)[..., COARSE:-COARSE]
        return out[0].permute(1, 2, 0)[:H, :W]

    @torch.no_grad()
    def write(self, rgb: torch.Tensor, depth: torch.Tensor, c2w: torch.Tensor, K: torch.Tensor, own: torch.Tensor | None = None) -> None:
        """rgb u8 H W 3; everything at infinite depth is sky."""
        inf = torch.isinf(depth) if own is None else torch.isinf(depth) & own
        if float(inf.float().mean()) < 1e-4:
            return
        h, w = depth.shape
        inner = -F.max_pool2d(-inf[None, None].float(), 23, 1, 11)            # stay off the fringe of leaves and roofs,
        inner = F.max_pool2d(inner, 13, 1, 6)                                 # and skip the crumbs of sky between leaves
        # leaf tips and wires left in the sky are small dark specks: closing the brightness finds them
        lum = rgb.float().mean(-1)[None, None] / 255
        shut = -F.max_pool2d(-F.max_pool2d(lum, 31, 1, 15), 31, 1, 15)
        inner = inner * (1 - F.max_pool2d((shut - lum > 0.06).float(), 9, 1, 4))
        if self._tex is not None:                   # first picture since the dome was last settled
            self._ramp = self._fade(self.have > 127)
            self._base, self._tex = self.rgb.float() / 255, None
        ys, xs = torch.arange(h, device=self.device).float()[:, None], torch.arange(w, device=self.device).float()[None]
        edge = torch.minimum(torch.minimum(xs, w - 1 - xs).expand(h, w), torch.minimum(ys, h - 1 - ys).expand(h, w))
        c = self._dirs() @ c2w[:3, :3]
        z = c[..., 2]
        g = torch.stack([(c[..., 0] / z.clamp(min=1e-3) * K[0, 0] + K[0, 2]) / w, (c[..., 1] / z.clamp(min=1e-3) * K[1, 1] + K[1, 2]) / h], -1) * 2 - 1
        ins = (z > 1e-2) & (g.abs().amax(-1) < 1)
        s = F.grid_sample(torch.cat([rgb.permute(2, 0, 1)[None].float() / 255, inner, (edge / 96).clamp(0, 1)[None, None]], 1),
                          g[None], mode="bilinear", align_corners=False)[0]
        new, a = s[:3].permute(1, 2, 0), torch.where(ins & (s[3] > 0.99), s[4], 0.0)
        old, W = self.rgb.float() / 255, self.have.float() / 255
        both = (a > 0.2) & (W > 0.5)
        if int(both.sum()) > 400:
            new = new + self._spread(old - new, both)
        if self._ramp is not None:                  # next to what is settled, ease from its smooth continuation into the new
            new = torch.lerp(new, self._base, self._ramp)
        a = torch.minimum(a, 1 - W)
        self.rgb = ((old * W[..., None] + new * a[..., None]) / (W + a).clamp(min=1e-6)[..., None] * 255 + 0.5).clamp(0, 255).byte()
        self.have = ((W + a) * 255 + 0.5).clamp(0, 255).byte()
        cam = float(c2w[2, 3])
        self.height = cam if self.height is None else max(self.height, cam)

    def _fade(self, m: torch.Tensor, deg: float = 8) -> torch.Tensor:
        """1 where m, easing to 0 `deg` degrees away from it. H W 1."""
        k = int(deg * PX / COARSE / 2)
        x = F.max_pool2d(F.avg_pool2d(m[None, None].float(), COARSE), 2 * k + 1, 1, k)
        for _ in range(2):
            x = F.pad(F.pad(x, (k // 2 + 1,) * 2 + (0, 0), mode="circular"), (0, 0) + (k // 2 + 1,) * 2, mode="replicate")
            x = F.avg_pool2d(x, 2 * (k // 2 + 1) + 1, 1)
        x = F.interpolate(x, scale_factor=COARSE, mode="bilinear", align_corners=False)[0, 0]
        x = ((x - 0.02) / 0.5).clamp(0, 1)
        return torch.where(m, 1.0, x * x * (3 - 2 * x))[..., None]

    @torch.no_grad()
    def settle(self) -> None:
        """Close narrow gaps for good, and guess the rest of the dome from what is there."""
        W = self.have.float() / 255
        m = F.pad((F.avg_pool2d(W[None, None], COARSE) > 0.5).float(), (64, 64, 0, 0), mode="circular")
        r = CLOSE * PX // COARSE // 2
        grown = F.max_pool2d(m, 2 * r + 1, 1, r)
        closed = -F.max_pool2d(-grown, 2 * r + 1, 1, r)[..., 64:-64]
        closed = F.interpolate(closed, scale_factor=COARSE)[0, 0] > 0.5
        fill = self._spread(self.rgb.float() / 255, W > 0.5)
        out = self.rgb.float() / 255 * W[..., None] + fill * (1 - W[..., None])
        self.rgb = (out * 255 + 0.5).clamp(0, 255).byte()
        self.have = torch.where(closed, 255, self.have).byte()
        self._build()

    def _build(self) -> None:
        t = torch.cat([self.rgb.float() / 255, (self.have > 127).float()[..., None]], -1).permute(2, 0, 1)[None]
        self._tex = F.pad(t, (8, 8, 0, 0), mode="circular")

    @torch.no_grad()
    def look(self, dirs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World directions H W 3 -> colour f32, and whether this part of the sky is settled."""
        if self._tex is None:
            self.settle()
        yaw = torch.atan2(dirs[..., 1], dirs[..., 0]) % (2 * np.pi)
        lat = torch.atan2(dirs[..., 2], dirs[..., :2].norm(dim=-1))
        u, v = torch.rad2deg(yaw) * PX, (90 - torch.rad2deg(lat)) * PX
        g = torch.stack([(u + 8) / (self.w + 16), v / self.h], -1)[None] * 2 - 1
        s = F.grid_sample(self._tex, g, mode="bilinear", padding_mode="border", align_corners=False)[0]
        return s[:3].permute(1, 2, 0), (s[3] > 0.5) & (v < self.h)

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.rgb, self.have, self._tex) if t is not None)
