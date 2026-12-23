"""The last step before the screen: what a phone camera does to a street. The video model's frames are too clean, too even and too colourful
next to real walking videos (eval/reference). Nothing here is ever stored: memory keeps the model's own frames.

Lens()(frames)   a small lens and the phone's sharpening, exposure and colour that follow the scene slowly towards real clips, grain
sway(...)        the small movement of a camera held by someone walking; none while standing still
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LUM = (0.299, 0.587, 0.114)


class Lens:
    """The numbers are the middle of 36 real clips (live/out/real_ours.jpg): darkest twentieth .10, middle .55, brightest twentieth .985, colour .20."""

    def __init__(self, soft: float = 0.30, sharpen: float = 0.45, colour: float = 0.20, grain: float = 0.007, dark: float = 0.10, light: float = 0.55, bright: float = 0.985, seed: int = 0):
        self.soft, self.sharpen, self.colour, self.grain, self.aim = soft, sharpen, colour, grain, (dark, light, bright)
        self.now, self.gen, self.seed = None, None, seed

    def _blur(self, x, k):
        r = k.shape[2] // 2
        x = F.conv2d(F.pad(x, (r,) * 4, mode="replicate"), k, groups=3)
        return F.conv2d(x, k.transpose(2, 3), groups=3)

    def _wants(self, x):
        """How to expose this picture: black point, white point, bend, colour."""
        q = x[:, ::8, ::8].flatten(1)
        l = (q * self.lum.view(3, 1)).sum(0)
        d, m, b = torch.quantile(l, l.new_tensor([0.05, 0.5, 0.95])).tolist()
        dark, light, bright = self.aim
        low, k, bend = 0.0, 1.0, 1.0
        for _ in range(4):                                              # the bend moves both ends, so they are set together
            lo, hi = dark ** (1 / bend), bright ** (1 / bend)
            k = min(1.5, max(1.0, (hi - lo) / max(b - d, 0.05)))        # stretch, never squeeze
            low = max(-0.05, min(0.18, d - lo / k))
            v = min(0.97, max(0.03, (m - low) * k))
            bend = min(1.8, max(0.80, 1 + 0.8 * (math.log(light) / math.log(v) - 1)))
        y = ((q - low) * k).clamp(1e-3, 1) ** bend
        c = float(((y.amax(0) - y.amin(0)) / y.amax(0).clamp(min=1e-2)).mean())
        return low, k, bend, min(1.7, max(0.75, self.colour / max(c, 0.02)))

    @torch.no_grad()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        """u8 n H W 3 -> the same"""
        x = f.permute(0, 3, 1, 2).float() / 255
        if self.gen is None:
            self.gen = torch.Generator(x.device).manual_seed(self.seed)
            r = torch.arange(-3, 4, device=x.device, dtype=torch.float32)
            g = lambda s: (lambda k: (k / k.sum()).view(1, 1, 7, 1).expand(3, 1, 7, 1))(torch.exp(-r ** 2 / (2 * s ** 2)))
            self.k, self.wide, self.lum = g(self.soft), g(1.1), x.new_tensor(LUM).view(1, 3, 1, 1)
        x = self._blur(x, self.k)
        e = x - self._blur(x, self.wide)                                # phones sharpen what their small lens blurs, but not the finest grain
        x = x + (self.sharpen * (e - e.clamp(-0.012, 0.012))).clamp(-0.06, 0.06)
        out = []
        for y in x:                                                     # about a second to get used to a dark room
            want = self._wants(y)
            self.now = want if self.now is None else tuple(a + 0.045 * (b - a) for a, b in zip(self.now, want))
            out.append(self.now)
        low, k, bend, colour = (x.new_tensor([o[i] for o in out]).view(-1, 1, 1, 1) for i in range(4))
        x = ((x - low) * k).clamp(min=1e-4) ** bend
        x = torch.where(x > 0.90, 0.90 + 0.12 * torch.tanh((x - 0.90) / 0.12), x)     # a short shoulder before it burns out
        l = (x * self.lum).sum(1, keepdim=True)
        x = l + (x - l) * (1 + (colour - 1) * (1 - ((l - 0.75) / 0.25).clamp(0, 1)))      # bright things stay pale
        n = torch.randn((len(x), 1, *x.shape[2:]), generator=self.gen, device=x.device) + 0.35 * torch.randn(x.shape, generator=self.gen, device=x.device)
        x = x + n * self.grain * (1.25 - l.clamp(0, 1))
        return (x * 255 + 0.5).clamp(0, 255).byte().permute(0, 2, 3, 1)


def sway(walked: float, pace: float):
    """metres walked so far, 0 standing to 1 walking -> up, sideways (metres), turn, tilt, lean (degrees). One step is about 0.7 m."""
    a = 2 * math.pi * walked / 0.72
    return (pace * 0.017 * math.sin(a), pace * 0.012 * math.sin(a / 2 + 0.4), pace * 0.22 * math.sin(a / 2 + 1.1), pace * 0.16 * math.sin(a + 0.7), pace * 0.28 * math.sin(a / 2))
