"""The last step before the screen: what a phone camera does to a street. The video model's frames are too clean, too even and too colourful
next to real walking videos (eval/reference). Nothing here is ever stored: memory keeps the model's own frames.

Lens()(frames)   softness of a small lens, exposure that follows the scene slowly and lets bright walls and sky burn out, paler colours, grain
sway(...)        the small movement of a camera held by someone walking; none while standing still
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LUM = (0.299, 0.587, 0.114)


class Lens:
    def __init__(self, soft: float = 0.40, colour: float = 0.70, grain: float = 0.007, light: float = 0.60, seed: int = 0):
        """light: where the middle brightness settles. The numbers are the middle of 36 real clips."""
        self.soft, self.colour, self.grain, self.light, self.gain, self.gen, self.seed = soft, colour, grain, light, None, None, seed

    @torch.no_grad()
    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        """u8 n H W 3 -> the same"""
        x = f.permute(0, 3, 1, 2).float() / 255
        if self.gen is None:
            self.gen = torch.Generator(x.device).manual_seed(self.seed)
            r = torch.arange(-2, 3, device=x.device, dtype=torch.float32)
            k = torch.exp(-r ** 2 / (2 * self.soft ** 2))
            self.k, self.lum = (k / k.sum()).view(1, 1, 5, 1).expand(3, 1, 5, 1), x.new_tensor(LUM).view(1, 3, 1, 1)
        x = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), self.k, groups=3)
        x = F.conv2d(x, self.k.transpose(2, 3), groups=3)
        mid = (x[:, :, ::8, ::8] * self.lum).sum(1).flatten(1).median(1).values.tolist()
        gains = []
        for m in mid:                                                   # about a second to get used to a dark room
            want = min(1.45, max(0.88, 0.45 + 0.55 * self.light / max(m, 0.05)))
            self.gain = want if self.gain is None else self.gain + 0.045 * (want - self.gain)
            gains.append(self.gain)
        x = x * x.new_tensor(gains).view(-1, 1, 1, 1)
        x = x + 0.10 * (x - 0.45) * (1 - (2 * x.clamp(0, 1) - 1) ** 2)       # a little more contrast in the middle
        x = torch.where(x > 0.86, 0.86 + 0.20 * torch.tanh((x - 0.86) / 0.20), x)     # and a short shoulder before it burns out
        l = (x * self.lum).sum(1, keepdim=True)
        x = l + (x - l) * self.colour * (1 - 0.5 * ((l - 0.8) / 0.2).clamp(0, 1))     # bright things lose their colour first
        n = torch.randn((len(x), 1, *x.shape[2:]), generator=self.gen, device=x.device) + 0.35 * torch.randn(x.shape, generator=self.gen, device=x.device)
        x = x + n * self.grain * (1.25 - l.clamp(0, 1))
        return (x * 255 + 0.5).clamp(0, 255).byte().permute(0, 2, 3, 1)


def sway(walked: float, pace: float):
    """metres walked so far, 0 standing to 1 walking -> up, sideways (metres), turn, tilt, lean (degrees). One step is about 0.7 m."""
    a = 2 * math.pi * walked / 0.72
    return (pace * 0.017 * math.sin(a), pace * 0.012 * math.sin(a / 2 + 0.4), pace * 0.22 * math.sin(a / 2 + 1.1), pace * 0.16 * math.sin(a + 0.7), pace * 0.28 * math.sin(a / 2))
