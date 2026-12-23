"""Is it still the same street? Compares a newly painted panorama with what memory showed sharply from the same place.

A clean picture of another street is worthless, so this looks at what things are, not at how good they look: patches of DINOv2 features,
each against the patch in the same place. "Same" means more alike than 95 in 100 pairs of unrelated patches of the same two pictures, so
a street full of similar balconies has to do better than resemble itself.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

NET = Path(__file__).resolve().parents[1] / "eval/weights/dinov2-base"


class Same:
    def __init__(self, device: str = "cuda"):
        from transformers import AutoModel
        self.net, self.dev = AutoModel.from_pretrained(NET).eval().to(device), device

    @torch.no_grad()
    def features(self, pano: torch.Tensor, rows: tuple[int, int]) -> torch.Tensor:
        """f32 0..1 H W 3 -> unit features, one per 7 x 7 pixels of the band between `rows`."""
        x = F.interpolate(pano[rows[0]:rows[1]].permute(2, 0, 1)[None], scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
        H, W = x.shape[-2] // 14 * 14, x.shape[-1] // 14 * 14
        x = (x[..., :H, :W] - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor([.229, .224, .225])[:, None, None]
        n, out = 6, []
        w = W // n // 14 * 14
        for i in range(n):
            t = x[..., i * w:(i + 1) * w if i < n - 1 else W]
            with torch.autocast(self.dev, torch.float16, enabled=self.dev == "cuda"):
                f = self.net(t, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
            out.append(f.float().view(t.shape[-2] // 14, t.shape[-1] // 14, -1))
        return F.normalize(torch.cat(out, 1), dim=-1)

    @torch.no_grad()
    def __call__(self, before: torch.Tensor, known: torch.Tensor, after: torch.Tensor, tall: float = 120.0, sky=None) -> dict:
        """before, after: panoramas from the same spot, f32 H W 3; known: where `before` can be trusted; sky: where there is nothing to recognise.
        -> same: percent of the trusted patches that show the same thing; worst: the same for the worst 30 degrees; map."""
        H, W = known.shape
        rows = (int(H * (0.5 - 45 / tall)), int(H * (0.5 + 12 / tall)))                       # buildings and street furniture, not bare road
        a, b = self.features(before, rows), self.features(after, rows)
        cell = lambda m: F.adaptive_avg_pool2d(m[rows[0]:rows[1]].float()[None, None], a.shape[:2])[0, 0]
        ok = cell(known if sky is None else known & ~sky) > 0.9
        near = torch.stack([(a * torch.roll(b, (dy, dx), (0, 1))).sum(-1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).amax(0)      # half a degree off is not a different place
        n = a.shape[1]
        other = torch.cat([(a * torch.roll(b, round(n * k), 1)).sum(-1)[ok] for k in (0.2, 0.35, 0.5, 0.65, 0.8)])
        if int(ok.sum()) < 50:
            return {"same": float("nan"), "worst": float("nan"), "at": 0.0, "map": torch.zeros_like(ok)}
        hit = near > torch.quantile(other[:: max(1, other.numel() // 200000)], 0.95)
        s = 12
        col = lambda m: m[:, :n // s * s].reshape(m.shape[0], s, -1).sum((0, 2)).float()
        share, much = col(hit & ok) / col(ok).clamp(min=1), col(ok) > 0.15 * col(torch.ones_like(ok))
        k = int(torch.where(much, share, 9.0).argmin())
        return {"same": 100 * float(hit[ok].float().mean()), "worst": 100 * float(share[k]) if bool(much.any()) else float("nan"), "at": (k + 0.5) * 360 / s, "map": hit | ~ok}
