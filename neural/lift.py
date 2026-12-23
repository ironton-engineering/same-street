"""Picture -> metric geometry (MoGe-3), and the fit that makes a new picture's depth agree with memory."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parent / "weights/moge3/model.pt"


class Lifter:
    def __init__(self, device: str = "cuda"):
        from moge.model.v3 import MoGeModel
        self.model = MoGeModel.from_pretrained(str(WEIGHTS)).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, rgb: torch.Tensor, fov_x_deg: float | None = None, quick: bool = False) -> dict:
        """rgb u8 HxWx3 -> depth (m along camera z, inf = sky), normal (camera space), K (pixels).
        quick: 62 ms instead of 223, depth within 0.3% (median) and 1.1% (p90) of the full setting (exp29)."""
        h, w = rgb.shape[:2]
        x = rgb.to(self.device).permute(2, 0, 1).float() / 255
        out = self.model.infer(x, fov_x=fov_x_deg, **(dict(use_fp16=True, refine_steps=1) if quick else {}))
        k = out["intrinsics"].float().clone()
        k[0] *= w
        k[1] *= h
        depth = torch.where(out["mask"].bool(), out["depth"].float(), torch.inf)
        return {"depth": depth, "normal": out.get("normal"), "K": k}


def _smooth_fill(val: torch.Tensor, wt: torch.Tensor, levels: int = 7) -> torch.Tensor:
    """Push-pull: spread sparse values over the whole image, exact where known and smooth elsewhere."""
    v, a = [(val * wt)[None, None]], [wt[None, None]]
    for _ in range(levels):
        v.append(F.avg_pool2d(v[-1], 2, ceil_mode=True, count_include_pad=False))
        a.append(F.avg_pool2d(a[-1], 2, ceil_mode=True, count_include_pad=False))
    out = v[-1] / a[-1].clamp(min=1e-6)
    for lv in range(levels - 1, -1, -1):
        up = F.interpolate(out, size=v[lv].shape[-2:], mode="bilinear", align_corners=False)
        conf = (a[lv] * 4).clamp(max=1.0)
        out = conf * v[lv] / a[lv].clamp(min=1e-6) + (1 - conf) * up
    return out[0, 0]


def _smooth_dist(m: torch.Tensor, reach: float) -> torch.Tensor:
    """1 on the mask, easing to 0 `reach` pixels away from it."""
    x, k = m[None, None].float()[..., ::8, ::8], int(reach / 8)
    out, step = x.clone(), max(1, k // 8)
    for i in range(1, 9):
        x = F.max_pool2d(x, 2 * step + 1, 1, step)
        out = torch.maximum(out, x * (0.5 + 0.5 * math.cos(math.pi * i / 9)))
    out = F.avg_pool2d(F.pad(out, (step,) * 4, mode="replicate"), 2 * step + 1, 1)
    return F.interpolate(out, size=m.shape, mode="bilinear", align_corners=False)[0, 0]


def ground_scale(depth: torch.Tensor, K: torch.Tensor, c2w: torch.Tensor, eye: float) -> float | None:
    """Factor that puts the floor in this picture `eye` metres below the camera, or None if no floor shows.

    The player's eye height is the one length that is known everywhere, so it is the ruler.
    """
    from .memory import pixel_rays
    h, w = depth.shape
    rays = pixel_rays(K, h, w) @ c2w[:3, :3].T
    p = torch.where(torch.isfinite(depth), depth, torch.nan)[..., None] * rays
    dx, dy = p[8:-8, 16:] - p[8:-8, :-16], p[16:, 8:-8] - p[:-16, 8:-8]
    n = torch.cross(dx, dy, dim=-1)
    up = (n[..., 2].abs() / n.norm(dim=-1).clamp(min=1e-9)) > 0.97
    q = p[8:-8, 8:-8]
    ok = up & (q[..., 2] < 0) & (q[..., :2].norm(dim=-1) < 15)
    if int(ok.sum()) < 0.02 * h * w:
        return None
    drop = -q[..., 2][ok]
    lo, hi = torch.quantile(drop[:: max(1, drop.numel() // 100000)], torch.tensor([0.25, 0.75], device=drop.device))
    if float(hi / lo) > 1.35:       # steps, kerbs and water at different heights: not one floor
        return None
    return eye / float(drop.median())


def align_depth(new: torch.Tensor, old: torch.Tensor, old_ok: torch.Tensor, metric: float | None = None,
                relax_px: float = 200.0) -> tuple[torch.Tensor, dict]:
    """Bring a new depth map onto the memory's scale.

    A single robust scale first, then a smooth correction field so the seam closes everywhere. With
    `metric` given, the scale relaxes to it away from the join, so errors cannot build up picture by
    picture. Working on log-depth keeps every step scale-free.
    """
    both = old_ok & torch.isfinite(new) & torch.isfinite(old)
    n = int(both.sum())
    if n < 2000:
        return new, {"overlap": n, "scale": 1.0, "resid_pct": None, "p90_pct": None}
    r = torch.where(both, torch.log(old.clamp(min=0.05)) - torch.log(new.clamp(min=0.05)), 0.0)
    med = r[both].median()
    off = r - med
    inlier = both & (off.abs() < 0.25)
    resid = float(off[both].abs().median() * 100)
    field = _smooth_fill(off, inlier.float())
    # Low-pass: correct the drift, keep the new picture's own relief.
    field = F.avg_pool2d(F.pad(field[None, None], (16, 16, 16, 16), mode="replicate"), 33, 1)[0, 0]
    base = med
    if metric is not None:
        goal = float(torch.tensor(metric).log().clamp(float(med) - 0.4, float(med) + 0.4))
        near = _smooth_dist(both, relax_px)
        base = goal + (med - goal) * near
    out = torch.where(torch.isfinite(new), new * torch.exp(base + field.clamp(-0.25, 0.25)), new)
    left = (torch.log(out.clamp(min=0.05)) - torch.log(old.clamp(min=0.05)))[both].abs()
    p90 = float(torch.quantile(left[:: max(1, n // 100000)], 0.9) * 100)
    return out, {"overlap": n, "p90_pct": p90, "scale": float(torch.exp(med)), "resid_pct": resid}
