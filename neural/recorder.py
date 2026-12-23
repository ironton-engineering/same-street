"""Remember what the live model drew, as it is drawn.

The video model makes every pixel. Memory only guides it: where it holds a place sharply the model starts close to that,
elsewhere it starts from noise and makes the place up. What it made up is stored within a step or so, so the guide never has
to be stretched far, and the next visit starts from the same picture.
"""
from __future__ import annotations

import torch

from .imagine import _dilate
from .lift import align_depth, ground_scale
from .memory import FEATHER, fill_holes, look_pose
from .station import fit_to_memory, unseen


class Recorder:
    def __init__(self, mem, lifter, K, eye: float = 1.65, every: float = 1.0, enough: float = 0.02):
        self.mem, self.lifter, self.K, self.eye, self.every, self.enough = mem, lifter, mem._t(K), eye, every, enough
        self.fov = float(2 * torch.rad2deg(torch.atan(self.K[0, 2] / self.K[0, 0])))
        self.last = None

    def guide(self, c2w, h=704, w=1280, state=None, allow_sky=True, zones=None):
        """Memory at this pose: the picture with holes filled, what is not held sharply, and the raw render."""
        r = self.mem.render(c2w, self.K, h, w, state, allow_sky=allow_sky, zones=zones)
        return fill_holes(r["rgb"], r["known"], r["depth"]).clamp(0, 1), unseen(r), r

    @torch.no_grad()
    def store(self, rgb, c2w, r, prompt="", state=None, zone=None, zones=None, force=False) -> dict | None:
        """rgb u8: the finished frame at c2w. r: memory's render there. Keeps only what memory didn't already hold sharply."""
        c = self.mem._t(c2w)
        need = unseen(r)
        share = float(need.float().mean())
        here = torch.cat([c[:3, 3], c[:3, 2] * 2])                      # a turn of 30 degrees counts as about a metre
        moved = 9.0 if self.last is None else float((here - self.last).norm())
        if not force and (share < self.enough or moved < self.every):
            return None
        self.last = here
        z = self.lifter(rgb, self.fov)["depth"]
        ok = r["known"] & torch.isfinite(r["depth"]) & (r["sharp"] > 0.3)
        z, fit = align_depth(z, torch.where(ok, r["depth"], torch.nan), ok, ground_scale(z, self.K, c, self.eye))
        z, ghost = fit_to_memory(self.mem, z, r, need, c, self.K, zones)
        own = (_dilate(need, FEATHER) & ~_dilate(ghost, 1)) | (~torch.isfinite(z) & _dilate(need, 200))
        i = self.mem.add(rgb, z, c, self.K, own, prompt, state, zone)
        return {"id": i, "new": share, "ghost": float(ghost.float().mean()), **fit}


__all__ = ["Recorder", "look_pose"]
