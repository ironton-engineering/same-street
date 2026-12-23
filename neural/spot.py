"""Places to stand, each made as one panorama and stored as one unit.

first()  a photo and a description become everything around one spot. Several plans are painted, and the one whose street runs on is kept.
along()  the next spot down the street. What memory shows from there is torn wherever depth was a little wrong, so it is only
         something for the painter to look at. The whole circle is painted fresh from it, and nothing torn is ever kept.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .imagine import Imaginer, _dilate, _erode
from .lift import align_depth
from .memory import FEATHER, fill_holes, look_pose
from .pano import ENLARGE, TIDY, enlarge, redraw
from .station import solve_depths

TALL, PH, PW = 120.0, 960, 2880         # a plan: degrees from bottom to top, pixels
RUNS = ("The street passes straight through this spot: in one direction it runs away to a far vanishing point, and in the opposite direction it "
        "also runs away to a far vanishing point, with buildings along both sides. ")
MEND = ("This is a badly damaged 360 degree street view panorama. Buildings, trees and clouds in it are torn, stretched, doubled or cut into pieces. "
        "Paint the undamaged photograph of the same place: whole straight buildings, whole trees with straight trunks, whole cars, one even sky with natural "
        "clouds. Keep the same buildings, streets, shops and trees in the same positions with the same colours and light. No people. Seamless "
        "equirectangular panorama, documentary photo. ")


def ring(n: int, pitch: float = 0.0) -> list[tuple[float, float]]:
    return [(360 / n * k, pitch) for k in range(n)]


class Spots:
    VIEWS = ring(12) + ring(8, 34.0) + ring(8, -34.0)

    def __init__(self, im: Imaginer, say=lambda *a: None, judge=None):
        """judge(u8 panorama, its height in degrees) -> how many percent of it are broken, map. eval.broken.Broken().pano is one."""
        self.im, self.say, self.judge, self.made = im, say, judge, []       # made: every finished panorama (pos, heading, picture)

    # ------------------------------------------------------------ looking at a panorama
    def view(self, pano, pos, head, yaw, pitch=0.0):
        from live.plan360 import Plan
        im = self.im
        return Plan(pano, head, pos, TALL).guide(look_pose(pos, yaw, pitch), im.K, im.h, im.w)

    def sight(self, pano, pos, head, step: float = 15.0) -> np.ndarray:
        """How far one can look at eye level, in metres, every `step` degrees from `head`."""
        im, out = self.im, []
        for a in np.arange(0, 360, step):
            z = im.lifter((self.view(pano, pos, head, head + a) * 255).byte(), im.fov_x, quick=True)["depth"]
            m = z[im.h // 2 - 40:im.h // 2 + 16, im.w // 2 - 110:im.w // 2 + 110]
            out.append(float(torch.where(torch.isfinite(m), m, 200.0).median()))
        return np.array(out)

    @staticmethod
    def ways(see: np.ndarray, apart: float = 110.0) -> tuple[float, float, float]:
        """The two directions at least `apart` degrees from each other in which one can see furthest: angles, and the shorter view of the two."""
        n, best = len(see), (0.0, 0.0, 0.0)
        for i in range(n):
            for j in range(i + 1, n):
                d = min(j - i, n - j + i) * 360 / n
                if d >= apart and min(see[i], see[j]) > best[2]:
                    best = (i * 360 / n, j * 360 / n, float(min(see[i], see[j])))
        return best

    def broken(self, pano) -> float:
        return float("nan") if self.judge is None else self.judge((pano * 255 + 0.5).clamp(0, 255).byte().cpu().numpy(), TALL)[0]

    @staticmethod
    def turned(pano, by: float):
        """The same panorama with its middle `by` degrees further left (as headings count)."""
        return torch.roll(pano, round(by / 360 * pano.shape[1]), 1)

    # ------------------------------------------------------------ storing one
    def put(self, pano, pos, head, scene="", zone=None, state=None, inside=None, sky=True) -> dict:
        """Cut the finished panorama into pictures, find all their depths together and store them as one spot.
        inside(points H W 3) -> bool: which surfaces belong to this place, for rooms that must not stick out of their building."""
        im, mem = self.im, self.im.mem
        K, spot = mem._t(im.K), 1 + max([f.spot for f in mem.frames if f.spot is not None], default=-1)
        cams = [mem._t(look_pose(pos, head + a, p)) for a, p in self.VIEWS]
        pics = [(self.view(pano, pos, head, head + a, p) * 255 + 0.5).clamp(0, 255).byte() for a, p in self.VIEWS]
        z = torch.stack([im.lifter(p, im.fov_x)["depth"] for p in pics])
        old = None
        if mem.frames:                                              # what earlier spots say, for size and place
            old = torch.stack([torch.where(r["known"] & (r["sharp"] > 0.2), r["depth"], torch.nan) for r in
                               (mem.render(c, K, im.h, im.w, state, allow_sky=False, zones=None if zone is None else (zone,)) for c in cams)])
            if float(torch.isfinite(old).float().mean()) < 0.02:
                old = None
        z, info = solve_depths(z, torch.stack(cams), K, float(im.eye), old)
        xs = (torch.arange(im.w, device="cuda") - im.w / 2).abs().expand(im.h, im.w)
        ys = (torch.arange(im.h, device="cuda") - im.h / 2).abs()[:, None].expand(im.h, im.w)
        for (a, p), pic, c, d in zip(self.VIEWS, pics, cams, z):
            half = np.tan(np.radians(180 / (12 if p == 0 else 8))) * float(K[0, 0])
            own = xs < half * (1 if p == 0 else 1.3) + FEATHER
            if p != 0:                                              # the slanted rings only show what the level one can't
                own &= ys < im.h / 2 - 4
            if inside is not None:
                from .memory import pixel_rays
                pts = c[:3, 3] + torch.where(torch.isfinite(d), d, 1e4)[..., None] * (pixel_rays(K, im.h, im.w) @ c[:3, :3].T)
                own &= inside(pts) | (torch.isinf(d) & sky)
            mem.add(pic, d, c, im.K, own, scene, state, zone, sky=sky, spot=spot)
        return {"spot": spot, **info}

    # ------------------------------------------------------------ making one
    @torch.no_grad()
    def first(self, photo, pos, head, scene, seeds=range(6), far: float = 30.0, most: float = 3.0, zone=None) -> dict:
        """The first plan with a street of `far` metres both ways and at most `most` percent broken, or the best there was."""
        from live.level import camera_tilt
        from live.plan360 import PLAIN, paint_round, seen_from
        from .memory import Memory
        im, t0 = self.im, time.time()
        im.painter.encode([PLAIN + RUNS + scene, TIDY + scene, ENLARGE])
        z = im.lifter(photo, im.fov_x)["depth"]
        tilt, _, flat = camera_tilt(z, im.mem._t(im.K))
        c2w = look_pose(pos, head, tilt if flat > 0.4 and abs(tilt) < 15 else 0.0)

        def spread(pic, H, W):
            lend = Memory(); lend.add(pic, torch.full(pic.shape[:2], 10.0, device="cuda"), c2w, im.K, sky=False)
            return seen_from(lend, pos, head, H, W, TALL)[:2]
        img, known = spread(photo, PH, PW)
        sky = spread((_dilate(torch.isinf(z), 6)[..., None] * 255).byte().expand(-1, -1, 3), PH, PW)[0][..., 0] > 0.5
        shown = torch.where(known[..., None], img, 0.5)
        best = None
        for s in seeds:
            # its sky isn't held on to: a tower painted above the photo would end where the photo's clouds begin
            b = paint_round(im.painter, shown, _erode(known, 2) & ~sky, PLAIN + RUNS + scene, s)
            b = redraw(im.painter, b, TIDY + scene, start=1.0, seed=s, win=(60, 180))
            a, bad = self.ways(self.sight(b, pos, head)), self.broken(b)
            self.say(f"plan {s}: {bad:.1f}% broken, the street can be seen for {a[2]:.0f} m both ways, at {a[0]:.0f} and {a[1]:.0f} degrees")
            cost = (0.0 if np.isnan(bad) else bad) + max(0.0, far - a[2])
            if best is None or cost < best[3]:
                best = (b, a, s, cost, bad)
            if a[2] >= far and not bad > most:
                break
        b, a, s, _, bad = best
        big = enlarge(im.painter, b, 2, 0.7, s, lend=spread(photo, PH * 2, PW * 2))
        self.made.append((np.asarray(pos, float), float(head), big))
        return {"plan": b, "pano": big, "ways": a, "seed": s, "broken": bad, "broken_big": self.broken(big), **self.put(big, pos, head, scene, zone), "seconds": time.time() - t0}

    @torch.no_grad()
    def along(self, pos, head, scene, seed: int = 0, zone=None, allow_sky=True, sure: float = 0.35, passes: int = 2, fine: bool = True, store: bool = True) -> dict:
        """sure: memory stretched more than this isn't shown at all. passes: the later ones tidy what the first one copied from the damage.
        fine: enlarge the result, which takes most of the time.
        Showing the painter the last finished panorama as well looks best of all, but it copies that view and never moves (exp34)."""
        from live.plan360 import seen_from
        im, t0 = self.im, time.time()
        img, known, _ = seen_from(im.mem, pos, head, PH, PW, TALL, None, allow_sky, sure)
        im.painter.encode([MEND + scene, TIDY + scene, ENLARGE])
        torn = b = fill_holes(img, known)
        for i in range(passes):
            b = redraw(im.painter, b, (TIDY if i else MEND) + scene, start=1.0, seed=seed + i, win=(60, 180))
        o = {"torn": torn, "plan": b, "broken": self.broken(b)}
        if store:
            o["pano"] = enlarge(im.painter, b, 2, 0.7, seed) if fine else b
            self.made.append((np.asarray(pos, float), float(head), o["pano"]))
            o.update(broken_big=self.broken(o["pano"]), **self.put(o["pano"], pos, head, scene, zone))
        return {**o, "seconds": time.time() - t0}
