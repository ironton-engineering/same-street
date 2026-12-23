"""Places to stand, each made as one panorama and stored as one unit.

first()  a photo and a description become everything around one spot. Several plans are painted, and the one whose street runs on is kept.
along()  the next spot down the street. What memory shows from there is torn wherever depth was a little wrong, so it is only
         something for the painter to look at. The whole circle is painted fresh from it, and nothing torn is ever kept.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .around import as_view, behind_tables, footings, hanging, whole
from .imagine import Imaginer, _dilate, _erode
from .lift import align_depth
from .memory import FEATHER, fill_holes, fill_round, look_pose, pixel_rays
from .pano import ENLARGE, TIDY, enlarge, redraw
from .station import solve_depths

TALL, PH, PW = 120.0, 960, 2880         # a plan: degrees from bottom to top, pixels
INSIDE = ("The camera stands inside one small closed room, with its own walls, floor and ceiling all the way round. ")
ENTRANCE = ("Behind the camera is the front of the shop: a shut glass entrance door between large display windows, with daylight and the street outside. ")
PRIVATE = ("There are no windows. Behind the camera is one plain shut wooden door. ")
ROOMY = ("The room is about three metres wide and long, and it is seen from the eye height of a standing adult. ")
FRONT = ("Complete this 360 degree indoor panorama of a shop. Replace the flat grey area in the middle with the front of the shop: its street entrance, one shut "
         "glass door in a painted metal frame, two metres high, its foot on the floor, with a display window beside it; daylight and the street outside show through the "
         "glass. Keep everything else in the picture exactly the same. ")
GLASS = ("This is a 360 degree street panorama. Its middle shows the entrance of a shop. Shut the entrance: one closed glass door in its painted frame fills the whole "
         "doorway from the ground to the top of the frame, with a handle, faint reflections of the street in the glass and the shop dimly behind it. No open door leaf, "
         "no open doorway. Keep everything else in the picture exactly the same. ")
SHUT = ("Close the narrow inner door in this photograph. The door is pushed shut into its frame: one flat painted wooden door panel with a small handle fills "
        "the whole doorway from the floor to the top of the frame, facing the camera. The room behind it is hidden, no opening, no light through it. "
        "Keep everything else in the photograph exactly the same. ")
RUNS = ("The street passes straight through this spot: in one direction it runs away to a far vanishing point, and in the opposite direction it "
        "also runs away to a far vanishing point. ")
MEND = ("This is a badly damaged 360 degree street view panorama. Buildings, trees and clouds in it are torn, stretched, doubled or cut into pieces. "
        "Paint the undamaged photograph of the same place: whole straight buildings, whole trees with straight trunks, whole cars, one even sky with natural "
        "clouds. Keep the same buildings, streets, shops and trees in the same positions with the same colours and light. No people. Seamless "
        "equirectangular panorama, documentary photo. ")


def indoor(prompt: str) -> str:
    """The same order to the painter, for a room."""
    for a, b in (("street view", "indoor"), (", with one even sky and no", ", with no"), ("whole cars, one even sky with natural clouds", "whole furniture"),
                 ("building, tree and cloud", "wall, shelf and object"), ("Buildings, trees and clouds", "Walls, shelves and objects"),
                 ("whole straight buildings, whole trees with straight trunks", "straight walls, whole doors, whole shelves"), ("buildings, streets, shops and trees", "walls, doors, shelves and furniture"),
                 ("buildings, streets, trees, signs, furniture, parked cars, shadows", "walls, doors, windows, shelves, furniture, signs, shadows")):
        prompt = prompt.replace(a, b)
    return prompt + INSIDE


def ring(n: int, pitch: float = 0.0) -> list[tuple[float, float]]:
    return [(360 / n * k, pitch) for k in range(n)]


def surround(mem, pos, yaw0: float, sure: float = 0.35, allow_sky=True, hide=None, zones=None, H: int = PH, W: int = PW, tall: float = TALL, floor: float | None = None, firm: float | None = None):
    """What memory shows around `pos`, in a plan's layout: picture, where it can be trusted, and which of it is sky. Six square views, stitched.
    floor: height of the ground here (else that of an eye 1.65 m up). The ground is flat, so it is shown however far it is stretched: its kerbs, lines and shadows are still in the right place.
    firm: also return where solid things are shown at least this sharply, well away from any hole: what a new picture may not change."""
    from live.plan360 import sphere_dirs
    floor = float(pos[2]) - 1.65 if floor is None else floor
    d, S = sphere_dirs(H, W, yaw0, tall, mem.device), int(W / 4 * 1.6) // 16 * 16
    K = np.array([[S / 2.2, 0, S / 2], [0, S / 2.2, S / 2], [0, 0, 1]], np.float32)       # a little over 90 degrees
    out, best = torch.zeros(H, W, 3, device=mem.device), torch.zeros(H, W, device=mem.device)
    known, sky, good = (torch.zeros(H, W, dtype=torch.bool, device=mem.device) for _ in range(3))
    for yaw, pitch in ((yaw0, 0), (yaw0 - 90, 0), (yaw0 + 90, 0), (yaw0 + 180, 0), (yaw0, 89.9), (yaw0, -89.9)):
        c2w = look_pose(pos, yaw, pitch)
        r = mem.render(c2w, K, S, S, None, limit=64, allow_sky=allow_sky, zones=zones)
        ok, inf, C = r["known"] & (r["sharp"] > sure), torch.isinf(r["depth"]), mem._t(c2w)
        P = C[:3, 3] + torch.where(torch.isfinite(r["depth"]), r["depth"], 1e4)[..., None] * (pixel_rays(mem._t(K), S, S) @ C[:3, :3].T)
        ok |= r["known"] & ~inf & ((P[..., 2] - floor).abs() < 0.25)
        if hide is not None:
            ok &= inf | ~hide(P)
        c = d @ mem._t(c2w)[:3, :3]
        z = c[..., 2]
        g = torch.stack([(c[..., 0] / z.clamp(min=1e-3) * K[0, 0] + K[0, 2]) / S, (c[..., 1] / z.clamp(min=1e-3) * K[1, 1] + K[1, 2]) / S], -1) * 2 - 1
        solid = ok & ~inf & (r["sharp"] > (firm or 1.0)) & (P[..., 2] > floor + 0.3)
        x = torch.cat([r["rgb"] * ok[..., None], ok[..., None].float(), inf[..., None].float(), solid[..., None].float()], -1).permute(2, 0, 1)[None]
        smp = torch.nn.functional.grid_sample(x, g[None], mode="bilinear", align_corners=False)[0]
        take = (z > best) & (g.abs().amax(-1) < 1)
        best = torch.where(take, z, best)
        known, sky = torch.where(take, smp[3] > 0.99, known), torch.where(take, smp[4] > 0.01, sky)
        good = torch.where(take, smp[5] > 0.99, good)
        out = torch.where(take[..., None], (smp[:3] / smp[3:4].clamp(min=1e-3)).permute(1, 2, 0), out)
    if firm is None:
        return out.clamp(0, 1), known, sky & known
    good = ~_dilate(~_dilate(good, 3), 11)                  # small gaps closed, then a margin to everything that is not firm
    return out.clamp(0, 1), known, sky & known, good & known


def loose_pieces(solid: torch.Tensor, above: float = 6.0) -> torch.Tensor:
    """Things that hang in the air: solid patches of a panorama that touch nothing lower than `above` degrees over the horizon. A crown whose trunk memory
    doesn't show, for example; shown to the painter it would be painted as it is."""
    import numpy as np
    from scipy.ndimage import label
    m = solid[::4, ::4].cpu().numpy()
    n = m.shape[1]
    lab, k = label(np.concatenate([m, m[:, :n // 2]], 1), np.ones((3, 3)))        # a ring: once and a half round, so nothing is cut at the ends
    lat = (0.5 - (np.arange(m.shape[0]) + 0.5) / m.shape[0]) * TALL
    low = np.full(k + 1, 99.0)
    np.minimum.at(low, lab.ravel(), np.repeat(lat, lab.shape[1]))
    low[0] = -99.0
    gone = low[lab] > above
    both = gone[:, :n].copy()
    both[:, :n // 2] &= gone[:, n:]
    g = torch.from_numpy(both).to(solid.device).repeat_interleave(4, 0).repeat_interleave(4, 1)
    return _dilate(g, 6)


class Spots:
    @staticmethod
    def rings(K, h: int) -> list[tuple[float, float]]:
        """The views that cover a panorama: a level ring, and two slanted ones that reach its upper and lower edge with this lens."""
        half = float(np.degrees(np.arctan(h / 2 / float(K[1, 1]))))
        p = float(np.clip(TALL / 2 + 1.5 - half, 30.0, 2 * half - 6.0))
        return ring(12) + ring(8, p) + ring(8, -p)

    def __init__(self, im: Imaginer, say=lambda *a: None, judge=None):
        """judge(u8 panorama, its height in degrees) -> how many percent of it are broken, map. eval.broken.Broken().pano is one."""
        self.least = 0                                          # no new place gets a number below this
        self.im, self.say, self.judge, self.made = im, say, judge, []       # made: every finished panorama (pos, heading, picture)
        from .same import Same
        self.same = Same()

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

    def ground_fit(self, z, c, seed: int = 0) -> tuple[float, float]:
        """How many degrees below eye level the ground of this view has its horizon, and which share of what is low is that ground.
        On flat ground 1 / distance = sin(degrees below the horizon) / height of the eye: two unknown numbers."""
        im, K = self.im, self.im.mem._t(self.im.K)
        g = torch.Generator("cuda").manual_seed(seed)
        ray = pixel_rays(K, *z.shape)
        far = ray.norm(dim=-1)
        lat = torch.asin(((ray / far[..., None]) @ c[:3, :3].T)[..., 2])
        ok = torch.isfinite(z) & (lat < math.radians(-6))
        if int(ok.sum()) < 20000:
            return float("nan"), 0.0
        pick = torch.nonzero(ok.flatten())[:, 0]
        pick = pick[torch.randint(len(pick), (20000,), generator=g, device=pick.device)]
        inv, la = 1 / (z * far).flatten()[pick], lat.flatten()[pick]
        sn, cs = -torch.sin(la), torch.cos(la)
        i = torch.randint(len(inv), (3000, 2), generator=g, device=inv.device)
        det = sn[i[:, 0]] * cs[i[:, 1]] - sn[i[:, 1]] * cs[i[:, 0]]
        A = (inv[i[:, 0]] * cs[i[:, 1]] - inv[i[:, 1]] * cs[i[:, 0]]) / det
        B = (sn[i[:, 0]] * inv[i[:, 1]] - sn[i[:, 1]] * inv[i[:, 0]]) / det
        good = (det.abs() > 0.08) & (A > 0) & ((B / A).abs() < 0.5)
        fit = (((sn[:, None] * A + cs[:, None] * B) / inv[:, None] - 1).abs() < 0.03).float().mean(0) * good
        k = int(fit.argmax())
        m = ((sn * A[k] + cs * B[k]) / inv - 1).abs() < 0.03
        if float(fit[k]) < 0.1:
            return float("nan"), 0.0
        w = (1 / inv[m])[:, None]
        x = torch.linalg.lstsq(torch.stack([sn[m], cs[m]], 1) * w, inv[m][:, None] * w).solution[:, 0]
        return -math.degrees(math.atan2(float(x[1]), float(x[0]))), float(fit[k])

    def horizon(self, pano, pos, head) -> tuple[float, float]:
        """How many degrees too low the painter put the horizon, measured on the ground in eight views, and how well they agree on it. nan = no flat ground."""
        im, t = self.im, []
        for a in range(0, 360, 45):
            z = im.lifter((self.view(pano, pos, head, head + a, -20.0) * 255).byte(), im.fov_x, quick=True)["depth"]
            off, share = self.ground_fit(z, im.mem._t(look_pose(pos, head + a, -20.0)))
            if share > 0.25:
                t.append(off)
        return (float(np.median(t)), float(np.percentile(t, 75) - np.percentile(t, 25))) if len(t) > 2 else (float("nan"), 0.0)

    def tilt(self, photo) -> float:
        """How far up a photo was taken, in degrees. Two ways to see it have to agree when little of the ground is in sight."""
        from live.level import camera_tilt
        im = self.im
        z = im.lifter(photo, im.fov_x)["depth"]
        t, _, flat = camera_tilt(z, im.mem._t(im.K))
        u, share = self.ground_fit(z, im.mem._t(look_pose((0, 0, 0), 0.0)))
        ok = abs(t) < 15 and (flat > 0.4 or share > 0.1 and abs(t - u) < 3)
        self.say(f"the photo looks {t:.1f} or {u:.1f} degrees up (ground {100 * flat:.0f}% and {100 * share:.0f}%)" + ("" if ok else ", taken as level"))
        return t if ok else 0.0

    def straight(self, pano, pos, head, prompt: str, seed: int, most: float = 1.0):
        """The same panorama with its horizon at eye level: moved up or down as a whole, and the strip that comes free painted. -> picture, degrees moved."""
        off, spread = self.horizon(pano, pos, head)
        if not abs(off) > most:
            return pano, 0.0
        n, slid = 0, pano
        for _ in range(4):                                                  # a far-off horizon is measured too near the middle: look again after each move
            n = int(np.clip(n + round(off / TALL * pano.shape[0]), -pano.shape[0] // 6, pano.shape[0] // 6))
            slid = torch.roll(pano, -n, 0)
            if n > 0:
                slid[-n:] = slid[-n - 1]
            elif n < 0:
                slid[:-n] = slid[-n]
            off = self.horizon(slid, pos, head)[0]
            if not abs(off) > most:
                break
        if n == 0:
            return pano, 0.0
        out, free = torch.roll(pano, -n, 0), torch.zeros(pano.shape[:2], dtype=torch.bool, device=pano.device)
        rows = slice(pano.shape[0] - n, None) if n > 0 else slice(0, -n)
        free[rows] = True
        out = redraw(self.im.painter, fill_round(out, ~_dilate(free, 4)), prompt, start=1.0, seed=seed, win=(60, 180), hold=~_dilate(free, 48))
        self.say(f"horizon was {n / pano.shape[0] * TALL:.1f} degrees too low, moved; now {self.horizon(out, pos, head)[0]:.1f} (views agreed within {spread:.1f})")
        return out, n / pano.shape[0] * TALL

    def wide(self, pano, pos, head) -> list:
        """Quick wide looks with street and sky in one picture: only there does the depth model know well what is sky."""
        from live.plan360 import Plan
        im = self.im
        f = im.w / 2 / math.tan(math.radians(50))
        K, out = np.array([[f, 0, im.w / 2], [0, f, im.h / 2], [0, 0, 1]], np.float32), []
        for a in range(0, 360, 45):
            c = look_pose(pos, head + a, 24.0)
            z = im.lifter((Plan(pano, head, pos, TALL).guide(c, K, im.h, im.w) * 255 + 0.5).clamp(0, 255).byte(), 100.0, quick=True)["depth"]
            out.append((z, im.mem._t(c), im.mem._t(K)))
        return out

    # ------------------------------------------------------------ storing one
    def put(self, pano, pos, head, scene="", zone=None, state=None, inside=None, sky=True, eye=None) -> dict:
        """Cut the finished panorama into pictures, find all their depths together and store them as one spot.
        inside(points H W 3) -> bool: which surfaces belong to this place, for rooms that must not stick out of their building."""
        im, mem = self.im, self.im.mem
        VIEWS = self.rings(im.K, im.h)
        K, spot = mem._t(im.K), max(self.least, 1 + max([f.spot for f in mem.frames if f.spot is not None], default=-1))
        cams = [mem._t(look_pose(pos, head + a, p)) for a, p in VIEWS]
        pics = [(self.view(pano, pos, head, head + a, p) * 255 + 0.5).clamp(0, 255).byte() for a, p in VIEWS]
        got = [im.lifter(p, im.fov_x) for p in pics]
        z, normal = torch.stack([g["depth"] for g in got]), torch.stack([g["normal"] for g in got])
        del got
        old = None
        if mem.frames:                                              # what earlier spots say, for size and place
            old = torch.stack([torch.where(r["known"] & (r["sharp"] > 0.2), r["depth"], torch.nan) for r in
                               (mem.render(c, K, im.h, im.w, state, allow_sky=False, zones=None if zone is None else (zone,)) for c in cams)])
            if float(torch.isfinite(old).float().mean()) < 0.02:
                old = None
        eye = float(im.eye if eye is None else eye)
        z, info = solve_depths(z, torch.stack(cams), K, eye, old, room=not sky)                 # every view on one scale
        dist, more = whole(z, normal, torch.stack(cams), K, head, eye, old, extra=self.wide(pano, pos, head) if sky else (), outside=sky, pano=pano)       # then one distance for every direction
        info.update({k: v for k, v in more.items() if k not in ("foot", "stand")})
        if sky:
            stems = torch.isfinite(more["foot"])
            for step in (lambda d: hanging(d, pano, stems), lambda d: behind_tables(d, eye, stems), lambda d: footings(d, eye)):
                dist, more = step(dist)
                info.update(more)
        z = torch.stack([as_view(dist, c, K, im.h, im.w, head) for c in cams])
        xs = (torch.arange(im.w, device="cuda") - im.w / 2).abs().expand(im.h, im.w)
        ys = (torch.arange(im.h, device="cuda") - im.h / 2).abs()[:, None].expand(im.h, im.w)
        for (a, p), pic, c, d in zip(VIEWS, pics, cams, z):
            half = np.tan(np.radians(180 / (12 if p == 0 else 8))) * float(K[0, 0])
            own = xs < half * (1 if p == 0 else 1.3) + FEATHER
            own &= ~torch.isnan(d)
            d = torch.nan_to_num(d, nan=torch.inf, posinf=torch.inf)
            if p != 0:                                              # the slanted rings only show what the level one can't
                own &= ys < im.h / 2 - 4
            if inside is not None:
                pts = c[:3, 3] + torch.where(torch.isfinite(d), d, 1e4)[..., None] * (pixel_rays(K, im.h, im.w) @ c[:3, :3].T)
                own &= inside(pts) | (torch.isinf(d) & sky)
            mem.add(pic, d, c, im.K, own, scene, state, zone, sky=sky, spot=spot)
        return {"spot": spot, "dist": dist, **info}

    def around(self, pano, dist, pos, head, spot=None, fov: float = 100.0, size: int = 1024, step: int = 30) -> list:
        """Wide square views of a finished panorama with its shared distances, to look for things that a normal view cuts off, such as a door a step away."""
        from types import SimpleNamespace
        from live.plan360 import Plan
        f, out = size / 2 / math.tan(math.radians(fov / 2)), []
        K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float32)
        for a in range(0, 360, step):
            c = look_pose(pos, head + a, 0.0)
            C, k = self.im.mem._t(c), self.im.mem._t(K)
            pic = (Plan(pano, head, pos, TALL).guide(c, K, size, size) * 255 + 0.5).clamp(0, 255).byte()
            out.append(SimpleNamespace(rgb=pic, depth=as_view(dist, C, k, size, size, head), c2w=C, K=k, spot=spot))
        return out

    # ------------------------------------------------------------ making one
    @torch.no_grad()
    def first(self, photo, pos, head, scene, seeds=range(6), far: float = 30.0, most: float = 3.0, zone=None, place=None, fine=True, store=True) -> dict:
        """The first plan with a street of `far` metres both ways and at most `most` percent broken, or the best there was. No photo = from words alone.
        place(how far one sees every 10 degrees from `head`) -> (pos, head): lets the caller decide where it stands once it is painted."""
        from live.plan360 import PLAIN, paint_round, seen_from
        from .memory import Memory
        im, t0 = self.im, time.time()
        im.painter.encode([PLAIN + RUNS + scene, TIDY + scene, ENLARGE])
        img, known, sky, lend = torch.full((PH, PW, 3), 0.5, device="cuda"), *torch.zeros(2, PH, PW, dtype=torch.bool, device="cuda"), None
        if photo is not None:
            z = im.lifter(photo, im.fov_x)["depth"]
            c2w = look_pose(pos, head, self.tilt(photo))

            def spread(pic, H, W):
                keep = Memory(); keep.add(pic, torch.full(pic.shape[:2], 10.0, device="cuda"), c2w, im.K, sky=False)
                return seen_from(keep, pos, head, H, W, TALL)[:2]
            img, known = spread(photo, PH, PW)
            loose = _dilate(torch.isinf(z), 6)                              # its sky and its people aren't held on to; water far off has no distance either
            loose &= (im.mem._t(c2w)[2, :3] * pixel_rays(im.mem._t(im.K), *z.shape)).sum(-1) > 0.02
            for d in self.detector().detect(photo, queries=["person"], max_side=1280):
                if "person" in d["label"].lower() and d["score"] > 0.25:
                    x0, y0, x1, y1 = (int(v) for v in d["box_xyxy"])
                    if (x1 - x0) * (y1 - y0) < 0.1 * loose.numel():
                        loose[max(0, y0 - 6):y1 + 8, max(0, x0 - 8):x1 + 8] = True
            sky = spread((loose[..., None] * 255).byte().expand(-1, -1, 3), PH, PW)[0][..., 0] > 0.5
            lend = spread(photo, PH * 2, PW * 2) if fine else None
        shown = torch.where(known[..., None], img, 0.5)
        best = None
        for s in seeds:
            # its sky isn't held on to: a tower painted above the photo would end where the photo's clouds begin
            b = paint_round(im.painter, shown, _erode(known, 2) & ~sky, PLAIN + RUNS + scene, s)
            b = redraw(im.painter, b, TIDY + scene, start=1.0, seed=s, win=(60, 180), hold=None if photo is None else _erode(known & ~sky, 20))
            off, moved = self.horizon(b, pos, head)[0], 0.0
            if photo is None:
                b, moved = self.straight(b, pos, head, TIDY + scene, s)
                off = 0.0
            a, bad = self.ways(self.sight(b, pos, head)), self.broken(b)
            self.say(f"plan {s}: {bad:.1f}% broken, horizon {off:.1f} degrees too low, the street can be seen for {a[2]:.0f} m both ways, at {a[0]:.0f} and {a[1]:.0f} degrees")
            # with a photo in it the horizon is where the photo has it: a plan that puts it elsewhere stands the photo's shop on a cellar
            cost = (0.0 if np.isnan(bad) else bad) + max(0.0, far - a[2]) + 5 * max(0.0, abs(np.nan_to_num(off)) - 1.5)
            if best is None or cost < best[3]:
                best = (b, a, s, cost, bad, moved)
            if a[2] >= far and not bad > most and not abs(off) > 2.5:
                break
        b, a, s, _, bad, moved = best
        if photo is not None:
            b, moved = self.straight(b, pos, head, TIDY + scene, s, 2.5)
        if lend is not None and moved:
            lend = tuple(torch.roll(t, -2 * round(moved / TALL * PH), 0) for t in lend)
        big = enlarge(im.painter, b, 2, 0.7, s, lend=lend) if fine else b
        see = self.sight(big, pos, head, 10.0)
        if place is not None:
            pos, head = place(see)
        o = {"plan": b, "pano": big, "ways": a, "seed": s, "broken": bad, "pos": tuple(float(v) for v in pos), "head": float(head)}
        if store:
            self.made.append((np.asarray(pos, float), float(head), big.cpu()))
            o.update(self.put(big, pos, head, scene, zone))
        return {**o, "seconds": time.time() - t0}

    def flat(self, photo, box) -> float:
        """How much of the picture inside `box` lies on one upright plane, 0..1: a shut door does, an open one doesn't."""
        z = self.im.lifter(photo, self.im.fov_x)["depth"]
        h, w = z.shape
        x0, y0, x1, y1 = (int(v) for v in box)
        p = (z[..., None] * pixel_rays(self.im.mem._t(self.im.K), h, w))[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3)
        p = p[torch.isfinite(p).all(-1)]
        if len(p) < 500:
            return 0.0
        g = torch.Generator(p.device).manual_seed(0)
        t = p[torch.randint(len(p), (500, 3), device=p.device, generator=g)]
        n = torch.nn.functional.normalize(torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], dim=-1), dim=-1)
        q = p[torch.randint(len(p), (4000,), device=p.device, generator=g)]
        off = (q @ n.T - (t[:, 0] * n).sum(-1)).abs() / q[:, 2:].clamp(min=0.5)
        off[:, n[:, 1].abs() > 0.3] = 9.0                                              # upright planes only
        return float((off < 0.02).float().mean(0).max())

    def repaint(self, pano, prompt: str, half: float, tall: float, far: float, seed: int = 0, blank: bool = False):
        """Paint the middle of a panorama again and hold the rest: `half` metres to each side and up to `tall` metres, on a wall `far` metres ahead.
        blank: the painter doesn't see what was there."""
        H, W = pano.shape[:2]
        a, up, down = math.degrees(math.atan(half / far)), math.degrees(math.atan((tall - 1.65) / far)), math.degrees(math.atan(1.65 / far))
        lat, lon = (0.5 - (torch.arange(H, device=pano.device) + 0.5) / H) * TALL, ((torch.arange(W, device=pano.device) + 0.5) / W - 0.5) * 360
        free = ((lat < up + 1.5) & (lat > -down - 1.5))[:, None] & (lon.abs() < a + 1.5)[None]
        self.im.painter.encode([prompt])
        return redraw(self.im.painter, torch.where(free[..., None], 0.5, pano) if blank else pano, prompt, start=1.0, seed=seed, win=(60, 180), hold=~free)

    def detector(self):
        from world.affordances import GroundingDinoDetector
        if not hasattr(self, "eye"):
            self.eye = GroundingDinoDetector(device="cuda", local_files_only=True)
        return self.eye

    def has_door_behind(self, pano, pos, head) -> bool:
        pic = (self.view(pano, pos, head, head + 180) * 255 + 0.5).clamp(0, 255).byte()
        w, h = pic.shape[1], pic.shape[0]
        for d in self.detector().detect(pic, queries=["glass entrance door", "door"], max_side=1280):
            x0, y0, x1, y1 = d["box_xyxy"]
            if "door" in d["label"].lower() and d["score"] > 0.3 and 0.2 * w < (x0 + x1) / 2 < 0.8 * w and x0 > 4 and x1 < w - 4 and y1 - y0 > 0.3 * h:
                return True
        return False

    @torch.no_grad()
    def shut(self, photo, seeds=range(6), enough: float = 0.85):
        """The photo of a room with its inner door closed. A closed door is the state every door starts in; what lies behind it is a place of its own."""
        eye = self.detector()
        found = [d for d in eye.detect(photo, queries=["doorway", "open door"], max_side=1280) if "door" in d["label"].lower()]
        x = photo[:photo.shape[0] // 16 * 16, :photo.shape[1] // 16 * 16].float() / 255
        self.inner = None                                                              # where the inner door is, degrees left of the middle of the photo
        if not found:
            self.say("no inner door in the photo"); return photo
        # an open door is a doorway and a leaf beside it: both are painted over, or the leaf stays standing in the room
        best = max(found, key=lambda d: d["score"])
        box, tall = list(best["box_xyxy"]), best["box_xyxy"][3] - best["box_xyxy"][1]
        for d in found:
            b = d["box_xyxy"]
            if d["score"] > 0.6 * best["score"] and b[0] < box[2] + 0.1 * tall and b[2] > box[0] - 0.1 * tall and 0.6 < (b[3] - b[1]) / tall < 1.6 and b[2] - b[0] < tall:
                box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
        self.inner = math.degrees(math.atan2(self.im.K[0, 2] - (box[0] + box[2]) / 2, self.im.K[0, 0]))
        self.im.painter.encode([SHUT])
        x0, y0, x1, y1 = (int(v) for v in box)
        m = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        m[max(0, y0 - 12):y1 + 12, max(0, x0 - 24):x1 + 24] = True
        best = None
        for s in seeds:
            # the first tries are shown the open door, the later ones a doorway with nothing in it; everything outside of it stays
            shown = x if s % 2 == 0 else torch.where(m[..., None], fill_holes(x, ~m), x)
            y = (redraw(self.im.painter, shown, SHUT, 1.0, s, win=(60, 100), ring=False, hold=~m) * 255 + 0.5).byte()
            f = self.flat(y, box)
            self.say(f"shut {s}: {100 * f:.0f}% of the doorway is one flat door (open: {100 * self.flat(photo, box):.0f}%)")
            if best is None or f > best[0]:
                best = (f, y)
            if f >= enough:
                break
        return best[1]

    @torch.no_grad()
    def room(self, photo, pos, head, scene, private=False, seeds=range(3), most: float = 3.0, zone=None, state=None, inside=None, eye=None, store=True, fine=True) -> dict:
        """A closed room round `pos`, seen as in `photo` when facing `head`; no photo = from words alone. private: a windowless back room.
        The first try without a hole in its walls is kept."""
        from live.plan360 import PLAIN, paint_round, seen_from
        from .memory import Memory
        im, t0 = self.im, time.time()
        plain, tidy = indoor(PLAIN) + (PRIVATE + ROOMY if private else ENTRANCE) + scene, indoor(TIDY) + scene
        im.painter.encode([plain, tidy, ENLARGE, FRONT])
        img, known = torch.full((PH, PW, 3), 0.5, device="cuda"), torch.zeros(PH, PW, dtype=torch.bool, device="cuda")
        lend = None
        if photo is not None:
            keep = Memory(); keep.add(photo, torch.full(photo.shape[:2], 10.0, device="cuda"), look_pose(pos, head, self.tilt(photo)), im.K, sky=False)
            img, known, _ = seen_from(keep, pos, head, PH, PW, TALL)
            lend = seen_from(keep, pos, head, PH * 2, PW * 2, TALL)[:2]
        best = None
        for s in seeds:
            b = paint_round(im.painter, torch.where(known[..., None], img, 0.5), _erode(known, 2), plain, s)
            b = redraw(im.painter, b, tidy, start=1.0, seed=s, win=(60, 180), hold=None if photo is None else _erode(known, 20))
            b, moved = (b, 0.0) if photo is not None else self.straight(b, pos, head, tidy, s, 2.0)      # a photo already says where eye level is
            see, bad = self.sight(b, pos, head), self.broken(b)
            hole = 100 * float((see > 12).mean())                                   # looking further than 12 m is not a room (a shop window may be)
            self.say(f"room {s}: {bad:.1f}% broken, walls {np.percentile(see, 10):.1f} to {np.percentile(see, 90):.1f} m away, {hole:.0f}% of directions open")
            cost = (0.0 if np.isnan(bad) else bad) + max(0.0, hole - (0 if private else 25))
            if best is None or cost < best[0]:
                best = (cost, b, s, bad, see, moved)
            if cost <= most:
                break
        _, b, s, bad, see, moved = best
        if not private and not self.has_door_behind(b, pos, head):
            back = torch.roll(b, PW // 2, 1)                                        # the wall behind the camera comes to the middle
            wide = float(np.clip(np.median(see[[11, 12, 13]]), 0.8, 4.0))
            back = self.repaint(back, FRONT, 1.1, 2.3, wide, s, blank=True)
            b = torch.roll(back, -(PW // 2), 1)
            self.say(f"front door painted into the wall behind, {wide:.1f} m away: {'seen' if self.has_door_behind(b, pos, head) else 'NOT seen'}")
        if lend is not None and moved:
            lend = tuple(torch.roll(t, -2 * round(moved / TALL * PH), 0) for t in lend)
        big = enlarge(im.painter, b, 2, 0.7, s, lend=lend) if fine else b
        o = {"plan": b, "pano": big, "lend": lend, "seed": s, "broken": bad, "walls": [round(float(v), 1) for v in see]}
        if store:
            o.update(self.put(big, pos, head, scene, zone, state, inside, sky=False, eye=eye))
        return {**o, "seconds": time.time() - t0}

    @torch.no_grad()
    def along(self, pos, head, scene, seeds=(0, 1, 2), zone=None, allow_sky=True, sure: float = 0.35, passes: int = 1, fine: bool = False,
              enough: float = 80.0, hide=None, words: str = "", inside=None, firm: float = 0.6, room: bool = False, fix=None, only=None) -> dict:
        """The next spot, painted from what memory shows there. The first try that still shows the same buildings is kept, or the best of them.
        sure: memory stretched more than this isn't shown at all. hide(points H W 3) -> bool: remembered things that must not stand here,
        such as a wall across a street that is known to be open. fine: enlarge the result, which takes most of the time.
        firm: whatever memory shows sharper than this, such as a shop front nearby, is held as it is and only blended in. room: it is indoors.
        only: the zones whose memory is shown, else all of it.
        fix(picture) -> picture: a last change to the picture before it is enlarged and stored."""
        im, t0 = self.im, time.time()
        # a room is only moved up or down a little: called damaged, it would be painted full of rubble
        mend, tidy = (indoor(p) + words + scene if room else p + words + scene for p in ((TIDY, TIDY) if room else (MEND, TIDY)))
        img, known, sky, good = surround(im.mem, pos, head, sure, allow_sky, hide, zones=only, floor=pos[2] - im.eye, firm=firm)
        im.painter.encode([mend, tidy, ENLARGE])
        if allow_sky and not room:
            known = known & ~loose_pieces(known & ~sky)
            good = good & known
        torn, best, tried = fill_round(img, known), None, []
        for s in seeds:
            b = torn
            for i in range(passes):
                b = redraw(im.painter, b, tidy if i else mend, start=1.0, seed=s + 10 * i, win=(60, 180), hold=good if firm < 1 else None)
            like, bad = self.same(torn, known, b, TALL, sky), self.broken(b)
            tried.append((round(like["same"]), round(like["worst"]), bad))
            score = 0.5 * like["same"] + 0.5 * like["worst"] - (0.0 if np.isnan(bad) else 3 * bad)
            if best is None or score > best[0]:
                best = (score, b, like, bad)
            if like["worst"] >= enough and not bad > 3:
                break
        _, b, like, bad = best
        b = b if fix is None else fix(b)
        pano = enlarge(im.painter, b, 2, 0.7, seeds[0]) if fine else b
        self.made.append((np.asarray(pos, float), float(head), pano.cpu()))
        return {"torn": torn, "firm": good, "plan": b, "pano": pano, "same": like["same"], "worst": like["worst"], "worst_at": like["at"], "broken": bad, "tried": tried,
                **self.put(pano, pos, head, scene, zone, inside=inside, sky=not room), "seconds": time.time() - t0}
