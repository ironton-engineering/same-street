"""The cars that drive through the street, painted by the engine: one car from five sides, each picture lifted to its shape. Nothing is modelled by hand.
The other three sides are mirror images. In play the side nearest to the player's is drawn, and the video model paints over it.

python -m live.car_shop <street folder> [cars]      -> <street>/cars/<n>.npz and cars.jpg"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neural.memory import pixel_rays

H, W, FOV = 512, 896, 40.0
TALL = 1.50             # metres, the usual height of a car: sets the size of every picture of it
#        how far round the camera stands, seen from the car: 0 straight behind it, 90 beside it, 180 in front
SIDES = {45: "from behind and to its {left}, a three-quarter rear view that shows its whole back and its whole {left} side", 0: "from straight behind, showing only its back",
         90: "from its {left} side, exactly side on", 135: "from the front and to its {left}, a three-quarter front view that shows its whole front and its whole {left} side", 180: "from straight ahead, showing only its front"}
KINDS = ["silver compact hatchback", "dark red family saloon", "sand-coloured small SUV", "light blue older saloon"]
SCENE = ("The whole car is in the middle of the picture and nothing is cut off. It stands alone on wide, empty, light grey asphalt under a plain pale sky, high sun, soft shadow right below it. "
         "Eye level, 40 degree lens. No badges, no writing, no people, no other cars. Unedited documentary photograph.")


def words(kind: str, side: int) -> str:
    return f"An ordinary {kind}, seen {SIDES[side].format(left='left')}. {SCENE}"


def cut_out(pic: torch.Tensor, lift: dict, side: int):
    """The car in one picture, standing at the origin and facing +x, in metres: points, colours, triangles. None if there is no single car in it."""
    z, K = lift["depth"].float(), lift["K"]
    h, w = z.shape
    ray = pixel_rays(K, h, w)
    p = ray * torch.where(torch.isfinite(z), z, 0.0)[..., None]
    ok = torch.isfinite(z) & (z > 0.1)
    # The ground: the plane most of the lower part of the picture lies in.
    low = ok.clone(); low[: int(h * 0.55)] = False
    q = p[low]
    g = torch.Generator(q.device).manual_seed(0)
    q = q[torch.randint(len(q), (6000,), generator=g, device=q.device)]
    t = q[torch.randint(len(q), (800, 3), generator=g, device=q.device)]
    n = F.normalize(torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), dim=-1)
    n = torch.where(n[:, 1:2] > 0, -n, n)                               # up is -y in the camera
    d = -(n * t[:, 0]).sum(-1)
    far = q.norm(dim=-1).median()
    votes = ((q @ n.T + d).abs() < 0.008 * far).float().mean(0) * (n[:, 1] < -0.7)
    k = int(votes.argmax())
    in_ = (q @ n[k] + d[k]).abs() < 0.012 * far
    c = q[in_].mean(0)
    up = torch.linalg.svd(q[in_] - c)[2][2]
    up = -up if up[1] > 0 else up
    height = (p - c) @ up
    # One piece, the one in the middle. Its tyres touch the ground, so as little of them as possible is cut off with it.
    import cv2
    for foot in (0.007, 0.012, 0.02):
        m = ok & (height > foot * far) & (z < 4 * z[h // 2, w // 2 - 40: w // 2 + 40].median())
        _, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.cpu().numpy().astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        mid = np.bincount(lab[h // 3: 2 * h // 3, w // 3: 2 * w // 3].ravel(), minlength=len(st)); mid[0] = 0
        x0, y0, bw, bh, _ = st[mid.argmax()]
        if mid.max() > 2000 and x0 > 2 and y0 > 2 and x0 + bw < w - 2 and bw < 0.8 * w:
            break
    else:                                                               # none, or cut off
        return None
    m = torch.as_tensor(lab == mid.argmax(), device=z.device)
    m = -F.max_pool2d(-m[None, None].float(), 3, 1, 1)[0, 0] > 0.5      # its rim belongs half to the background
    # Its own axes: x forward, y left, z up. The camera looks along `into`, and that is where the car faces when it is seen from behind.
    into = F.normalize(ray[h // 2, x0 + bw // 2] - up * (ray[h // 2, x0 + bw // 2] @ up), dim=-1)
    a = np.radians(side)                                                # seen from behind and from its left, it points away and to the left of the picture
    left = torch.linalg.cross(up, into)
    fwd = into * float(np.cos(a)) + left * float(np.sin(a))
    lat = torch.linalg.cross(up, fwd)
    v = torch.stack([(p - c) @ fwd, (p - c) @ lat, height], -1)
    q = v[m]
    size = TALL / float(torch.quantile(q[:, 2][:: max(1, len(q) // 50000)], 0.995))
    v, q = v * size, q * size
    # The painter never hits the angle exactly: turn it until its outline is as tight as possible.
    s, best = q[:: max(1, len(q) // 8000), :2], (1e9, 0.0)
    for b in np.radians(np.arange(-24, 25, 2)) if side % 90 else np.radians(np.arange(-12, 13, 2)):
        r = s @ s.new_tensor([[np.cos(b), np.sin(b)], [-np.sin(b), np.cos(b)]])
        lo, hi = torch.quantile(r, 0.01, 0), torch.quantile(r, 0.99, 0)
        best = min(best, (float((hi - lo).prod()), float(b)))
    r = v.new_tensor([[np.cos(best[1]), np.sin(best[1])], [-np.sin(best[1]), np.cos(best[1])]])
    v[..., :2] = v[..., :2] @ r
    q = v[m]
    lo, hi = torch.quantile(q[:: max(1, len(q) // 50000), :2], 0.01, 0), torch.quantile(q[:: max(1, len(q) // 50000), :2], 0.99, 0)
    long, wide = 4.3, 1.8
    dx = -long / 2 - lo[0] if side < 90 else long / 2 - hi[0] if side > 90 else -(lo[0] + hi[0]) / 2
    dy = wide / 2 - hi[1] if 0 < side < 180 else -(lo[1] + hi[1]) / 2
    v = v + torch.stack([dx, dy, v.new_tensor(-foot * float(far) * size)])
    # Every second pixel becomes a corner of the mesh; no triangle bridges two things at different distances.
    v, col, m, z = v[::2, ::2], pic[::2, ::2].float() / 255, m[::2, ::2], z[::2, ::2]
    idx = torch.arange(m.numel(), device=m.device).view(m.shape)
    a_, b_, c_, d_ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    zs = torch.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]])
    quad = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:] & ((zs.amax(0) - zs.amin(0)) < 0.06 * zs.amin(0))
    tri = torch.cat([torch.stack([a_, c_, b_], -1)[quad], torch.stack([b_, c_, d_], -1)[quad]])
    use, back = torch.unique(tri, return_inverse=True)
    return dict(v=v.reshape(-1, 3)[use].half().cpu().numpy(), col=(col.reshape(-1, 3)[use] * 255).byte().cpu().numpy(), tri=back.int().cpu().numpy(),
                size=[round(float(x), 2) for x in (*(hi - lo), TALL)], turned=round(float(np.degrees(best[1]))))


@torch.no_grad()
def make(painter, lifter, out: Path, many: int = 2, say=print, tries: int = 3) -> list[Path]:
    """Paint and lift `many` cars. Every side is painted with the first one in view, so it is the same car."""
    from PIL import Image
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    same = "The same car as in the picture, same paint, same wheels, same lights. "
    painter.encode([words(k, 45) for k in KINDS[:many]] + [same + words(k, s) for k in KINDS[:many] for s in SIDES if s != 45])
    empty, none, made, rows = torch.full((H, W, 3), 150, dtype=torch.uint8, device="cuda"), torch.zeros(H, W, dtype=torch.bool, device="cuda"), [], []
    for i, kind in enumerate(KINDS[:many]):
        first, got, row = None, {}, []
        for s in SIDES:
            for seed in range(tries):
                pic = painter.paint(empty, none, (same if s != 45 else "") + words(kind, s), seed=100 * i + seed, refs=[first] if first is not None else None, show=False)
                c = cut_out(pic, lifter(pic), s)
                say(f"{kind}, side {s}, try {seed}: " + ("no single whole car" if c is None else f"{c['size'][0]} m long, {c['size'][1]} m wide as seen, turned {c['turned']}, {len(c['tri'])} triangles"))
                if c is not None:
                    break
            row.append(pic.cpu().numpy())
            if c is None:
                continue
            got[s], first = c, pic if first is None else first
        rows.append(np.hstack(row))
        if 45 in got and len(got) >= 4:
            np.savez_compressed(out / f"{i}.npz", sides=np.array(list(got)), **{f"{k}_{s}": np.asarray(c[k]) for s, c in got.items() for k in ("v", "col", "tri")})
            made.append(out / f"{i}.npz")
    Image.fromarray(np.vstack(rows)[::2, ::2]).save(out / "cars.jpg", quality=88)
    return made


class Shape:
    """One painted car in play."""

    def __init__(self, path: Path, device="cuda"):
        d = np.load(path)
        self.sides = {}
        for s in d["sides"].tolist():
            v, col, tri = (torch.as_tensor(d[f"{k}_{s}"].astype(t), device=device) for k, t in (("v", np.float32), ("col", np.float32), ("tri", np.int32)))
            self.sides[s] = (v, col / 255, tri)
            if 0 < s < 180:
                self.sides[-s] = (v * v.new_tensor([1, -1, 1]), col / 255, tri)

    def seen(self, round_: float, was: int | None = None):
        """round_: degrees the eye stands round the car, 0 behind it, positive to its left. was: the side drawn last, kept until another is clearly nearer."""
        off = {s: abs((s - round_ + 180) % 360 - 180) - (12 if s == was else 0) for s in self.sides}
        s = min(off, key=off.get)
        return s, self.sides[s]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from live.gpu import gpu_lock
    from neural.imagine import Painter
    from neural.lift import Lifter
    with gpu_lock():
        print(make(Painter(fast=True), Lifter(), Path(sys.argv[1]) / "cars", int(sys.argv[2]) if len(sys.argv) > 2 else 2, lambda s: print(s, flush=True)))
