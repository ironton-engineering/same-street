"""The people who walk through the street, painted by the engine: one person from five sides in the middle of a step, each picture lifted to its shape.
Nothing is modelled by hand. The other sides and the other half of the stride are the mirror image. In play the picture nearest in side is drawn, its
legs closed or opened to the exact moment, and the video model paints over it.

python -m live.people_shop <street folder> [people]      -> <street>/people/<n>.npz and people.jpg"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neural.memory import pixel_rays

H, W = 896, 512
#        how far round the camera stands, seen from the person: 0 behind, 90 at their left, 180 in front, -90 at their right
SIDES = {45: "walking away from the camera and towards the left edge of the picture, seen from behind and from their left side",
         90: "walking towards the left edge of the picture, seen exactly from the side", 0: "walking straight away from the camera, seen from behind",
         135: "walking towards the camera and towards the left edge of the picture, seen from the front and from their left side", 180: "walking straight towards the camera, seen from the front",
         -45: "walking away from the camera and towards the right edge of the picture, seen from behind and from their right side",
         -90: "walking towards the right edge of the picture, seen exactly from the side",
         -135: "walking towards the camera and towards the right edge of the picture, seen from the front and from their right side"}
STEP = ("Caught in the middle of a long step: the left leg{} is stretched forward and its heel just touches the ground, the right leg{} is stretched far back and stands on its toes. "
        "The right arm swings forward, the left arm swings back.")
PASS = ("Caught between two steps: the left leg{} stands straight under the body, the right leg{} swings past it, knee bent, foot just off the ground. Both arms hang down beside the body.")
FOLK = [("woman of about thirty", 1.68), ("man of about fifty", 1.78), ("man of about twenty-five", 1.80), ("woman of about sixty", 1.62), ("woman of about forty-five", 1.70), ("elderly man", 1.73)]
DRY = ["plain teal T-shirt and dark blue jeans, white trainers", "checked blue shirt and grey trousers, brown shoes", "dark red polo shirt and dark trousers, black trainers",
       "green blouse and beige trousers, flat shoes", "striped navy top and black trousers, trainers", "dark grey shirt and brown trousers, brown shoes"]
WET = ["dark green rain jacket and dark blue jeans, ankle boots", "navy raincoat and grey trousers, black shoes", "dark red hooded jacket and black jeans, trainers",
       "brown wool coat and dark trousers, flat boots", "blue anorak and black trousers, trainers", "grey overcoat and brown trousers, brown shoes"]
SCENE = ("One single person, the whole body from the top of the head to the soles of both shoes is in the middle of the picture and nothing is cut off. They walk alone on wide, empty, light grey asphalt "
         "under a plain pale sky, soft light, soft shadow right below them. Eye level, 40 degree lens, sharp. Empty hands, no bag, no writing, no other people. Unedited documentary photograph.")
STRIDE, OPEN = 1.42, 0.68       # metres one full stride covers, and between the feet when the legs are widest apart


def words(who: int, side: int, pose: str, scene: str = "") -> str:
    wet = re.search(r"\b(rain|rainy|wet|drizzle|snow|cold)\b", scene, re.I) is not None
    near, far = (", the one nearer to the camera,", "") if side > 0 else ("", ", the one nearer to the camera,") if side < 0 else ("", "")
    return f"An ordinary {FOLK[who][0]} in {(WET if wet else DRY)[who]}, {SIDES[side]}. {(STEP if pose == 'step' else PASS).format(near, far)} {SCENE}"


def ground(p, ok, seed: int = 0):
    """The plane most of the lower part of the picture lies in: up (unit vector), a point on it, and how far away it is."""
    low = ok.clone(); low[: int(ok.shape[0] * 0.55)] = False
    q = p[low]
    g = torch.Generator(q.device).manual_seed(seed)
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
    return (-up if up[1] > 0 else up), c, float(far)


def feet(v):
    """Where the two feet are, front one first, and how high each is: two groups of the lowest points. None if there are not two."""
    q = v[v[:, 2] < 0.16]
    if len(q) < 40:
        return None
    # start from the two points furthest apart
    a = q[(q[:, :2] - q[:, :2].mean(0)).norm(dim=-1).argmax()]; b = q[(q[:, :2] - a[:2]).norm(dim=-1).argmax()]
    c = torch.stack([a, b])
    for _ in range(12):
        near = (q[:, None, :2] - c[None, :, :2]).norm(dim=-1).argmin(1)
        if near.min() == near.max():
            return None
        c = torch.stack([q[near == i].mean(0) for i in (0, 1)])
    if min(int((near == i).sum()) for i in (0, 1)) < 0.08 * len(q):
        return None
    return c if c[0, 0] > c[1, 0] else c.flip(0)


def cut_out(pic, lift: dict, side: int, tall: float, pose: str):
    """The person in one picture, standing at the origin and facing +x, in metres: points, colours, triangles, how far the feet are apart, and which leg leads.
    A text saying why, if there is no whole person in it."""
    import cv2
    z, K = lift["depth"].float(), lift["K"]
    h, w = z.shape
    ray = pixel_rays(K, h, w)
    p = ray * torch.where(torch.isfinite(z), z, 0.0)[..., None]
    ok = torch.isfinite(z) & (z > 0.1)
    up, c, far = ground(p, ok)
    height = (p - c) @ up
    mid = z[h // 4: h // 2, int(w * .42): int(w * .58)]                  # the one in the middle, and nothing behind: haze above the horizon, or uneven ground
    mid = mid[torch.isfinite(mid)]
    if len(mid) < 500:
        return "nobody in the middle"
    body = float(torch.quantile(mid, 0.2)); body = mid[(mid - body).abs() < 0.2 * body].median()
    ok &= (z - body).abs() < 0.25 * body
    for foot in (0.004, 0.007, 0.012):                                  # one piece, the one in the middle, as little as possible of the soles cut off
        m = ok & (height > foot * far)
        _, lab, st, _ = cv2.connectedComponentsWithStats(m.cpu().numpy().astype(np.uint8))
        mid = np.bincount(lab[h // 4: 3 * h // 4, w // 3: 2 * w // 3].ravel(), minlength=len(st)); mid[0] = 0
        x0, y0, bw, bh, _ = st[mid.argmax()]
        if mid.max() > 2000 and x0 > 2 and y0 > 2 and x0 + bw < w - 2 and y0 + bh < h - 2 and bh > 1.3 * bw:
            break
    else:
        return "no single whole person"
    m = torch.as_tensor(lab == mid.argmax(), device=z.device)
    m = -F.max_pool2d(-m[None, None].float(), 3, 1, 1)[0, 0] > 0.5      # the rim belongs half to the background
    into = F.normalize(ray[h // 2, x0 + bw // 2] - up * (ray[h // 2, x0 + bw // 2] @ up), dim=-1)
    a = np.radians(side)                                                # seen from behind and from its left, it points away and to the left of the picture
    fwd = into * float(np.cos(a)) + torch.linalg.cross(up, into) * float(np.sin(a))
    v = torch.stack([(p - c) @ fwd, (p - c) @ torch.linalg.cross(up, fwd), height], -1)
    thin = lambda q: q[:: max(1, len(q) // 50000)]
    v = v * (tall / float(torch.quantile(thin(v[m])[:, 2], 0.998)))
    trunk = m & (v[..., 2] > 0.52 * tall) & (v[..., 2] < 0.95 * tall)
    if trunk.sum() < 500:
        return "no upper body"
    # Only the front of the body is seen: its middle lies half a body (12 cm) further away.
    away = v.new_tensor([np.cos(a), -np.sin(a), 0.0])
    v = v - v.new_tensor([*torch.quantile(thin(v[trunk])[:, :2], 0.5, 0).tolist(), 0.0]) - 0.10 * away * v.new_tensor([1, 1, 0])
    apart, lead, turned, pair = 0.0, "left", 0.0, feet(thin(v[m]))
    if pair is not None:
        d = pair[0] - pair[1]
        apart, lead = float(d[0]), "left" if d[1] > 0 else "right"
        if pose == "step" and abs(side) not in (0, 180) and apart > 0.3:           # the feet stand on the line walked along, a hand's width to its sides
            line = np.degrees(np.arctan2(float(d[1]) - (0.12 if lead == "left" else -0.12), apart))
            turned = float(np.clip(line, -25, 25)); b = np.radians(-turned)
            v[..., :2] = v[..., :2] @ v.new_tensor([[np.cos(b), np.sin(b)], [-np.sin(b), np.cos(b)]])
            apart = float((lambda q: q[0, 0] - q[1, 0])(q)) if (q := feet(thin(v[m]))) is not None else apart
    if pose == "step" and apart < 0.34 and abs(side) not in (0, 180):           # from straight ahead or behind one hardly sees it
        return f"feet only {apart:.2f} m apart"
    if pose == "pass" and apart > 0.45:
        return f"feet {apart:.2f} m apart, no moment between two steps"
    low = float(torch.quantile(thin(v[m])[:, 2], 0.002)); v = v - v.new_tensor([0, 0, low])             # the soles that went with the ground
    v, col, m, z = v[::2, ::2], pic[::2, ::2].float() / 255, m[::2, ::2], z[::2, ::2]
    idx = torch.arange(m.numel(), device=m.device).view(m.shape)
    a_, b_, c_, d_ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    zs = torch.stack([z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]])
    quad = m[:-1, :-1] & m[:-1, 1:] & m[1:, :-1] & m[1:, 1:] & ((zs.amax(0) - zs.amin(0)) < 0.02 * zs.amin(0))      # nothing hangs between one leg and the other
    tri = torch.cat([torch.stack([a_, c_, b_], -1)[quad], torch.stack([b_, c_, d_], -1)[quad]])
    if len(tri) < 1000:
        return "torn to pieces"
    use, back = torch.unique(tri, return_inverse=True)
    return dict(v=v.reshape(-1, 3)[use].half().cpu().numpy(), col=(col.reshape(-1, 3)[use] * 255).byte().cpu().numpy(), tri=back.int().cpu().numpy(), apart=round(apart, 2), lead=lead, turned=round(turned))


def mirrored(c: dict) -> dict:
    return dict(c, v=c["v"] * np.array([1, -1, 1], c["v"].dtype), lead="right" if c["lead"] == "left" else "left")


VIEWS = {45: None, 180: 45, 135: 180, 90: 45, 0: 45}            # the sides painted, and the picture shown to the painter for it: from one of the back it paints no face


@torch.no_grad()
def make(painter, lifter, out: Path, many: int = 6, scene: str = "", say=print, tries: int = 4) -> list[Path]:
    """Paint and lift `many` people. Every picture is painted with an earlier one in view, so it is the same person. The painter lets nearly everybody walk to
    the left, whatever it is told, so the right sides are the left ones in a mirror. Only the long step is painted: `Person.seen` closes the legs, and
    of a picture with closed legs nobody can measure which way it faces."""
    from PIL import Image
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    same = "The same person as in the picture, same face, same hair, same clothes, same shoes. "
    painter.encode([(same if ref is not None else "") + words(i, s, "step", scene) for i in range(many) for s, ref in VIEWS.items()])
    empty, none, made, rows = torch.full((H, W, 3), 150, dtype=torch.uint8, device="cuda"), torch.zeros(H, W, dtype=torch.bool, device="cuda"), [], []
    for i, (who, tall) in enumerate(FOLK[:many]):
        pics, got, row = {}, {}, []
        for s, ref in VIEWS.items():
            ref = pics.get(ref, pics.get(45))
            for seed in range(tries):
                pic = painter.paint(empty, none, (same if s != 45 else "") + words(i, s, "step", scene), seed=100 * i + seed, refs=None if s == 45 else [ref], show=False)
                c = cut_out(pic, lifter(pic), s, tall, "step")
                say(f"{who}, side {s}, try {seed}: " + (c if isinstance(c, str) else f"feet {c['apart']} m apart, {c['lead']} leads, turned {c['turned']}, {len(c['tri'])} triangles"))
                if not isinstance(c, str):
                    break
            row.append(pic.cpu().numpy())
            if isinstance(c, str):
                if s == 45: break                                       # nobody to compare the others with
                row[-1] = row[-1] // 3
                continue
            pics[s], got[s, "step"] = pic, c
            if s not in (0, 180): got[-s, "step"] = mirrored(c)
        rows.append(np.hstack(row + [np.zeros((H, W, 3), np.uint8)] * (len(VIEWS) - len(row))))
        if save(out / f"{i}.npz", got, tall):
            made.append(out / f"{i}.npz")
        else:
            say(f"{who}: only sides {[s for s, _ in got]}, left out")
    Image.fromarray(np.vstack(rows)[::4, ::4]).save(out / "people.jpg", quality=88)
    return made


def save(path: Path, got: dict, tall: float) -> bool:
    """got: {(side, pose): cut_out}. A person needs a picture from the front, one from behind and one from the side; a missing side is drawn from its neighbour."""
    sides = {abs(s) for s, p in got if p == "step"}
    if not sides & {135, 180} or not sides & {0, 45} or len(sides) < 3:
        return False
    keys = list(got)
    np.savez_compressed(path, sides=np.array([s for s, _ in keys]), step=np.array([p == "step" for _, p in keys]), apart=np.array([got[k]["apart"] for k in keys]), tall=tall,
                        **{f"{f}_{i}": np.asarray(got[k][f]) for i, k in enumerate(keys) for f in ("v", "col", "tri")})
    return True


class Person:
    """One painted person in play."""

    def __init__(self, path: Path, device="cuda"):
        d = np.load(path)
        self.tall, self.views = float(d["tall"]), {True: {}, False: {}}
        for i, (s, step, apart) in enumerate(zip(d["sides"].tolist(), d["step"].tolist(), d["apart"].tolist())):
            v, col, tri = (torch.as_tensor(d[f"{k}_{i}"].astype(t), device=device) for k, t in (("v", np.float32), ("col", np.float32), ("tri", np.int32)))
            self.views[step][s] = (v, col / 255, tri, self._hang(v), max(apart, 0.2))

    def _hang(self, v):
        """(how much a point goes with its leg: 0 at the hip, 1 at the sole; which leg: +1 the front one, -1 the back one; +1 the left one, -1 the right one)"""
        hip = 0.50 * self.tall
        down = ((hip - v[:, 2]) / hip).clamp(0, 1)
        # A leg is as far from the middle as it hangs down, so the line between front and back is soft at the hip and hard at the feet.
        return down, (v[:, 0] / (0.02 + 0.10 * (1 - down))).clamp(-1, 1), (v[:, 1] / 0.05).clamp(-1, 1)

    def seen(self, round_: float, w: float, was=None):
        """round_: degrees the eye stands round the person, 0 behind, positive to their left. w: the moment of the stride, a full one is 2 pi: the right foot is
        furthest in front at pi/2, the left one at 3 pi/2. was: the side drawn last, kept until another is clearly nearer.
        -> side, (points, colours, triangles)"""
        w = w % (2 * np.pi)
        step = abs(np.sin(w)) > 0.42 or not self.views[False]           # in the long step both legs are in the picture, so it serves until they nearly meet
        k = (1 if w < np.pi else 3) if step else (2 if np.cos(w) < 0 else 0)
        other = k in (1, 2)                                             # painted with the left leg in front, and standing on the left leg; the rest is seen in a mirror
        views, want = self.views[step], -round_ if other else round_
        keep = None if was is None else -was if other else was
        off = {s: abs((s - want + 180) % 360 - 180) - (12 if keep is not None and (s - keep) % 360 == 0 else 0) for s in views}
        s = min(off, key=off.get)
        v, col, tri, (down, front, left), apart = views[s]
        open_ = OPEN * abs(np.sin(w))
        if step:                                                        # close the legs like scissors
            x = v[:, 0] + down * front * (open_ - apart) / 2
        else:                                                           # the standing leg goes back while the other comes forward
            x = v[:, 0] - down * left * (np.sin(w) if k == 0 else -np.sin(w)) * OPEN / 2
        v = torch.stack([x, -v[:, 1] if other else v[:, 1], v[:, 2]], -1)
        return (-s if other else s), (v, col, tri)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from live.gpu import gpu_lock
    from neural.imagine import Painter
    from neural.lift import Lifter
    street = Path(sys.argv[1]); text = next((p.read_text() for p in (street / "scene.txt", street.parent / "scene.txt") if p.exists()), "")
    with gpu_lock():
        print(make(Painter(fast=True), Lifter(), street / "people", int(sys.argv[2]) if len(sys.argv) > 2 else 6, text, lambda s: print(s, flush=True)))
