"""Cutting a person out of a picture and making them walk, checked on a figure whose pose is known (processor only).  tests/test_people_shop.py [picture to draw]
The figure here is only a yardstick for this test; the people in the game are painted by the engine."""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nvdiffrast.torch as dr

if not torch.cuda.is_available():
    dr.RasterizeCudaContext = lambda device=None: types.SimpleNamespace()
from live import people_shop as S
from live.actors import Actors, Walker

torch.set_num_threads(6)
TALL = 1.75


def spread(v, tri, n, g):
    """n triangles picked by their area."""
    return torch.multinomial(torch.linalg.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]).norm(dim=-1), n, replacement=True, generator=g)


def figure(w):
    """Points and colours of the yardstick at one moment of the stride, facing +x."""
    q = Walker([(0, 0), (1000, 0)], seed=3); q.speed, q.offset, q.size = 1.0, w * 1.42 / (2 * np.pi) + 1.42 * 20, 1.0
    a = Actors([q], device="cpu"); v, _, c, tri = a._people(0.0); v = v - v.new_tensor([q.offset, 0, 0]); tri = tri.long()
    g = torch.Generator().manual_seed(0); t = tri[spread(v, tri, 900000, g)]; r = torch.rand(len(t), 2, generator=g); r = torch.where(r.sum(1, keepdim=True) > 1, 1 - r, r)
    v = v * (TALL / float(v[:, 2].max()))
    return v[t[:, 0]] + (v[t[:, 1]] - v[t[:, 0]]) * r[:, :1] + (v[t[:, 2]] - v[t[:, 0]]) * r[:, 1:], c[t[:, 0]]


def picture(p, c, side, away=4.5, eye=1.4):
    """What a camera sees that stands `side` degrees round the person. -> picture, depth and lens as the lifter gives them"""
    H, W, f = S.H, S.W, 1100.0
    a = np.radians(side); into = torch.tensor([np.cos(a), -np.sin(a), 0.0], dtype=torch.float32); right = torch.tensor([-np.sin(a), -np.cos(a), 0.0], dtype=torch.float32); down = torch.tensor([0, 0, -1.0])
    d = p - (torch.tensor([0, 0, eye]) - into * away)
    z, x, y = d @ into, d @ right, d @ down
    cy = H / 2 - 100
    u, v = (x / z * f + W / 2).round().long(), (y / z * f + cy).round().long()
    row = torch.arange(H)[:, None].expand(H, W).float() - cy
    depth = torch.where(row > 6, eye * f / row.clamp(min=1), torch.inf).clone(); pic = torch.where(row[..., None] > 6, 170.0, 215.0).expand(H, W, 3).clone()
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H); far = z[ok].argsort(descending=True); u, v, z, c = u[ok][far], v[ok][far], z[ok][far], c[ok][far]
    first = torch.full((H * W,), torch.inf).scatter_reduce(0, v * W + u, z, "amin").view(H, W); hit = torch.isfinite(first) & (first < depth)
    near = z <= first[v, u] + 1e-4; col = torch.zeros(H, W, 3); col[v[near], u[near]] = c[near] * 255
    depth[hit], pic[hit] = first[hit], col[hit]
    return pic.byte(), dict(depth=depth * 1.7, K=torch.tensor([[f, 0, W / 2], [0, f, cy], [0, 0, 1]]))           # 1.7: the lifter does not know the true size


got, wrong = {}, []
for pose, w in (("step", 1.5 * np.pi), ("pass", 0.0)):                  # the left leg in front; standing on the left leg
    p, c = figure(w)
    for s in S.SIDES:
        q = S.cut_out(*picture(p, c, s), s, TALL, pose)
        if isinstance(q, str): wrong.append((s, pose, q)); continue
        v = q["v"].astype(np.float32); size = v.max(0) - v.min(0)
        print(f"{pose} side {s:4d}: {size[2]:.2f} m tall, feet {q['apart']:.2f} apart, {q['lead']} leads, turned {q['turned']}, middle {np.median(v[v[:, 2] > 1, :2], 0).round(2)}, {len(q['tri'])} triangles")
        if abs(size[2] - TALL) > 0.06 or pose == "step" and q["lead"] != "left" or abs(q["turned"]) > 8: wrong.append((s, pose, "measured wrongly"))
        got[s, pose] = q
assert not wrong, wrong
p, c = figure(0.5 * np.pi)                                              # the painter mixed up left and right
assert S.cut_out(*picture(p, c, 90), 90, TALL, "step")["lead"] == "right"
p, c = figure(0.0)
assert isinstance(S.cut_out(*picture(p, c, 90), 90, TALL, "step"), str), "standing still is no long step"

with tempfile.TemporaryDirectory() as d:
    assert S.save(Path(d) / "0.npz", got, TALL); who = S.Person(Path(d) / "0.npz", device="cpu")
true = 2 * 0.90 * np.sin(0.42)
for round_ in (0, 30, 90, -90, 160, -140):
    side, before = None, None
    for w in np.linspace(0, 2 * np.pi, 33)[:-1]:
        side, (v, col, tri) = who.seen(round_, w, side)
        assert torch.isfinite(v).all() and int(tri.max()) < len(v) and abs((side - round_ + 180) % 360 - 180) <= 36, (round_, w, side)
        low = v[v[:, 2] < 0.12, 0]; wide = float(low.max() - low.min())      # with the length of the shoes
        if abs(round_) == 90: assert -0.32 < wide - 0.24 - S.OPEN * abs(np.sin(w)) < 0.16, (round_, round(w, 2), wide)       # one foot hides the other when they pass
print("walks: feet open and close with the stride, seen from the right side: ok")

a = Actors([Walker([(0, 0), (20, 0)], seed=0, offset=3.0)], device="cpu", folk=[who])
v, n, col, tri, wish = a._mesh(0.0, np.array([3.0, 6.0, 1.6]))
assert abs(float(v[:, 0].mean()) - 3.0) < 0.2 and abs(float(v[:, 1].mean())) < 0.2 and abs(float(wish.max()) - a.alive) < 1e-4 and a.w[0].side == 90
light = (.42 + .62 * (n @ a.sun).clamp(min=0) + .12 * n[:, 2]); assert float((light - 1).abs().max()) < 1e-3, "their painted light must stay as it is"
print("stands on its way, turned to it, in its own light: ok")

if len(sys.argv) > 1:
    from PIL import Image
    rows = []
    for round_ in (90, 40, 180):
        row, side = [], None
        for w in np.linspace(0, 2 * np.pi, 9)[:-1]:
            side, (v, col, tri) = who.seen(round_, w, side); t = tri.long(); g = torch.Generator().manual_seed(0); t = t[spread(v, t, 400000, g)]; r = torch.rand(len(t), 2, generator=g); r = torch.where(r.sum(1, keepdim=True) > 1, 1 - r, r)
            row.append(picture(v[t[:, 0]] + (v[t[:, 1]] - v[t[:, 0]]) * r[:, :1] + (v[t[:, 2]] - v[t[:, 0]]) * r[:, 1:], col[t[:, 0]], round_)[0][150:850, 60:-60].numpy())
        rows.append(np.hstack(row))
    im = Image.fromarray(np.vstack(rows)); im.thumbnail((1500, 1500)); im.save(sys.argv[1], quality=85)
