"""The painting on the screen (live/direct.py), on made-up pictures: shown where it is painted, the model's frame everywhere else, memory untouched, a soft way over.
CUDA_VISIBLE_DEVICES= neural/.venv/bin/python tests/test_direct.py"""
import contextlib
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from live.detail import gauss
from live.direct import OVER, Direct

torch.manual_seed(0); torch.set_num_threads(8)
H, W = 352, 640; K = torch.tensor([[420., 0, W / 2], [0, 420., H / 2], [0, 0, 1]])
rough = lambda s, n=3: (lambda x: x / x.std())(gauss(torch.randn(1, n, H, W), s))
img = lambda seed: (torch.manual_seed(seed), (0.5 + .10 * rough(4, 1) + .06 * rough(2, 1)).expand(1, 3, -1, -1).clamp(0, 1)[0].permute(1, 2, 0))[1]
PAINT = {0: img(1), 1: img(2)}; u8 = lambda x: (x.clamp(0, 1) * 255 + .5).byte()
look = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])                  # level, along +y
pose = lambda x=0.0: np.block([[look, np.array([[x], [0], [1.65]])], [np.zeros((1, 3)), np.ones((1, 1))]])
frame = lambda s, x: type("F", (), dict(spot=s, zone=1, c2w=torch.tensor(pose(x), dtype=torch.float32)))()


class Hint:
    frames, lock, sky, _only = [frame(0, 0.0), frame(1, 8.0)], contextlib.nullcontext(), type("S", (), dict(height=None))(), None
    _t = staticmethod(lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32))
    seen_empty = staticmethod(lambda pts, zones=None: torch.zeros(pts.shape[:2], dtype=torch.bool))
    def render(self, p, *a): return board(PAINT[self._only])


def board(rgb, **kw): return {"rgb": rgb.clone(), "depth": torch.full((H, W), 6.0), "known": torch.ones(H, W, dtype=torch.bool), "sharp": torch.ones(H, W), "src": torch.zeros(H, W, dtype=torch.int32), **kw}


class Rec:
    doors, hint = [], Hint()
    def __init__(self): self.K, self.kw = K, {}
    def side(self, p, z, sky): return z, sky, []
    def painted(self, p, *a, **k): return board(PAINT[0 if p[0, 3] < 4.001 else 1], **self.kw)


model = u8(gauss((PAINT[0] * torch.tensor([1.1, 1.0, .9])).permute(2, 0, 1)[None], 2.5)[0].permute(1, 2, 0)); frames = model[None].expand(4, -1, -1, -1); run = lambda d, ps, f=frames, **k: d(f, ps, state={}, zones=(1,), allow_sky=False, **k)
near = lambda a, b, at=(slice(20, -20), slice(20, -20)): float((a.float() - b.float())[at].abs().mean())

TINT = torch.tensor([1.1, 1.0, .9]); paint = lambda s: u8(PAINT[s] * TINT); others = {s: u8(gauss((PAINT[s] * TINT).permute(2, 0, 1)[None], 2.5)[0].permute(1, 2, 0)) for s in PAINT}
rec = Rec(); was = model.clone(); r = run(Direct(rec), [pose()] * 4); print(f"painted everywhere: {near(r[3], paint(0)):.2f} from the painting in the frame's light, the model's frame was {near(model, paint(0)):.2f}")
assert near(r[3], paint(0)) < 1 and torch.equal(model, was), "the model's own frame, which memory keeps, stays as it is"

at, inner, half, beside = (slice(100, 250), slice(200, 400)), (slice(125, 225), slice(225, 375)), lambda v, x: (lambda t: (t.__setitem__(at, v), t)[1])(x.clone()), (slice(20, 60), slice(20, -20))
other = model.clone(); other[at] = u8(PAINT[1] * torch.tensor([.5, .8, 1.4]))[at]           # the frame shows something else there than the painting
cases = {"a wide hole": (dict(known=half(False, board(PAINT[0])["known"])), model, None), "stretched": (dict(sharp=half(.03, torch.ones(H, W))), model, None), "guessed behind things": (dict(src=half(-2, torch.zeros(H, W, dtype=torch.int32))), model, None),
         "a person": ({}, model, lambda k, b: half(.8, torch.zeros(H, W))), "a contradiction": ({}, other, None)}
for name, (kw, f, who) in cases.items():
    rec = Rec(); rec.kw = kw; r = run(Direct(rec), [pose()] * 4, f[None].expand(4, -1, -1, -1), people=who); print(f"{name}: {near(r[3], f, inner):.2f} from the model's frame there, {near(r[3], paint(0), beside):.2f} from the painting beside it"); assert near(r[3], f, inner) < 1 and near(r[3], paint(0), beside) < 1.5
rec = Rec(); known = torch.ones(H, W, dtype=torch.bool); known[:, 300:308] = False; rec.kw = dict(known=known); r = run(Direct(rec), [pose()] * 4); assert near(r[3], paint(0), (slice(20, -20), slice(320, -20))) < 1
line = float((r[3][20:-20, 300:308].float() - model[20:-20, 300:308].float()).abs().mean()); print(f"a gap of 8 pixels is filled from beside it, {line:.1f} from the model's frame"); assert line > 3

# a frame that hangs 40 pixels behind in a turn: a person in it goes back to where the figure is, and the painting stays where it belongs
d = Direct(Rec()); late = torch.roll(model, 40, 1); r = run(d, [pose()] * 4, late[None].expand(4, -1, -1, -1), people=lambda k, b: half(.8, torch.zeros(H, W))); inside = (slice(40, -40), slice(60, -60))
print(f"40 pixels behind: pushed by {d.pushed}, {near(r[3], paint(0), beside):.2f} from the painting, {near(r[3], model, inner):.2f} from the model's frame at the person"); assert abs(d.pushed[0] - 40) < 2 and abs(d.pushed[1]) < 2 and near(r[3], paint(0), (slice(20, 60), slice(60, -60))) < 1.5 and near(r[3], model, inner) < 4

# over to the next place: nothing jumps, and nobody goes to and fro at the border. Both places agree with the frame here, so only the fine things change
base = PAINT[0] * 0 + gauss(PAINT[0].permute(2, 0, 1)[None], 12)[0].permute(1, 2, 0); PAINT[1] = (base + PAINT[1] - gauss(PAINT[1].permute(2, 0, 1)[None], 12)[0].permute(1, 2, 0)).clamp(0, 1); both = u8(base * TINT)[None].expand(4, -1, -1, -1)
rec, way = Rec(), [pose(3.0 + .1 * k) for k in range(40)]; d = Direct(rec); out = torch.cat([run(d, way[i:i + 4], both) for i in range(0, 40, 4)])
step = [near(a, b) for a, b in zip(out, out[1:])]; whole = near(paint(0), paint(1)); print(f"next place: the two differ by {whole:.1f}, the largest step is {max(step):.1f}, {sum(s > .3 for s in step)} frames long, painting on {100 * min(d.share):.0f} to {100 * max(d.share):.0f}%"); assert max(step) < .2 * whole and min(d.share) > .8
d = Direct(Rec()); places = []
for k in range(30): run(d, [pose(4 + .15 * (-1) ** k)], frames[:1]); places.append(d.place)
assert len(set(places)) == 1, "standing on the border it stays with one place"
r = run(d, [pose(30.0)] * 4); assert d.place == 1 and d.old is None, "set down somewhere else is a cut"
print("ok")
