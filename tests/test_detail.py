"""Detail from the painting on the finished frame (live/detail.py), on made-up pictures: what was smeared comes back where both show the same, and nowhere else.
CUDA_VISIBLE_DEVICES= neural/.venv/bin/python tests/test_detail.py"""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from live.detail import Detail, gauss

torch.manual_seed(0); torch.set_num_threads(8)
H, W = 352, 640; K = torch.tensor([[420., 0, W / 2], [0, 420., H / 2], [0, 0, 1]])
REC = type("R", (), dict(K=K, doors=[]))()
rough = lambda s, n=3: (lambda x: x / x.std())(gauss(torch.randn(1, n, H, W), s))
paint = (0.5 + .10 * rough(12) + .06 * rough(3, 1) + .05 * rough(.7, 1)).clamp(0, 1)
smear = lambda p: gauss(p, 2.2)
u8 = lambda x: (x[0].clamp(0, 1) * 255 + .5).byte().permute(1, 2, 0)
pose = lambda x=0.0: np.array([[1., 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def board(**kw):
    return {"rgb": paint[0].permute(1, 2, 0), "depth": torch.full((H, W), 4.0), "known": torch.ones(H, W, dtype=torch.bool), "sharp": torch.ones(H, W), "src": torch.zeros(H, W), **kw}


fine = lambda a: (lambda g: g - gauss(g, 1.5))((a.permute(2, 0, 1)[None].float() / 255).mean(1, keepdim=True))[..., 30:-30, 30:-30]
like = lambda a, b: float(torch.corrcoef(torch.stack([fine(a).flatten(), fine(b).flatten()]))[0, 1])
run = lambda f, b, who=None, d=None, p=None: (d or Detail(REC)).one(f, b, pose() if p is None else p, who)
f, true = u8(smear(paint)), u8(paint)

# the detail is back, in strength and in place, also under other light
for name, g in (("same light", f), ("darker and bluer", u8(smear(paint) * torch.tensor([.7, .75, .85]).view(1, 3, 1, 1)))):
    r = run(g, board()); s = float(fine(r).std() / fine(true).std()); print(f"{name}: in place {like(g, true):.2f} -> {like(r, true):.2f}, strength {float(fine(g).std() / fine(true).std()):.2f} -> {s:.2f}")
    assert like(r, true) > .95 and .6 < s < 1.3
    assert abs(float(r.float().mean() - g.float().mean())) < 1, "the light stays the frame's"

# a picture that has drifted by three pixels is brought together with the painting: one set of letters, not two
g = torch.roll(smear(paint), 3, -1); r = run(u8(g), board()); print(f"drifted by 3 pixels: in place {like(r, u8(torch.roll(paint, 3, -1))):.2f}, doubled {like(r, true):.2f}")
assert like(r, u8(torch.roll(paint, 3, -1))) > .85

# nothing on people, where nothing is painted, in the sky, where the painting is coarse, where the frame shows something else
at = (slice(100, 250), slice(200, 400)); inner = (slice(115, 235), slice(215, 385))
part = lambda v, x: (lambda t: (t.__setitem__(at, v), t)[1])(x.clone())
other = smear(paint).clone(); other[(..., *at)] = (0.5 + .10 * rough(12) + .06 * rough(3, 1))[(..., *at)]
cases = {"a person": (f, board(), part(.8, torch.zeros(H, W))), "nothing painted": (f, board(known=part(False, board()["known"])), None), "sky": (f, board(depth=part(torch.inf, board()["depth"])), None),
         "a coarse painting": (f, board(sharp=part(.3, board()["sharp"])), None), "made up behind things": (f, board(src=part(-2., board()["src"])), None), "something else": (u8(other), board(), None)}
for name, (g, b, who) in cases.items():
    r = run(g, b, who); there, near = float((r.float() - g.float())[inner].abs().mean()), float((r.float() - g.float())[20:80, 20:180].abs().mean()); print(f"{name}: changed by {there:.2f} there, {near:.2f} beside it")
    assert there < .35 * near and near > 1

# walking: the share does not flicker although the comparison is noisy, and it leaves a person at once
d, w = Detail(REC), []
for k in range(12):
    run(u8(smear(paint) + .02 * rough(5, 1)), board(), None, d, pose(.0)); w.append(d.was[0])
w = torch.stack(w); print(f"share {float(w[-1].mean()):.2f}, moves by {float((w[5:] - w[4:-1]).abs().mean()):.3f} from frame to frame")
assert float((w[5:] - w[4:-1]).abs().mean()) < .03
r = run(f, board(), part(.8, torch.zeros(H, W)), d); assert float((r.float() - f.float())[inner].abs().mean()) < .3, "a person who steps in gets nothing at once"
d.was = d.was[0], pose(3.0); assert d._before(torch.full((1, 1, H, W), 4.0), torch.ones(H, W, dtype=torch.bool), pose()) is None

# a chunk as the game hands it over: pictures the guides had already are used, the others are drawn, and a player who stands still needs one
drawn = []
rec = type("R", (), dict(K=K, doors=[], side=lambda s, p, z, sky: (z, sky, []), painted=lambda s, p, *a, **k: (drawn.append(1), board())[1]))()
ps, x = [pose() for _ in range(6)], f[None].expand(6, -1, -1, -1); r = Detail(rec)(x, ps, state={}, zones=(1,), kept={id(ps[0]): board(), id(ps[3]): board()}, people=lambda k, b: part(.8, torch.zeros(H, W)) if k == 5 else torch.zeros(H, W))
assert r.shape == x.shape and r.dtype == torch.uint8 and len(drawn) == 1 and like(r[2], true) > .95 and float((r[5].float() - f.float())[inner].abs().mean()) < .3
print("ok")
