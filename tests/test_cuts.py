"""What a new place may do without (Walker.cuts), with stand-ins for the model and the pictures (processor only)."""
import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nvdiffrast.torch as dr

if not torch.cuda.is_available():
    dr.RasterizeCudaContext = lambda device=None: types.SimpleNamespace()
from neural.film import Recall, Walker
from neural.memory import look_pose

H, W = 704, 1280


def pic(hold): return dict(rgb=torch.full((H, W, 3), .5), depth=torch.full((H, W), 5.0), known=torch.ones(H, W, dtype=torch.bool), seen=torch.zeros(H, W), hold=hold, paint=(torch.full((H, W, 3), .5), torch.ones(H, W, dtype=torch.bool)))


def chunk(cuts, blank=0.0, turn=0.0, who=0.0):
    """One chunk of a new place. blank: share of the view nobody painted. -> passes, pictures drawn in full, pictures moved over, noise levels"""
    hold = torch.full((H, W), .9); hold[:, : int(W * blank)] = 0.0
    n = dict(station=0, between=0); seen = {}
    def count(k): n[k] += 1; return pic(hold)
    rec = types.SimpleNamespace(faint=False, film=types.SimpleNamespace(frames=[]), doors=[], guide=lambda p, **k: pic(hold), station=lambda p, **k: count("station"), between=lambda p, near: count("between"),
                                side=lambda p, z, s=True: (z, s, []), hint=types.SimpleNamespace(_t=torch.as_tensor))
    tae = types.SimpleNamespace(encode=lambda a, b: torch.zeros(1, 48, 2, 44, 80), decode=lambda z: torch.zeros(8, H, W, 3, dtype=torch.uint8), follow=lambda *a: None)
    R = types.SimpleNamespace(at=8, tae=tae, sig=[1.0], anchor=None, control=lambda p, e=4: None, learn=lambda *a: None)
    def step(z, c, level): seen["level"], seen["sig"] = level, list(R.sig); return z
    R.step = step
    w = Walker(R, rec); w.cuts = set(cuts)
    over = (lambda rgb, depth, p: (rgb, torch.where(torch.arange(W) < 200, who, 0.0).expand(H, W))) if who else None
    poses = [look_pose((.06 * i, 0, 1.6), turn * i) for i in range(11)]
    _, info = w._step(poses[:8], poses[8:], over=over)
    assert info["passes"] == len(seen["sig"])
    return info["passes"], n["station"], n["between"], seen["level"]


assert chunk([])[:3] == (2, 1, 5), "as before without cuts"
assert chunk(["look"])[:3] == (2, 0, 6) and chunk(["look"], turn=2.0)[:3] == (2, 1, 5), "the look ahead is moved over on a straight way only"
assert chunk(["pass"])[0] == 1 and chunk(["pass"], blank=.2)[0] == 2, "one pass only where nearly all is painted"
p, *_, level = chunk(["pass"], blank=.03); assert p == 1 and float(level.max()) <= .625
assert chunk(["pass"], who=.8333)[0] == 2 and chunk(["pass"], who=.55)[0] == 1, "rough figures need the first pass, painted people don't"

K = np.array([[900.0, 0, 640], [0, 900, 352], [0, 0, 1]]); walked = []
hint = types.SimpleNamespace(_t=lambda x: torch.as_tensor(x, dtype=torch.float32), device="cpu", edits={}, sky=types.SimpleNamespace(height=None), frames=[])
rec = Recall.__new__(Recall); rec.hint, rec.K, rec.doors, rec.sure, rec.sky_hold, rec.spare, rec.faint = hint, hint._t(K), [], .35, 0.0, True, False
rec._film = types.SimpleNamespace(recall=lambda *a: walked.append(1) or dict(rgb=torch.zeros(H, W, 3), depth=torch.full((H, W), torch.nan), known=torch.zeros(H, W, dtype=torch.bool), sharp=torch.zeros(H, W)), closest=lambda *a: [], fits=None, frames=[], edits={})
def painted(share):
    known = torch.ones(H, W, dtype=torch.bool); known[:, : int(W * share)] = False
    return lambda *a, **k: dict(rgb=torch.full((H, W, 3), .4), depth=torch.where(known, 5.0, torch.nan), known=known, sharp=torch.where(known, .8, 0.0))
rec.painted = painted(0.0); a = rec.guide(np.eye(4), hold=True); assert not walked and float(a["hold"].mean()) > .75
rec.spare = False; b = rec.guide(np.eye(4), hold=True); assert walked and all(torch.allclose(a[k].float(), b[k].float(), equal_nan=True) for k in ("rgb", "depth", "known", "hold", "seen")), "nothing changes where all is painted"
walked.clear(); rec.spare, rec.painted = True, painted(.1); rec.guide(np.eye(4), hold=True); assert walked, "what is not painted is looked up in the walked pictures"

# A shut door 60 cm away: painted, but blurred. The walked picture behind it is what the model made up a moment ago.
walls = dict(rgb=torch.full((H, W, 3), .4), depth=torch.full((H, W), .6), known=torch.ones(H, W, dtype=torch.bool), sharp=torch.full((H, W), .12), src=torch.zeros(H, W, dtype=torch.int32))
rec.spare, rec.painted = False, lambda *a, **k: {k: v.clone() for k, v in walls.items()}
rec._film.recall = lambda *a: dict(rgb=torch.full((H, W, 3), .9), depth=torch.full((H, W), 8.0), known=torch.ones(H, W, dtype=torch.bool), sharp=torch.ones(H, W))
a = rec.guide(np.eye(4), hold=True); assert float(a["hold"].max()) == 0 and float(a["rgb"].mean()) > .85, "this was the fault: a made-up street in front of the painted door"
rec.faint = True; b = rec.guide(np.eye(4), hold=True); assert abs(float(b["hold"].mean()) - .3) < 1e-3 and abs(float(b["rgb"].mean()) - .4) < 1e-3 and float(b["depth"].max()) < .7
walls["depth"] += 9; c = rec.guide(np.eye(4), hold=True); assert float(c["hold"].max()) == 0, "blurred and far away stays free"
assert float(rec.guide(np.eye(4), hold=True, allow_sky=False)["hold"].min()) > .29, "in a room everything painted keeps its layout"

# An open glass door is seen through, but for its edges.
from neural.film import Door
leaf = [[0, 0, 0], [0, 1.0, 0], [0, 1.0, 2.2], [0, 0, 2.2]]
for glass in (True, False):
    d = Door(dict(key="d", open=True, inside=True, zones=[1], sky=True, leaf=leaf, inner=None, into=[1, 0], glass=glass), hint._t)
    s, v = torch.tensor([.5, .02, .5, .5]), torch.tensor([.5, .5, .01, .99]); assert d.glass == glass and d.pane(s, v).tolist() == [True, False, False, False]
# Right at a painted place the painted pictures win over the walked ones on every visit, but only where they are sharp.
hint.frames = [types.SimpleNamespace(spot=4, zone=1, c2w=torch.eye(4))]
rec._spots, rec.home, at = None, 1.0, lambda x: np.block([[np.eye(3), np.array([[x], [0], [0]])], [np.zeros((1, 3)), np.ones((1, 1))]])
assert rec.at_home(at(.9)) and rec.at_home(at(.9), [1]) and not rec.at_home(at(1.1)) and not rec.at_home(at(.9), [2])
half = torch.arange(W)[None].expand(H, W) < W // 2
walls["sharp"] = torch.where(half, .9, .5); b = rec.guide(np.eye(4), again=True)
assert abs(float(b["rgb"][:, : W // 2 - 8].mean()) - .4) < 1e-3 and float(b["rgb"][:, W // 2 + 8:].mean()) > .89 and "hold" not in b
assert abs(float(b["seen"][:, : W // 2 - 8].mean()) - .9) < 1e-3 and float(b["seen"][:, W // 2 + 8:].mean()) == 1.0
rec.home = 0.0; assert not rec.at_home(at(0))
print("cuts ok, the shut door stays a door, the glass one is seen through")
