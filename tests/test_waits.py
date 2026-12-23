"""How often a new frame makes the program wait for the card, and that the answers are the same as asked one by one (processor only)."""
import sys
import types
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import cpu_card  # noqa: F401
import numpy as np
import torch

from live.actors import Street
from neural.film import Painted, Recall
from neural.memory import look_pose

g, H, W = np.random.default_rng(0), 96, 160; K = np.array([[110.0, 0, 80], [0, 110, 48], [0, 0, 1]])
m = Painted("cpu", 9999); n = 40
for s in range(n):
    p = g.uniform(-30, 30, 2)
    for a in range(0, 360, 90):
        m.add(torch.full((H, W, 3), s, dtype=torch.uint8), torch.full((H, W), 4.0), look_pose((*p, 1.6), a), K, zone=1, spot=s)
rec = Recall(m, None, np.array([[880.0, 0, 640], [0, 880, 352], [0, 0, 1]])); used = []
m.seen_empty = lambda pts, slack=.08, zones=None: used.append(list(m.frames)) or torch.zeros(pts.shape[:2], dtype=torch.bool)
c = look_pose((1.0, 2.0, 1.6), 30); z = torch.full((704, 1280), 5.0); waits = [0]
real = {k: getattr(torch.Tensor, k) for k in ("__float__", "__bool__", "__int__", "item", "cpu", "tolist")}
def count(k): return lambda self, *a, **q: (waits.__setitem__(0, waits[0] + 1), real[k](self, *a, **q))[1]
for k in real: setattr(torch.Tensor, k, count(k))
rec.doubt(z, c, dict(depth=z, known=torch.ones(704, 1280, dtype=torch.bool)), zones=[1]); asked = waits[0]
for k, f in real.items(): setattr(torch.Tensor, k, f)
far = [float((f.c2w[:3, 3] - torch.as_tensor(c)[:3, 3]).norm()) for f in m.frames]
assert [id(f) for f in used[0]] == [id(m.frames[i]) for i in np.argsort(far, kind="stable")[:24]], "the same pictures as before"
assert asked < 12, asked
print(f"{len(m.frames)} painted pictures, {asked} waits for one check: ok")

import live.actors as A
def bare(self, walkers, **k): self.w, self.cars = walkers, []
A.Actors.__init__ = bare                                                # the shapes live on the card
s, made = Street(people=0, cars=0), []
real_ground, A.Ground = A.Ground, lambda v: made.append(1) or real_ground(v)
field = types.SimpleNamespace(voxel_size=.14, occ_threshold=.5, _voxels={(i, j, 0): [1, 1, 0, 0, 1, 0] for i in range(60) for j in range(60)})
for x in (0, 7, 14, 21): s.tend(field, (x, 0), 0.0, wait=True)
assert len(made) == 1, "one map for one street"
field._voxels[99, 99, 3] = [1, 1, 1, 0, 0, 0]; s.tend(field, (30, 0), 0.0, wait=True); assert len(made) == 1, "a single cell is no new place"
field._voxels.update({(i, j, 0): [1, 1, 0, 0, 1, 0] for i in range(60, 64) for j in range(60)}); s.tend(field, (40, 0), 0.0, wait=True); assert len(made) == 2, "a new place, a new map"
print("the map is made at the start, and again only for a new place: ok")
