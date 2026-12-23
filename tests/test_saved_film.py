"""A saved film comes back as it was (processor only).  tests/test_saved_film.py [<save folder of a real walk>]: that world is loaded too, the way the game does it"""
import resource
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neural.memory as M

if not torch.cuda.is_available():
    M.dr.RasterizeCudaContext = lambda device=None: types.SimpleNamespace()        # loading does not draw
from neural.film import Film, Painted

f = Film("cpu"); K = np.array([[60.0, 0, 48], [0, 60, 32], [0, 0, 1]]); g = torch.Generator().manual_seed(0)
for i in range(3):
    c = np.eye(4); c[0, 3] = i
    f.add((torch.rand(64, 96, 3, generator=g) * 255).to(torch.uint8), torch.full((64, 96), 3.0 + i), c, K, prompt=f"p{i}", state={"door:1": "open"}, zone=None if i else 5)
f.invalidate(((0, 0, 0), (1, 1, 1)), "door:1")
with tempfile.TemporaryDirectory() as d:
    f.save(Path(d) / "film"); b = Film.load(Path(d) / "film", device="cpu")
assert len(b.frames) == 3 and len(b._poses) == 3 and b.edits.keys() == f.edits.keys()
for p, q in zip(f.frames, b.frames):
    assert torch.equal(p.rgb, q.rgb) and torch.allclose(p.depth, q.depth) and torch.allclose(p.c2w, q.c2w) and (p.zone, p.prompt, p.state) == (q.zone, q.prompt, q.state)
assert b.closest(np.eye(4), {"door:1": "open"}) == f.closest(np.eye(4), {"door:1": "open"})
print("a saved film comes back: ok")

if len(sys.argv) > 1:
    from world.emergent import EmergentWorld
    t = time.time(); w = EmergentWorld.load(Path(sys.argv[1]), device="cpu", memory_cls=Painted)
    print(f"{len(w.memory.frames)} painted, {len(w.film.frames)} walked pictures, {len(w.affordances.items)} doors {dict(w.state)}, player at {np.round(w.player.pos, 2)}; "
          f"{time.time() - t:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB")
    for x in range(24): w.step(dict(forward=1, yaw_delta=0.0, interact=False), 1 / 24)
    print("one second forward: now at", np.round(w.player.pos, 2))
