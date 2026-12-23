"""The parts of a chunk add up to the chunk (processor only)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live.prof import Prof, _Timed


class A:
    def step(self): time.sleep(.02); self.look(); self.look(); return 5
    def look(self): time.sleep(.01); self.deep()
    def deep(self): time.sleep(.01)


a, p = A(), Prof(); p.part(a, "step", "chunk"); p.part(a, "look"); p.part(a, "deep"); a.look()
for _ in range(4): assert a.step() == 5; p.end("new")
t = {k: v for k, v in p.chunks[-1][1].items()}
assert abs(t["chunk"] - .02) < .006 and abs(t["look"] - .02) < .006 and abs(t["deep"] - .02) < .006 and p.chunks[-1][2] == {"chunk": 1, "look": 2, "deep": 2}, t
f = _Timed(lambda x: x + 1, p); assert f(1) == 2
print(p.table()); print("prof ok")
