"""Where the time of a chunk goes, measured in a real walk: `prof=1` in live/play.py. Every part is timed on its own, without what it calls; the card is waited
for before and after each, so a chunk takes a little longer than without. Prints a table for chunks of new places and one for recalled ones."""
from __future__ import annotations

import functools
import time
from collections import defaultdict

import numpy as np


class Prof:
    def __init__(self, wait=None):
        self.wait = wait or (lambda: None)
        self.stack, self.now, self.calls, self.chunks = [], defaultdict(float), defaultdict(int), []

    def part(self, owner, name: str, label: str | None = None):
        """Time every call of owner.name under this label."""
        f, label = getattr(owner, name), label or name

        @functools.wraps(f)
        def timed(*a, **k):
            if not self.stack and label != "chunk":                         # outside a chunk: somebody else's thread, or storing in spare time
                return f(*a, **k)
            self.wait(); t = time.perf_counter()
            if self.stack:
                self.now[self.stack[-1][0]] += t - self.stack[-1][1]
            self.stack.append([label, t]); self.calls[label] += 1
            try:
                return f(*a, **k)
            finally:
                self.wait(); t = time.perf_counter()
                _, since = self.stack.pop(); self.now[label] += t - since
                if self.stack:
                    self.stack[-1][1] = t
        setattr(owner, name, timed)

    def end(self, kind: str):
        """The chunk is finished. kind: "new" or "recalled"."""
        self.chunks.append((kind, dict(self.now), dict(self.calls))); self.now.clear(); self.calls.clear()

    def table(self) -> str:
        out = []
        for kind in dict.fromkeys(k for k, *_ in self.chunks):
            c = [q for q in self.chunks if q[0] == kind][2:] or [q for q in self.chunks if q[0] == kind]
            names = {n for _, t, _ in c for n in t}
            mean = {n: 1000 * float(np.mean([t.get(n, 0.0) for _, t, _ in c])) for n in names}
            out.append(f"{kind}: {len(c)} chunks, {sum(mean.values()):.0f} ms each")
            out += [f"  {ms:6.1f} ms  {n}  ({np.mean([q.get(n, 0) for *_, q in c]):.1f} times)" for n, ms in sorted(mean.items(), key=lambda q: -q[1])]
        return "\n".join(out)


def watch(R, view, wait) -> Prof:
    """Time the parts of the live loop (live/play.py)."""
    p, rec, hint = Prof(wait), view.rec, view.rec.hint
    p.part(view, "step", "chunk")
    for owner, names in ((view.w, "_mend settle _anchor _keep"), (rec, "guide station between shape doubt painted _behind touched store"), (rec.film, "recall seen_empty render"), (hint, "render seen_empty"),
                         (R, "control learn _forward _true"), (R.tae, "encode decode follow")):
        for n in names.split():
            if hasattr(owner, n):
                p.part(owner, n, ("walked pictures: " if owner is rec.film else "painted pictures: " if owner is hint else "") + n)
    for n in "one blend _from _whole painting".split():
        if hasattr(getattr(view, "detail", None), n): p.part(view.detail, n, "after the model: " + n)
    if view.folk: p.part(view.folk, "over", "people and cars")
    if view.air: view.air = _Timed(view.air, p)
    if hasattr(rec.lifter, "model"): rec.lifter = _Timed(rec.lifter, p, "lifter")
    return p


class _Timed:
    """The same for something that is called itself."""

    def __init__(self, f, p, label="wind"):
        self.f = f; self.run = f.__call__; p.part(self, "run", label)

    def __call__(self, *a, **k):
        return self.run(*a, **k)

    def __getattr__(self, n):
        return getattr(self.__dict__["f"], n)
