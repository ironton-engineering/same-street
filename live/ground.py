"""Where one can walk, read from the walls and floors the engine found in its own pictures. No path is ever typed in.

Ground(field)          a map of 25 cm squares: floor seen there, something in the way, distance to the nearest thing in the way
  .way(a, b)           shortest way for a body, around everything
  .strolls(n, near)    ways for passers-by: long, close to the walls but not touching them
  .lane(near)          the widest straight way through, for cars; None if there is none
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt, gaussian_filter, label

CELL = 0.25


class Ground:
    def __init__(self, field, body: float = 0.30, floor: float = 0.0):
        solid, seen, high, v = set(), set(), {}, field.voxel_size
        for (i, j, k), c in field._voxels.items():
            if c[0] < field.occ_threshold:
                continue
            up = c[4] / max(math.sqrt(c[2] ** 2 + c[3] ** 2 + c[4] ** 2), 1e-6)
            x, y, z = (i + .5) * v, (j + .5) * v, (k + .5) * v
            q = (math.floor(x / CELL), math.floor(y / CELL))
            if up > 0.78 and abs(z - floor) < 0.45:
                seen.add(q)
                high.setdefault(q, []).append(c[5] / max(c[1], 1.0) if len(c) > 5 else z)
            elif 0.32 < z - floor < 1.65 and up <= 0.78:
                solid.add(q)
        every = np.array(list(solid | seen) or [(0, 0)])
        self.lo = every.min(0) - 4
        size = every.max(0) - self.lo + 5
        self.seen, self.solid = np.zeros(size, bool), np.zeros(size, bool)
        for g, s in ((self.seen, seen), (self.solid, solid)):
            if s:
                q = np.array(list(s)) - self.lo
                g[q[:, 0], q[:, 1]] = True
        self.seen = binary_fill_holes(binary_closing(self.seen, np.ones((5, 5))))       # the ground right under a camera is never in its picture
        level, weight = np.zeros(size), np.zeros(size)
        for q, z in high.items():
            level[q[0] - self.lo[0], q[1] - self.lo[1]], weight[q[0] - self.lo[0], q[1] - self.lo[1]] = np.median(z), 1.0
        self.level = gaussian_filter(level, 3) / np.maximum(gaussian_filter(weight, 3), 1e-3)       # height of the floor, smooth
        self.room = distance_transform_edt(~self.solid) * CELL            # metres to the nearest thing in the way
        self.free = self.seen & (self.room > body + CELL / 2)
        if getattr(field, "near", None) is not None:
            self.free &= field.near.inside((np.stack(np.indices(size), -1).reshape(-1, 2) + self.lo + .5) * CELL).reshape(size)

    def cell(self, p): return tuple(int(v) for v in np.floor(np.asarray(p[:2]) / CELL).astype(int) - self.lo)
    def at(self, c): return (np.asarray(c) + self.lo + .5) * CELL
    def ok(self, c): return 0 <= c[0] < self.free.shape[0] and 0 <= c[1] < self.free.shape[1] and self.free[c[0], c[1]]

    def floor(self, p) -> float:
        c = self.cell(p)
        return float(self.level[c]) if 0 <= c[0] < self.level.shape[0] and 0 <= c[1] < self.level.shape[1] else 0.0

    def snap(self, p, far: float = 1.5):
        """The free square nearest to p."""
        c, best = self.cell(p), None
        r = int(far / CELL)
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                q = (c[0] + i, c[1] + j)
                if self.ok(q) and (best is None or i * i + j * j < best[0]):
                    best = (i * i + j * j, q)
        return best and best[1]

    def way(self, a, b, cost=None):
        """Points from a to b in metres, or None. cost: extra price of a square, same shape as `free`."""
        s, g = self.snap(a), self.snap(b)
        if s is None or g is None:
            return None
        done, back, heap = {s: 0.0}, {}, [(0.0, s)]
        while heap:
            _, c = heapq.heappop(heap)
            if c == g:
                out = [c]
                while c in back:
                    c = back[c]
                    out.append(c)
                return self.straight([self.at(q) for q in out[::-1]], cost is None)
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    q = (c[0] + i, c[1] + j)
                    if (i or j) and self.ok(q):
                        d = done[c] + math.hypot(i, j) * (1 + (0 if cost is None else cost[q]))
                        if d < done.get(q, 1e9):
                            done[q], back[q] = d, c
                            heapq.heappush(heap, (d + math.dist(q, g), q))
        return None

    def clear(self, a, b) -> bool:
        n = int(math.dist(a, b) / (CELL / 2)) + 1
        return all(self.ok(self.cell(a + (b - a) * k / n)) for k in range(n + 1))

    def straight(self, p, hard=True):
        """Fewer corners: cut across wherever nothing is in the way. hard=False: only small zigzags."""
        out, i = [p[0]], 0
        while i < len(p) - 1:
            j = min(len(p) - 1, i + (60 if hard else 8))
            while j > i + 1 and not self.clear(p[i], p[j]):
                j -= 1
            out.append(p[j])
            i = j
        return np.array(out)

    def strolls(self, n: int, near, far: float = 22.0, seed: int = 0, least: float = 8.0) -> list[np.ndarray]:
        """Ways for passers-by within `far` metres: between squares 0.8 to 2.5 m from a wall, keeping to such squares."""
        rng, parts = np.random.default_rng(seed), label(self.free)[0]
        home = self.snap(near, 4.0)
        if home is None:
            return []
        x, y = np.meshgrid(*(np.arange(k) for k in self.free.shape), indexing="ij")
        d = np.hypot(x - home[0], y - home[1]) * CELL
        good = (parts == parts[home]) & (self.room > 0.7) & (self.room < 2.5) & (d < far) & (d > 2.5)
        cost = np.where(self.room < 0.7, 3.0, np.where(self.room > 2.5, 1.0 + self.room, 0.0))
        spots, out = np.argwhere(good), []
        for _ in range(n * 12):
            if len(out) >= n or len(spots) < 2:
                break
            a, b = spots[rng.integers(len(spots), size=2)]
            if math.dist(a, b) * CELL < least:
                continue
            p = self.way(self.at(a), self.at(b), cost)
            if p is not None and np.hypot(*np.diff(p, axis=0).T).sum() < 3 * math.dist(a, b) * CELL:
                out.append(p)
        return out

    def lane(self, near, width: float = 1.6, least: float = 14.0):
        """The longest straight line past `near` with `width` metres free on both sides. -> (start, end) or None"""
        wide = self.seen & (self.room > width)
        turn, off = np.radians(np.arange(0, 180, 3)), np.arange(-5, 5.1, .5)
        u = np.stack([np.cos(turn), np.sin(turn)], -1)
        p0 = np.asarray(near[:2], float) + off[:, None, None] * np.stack([-u[:, 1], u[:, 0]], -1)              # off, turn, xy
        k = np.arange(0, 40, CELL)
        ends, far = [], []
        for s in (1, -1):                                                   # every line at once: a loop over them held up the drawing thread
            c = np.floor((p0[:, :, None] + s * u[:, None] * k[:, None]) / CELL).astype(int) - self.lo
            x, y = c[..., 0], c[..., 1]
            on = (x >= 0) & (x < wide.shape[0]) & (y >= 0) & (y < wide.shape[1])
            on[on] = wide[x[on], y[on]]
            far.append(on.cumprod(-1).sum(-1) * CELL)
            ends.append(p0 + s * u * far[-1][..., None])
        long = far[0] + far[1] - 0.15 * np.abs(off)[:, None]
        a, b = np.unravel_index(int(long.argmax()), long.shape)
        return np.array([ends[1][a, b], ends[0][a, b]]) if long[a, b] > least else None

    def picture(self, ways=(), scale: int = 6):
        """Top view, north up: grey floor, black in the way, coloured ways."""
        import cv2
        img = np.full((*self.free.shape, 3), 255, np.uint8)
        img[self.seen], img[self.free], img[self.solid] = (225, 225, 225), (200, 235, 200), (0, 0, 0)
        img = np.ascontiguousarray(np.flipud(img.transpose(1, 0, 2)).repeat(scale, 0).repeat(scale, 1))
        for k, w in enumerate(ways):
            q = ((np.asarray(w) / CELL - self.lo) * scale).astype(int)
            q[:, 1] = img.shape[0] - q[:, 1]
            cv2.polylines(img, [q.reshape(-1, 1, 2)], False, [(220, 40, 40), (40, 80, 230), (200, 120, 0), (150, 0, 180), (0, 140, 140)][k % 5], 2)
        return img
