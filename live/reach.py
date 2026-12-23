"""How far the player gets from the spots a room was painted from (fallback of Gate 1, SPRINT.md section 4): 2 m, plus the way to every door.

Room pictures are only good near the point they were taken from. The limit is part of the room's walls (`near` of world/depth_collider.py), so
the player slides along it, and everything that plans a way (live/ground.py, tests/pilot.py) knows it too. No room is typed in: spots, doors
and furniture come from the engine's own pictures."""
from __future__ import annotations

import numpy as np

from live.ground import Ground

ROOM, WAY, FRONT = 2.0, 0.6, 1.6          # metres round a spot, metres either side of the way to a door, metres straight in front of a door


class Reach:
    def __init__(self, parts):
        """parts: [(start, end, metres)], everything that close to one of these lines is in reach."""
        a, b, self.r = (np.array(v, float) for v in zip(*parts))
        self.a, self.d = a, b - a
        self.l = np.maximum((self.d ** 2).sum(1), 1e-9)

    def off(self, p):
        """-> how far outside (negative: inside), and the nearest point on the line that decides it. p: (n, 2)"""
        p = np.asarray(p, float).reshape(-1, 2)
        t = np.clip(((p[:, None] - self.a) * self.d).sum(2) / self.l, 0, 1)
        q = self.a + t[..., None] * self.d
        far = np.hypot(*np.moveaxis(p[:, None] - q, 2, 0)) - self.r
        k, i = far.argmin(1), np.arange(len(p))
        return far[i, k], q[i, k]

    def inside(self, p): return self.off(p)[0] <= 0

    def hold(self, x: float, y: float, most: float = 0.1):
        """The nearest point in reach, at most `most` metres away, so nobody jumps. -> x, y, was it outside"""
        far, q = self.off((x, y))
        if far[0] <= 1e-6:
            return x, y, False
        v = q[0] - (x, y)
        v *= min(far[0], most) / np.hypot(*v)
        return float(x + v[0]), float(y + v[1]), True


def limit(world, places, metres: float = ROOM, say=print) -> dict:
    """places: [(x, y, zone)] of the painted spots. -> {room: its Reach}"""
    out = {}
    for z in {a.zone_id for a in world.router.anchors if a.kind == "interior"}:
        spots = [np.array(q[:2], float) for q in places if q[2] == z]
        if not spots:
            continue
        f = world.field(z)
        f.near = None
        g, parts = Ground(f), [(q, q, metres) for q in spots]
        ends = [(None, [q]) for q in spots[1:]]
        for a in world.affordances.items.values():
            if a.kind == "door" and a.leaf is not None and z in (a.source_room, a.target_room):
                n = np.array(a.normal[:2]) / np.hypot(*a.normal[:2]) * (1 if z == a.source_room else -1)
                c, leaf = np.array(a.center[:2]), np.array(a.leaf)[:2, :2]
                parts += [(*leaf, WAY), (c, c + FRONT * n, WAY)]
                ends.append((a.state_key, [c + k * n for k in (0.7, 1.0, 1.3, FRONT)]))
        for name, near in ends:                                        # right in front of the door first: further back furniture may stand in between
            found = ((e, g.way(spots[0], e)) for e in near)
            e, way = next(((e, w) for e, w in found if w is not None and np.hypot(*(w[-1] - e)) < 0.5), (near[-1], None))
            if way is None:
                say(f"room {z}: no way found from the middle to {name or 'its next spot'}, taking the straight line")
            way = [spots[0], *([] if way is None else way), e]
            parts += [(a, b, WAY) for a, b in zip(way[:-1], way[1:])]
        f.near = out[z] = Reach(parts)
    return out
