"""The engine's own walk through its block before anyone plays: along every street both ways, all round at every painted place, into every room
and out again. Each finished frame is checked as in play, drawn again if it is damaged, and remembered (neural/film.py).

It presses the same keys a player has and knows only what the game knows: the walls and floors it found, its doors, and where it painted."""
from __future__ import annotations

import math

import numpy as np

from live.ground import Ground

STEP, FAST = 8 / 24 * 1.4, 20.0         # metres walked and degrees turned at most in one chunk
wrap = lambda d: (d + 180) % 360 - 180


class Scout:
    def __init__(self, me, places, say=print, rooms: bool = True, streets: bool = True, look: bool = True):
        """me: the game's Player. places: [(x, y, zone)] of the painted spots, the first one is where play starts."""
        self.me, self.w, self.p, self.say = me, me.w, me.w.player, say
        self.kind = {a.zone_id: a.kind for a in self.w.router.anchors}
        self.street = [np.array(q[:2], float) for q in places if self.kind.get(q[2]) != "interior"]
        self.inside = {q[2]: np.array(q[:2], float) for q in places if self.kind.get(q[2]) == "interior"}
        self.rooms, self.streets, self.look, self.missed, self.chunks = rooms, streets, look, [], 0

    def xy(self): return np.array(self.p.pos[:2], float)

    def turn(self, yaw):
        while abs(d := wrap(yaw - math.degrees(self.p.yaw))) > .5:
            yield 0.0, float(np.clip(d, -FAST, FAST)), False

    def round(self):
        """All round, once."""
        for _ in range(int(360 / FAST)):
            yield 0.0, FAST, False

    def go(self, goal, near: float = .35, name=""):
        """Walk there around whatever is in the way. True on arrival."""
        goal, plans, stuck, path = np.array(goal[:2], float), 0, 9, []
        while (far := math.dist(goal, self.xy())) > near:
            if stuck > 2:
                plans, stuck = plans + 1, 0
                if plans > 5:
                    self.missed.append(name or goal.round(1).tolist())
                    self.say(f"scout: could not reach {name or goal.round(1)}, {far:.1f} m short")
                    return False
                way = Ground(self.w.field()).way(self.xy(), goal)
                path = [goal] if way is None else [*way[1:], goal]
            while len(path) > 1 and math.dist(path[0], self.xy()) < .5:
                path.pop(0)
            v = path[0] - self.xy()
            err = wrap(math.degrees(math.atan2(v[1], v[0]) - self.p.yaw))
            if abs(err) > 35:
                yield 0.0, float(np.clip(err, -FAST, FAST)), False
                continue
            was, step = self.xy(), min(1.0, float(np.hypot(*v)) / STEP)
            yield step, float(np.clip(err, -FAST, FAST)), False
            stuck = stuck + 1 if math.dist(was, self.xy()) < .3 * step * STEP else 0
        return True

    def loop(self):
        """The painted places in the order one meets them, starting from the first: always on to the nearest that is left."""
        left, out = [q for q in self.street[1:]], [self.street[0]]
        while left:
            k = int(np.argmin([math.dist(q, out[-1]) for q in left]))
            out.append(left.pop(k))
        return out

    def door(self, room):
        return next((a for a in self.w.affordances.items.values() if a.kind == "door" and a.target_room == room), None)

    def visit(self, room):
        """In, all round, on into the rooms behind it, and out. Every door is left shut, as it was found."""
        a = self.door(room)
        if a is None or a.leaf is None:
            return
        c, n = np.array(a.center[:2]), np.array(a.normal[:2]) / np.hypot(*a.normal[:2])
        face = math.degrees(math.atan2(-n[1], -n[0]))
        if not (yield from self.go(c + 1.5 * n, name=f"door of room {room}")):
            return
        yield from self.turn(face)
        yield 0.0, 0.0, a.state != "open"
        for _ in range(3): yield 0.0, 0.0, False
        for _ in range(8):
            if (self.xy() - c) @ n < -.8: break
            yield 1.0, float(np.clip(wrap(face - math.degrees(self.p.yaw)), -FAST, FAST)), False
        if self.p.room_id != room:
            self.missed.append(f"room {room}")
            self.say(f"scout: the door of room {room} did not let us in")
            return
        yield from self.go(self.inside.get(room, c - 1.8 * n), name=f"middle of room {room}")
        yield from self.round()
        for b in list(self.w.affordances.items.values()):
            if b.kind == "door" and b.source_room == room and b.target_room is not None:
                yield from self.visit(b.target_room)
        yield from self.go(c - 1.2 * n, name=f"way out of room {room}")
        yield from self.turn(face + 180)
        for _ in range(8):
            if (self.xy() - c) @ n > 1.2: break
            yield 1.0, float(np.clip(wrap(face + 180 - math.degrees(self.p.yaw)), -FAST, FAST)), False
        yield from self.turn(face)
        yield 0.0, 0.0, a.state == "open"
        for _ in range(3): yield 0.0, 0.0, False

    def run(self):
        """(forward, degrees to turn left, use the door), one per chunk."""
        start, yaw = self.xy(), math.degrees(self.p.yaw)
        yield 0.0, 0.0, False
        way = self.loop()
        if self.look: yield from self.round()
        if self.streets:
            for back in (False, True):
                for q in (way[::-1][1:] if back else way[1:]):
                    ok = yield from self.go(q, .5)
                    if self.look and ok and not back: yield from self.round()
        if self.rooms:
            for r in [a.target_room for a in list(self.w.affordances.items.values()) if a.kind == "door" and a.target_room is not None and a.source_room is None]:
                yield from self.visit(r)
        yield from self.go(start, .1, "the start")
        yield from self.turn(yaw)
