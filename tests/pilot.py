"""A player made of code: walks the real game with its own keys and mouse, and records what the game shows.

  python tests/pilot.py <out folder> <plan> [play.py options ...]      run by tests/walk_game.py; nothing in live/ is changed for it

It starts live/play.py as it is and stands in for the window: before every chunk it looks at where the player is, then presses keys,
moves the mouse or presses E. It sets a position in one case only: a player who cannot get out of a place any more is put back at the
start, "trapped" is noted and counts as a fail, and the walk goes on, so that one run shows everything. Every frame on screen goes to video.mp4, every camera to frames.f64,
everything that happened to events.jsonl. The process cannot open a network connection (M1).
"""
from __future__ import annotations

import ctypes
import heapq
import json
import math
import os
import queue
import runpy
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP = 8 / 24 * 1.4                 # metres walked in one chunk of 8 frames with the key held down
ROOMS = ("hardware_shop", "restroom", "cafe", "laundry")      # the shop, the room behind it, and two more: the order in which every district lists them
CORE = ("hardware_shop", "restroom")
AT = (("cafe", "west"), ("laundry", "north"))                 # the place on the ring from which each of the other two rooms is visited
wrap = lambda d: (d + 180) % 360 - 180


def near_things(street):
    """What the painted pictures show at the height of a body, in the rooms and near the doors -> x, y, room (0 on the street). From their depth and not from
    the game's own walls: a wall that is in the picture and that the game has forgotten is walked at too."""
    street = Path(street)
    if not (street / "doors.json").exists(): return None
    doors = json.loads((street / "doors.json").read_text()); rooms = {int(d["target_zone"]) for d in doors}; at, got = np.array([d["center"][:2] for d in doors], float).reshape(-1, 2), []
    for f in sorted((street / "mem").glob("kf_*.npz")):
        d = np.load(f); c = d["c2w"].astype(float)
        if not len(at) or np.linalg.norm(at - c[:2, 3], axis=1).min() > 9: continue
        zone, K, z = int(json.loads(str(d["meta"])).get("zone") or 0), d["K"], d["depth"][::8, ::8].astype(float); v, u = np.mgrid[0:z.shape[0], 0:z.shape[1]] * 8; z[~np.isfinite(z)] = 0; ok = (z > .1) & (z < 9)
        p = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)[ok] @ c[:3, :3].T + c[:3, 3]; p = p[(p[:, 2] > .45) & (p[:, 2] < 1.6)]
        q, n = np.unique(np.round(p[:, :2] / .05).astype(int), axis=0, return_counts=True); q = q[n >= 2]; got.append(np.c_[q * .05, np.full(len(q), zone if zone in rooms else 0)])
    return np.unique(np.concatenate(got), axis=0) if got else None


DRAWN = dict(watched=False, hand_car=0, hand_person=0, painted_car=0, painted_person=0)


def watch_drawing():
    """E1: count what the game draws on the street. The shapes written by hand in live/actors.py (car: _car, person: _capsule) count when they are read for a picture, the painted ones when they are asked for their picture."""
    try:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")       # as live/play.py has it: torch is loaded here first
        from live import actors, car_shop, people_shop
        def count(cls, name, what):
            def get(self): DRAWN[what] += 1; return self.__dict__["_" + name]
            setattr(cls, name, property(get, lambda self, v: self.__dict__.__setitem__("_" + name, v)))
        def wrap_seen(cls, what):
            seen = cls.seen
            def counted(self, *a, **k): DRAWN[what] += 1; return seen(self, *a, **k)
            cls.seen = counted
        src = (ROOT / "live/actors.py").read_text(); assert "self.car = " in src and "self.nrm, self.end, self.tri" in src and src.count("self.end[") == 1, "live/actors.py has changed"
        count(actors.Actors, "car", "hand_car"); count(actors.Actors, "end", "hand_person"); wrap_seen(car_shop.Shape, "painted_car"); wrap_seen(people_shop.Person, "painted_person"); DRAWN["watched"] = True
    except Exception as e: print("cannot watch what is drawn:", repr(e), flush=True)


def no_network():
    """This process and its children get 'network unreachable' for every internet socket, for good. Needs no root."""
    ins = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, 0x7FFF0000), (0x20, 0, 0, 0), (0x15, 0, 4, 41), (0x20, 0, 0, 16), (0x15, 1, 0, 2), (0x15, 0, 1, 10), (0x06, 0, 0, 0x00050000 | 101), (0x06, 0, 0, 0x7FFF0000)]
    code = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *i) for i in ins)); prog = struct.pack("HxxxxxxQ", len(ins), ctypes.addressof(code)); c = ctypes.CDLL(None, use_errno=True)
    if c.prctl(38, 1, 0, 0, 0) or c.prctl(22, 2, ctypes.c_char_p(prog), 0, 0): raise OSError(ctypes.get_errno(), "could not close the network")
    import socket
    try: socket.socket(socket.AF_INET, socket.SOCK_STREAM); raise RuntimeError("the network is still open")
    except OSError as e: assert e.errno == 101, e


class Recorder:
    """Frames to a video file while playing, without holding them in memory. What is on disk stays readable if the game is killed."""

    def __init__(self, out, fps=24):
        self.out, self.fps, self.n, self.proc, self.q, self.cams = out, fps, 0, None, queue.Queue(96), (out / "frames.f64").open("wb"); self.th = threading.Thread(target=self._write); self.th.start()

    def _write(self):
        while (f := self.q.get()) is not None:
            if self.proc is None:
                h, w = f.shape[:2]
                self.proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-g", "48", "-threads", "3", "-movflags", "+frag_keyframe+empty_moov", str(self.out / "video.mp4")], stdin=subprocess.PIPE)
            self.proc.stdin.write(np.ascontiguousarray(f).tobytes())
        if self.proc: self.proc.stdin.close(); self.proc.wait()

    def add(self, f, pose, old):
        """One row per frame: camera (16), clock, 1 recalled / 0 new / -1 unknown."""
        self.q.put(f); self.cams.write(np.r_[np.asarray(pose, float).ravel(), time.time(), -1. if old is None else float(old)].tobytes()); self.n += 1
        if self.n % 24 == 0: self.cams.flush()

    def close(self): self.q.put(None); self.th.join(); self.cams.close()


class Pilot:
    """Decides the keys for the next chunk. A plan is a list of legs; each leg is a generator that yields (forward, degrees left, use E)."""

    def __init__(self, me, out, plan, mouse, known=None):
        self.me, self.w, self.p, self.out, self.mouse = me, me.w, me.p, out, mouse; self.log = (out / "events.jsonl").open("w"); self.made = 0; self.hands = (0, 0, 0, 0)
        self.places = dict(known or {}); rooms = iter(ROOMS)
        self.slug = {a.zone_id: next(rooms, a.slug) if a.kind == "interior" else a.slug for a in self.w.router.anchors}; self.zone = {n: z for z, n in self.slug.items()}        # the same names in every district
        self.left, self.plan, self.done, self.t0 = {}, self._run(plan), False, time.time(); q = [p[:2] for p in self.w.router.street_graph.waypoints_around_block()[1:-1]]; self.lines = [(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])) for a, b in zip(q, q[1:] + q[:1])]; self.trail, self.gaps, self.street = [], set(), dict(pos=list(self.p.pos), yaw=self.p.yaw, room_id=self.p.room_id) if self.p.room_id is None else None
        self.things, self.out_since, self.closest = None, None, 1e9

    # what the player knows
    def xy(self): return np.array(self.p.pos[:2], float)
    def yaw(self): return math.degrees(self.p.yaw)
    def room(self): return self.slug.get(self.p.room_id, "street")
    def say(self, what, **more): self.log.write(json.dumps(dict(what=what, frame=self.made, t=round(time.time() - self.t0, 2), pos=[round(float(v), 3) for v in self.p.pos], yaw=round(self.yaw() % 360, 2), room=self.room(), **more), default=str) + "\n"); self.log.flush()

    def door(self, slug):
        """The door that leads into this room, if the game has found one."""
        return next((a for a in list(self.w.affordances.items.values()) if a.kind == "door" and a.target_room == self.zone[slug]), None)

    def doors(self): return [a for a in list(self.w.affordances.items.values()) if a.kind == "door" and not a.locked]

    @staticmethod
    def gap(a, q):
        """Is this point in the doorway? The way around things never leads through a door: doors are only crossed on purpose, in through()."""
        n = np.array(a.normal[:2]) / max(np.linalg.norm(a.normal[:2]), 1e-6); d = q - np.array(a.center[:2]); return abs(d @ n) < .4 and abs(d @ np.array([-n[1], n[0]])) < a.half_extents[0] + .4

    # movement
    def turn(self, yaw, most=15.):
        while abs(d := wrap(yaw - self.yaw())) > .05: yield 0, float(np.clip(d, -most, most)), False

    def hold(self, n):
        for _ in range(n): yield 0, 0., False

    def free(self, x, y, seen):
        k = (round(x / .25), round(y / .25))
        if k not in seen: nx, ny, hit = self.w.field().resolve_horizontal_collision(k[0] * .25, k[1] * .25, float(self.p.pos[2]), radius=self.p.radius + .04, height=self.p.height); seen[k] = not hit and not self.pit(*(np.array(k) * .25)) and not any(self.gap(a, np.array(k) * .25) for a in self.doors())
        return seen[k]

    def pit(self, x, y):
        """Half a metre and more below the street: nobody walks down there."""
        z = self.street["pos"][2] if self.street else 0.; h = self.w.field().query_floor_height(float(x), float(y), max(float(self.p.pos[2]), z)); return h is not None and h < z - .5

    def aside(self, k):
        """People walk on the street and leave it only to get somewhere: what a step costs more, by its distance from the middle of the nearest street."""
        x, y = k[0] * .25, k[1] * .25; far = min(math.hypot(x - min(max(x, x0), x1), y - min(max(y, y0), y1)) for x0, y0, x1, y1 in self.lines); return min(3., .3 * max(0., far - 4))

    def route(self, goal, most=40000):
        """Way to the goal around the walls the game knows so far (A* on a 25 cm grid). None if it is walled in."""
        seen = {}; open_, cost, back, done = [], {}, {}, set()
        def nearest(q, reach):                                  # we may stand right at a wall, and a goal may lie in a bush
            c = np.round(np.array(q, float) / .25).astype(int); return next((k for k in sorted(((int(c[0] + i), int(c[1] + j)) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1)), key=lambda k: math.hypot(k[0] - q[0] / .25, k[1] - q[1] / .25)) if self.free(k[0] * .25, k[1] * .25, seen)), None)
        s, g = nearest(self.xy(), 4), nearest(goal, 8)
        if s is None or g is None: return None
        far = lambda a: math.hypot(a[0] - g[0], a[1] - g[1]); open_, cost = [(far(s), s)], {s: 0.}
        while open_ and len(cost) < most:
            _, a = heapq.heappop(open_)
            if a == g:
                path = [a]
                while a in back: a = back[a]; path.append(a)
                return [np.array(q) * .25 for q in path[::-1]]
            if a in done: continue
            done.add(a)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    b = (a[0] + dx, a[1] + dy); c = cost[a] + math.hypot(dx, dy)
                    if (dx or dy) and c < cost.get(b, 1e9) and self.free(b[0] * .25, b[1] * .25, seen) and (c := c + self.aside(b) + .5 * sum(not self.free((b[0] + i) * .25, (b[1] + j) * .25, seen) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)))) < cost.get(b, 1e9): cost[b], back[b] = c, a; heapq.heappush(open_, (c + 1.5 * far(b), b))
        return None

    def think(self, goal):
        """route(), beside the game: a long way takes seconds to find, and the player stands still meanwhile instead of the picture."""
        box = []
        def run():
            try: box.append(self.route(goal))
            except Exception as e: self.say("pilot_error", error=repr(e))
        if self.patient: run(); return box[0] if box else None
        th = threading.Thread(target=run, daemon=True); th.start(); th.join(.1)
        while th.is_alive(): yield 0, 0., False; th.join(.02)
        return box[0] if box else None

    def go(self, goal, name="", limit=None, exact=True, direct=False):
        """Walk to a point. True on arrival; False, with a line in the log, if the game will not let us."""
        goal = np.array(goal[:2], float); start, made = time.time(), self.made; limit = limit or 25 + 4 * np.linalg.norm(goal - self.xy()) / 1.4; path, stuck, plans, lost = None, 0, 0, 0
        while (d := np.linalg.norm(goal - self.xy())) > (.01 if exact else .5):
            if time.time() - start > limit or self.made - made > 90 * 24 or plans > (4 if direct else 25) or lost > 1:      # 90 seconds of play for any one way, and none at all if there is no way on the map
                self.say("blocked", goal=goal.tolist(), name=name, short_by_m=round(float(d), 2)); return False
            if d < .7: aim = goal
            else:
                if path is None or stuck > 1: path = [goal] if direct else (yield from self.think(goal)); plans += 1; stuck = 0; lost += path is None; path = path or [goal]
                while len(path) > 1 and np.linalg.norm(path[0] - self.xy()) < (.6 if plans < 3 else .15): path.pop(0)       # stuck before: follow the way exactly instead of cutting corners
                aim = path[0] if np.linalg.norm(path[0] - self.xy()) > .1 else goal
            v = aim - self.xy(); err = wrap(math.degrees(math.atan2(v[1], v[0])) - self.yaw()); near = np.linalg.norm(v)
            if abs(err) > (30 if d > .7 else 3): yield 0, float(np.clip(err, -20, 20)), False; continue
            was = self.xy(); yield min(1., near / STEP) if d < .7 else 1., float(np.clip(err, -20, 20)), False
            moved = np.linalg.norm(self.xy() - was); stuck = stuck + 1 if moved < .3 * min(STEP, near) else 0
            if d < .7 and stuck > 3: self.say("blocked", goal=goal.tolist(), name=name, short_by_m=round(float(np.linalg.norm(goal - self.xy())), 2)); return False
        return True

    # things to do at a place
    def look_round(self, name, visit):
        """Eight headings, a third of a second still at each, always the same ones: these frames are compared between visits, together with how the doors stood."""
        base = self.places.setdefault(name, dict(pos=self.xy().tolist(), yaw=round(self.yaw() % 360, 2), room=self.room()))
        for k in range(8):
            yield from self.turn(base["yaw"] + 45 * k); yield from self.hold(1); self.say("view", place=name, visit=visit, heading=45 * k, last=self.made + 7, doors={a.state_key: a.state for a in self.doors()}); yield from self.hold(1)
        yield from self.turn(base["yaw"])

    def back_to(self, name, visit):
        ok = name in self.places and self.places[name]["room"] == self.room() and (yield from self.go(self.places[name]["pos"], name))
        if ok: yield from self.look_round(name, visit)
        else: self.say("not_reached", place=name, visit=visit)
        return ok

    def near(self, done, most=6.):
        """(heading, metres) of the nearest thing in the painted pictures that was not walked at yet. Straight at it: a heading counts only if its neighbours are further away."""
        if self.things is None: return None
        here, room = self.xy(), int(self.p.room_id) if self.p.room_id is not None else 0; q = self.things[self.things[:, 2] == room][:, :2] - here; q = q[np.abs(q).max(1) < most]; far = np.full(72, np.inf)
        for k in range(72):
            u = np.array([math.cos(math.radians(5 * k)), math.sin(math.radians(5 * k))]); along = q @ u; hit = np.sort(along[(np.abs(q @ np.array([-u[1], u[0]])) < .2) & (along > .3)])
            if len(hit) >= 6: far[k] = hit[5]
        ok = []
        for k in range(72):
            d = far[k]; to = 5. * k; end = here + d * np.array([math.cos(math.radians(to)), math.sin(math.radians(to))]) if np.isfinite(d) else None
            if end is None or not .75 < d < most or d > min(far[(k + i) % 72] for i in (-3, -2, -1, 1, 2, 3)) + 1e-6 or any(np.linalg.norm(end - e) < .9 for e in done): continue
            if any(a.state == "open" and (g := float(np.linalg.norm(np.array(a.center[:2]) - here))) < 5 and abs(wrap(math.degrees(math.atan2(a.center[1] - here[1], a.center[0] - here[0])) - to)) < 25 + math.degrees(math.atan2(a.half_extents[0], g)) for a in self.doors()): continue       # an open door is not a wall
            ok.append((float(d), to, end))
        return min(ok, key=lambda x: x[0]) if ok else None

    def push(self, name, n=4):
        """Walk straight into n things close by, from less than 2 m away. The judge compares how far we got with how far away the picture shows them."""
        done, base = [], self.xy()
        for _ in range(n):
            got = self.near(done)
            if got is None and np.linalg.norm(self.xy() - base) > .5: yield from self.go(base, name, limit=12, exact=False); got = self.near(done)       # he stands in a corner now: back to where he began
            if got is None: self.say("nothing_near", place=name); return
            home = self.xy()
            d, to, end = got; u = np.array([math.cos(math.radians(to)), math.sin(math.radians(to))])
            if d > 1.8: yield from self.go(home + (d - 1.3) * u, f"up to something near {name}", limit=12, exact=False, direct=True); d = float((end - self.xy()) @ u)
            at = self.xy(); done.append(end); yield from self.turn(to); yield from self.hold(1); k = int(np.clip(math.ceil((d + 1.3) / STEP), 3, 9)); self.say("push", place=name, heading=round(self.yaw() % 360, 1), first=self.made, aimed_m=round(d, 2))
            for _ in range(k): yield 1., 0., False
            self.say("pushed", place=name, walked_m=round(float(np.linalg.norm(self.xy() - at)), 3), wanted_m=round(k * STEP, 2))                 # and on to the next from where he stands: time is short

    def through(self, slug, inward=True, close_after=False):
        """Open a door with E if it is shut, walk through it, and shut it behind us if asked."""
        a = self.door(slug)
        if a is None: self.say("no_door", into=slug); return False
        c, n = np.array(a.center[:2]), np.array(a.normal[:2]); n = n / max(np.linalg.norm(n), 1e-6); n = n if (self.xy() - c) @ n > 0 else -n; face = math.degrees(math.atan2(-n[1], -n[0])); before = self.room()
        if not (yield from self.go(c + 1.4 * n, f"in front of {slug} door")) and np.linalg.norm(self.xy() - c) > 2.4: return False        # E reaches 2.8 m, so close by is good enough
        d = c - self.xy(); face = face if np.linalg.norm(self.xy() - c - 1.4 * n) < .1 else math.degrees(math.atan2(d[1], d[0]))
        yield from self.turn(face); yield from self.hold(1); self.say("door_seen", into=slug, state=a.state, key=a.state_key, box=[a.aabb_min, a.aabb_max], last=self.made + 7); yield from self.hold(1)
        if a.state != "open":
            if inward and a.state_key not in self.left:                     # walk into it once, the first time
                self.say("push", place=f"closed {slug} door", heading=round(face, 1), first=self.made); was = self.xy()
                for _ in range(5): yield 1., 0., False
                passed = (self.xy() - c) @ n < 0 or self.room() != before; self.say("closed_door", into=slug, key=a.state_key, passed=bool(passed), walked_m=round(float(np.linalg.norm(self.xy() - was)), 3)); yield from self.go(c + 1.4 * n); yield from self.turn(face)
            for _ in range(3):
                yield 0, 0., True; yield from self.hold(1)
                if a.state == "open": break
            self.left[a.state_key] = a.state; self.say("door_used", into=slug, key=a.state_key, state=a.state)
            if a.state != "open": return False
            yield from self.hold(2); self.say("door_open_view", into=slug, key=a.state_key, box=[a.aabb_min, a.aabb_max], last=self.made + 7); yield from self.hold(1)
        yield from self.go(c - 1.6 * n, f"through {slug} door", exact=False, direct=True); ok = self.room() == slug if inward else self.room() != slug; self.say("entered" if inward else "left", room_wanted=slug, ok=bool(ok), now_in=self.room())
        if ok and close_after:
            yield from self.go(c - 1.4 * n); yield from self.turn(face + 180); yield 0, 0., True; yield from self.hold(1); self.left[a.state_key] = a.state; self.say("door_used", into=slug, key=a.state_key, state=a.state)
        return ok

    def visit(self, slug, visit, inner=None, push=False, leave=True):
        """In through the door, look round, the inner room as well with its door left open, and out, shutting the front door."""
        if not (yield from self.through(slug)): self.say("not_reached", place=slug, visit=visit); return False
        if slug in self.places: yield from self.back_to(slug, visit)
        else: yield from self.go(self.xy() + 1.2 * np.array([math.cos(self.p.yaw), math.sin(self.p.yaw)]), slug, limit=8); yield from self.look_round(slug, visit)
        if push: yield from self.push(slug, 4 if inner else 1)
        if inner:
            for _ in range(15):
                if self.door(inner): break
                yield from self.hold(1)
            if (yield from self.through(inner)):
                if inner in self.places: yield from self.back_to(inner, visit)
                else: yield from self.look_round(inner, visit)
                if push: yield from self.push(inner, 3)
                if leave and (yield from self.through(inner, inward=False)) and push: yield from self.back_to(slug, visit)         # the shop once more with the door open that he leaves open: that is how he will find it
            else: self.say("not_reached", place=inner, visit=visit)
        if not leave: return True
        out = yield from self.out_of(slug)
        if out and push and inner: yield from self.push(f"street at the {slug} door", 3)
        return out

    def out_of(self, slug):
        """Out by the door. If something stands in the way now, back over our own steps and once more. A player who still cannot get out is trapped."""
        for again in (False, True):
            if again:
                k = max((i for i, (_, r) in enumerate(self.trail) if r == "street"), default=0); start = time.time(); self.say("retrace", place=slug)
                for q, _ in self.trail[k:][::-4]:
                    if self.room() == "street" or time.time() - start > 25: break
                    yield from self.go(q, limit=3, exact=False, direct=True)
            if self.room() != "street": yield from self.through(slug, inward=False, close_after=True)
            if self.room() == "street": return True
        yield from self.put_back(slug); return False

    def put_back(self, where, to=None, yaw=None):
        """The one thing a real player cannot do. to: another place than the start, to show a street that cannot be reached on foot."""
        home = self.places.get("start", dict(pos=self.xy().tolist(), yaw=self.yaw())); xy = home["pos"] if to is None else to; self.say("trapped" if to is None else "cannot_reach", place=where); self.p.room_id = None
        z = self.street["pos"][2] if self.street else 0.; floor = None if to is None else self.w.field().query_floor_height(float(xy[0]), float(xy[1]), z + .3); z = z if floor is None else float(floor); self.p.pos[:] = [float(xy[0]), float(xy[1]), z]; self.p.yaw, self.p.pitch = math.radians(home["yaw"] if yaw is None else yaw), 0.
        if hasattr(self.me, "z"): self.me.z = z
        self.say("put_back", place=where); yield from self.hold(6)

    def doors_as_left(self, visit):
        for k, v in self.left.items(): self.say("door_state", key=k, left=v, now=self.w.state.get(k), visit=visit)
        yield from self.hold(1)

    # the block: a ring of eight places, the start and seven more. self.gaps holds k if there is no way from place k to the next one
    patient = False                                             # the dry walk has no picture to keep going
    RING = ("start", "corner_sw", "west", "corner_nw", "north", "corner_ne", "east", "corner_se")

    def ring(self): return [np.array(q[:2], float) for q in self.w.router.street_graph.waypoints_around_block(tuple(self.places["start"]["pos"]))[:-1]]

    def travel(self, to, way=0):
        """Along the streets to one of the eight places, the way round that is open. way: 1 or -1 round the ring, 0 the shorter one."""
        pts = self.ring(); at = int(np.argmin([np.linalg.norm(q - self.xy()) for q in pts])); way = way or (1 if (to - at) % 8 < (at - to) % 8 else -1); steps = lambda w: [(at + w * k) % 8 for k in range(1, (to - at) * w % 8 + 1)]; shut = lambda w: any((n - 1 if w > 0 else n) % 8 in self.gaps for n in steps(w))
        way = -way if shut(way) and not shut(-way) else way; last = None
        for n in steps(way) or [to]:
            edge = (n - 1 if way > 0 else n) % 8
            if n != at and edge in self.gaps: return False
            if not (yield from self.go(pts[n], self.RING[n], exact=False)):
                if last is not None: self.gaps.add(edge); self.say("no_way", name=f"from {self.RING[last]} to {self.RING[n]}")
                return False
            last = n
        return True

    def home(self, way=0):
        """Back to the start on foot. If there is no way at all, put back, and that is noted."""
        if self.p.pos[2] < (self.street["pos"][2] if self.street else 0.) - 1: self.say("sunk", by_m=round(float(-self.p.pos[2]), 2)); yield from self.put_back("under the street"); return False
        ok = self.room() == "street" and ((yield from self.travel(0, way)) or (yield from self.travel(0, -way or 1))) and (yield from self.go(self.places["start"]["pos"], "start"))
        if not ok and self.room() == "street" and (d := float(np.linalg.norm(self.xy() - self.places["start"]["pos"]))) < 1: self.say("nudged", place="start", by_m=round(d, 2)); self.p.pos[:2] = self.places["start"]["pos"]; yield from self.hold(2); return True        # there, but for a hand's width: the pictures must be from the same point
        if not ok: yield from self.put_back("the way home" if self.room() == "street" else self.room())
        return ok

    def watch(self):
        """Since when has he been out of sight of all that the walk test compares? Off the streets the start is on, out of the shop, and more than 10 m from its door and from the start."""
        if "start" not in self.places: return
        gap = np.abs(self.xy() - self.places["start"]["pos"]); shop = self.door("hardware_shop"); near = min([float(np.linalg.norm(gap))] + ([float(np.linalg.norm(self.xy() - np.array(shop.center[:2])))] if shop else []))
        if self.room() in CORE or near < 10 or self.room() == "street" and gap.min() < 5: self.out_since = None
        elif self.out_since is None: self.out_since, self.closest = time.time(), near
        else: self.closest = min(self.closest, near)

    def out_for(self): return (time.time() - self.out_since) / 60 if self.out_since else 0.

    def far(self):
        """The places of the ring from which the start cannot be seen."""
        home, pts = np.array(self.places["start"]["pos"]), self.ring(); return [k for k in range(1, 8) if min(abs(pts[k] - home)) > 5] or [int(np.argmax([np.linalg.norm(q - home) for q in pts]))]

    def stay_away(self, minutes, before, visit=None):
        """Up and down the streets from which the start cannot be seen, until he has been out of sight for that long. before: the visit that comes next."""
        pts, far = self.ring(), self.far(); turn = far + far[-2:0:-1]; k, there, start = 0, 0, time.time()
        while self.out_for() < minutes and time.time() - start < 60 * minutes + 600:
            i = turn[k % len(turn)]; ok = yield from self.go(pts[i], self.RING[i], exact=False); there += ok; k += 1
            if ok and visit and self.RING[i] in self.places and k > len(turn): yield from self.back_to(self.RING[i], visit)
            yield from self.hold(1 if ok else 24)
        self.say("away_over", visit=before, minutes=round(self.out_for(), 2), wanted=minutes, closest_m=round(self.closest, 1) if self.out_since else None, places_reached=int(there))

    def away(self, visit, minutes):
        """To the streets from which the start cannot be seen, up and down there until the time is over, and home round the other side."""
        far = self.far()
        if not (yield from self.travel(far[0], 1)): yield from self.travel(far[-1], -1)
        yield from self.stay_away(minutes, f"after{visit[4:]}", visit); yield from self.home(1)

    def around(self, visit, rooms=(), first=False, back=True):
        """Once round the block and back from the other side. Where there is no way on, that is noted, the player is put at the next place, and the lap goes on, so that all of it is seen."""
        pts, names, got, shown = self.ring(), self.RING, [], []
        def arrive(k):
            n = names[k]; got.append(k); self.say("waypoint", name=n, ok=True)
            if np.linalg.norm(pts[k] - pts[0]) < 1: pass                    # the start itself stands on this corner, and has been looked at
            elif first: yield from self.go(pts[k], n, limit=6); yield from self.look_round(n, visit)
            elif n in self.places: yield from self.back_to(n, visit)
            for slug, where in rooms:
                if where == n: yield from self.visit(slug, visit, push=first)
            if first and k == self.far()[-1]: yield from self.stay_away(5, "return")          # the lap itself is the walk test's 5 minutes away
        def put(k):                                                         # what cannot be walked to is shown all the same, and the lap goes on from there
            near = sorted((np.array([x, y]) for x in np.arange(-3, 3.1, .5) for y in np.arange(-3, 3.1, .5)), key=np.linalg.norm); spot = next((pts[k] + d for d in near if self.free(*(pts[k] + d), {})), None)
            if spot is None: self.say("not_reached", place=names[k], visit=visit); return
            ahead = pts[(k + 1) % 8] - pts[k]; yield from self.put_back(names[k], spot, math.degrees(math.atan2(ahead[1], ahead[0]))); shown.append(k)
            if first: yield from self.look_round(names[k], visit)
            elif names[k] in self.places: yield from self.back_to(names[k], visit)
        quiet, k = visit == "on", 1 if back or np.linalg.norm(pts[1] - pts[0]) > 1 else 2                                         # laps that only pass the time turn round at a closed street
        while k < 8:
            if quiet and k - 1 in self.gaps: break
            if k - 1 not in self.gaps and (yield from self.go(pts[k], names[k], exact=False)): yield from arrive(k)
            else:
                if k - 1 not in self.gaps: self.gaps.add(k - 1); self.say("no_way", name=f"from {names[k - 1]} to {names[k]}")
                self.say("waypoint", name=names[k], ok=False)
                if quiet: break
                yield from put(k)
            k += 1
        if not back: return len(got) == k - 1
        whole = len(got) == 7; ok = yield from self.home(1 if k == 8 else -1)
        self.say("round_the_block", ok=bool(ok and whole), corners_reached=len(got), of=7, gaps=sorted(self.gaps), put_there=shown); return ok and whole

    def _run(self, plan):
        yield from self.hold(2)
        for leg in plan.split(","):
            self.say("leg", leg=leg)
            try: yield from self._leg(leg)
            except (KeyError, IndexError, ValueError, TypeError, AttributeError) as e: self.say("pilot_error", leg=leg, error=repr(e))        # our own mistake: note it and go on with the next leg
            self.say("drawn", **DRAWN); (self.out / "places.json").write_text(json.dumps(dict(places=self.places, left=self.left), indent=1))
        self.say("finished"); self.done = True

    def _leg(self, leg):
        name, *arg = leg.split(":"); visit = arg[0] if arg else "first"
        if name == "start": yield from (self.home() if "start" in self.places else self.hold(0)); yield from self.look_round("start", visit)
        elif name in ("shop", "shop_in"): yield from self.visit("hardware_shop", visit, inner="restroom", push=visit == "first", leave=name == "shop")      # shop_in: and stay there, if nothing comes after it
        elif name in ("block", "block_rooms", "ring_rooms"): yield from self.around(visit, AT if name != "block" else (), first=visit == "first", back=name != "ring_rooms")      # ring_rooms: all of it, without the way home at the end
        elif name == "rooms":
            for slug, where in AT:
                if self.door(slug) is None: self.say("not_reached", place=slug, visit=visit); continue
                yield from self.travel(self.RING.index(where)); yield from self.visit(slug, visit)
        elif name == "straight": yield from self.go(self.xy() + float(arg[1]) * np.array([math.cos(self.p.yaw), math.sin(self.p.yaw)]), "straight")
        elif name == "doors": yield from self.doors_as_left(visit)
        elif name == "until":                                   # keep going until this minute of play
            left, k = lambda: float(arg[0]) - (time.time() - self.t0) / 60, 0
            while left() > 0:
                if left() > 14: yield from self.around("on")                                   # a whole lap takes up to ten minutes
                else: k += 1; yield from self.go(self.ring()[2 * (k % 2)], "to and fro", exact=False)
                yield from self.hold(1)
        elif name == "away": yield from self.away(f"away{arg[1]}", float(arg[1]))
        else: raise ValueError(f"unknown leg {leg}")

    def ahead(self, original, frames, extra):
        """Called by the game when it wants the next chunk."""
        self.watch()
        try: f, left, use = next(self.plan)
        except StopIteration: f, left, use = 0, 0., False
        if not self.done and (self.out / "stop").exists(): self.say("drawn", **DRAWN); self.say("stopped"); self.done = True         # out of time: quit as a player would, so that the world is saved
        self.hands = (float(f), 0, 0, 0); self.me.press(self.hands)
        with self.me.lock: self.me.mouse = [-left / self.mouse, 0.]; self.me.use = bool(use)
        self.made += frames; self.trail.append((self.xy(), self.room())); return original(frames, extra)


def attach(out, plan, street=None):
    """Stand in for the window, the keyboard and the mouse of live/play.py."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    sys.path[:0] = [str(ROOT), str(ROOT / "live/vendor")]; import pygame
    things = near_things(street) if street and "first" in plan else None; watch_drawing()
    rec, box = Recorder(out), {}; mode, flip = pygame.display.set_mode, pygame.display.flip; get = lambda fr, k: fr.f_locals.get(k, fr.f_globals.get(k))
    def set_mode(*a, **k):
        fr = sys._getframe(1); me = get(fr, "me"); f = out / "places_before.json"; known = json.loads(f.read_text()) if f.exists() else {}
        pilot = box["pilot"] = Pilot(me, out, plan, get(fr, "MOUSE"), known.get("places")); pilot.left = known.get("left", {}); pilot.things = things; original = me.ahead; me.ahead = lambda frames, extra=0: pilot.ahead(original, frames, extra); box["quit"] = get(fr, "quit_")
        (out / "K.json").write_text(json.dumps(np.asarray(get(fr, "hint").frames[0].K.cpu().numpy(), float).tolist())); return mode(*a, **k)
    def flipped():
        fr = sys._getframe(1); rec.add(get(fr, "f"), get(fr, "pose"), get(fr, "old")); flip()
        if box["pilot"].done and rec.n >= box["pilot"].made - 24: box["quit"].set()
    class Keys(dict):
        def __missing__(self, k): return 0
    pygame.display.set_mode, pygame.display.flip = set_mode, flipped; pygame.key.get_pressed = lambda: Keys({pygame.K_w: box["pilot"].hands[0]}); pygame.mouse.get_rel = lambda: (0, 0)
    return rec


if __name__ == "__main__":
    out, plan = Path(sys.argv[1]).resolve(), sys.argv[2]; out.mkdir(parents=True, exist_ok=True); no_network(); os.environ["HF_HUB_OFFLINE"] = "1"
    rec = attach(out, plan, next((ROOT / a[7:] for a in sys.argv[3:] if a.startswith("street=")), None)); sys.argv = [str(ROOT / "live/play.py"), *sys.argv[3:]]; sys.path.insert(0, str(ROOT))
    try: runpy.run_path(sys.argv[0], run_name="__main__")
    finally: rec.close()
