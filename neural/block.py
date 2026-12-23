"""A walkable block, made from a district's text and pictures. No district has code of its own.

  neural/.venv/bin/python -m neural.block <spec folder> <out folder> [rooms|street|block|all|again] [first seed] [places to paint again, such as 20,24, or 20x to leave it out for good]

Every street starts from one fresh spot, from its own reference picture if there is one. The streets grow from there in steps of 7 to 8 m, and
the places that lie furthest from anything fresh are painted last, so they are seen from two sides. Rooms stand behind the doors found
in the finished street pictures.

The folder it writes, which live/play.py street=<folder> can load:
  mem/           neural.memory.Memory. Streets and rooms carry the zone numbers of world.context_router.
  scene.txt      the text of the first street
  spots.json     where spots stand: [{"pos": [x y z], "head": degrees, "zone": n, "spot": number of the spot in mem/}]. The first is where the player starts.
  doors.json     [{"center": [x y z], "normal": [x y], "half_width": m, "height": m, "source_zone": n, "target_zone": n, "label": text}],
                 normal points out of the room, towards whoever is about to enter. All doors are painted shut.
  panos/         every panorama, to look at
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .memory import Memory, fill_holes, look_pose, pixel_rays
from .pano import ENLARGE, enlarge
from .spot import GLASS, Spots, surround

EYE = 1.65
CROSS = ("Standing in the middle of a crossroads: two streets meet here at a right angle and each of them runs straight on. ")
DOOR = 2.1          # metres, the usual height of a door
ROAD = 4.0          # nothing may stand within this many metres of a street's centre line


def turn(a: float) -> float:
    return (a + 180) % 360 - 180


def words_of(path: Path) -> set[str]:
    return set(re.split(r"[^a-z]+", path.stem.lower())) - {""}


class Block:
    def __init__(self, spec, out, spots: Spots, say=print):
        from world.compiler import parse_district_ir_from_prose
        from world.context_router import ContextRouter
        self.seed = 0                                                       # the first of the tries for a fresh street
        self.kept = None                                                    # what was saved last
        self.loose = []                                                     # places to paint again without holding on to what memory shows there
        self.spec, self.out, self.S, self.say = Path(spec), Path(out), spots, say
        self.router, self.ir = ContextRouter.from_spec(self.spec), parse_district_ir_from_prose(self.spec)
        self.streets = [a for a in self.router.anchors if a.kind == "street"][:4]
        xy = np.array([a.center_xyz[:2] for a in self.streets])
        self.x, self.y = (xy[:, 0].min(), xy[:, 0].max()), (xy[:, 1].min(), xy[:, 1].max())
        # a street lies along the side of the block its centre is on
        self.flat = [abs(abs(y) - self.y[1]) < 1 and abs(x) < self.x[1] - 1 for x, y in xy]
        refs = [Path(p) for p in self.router.reference_images]
        self.refs = {}
        for a in self.router.anchors:                                       # 03_quay_street_cafe.png belongs to quay_street
            if a.visual_meta.get("is_nested") == "1":                       # a back room is only ever glimpsed in its shop's picture
                continue
            key = {"interior"} if a.kind == "interior" and a.visual_meta.get("is_nested") != "1" and a.visual_meta.get("street_index") == "0" else set(a.slug.split("_"))
            fit = lambda p: sum(any(len(v) > 2 and len(k) > 2 and (k.startswith(v) or v.startswith(k)) for v in words_of(p)) for k in key)      # ave = avenue
            best = max(refs, key=fit, default=None)
            if best is not None and fit(best) >= (1 if key == {"interior"} else min(2, len(key))):
                if a.kind != "interior" or key == {"interior"}:             # a picture of a café's street front isn't one of its room
                    self.refs[a.zone_id] = best
        self.far = []                                                       # pictures of places that are not on the card right now
        self.placed, self.doors, self.zones = [], [], {a.zone_id: a for a in self.router.anchors}
        (self.out / "panos").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ text
    def text(self, zone: int, corner: bool = False, shop: bool = False) -> str:
        """shop: one stands before the entrance of this street's shop."""
        a, m = self.zones[zone], self.zones[zone].visual_meta
        if zone in self.refs and not corner:                                # a picture says most of it. Told more, the painter puts the picture's street on a cellar
            under = re.sub(r"^Standing (in the middle of|on) (an? )?", "", m["underfoot"]).rstrip(".")
            path = re.match(r"(.+) along an? (?:narrow )?(street|lane)$", under)
            under = f"A {path[2]} with {path[1]}, seen from eye height in the middle of it" if path else f"A wide {under}, seen from eye height in the middle of the road"
            edge = self.router.boundary_visuals.get(m.get("on_boundary_edge") or "", {}).get("full_visual")
            # its picture looks north, so west is the left half of the panorama
            half = ("left", "right") if m.get("on_boundary_edge") == "west" else ("right", "left")
            beside = (f"The whole {half[0]} half of the panorama is open to {edge}: no buildings there on this side of it. In the {half[1]} half of the panorama stand {m['buildings']}. "
                      if edge else f"Along its pavements stand {m['buildings']}. ")
            front = next((b.facade_caption for b in self.ir.enterable_buildings if b.street_index == self.streets.index(a)), "") if shop else ""
            if front:
                beside += f"Straight ahead, close by, stands a shop with a shut entrance door: {self.front_of(front)}. "
            return (f"{under}. {beside}"
                    f"{self.router.outdoor_lighting} The street is quiet and empty.")
        t = self.router.route(room_id=None, pos_xyz=a.center_xyz, yaw=0.0, action_intent="")["prompt_station"]
        front = next((b.facade_caption for b in self.ir.enterable_buildings if a.kind == "street" and b.street_index == self.streets.index(a) and zone not in self.refs), "")
        if front:                                                           # a street without a picture still has to show its shop
            t = t.replace("Surrounded", "One building is a shop with a shut entrance door: " + self.front_of(front) + ". Surrounded", 1)
        return (CROSS if corner else "") + t

    @staticmethod
    def front_of(caption: str) -> str:
        """What a shop looks like from the street, without its inside."""
        return re.split(r"\bIn(?:side)?\b[:.]", caption)[0].split(". ", 1)[-1].strip().rstrip(".").removesuffix(" In").rstrip(".")

    # ------------------------------------------------------------------ streets
    def in_a_street(self, pts, least: float = 0.35, most: float = 12.0):
        """True for points standing in the way: inside one of the four streets, above the ground."""
        x, y, z = pts.unbind(-1)
        (x0, x1), (y0, y1) = self.x, self.y
        in_x, in_y = (x > x0 - ROAD) & (x < x1 + ROAD), (y > y0 - ROAD) & (y < y1 + ROAD)
        way = (in_x & (((y - y0).abs() < ROAD) | ((y - y1).abs() < ROAD))) | (in_y & (((x - x0).abs() < ROAD) | ((x - x1).abs() < ROAD)))
        return way & (z > least) & (z < most)

    def in_the_way(self, spot: int, wide: float = 2.5) -> int:
        """How much of one place stands where people walk: points (one pixel in sixteen) between knee and head, this close to the middle of a street."""
        n, (x0, x1), (y0, y1) = 0, self.x, self.y
        for f in self.S.im.mem.frames:
            if f.spot != spot:
                continue
            z = torch.where(torch.isfinite(f.depth) & f.own, f.depth, 0.0)[::4, ::4]
            p = f.c2w[:3, 3] + z[..., None] * (pixel_rays(f.K, *f.depth.shape)[::4, ::4] @ f.c2w[:3, :3].T)
            x, y, up = p.unbind(-1)
            on = lambda a, b0, b1: (a > b0 - wide) & (a < b1 + wide)
            way = (on(x, x0, x1) & (((y - y0).abs() < wide) | ((y - y1).abs() < wide))) | (on(y, y0, y1) & (((x - x0).abs() < wide) | ((x - x1).abs() < wide)))
            near = (p[..., :2] - f.c2w[:2, 3]).norm(dim=-1) < 12.0           # further off, other places know better
            n += int((way & near & (z > 0) & (up > 0.4) & (up < 1.9)).sum())
        return n

    def corner_or_middle(self, i: int, head: float):
        """Where a street's own picture was taken: at a crossing, if a street opens to its left and another to its right, else in the middle, looking along or across."""
        mid = np.array(self.streets[i].center_xyz[:2])
        along = 0.0 if self.flat[i] else 90.0

        def place(see):
            n, step = len(see), 360 / len(see)
            rel = np.array([turn(k * step) for k in range(n)])
            peak = [k for k in range(n) if see[k] > 25 and see[k] >= max(see[(k - 1) % n], see[(k + 1) % n])]
            left, right = [rel[k] for k in peak if 15 <= rel[k] <= 130], [rel[k] for k in peak if -130 <= rel[k] <= -15]
            ahead = [rel[k] for k in peak if abs(rel[k]) < 25]
            if i == 0 and left and right and not ahead and 60 <= min(left) - max(right) <= 130:
                L, R = min(left), max(right)
                wide = lambda a: float(np.minimum(see[[int(round((a + d) / step)) % n for d in (-20, -10, 0, 10, 20)]], 40).sum())
                # the wider of the two is the street the picture belongs to; the block lies between them
                yaw, corner = ((0.0, 90.0), (self.x[0], self.y[0])) if wide(R) >= wide(L) else ((90.0, 180.0), (self.x[1], self.y[0]))
                h = yaw[0] - R
                h += turn(yaw[1] - L - h) / 2
                self.say(f"street 1 is seen from a crossing: ways at {R:.0f} and {L:.0f} degrees, wide {wide(R):.0f} and {wide(L):.0f} -> corner {corner}, facing {h:.0f}")
                return (*corner, EYE), h % 360
            far = [rel[k] for k in peak] or [0.0]
            best = min(far, key=lambda a: abs(turn(head + a - along)) if abs(turn(head + a - along)) < 90 else abs(turn(head + a - along - 180)))
            t = along if abs(turn(head + best - along)) < 90 else along + 180
            h = t - best
            self.say(f"street {i + 1} is seen from its middle: it runs at {best:.0f} degrees in the picture -> facing {h % 360:.0f}")
            return (*mid, EYE), h % 360
        return place

    def fresh(self, i: int, photo) -> dict:
        a = self.streets[i]
        head = (90.0 if self.flat[i] else 90.0) if photo is not None else (0.0 if self.flat[i] else 90.0)
        o = self.S.first(photo, (0.0, 0.0, EYE), head, self.text(a.zone_id), seeds=range(self.seed, self.seed + 4), zone=a.zone_id, place=self.corner_or_middle(i, head))
        self.note(o, a.zone_id, f"street{i + 1}")
        # what stands near changes quickly as one walks past it: one and a half times its distance is as far as one picture reaches
        near = float(np.percentile(self.S.sight(o["pano"], o["pos"], o["head"], 10.0), 15))
        self.placed[-1]["step"] = float(np.clip(1.5 * near, 4.5, 8.0))
        self.say(f"street {i + 1}: the nearest walls are {near:.1f} m away, steps of {self.placed[-1]['step']:.1f} m")
        return o

    def note(self, o: dict, zone: int, name: str) -> dict:
        from PIL import Image
        self.placed.append({"pos": [float(v) for v in o["pos"]], "head": float(o["head"]), "zone": zone, "spot": o["spot"], "name": name})
        Image.fromarray((o["pano"] * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()).save(self.out / f"panos/{o['spot']:02d}_{name}.jpg", quality=90)
        show = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in o.items() if k in ("same", "worst", "worst_at", "broken", "tried", "seconds", "lean_was", "lean", "views_p90", "memory_p90", "walls")}
        torch.cuda.empty_cache()                                            # the painter and thirty places leave little room
        self.say(f"{name} at {[round(float(v), 1) for v in o['pos']]}, facing {o['head']:.0f}: {show}")
        return o

    def stops(self) -> list[tuple[int, tuple[float, float], bool]]:
        """Every place on the loop: street, position, is it a corner. Three steps from the middle of a street to its corner, more where walls are near."""
        out, step = [], {s["zone"]: s["step"] for s in self.placed if "step" in s}
        for i, a in enumerate(self.streets):
            m, half = np.array(a.center_xyz[:2]), (self.x[1] if self.flat[i] else self.y[1])
            d = np.array([1.0, 0.0]) if self.flat[i] else np.array([0.0, 1.0])
            n = math.ceil(half / step.get(a.zone_id, 8.0) - 0.01)
            out += [(i, tuple(m + d * half * k / n), False) for k in range(1 - n, n)]
        out += [(0 if y == self.y[0] else 2, (x, y), True) for x in self.x for y in self.y]
        return out

    def grow(self, only=None, steps: int = 9) -> None:
        """Paint what is left, always next to something fresh: nearest first, and what lies between two of them last."""
        ways = {a.zone_id for a in self.streets}
        have = lambda p: any(math.dist(p, s["pos"][:2]) < 3.0 for s in self.placed if s["zone"] in ways)
        depth = {tuple(s["pos"][:2]): 0 for s in self.placed if s["zone"] in ways}
        gaps = self.out / "left_out.json"                                   # places that failed twice: their neighbours show that stretch
        gaps = json.loads(gaps.read_text()) if gaps.exists() else []
        left = [s for s in self.stops() if not have(s[1]) and (only is None or only(s)) and not any(math.dist(s[1], g) < 1 for g in gaps)]
        while left and steps:
            def key(s):                                                     # never over a gap: what lies one step from something painted comes first
                near = min(depth, key=lambda q: math.dist(q, s[1]))
                return (s[2], math.dist(near, s[1]) > 9.5, depth[near], math.dist(near, s[1]))
            s = min(left, key=key); left.remove(s)
            i, p, corner = s
            near = min(depth, key=lambda q: math.dist(q, p))
            zone = self.streets[i].zone_id
            along = 0.0 if self.flat[i] else 90.0
            if have(p):                                                     # a place in front of a door stands here already
                depth[p] = 1; continue
            self.near(p)
            best = None
            for t in range(3):                                              # a house or a fence across the street: paint it again, with other seeds
                o = self.S.along((*p, EYE), along, self.text(zone, corner), seeds=range(self.seed + 20 * t, self.seed + 20 * t + 3), zone=zone, hide=self.in_a_street,
                                 firm=1.0 if any(math.dist(p, q) < 1 for q in self.loose) else 0.6,
                                 only=None if corner else (zone,))          # two streets were painted apart: shown over each other, their houses become ruins
                shut, mem = self.in_the_way(o["spot"]), self.S.im.mem
                mine = [f for f in mem.frames if f.spot == o["spot"]]
                if best is None or shut < best[0]:
                    best = (shut, o, mine)
                mem.frames = [f for f in mem.frames if f.spot != o["spot"]]
                if shut < 300:
                    break
                self.say(f"street{i + 1} at {p}: {shut} points stand in the way, seeds {self.seed + 20 * t}")
            o = best[1]; mem.frames += best[2]; mem._probe = []
            if o["same"] < 60 and not corner:                              # another place altogether: its neighbours show this stretch better
                self.say(f"street{i + 1} at {p}: only {o['same']:.0f}% the same, left out")
                self.drop([o["spot"]]); continue
            self.note({**o, "pos": (*p, EYE), "head": along}, zone, f"street{i + 1}{'_corner' if corner else ''}")
            depth[p] = depth[near] + 1
            self.save()

    # ------------------------------------------------------------------ doors and rooms
    def find_door(self, frames, queries, wants=lambda c, n: True, size=((0.6, 2.6), (1.7, 3.2)), least: float = 0.25, every: bool = False):
        """The best door in these pictures: a flat upright thing of a door's size, measured by a plane through its own points and its frame.
        every: all of them, one entry per picture it is seen in."""
        found = []
        for f in frames:
            h, w = f.depth.shape
            rays = pixel_rays(f.K, h, w) @ f.c2w[:3, :3].T
            for det in self.S.detector().detect(f.rgb, queries=queries, max_side=1280):
                if "door" not in det["label"].lower() or det["score"] < least:
                    continue
                x0, y0, x1, y1 = (float(v) for v in det["box_xyxy"])
                if x0 < 6 or x1 > w - 6 or x1 - x0 < 12:                     # cut off by the edge: another view shows it whole
                    continue
                m = 0.12 * (x1 - x0)
                a, b, c, d = int(max(0, y0)), int(min(h, y1)), int(max(0, x0 - m)), int(min(w, x1 + m))
                z = f.depth[a:b, c:d]
                yy, xx = torch.meshgrid(torch.arange(a, b, device=z.device), torch.arange(c, d, device=z.device), indexing="ij")
                rim = (xx < x0 + 0.22 * (x1 - x0)) | (xx > x1 - 0.22 * (x1 - x0)) | (yy < y0 + 0.12 * (y1 - y0))     # through its glass one measures the street behind
                p = (f.c2w[:3, 3] + z[..., None] * rays[a:b, c:d])[torch.isfinite(z) & rim]
                p = p[(p[:, 2] > 0.2) & (p[:, 2] < 2.6)]
                if len(p) < 200:
                    continue
                q = p[torch.randint(len(p), (4000,), device=p.device)][:, :2]
                t = q[torch.randint(len(q), (400, 2), device=q.device)]
                n = torch.stack([t[:, 0, 1] - t[:, 1, 1], t[:, 1, 0] - t[:, 0, 0]], -1)
                n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                off = (q @ n.T - (t[:, 0] * n).sum(-1)).abs()
                k = int((off < 0.06).float().mean(0).argmax())
                n, on = n[k], (t[k, 0] * n[k]).sum()
                eye = f.c2w[:3, 3]
                n = n * torch.sign(eye[:2] @ n - on)                         # towards whoever is looking
                hit = lambda u, v: (lambda r: eye + r * ((on - eye[:2] @ n) / (r[:2] @ n)))(rays[min(h - 1, max(0, int(v))), min(w - 1, max(0, int(u)))])
                l, r, top, foot = hit(x0, (y0 + y1) / 2), hit(x1, (y0 + y1) / 2), hit((x0 + x1) / 2, y0), hit((x0 + x1) / 2, y1 - 1)
                wide, tall, c = float((l - r)[:2].norm()), float(top[2]), ((l + r) / 2)[:2]
                far = float((c - eye[:2]).norm())
                up, down = (float(r[2] / r[:2].norm()) for r in (rays[min(h - 1, max(0, int(v))), min(w - 1, max(0, int((x0 + x1) / 2)))] for v in (y0, y1 - 1)))
                rise = float(eye[2]) * (1 - up / down) if down < -0.1 and y1 < h - 4 else tall       # its foot is on the floor: from angles alone, however far it is
                look = float((eye[:2] - c) @ n) / max(far, 1e-3)
                if not (size[0][0] < wide < size[0][1] and size[1][0] < tall < size[1][1] and -0.6 < float(foot[2]) < 0.6 and look > 0.25):
                    continue
                c, n = c.cpu().numpy(), n.cpu().numpy()
                if wants(c, n):
                    found.append({"center": [float(c[0]), float(c[1]), tall / 2], "normal": [float(n[0]), float(n[1])], "half_width": wide / 2, "height": tall,
                                  "label": det["label"], "score": float(det["score"]), "far": far, "spot": f.spot, "rise": rise})
        # one door is seen in several pictures: they vote together
        for d in found:
            d["votes"] = sum(e["score"] for e in found if math.dist(d["center"][:2], e["center"][:2]) < 0.7)
        return found if every else max(found, key=lambda d: d["votes"] + d["score"] - 0.02 * d["far"], default=None)

    def spot_frames(self, pred):
        return [f for f in self.S.im.mem.frames if f.spot is not None and abs(float(f.c2w[2, 2])) < 0.1 and pred(f)]

    def signs(self, place: dict) -> list[tuple[float, float, float]]:
        """The shop signs round a place, largest first: size times how sure, direction and width in degrees. A street's first picture is painted from words, or
        taken, with one shop in them, and that shop's sign is the largest in it."""
        from PIL import Image
        eye, out = self.S.detector(), []                                    # its own detect() only lets things through that one can open or use
        eye._ensure_loaded()
        pic = np.asarray(Image.open(self.out / f"panos/{place['spot']:02d}_{place['name']}.jpg").convert("RGB").resize((3840, 1280)))
        d = 3840 / 360                                                      # pixels per degree; windows of 90 degrees, from 15 below to 45 above eye level
        for k in range(8):
            win = np.roll(pic, -round(45 * k * d), 1)[round(15 * d):round(75 * d), :round(90 * d)]
            given = eye._processor(images=win, text="shop sign.", return_tensors="pt").to(eye.device)
            with torch.no_grad():
                seen = eye._model(**given)
            for sure, (x, y, w, h) in zip(seen.logits[0].sigmoid().amax(-1).float().tolist(), seen.pred_boxes[0].float().tolist()):
                if sure > 0.25 and x - w / 2 > 0.01 and x + w / 2 < 0.99 and w < 0.7 and 90 * w > 1.5 * 60 * h and 45 - 60 * y > 2:
                    out.append((sure * 90 * w * 60 * h, (place["head"] + 180 - 45 * k - 90 * x) % 360, 90 * w))
        return sorted(out, reverse=True)

    def street_door(self, room) -> dict | None:
        """The entrance to a shop: under its sign, else on its street, on the block's side."""
        i = int(room.visual_meta["street_index"])
        c0 = np.array([sum(self.x) / 2, sum(self.y) / 2])
        inward = lambda c, n: float(np.dot(c0 - c, -n)) > 0 and not self.on_road(c)
        zone = self.streets[i].zone_id
        fresh = [s["spot"] for s in self.placed if s["zone"] == zone][:1]
        near = [s["spot"] for s in self.placed if s["zone"] == zone and s["name"].endswith("_door")]
        if fresh and not near:
            views, at = self.spot_frames(lambda f: f.spot in fresh), next(s for s in self.placed if s["spot"] in fresh)
            eye = np.array(at["pos"][:2])
            for sign in [v[1:] for v in self.signs(at)[:1]]:
                off = lambda c: abs(turn(math.degrees(math.atan2(*(c - eye)[::-1])) - sign[0]))
                d = self.find_door(views, ["glass entrance door", "shop door"], lambda c, n: off(c) < max(8.0, sign[1] / 2 + 5) and not self.on_road(c))
                self.say(f"{room.slug}: the largest sign hangs at {sign[0]:.0f} degrees, {sign[1]:.0f} wide, {'a door' if d else 'no door'} under it")
                if d:
                    return d
        for spots in (near, fresh, [s["spot"] for s in self.placed if s["zone"] == zone]):
            d = self.find_door(self.spot_frames(lambda f: f.spot in spots), ["glass entrance door", "shop door"], inward)
            if d:
                return d
        return None

    def step_up(self, room, door: dict) -> dict:
        """A door found from far away is only roughly placed, and the front round it is blurred up close: paint one more place right in front of it and
        look again from there."""
        i = int(room.visual_meta["street_index"])
        c, n = np.array(door["center"][:2]), np.array(door["normal"])
        p, zone, look = c + 4.5 * n, self.streets[i].zone_id, math.degrees(math.atan2(-n[1], -n[0])) % 360
        a = np.array(min((s["pos"][:2] for s in self.placed if s["zone"] == zone), key=lambda q: math.dist(q, p)))
        hops = math.ceil(math.dist(a, p) / 9.0)
        for k in range(1, hops):                                            # no further than 9 m from one place to the next
            q, along = a + (p - a) * k / hops, 0.0 if self.flat[i] else 90.0
            o = self.S.along((*q, EYE), along, self.text(zone), zone=zone, hide=self.in_a_street)
            self.note({**o, "pos": (*q, EYE), "head": along}, zone, f"street{i + 1}_way")
        close = lambda b: self.S.repaint(b, GLASS, door["half_width"] + 0.3, 2.4, 4.5)
        o = self.S.along((*p, EYE), look, self.text(zone, shop=True), seeds=range(self.seed, self.seed + 2), zone=zone, hide=self.in_a_street, fine=True, fix=close,
                         firm=0.4)                                          # the front and its sign are held, though they were seen from twice as far
        self.note({**o, "pos": (*p, EYE), "head": look}, zone, f"street{i + 1}_door")
        near = lambda c_, n_: math.dist(c_, c) < 2.5 and float(n_ @ n) > 0.7
        d = self.find_door(self.S.around(o["pano"], o["dist"], (*p, EYE), look, o["spot"]), ["glass entrance door", "shop door"], near)
        self.say(f"{room.slug}: from {door['far']:.0f} m the door was at {np.round(c, 1)}, from {4.5} m it is " + ("not found, first place kept" if d is None else f"at {np.round(d['center'][:2], 1)}"))
        return d or door

    def on_road(self, c) -> bool:
        return any(abs(c[0] - x) < ROAD and self.y[0] - ROAD < c[1] < self.y[1] + ROAD for x in self.x) or any(abs(c[1] - y) < ROAD and self.x[0] - ROAD < c[0] < self.x[1] + ROAD for y in self.y)

    def add_room(self, room, door: dict, source: int, photo=None) -> dict:
        """Paint the room, find its own front door in the picture, and stand the room so that this door is the one that was found outside."""
        S, private = self.S, room.visual_meta.get("is_nested") == "1"
        c, out = np.array(door["center"][:2]), np.array(door["normal"])
        into = math.degrees(math.atan2(-out[1], -out[0]))
        o = S.room(photo, (0.0, 0.0, EYE), 0.0, room.prompt, private=private, zone=room.zone_id, store=False, fine=False)
        # measured on its own first, in a memory of its own, standing at the origin and looking along +x
        mem, any_size = S.im.mem, ((0.5, 4.5), (1.5, 4.6))
        S.im.mem = Memory()
        dist = S.put(o["pano"], (0.0, 0.0, EYE), 0.0, room.prompt, room.zone_id, sky=False)["dist"]
        views = S.around(o["pano"], dist, (0.0, 0.0, EYE), 0.0)
        seen = [d["rise"] for d in self.find_door(views, ["wooden door", "door", "glass entrance door"], size=any_size, least=0.3, every=True)]
        low = EYE * float(np.clip(DOOR / np.median(seen), 0.5, 1.25)) if seen else EYE       # painters like to look from lower down: a door is 2.05 m
        see = S.sight(o["pano"], (0.0, 0.0, EYE), 0.0)
        low = max(low, min(EYE, EYE * 1.15 / float(np.median(see))))        # but one must be able to turn round in it
        self.say(f"{room.slug}: doors look {np.round(sorted(seen), 1)} m tall, so it is seen from {low:.2f} m up")
        if abs(low - EYE) > 0.12:                                           # shrunk to its real size and painted again as the player sees it
            S.im.mem = Memory()
            S.put(o["pano"], (0.0, 0.0, low), 0.0, room.prompt, room.zone_id, sky=False, eye=low)
            o.update(S.along((0.0, 0.0, EYE), 0.0, room.prompt, zone=room.zone_id, allow_sky=False, fine=True, room=True))
            dist = o["dist"]
            views = S.around(o["pano"], dist, (0.0, 0.0, EYE), 0.0)
        else:
            S.im.painter.encode([ENLARGE])
            o["pano"] = enlarge(S.im.painter, o["plan"], 2, 0.7, o["seed"], lend=o["lend"])
        # a shop is entered from behind the photographer, so that one sees what the photo shows. Else any door more than 60 degrees from where the picture looks
        own, asks = None, (["wooden door", "door"],) if private else (["glass entrance door"], ["door", "shop door"])
        for most in (0.5,) if private else (-0.75, 0.5):
            for ask in asks:
                own = own or self.find_door(views, ask, lambda c_, n: c_[0] < most * math.hypot(*c_), size=any_size, least=0.2)
        eye = EYE
        see = S.sight(o["pano"], (0.0, 0.0, EYE), 0.0)
        S.im.mem = mem
        if own:
            spin = into - math.degrees(math.atan2(own["normal"][1], own["normal"][0]))
            at = np.array(own["center"][:2])
        else:                                                               # no door in the picture: the wall behind the camera is taken for it
            spin, at = into, np.array([-float(np.clip(np.median(see[[11, 12, 13]]), 0.8, 3.5)), 0.0])
        a = math.radians(spin)
        pos = c - np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ at
        self.say(f"{room.slug}: its door is {'found %.1f m away at %.0f degrees, %.2f m tall' % (math.hypot(*at), math.degrees(math.atan2(at[1], at[0])), own['height']) if own else 'not in the picture, wall taken at %.1f m' % -at[0]}; the camera stands {eye:.2f} m high at {np.round(pos, 1)}, turned {spin:.0f}")
        C, N = torch.tensor(c, device="cuda").float(), torch.tensor(out, device="cuda").float()
        o.update(S.put(o["pano"], (*pos, eye), spin % 360, room.prompt, room.zone_id, inside=lambda p: (p[..., :2] - C) @ N < 0.03, sky=False, eye=eye))
        o.update(pos=(*pos, eye), head=spin % 360)
        door = {k: door[k] for k in ("center", "normal", "half_width", "height", "label")} | {"source_zone": source, "target_zone": room.zone_id}
        self.doors.append(door)
        return self.note(o, room.zone_id, room.slug)

    def enter(self, room, door: dict, source: int, nest, photo_of) -> None:
        """A shop behind its street door, and the back room behind the shop's inner door."""
        photo = photo_of(room.zone_id)
        self.S.inner = None
        if photo is not None and nest is not None:
            photo = self.S.shut(photo)
        o = self.add_room(room, door, source, photo)
        if nest is None:
            return
        front, where, facing, inner = np.array(door["center"][:2]), np.array(o["pos"][:2]), o["head"], self.S.inner
        # the photo says where the inner door is
        shown = lambda c: inner is None or abs(turn(math.degrees(math.atan2(*(c - where)[::-1])) - facing - inner)) < 20
        d = self.find_door(self.S.around(o["pano"], o["dist"], o["pos"], o["head"], o["spot"]), ["narrow interior door", "wooden door"],
                           lambda c, n: math.dist(c, front) > 1.2 and shown(c), size=((0.5, 1.6), (1.6, 3.0)), least=0.2)
        if d is None:
            self.say(f"{nest.slug}: NO DOOR FOUND in {room.slug}"); return
        self.say(f"{nest.slug}: door {({k: d[k] for k in ('center', 'normal', 'half_width', 'height', 'label', 'votes')})}, the way there is {100 * self.free(o, d['center'][:2]):.0f}% free")
        self.add_room(nest, d, room.zone_id, photo_of(nest.zone_id))

    def free(self, o: dict, to) -> float:
        """How much of the straight way from where a room was painted to a door is free for someone 0.6 m wide, 0..1."""
        from live.plan360 import sphere_dirs
        from .spot import TALL
        d = o["dist"][::2, ::2]
        p = d[..., None] * sphere_dirs(*d.shape, o["head"], TALL, d.device)
        to = torch.tensor([float(to[0] - o["pos"][0]), float(to[1] - o["pos"][1])], device=d.device)
        n = float(to.norm()); f = to / n
        z, along, aside = p[..., 2] + o["pos"][2], p[..., :2] @ f, p[..., 0] * -f[1] + p[..., 1] * f[0]
        hit = torch.isfinite(d) & (z > 0.2) & (z < 1.8) & (aside.abs() < 0.3) & (along > 0.2) & (along < n - 0.3)
        return 1.0 if n < 0.6 or int(hit.sum()) < 30 else float(torch.quantile(along[hit], 0.02)) / n

    def rooms(self, photo_of, only=None) -> None:
        inner = {a.visual_meta.get("street_index"): a for a in self.router.anchors if a.kind == "interior" and a.visual_meta.get("is_nested") == "1"}
        for room in [a for a in self.router.anchors if a.kind == "interior" and a.visual_meta.get("is_nested") != "1"]:
            if only and room.zone_id not in only or any(d["target_zone"] == room.zone_id for d in self.doors):
                continue
            i = int(room.visual_meta["street_index"])
            self.near(self.streets[i].center_xyz[:2], 30.0)
            door = self.street_door(room)
            if door is None:
                self.say(f"{room.slug}: NO DOOR FOUND on street {i + 1}"); continue
            self.say(f"{room.slug}: entrance {({k: door[k] for k in ('center', 'normal', 'half_width', 'height', 'label', 'votes', 'far')})}")
            self.near(door["center"][:2], 16.0)                             # a room needs the card more than the far end of the street does
            if door["far"] > 7:
                door = self.step_up(room, door)
            self.enter(room, door, self.streets[i].zone_id, inner.get(str(i)), photo_of)
            self.save()
        self.save()

    def drop(self, spots) -> None:
        """Take places out again."""
        mem = self.S.im.mem
        mem.frames = [f for f in mem.frames if f.spot not in spots]
        for s in self.placed:
            if s["spot"] in spots:
                (self.out / f"panos/{s['spot']:02d}_{s['name']}.jpg").unlink(missing_ok=True)
        mem._probe = []                                                     # made anew when first needed
        self.placed = [s for s in self.placed if s["spot"] not in spots]
        self.doors = [d for d in self.doors if any(s["zone"] == d["target_zone"] for s in self.placed)]

    def again(self, only=()) -> None:
        """Measure every street picture again, or only some, and keep the pictures: for when the measuring got better."""
        from PIL import Image
        mem, streets = self.S.im.mem, [s for s in self.placed if any(a.zone_id == s["zone"] for a in self.streets) and (not only or s["spot"] in only)]
        mem.frames = [f for f in mem.frames if f.spot not in {s["spot"] for s in streets}]
        for s in streets:
            self.near(s["pos"][:2])
            pic = np.asarray(Image.open(self.out / f"panos/{s['spot']:02d}_{s['name']}.jpg").convert("RGB")).copy()
            new = self.S.put(torch.from_numpy(pic).cuda().float() / 255, s["pos"], s["head"], self.text(s["zone"]), s["zone"])
            for f in mem.frames:
                f.spot = s["spot"] if f.spot == new["spot"] else f.spot
            self.say(f"{s['name']} {s['spot']} measured again: {({k: v for k, v in new.items() if k in ('sheets', 'joined', 'dropped', 'views_p90', 'memory_p90')})}")
        mem.frames.sort(key=lambda f: f.spot)
        if not only:
            self.save()

    def missing(self) -> None:
        """Measure the places whose picture is there but whose distances were never saved: a job stopped while saving is finished, nothing is painted twice."""
        from PIL import Image
        mem, rooms = self.S.im.mem, {a.zone_id: a for a in self.router.anchors if a.kind == "interior"}
        for s in [s for s in self.placed if s["spot"] not in {f.spot for f in mem.frames + self.far}]:
            self.near(s["pos"][:2])
            pic = np.asarray(Image.open(self.out / f"panos/{s['spot']:02d}_{s['name']}.jpg").convert("RGB")).copy()
            room, inside = rooms.get(s["zone"]), None
            if room:
                d = next(d for d in self.doors if d["target_zone"] == s["zone"])
                C, N = (torch.tensor(d[k], device="cuda").float() for k in ("center", "normal"))
                inside = lambda p, C=C[:2], N=N: (p[..., :2] - C) @ N < 0.03
            new = self.S.put(torch.from_numpy(pic).cuda().float() / 255, s["pos"], s["head"], room.prompt if room else self.text(s["zone"], shop=True), s["zone"],
                             inside=inside, sky=not room, **({"eye": s["pos"][2]} if room else {}))
            for f in mem.frames:
                f.spot = s["spot"] if f.spot == new["spot"] else f.spot
            self.say(f"{s['name']} {s['spot']} measured, its distances were missing")
        self.save()

    # ------------------------------------------------------------------ result
    def near(self, p, reach: float = 27.0) -> None:
        """Leave only the places round `p` on the card: thirty of them and the painter don't fit together."""
        mem = self.S.im.mem
        everything = sorted(mem.frames + self.far, key=lambda f: f.spot)
        self.S.least = 1 + max((f.spot for f in everything), default=-1)
        close = {s["spot"] for s in self.placed if math.dist(p, s["pos"][:2]) < reach}

        def move(f, to):
            if f.depth.device.type != to:
                for k in ("rgb", "depth", "own", "c2w", "K", "tex"):
                    setattr(f, k, getattr(f, k).to(to))
                f.mesh = tuple(m.to(to) for m in f.mesh)
            return f
        self.far = [move(f, "cpu") for f in everything if f.spot not in close]
        torch.cuda.empty_cache()
        mem.frames, mem._probe = [move(f, "cuda") for f in everything if f.spot in close], []

    def pave(self) -> None:
        """The four streets are level: nothing in them lies below the ground, where a player would fall in. Steps and hollows that the measuring dug go flat;
        what lies outside the block, such as water behind its wall, stays low."""
        ways = {a.zone_id for a in self.streets}
        (x0, x1), (y0, y1) = self.x, self.y
        for f in self.S.im.mem.frames:
            if f.zone not in ways or getattr(f, "paved", False):
                continue
            f.paved = True
            ray, z = pixel_rays(f.K, *f.depth.shape) @ f.c2w[:3, :3].T, torch.where(torch.isfinite(f.depth), f.depth, 0.0)[..., None]
            p = f.c2w[:3, 3] + z * ray
            x, y = p[..., 0], p[..., 1]
            box = lambda a: (x > x0 - a) & (x < x1 + a) & (y > y0 - a) & (y < y1 + a)
            low = (z[..., 0] > 0) & (p[..., 2] < -0.12) & (ray[..., 2] < -1e-3) & box(ROAD) & ~box(-5.0)
            if bool(low.any()):
                f.depth = torch.where(low, -f.c2w[2, 3] / ray[..., 2], f.depth)

    def save(self) -> None:
        here = self.S.im.mem.frames
        self.S.im.mem.frames = sorted(here + self.far, key=lambda f: f.spot)
        now = ({id(f) for f in self.S.im.mem.frames}, json.dumps([self.placed, self.doors]))
        if now == self.kept:                                                # nothing new since the last time
            self.S.im.mem.frames = here; return
        self.pave()
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "scene.txt").write_text(self.text(self.streets[0].zone_id))
        (self.out / "spots.json").write_text(json.dumps(self.placed, indent=1))
        (self.out / "doors.json").write_text(json.dumps(self.doors, indent=1))
        self.S.im.mem.save(self.out / "mem")
        self.S.im.mem.frames, self.kept = here, now

    @torch.no_grad()
    def walk(self, places, name: str, zones=None, sky=True, h: int = 704, w: int = 1280) -> None:
        """A sheet of what memory shows: one row per (x, y, heading), as is and with its gaps filled."""
        from PIL import Image
        rows = []
        for x, y, a in places:
            r = [self.S.im.mem.render(look_pose((x, y, EYE), a + b), self.S.im.K, h, w, None, allow_sky=sky, zones=zones) for b in (0, 90, 180, 270)]
            rows.append(torch.cat([(q["rgb"] * q["known"][..., None])[::2, ::2] for q in r], 1))
        Image.fromarray((torch.cat(rows) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()).save(self.out / name, quality=88)


def main(spec, out, what="all", seed=0, drop=""):
    from PIL import Image
    from live.gpu import gpu_lock
    from .imagine import Imaginer, Painter
    from .lift import Lifter
    H, W, t0 = 704, 1280, time.time()
    if (Path(out) / "HOLD").exists():
        return print("held")
    load = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
    with gpu_lock(), torch.no_grad():
        judge = None
        if (Path(__file__).resolve().parents[1] / "eval/weights/broken.pt").exists():
            from eval.broken import Broken
            judge = Broken().pano
        L, P = Lifter(), None if what == "again" else Painter(fast=True)
        say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
        lens = lambda p: L(p)["K"].cpu().numpy()
        S = Spots(None, say, judge)
        B = Block(spec, out, S, say)
        B.seed = int(seed)
        say("pictures:", {B.zones[z].slug: p.name for z, p in B.refs.items()})
        photos = {z: load(p) for z, p in B.refs.items()}
        first = B.streets[0].zone_id
        mem, ims = Memory(), {}

        def use(zone):                                                      # every picture has its own lens
            k = zone if zone in photos else first
            if k not in ims:
                ims[k] = Imaginer(mem, lens(photos[k]), H, W, painter=P, lifter=L)
            S.im = ims[k]

        def photo_of(zone):
            use(zone); return photos.get(zone)
        done = Path(out) / "mem"
        if done.exists():
            loaded = Memory.load(done); mem.frames, mem._probe, mem.sky, mem.edits = loaded.frames, loaded._probe, loaded.sky, loaded.edits
            B.placed, B.doors = (json.loads((Path(out) / n).read_text()) for n in ("spots.json", "doors.json"))
            say(f"{len(B.placed)} spots and {len(B.doors)} doors already there")
        if drop:
            use(first)
            gone, gaps = {int(v.rstrip("xf")): v.endswith("x") for v in drop.split(",") if not v.endswith("m")}, Path(out) / "left_out.json"
            B.loose = [s["pos"][:2] for s in B.placed if f"{s['spot']}f" in drop.split(",")]             # f: nothing remembered is held as it is
            old = json.loads(gaps.read_text()) if gaps.exists() else []
            gaps.write_text(json.dumps(old + [s["pos"][:2] for s in B.placed if gone.get(s["spot"])]))
            B.drop(list(gone))
            if again := [int(v[:-1]) for v in drop.split(",") if v.endswith("m")]:                       # m: only measured again, before anything is painted next to it
                B.again(again)
            say(f"places {drop} taken out")
        if what == "missing":
            use(first); B.missing(); return
        if what == "again":
            use(first); B.again(); return
        have = {(s["zone"], s["name"]) for s in B.placed}
        for i, a in enumerate(B.streets if what in ("all", "block") else B.streets[:1]):
            if (a.zone_id, f"street{i + 1}") not in have:
                B.fresh(i, photo_of(a.zone_id)); B.save()
        use(first)
        if what in ("rooms", "insides", "all"):                             # rooms: the first shop's. insides: every shop's, and no street is touched
            B.rooms(photo_of, None if what != "rooms" else [r.zone_id for r in B.router.anchors if r.kind == "interior" and r.visual_meta["street_index"] == "0" and r.visual_meta.get("is_nested") != "1"])
        use(first)
        if what == "street":                                                # 16 m each way from the first spot, along the first street
            x0 = B.placed[0]["pos"][0]
            B.grow(lambda s: s[0] == 0 and 0 < abs(s[1][0] - x0) < 17)
        if what in ("all", "block"):                                        # block: the streets only
            B.grow()
        B.save()
        say(f"done: {len(B.placed)} spots, {len(B.doors)} doors, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main(*sys.argv[1:])
