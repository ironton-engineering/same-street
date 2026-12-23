"""A walkable block, made from a district's text and pictures. No district has code of its own.

  neural/.venv/bin/python -m neural.block <spec folder> <out folder> [rooms|street|all]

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
from .spot import Spots, surround

EYE = 1.65
CROSS = ("Standing in the middle of a crossroads: two streets meet here at a right angle and each of them runs straight on. ")
DOOR = 2.05         # metres, the usual height of a door
ROAD = 3.0          # nothing may stand within this many metres of a street's centre line


def turn(a: float) -> float:
    return (a + 180) % 360 - 180


def words_of(path: Path) -> set[str]:
    return set(re.split(r"[^a-z]+", path.stem.lower())) - {""}


class Block:
    def __init__(self, spec, out, spots: Spots, say=print):
        from world.compiler import parse_district_ir_from_prose
        from world.context_router import ContextRouter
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
        self.placed, self.doors, self.zones = [], [], {a.zone_id: a for a in self.router.anchors}
        (self.out / "panos").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ text
    def text(self, zone: int, corner: bool = False) -> str:
        a = self.zones[zone]
        t = self.router.route(room_id=None, pos_xyz=a.center_xyz, yaw=0.0, action_intent="")["prompt_station"]
        shop = next((b.facade_caption for b in self.ir.enterable_buildings if a.kind == "street" and b.street_index == self.streets.index(a) and zone not in self.refs), "")
        if shop:                                                            # a street without a picture still has to show its shop
            t = t.replace("Surrounded", "One building is a shop with a shut entrance door: " + re.split(r"\bIn(?:side)?\b[:.]", shop)[0].split(". ", 1)[-1].strip().rstrip(".").removesuffix(" In").rstrip(".") + ". Surrounded", 1)
        return (CROSS if corner else "") + t

    # ------------------------------------------------------------------ streets
    def in_a_street(self, pts, least: float = 0.35, most: float = 12.0):
        """True for points standing in the way: inside one of the four streets, above the ground."""
        x, y, z = pts.unbind(-1)
        (x0, x1), (y0, y1) = self.x, self.y
        in_x, in_y = (x > x0 - ROAD) & (x < x1 + ROAD), (y > y0 - ROAD) & (y < y1 + ROAD)
        way = (in_x & (((y - y0).abs() < ROAD) | ((y - y1).abs() < ROAD))) | (in_y & (((x - x0).abs() < ROAD) | ((x - x1).abs() < ROAD)))
        return way & (z > least) & (z < most)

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
        o = self.S.first(photo, (0.0, 0.0, EYE), head, self.text(a.zone_id), seeds=range(4), zone=a.zone_id, place=self.corner_or_middle(i, head))
        return self.note(o, a.zone_id, f"street{i + 1}")

    def note(self, o: dict, zone: int, name: str) -> dict:
        from PIL import Image
        self.placed.append({"pos": [float(v) for v in o["pos"]], "head": float(o["head"]), "zone": zone, "spot": o["spot"], "name": name})
        Image.fromarray((o["pano"] * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()).save(self.out / f"panos/{o['spot']:02d}_{name}.jpg", quality=90)
        show = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in o.items() if k in ("same", "worst", "worst_at", "broken", "tried", "seconds", "lean_was", "lean", "views_p90", "memory_p90", "walls")}
        self.say(f"{name} at {[round(v, 1) for v in o['pos']]}, facing {o['head']:.0f}: {show}")
        return o

    def stops(self) -> list[tuple[int, tuple[float, float], bool]]:
        """Every place on the loop: street, position, is it a corner. Three steps from the middle of a street to its corner."""
        out = []
        for i, a in enumerate(self.streets):
            m, half = np.array(a.center_xyz[:2]), (self.x[1] if self.flat[i] else self.y[1])
            d = np.array([1.0, 0.0]) if self.flat[i] else np.array([0.0, 1.0])
            out += [(i, tuple(m + d * half * k / 3), False) for k in (-2, -1, 0, 1, 2)]
        out += [(0 if y == self.y[0] else 2, (x, y), True) for x in self.x for y in self.y]
        return out

    def grow(self, only=None, steps: int = 9) -> None:
        """Paint what is left, always next to something fresh: nearest first, and what lies between two of them last."""
        have = lambda p: any(math.dist(p, s["pos"][:2]) < 3.0 for s in self.placed)
        depth = {tuple(s["pos"][:2]): 0 for s in self.placed}
        left = [s for s in self.stops() if not have(s[1]) and (only is None or only(s))]
        while left and steps:
            def key(s):
                near = min(depth, key=lambda q: math.dist(q, s[1]))
                return (s[2], depth[near], math.dist(near, s[1]))
            s = min(left, key=key); left.remove(s)
            i, p, corner = s
            near = min(depth, key=lambda q: math.dist(q, p))
            zone = self.streets[i].zone_id
            along = 0.0 if self.flat[i] else 90.0
            o = self.S.along((*p, EYE), along, self.text(zone, corner), zone=zone, hide=self.in_a_street)
            self.note({**o, "pos": (*p, EYE), "head": along}, zone, f"street{i + 1}{'_corner' if corner else ''}")
            depth[p] = depth[near] + 1
            self.save()

    # ------------------------------------------------------------------ doors and rooms
    def find_door(self, frames, queries, wants=lambda c, n: True, size=((0.6, 2.6), (1.7, 3.2)), least: float = 0.25):
        """The best door in these pictures: a flat upright thing of a door's size, measured by a plane through its own points and its frame."""
        from world.affordances import GroundingDinoDetector
        if not hasattr(self, "eye"):
            self.eye = GroundingDinoDetector(device="cuda", local_files_only=True)
        found = []
        for f in frames:
            h, w = f.depth.shape
            rays = pixel_rays(f.K, h, w) @ f.c2w[:3, :3].T
            for det in self.eye.detect(f.rgb, queries=queries, max_side=1280):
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
                look = float((eye[:2] - c) @ n) / max(far, 1e-3)
                if not (size[0][0] < wide < size[0][1] and size[1][0] < tall < size[1][1] and -0.6 < float(foot[2]) < 0.6 and look > 0.25):
                    continue
                c, n = c.cpu().numpy(), n.cpu().numpy()
                if wants(c, n):
                    found.append({"center": [float(c[0]), float(c[1]), tall / 2], "normal": [float(n[0]), float(n[1])], "half_width": wide / 2, "height": tall,
                                  "label": det["label"], "score": float(det["score"]), "far": far, "spot": f.spot})
        # one door is seen in several pictures: they vote together
        for d in found:
            d["votes"] = sum(e["score"] for e in found if math.dist(d["center"][:2], e["center"][:2]) < 0.7)
        return max(found, key=lambda d: d["votes"] + d["score"] - 0.02 * d["far"], default=None)

    def spot_frames(self, pred):
        return [f for f in self.S.im.mem.frames if f.spot is not None and abs(float(f.c2w[2, 2])) < 0.1 and pred(f)]

    def street_door(self, room) -> dict | None:
        """The entrance to a shop: on its street, on the block's side."""
        i = int(room.visual_meta["street_index"])
        c0 = np.array([sum(self.x) / 2, sum(self.y) / 2])
        inward = lambda c, n: float(np.dot(c0 - c, -n)) > 0 and not self.on_road(c)
        zone = self.streets[i].zone_id
        fresh = [s["spot"] for s in self.placed if s["zone"] == zone][:1]
        for spots in (fresh, [s["spot"] for s in self.placed if s["zone"] == zone]):
            d = self.find_door(self.spot_frames(lambda f: f.spot in spots), ["glass entrance door", "shop door"], inward)
            if d:
                return d
        return None

    def step_up(self, room, door: dict) -> dict:
        """A door found from far away is only roughly placed, and the front round it is blurred up close: paint one more place right in front of it and
        look again from there."""
        i = int(room.visual_meta["street_index"])
        c, n = np.array(door["center"][:2]), np.array(door["normal"])
        p, zone = c + 4.5 * n, self.streets[i].zone_id
        o = self.S.along((*p, EYE), math.degrees(math.atan2(-n[1], -n[0])) % 360, self.text(zone), zone=zone, hide=self.in_a_street, fine=True)
        self.note({**o, "pos": (*p, EYE), "head": math.degrees(math.atan2(-n[1], -n[0])) % 360}, zone, f"street{i + 1}_door")
        near = lambda c_, n_: math.dist(c_, c) < 2.5 and float(n_ @ n) > 0.7
        d = self.find_door(self.S.around(o["pano"], o["dist"], (*p, EYE), math.degrees(math.atan2(-n[1], -n[0])) % 360, o["spot"]), ["glass entrance door", "shop door"], near)
        self.say(f"{room.slug}: from {door['far']:.0f} m the door was at {np.round(c, 1)}, from {4.5} m it is " + ("not found, first place kept" if d is None else f"at {np.round(d['center'][:2], 1)}"))
        return d or door

    def on_road(self, c) -> bool:
        return any(abs(c[0] - x) < ROAD and self.y[0] - ROAD < c[1] < self.y[1] + ROAD for x in self.x) or any(abs(c[1] - y) < ROAD and self.x[0] - ROAD < c[0] < self.x[1] + ROAD for y in self.y)

    def add_room(self, room, door: dict, source: int, photo=None) -> dict:
        """Paint the room, find its own front door in the picture, and stand the room so that this door is the one that was found outside."""
        S, private = self.S, room.visual_meta.get("is_nested") == "1"
        c, out = np.array(door["center"][:2]), np.array(door["normal"])
        into = math.degrees(math.atan2(-out[1], -out[0]))
        o = S.room(photo, (0.0, 0.0, EYE), 0.0, room.prompt, private=private, zone=room.zone_id, store=False)
        # measured on its own first, in a memory of its own, standing at the origin and looking along +x
        mem = S.im.mem
        S.im.mem = Memory()
        dist = S.put(o["pano"], (0.0, 0.0, EYE), 0.0, room.prompt, room.zone_id, sky=False)["dist"]
        views = S.around(o["pano"], dist, (0.0, 0.0, EYE), 0.0)
        away = lambda c_, n: c_[0] < 0.5 * math.hypot(*c_)                  # more than 60 degrees from where the picture looks: there it would be in it
        own = None
        for ask in (["wooden door", "door"],) if private else (["glass entrance door"], ["door", "shop door"]):
            own = own or self.find_door(views, ask, away, size=((0.5, 2.8), (1.5, 3.4)), least=0.2)
        eye = EYE * float(np.clip(DOOR / own["height"], 0.7, 1.25)) if own else EYE      # the picture may be taken from lower or higher: a door is 2.05 m
        see = S.sight(o["pano"], (0.0, 0.0, EYE), 0.0)
        S.im.mem = mem
        if own:
            spin = into - math.degrees(math.atan2(own["normal"][1], own["normal"][0]))
            at = np.array(own["center"][:2]) * eye / EYE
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

    def rooms(self, photo_of, only=None) -> None:
        inner = {a.visual_meta.get("street_index"): a for a in self.router.anchors if a.kind == "interior" and a.visual_meta.get("is_nested") == "1"}
        for room in [a for a in self.router.anchors if a.kind == "interior" and a.visual_meta.get("is_nested") != "1"]:
            if only and room.zone_id not in only or any(d["target_zone"] == room.zone_id for d in self.doors):
                continue
            i = int(room.visual_meta["street_index"])
            door = self.street_door(room)
            if door is None:
                self.say(f"{room.slug}: NO DOOR FOUND on street {i + 1}"); continue
            self.say(f"{room.slug}: entrance {({k: door[k] for k in ('center', 'normal', 'half_width', 'height', 'label', 'votes', 'far')})}")
            if door["far"] > 7:
                door = self.step_up(room, door)
            photo = photo_of(room.zone_id)
            if photo is not None and str(i) in inner:
                photo = self.S.shut(photo)
            o = self.add_room(room, door, self.streets[i].zone_id, photo)
            nest = inner.get(str(i))
            if nest is None:
                continue
            front = np.array(door["center"][:2])
            S_around = lambda q: self.S.around(q["pano"], q["dist"], q["pos"], q["head"], q["spot"])
            d = self.find_door(S_around(o), ["narrow interior door", "wooden door"], lambda c, n: math.dist(c, front) > 1.2, size=((0.5, 1.6), (1.6, 3.0)), least=0.2)
            if d is None:
                self.say(f"{nest.slug}: NO DOOR FOUND in {room.slug}"); continue
            self.say(f"{nest.slug}: door {({k: d[k] for k in ('center', 'normal', 'half_width', 'height', 'label', 'votes')})}")
            self.add_room(nest, d, room.zone_id, photo_of(nest.zone_id))
        self.save()

    # ------------------------------------------------------------------ result
    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "scene.txt").write_text(self.text(self.streets[0].zone_id))
        (self.out / "spots.json").write_text(json.dumps(self.placed, indent=1))
        (self.out / "doors.json").write_text(json.dumps(self.doors, indent=1))
        self.S.im.mem.save(self.out / "mem")

    @torch.no_grad()
    def walk(self, places, name: str, zones=None, sky=True, h: int = 704, w: int = 1280) -> None:
        """A sheet of what memory shows: one row per (x, y, heading), as is and with its gaps filled."""
        from PIL import Image
        rows = []
        for x, y, a in places:
            r = [self.S.im.mem.render(look_pose((x, y, EYE), a + b), self.S.im.K, h, w, None, allow_sky=sky, zones=zones) for b in (0, 90, 180, 270)]
            rows.append(torch.cat([(q["rgb"] * q["known"][..., None])[::2, ::2] for q in r], 1))
        Image.fromarray((torch.cat(rows) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()).save(self.out / name, quality=88)


def main(spec, out, what="all"):
    from PIL import Image
    from live.gpu import gpu_lock
    from .imagine import Imaginer, Painter
    from .lift import Lifter
    H, W, t0 = 704, 1280, time.time()
    load = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
    with gpu_lock(), torch.no_grad():
        judge = None
        if (Path(__file__).resolve().parents[1] / "eval/weights/broken.pt").exists():
            from eval.broken import Broken
            judge = Broken().pano
        L, P = Lifter(), Painter(fast=True)
        say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
        lens = lambda p: L(p)["K"].cpu().numpy()
        S = Spots(None, say, judge)
        B = Block(spec, out, S, say)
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
        have = {(s["zone"], s["name"]) for s in B.placed}
        for i, a in enumerate(B.streets if what == "all" else B.streets[:1]):
            if (a.zone_id, f"street{i + 1}") not in have:
                B.fresh(i, photo_of(a.zone_id)); B.save()
        use(first)
        if what in ("rooms", "all"):
            B.rooms(photo_of, None if what == "all" else [r.zone_id for r in B.router.anchors if r.kind == "interior" and r.visual_meta["street_index"] == "0" and r.visual_meta.get("is_nested") != "1"])
        use(first)
        if what == "street":                                                # 16 m each way from the first spot, along the first street
            x0 = B.placed[0]["pos"][0]
            B.grow(lambda s: s[0] == 0 and 0 < abs(s[1][0] - x0) < 17)
        if what == "all":
            B.grow()
        B.save()
        say(f"done: {len(B.placed)} spots, {len(B.doors)} doors, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main(*sys.argv[1:])
