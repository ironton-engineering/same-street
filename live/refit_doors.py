"""Look at every door of a painted street folder once more, in its finished pictures, before anyone walks through it. Processor only, about 1 minute.

A shop door is found while the front is still being painted, and may end up on the display window beside it. Here it is measured again in the stored
pictures of the nearest place, and so is the same door as the room behind it shows it. The rooms are then moved as one piece until the two doors
are one. The inner one is noted too (`inner` in doors.json), so the leaf shows its own inner face when it swings.

python -m live.refit_doors <street folder>      -> doors.json, spots.json, mem/kf_*.npz of the rooms that moved; the old doors stay in doors_before.json"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

OUTSIDE, INSIDE = ["glass entrance door", "shop door"], ["wooden door", "door", "glass entrance door"]


def views(folder: Path, zone: int, spot=None):
    """The level pictures of a place."""
    out = []
    for p in sorted((folder / "mem").glob("kf_*.npz")):
        with np.load(p) as z:
            m = json.loads(str(z["meta"]))
            if m.get("zone") == zone and (spot is None or m.get("spot") == spot) and abs(float(z["c2w"][2, 2])) < 0.1:
                out.append(SimpleNamespace(rgb=torch.from_numpy(z["rgb"]), depth=torch.from_numpy(z["depth"]).float(), c2w=torch.from_numpy(z["c2w"]).float(),
                                           K=torch.from_numpy(z["K"]).float(), spot=m.get("spot")))
    return out


def quad(center, normal, half, tall):
    """Corners in the order of a leaf in world/emergent.py: add_doors."""
    n, c = np.array(normal[:2]) / np.hypot(*normal[:2]), np.array(center[:2])
    s = np.array([n[1], -n[0]]) * half
    return [[*(c - s), 0.0], [*(c + s), 0.0], [*(c + s), tall], [*(c - s), tall]]


def close_up(f, box, tall: float):
    """A door so near that its foot and top are cut off: where it stands and how wide it is, from the points in the box; as tall as the one it belongs to."""
    from neural.memory import pixel_rays
    (h, w), (x0, y0, x1, y1) = f.depth.shape, (float(v) for v in box)
    if x0 < 6 or x1 > w - 6 or y1 < h - 6:
        return None
    rays, eye = (pixel_rays(f.K, h, w) @ f.c2w[:3, :3].T).numpy(), f.c2w[:3, 3].numpy()
    cut = np.s_[int(max(0, y0)):int(y1):6, int(x0):int(x1):6]
    z = f.depth.numpy()[cut]
    p = (eye + z[..., None] * rays[cut])[np.isfinite(z)][:, :2]
    if len(p) < 200:
        return None
    rng, best = np.random.default_rng(0), (0, None, None)
    for a, b in p[rng.integers(len(p), size=(300, 2))]:
        if (l := np.hypot(*(b - a))) > 0.1:
            n = np.array([a[1] - b[1], b[0] - a[0]]) / l
            on = (np.abs((p - a) @ n) < 0.04).mean()
            best = max(best, (on, tuple(n), float(a @ n)), key=lambda q: q[0])
    on, n, k = best
    if on < 0.5:
        return None
    n = np.array(n) * np.sign(eye[:2] @ n - k)
    k = k * (1 if n @ np.array(best[1]) > 0 else -1)
    l, r = (eye[:2] + rays[h // 2, int(x)][:2] * (k - eye[:2] @ n) / (rays[h // 2, int(x)][:2] @ n) for x in (x0, x1))
    return dict(center=(l + r) / 2, normal=n, half_width=float(np.hypot(*(l - r))) / 2, height=tall, score=float(on))


def refit(folder, detector=None, say=print, least: float = 0.15, tries: int = 24) -> list[dict]:
    from neural.block import Block
    from world.affordances import GroundingDinoDetector
    folder = Path(folder)
    doors, spots = (json.loads((folder / n).read_text()) for n in ("doors.json", "spots.json"))
    was, eye, seen = json.dumps(doors, indent=1), detector or GroundingDinoDetector(device="cpu", local_files_only=True), {}
    rooms = {d["target_zone"] for d in doors}

    def detect(rgb, queries, max_side):
        k = (rgb.numpy().tobytes()[:200000:97], tuple(queries))
        if k not in seen:
            seen[k] = eye.detect(rgb, queries=queries, max_side=max_side)
        return seen[k]
    me = SimpleNamespace(S=SimpleNamespace(detector=lambda: SimpleNamespace(detect=detect)))

    def look(zone, c, n, asks, far, size, tall):
        """The door near c. Its plane is fitted through points picked at random, and through glass that fails more often than not: many tries, then a vote."""
        near = min((q for q in spots if q["zone"] == zone), key=lambda q: math.dist(q["pos"][:2], c))
        toward = [f for f in views(folder, zone, near["spot"]) if (v := c - f.c2w[:2, 3].numpy()) @ f.c2w[:2, 2].numpy() > 0.5 * np.hypot(*v)]
        found = []
        for k in range(tries):
            torch.manual_seed(k)
            found += Block.find_door(me, toward, asks, lambda c_, n_: math.dist(c_, c) < far and float(n_ @ n) > 0.6, size=size, every=True)
        if not found:                                                  # small rooms: one stands right in front of it
            fits = lambda q: q is not None and math.dist(q["center"], c) < far and float(q["normal"] @ n) > 0.6 and size[0][0] < 2 * q["half_width"] < size[0][1]
            found = [{**q, "score": float(e["score"]) * q["score"]} for f in toward for e in detect(f.rgb, asks, 1280) if e["score"] > 0.25 and fits(q := close_up(f, e["box_xyxy"], tall))]
        if not found:
            return None
        group = lambda d: [e for e in found if math.dist(d["center"][:2], e["center"][:2]) < 0.4]
        best = group(max(found, key=lambda d: sum(e["score"] for e in group(d))))
        mid = lambda f: np.median([f(e) for e in best], axis=0)
        m = mid(lambda e: e["normal"][:2])
        return dict(center=mid(lambda e: e["center"][:2]), normal=m / np.hypot(*m), half_width=float(mid(lambda e: e["half_width"])), height=float(mid(lambda e: e["height"])), votes=len(best))

    for d in doors:
        c, n = np.array(d["center"][:2]), np.array(d["normal"][:2]) / np.hypot(*d["normal"][:2])
        own = look(d["target_zone"], c, -n, INSIDE, 1.2, ((0.4, 3.0), (1.5, 4.6)), d["height"])              # first, while the room still stands where it was put
        new = look(d["source_zone"], c, n, OUTSIDE, 2.5, ((0.6, 3.0), (1.7, 4.2)), d["height"]) if d["source_zone"] not in rooms else None
        tell = lambda q: "not in the picture" if q is None else f"at {np.round(q['center'], 2)}, {2 * q['half_width']:.2f} m wide, {q['height']:.2f} m tall ({q['votes']} votes)"
        say(f"door to {d['target_zone']}: was at {np.round(c, 2)}, {2 * d['half_width']:.2f} m wide, {d['height']:.2f} m tall; from outside {tell(new) if d['source_zone'] not in rooms else 'kept'}; from inside {tell(own)}")
        wide = new["half_width"] if new is not None else d["half_width"]
        if own is not None and (own["votes"] < 3 or not 0.55 < own["half_width"] / wide < 1.6):          # one lucky hit on a tiled wall: the leaf wore tiles, and the room was turned to fit
            say("  the one from inside is not believed"); own = None
        c2, n2 = (c, n) if new is None else (new["center"], new["normal"])
        if new is not None:
            d.update(center=[*c2.tolist(), new["height"] / 2], normal=n2.tolist(), half_width=new["half_width"], height=new["height"])
        c1, n1 = (c, n) if own is None else (own["center"], -own["normal"])                     # the room's own door comes to stand in this one
        a = (math.atan2(n2[1], n2[0]) - math.atan2(n1[1], n1[0]) + math.pi) % (2 * math.pi) - math.pi
        if math.dist(c1, c2) > least or abs(math.degrees(a)) > 6:
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            move = lambda p: (c2 + R @ (np.array(p[:2]) - c1)).tolist()
            say(f"  what lies behind it moves {math.dist(c1, c2):.2f} m and turns {math.degrees(a):.0f} degrees")
            behind, more = {d["target_zone"]}, True
            while more:
                more = {e["target_zone"] for e in doors if e["source_zone"] in behind} - behind
                behind |= more
            for e in doors:
                if e["source_zone"] in behind:
                    e["center"][:2], e["normal"][:2] = move(e["center"]), (R @ np.array(e["normal"][:2])).tolist()
            for q in spots:
                if q["zone"] in behind:
                    q["pos"][:2], q["head"] = move(q["pos"]), (q["head"] + math.degrees(a)) % 360
            T = np.eye(4)
            T[:2, :2], T[:2, 3] = R, c2 - R @ c1
            for p in sorted((folder / "mem").glob("kf_*.npz")):
                with np.load(p) as z:
                    k = dict(z)
                if json.loads(str(k["meta"])).get("zone") in behind:
                    k["c2w"] = (T @ k["c2w"].astype(float)).astype(k["c2w"].dtype)
                    np.savez_compressed(p, **k)
            c1 = c2
        d["inner"] = own and quad(c1, n2, own["half_width"], own["height"])
    if json.dumps(doors, indent=1) != was:
        if not (folder / "doors_before.json").exists():
            (folder / "doors_before.json").write_text(was)
        (folder / "doors.json").write_text(json.dumps(doors, indent=1))
        (folder / "spots.json").write_text(json.dumps(spots, indent=1))
    return doors


if __name__ == "__main__":
    torch.set_num_threads(10)
    refit(sys.argv[1])
