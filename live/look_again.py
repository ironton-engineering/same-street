"""What the painting had to offer at any second of a walk, worked out on the processor with the game's own guide (tests/cpu_card.py):
how much of the view nobody painted, how much was painted but thrown away as too blurred, and how much was held.

python live/look_again.py <street folder> <run folder with frames.f64 and video.mp4> <seconds, comma separated> [open=door:1,door:2] [closed_from=239.2] [faint=1] [out=picture.jpg]"""
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import cpu_card  # noqa: F401  before the memory is loaded
import numpy as np
import torch

from neural.film import Door, Painted, Recall
from world.emergent import EmergentWorld

torch.set_num_threads(16)
street, run, secs = Path(sys.argv[1]), Path(sys.argv[2]), [float(x) for x in sys.argv[3].split(",")]
G = dict(a.split("=", 1) for a in sys.argv[4:])
poses = np.fromfile(run / "frames.f64").reshape(-1, 18); poses, old = poses[:, :16].reshape(-1, 4, 4), poses[:, 17]
K = np.array(json.loads((run / "K.json").read_text())); spots = json.loads((street / "spots.json").read_text())
rooms = {d["target_zone"] for d in json.loads((street / "doors.json").read_text())}
at = np.array([poses[int(s * 24)][:2, 3] for s in secs])
near = {q["spot"] for q in spots if q["zone"] in rooms} | {spots[i]["spot"] for p in at for i in sorted((i for i, q in enumerate(spots) if q["zone"] not in rooms), key=lambda i: np.hypot(*(np.array(spots[i]["pos"][:2]) - p)))[:4]}
events = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines()] if (run / "events.jsonl").exists() else []


def room_at(s):
    """The zone of the player at second s, from what the scripted player wrote down."""
    e = [e for e in events if e["what"] in ("entered", "left") and e["frame"] / 24 <= s]
    return zones.get(e[-1].get("now_in")) if e else None


with tempfile.TemporaryDirectory(dir=ROOT / "live/out") as d:            # only the places in reach: loading all takes minutes
    for p in sorted((street / "mem").glob("kf_*.npz")):
        with np.load(p) as z:
            if json.loads(str(z["meta"]))["spot"] in near: (Path(d) / p.name).symlink_to(p.resolve())
    (Path(d) / "sky.npz").symlink_to((street / "mem/sky.npz").resolve())
    if (street / "mem/edits.json").exists(): (Path(d) / "edits.json").symlink_to((street / "mem/edits.json").resolve())
    Painted.__init__.__defaults__ = ("cpu", 9999)
    hint = Painted.load(Path(d), device="cpu")
print(f"{time.strftime('%T')} {len(hint.frames)} painted pictures of places {sorted(near)}", flush=True)
spec = (street / "spec.txt").read_text().strip() if (street / "spec.txt").exists() else "coral_mile"
w = EmergentWorld.from_spec(ROOT / "specs" / spec, device="cpu", memory=None); w.add_doors(json.loads((street / "doors.json").read_text()))
zones = {a.name: a.zone_id for a in w.router.anchors} | {q["name"]: q["zone"] for q in spots if q["zone"] in rooms}
rec = Recall(hint, None, K); rec.faint = G.get("faint") == "1"; rec.sky_hold = 0.55
shown = []
for s in secs:
    p = poses[int(s * 24)]; t0 = time.time()
    w.player.pos[:] = p[:3, 3] - [0, 0, 1.65]; w.player.room_id = room_at(s)
    for a in w.affordances.items.values():
        a.state = "open" if any(e["what"] == "door_used" and e["key"] == a.state_key for e in events if e["frame"] / 24 <= s) and [e["state"] for e in events if e["what"] == "door_used" and e["key"] == a.state_key and e["frame"] / 24 <= s][-1] == "open" else "closed"
    inside = w.player.room_id is not None
    rec.doors = [Door(q, hint._t) for q in w.doorways()]; own = w.own_zone_ids()
    z2, sky, doors = rec.side(p, own, not inside)
    kept = {}                                                          # everything is drawn once, by the guide itself
    rec.painted = lambda *a, **k: kept.setdefault("b", Recall.painted(rec, *a, **k))
    hint.render = lambda *a, **k: (r := Painted.render(hint, *a, **k), "raw" in kept or hint._only is not None or kept.update(raw=r))[0]
    g = rec.guide(p, state=dict(w.state), allow_sky=not inside, zones=own, hold=True); b, raw = kept["b"], kept["raw"]
    sure, isky = rec._sure(b), torch.isinf(b["depth"]); solid = b["known"] & ~isky; made = b["src"] == -2 if "src" in b else torch.zeros_like(sure)
    share = lambda m: 100 * float(m.float().mean()); lost = solid & ~sure & ~made
    q = min(spots, key=lambda q: np.hypot(*(np.array(q["pos"][:2]) - p[:2, 3])) + 99 * (q["zone"] != (w.player.room_id if inside else 1) and (inside or q["zone"] in rooms)))
    print(f"{s:6.1f} s at {np.round(p[:2, 3], 2)} looking {np.degrees(np.arctan2(p[1, 2], p[0, 2])):4.0f} in {w.player.room_id or 'the street'}, {np.hypot(*(np.array(q['pos'][:2]) - p[:2, 3])):.1f} m from place {q['spot']}, {'recalled' if old[int(s * 24)] > 0 else 'new'} | "
          f"unpainted {share(~b['known']):3.0f}%, filled from the room's circle {share(made):3.0f}% (its own pictures left open {share(~raw['known']):3.0f}%), sky {share(isky):3.0f}%, "
          f"too blurred to be held {share(lost):3.0f}% (nearer than 2 m {share(lost & (b['depth'] < 2)):3.0f}%), held {share(solid & sure & ~made):3.0f}% | starts from: hold>.7 {share(g['hold'] > .7):.0f}, >.4 {share((g['hold'] > .4) & (g['hold'] <= .7)):.0f}, >.25 {share((g['hold'] > .25) & (g['hold'] <= .4)):.0f}, noise {share(g['hold'] <= .25):.0f}%  [{time.time() - t0:.0f} s]", flush=True)
    mark = g["rgb"].clone(); mark[~b["known"]] = mark[~b["known"]] * .3 + mark.new_tensor([.7, 0, .7]); mark[made] = mark[made] * .6 + mark.new_tensor([0, .1, .4]); mark[lost] = mark[lost] * .6 + mark.new_tensor([.4, .15, 0])
    shown.append((s, g["rgb"], mark))
if "out" in G:
    import cv2
    v, rows = cv2.VideoCapture(str(run / "video.mp4")), []
    for s, rgb, mark in shown:
        v.set(cv2.CAP_PROP_POS_FRAMES, int(s * 24)); ok, f = v.read(); f = f[..., ::-1] if ok else np.zeros((704, 1280, 3), np.uint8)
        t = [cv2.resize(np.ascontiguousarray(x), (400, 220), interpolation=cv2.INTER_AREA) for x in (f, (rgb.numpy() * 255).astype(np.uint8), (mark.clamp(0, 1).numpy() * 255).astype(np.uint8))]
        cv2.putText(t[0], f"{s:.1f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 0), 2); rows.append(np.vstack(t))
    n = 4; rows += [np.zeros_like(rows[0])] * (-len(rows) % n)
    cv2.imwrite(G["out"], np.vstack([np.hstack(rows[i:i + n]) for i in range(0, len(rows), n)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
