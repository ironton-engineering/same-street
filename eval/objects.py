"""P2: twenty fixed things seen on the first visit, looked up again on every return.

pick()     a detector lists signs, furniture, stock and fixtures in the first-visit pictures. Nobody chooses them, and they are fixed
           before any return picture is opened. Things that may move by themselves (people, cars, clouds) are never listed.
compare()  the same camera later: is the thing still there, in the same spot, looking the same?
"""
from __future__ import annotations

import cv2
import numpy as np

from .metrics import _dis, gray, warp

SIGNS = ["shop sign", "street sign", "price sign", "poster"]
THINGS = ["umbrella", "bench", "chair", "table", "lamp post", "fire hydrant", "trash can", "flower pot", "awning", "mailbox", "shelf", "counter", "cash register", "paint can", "tool", "cabinet", "sink", "mirror", "toilet", "washing machine", "coffee machine", "ceiling fan", "bollard", "traffic light", "palm tree"]
# Same thing drawn twice against a different thing in its place: see calibrate() and eval/out/objects.json.
SAME = dict(look=.45, gone=.40, moved_px=16.)


def detector():
    """-> find(picture, names): the project's detector, without the door-only label filter of world/affordances.py."""
    import torch
    from world.affordances import GroundingDinoDetector
    from .metrics import DEV, card
    det = GroundingDinoDetector(local_files_only=True, device=DEV)
    with card(): det._ensure_loaded()

    def find(pic, names):
        with card(), torch.no_grad(): q = det._processor(images=pic, text=". ".join(names) + ".", return_tensors="pt").to(DEV); o = det._model(**q)
        r = det._processor.post_process_grounded_object_detection(o, q.input_ids, threshold=.25, text_threshold=.2, target_sizes=[pic.shape[:2]])[0]
        return [dict(box_xyxy=b.tolist(), score=float(s), label=str(l)) for b, s, l in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), r["text_labels"] if "text_labels" in r else r["labels"])]
    return find


def list_things(det, pic):
    h, w = pic.shape[:2]; out = []
    for names in (SIGNS, THINGS[:12], THINGS[12:]):
        for d in det(pic, names):
            x0, y0, x1, y1 = d["box_xyxy"]; bw, bh = x1 - x0, y1 - y0
            if x0 < 6 or y0 < 6 or x1 > w - 6 or y1 > h - 6 or min(bw, bh) < 24 or bw * bh < 2500 or bw * bh > .15 * w * h: continue        # cut off, too small to recognise, or half the picture
            out.append(dict(label=d["label"], sign=names is SIGNS, box=[round(v) for v in (x0, y0, x1, y1)], score=round(d["score"], 3)))
    return out


def pick(views, K, n=20, signs=3, det=None):
    """views {(place, heading in degrees): picture} from the first visit -> up to n things, spread over the places, each listed once."""
    det, by = det or detector(), {}
    for (place, h), pic in views.items():
        for t in list_things(det, pic):
            x0, y0, x1, y1 = t["box"]; az = lambda x: h - np.degrees(np.arctan((x - K[0][2]) / K[0][0])); t.update(place=place, heading=h, bearing=float(az((x0 + x1) / 2) % 360), rise=float((K[1][2] - (y0 + y1) / 2) / K[1][1])); by.setdefault(place, []).append(t)
    for place, ts in by.items():                            # the same thing shows in two neighbouring headings, or under two names
        keep = []
        for t in sorted(ts, key=lambda t: -t["score"]):
            if all(abs((t["bearing"] - k["bearing"] + 180) % 360 - 180) > 5 or abs(t["rise"] - k["rise"]) > .12 for k in keep): keep.append(t)
        by[place] = keep
    got, count = [], {}
    for want_sign in (True, False):                         # signs first, then round the places so that no place fills the list
        while len(got) < (min(n, signs + 3) if want_sign else n):
            left = [(count.get(p, 0), -t["score"], p, i) for p, ts in by.items() for i, t in enumerate(ts) if t["sign"] or not want_sign]
            if not left: break
            _, _, p, i = min(left); got.append(by[p].pop(i)); count[p] = count.get(p, 0) + 1
    for k, t in enumerate(got): t["id"] = k + 1
    return got


def region(box, shape, grow=.15, least=96):
    x0, y0, x1, y1 = box; g = grow * max(x1 - x0, y1 - y0); x0, y0, x1, y1 = x0 - g, y0 - g, x1 + g, y1 + g
    for _ in range(1): cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, least), max(y1 - y0, least)
    return int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(shape[1], cx + w / 2)), int(min(shape[0], cy + h / 2))


def compare(a, b, box, net, allow=16.):
    """The thing in `box` of picture a, looked up in b from the same camera -> moved_px, look (LPIPS), gone (share of its detail with no match), same"""
    ga, gb = gray(a), gray(b); fl = _dis().calc(ga, gb, None); x0, y0, x1, y1 = box; inside = fl[y0:y1, x0:x1].reshape(-1, 2); shift = np.median(inside, 0); moved = float(np.linalg.norm(shift)); s = shift * min(1, allow / max(moved, 1e-6))
    al = warp(b, np.broadcast_to(s.astype(np.float32), (*ga.shape, 2)).copy()); X0, Y0, X1, Y1 = region(box, a.shape); ca, cb = a[Y0:Y1, X0:X1], al[Y0:Y1, X0:X1]; big = lambda p: cv2.resize(p, (256, 256), interpolation=cv2.INTER_AREA if min(p.shape[:2]) > 256 else cv2.INTER_CUBIC)
    A, B = gray(big(ca)).astype(np.float32), gray(big(cb)).astype(np.float32); mu = lambda x: cv2.blur(x, (31, 31)); va, vb = mu(A * A) - mu(A) ** 2, mu(B * B) - mu(B) ** 2; ncc = (mu(A * B) - mu(A) * mu(B)) / np.sqrt(np.maximum(va * vb, 1)); tex = va > 60
    r = dict(moved_px=round(moved, 1), look=round(net(big(ca), big(cb)), 3), gone=round(float((ncc[tex] < .35).mean()), 3) if tex.mean() > .05 else 0.); r["same"] = all(r[k] <= SAME[k] for k in SAME); return r


def calibrate():
    """Things drawn twice by the engine at one camera (exp28c, eyes agree it is one street) against a different thing in the same place."""
    import json
    from .capture import saved
    from .metrics import LPIPS
    c, net, det, rng = saved("exp28c"), LPIPS(), detector(), np.random.default_rng(0); same, other, moved = [], [], []
    for i, j in [c.pairs[k] for k in np.linspace(0, len(c.pairs) - 1, 14).astype(int)]:
        a, b = c.frames[i], c.frames[j]; ts = list_things(det, a)[:6]
        for t in ts:
            x0, y0, x1, y1 = region(t["box"], a.shape); same.append(compare(a, b, t["box"], net)); f = c.frames[rng.integers(24, 700)]; w, h = x1 - x0, y1 - y0; u, v = rng.integers(0, 1280 - w + 1), rng.integers(0, 704 - h + 1)
            q = b.copy(); q[y0:y1, x0:x1] = f[v:v + h, u:u + w]; other.append(compare(a, q, t["box"], net)); q = np.roll(b, 40, 1); moved.append(compare(a, q, t["box"], net))
    q = lambda R, k: [round(float(np.percentile([r[k] for r in R], p)), 3) for p in (10, 50, 90)]
    out = dict(things=len(same), limits=SAME, passed={n: round(float(np.mean([r["same"] for r in R])), 3) for n, R in (("drawn_twice", same), ("something_else_there", other), ("moved_40_px", moved))}, spread={n: {k: q(R, k) for k in SAME} for n, R in (("drawn_twice", same), ("something_else_there", other), ("moved_40_px", moved))})
    from pathlib import Path
    (Path(__file__).parent / "out/objects.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__": calibrate()
