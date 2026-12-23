"""Do the rooms fit in the block and beside each other (C2)? Floor of each room as far as its own paintings see walls at 0.3 to 1.6 m height, half of all directions or nearer.
CUDA_VISIBLE_DEVICES= neural/.venv/bin/python sim/rooms_fit.py <street folder> <out.jpg>"""
import json, sys
from pathlib import Path
import cv2, numpy as np
S = Path(sys.argv[1]); spots = json.loads((S / "spots.json").read_text()); doors = json.loads((S / "doors.json").read_text()); rooms = {d["target_zone"] for d in doors}
pic = np.full((900, 1000, 3), 255, np.uint8); at = lambda p: (int(500 + p[0] * 16), int(450 - p[1] * 16)); masks = {}
for q in spots:
    if q["zone"] not in rooms: cv2.circle(pic, at(q["pos"]), 5, (160, 160, 160), -1); continue
    P = []
    for f in sorted((S / "mem").glob("kf_*.npz")):
        with np.load(f) as z:
            if json.loads(str(z["meta"]))["spot"] != q["spot"] or abs(z["c2w"][2, 2]) > .2: continue
            d, c, K = z["depth"][::8, ::8], z["c2w"], z["K"]
        v, u = np.mgrid[4:4 + 8 * d.shape[0]:8, 4:4 + 8 * d.shape[1]:8]; ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1); ok = np.isfinite(d); P.append((ray[ok] * d[ok][:, None]) @ c[:3, :3].T + c[:3, 3])
    P = np.concatenate(P); P = P[(P[:, 2] > .3) & (P[:, 2] < 1.6)]; r = P[:, :2] - np.array(q["pos"][:2]); a = np.degrees(np.arctan2(r[:, 1], r[:, 0])) // 6; n = np.hypot(*r.T)
    e = np.array([np.median(n[a == k]) if (a == k).any() else np.nan for k in range(-30, 30)]); e = np.where(np.isfinite(e), np.minimum(e, 3 * np.nanmedian(e)), np.nanmedian(e)); t = np.radians(np.arange(-30, 30) * 6 + 3)
    poly = np.array(q["pos"][:2]) + np.stack([np.cos(t), np.sin(t)], 1) * e[:, None]; m = np.zeros((900, 1000), np.uint8); cv2.fillPoly(m, [np.array([at(p) for p in poly])], 1); masks[q["name"]] = m
    cv2.polylines(pic, [np.array([at(p) for p in poly])], True, (40 * len(masks), 90, 255 - 50 * len(masks)), 2); cv2.putText(pic, q["name"], at(q["pos"]), 0, .5, (0, 0, 0), 1)
    print(f"{q['name']:15} centre {np.round(q['pos'][:2], 1)}, {m.sum() / 256:.0f} m2, x {poly[:, 0].min():.1f} to {poly[:, 0].max():.1f}, y {poly[:, 1].min():.1f} to {poly[:, 1].max():.1f}")
for d in doors: b = np.array(d["aabb"] if "aabb" in d else d.get("box", [[0, 0, 0], [0, 0, 0]])).reshape(2, 3); cv2.circle(pic, at(b.mean(0)), 6, (0, 160, 0), -1)
k = list(masks)
for i in range(len(k)):
    for j in range(i): print(f"{k[j]} and {k[i]} share {(masks[k[i]] & masks[k[j]]).sum() / 256:.1f} m2")
cv2.imwrite(sys.argv[2], pic)
