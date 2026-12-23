"""Numbers instead of opinions: what the engine makes of a street whose truth is known (sim/city.py).

python sim/score.py check            does the score see damage it should see? (no engine, no graphics card)
python sim/measure.py <out folder>   runs the engine on the simulated street and prints this score

Distances: every point the engine measured from the first spot is looked at from `step` metres further on, next to where it truly is.
Pictures: patches of the engine's picture are searched for in the true picture from the same place.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CITY = Path(__file__).resolve().parent / "out/city"          # measure.py points this at the scene it runs
KIND = {"ground": (1,), "wall": (2, 8, 9), "trunk": (3,), "crown": (4,), "sign": (5,), "car": (6,)}
H, W, PPD = 960, 2880, 8.0              # everything is judged at 8 pixels per degree
# what a spot must reach: the truth scores 0 degrees, 0 cm and 100 percent
PASS = {"trunk lean": 3.0, "trunk bend": 1.0, "wall lean": 3.0, "ground height cm": 3.0, "sign moved": 1.0, "wall moved": 1.0, "trunk moved": 1.0,
        "lost": 2.0, "signs kept": 90.0, "walls kept": 90.0, "ground filled": 90.0, "ground sharp": 70.0}


def dirs(h=H, w=W, tall=120.0):
    yaw = -(np.arange(w) + 0.5 - w / 2) / w * 2 * np.pi; lat = (h / 2 - np.arange(h) - 0.5) / h * np.radians(tall); c = np.cos(lat)[:, None]
    return np.stack([c * np.cos(yaw), c * np.sin(yaw), np.repeat(np.sin(lat)[:, None], w, 1)], -1)


def truth(x):
    f = np.load(CITY / f"spot_{x:05.1f}.npz"); s = f["dist"].shape[0] // H
    d, i = f["dist"][s // 2::s, s // 2::s], f["ident"][s // 2::s, s // 2::s]
    return d, i, np.asarray(Image.open(CITY / f"spot_{x:05.1f}.png").convert("RGB").resize((W, H), Image.LANCZOS))


def place(p):
    """Where points (relative to the eye) lie in a panorama: azimuth to the left and height in degrees, and the pixel."""
    az, el = np.degrees(np.arctan2(p[..., 1], p[..., 0])), np.degrees(np.arctan2(p[..., 2], np.hypot(p[..., 0], p[..., 1])))
    u, v = np.floor((0.5 - az / 360) * W), np.floor((0.5 - el / 120) * H)
    return az, el, np.nan_to_num(u).astype(int) % W, np.nan_to_num(v, nan=-1).astype(int)


def shows(p, there, slack=0.02):
    """Is each point really visible from an eye whose true distances are `there`?"""
    _, _, u, v = place(p); r = np.linalg.norm(p, axis=-1); ok = np.zeros(r.shape, bool)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            y = v + dv; q = there[np.clip(y, 0, H - 1), (u + du) % W]; ok |= (y >= 0) & (y < H) & (np.abs(q - r) < slack * r + 0.03)
    return ok & np.isfinite(r)


def line(az, el):
    """A long thin thing seen from the side: its lean in degrees, and how far it bends away from a straight line."""
    s = az * np.cos(np.radians(el)); k = np.round(el / 0.5).astype(int); y, x = [], []
    for q in np.unique(k):
        m = k == q
        if m.sum() >= 2: x.append(el[m].mean()); y.append(np.median(s[m]))
    if len(x) < 6: return None
    x, y = np.array(x), np.array(y); a = np.polyfit(x, y, 1)
    return float(np.degrees(np.arctan(a[0]))), float(np.percentile(np.abs(y - np.polyval(a, x)), 90))


def geometry(est, step, base=0.0):
    """est: metres along each ray of the first panorama, inf = sky, nan = nothing there."""
    s = est.shape[0] // H; est = est[s // 2::s, s // 2::s]
    t, ident, _ = truth(base); there, _, _ = truth(base + step); d, kind, eye = dirs(), ident // 1000, np.array([step, 0, 0.0])
    P = np.where(np.isfinite(t), t, np.nan)[..., None] * d - eye; E = np.where(np.isfinite(est), est, np.nan)[..., None] * d - eye
    seen = shows(P, there) & (np.linalg.norm(P, axis=-1) < 60); have = seen & np.isfinite(est)
    a0, e0, *_ = place(P); a1, e1, *_ = place(E); turn = lambda x: (x + 180) % 360 - 180
    cosang = (P * E).sum(-1) / np.linalg.norm(P, axis=-1) / np.linalg.norm(E, axis=-1); off = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    o = {"lost": 100 * float((seen & ~have & (kind > 0)).sum() / max(1, (seen & (kind > 0)).sum()))}
    for n, ks in KIND.items():
        m = have & np.isin(kind, ks)
        if m.sum() > 50: o[f"{n} moved"], o[f"{n} moved, worst tenth"] = float(np.median(off[m])), float(np.percentile(off[m], 90))
    leans, bends = [], []
    for n in np.unique(ident[have & (kind == 3)]):
        m = have & (ident == n)
        if m.sum() < 60: continue
        mid = a0[m].mean() if np.ptp(a0[m]) < 180 else a0[m][0]
        A, B = line(turn(a0[m] - mid), e0[m]), line(turn(a1[m] - mid), e1[m])
        if A and B: leans.append(abs(A[0] - B[0])); bends.append(max(0.0, B[1] - A[1]))
    if leans: o.update({"trunk lean": float(np.median(leans)), "trunk lean, worst": max(leans), "trunk bend": float(np.median(bends)), "trunks": len(leans)})
    k = round(6 * PPD); same = have[:-k] & have[k:] & (ident[:-k] == ident[k:]) & (kind[k:] == 2)
    da, de = turn(a1[:-k] - a1[k:]) * np.cos(np.radians((e1[:-k] + e1[k:]) / 2)), e1[:-k] - e1[k:]
    l = np.abs(np.degrees(np.arctan2(da, np.abs(de))))[same]; l = l[np.isfinite(l)]
    if l.size: o.update({"wall lean": float(np.median(l)), "wall lean, worst tenth": float(np.percentile(l, 90))})
    m = np.isfinite(est) & (kind == 1) & (t < 15); o["ground height cm"] = 100 * float(np.percentile(np.abs((est - t) * d[..., 2])[m], 90)) if m.any() else np.nan
    return o


def picture(pic, step, known=None, base=0.0):
    """pic u8: the engine's panorama from `step` metres on. known: where it says it has something (for a view from memory alone)."""
    t, ident, real = truth(base + step); first, _, _ = truth(base); kind = ident // 1000
    if pic.shape[:2] != (H, W): pic = np.asarray(Image.fromarray(pic).resize((W, H), Image.LANCZOS))
    seen = shows(np.where(np.isfinite(t), t, np.nan)[..., None] * dirs() + np.array([step, 0, 0.0]), first)      # could be known from the first spot
    g0, g1 = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (real, pic)); o = {}
    if known is not None:
        for n in ("ground", "wall", "trunk", "sign"):
            m = seen & np.isin(kind, KIND[n]); o[f"{n} filled"] = 100 * float(known[m].mean()) if m.any() else np.nan
    B, R = 32, 24; big = np.concatenate([g1[:, -R:], g1, g1[:, :R]], 1); found = {}
    for y in range(R, H - B - R, 16):
        for x in range(0, W - B, 16):
            box = np.s_[y:y + B, x:x + B]; ks = kind[box]
            if seen[box].mean() < 0.8 or g0[box].std() < 6 or (known is not None and known[box].mean() < 0.5): continue
            n = next((n for n in ("sign", "trunk", "car", "wall", "ground") if np.isin(ks, KIND[n]).mean() > (0.25 if n in ("sign", "trunk") else 0.6)), None)
            if n is None: continue
            c = cv2.matchTemplate(big[y - R:y + B + R, x:x + B + 2 * R], g0[box], cv2.TM_CCOEFF_NORMED); _, best, _, (cx, cy) = cv2.minMaxLoc(c)
            found.setdefault(n, []).append((best, np.hypot(cx - R, cy - R) / PPD))
    for n, v in found.items():
        v = np.array(v); hit = v[:, 0] > 0.6
        o[f"{n}s kept" if n != "ground" else "ground kept"] = 100 * float((hit & (v[:, 1] < 1.5)).mean())
        if hit.any(): o[f"{n} shifted in picture"] = float(np.median(v[hit, 1]))
    det = lambda g: np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)); lat = (H / 2 - np.arange(H) - 0.5) / PPD; sharp = []
    for lo, hi in ((-59, -50), (-50, -40), (-40, -30), (-30, -20)):
        m = (kind == 1) & ((lat > lo) & (lat <= hi))[:, None]; m = m if known is None else m & known
        if m.sum() > 500: sharp.append(100 * min(1.5, float(det(g1)[m].mean() / det(g0)[m].mean()))); o[f"ground sharp {-hi} to {-lo} down"] = sharp[-1]
    if sharp: o["ground sharp"] = min(sharp)
    return o


def report(rows: dict, only=PASS):
    """rows: name -> numbers. Prints a table with the pass marks, returns it as text."""
    out = [f"{'':24}{'must be':>10}" + "".join(f"{n:>20}" for n in rows)]
    for k, lim in only.items():
        up = k.endswith(("kept", "filled", "sharp"))
        cells = [(r.get(k), "" if r.get(k) is None or np.isnan(r[k]) else ("ok" if (r[k] >= lim if up else r[k] <= lim) else "NO")) for r in rows.values()]
        out.append(f"{k:24}{('>= ' if up else '<= ') + f'{lim:g}':>10}" + "".join(f"{'-' if v is None else f'{v:.1f} {s}':>20}" for v, s in cells))
    print("\n".join(out)); return "\n".join(out)


def check():
    """The truth must pass, and each kind of damage must fail in its own row and nowhere else."""
    f = np.load(CITY / "spot_000.0.npz"); s = f["dist"].shape[0] // H; t, ident = f["dist"][s // 2::s, s // 2::s].astype(float), f["ident"][s // 2::s, s // 2::s]
    kind, d = ident // 1000, dirs(); el = np.degrees(np.arcsin(d[..., 2])); _, _, real = truth(8.0); rows = {"truth": {**geometry(t, 8.0), **picture(real, 8.0)}}
    bad = t.copy(); m = kind == 3; bad[m] *= 1 + 0.02 * el[m]; rows["palms lean"] = geometry(bad, 8.0)
    bad = t.copy(); m = np.isin(kind, (2, 8, 9)); bad[m] *= 1 + 0.012 * el[m]; rows["walls lean"] = geometry(bad, 8.0)
    bad = t.copy(); m = kind == 1; bad[m] *= 1.04; rows["ground 4% off"] = geometry(bad, 8.0)
    blur = real.copy(); y = int((60 - -45) * PPD); blur[y:] = cv2.GaussianBlur(real, (0, 0), 6)[y:]; rows["feet blurred"] = picture(blur, 8.0)
    k = ident_at(8.0) // 1000 == 5; other = real.copy(); other[k] = np.roll(real, 700, 1)[k]; rows["signs replaced"] = picture(other, 8.0)
    report(rows)


def ident_at(x): return truth(x)[1]


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]: check()
