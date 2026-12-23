"""Does each measurement react to the fault it is for, how small a fault can it see, and what does it ignore?

  python -m eval.validate bank        real footage -> reference/bank.npz (features, spread of detail)
  python -m eval.validate matrix      every damage x every strength x every measurement -> out/validation.json, anchors.json
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from .capture import Capture, read_video, saved
from .corrupt import LEVELS, RETURN, WHOLE, asked_more, damage
from .metrics import DEV, Realism, detail, flicker, frozen, motion, revisit
from .score import HERE, METRICS, OUT, Meter, blocks, total

REF = HERE / "reference"
FOR = {"unreal": "stretch", "detail_off": "blur", "solid_px": "melt", "pops": "pop", "cam_deg": "slow_turn", "frozen": "freeze", "lag": "delay", "moved_px": "moved", "look": "swapped", "gone": "swapped"}


def clips():
    """Real clips that decode in full. Anything else stops the run: a calibration built on an empty file looks just like a good one."""
    from .fetch_reference import check
    good = [c for c in json.loads((REF / "manifest.json").read_text())["clips"] if not c.get("skip")]
    for c in good: check(REF / c["file"])
    if len({c["source"] for c in good}) < 3 or len(good) < 9: raise SystemExit(f"only {len(good)} real clips from {len({c['source'] for c in good})} places; need 9 from 3")
    return good


def bank(per_clip=4, keep=90000):
    import torch
    R, rng = Realism(), np.random.default_rng(0); feats, det, flat = {}, [], {}
    for c in clips():
        v = read_video(REF / c["file"]); at = np.linspace(4, len(v) - 5, per_clip).astype(int)
        feats.setdefault(c["source"], []).extend(R.patches(v[i]) for i in at); det.append(np.median([np.median(detail(v[i])) for i in at if len(detail(v[i])) > 10]))
        f = flicker(v[:49]); y, mv = motion(v); flat[c["file"]] = dict(pops=100 * float(np.mean([r["pops"] for r in f])), flicker=float(np.nanmean([r["flicker"] for r in f])), frozen=100 * float(np.nanmean(frozen(mv))) if np.isfinite(frozen(mv)).any() else None, detail=float(det[-1]))
    names = list(feats); P = {k: torch.stack(v) for k, v in feats.items()}; D = P[names[0]].shape[-1]
    pick = lambda ks, n: torch.cat([P[k].reshape(-1, D)[torch.from_numpy(rng.permutation(P[k][..., 0].numel())[:n // len(ks)])] for k in ks])
    # A street the bank has never seen: every city is judged against the others only.
    held = {k: Realism.far(P[k], pick([j for j in names if j != k], keep)).numpy() for k in names}
    cut = float(np.quantile(np.concatenate([h.ravel()[:: max(1, h.size // 40000)] for h in held.values()]), .99))
    print("cut", round(cut, 3), "| unreal in a held-out real city, %:", {k: round(100 * float((h > cut).mean()), 2) for k, h in held.items()})
    np.savez(REF / "bank.npz", bank=pick(names, keep).numpy().astype(np.float16), cut=cut, detail_mid=np.median(det), detail_sd=np.std(det))
    np.savez(REF / "held.npz", **{f"bank_{k}": pick([j for j in names if j != k], keep // 2).numpy().astype(np.float16) for k in names})
    print("detail: middle", np.median(det).round(2), "spread", np.std(det).round(2)); (REF / "real_levels.json").write_text(json.dumps(flat, indent=1))
    for k in ("pops", "flicker", "frozen"): x = [r[k] for r in flat.values() if r[k] is not None]; print("real", k, "median", np.median(x).round(3), "range", np.min(x).round(3), np.max(x).round(3))


def sees(name, a, b):
    """Paired by place, whole seconds resampled: is b worse than a beyond noise?"""
    at, x, y = a[0], a[1], b[1]; ok = np.isfinite(x) & np.isfinite(y); at, x, y = at[ok], x[ok], y[ok]
    if len(x) < 4: return None
    rng = np.random.default_rng(0); d = [total(name, y[q]) - total(name, x[q]) for q in (blocks(at, rng, 12) for _ in range(400))]; return bool(np.percentile(d, 2.5) > 0)


def join(parts):
    """The same measurement over several clips, kept apart in time."""
    out = {}
    for n, p in enumerate(parts):
        for k, (f, v) in p.items(): out.setdefault(k, []).append((f + 1000 * n, v))
    return {k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v])) for k, v in out.items()}


def matrix():
    import torch
    M = Meter(); held = np.load(REF / "held.npz"); full = M.bank; banks = {k[5:]: torch.from_numpy(held[k].astype(np.float32)).to(DEV) for k in held.files}; walk = saved("day_b"); table = {}
    parts = [walk.cut(0, 73), walk.cut(171, 268), walk.cut(330, 430)]                     # out, turning, coming back: exact camera, stored street
    real = [next(c for c in clips() if c["source"] == s) for s in dict.fromkeys(c["source"] for c in clips())]; films = [(c["source"], read_video(REF / c["file"], 0, 49)) for c in real]
    rng = np.random.default_rng(1)
    def again(x):                                                                          # a perfect return: other compression, a third of a pixel off
        y = cv2.warpAffine(x, np.float32([[1, 0, .33], [0, 1, .2]]), (x.shape[1], x.shape[0]), borderMode=cv2.BORDER_REFLECT); return cv2.imdecode(cv2.imencode(".jpg", y, [1, 92])[1], 1)
    first = np.concatenate([walk.frames[[0, 24, 48, 190, 215, 240, 340, 380, 420]], np.stack([v[24] for _, v in films])]); second = np.stack([again(x) for x in first])
    def world(kind, s):
        got = []
        for p in parts:
            q = Capture(p.name, damage(p.frames, kind, s), asked_more(p.c2w, s) if kind == "slow_turn" and s else p.c2w, p.K); got.append(M.measure(q, parts=("rigid", "flicker", "motion")))
        for src, v in films:
            M.bank = banks[src]; w = damage(v, kind, s); r, _ = M.look(w, (12, 24, 36)); got.append({k: (np.array([x["frame"] for x in r]), np.array([x[k] for x in r])) for k in ("detail", "detail_off", "unreal")})
        M.bank = full; return join(got)
    def back(kind, s):
        r = [revisit(a, b, M.net) for a, b in zip(first, np.concatenate([damage(x[None], kind, s, seed=i) for i, x in enumerate(second)]))]; at = 100 * np.arange(len(r))
        return {k: (at, (100 if k == "gone" else 1) * np.array([x[k] for x in r])) for k in ("moved_px", "look", "gone", "colour")}
    zero = {**world("blur", 0), **back("blur", 0)}; table["none"] = {k: total(k, v[1]) for k, v in zero.items()}; print("control", {k: round(v, 3) for k, v in table["none"].items()}, flush=True)
    for group, fn in ((WHOLE, world), (RETURN, back)):
        for kind in group:
            rows = [fn(kind, s) for s in (1, 2, 3, 4)]; tag = kind if fn is world else f"return:{kind}"
            table[tag] = {k: dict(values=[total(k, r[k][1]) for r in rows], seen=[sees(k, zero[k], r[k]) for r in rows]) for k in rows[0]}
            print(tag, LEVELS[kind], {k: [round(x, 2) for x in v["values"]] for k, v in table[tag].items()}, flush=True)
    anchors = {}
    for k, kind in FOR.items():
        t = table.get(kind if k in zero and k not in ("moved_px", "look", "gone") else f"return:{kind}"); anchors[k] = (table["none"][k], t[k]["values"][3])
    anchors["start_look"], anchors["drift"] = anchors["look"], (0.0, 2.0)
    OUT.mkdir(exist_ok=True); (OUT / "validation.json").write_text(json.dumps(dict(levels=LEVELS, table=table, target=FOR), indent=1)); (HERE / "anchors.json").write_text(json.dumps(anchors, indent=1)); print("anchors", {k: [round(x, 3) for x in v] for k, v in anchors.items()})


if __name__ == "__main__":
    {"bank": bank, "matrix": matrix}[sys.argv[1]]()
