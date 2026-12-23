"""Score a build, or compare two on the same route. The networks use the graphics card; EVAL_DEVICE=cpu turns that off.

  neural/.venv/bin/python -m eval.score <capture folder | saved run> [more ...]      a table and eval/out/<name>.json each
  neural/.venv/bin/python -m eval.score --compare <a> <b>                            what changed, and whether it is more than noise

Three axes, each as good as its WORST measurement: a sharp, smooth street that changes behind your back is not half right.
0 = as bad as the strongest deliberate damage in validate.py, 100 = as good as the control. Raw numbers are always shown.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .capture import Capture, Unfit, same_route, saved
from .metrics import DEV, LPIPS, WORST_PX, Realism, detail, flicker, frozen, lag, motion, revisit, rigid

HERE = Path(__file__).resolve().parent; OUT = HERE / "out"
SHARE, WORST = "mean", "p90"        # shares are averaged; pixels and degrees take the worst tenth, so a fault only in fast turns still shows


@dataclass
class M:
    axis: str; unit: str; how: str; goal: str; what: str


METRICS = {
    "unreal": M("quality", "%", SHARE, "R1", "picture unlike anything in real street footage"),
    "detail_off": M("quality", "sd", SHARE, "R1", "fine detail against real footage, in spreads of real clips (either way)"),
    "drift": M("quality", "x", "last/first", "R2", "worst change in unreal or detail between the first and last lap"),
    "solid_px": M("consistency", "px", WORST, "P1 C3", "points off from any solid world, half a second"),
    "pops": M("consistency", "%", SHARE, "C3", "picture that changes outright between frames"),
    "moved_px": M("consistency", "px", WORST, "P1", "layout shift on return"),
    "look": M("consistency", "LPIPS", SHARE, "P2", "different look on return, shifts undone"),
    "gone": M("consistency", "%", SHARE, "P2", "textured parts with no match on return"),
    "cam_deg": M("fidelity", "deg", WORST, "K1", "camera shown against camera asked for, half a second"),
    "frozen": M("fidelity", "%", SHARE, "K2", "frames that stand still during a move"),
    "lag": M("fidelity", "frames", "one", "K1", "picture behind the requested turn (inside the video, not the display)"),
    "start_look": M("fidelity", "LPIPS", "one", "E2", "first frame against the picture the world was started from"),
}


def reference():
    d = np.load(HERE / "reference/bank.npz"); return {k: d[k] for k in d.files}


class Meter:
    def __init__(self, realism=True):
        self.net = LPIPS(); self.real = reference() if (HERE / "reference/bank.npz").exists() else None; self.dino = None
        if realism and self.real is not None:
            import torch
            self.dino = Realism(); self.bank = torch.from_numpy(self.real["bank"].astype(np.float32)).to(DEV)

    def look(self, frames, at):
        """Realism and detail of single frames -> rows, and the unreal map of each."""
        rows, maps = [], []
        for i in at:
            r = dict(frame=int(i)); d = detail(frames[i]); r["detail"] = float(np.median(d)) if len(d) > 10 else np.nan
            if self.real is not None: r["detail_off"] = abs(r["detail"] - float(self.real["detail_mid"])) / float(self.real["detail_sd"])
            if self.dino is not None: m = (self.dino.far(self.dino.patches(frames[i]), self.bank) > float(self.real["cut"])).numpy(); maps.append(m); r["unreal"] = 100 * float(m.mean())
            rows.append(r)
        return rows, maps

    def measure(self, c: Capture, every=12, pair_every=6, parts=("look", "rigid", "flicker", "motion", "revisit")):
        """-> {metric: (frames, values)}"""
        c.check()
        out = {}; put = lambda rows, k, f=None, s=1.0: out.__setitem__(k, (np.array([r["frame"] for r in rows]), s * np.array([r[f or k] for r in rows], float)))
        if "look" in parts:
            rows, self.maps = self.look(c.frames, range(0, len(c.frames), every)); put(rows, "detail")
            for k in ("detail_off", "unreal"):
                if k in rows[0]: put(rows, k)
        if "rigid" in parts and c.c2w is not None:
            rows = rigid(c.frames, c.c2w, c.K)
            for k in ("solid_px", "cam_deg", "asked_px", "lost", "turn", "walk"): put(rows, k, s=1280 / c.frames.shape[2] if k[-2:] == "px" else 1)      # pixels of a 1280 wide picture
        if "flicker" in parts: rows = flicker(c.frames); put(rows, "pops", s=100); put(rows, "flicker")
        if "motion" in parts:
            yaw, move = motion(c.frames, c.K); out["frozen"] = (np.arange(len(move)), 100 * frozen(move, c.c2w, c.K))
            if c.c2w is not None: out["lag"] = (np.array([0]), np.array([lag(yaw, c.c2w)]))
        if "revisit" in parts and c.pairs:
            rows = [dict(frame=j, **revisit(c.frames[i], c.frames[j], self.net)) for i, j in c.pairs[::pair_every]]
            put(rows, "moved_px", s=1280 / c.frames.shape[2]); put(rows, "look"); put(rows, "gone", s=100); put(rows, "colour")
            lap = c.pairs[0][1] - c.pairs[0][0]; laps = [np.isin(out["detail"][0] // lap, [k]) for k in (0, (len(c.frames) - 1) // lap)] if "detail" in out else None
            if laps and all(l.sum() > 3 for l in laps) and "unreal" in out:
                r = [np.nanmean(out[k][1][laps[1]]) - np.nanmean(out[k][1][laps[0]]) for k in ("unreal", "detail")]; sd = float(self.real["detail_sd"])
                out["drift"] = (np.array([0]), np.array([max(abs(r[0]) / 5, abs(r[1]) / sd)]))        # 1 = 5 points more unreal, or one real spread of detail
        if "revisit" in parts and c.start is not None: out["start_look"] = (np.array([0]), np.array([revisit(c.start, c.frames[0], self.net)["look"]]))
        return out


def total(name, v):
    v = v[np.isfinite(v)]
    if not len(v): return np.nan
    return float(np.percentile(v, 90)) if name in METRICS and METRICS[name].how == WORST else float(np.mean(v))


def blocks(at, rng, fps=24):
    """Resample whole seconds, because neighbouring frames are not separate evidence."""
    b = at // fps; ids = np.unique(b); return np.concatenate([np.flatnonzero(b == k) for k in rng.choice(ids, len(ids))])


def interval(name, at, v, n=1000):
    if len(v) < 4: return (np.nan, np.nan)
    rng = np.random.default_rng(0); s = [total(name, v[blocks(at, rng)]) for _ in range(n)]; return tuple(np.nanpercentile(s, (2.5, 97.5)))


def points(name, v, anchors):
    """0..100 between the strongest damage and the control, on a log scale because errors grow by factors."""
    if name not in anchors or not np.isfinite(v): return np.nan
    g, b = anchors[name]; e = 0.05 * b; l = lambda x: np.log(max(x, 0) + e); return float(np.clip(100 * (l(b) - l(v)) / (l(b) - l(g)), 0, 100))


def card(c, m, anchors):
    rows = {k: dict(value=total(k, m[k][1]), ci=interval(k, *m[k]), points=points(k, total(k, m[k][1]), anchors)) for k in METRICS if k in m}
    axes = {}
    for a in ("quality", "consistency", "fidelity"):
        p = {k: r["points"] for k, r in rows.items() if METRICS[k].axis == a and np.isfinite(r["points"])}
        if p: w = min(p, key=p.get); axes[a] = dict(points=p[w], held_back_by=w, not_measured=[k for k, x in METRICS.items() if x.axis == a and k not in p])
    lost = 100 * float(np.mean(m["solid_px"][1][np.isfinite(m["solid_px"][1])] >= WORST_PX * 1280 / c.frames.shape[2])) if "solid_px" in m and np.isfinite(m["solid_px"][1]).any() else np.nan
    return dict(name=c.name, frames=len(c.frames), axes=axes, metrics=rows, unfollowable=lost)


def show(s):
    print(f"\n{s['name']}  ({s['frames']} frames)")
    for a, x in s["axes"].items(): print(f"  {a:12s}{x['points']:4.0f}   held back by {x['held_back_by']}" + (f"   not measured: {', '.join(x['not_measured'])}" if x["not_measured"] else ""))
    for k, r in s["metrics"].items(): print(f"    {k:11s}{r['value']:9.3f} {METRICS[k].unit:7s}[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]  {r['points']:4.0f}   {METRICS[k].what}")
    if s["unfollowable"] > 0: print(f"    surfaces changed too much to be followed at all in {s['unfollowable']:.0f}% of half seconds (counted in solid_px as {WORST_PX:.0f})")


def compare(a, b, ma, mb):
    """Same route, so differences are taken place by place before resampling. b minus a."""
    same_route(a, b)
    print(f"\n{b.name} minus {a.name}   (an interval that leaves out 0 is a real difference)")
    for k in METRICS:
        if k not in ma or k not in mb or len(ma[k][1]) < 4: continue
        at, i, j = np.intersect1d(ma[k][0], mb[k][0], return_indices=True); x, y = ma[k][1][i], mb[k][1][j]; ok = np.isfinite(x) & np.isfinite(y); at, x, y = at[ok], x[ok], y[ok]; rng = np.random.default_rng(0)
        d = [total(k, y[q]) - total(k, x[q]) for q in (blocks(at, rng) for _ in range(1000))]; lo, hi = np.percentile(d, (2.5, 97.5))
        print(f"  {k:11s}{total(k, x):9.3f} -> {total(k, y):9.3f}  [{lo:+.3f}, {hi:+.3f}]  {'better' if hi < 0 else 'WORSE' if lo > 0 else 'no clear change'}")


def get(x): return Capture.load(x) if Path(x).is_dir() else saved(x)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; meter = Meter(); OUT.mkdir(exist_ok=True); refused = 0
    anchors = json.loads((HERE / "anchors.json").read_text()) if (HERE / "anchors.json").exists() else {}; done = []
    for x in args:
        try: c = get(x); m = meter.measure(c)
        except (Unfit, ValueError, FileNotFoundError, AssertionError) as e: print(f"\nREFUSED {x}: {e}"); refused += 1; continue
        s = card(c, m, anchors); show(s); done.append((c, m))
        (OUT / f"{c.name}.json").write_text(json.dumps(dict(s, series={k: [v[0].tolist(), np.round(v[1], 4).tolist()] for k, v in m.items()}), indent=1))
        c.frames = c.frames[:1]
    if "--compare" in sys.argv and len(done) == 2:
        try: compare(done[0][0], done[1][0], done[0][1], done[1][1])
        except Unfit as e: print(f"\nNOT COMPARED: {e}"); refused += 1
    sys.exit(1 if refused else 0)
