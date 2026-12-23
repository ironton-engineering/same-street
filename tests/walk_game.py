"""One command: walk the real route in the real game, then say pass, fail or not tested for each of the 17 requirements, with pictures.

  neural/.venv/bin/python tests/walk_game.py [plan=gate1|shop|quick|route|full] [street=<folder>] [out=<folder>] [limit=<minutes for each process>] [play.py options, e.g. people=6]
  neural/.venv/bin/python tests/walk_game.py judge=<run folder>          judge a recorded run again

gate2  look round, shop, bathroom, round the block, the same again, then a second process that loads the save      about 8 minutes
gate1  look round, to the shop (19 m), its bathroom, out, back to the start      about 3 minutes
shop   look round, the shop and bathroom doors, back, then a second process that loads the save      about 8 minutes
quick  look round, 16 m out and back, shop, bathroom, the same again                      about 5 minutes
route  the six steps of the walk test, café and laundry too, then a second process that loads the save      about 20 minutes
full   route; its lap keeps out of sight for 5 minutes, then away for 30 and back, keep going to minute 61, then the second process
again  the walk test up to the return after the lap (5 minutes away), if the full one broke off and there is no time for another
second for the second district (E2): street, shop, bathroom, walls and doors, and back      about 6 minutes
A whole night's run, with a report over all of it: sprint/test_run.sh (tests/long_run.py).

The player is tests/pilot.py. It uses keys, mouse and E in live/play.py, unchanged, in a process without a network.
Every verdict comes from the frames that were shown, the doors as the game reports them, and the clock. "pass" from here means the
numbers pass; it stays unconfirmed until someone has looked at the sheets. Anything this run did not do is "not tested", never "pass".
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from eval.capture import apart  # noqa: E402
from eval import objects  # noqa: E402
from eval.broken import paint  # noqa: E402
from eval.metrics import DEV, LPIPS, card, exposure, flicker, revisit, rigid  # noqa: E402

PLANS = {"quick": ("start,shop:first,straight:first:16,start:return,shop:return,start:again,doors:return", None),
         "gate1": ("start,shop:first,start:return,doors:return", None),
         "shop": ("start,shop:first,start:return,shop:return,doors:return", "start:reload,shop:reload,doors:reload"),
         "gate2": ("start,shop:first,block:return,start:return,shop:return,doors:return", "shop:reload,doors:reload"),
         "second": ("start,shop:first,start:return,shop_in:return,doors:return", None),
         "again": ("start,shop:first,block_rooms:first,start:return,shop:return,rooms:return,doors:return", "start:reload,shop:reload,doors:reload,ring_rooms:reload"),
         "route": ("start,shop:first,block_rooms:first,start:return,shop:return,rooms:return,doors:return,block:return,start:last", "start:reload,shop:reload,doors:reload,ring_rooms:reload"),
         "full": ("start,shop:first,block_rooms:first,start:return,shop:return,rooms:return,doors:return,away:out:30,start:after30,shop:after30,doors:after30,until:61", "start:reload,shop:reload,doors:reload,ring_rooms:reload")}
NAMES = dict(E1="generated, not assembled", E2="second district", P1="layout stays", P2="20 objects unchanged", P3="doors stay as left", P4="same after 5 and 30 minutes", P5="same after reload", C1="solid", C2="space adds up", C3="nothing melts or pops", C4="light agrees", R1="looks filmed", R2="quality does not drift", R3="feels alive", K1="playable", K2="continuous for 60 minutes", M1="offline")
SECOND_LOOK = "first, door open"                       # the shop seen again on the first visit, after the player has opened the bathroom door
CORE = ("start", "hardware_shop", "restroom")      # the places of the walk test, seen again on every later visit
# A view counts as the same place if it stays under all three. Same place drawn twice by the engine (exp28c): 0.19, 6%, 5 px. Two different places: 0.71, 97%.
TORN = 8            # percent of a shown picture; see eval/broken.py
JUMP, JUMPS = 8., 6.  # grey levels in one frame, and how many a minute. 18 real clips: 17 never jump over 6 levels; all together 5.3 a minute, from one phone changing its exposure
REAL_CONTRAST = (54, 94)  # spread of brightness in the same 18 clips, lowest and highest
TOUCHES = 10        # C1: how many times the player has to have been stopped by a wall, a door or a piece of furniture
SAME = dict(look=.35, gone=.20, moved_px=16.)


# ------------------------------------------------------------------ play
def xids():
    """Errors of the card in the kernel's log since the machine started. After a new one nothing may use the card."""
    return subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True).stdout.count("NVRM: Xid")


def play(out, plan, extra, minutes=90., wait=45., game=ROOT / "tests/pilot.py"):
    """Run the game with the scripted player. End it if the picture stops for 30 s, if it gets no picture at all, or if the card reports an error.
    minutes: when they are over the player quits as a person would, so the world is still saved. wait: how long another job may keep the card."""
    out.mkdir(parents=True, exist_ok=True); (out / "stop").unlink(missing_ok=True); log = (out / "game.log").open("w"); t = time.time(); before = xids(); had_card = None; checked = t; why = "ended by itself"
    p = subprocess.Popen([sys.executable, str(game), str(out), plan, *extra], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True); film = out / "frames.f64"
    def kill(reason, gently=40):
        for s, wait in ((signal.SIGINT, gently), (signal.SIGKILL, 10)):
            try: os.killpg(p.pid, s); p.wait(wait); break
            except subprocess.TimeoutExpired: pass
            except ProcessLookupError: break
        return "killed: " + reason
    while p.poll() is None:
        time.sleep(2); now = time.time(); tail = (out / "events.jsonl").read_text()[-2000:] if (out / "events.jsonl").exists() else ""; done = '"finished"' in tail or '"stopped"' in tail; shown = film.exists() and film.stat().st_size
        if had_card is None and "[gpu lock after" in (out / "game.log").read_text(): had_card = now
        if now - checked > 15:
            checked = now
            if xids() > before: why = kill("the card reported an error (Xid)", 5); break
        if shown and now - film.stat().st_mtime > (600 if done else 30): why = kill("still saving after 10 minutes" if done else "no new frame for 30 s")
        elif not shown and had_card and now - had_card > 600: why = kill("no picture 10 minutes after it got the card")
        elif not shown and not had_card and now - t > 60 * wait: why = kill(f"another job kept the card for {wait:.0f} minutes")
        elif shown and not done and now - (had_card or t) > 60 * minutes and not (out / "stop").exists(): (out / "stop").touch(); why = f"out of time after {minutes:.0f} minutes"
    xid = xids() - before; (out / "process.json").write_text(json.dumps(dict(plan=plan, options=extra, code=p.returncode, end=why, xid=xid, seconds=round(time.time() - t), offline=True))); return p.returncode


# ------------------------------------------------------------------ read a run back
class Run:
    def __init__(self, d):
        self.d = Path(d); r = np.fromfile(self.d / "frames.f64"); r = r[:len(r) // 18 * 18].reshape(-1, 18); self.c2w, self.when, self.recalled = r[:, :16].reshape(-1, 4, 4), r[:, 16], r[:, 17]
        self.events = [json.loads(l) for l in (self.d / "events.jsonl").read_text().splitlines()]; self.K = np.array(json.loads((self.d / "K.json").read_text())); self.info = json.loads((self.d / "process.json").read_text()) if (self.d / "process.json").exists() else {}
        self.finished = any(e["what"] == "finished" for e in self.events); n = [e["frame"] for e in self.events]; self.n = len(self.c2w)
        self.minute = lambda i: (self.when[min(i, self.n - 1)] - self.when[0]) / 60

    def of(self, *what): return [e for e in self.events if e["what"] in what]

    def pictures(self, wanted):
        """{frame: picture}, in one pass over the video."""
        wanted, got, cap, i = sorted({int(w) for w in wanted if 0 <= w < self.n}), {}, cv2.VideoCapture(str(self.d / "video.mp4")), 0
        for w in wanted:
            while i <= w:
                if not cap.grab(): return got
                i += 1
            ok, f = cap.retrieve()
            if ok: got[w] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        return got

    def pieces(self, spans):
        """(first frame, pictures) for each stretch (start, length), in order and without overlap, in one pass over the video."""
        cap, i = cv2.VideoCapture(str(self.d / "video.mp4")), 0
        for s, k in spans:
            while i < s and cap.grab(): i += 1
            out = []
            while i < min(self.n, s + k):
                ok, f = cap.read()
                if not ok: break
                out.append(cv2.cvtColor(cv2.resize(f, (640, 352), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)); i += 1
            if len(out) > 1: yield s, out


def label(p, text, wide=480):
    p = cv2.resize(p, (wide, wide * p.shape[0] // p.shape[1]), interpolation=cv2.INTER_AREA).copy(); cv2.rectangle(p, (0, 0), (wide, 20), (0, 0, 0), -1); cv2.putText(p, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA); return p


def sheet(path, rows):
    rows = [r for r in rows if r]
    if not rows: return None
    n = max(map(len, rows)); blank = np.zeros_like(rows[0][0]); cv2.imwrite(str(path), cv2.cvtColor(np.vstack([np.hstack(r + [blank] * (n - len(r))) for r in rows]), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); return str(path)


def depths():
    """Metres to everything in a shown frame, read by the depth model from that frame alone."""
    import torch
    from neural.lift import Lifter
    with card(): lift = Lifter(DEV)
    def read(p, fov):
        if DEV == "cpu":                                        # the last step of the depth model (sparse refinement) runs on the card only
            with torch.no_grad(): o = lift.model.infer(torch.from_numpy(p.copy()).permute(2, 0, 1).float() / 255, fov_x=fov, use_fp16=False, refine_steps=0, resolution_level=5)
            return torch.where(o["mask"].bool(), o["depth"].float(), torch.inf).numpy()
        with card(): return lift(torch.from_numpy(p.copy()), fov_x_deg=fov, quick=True)["depth"].cpu().numpy()
    return read


def torn_parts():
    """How much of each shown picture is torn, smeared or melted, and where."""
    from eval.broken import Broken
    with card(): b = Broken()
    return lambda pics: [(100 * float((m > 0).mean()), m > 0) for m in b.raw(pics)]


# ------------------------------------------------------------------ judge
class Judge:
    depth = detector = broken = None
    jumps, steps, torn, contrast = [], [], {}, 0.        # until steady() has looked

    def __init__(self, out):
        self.out = Path(out); self.runs = [Run(d) for d in (self.out / "play", self.out / "reload") if (d / "frames.f64").exists() and (d / "events.jsonl").exists() and (d / "K.json").exists()]; self.v, self.net = {k: ("not tested", "", []) for k in NAMES}, LPIPS(); self.pics = self.out / "pictures"; self.pics.mkdir(exist_ok=True)
        if not self.runs or self.runs[0].n < 48: raise SystemExit(f"{self.out}: no recorded frames. Read {self.out}/play/game.log")
        self.need = [set() for _ in self.runs]; self.first, self.looks, self.later, self.missing = {}, {}, [], []
        for k, r in enumerate(self.runs):
            for e in r.of("view"):
                if e["last"] >= r.n: continue
                self.need[k].add(e["last"]); key = (e["place"], e["heading"])
                look = (e["last"], e.get("doors") or {})
                if key not in self.first:
                    if k == 0: self.first[key] = e["last"]; self.looks[key] = [look]
                elif k == 0 and e["visit"] == "first": self.looks[key].append(look); self.later.append((key, SECOND_LOOK, k, *look))
                else: self.later.append((key, e["visit"], k, *look))
            self.missing += [(e["place"], e["visit"]) for e in r.of("not_reached")]
            for e in r.of("door_seen", "door_open_view"): self.need[k].add(e["last"])
            for e in r.of("push"): self.need[k].add(e["first"] - 1)
            self.need[k] |= set(range(0, r.n, max(24, r.n // 60)))
        self.shot = [r.pictures(w) for r, w in zip(self.runs, self.need)]

    def keep(self, name, make):
        """What was worked out from the first process alone is kept beside the run, so that a report made while the reload still plays is not made twice. Another film or another line in the checks makes all of it anew."""
        import hashlib, pickle
        f = self.out / "kept.pkl"
        if not hasattr(self, "kept"):
            self.sign = (self.runs[0].n, hashlib.sha1(b"".join((ROOT / p).read_bytes() for p in ("tests/walk_game.py", "eval/metrics.py", "eval/objects.py", "eval/broken.py"))).hexdigest(), DEV)
            try: self.kept = pickle.loads(f.read_bytes()); self.kept = self.kept if self.kept["sign"] == self.sign else {"sign": self.sign}
            except (OSError, KeyError, EOFError, pickle.UnpicklingError): self.kept = {"sign": self.sign}
        if name not in self.kept: self.kept[name] = make(); g = f.with_suffix(".new"); g.write_bytes(pickle.dumps(self.kept)); g.replace(f)
        return self.kept[name]

    def say(self, k, verdict, why, pics=()): self.v[k] = (verdict, why, [p for p in pics if p])

    def compare(self):
        """Every heading at every place, first visit against each later one, with a view of somewhere else as the yardstick. A door that the player has moved is
        a change he made (P3), so a later view is held against the look of the first visit at which the doors stood as they do now; if there is none, against the
        nearest to it. The second look of the first visit is itself held against the first one wherever the moved door is not in sight."""
        self.rows = []; A = self.shot[0]; known = dict(self.keep("views", dict)); boxes = {e["key"]: e["box"] for e in self.runs[0].of("door_seen", "door_open_view")}; self.listed_at = {}
        def in_sight(key, c):
            if key not in boxes: return True
            lo, hi = map(np.array, boxes[key]); q = np.linalg.inv(c) @ np.r_[(lo + hi) / 2, 1]; d = float(np.hypot(q[0], q[2])); reach = float(max(hi[:2] - lo[:2])); return d < reach or abs(np.arctan2(q[0], q[2])) < np.arctan(self.runs[0].K[0, 2] / self.runs[0].K[0, 0]) + np.arcsin(reach / d)       # the leaf swings as far as it is wide
        for (place, h), visit, k, j, doors in self.later:
            looks = self.looks[place, h][:1] if visit == SECOND_LOOK else self.looks[place, h]; i, then = min(looks, key=lambda q: sum(q[1].get(d) != v for d, v in doors.items())); moved = [d for d, v in doors.items() if then.get(d, v) != v]
            if visit == SECOND_LOOK and any(in_sight(d, self.runs[0].c2w[i]) for d in moved): continue
            if visit != SECOND_LOOK: self.listed_at.setdefault((place, h), i)
            far, deg = apart(self.runs[0].c2w[i], self.runs[k].c2w[j]); a, b = A.get(i), self.shot[k].get(j)
            if a is None or b is None: continue
            r = dict(place=place, heading=h, visit=visit, run=k, frame_first=i, frame_later=j, apart_m=round(far, 3), apart_deg=round(deg, 2), doors_moved=moved, minutes=round(self.runs[0].minute(i) if k else self.runs[0].minute(j) - self.runs[0].minute(i), 1))
            if far > .05 or deg > .5: r["same"] = None
            else: m = known.get((k, i, j)) or known.setdefault((k, i, j), revisit(a, b, self.net)); r.update({q: round(float(m[q]), 3) for q in SAME}); r["same"] = bool(all(not np.isfinite(m[q]) or m[q] <= SAME[q] for q in SAME))
            self.rows.append(r)
        self.kept.pop("views"); self.keep("views", lambda: {q: m for q, m in known.items() if q[0] == 0})
        other = [(self.first[p, h], self.first[p, (h + 180) % 360]) for p, h in self.first if h < 180 and (p, (h + 180) % 360) in self.first][:12]; self.elsewhere = {q: round(float(np.nanmean([revisit(A[i], A[j], self.net)[q] for i, j in other if i in A and j in A])), 3) for q in SAME} if other else {}
        self.sheets = {}
        for place in dict.fromkeys(p for p, _ in self.first):
            rows = []
            for h in range(0, 360, 45):
                if (place, h) not in self.first or self.first[place, h] not in A: continue
                rows.append([label(A[i], f"{place} {h} deg, first visit" + (f", look {n + 1}" if n else "")) for n, (i, _) in enumerate(self.looks[place, h]) if i in A] + [label(self.shot[r["run"]][r["frame_later"]], f"{r['visit']}: look {r.get('look', '-')}, gone {r.get('gone', '-')}, moved {r.get('moved_px', '-')} px" + ("" if r["same"] else "  CHANGED" if r["same"] is False else "  other camera")) for r in self.rows if (r["place"], r["heading"]) == (place, h) and r["visit"] != SECOND_LOOK])
            self.sheets[place] = sheet(self.pics / f"return_{place}.jpg", rows)

    def layout(self, visits):
        """-> verdict, words, pictures for the visits asked for"""
        r = [x for x in self.rows if x["visit"] in visits and x["same"] is not None]; miss = [p for p, v in self.missing if v in visits and (p in CORE or any(q == p for q, _ in self.first))]; bad = [x for x in r if not x["same"]]
        if not r and not miss: return "not tested", "no return visit in this run", []
        words = f"{len(r) - len(bad)} of {len(r)} views the same" + (f"; worst: {', '.join('%s %d deg (gone %.0f%%)' % (x['place'], x['heading'], 100 * x['gone']) for x in sorted(bad, key=lambda x: -x['gone'])[:3])}" if bad else "") + (f"; could not reach {', '.join(sorted(set(miss)))}" if miss else "") + (f". A different place scores {self.elsewhere}" if self.elsewhere else "")
        return ("fail" if bad or miss else "pass"), words, [self.sheets.get(p) for p in dict.fromkeys(x["place"] for x in r)]

    def things(self, visits):
        """P2: 20 things listed from the first visit by a detector, before any return picture is compared."""
        if not hasattr(self, "listed"):
            A = self.shot[0]; at = {**self.first, **self.listed_at}; seen = lambda core: {k: A[i] for k, i in at.items() if i in A and (k[0] in CORE) == core}; self.found = []
            def pick():                                         # first from the places that every later visit looks at again
                det = self.detector or objects.detector(); got = objects.pick(seen(True), self.runs[0].K, det=det); rest = seen(False); more = objects.pick(dict(sorted(rest.items(), key=lambda v: v[0][0] not in ("cafe", "laundry"))[:24]), self.runs[0].K, n=20 - len(got), det=det) if len(got) < 20 else []
                for t in more: t["id"] += len(got)
                return got + more
            self.listed = self.keep(f"things {sorted(at.items())}", pick)
            for t in self.listed:
                for r in self.rows:
                    if (r["place"], r["heading"]) == (t["place"], t["heading"]) and r["same"] is not None and r["visit"] != SECOND_LOOK: self.found.append(dict(id=t["id"], visit=r["visit"], run=r["run"], frame=r["frame_later"], **objects.compare(A[r["frame_first"]], self.shot[r["run"]][r["frame_later"]], t["box"], self.net)))
            crop = lambda p, t: cv2.resize((lambda q: p[q[1]:q[3], q[0]:q[2]])(objects.region(t["box"], p.shape, .3, 160)), (200, 200), interpolation=cv2.INTER_AREA)
            self.crops = sheet(self.pics / "twenty_things.jpg", [[label(crop(A[at[t["place"], t["heading"]]], t), f"{t['id']} {t['label']}", 200)] + [label(crop(self.shot[f["run"]][f["frame"]], t), f"{f['visit']} {'ok' if f['same'] else 'CHANGED'} {f['look']:.2f}", 200) for f in self.found if f["id"] == t["id"]] for t in self.listed])
        f = [x for x in self.found if x["visit"] in visits]; bad = [x for x in f if not x["same"]]; seen = {x["id"] for x in f}; signs = sum(t["sign"] for t in self.listed); name = {t["id"]: t["label"] for t in self.listed}
        words = f"{len(self.listed)} things listed, {signs} of them signs; {len(seen)} looked up again, {len({x['id'] for x in bad})} changed or gone" + (f" ({', '.join(sorted({name[x['id']] for x in bad}))})" if bad else "")
        rooms = {e["place"] for q in self.runs for e in q.of("view") if e.get("room") != "street"}; inside = {t["id"] for t in self.listed if t["place"] in rooms} & seen      # P2 names furniture and shop stock, so a street corner alone is no proof
        return ("fail" if bad else "pass" if len(seen) == 20 and signs >= 3 and len(inside) >= 5 else "not tested"), words + f"; {len(inside)} of them inside a room (at least 5 needed)", [self.crops]

    def doors(self, visits):
        e = [x for r in self.runs for x in r.of("door_state") if x["visit"] in visits]; bad = [x for x in e if x["left"] != x["now"]]
        if not e: return "not tested", "no door was used and checked again"
        return ("fail" if bad else "pass"), f"{len(e) - len(bad)} of {len(e)} doors as left" + (f"; wrong: {[(x['key'], x['left'], x['now']) for x in bad]}" if bad else "")

    def open_door(self):
        """An open door has to LOOK open: the same view just before and just after E must differ inside the door frame, and only there."""
        rows, out = [], []
        for k, r in enumerate(self.runs):
            seen = None
            for e in r.of("door_seen", "door_open_view"):
                if e["what"] == "door_seen": seen = e; continue
                a, b = self.shot[k].get(seen["last"]) if seen else None, self.shot[k].get(e["last"])
                if a is None or b is None or seen["state"] == "open": continue
                lo, hi = map(np.array, e["box"]); c = np.linalg.inv(r.c2w[e["last"]]); q = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ c.T; q = q[q[:, 2] > .2]
                if not len(q): continue
                u, v = q[:, 0] / q[:, 2] * r.K[0, 0] + r.K[0, 2], q[:, 1] / q[:, 2] * r.K[1, 1] + r.K[1, 2]; h, w = a.shape[:2]; x0, x1, y0, y1 = int(np.clip(u.min(), 0, w - 65)), int(np.clip(u.max(), 65, w)), int(np.clip(v.min(), 0, h - 65)), int(np.clip(v.max(), 65, h))
                box = lambda p: cv2.resize(p[y0:y1, x0:x1], (320, 512), interpolation=cv2.INTER_AREA); change = self.net(box(a), box(b)); out.append(dict(door=e["key"], into=e["into"], run=k, change=round(change, 3))); mark = lambda p: cv2.rectangle(p.copy(), (x0, y0), (x1, y1), (255, 0, 0), 3)
                rows.append([label(mark(a), f"{e['into']} door before E"), label(mark(b), f"after E: change inside the frame {change:.2f}")])
        return out, sheet(self.pics / "doors.jpg", rows)

    def solid(self):
        """Walking straight at things: did he get to the far side of something that the picture showed? Depth is read from the shown frame itself, not from the game's
        own walls. He slides along a wall that he meets at an angle, so it is his whole path that is held against the picture, not the length of it: he went through if
        he ends up behind a surface and his path crosses it. A touch: something stopped him, and it is where the picture shows something."""
        todo = [(k, a, b) for k, r in enumerate(self.runs) for a, b in zip(r.events, r.events[1:]) if a["what"] == "push" and b["what"] in ("pushed", "closed_door")]
        if not todo: return self.say("C1", "not tested", "nothing was walked into")
        rows, shut, model = [], [], []
        def depth(p, fov):
            if not model: model.append(self.depth or depths())
            return model[0](p, fov)
        for k, a, b in todo:
            r, f = self.runs[k], a["first"] - 1; p = self.shot[k].get(f)
            if p is None: continue
            fov = float(np.degrees(2 * np.arctan(p.shape[1] / 2 / r.K[0, 0]))); d = self.keep(f"depth {f}", lambda: depth(p, fov).astype(np.float16)).astype(np.float32) if k == 0 else depth(p, fov); h, w = d.shape; yy, xx = np.mgrid[0:h, 0:w]; z = np.where(np.isfinite(d), d, 1e3); X, Y = (xx - r.K[0, 2]) / r.K[0, 0] * z, (yy - r.K[1, 2]) / r.K[1, 1] * z; body = (Y > -.1) & (Y < 1.2)       # from the head to 45 cm above the ground
            q = np.stack([X[body], z[body]], -1); free = lambda u: float(np.percentile(m, 5)) if len(m := (q @ u)[(np.abs(q @ np.array([-u[1], u[0]])) < .2) & (q @ u > .05)]) > 200 else np.inf
            path = (r.c2w[f:max(b["frame"], f + 2), :3, 3] @ np.linalg.inv(r.c2w[f])[:3, :3].T + np.linalg.inv(r.c2w[f])[:3, 3])[:, [0, 2]]; ahead, walked = free(np.array([0., 1.])), b["walked_m"]; behind = False
            if len(path) > 1 and np.linalg.norm(path[-1] - path[0]) < .5 * walked: path = np.array([[0., 0.], [0., walked]])                 # the film does not show the way: take the length of it
            for e in path[::4].tolist() + [path[-1].tolist()]:
                e = np.array(e); far = float(np.linalg.norm(e))
                if far > .3 and far > (g := free(e / far)) + max(.35, .15 * g): behind = True
            line = np.concatenate([np.linspace(s, t, 2 + int(np.linalg.norm(t - s) / .05)) for s, t in zip(path[:-1], path[1:])]); near = q[::7][np.abs(q[::7]).max(1) < 5]; gap = np.linalg.norm(near[:, None] - line[None], axis=-1) if len(near) else np.full((1, 1), 9.)
            through = behind and int((gap.min(1) < .15).sum()) >= 5; stopped = walked < (a.get("wanted_m") or b.get("wanted_m") or (2.33 if b["what"] == "closed_door" else 3.27)) - .4; close = float(gap[:, -1].min()) < .8 or b["what"] == "closed_door" and not b["passed"]
            if b["what"] == "closed_door" and b["passed"]: shut.append(b["into"])
            rows.append(dict(place=a["place"], room=a.get("room", "street"), free_m=round(ahead, 2), walked_m=walked, forward_m=round(float(path[-1][1]), 2), nearest_m=round(float(gap[:, -1].min()), 2), through=bool(through), touched=bool(stopped and close and not through), stopped=bool(stopped), door=b["what"] == "closed_door", picture=p))
        self.pushes = [{k: v for k, v in x.items() if k != "picture"} for x in rows]; through = [x for x in rows if x["through"]]; touched = [x for x in rows if x["touched"]]; order = through + touched + [x for x in rows if not x["through"] and not x["touched"]]
        pic = sheet(self.pics / "walked_into.jpg", [[label(x["picture"], f"{x['place']}: free {x['free_m']:.1f} m, walked {x['walked_m']:.1f} m" + ("  WENT THROUGH" if x["through"] else "  stopped" if x["touched"] else "  no touch"), 400) for x in order[i:i + 4]] for i in range(0, len(order), 4)]); out = sum(x["room"] == "street" for x in touched)
        words = f"{len(rows)} tries at walls, doors and furniture: stopped by one {len(touched)} times ({out} on the street, {len(touched) - out} in rooms, {sum(x['door'] for x in touched)} of them closed doors; at least {TOUCHES} needed), went through {len(through)}, stopped where the picture shows nothing {sum(x['stopped'] and not x['touched'] and not x['through'] for x in rows)}; closed doors passed: {shut or 'none'}"
        for k, r in enumerate(self.runs):                       # and the ground: how far below its first height does the eye ever get?
            low = r.c2w[:, 2, 3] - np.median(r.c2w[:24, 2, 3]); i = int(low.argmin())
            if low[i] < -1 and k == 0: through.append(None); words += f"; sank {-low[i]:.1f} m into the ground, minute {r.minute(i):.1f}, near ({r.c2w[i, 0, 3]:.0f}, {r.c2w[i, 1, 3]:.0f})"
        self.say("C1", "fail" if through or shut else "pass" if len(touched) >= TOUCHES and 0 < out < len(touched) else "not tested", words, [pic])

    def space(self):
        loop = sorted((e for r in self.runs for e in r.of("round_the_block")), key=lambda e: -(e["ok"] and e["corners_reached"] == e["of"]))
        if not loop: return self.say("C2", "not tested", "the block was not walked")
        whole = sum(e["ok"] and e["corners_reached"] == e["of"] for e in loop)
        home = [x for x in self.rows if x["place"] == "start" and x["visit"] == "return"]; same = bool(home) and all(x["same"] for x in home if x["same"] is not None); full = loop[0]["ok"] and loop[0]["corners_reached"] == loop[0]["of"]
        self.say("C2", "fail" if not full or home and not same else "not tested", f"{whole} of {len(loop)} laps complete; best lap: past {loop[0]['corners_reached']} of {loop[0]['of']} corners and street middles and {'got' if loop[0]['ok'] else 'did not get'} back; the start looks {'the same' if same else 'different' if home else 'unchecked'}. Whether rooms fit inside their buildings needs a look at the sheets", [self.sheets.get("start")])

    def steady(self):
        """Melting and popping in one-second pieces, spread over the run."""
        self.v["C3"], self.steps, self.jumps, self.torn, self.contrast = self.keep("steady", self._steady)

    def _steady(self):
        r = self.runs[0]; minutes = r.minute(r.n - 1); starts = np.linspace(0, r.n - 40, int(np.clip(r.n // 480, 8, 40))).astype(int); got = r.pictures([i for s in starts for i in range(s, s + 25)]); rows = []
        for s in starts:
            f = [got[i] for i in range(s, s + 25) if i in got]
            if len(f) < 25: continue
            f = np.stack(f); w = [x["solid_px"] for x in rigid(f, r.c2w[s:s + 25], r.K) if np.isfinite(x["solid_px"])]; rows.append(dict(frame=int(s), minute=round(r.minute(s), 1), pops=round(100 * float(np.mean([x["pops"] for x in flicker(f, 3)])), 2), solid_px=round(float(np.mean(w)), 2) if w else None))
        spans = [(int(s), 200) for s in (np.linspace(0, r.n - 200, 30).astype(int) if r.n > 6000 else range(0, r.n - 24, 200))]; self.jumps, length = [], 0.
        shown, cuts = [], [e["frame"] for e in r.of("put_back")]
        for s, f in r.pieces(spans):                                                                                    # the whole run, or 30 pieces of a long one
            e = exposure(f); length += r.minute(s + len(f) - 1) - r.minute(s); hit = [(int(i), float(e[i])) for i in np.where(np.abs(e) > JUMP)[0] if not any(-8 <= s + i - c < 48 for c in cuts)]; self.jumps += [(s + i, round(x, 1)) for i, x in hit]
            shown += [(x, [label(f[i], f"minute {r.minute(s + i):.2f}, frame {s + i}"), label(f[i + 1], f"next frame: {x:+.0f} levels")]) for i, x in sorted(hit, key=lambda q: -abs(q[1]))[:2]]
        rate = len(self.jumps) / max(length, 1e-6); flash = sheet(self.pics / "brightness_jumps.jpg", [q for _, q in sorted(shown, key=lambda q: -abs(q[0]))[:8]])
        self.contrast = round(float(np.median([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).std() for x in self.shot[0].values()])), 1)
        look = sorted(i for i in range(0, r.n, max(24, r.n // 60)) if i in self.shot[0]); self.torn = dict(zip(look, (self.broken or torn_parts())([self.shot[0][i] for i in look]))); ugly = sorted((i for i in look if self.torn[i][0] > TORN), key=lambda i: -self.torn[i][0])
        torn = sheet(self.pics / "most_broken.jpg", [[label(paint(self.shot[0][i], self.torn[i][1], 480), f"minute {r.minute(i):.1f}: {self.torn[i][0]:.0f}% broken") for i in ugly[j:j + 4]] for j in range(0, min(16, len(ugly)), 4)])
        worst = sorted(rows, key=lambda x: -(x["pops"] + (x["solid_px"] or 0)))[:6]; pic = sheet(self.pics / "least_steady.jpg", [[label(got[x["frame"] + d], f"minute {x['minute']}, +{d} frames: pops {x['pops']}%, wobble {x['solid_px']} px") for d in (0, 12, 24)] for x in worst]); bad = [x for x in rows if x["pops"] > 3 or (x["solid_px"] or 0) > 3]
        self.steps = rows; self.say("C3", "fail" if bad or ugly or rate > JUMPS else "not tested", f"The whole picture jumps in brightness {rate:.0f} times a minute (limit {JUMPS:.0f}); {len(ugly)} of {len(look)} pictures are over {TORN}% broken; {len(bad)} of {len(rows)} one-second pieces melt or pop (over 3% popping, or surfaces over 3 px off a solid world). " + ("Half an hour was recorded, so this passes once someone has looked at the sheets" if minutes >= 30 else f"Only {minutes:.0f} of 30 minutes recorded"), [pic, torn, flash, self.timeline]); return self.v["C3"], self.steps, self.jumps, {i: (v[0], None) for i, v in self.torn.items()}, self.contrast

    def judge(self):
        r = self.runs[0]; minutes = r.minute(r.n - 1); gaps = np.diff(r.when); self.timeline = sheet(self.pics / "timeline.jpg", [[label(self.shot[0][i], f"minute {r.minute(i):.1f}", 320) for i in t[j:j + 6]] for t in [sorted(i for i in range(0, r.n, max(24, r.n // 60)) if i in self.shot[0])] for j in range(0, len(t), 6)])
        self.compare(); a, b, c = self.layout({SECOND_LOOK, "return", "again", "last"}); laps = [x for x in self.rows if x["same"] is not None and (x["visit"] == "on" or x["visit"].startswith("away"))]; never = sorted({p for p, _ in self.missing} - {p for p, _ in self.first})
        if never and a == "pass": a = "not tested"                                   # the district has three places to enter
        self.say("P1", a, b + (f". On the laps in between {sum(x['same'] for x in laps)} of {len(laps)} views the same" if laps else "") + (f". Never entered at all: {', '.join(never)}" if never else ""), c); self.say("P2", *self.things({"return", "again", "last"}))
        s, w = self.doors({"return"}); opened, pic = self.open_door(); shut = [x for x in opened if x["change"] < .25]; self.say("P3", "fail" if shut else s, w + (f"; {len(shut)} of {len(opened)} opened doors still look shut" if opened else "; no opened door was seen"), [pic])
        gone4 = [e for q in self.runs for e in q.of("away_over")]
        for k, tags in (("P4", tuple(e.get("visit", f"after{e['wanted']:.0f}") for e in gone4) or ("after5", "after30")), ("P5", ("reload",))):
            a, b, c = self.layout(set(tags)), self.doors(set(tags)), self.things(set(tags)); away = {x["visit"] for x in self.rows}; all3 = [a[0], b[0], c[0]]; full = all(t in away for t in tags); gone = gone4 if k == "P4" else []; full = full and (k == "P5" or {5., 30.} <= {float(e["wanted"]) for e in gone} and all(e["minutes"] >= e["wanted"] and (e["closest_m"] or 0) > 10 for e in gone))
            if gone: a = (a[0], "out of sight of the start and the shop for " + " and ".join(f"{e['minutes']:.1f} minutes, never nearer than {e['closest_m']} m" if e["closest_m"] else f"{e['minutes']:.1f} minutes, but the far side of the block was not reached" for e in gone) + "; " + a[1], a[2])
            self.say(k, "fail" if "fail" in all3 else "pass" if all3 == ["pass"] * 3 and full else "not tested", f"{a[1]}; {b[1]}; {c[1]}", a[2] + c[2])
        if len(self.runs) < 2 and (self.out / "reload").exists(): self.say("P5", "fail", "the second process did not get as far as showing a picture: read reload/game.log")
        for k, look in (("C1", self.solid), ("C2", self.space), ("C3", self.steady))[:2 if os.environ.get("EVAL_SHORT") else 3]:
            try: look()
            except Exception as e: traceback.print_exc(); self.say(k, "not tested", f"the check itself broke: {e!r}")
        log = (self.out / "play/game.log").read_text() if (self.out / "play/game.log").exists() else ""; told = next((json.loads(x) for x in log.splitlines() if x.startswith('{"mode"')), {}); opt = dict(o.split("=", 1) for o in r.info.get("options", []) if "=" in o)
        crowd = int(told.get("people", opt.get("people", 0)) or 0) + int(told.get("cars", opt.get("cars", 0)) or 0); last = [q.of("drawn")[-1] for q in self.runs if q.of("drawn")]; n = {w: sum(e[w] for e in last) for w in ("hand_car", "hand_person", "painted_car", "painted_person")}; hand = n["hand_car"] + n["hand_person"]; watched = len(last) == len(self.runs) and all(e["watched"] for e in last)
        self.say("E1", "fail" if hand else "pass" if watched else "not tested", (f"drawn on the street: shapes written by hand (_car, _capsule in live/actors.py) {hand} times ({n['hand_car']} cars, {n['hand_person']} people), figures painted by the engine {n['painted_car'] + n['painted_person']} times ({n['painted_car']} cars, {n['painted_person']} people)" if last else "what was drawn on the street was not counted in this run") + ("" if hand or not watched else ". To be confirmed by eye; streets and rooms come from the district's text and pictures (neural/block.py)") + (". The counter did not work in every process" if last and not watched else ""), [self.timeline])
        hole = float(gaps.max()) if len(gaps) else 0.; ours = bool(r.of("stopped")); crash = (r.info.get("code") or 0) != 0 or not r.finished and not ours; self.say("K2", "fail" if crash or hole > 1 else "pass" if minutes >= 60 else "not tested", f"{minutes:.1f} of 60 minutes without a stop, longest pause {hole:.2f} s, {r.n / max(1e-6, 60 * minutes):.1f} frames/s" + (f"; the game ended early ({r.info.get('end')}, code {r.info.get('code')})" if crash else "; the test itself ran out of time" if ours else ""), [self.timeline])
        legs = {e["leg"].split(":")[0] for e in r.of("leg")}; six = {"start", "shop", "doors"} <= legs and bool(legs & {"block", "block_rooms"}) and len(self.runs) > 1 and all(q.finished and not q.of("pilot_error") for q in self.runs) and not any(p in CORE for p, _ in self.missing); wrong = [k for k in ("P1", "P2", "P3", "P5", "C1", "C2") if self.v[k][0] == "fail"]
        self.say("M1", "fail" if six and wrong else "pass" if six and all(q.info.get("offline") for q in self.runs) else "not tested", "the game had no network at all" + (f", but the walk test itself fails on {', '.join(wrong)}" if six and wrong else "" if six else ", but the full walk test was not completed"))
        self.say("E2", "not tested", "run this again with the second district"); self.say("C4", "not tested", "needs a reviewer"); self.say("R1", "not tested", f"needs ten people. Early warning: contrast {self.contrast:.0f}, real clips {REAL_CONTRAST[0]} to {REAL_CONTRAST[1]}" + (", so the picture looks washed out" if self.contrast < REAL_CONTRAST[0] else "")); self.say("R2", "not tested", "needs minute 1 and minute 60 in the same vote"); self.say("R3", "not tested", "needs a look at the video" if crowd else "nobody was on the street in this run", [self.timeline]); trap = [(k, e) for k, q in enumerate(self.runs) for e in q.of("trapped")]; self.say("K1", "fail" if trap else "not tested", "; ".join(f"no way out of {e['place']} any more, {'after the reload' if k else 'minute %.1f' % self.runs[k].minute(e['frame'])}" for k, e in trap) or "needs a first-time player: this walk was scripted")
        if trap: self.say("P1", "fail", f"The way out closed behind the player and the test had to put them back outside {len(trap)} times ({', '.join(sorted({e['place'] for _, e in trap}))}). {self.v['P1'][1]}", self.v["P1"][2])
        return self.write(minutes)

    def write(self, minutes):
        n = {s: sum(v[0] == s for v in self.v.values()) for s in ("pass", "fail", "not tested")}; r = self.runs[0]; rel = lambda p: os.path.relpath(p, self.out)
        lines = [f"# Walk test: {self.out.name}", "", f"**{n['pass']} pass, {n['fail']} fail, {n['not tested']} not tested**, of 17. {minutes:.1f} minutes played, {r.n} frames. Plan: `{r.info.get('plan')}`. Options: `{' '.join(r.info.get('options', []))}`.", "", "A pass here is a pass by the numbers. It is not confirmed until someone has looked at the pictures.", "", "| ID | Requirement | Verdict | Why | Pictures |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {k} | {NAMES[k]} | **{v}** | {why} | {' '.join(f'[{Path(p).stem}]({rel(p)})' for p in pics)} |" for k, (v, why, pics) in self.v.items()]; stuck = [e for q in self.runs for e in q.of("blocked", "no_door", "nothing_near", "no_way", "sunk", "cannot_reach", "not_reached", "trapped", "pilot_error")]
        lines += ["", "## Where the player got stuck", ""] + ([f"- minute {self.runs[0].minute(e['frame']):.1f}, at {e['pos']}: {e['what']} {e.get('name') or e.get('into') or e.get('place') or e.get('error') or ''} {'%.1f m short' % e['short_by_m'] if 'short_by_m' in e else ''}" for e in stuck[:40]] or ["Nowhere."])
        (self.out / "report.md").write_text("\n".join(lines) + "\n"); (self.out / "report.json").write_text(json.dumps(dict(verdicts={k: dict(verdict=v, why=w, pictures=[rel(p) for p in ps]) for k, (v, w, ps) in self.v.items()}, minutes=round(minutes, 2), frames=r.n, limits=SAME, elsewhere=self.elsewhere, broken={str(i): round(v[0], 1) for i, v in self.torn.items()}, views=self.rows, things=self.listed, found=self.found, steady=self.steps, pushes=getattr(self, "pushes", []), brightness_jumps=self.jumps, contrast=self.contrast, stuck=stuck), indent=1, default=float)); print("\n".join(lines)); print(self.out / "report.md"); return self.v


def main(args):
    g = dict(a.split("=", 1) for a in args)
    if "judge" in g: return Judge(Path(g["judge"]).resolve()).judge()
    limit = float(g.pop("limit", 90)); name = g.pop("plan", "quick"); first, second = PLANS.get(name, (name, None)); street = Path(g.pop("street", ROOT / "live/out/streets/day")).resolve(); out = Path(g.pop("out", ROOT / f"sprint/out/{time.strftime('%m%d_%H%M')}_{street.name}_{name if name in PLANS else 'custom'}")).resolve(); extra = [f"street={street}", f"save={out / 'save'}", *(f"{k}={v}" for k, v in g.items())]
    play(out / "play", first, extra + ["new=1"], limit)
    if second and (out / "save").exists(): (out / "reload").mkdir(exist_ok=True); (out / "reload/places_before.json").write_text((out / "play/places.json").read_text()); play(out / "reload", second, extra, limit)
    return Judge(out).judge()


if __name__ == "__main__": main(sys.argv[1:])
