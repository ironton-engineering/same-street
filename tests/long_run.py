"""Test run 1 and 2: everything SPRINT.md section 5 asks of parts B, C and D, one after the other, with nobody watching. Started by sprint/test_run.sh.

  walk     the full walk test and on to minute 61, in one process, then quit, load the save in a new process and compare (B, C)
  again    only if the walk broke off: the walk test once more, in full if there is time, else without the 30 minutes away
  second   the second district: layout, things, doors and walls (D). With end=HH:MM it gets what time is left, and is the only part that is ever cut short
  vote     the 10 second clips and the page for the ten people
  judge    a report for each walk
  report   report.md: all 17 requirements over all parts. The worst verdict of any part counts.

The clips and the reports are made on the processor: those of the walk while the next part plays. With end=HH:MM a report that is not ready at that
time is given up, and report.md says so. A part that crashes keeps its film and its events, counts as a fail, and the next part starts. After an
error of the card (Xid) nothing uses the card any more. Each part leaves a line in status.txt.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from walk_game import NAMES, PLANS, ROOT, play, xids  # noqa: E402

SLOW = ["taskset", "-c", "16-31", "nice", "-n", "10"] if os.cpu_count() == 32 else ["nice", "-n", "10"]        # the slow half of the processor: the fast half belongs to the game
RANK = {"not tested": 0, "pass": 1, "fail": 2}
SHORT = {"walk": ("start,shop:first,start:return,shop:return,rooms:return,doors:return,away:out:.5,start:after.5,until:5", "start:reload,shop:reload,doors:reload")}        # rehearse=1


class Night:
    def __init__(self, out, street, root, options):
        self.out, self.root = Path(out), Path(root); self.t0, self.xid = time.time(), xids(); g = dict(o.split("=", 1) for o in options); end = g.pop("end", None); self.hours, self.short, self.other, self.game = float(g.pop("hours", 2.25)), g.pop("rehearse", "0") == "1", g.pop("second", None), Path(g.pop("game", ROOT / "tests/pilot.py"))
        self.options, self.ended, self.reports = [f"{k}={v}" for k, v in g.items()], [], {}; self.jobs, self.end = {}, None; self.street = self.keep(Path(street), "street")

        if end:
            now = time.localtime(self.t0); self.end = time.mktime((*now[:3], *map(int, end.split(":")), 0, 0, 0, -1)); self.end += 86400 * (self.end < self.t0); self.hours = (self.end - self.t0) / 3600

    def say(self, part, words):
        line = f"{time.strftime('%H:%M:%S')}  {part}: {words}"; print(line, flush=True); f = (self.out / "status.txt").open("a"); f.write(line + "\n"); f.close()

    def left(self): return self.hours * 60 - (time.time() - self.t0) / 60

    def keep(self, street, name):
        """A copy, so that nobody paints over it while the test runs."""
        assert any(street.glob("kf_*.npz")) or any((street / "mem").glob("kf_*.npz")), f"no painted pictures in {street}"
        shutil.copytree(street, self.out / name); (self.out / name / "from.txt").write_text(str(street)); return self.out / name

    def card(self):
        """May this part use the card? The words why not."""
        if xids() > self.xid: return "the card reported an error (Xid)"
        if not (ROOT / "sprint/GPU_READY").exists(): return "sprint/GPU_READY is gone"
        if shutil.disk_usage(self.out).free < 20 * 2**30: return "less than 20 GB of disk left"

    def note(self, part, verdict, words): self.ended.append((part, verdict, words)); self.say(part, f"{verdict}. {words}")

    def process(self, part, d, plan, options, minutes):
        """One run of the game. -> did it get to the end of its plan?"""
        if why := self.card(): self.note(part, "not run", why); return False
        self.say(part, "started"); play(d, plan, options, minutes, game=self.game); info = json.loads((d / "process.json").read_text()); film = d / "frames.f64"; events = (d / "events.jsonl").read_text() if (d / "events.jsonl").exists() else ""
        frames = film.stat().st_size // 144 if film.exists() else 0; ok = '"finished"' in events and info["code"] == 0; log = [l for l in (d / "game.log").read_text(errors="replace").splitlines() if l.strip()]
        self.note(part, "finished" if ok else "FAILED" if '"stopped"' not in events else "out of time", f"{frames} frames in {info['seconds'] / 60:.1f} minutes with loading, {info['end']}, exit code {info['code']}" + ("" if ok else f". Last words: {' / '.join(l[:200] for l in log[-3:])}")); return ok

    def walk(self, part, plan, minutes, street, more=()):
        """Play, then quit and load the save in a new process."""
        d = self.out / part; first, second = SHORT.get(plan, PLANS["full" if plan == "walk" else plan]) if self.short else PLANS["full" if plan == "walk" else plan]; options = [f"street={street}", f"save={d / 'save'}", *more, *self.options]
        for who in ("cars", "people"):
            if not any((street / who).glob("*.npz")): options = [o for o in options if not o.startswith(f"{who}=")] + [f"{who}=0"]; self.say(part, f"no {who} on the street: none has been painted for it, and the game's stand-in was written by hand (E1)")
        ok = self.process(part, d / "play", first, options + ["new=1"], minutes)
        if second and (d / "save/emergent_state.json").exists() and (d / "play/places.json").exists():
            (d / "reload").mkdir(parents=True, exist_ok=True); shutil.copy(d / "play/places.json", d / "reload/places_before.json"); self.start(f"judge {part}", d) if self.end else None; self.process(f"{part}, reload", d / "reload", second, options, 20)
        elif second: self.note(f"{part}, reload", "not run", "the game left no save")
        return ok

    def second(self):
        """The newest painted street of another district than the first."""
        spec = lambda d: (d / "spec.txt").read_text().strip() if (d / "spec.txt").exists() else next((s.name for s in (ROOT / "specs").iterdir() if d.name.startswith(s.name.split("_")[0])), "coral_mile"); mine = spec(Path((self.street / "from.txt").read_text()))
        found = [Path(self.other).resolve()] if self.other else sorted((d for d in (self.root / "live/out/streets").iterdir() if any((d / "mem").glob("kf_*.npz")) and (d / "doors.json").exists() and spec(d) != mine), key=lambda d: (d / "doors.json").stat().st_mtime)
        if not found: return self.note("second", "not run", "no second district has been painted")
        minutes = min(20., self.left() - 3) if self.end else 20.                    # 3: its report, on the card
        if minutes < 5: return self.note("second", "not run", f"no time left for it: {self.left():.0f} minutes to the end")
        return self.walk("second", "second", minutes, self.keep(found[-1], "street2"), (f"spec={spec(found[-1])}",))

    def tool(self, part, args, minutes):
        """A helper in its own process: if it dies, only its own part is lost."""
        env = dict(os.environ, HF_HUB_OFFLINE="1", **(dict(EVAL_DEVICE="cpu") if self.end or self.card() else {})); log = self.out / f"{part.replace(' ', '_')}.log"
        try: code = subprocess.run([*(SLOW if self.end else []), sys.executable, *args], cwd=ROOT, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT, timeout=60 * minutes).returncode
        except subprocess.TimeoutExpired: code = f"stopped after {minutes} minutes"
        self.say(part, "done" if code == 0 else f"FAILED ({code}), read {log.name}"); return code == 0

    def nobody_waits(self):
        """Is the card's lock free this moment?"""
        import fcntl
        with open(ROOT / ".gpu.lock", "a") as f:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return True
            except OSError: return False

    def start(self, name, d, part_is_last=False):
        """A report made beside the game, on the processor. A second one for the same walk takes the place of the first."""
        if name in self.jobs and self.jobs[name][0].poll() is None: self.jobs[name][0].kill(); self.jobs[name][0].wait()
        log = (self.out / f"{name.replace(' ', '_')}.log").open("w"); (d / "report.json").exists() and (d / "report.json").replace(d / "report_without_reload.json"); card = part_is_last and not self.card() and self.nobody_waits()
        self.jobs[name] = subprocess.Popen([*SLOW, sys.executable, "tests/walk_game.py", f"judge={d}"], cwd=ROOT, env=dict(os.environ, HF_HUB_OFFLINE="1", EVAL_DEVICE="cuda" if card else "cpu", EVAL_THREADS=str(len(os.sched_getaffinity(0)) // 2 or 1), **({"EVAL_SHORT": "1"} if part_is_last else {})), stdout=log, stderr=subprocess.STDOUT), d; self.say(name, f"started on the {'card' if card else 'processor'}")

    def judge(self, part):
        d, name = self.out / part, f"judge {part}"
        if not (d / "play/frames.f64").exists(): return
        if not self.end: done = self.tool(name, ["tests/walk_game.py", f"judge={d}"], 60)
        else:
            if name not in self.jobs or part != "walk": self.start(name, d, part_is_last=part == "second")
            p = self.jobs[name][0]
            try: done = p.wait(max(20, 60 * self.left() - 15)) == 0; self.say(name, "done" if done else f"FAILED ({p.returncode}), read {name.replace(' ', '_')}.log")
            except subprocess.TimeoutExpired: p.kill(); done = False; self.note(name, "not finished", "no time left for it")
        if not done and (d / "report_without_reload.json").exists(): self.reports[part] = json.loads((d / "report_without_reload.json").read_text()); self.note(name, "in part", "this is the report over the first process alone: the one with the reload was not ready")
        if done and (d / "report.json").exists(): self.reports[part] = json.loads((d / "report.json").read_text())

    def beside(self):
        """While the second district plays: the report over the walk with its reload, and the clips."""
        if self.end and (self.out / "walk/play/frames.f64").exists(): self.start("judge walk", self.out / "walk"); self.clipping = threading.Thread(target=self.clips_after, args=(self.jobs["judge walk"][0],), daemon=True); self.clipping.start()

    def run(self):
        parts = dict(walk=lambda: self.walk("walk", "walk", 100, self.street), again=self.again, beside=self.beside, second=self.second, vote=self.vote, clips=self.clips_ready, **{f"judge {p}": lambda p=p: self.judge(p) for p in ("walk", "second", "again")})
        order = ("walk", "again", "beside", "second", "judge second", "judge walk", "judge again", "clips") if self.end else tuple(p for p in parts if p != "clips")
        self.say("start", f"commit {(self.out / 'commit.txt').read_text().strip()[:8]}, street {(self.street / 'from.txt').read_text()}, options {' '.join(self.options) or 'none'}" + (f", to end by {time.strftime('%H:%M', time.localtime(self.end))}" if self.end else ""))
        for name in order:
            try: parts[name]()
            except Exception as e: traceback.print_exc(); self.note(name, "FAILED", f"the test itself broke: {e!r}")
            try: self.report()                                              # after every part: whatever happens later, there is a report
            except Exception: traceback.print_exc(); self.say("report", "FAILED, read the log")
        self.say("end", f"{(time.time() - self.t0) / 60:.0f} minutes. Report: {self.out / 'report.md'}")

    def clips_after(self, job): job.wait(); self.vote()          # one thing at a time beside the game

    def clips_ready(self):
        if hasattr(self, "clipping"): self.clipping.join(max(5, 60 * self.left()))

    def again(self):
        if self.ended and self.ended[0][1] in ("finished", "out of time"): return
        left = self.left() - (8 if self.end else 35)                        # the second district, the clips and the reports need this much
        if self.card() or left < (3 if self.short else 25): return self.note("again", "not run", self.card() or "no time left for a second try")
        self.walk("again", "walk" if self.short or left > 85 else "again", 100 if left > 85 else 25, self.street)

    def vote(self):
        size = {p: (self.out / p / "play/frames.f64").stat().st_size for p in ("walk", "again") if (self.out / p / "play/frames.f64").exists()}
        if not size: return self.note("vote", "not run", "there is no film")
        ok = self.tool("vote", ["-m", "eval.vote", "make", str(self.out / max(size, key=size.get)), f"out={self.out / 'vote'}"], 30); self.clips = json.loads((self.out / "vote/key.json").read_text())["clips"] if ok else []
        self.note("vote", "finished" if ok else "FAILED", f"{sum(c['kind'] != 'real' for c in self.clips)} clips of the game and {sum(c['kind'] == 'real' for c in self.clips)} of real streets, ready to put online: vote/page" if ok else "read vote.log")

    def report(self):
        v = {k: ("not tested", []) for k in NAMES}
        def add(k, verdict, words): v[k] = (max(v[k][0], verdict, key=RANK.get), v[k][1] + [words])
        if self.reports.get("second", {}).get("verdicts", {}).get("E1", {}).get("verdict") == "fail": add("E1", "fail", "In the second district: " + self.reports["second"]["verdicts"]["E1"]["why"])
        for part in ("walk", "again"):
            for k, r in self.reports.get(part, {}).get("verdicts", {}).items():
                if k not in ("E2", "R1", "R2"): add(k, r["verdict"], (f"Second try: " if part == "again" else "") + r["why"] + "".join(f" [{Path(p).stem}]({part}/{p})" for p in r["pictures"]))
        if "walk" in self.reports: v["R1"][1].append(self.reports["walk"]["verdicts"]["R1"]["why"])
        for part, verdict, words in self.ended:
            if part in ("walk", "again") and verdict == "FAILED": add("K2", "fail", f"The {part} broke off: {words}")
            if part.endswith("reload") and verdict == "FAILED": add("P5", "fail", f"After the reload: {words}")
        if "second" in self.reports:
            r = {k: self.reports["second"]["verdicts"][k] for k in ("P1", "P2", "P3", "C1")}; all4 = [x["verdict"] for x in r.values()]; add("E2", "fail" if "fail" in all4 else "pass" if all4 == ["pass"] * 4 else "not tested", "In the second district: " + "; ".join(f"**{k} {x['verdict']}** ({x['why']})" for k, x in r.items()) + ". [Report](second/report.md)")
        for part, verdict, words in self.ended:
            if part == "second" and verdict != "finished": add("E2", "fail" if verdict == "FAILED" else "not tested", f"{verdict}: {words}")
        if n := sum(c["kind"] != "real" for c in getattr(self, "clips", [])):
            v["R1"][1].append(f"{n} clips are ready in vote/page"); late = sum(c["kind"] == "late" for c in self.clips); v["R2"][1].append(f"{late} clips from the last five minutes are in the same vote")
        count = {s: sum(x[0] == s for x in v.values()) for s in RANK}; cell = lambda t: t.replace("|", "/").replace("\n", " ")
        lines = [f"# Test run: {self.out.name}", "", f"**{count['pass']} pass, {count['fail']} fail, {count['not tested']} not tested**, of 17. Commit {(self.out / 'commit.txt').read_text().strip()[:8]}, street `{(self.street / 'from.txt').read_text()}`, options `{' '.join(self.options) or 'none'}`{', a short rehearsal' if self.short else ''}.", "", "A pass here is a pass by the numbers. It is not confirmed until someone has looked at the pictures.", "",
                 "| ID | Requirement | Verdict | Why |", "| --- | --- | --- | --- |", *(f"| {k} | {NAMES[k]} | **{x[0]}** | {cell('. '.join(x[1])) or 'no part got this far'} |" for k, x in v.items()), "", "## How each part ended", "", "| Part | Result | |", "| --- | --- | --- |", *(f"| {a} | {b} | {cell(c)} |" for a, b, c in self.ended), "", "Where the player got stuck, and all pictures: " + (", ".join(f"[{p}]({p}/report.md)" for p in self.reports) or "no part has been judged yet")]
        (self.out / "report.md").write_text("\n".join(lines) + "\n"); (self.out / "report.json").write_text(json.dumps(dict(verdicts={k: dict(verdict=x[0], why=x[1]) for k, x in v.items()}, parts=self.ended), indent=1))


if __name__ == "__main__": Night(*sys.argv[1:4], sys.argv[4:]).run()
