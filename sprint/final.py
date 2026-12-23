"""sprint/FINAL.md: one row for each of the 17 requirements, from the reports of test run 2 and what was decided by people. Run it again whenever a part has been judged.
  python3 sprint/final.py"""
import json, re, time
from pathlib import Path
S = Path(__file__).resolve().parent; R = S / "out/run2"
load = lambda p: json.loads(p.read_text()) if p.exists() else None
W = R / "jw/walk" if (R / "jw/walk/report.json").exists() else R / "walk"; walk = load(W / "report.json"); second = load(R / "second/report.json"); drift = load(R / "drift.json"); log = (R / "status.txt").read_text()
reload_in = bool(walk) and any(x['visit'] == 'reload' for x in walk['views']); w = walk; V = w["verdicts"] if w else {}
night = load(R / "report.json"); ended = {a: (b, c) for a, b, c in (night or {}).get("parts", [])}; over = "  end: " in log
RUN2, RUN1 = "run 2, `rc2` (a92e70e), `block6_live`", "run 1, 368737c, `block5_live`"
link = lambda p: f"[{Path(p).name}]({p})"
def judged(k, wait="waits for the judge"):
    if k not in V: return "open", wait, [], RUN2
    x = V[k]; return x["verdict"], x["why"], [f"{W.relative_to(S)}/{p}" for p in x["pictures"]], RUN2
rows = {k: judged(k) for k in ("E1", "P1", "P2", "P3", "P4", "C1", "C2", "C3", "M1")}
v, why, pics, run = judged("P5"); rows["P5"] = (v, why, pics, run) if reload_in else ("fail" if ended.get("walk, reload", ("",))[0] == "FAILED" else "open", "waits for reload" + (f": {ended['walk, reload'][1]}" if ended.get("walk, reload", ("",))[0] == "FAILED" else ""), [], RUN2)
if not reload_in and "M1" in V: rows["M1"] = ("open", "waits for reload: the game had no network at all; the walk test needs the reload", [], RUN2)
if second or over or ended.get("second"):
    x = (night or {}).get("verdicts", {}).get("E2"); rows["E2"] = (x["verdict"], ". ".join(x["why"]).replace("(second/report.md)", "(out/run2/second/report.md)"), [], "run 2, `rc2` (a92e70e), `calder5_live`") if x else ("open", "waits for second district", [], RUN2)
else: rows["E2"] = ("open", "waits for second district", [], "run 2, `rc2` (a92e70e), `calder5_live`")
rows["R1"] = ("fail", "0 of 8 game clips taken for real (needed: 1 in 3); 20 of 20 clips told apart. 1 of 10 people voted (the owner), voting closed at 11:15", ["out/run1/vote/result.json"], RUN1)
if drift:
    a, b, s = drift["first"], drift["last"], drift.get("same_views", {}); same = "; ".join(f"{p}: {' to '.join(map(str, q['contrast']))} and {' to '.join(map(str, q['fine_detail']))}" for p, q in s.items())
    rows["R2"] = ("not tested", f"No votes on it. Measured drift on the street, first against last five minutes: contrast {a['contrast']} to {b['contrast']}, fine detail {a['fine_detail']} to {b['fine_detail']} (partly other places)" + (f". The same views, first visit against 30 minutes later, contrast and fine detail: {same}" if same else ""), ["out/run2/drift.json", "out/run2_after30.jpg"], RUN2)
rows["K2"] = ("fail", "61.3 minutes without a stop, a cut or a reset, 39,700 frames, 10.8 a second. Three pauses over 1 s: 4.54 s (10:50:08), 1.43 s (10:28:02), 1.06 s (10:31:55). The 1 s limit is ours; GOAL.md names none. The 4.54 s came 36 s after a 16-thread processor job was started beside the game: likely the cause, not proven", ["out/run2/walk/play/process.json", "out/run2/walk/pictures/timeline.jpg"], RUN2)
rows["C4"] = ("not tested", "no reviewer has gone along the route", [], "-"); rows["R3"] = ("not tested", "nobody has judged it from the video", ["out/run2/walk/play/video.mp4"], RUN2); rows["K1"] = ("not tested", "no first-time player yet; the walk was scripted", [], "-")
if (S / "final_notes.json").exists():
    for k, x in load(S / "final_notes.json").items():
        if x.get("interim") and rows[k][0] != "open": continue
        old = rows.get(k, ("not tested", "", [], "-")); rows[k] = (x.get("verdict", old[0]), x.get("why", old[1]) + x.get("add", ""), x.get("evidence", old[2]), x.get("run", old[3]))
final = over and time.strftime("%H:%M") >= "11:40"
for k, x in rows.items():                               # a pass needs its own evidence, there and readable; what is still open at the end was not tested
    gone = [p for p in x[2] if not (S / p).exists() or not (S / p).stat().st_size]
    if x[0] == "pass" and (gone or not x[2]): rows[k] = ("not tested", f"evidence missing: {gone}. {x[1]}", x[2], x[3])
    if x[0] == "open" and final: rows[k] = ("not tested", x[1], x[2], x[3])
FAULTS = load(S / "final_faults.json") or []
NAMES = {m[1]: m[2] for m in re.finditer(r"^\| ([A-Z]\d) \| (.+?) \|", (S.parent / "GOAL.md").read_text(), re.M)}; ORDER = list(NAMES); assert len(ORDER) == 17, ORDER
n = {s: sum(rows[k][0] == s for k in ORDER) for s in ("pass", "fail", "not tested", "open")}; clean = lambda t: re.sub(r" A different place scores \{[^}]*\}\.?", "", t).replace("|", "/").replace("\n", " ")
out = ["# Final report: the 17 MVP requirements", "", f"**{n['pass']} pass, {n['fail']} fail, {n['not tested']} not tested" + (f", {n['open']} open" if n["open"] else "") + f"**. Written {time.strftime('%H:%M')}" + ("" if over and not n["open"] else ", test run 2 is not finished") + ".", "", "\"Pass\" means by the numbers. It is confirmed by eye only where the row says so. A \"fail\" by the numbers stays a fail here even where the eye disagrees; the row says so.", "", "| ID | Requirement | Verdict | Number | Evidence | Run and version |", "| --- | --- | --- | --- | --- | --- |"]
out += [f"| {k} | {NAMES[k]} | **{rows[k][0]}** | {clean(rows[k][1])} | {' '.join(map(link, dict.fromkeys(rows[k][2]))) or '-'} | {rows[k][3]} |" for k in ORDER]
out += ["", "## How it was measured", "", "- Test run 2 is the frozen version `rc2`, played by a scripted player with keys and mouse in a process without a network. The judge's full report over the walk and the reload: [report.md](out/run2/jw/walk/report.md); over the second district: [report.md](out/run2/jw/second/report.md). `out/run2/report.md` was written before both were ready and is out of date.", "- The 5 minutes away of P4 are the lap round the block, counted only while the start and the shop are out of sight. The 30 minutes are a separate walk.", "- Later views are compared with the first-visit view that has the same doors open or shut. Every other change counts."]
if FAULTS: out += ["", "## Faults seen that no row counts", ""] + [f"- {x}" for x in FAULTS]
(S / "FINAL.md").write_text("\n".join(out) + "\n"); print(out[2]); [print(k, rows[k][0], "|", clean(rows[k][1])[:330]) for k in ORDER]
