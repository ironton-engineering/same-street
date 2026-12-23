"""Does the walk test fail when it should? Real recorded frames, put together into runs whose right answer is known. Processor only.

  EVAL_DEVICE=cpu neural/.venv/bin/python tests/test_walk_judge.py
"""
import json, os, sys, tempfile
from pathlib import Path
os.environ["EVAL_DEVICE"] = "cpu"
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np
from eval.capture import look_pose, read_video
from pilot import Recorder
from walk_game import Judge

FILM = read_video(ROOT / "eval/reference/kassel_00105.mp4", 0, 120); OTHER = read_video(ROOT / "eval/reference/dubai_naif_00809.mp4", 0, 120); K = [[900., 0, 640], [0, 900., 352], [0, 0, 1]]


def run(out, back=0, wall=9., leaves=(), door_moves=True, pause=0., finished=True, walked=1.9, slam=False, shop=True, look2=None, drawn=None, tries=12):
    """First visit: 8 views. Second visit: the same views, `back` of them showing another place. look2: the shop seen a second time on the first visit, after the
    bathroom door (in sight at 90 degrees) was opened. "door": only that view changes, and it stays so; "undone": on the return it looks shut again; "wall": another view changes too."""
    d = Path(out) / "play"; d.mkdir(parents=True); r, ev = Recorder(d), []; at = lambda h: look_pose((0, -20, 1.65), 90 + h); say = lambda what, frame, **m: ev.append(dict(what=what, frame=frame, pos=[0, -20, 0], room="street", **m))
    say("leg", 0, leg="start")
    for visit in ("first", "return"):
        for k in range(8):
            for i in range(8): r.add((OTHER if visit == "return" and k < back else FILM)[13 * k + i // 8], at(45 * k), 1)
            say("view", r.n - 8, place="start", visit=visit, heading=45 * k, last=r.n - 1)
        for again in range(2 if look2 and visit == "first" else 1):
            opened = bool(look2) and (again or visit == "return")
            for k in range(8 if shop else 0):
                other = opened and (k == 2 and not (look2 == "undone" and visit == "return") or k == 6 and look2 == "wall")
                for i in range(8): r.add((OTHER if other else FILM)[13 * k + 5], at(45 * k), 1)
                ev.append(dict(what="view", frame=r.n - 8, pos=[0, -20, 0], room="hardware_shop", place="hardware_shop", visit=visit, heading=45 * k, last=r.n - 1, doors={"door:1": "open", "door:2": "open" if opened else "closed"}))
    if look2: ev.append(dict(what="door_open_view", frame=r.n - 8, pos=[0, -20, 0], room="hardware_shop", into="restroom", key="door:2", box=[[-3.4, -20.4, 0], [-3., -19.6, 2]], last=r.n - 1))
    n = np.array([0., -1, 0]); box = [[-.5, -17.2, 0], [.5, -16.8, 2]]
    for i in range(8): r.add(FILM[0], at(0), 1)
    say("door_seen", r.n - 8, into="hardware_shop", state="closed", key="door:1", box=box, last=r.n - 1)
    say("push", r.n, place="closed hardware_shop door", heading=90, first=r.n)
    for i in range(8): r.add(FILM[0], at(0), 1)
    say("closed_door", r.n, into="hardware_shop", key="door:1", passed=slam, walked_m=walked)
    for i in range(8): r.add((OTHER if door_moves else FILM)[0], at(0), 1)
    say("door_open_view", r.n - 8, into="hardware_shop", key="door:1", box=box, last=r.n - 1)
    for k in range(tries):
        say("push", r.n, place="start", heading=45 * k, first=r.n); ev[-1]["room"] = ("street", "hardware_shop")[k % 2]
        for i in range(8): r.add(FILM[9 * k], at(45 * k), 1)
        say("pushed", r.n, place="start", walked_m=walked)
    say("door_state", r.n, key="door:1", left="open", now="closed" if leaves else "open", visit="return")
    if drawn is not None: say("drawn", r.n, watched=True, hand_car=drawn, hand_person=0, painted_car=5, painted_person=9)
    if finished: say("finished", r.n)
    r.close(); f = d / "frames.f64"; a = np.fromfile(f).reshape(-1, 18); a[:, 16] = np.arange(len(a)) / 24; a[len(a) // 2:, 16] += pause; a.tofile(f)
    (d / "K.json").write_text(json.dumps(K)); (d / "events.jsonl").write_text("\n".join(map(json.dumps, ev))); (d / "process.json").write_text(json.dumps(dict(code=0 if finished else 1, end="test", plan="test", options=[], offline=True)))
    Judge.detector = staticmethod(lambda p, names: [dict(box_xyxy=[200 + 400 * k, 150 + 90 * k, 340 + 400 * k, 300 + 90 * k], score=.5 - .1 * k, label="shop sign" if "poster" in names else "bench") for k in range(3)] if "poster" in names or "bench" in names else [])        # the real detector is tried in eval/objects.py
    Judge.broken = staticmethod(lambda pics: [(0., np.zeros((44, 80), bool))] * len(pics))                                # likewise eval/broken.py
    Judge.depth = staticmethod(lambda p, fov: np.full(p.shape[:2], 2.4 if wall == 9. else wall)); return {k: v[0] for k, v in Judge(out).judge().items()}


# Every made-up run is cut together from stills, so C3 (popping) has to fail in all of them.
CASES = [("nothing wrong", {}, dict(P1="pass", P2="pass", P3="pass", C1="pass", K2="not tested", P4="not tested", P5="not tested", C3="fail")),
         ("nobody went inside", dict(shop=False), dict(P1="pass", P2="not tested")), ("one view of eight is another place", dict(back=1), dict(P1="fail")), ("three views of eight are another place", dict(back=3), dict(P1="fail", P2="fail")), ("door shut again behind your back", dict(leaves=(1,)), dict(P3="fail")), ("opened door still looks shut", dict(door_moves=False), dict(P3="fail")),
         ("the bathroom door is open on the return, as he left it", dict(look2="door"), dict(P1="pass")), ("the open bathroom door looks shut on the return", dict(look2="undone"), dict(P1="fail")), ("a wall changed while he was in the bathroom", dict(look2="wall"), dict(P1="fail")),
         ("only 5 things touched", dict(tries=5), dict(C1="not tested")), ("a wall 9 m away is no touch", dict(wall=8.), dict(C1="not tested")), ("one car from the hand-written shape", dict(drawn=1), dict(E1="fail")), ("only painted figures", dict(drawn=0), dict(E1="pass")),
         ("walked 1.9 m where the wall is 1 m away", dict(wall=1.), dict(C1="fail")), ("walked through a closed door", dict(slam=True), dict(C1="fail")), ("picture stops for 3 s", dict(pause=3.), dict(K2="fail")), ("game crashed", dict(finished=False), dict(K2="fail"))]
if __name__ == "__main__":
    import contextlib, io
    wrong = 0
    for name, how, want in CASES[slice(*(int(v) if v else None for v in sys.argv[1].split(":")))] if len(sys.argv) > 1 else CASES:                 # 3:6 = only these
        with tempfile.TemporaryDirectory() as t:
            with contextlib.redirect_stdout(io.StringIO()): got = run(Path(t) / "r", **how)
            off = {k: got[k] for k in want if got[k] != want[k]}; wrong += bool(off); print(("ok   " if not off else "WRONG"), name, off or "")
            assert "pass" not in {got[k] for k in ("C4", "R1", "R2", "R3", "K1", "E2", "M1")} and (got["E1"] != "pass" or how.get("drawn") == 0), "a pass without evidence"
    raise SystemExit(wrong)
