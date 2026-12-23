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


def run(out, back=0, wall=9., leaves=(), door_moves=True, pause=0., finished=True, walked=1.9, slam=False, shop=True):
    """First visit: 8 views. Second visit: the same views, `back` of them showing another place."""
    d = Path(out) / "play"; d.mkdir(parents=True); r, ev = Recorder(d), []; at = lambda h: look_pose((0, -20, 1.65), 90 + h); say = lambda what, frame, **m: ev.append(dict(what=what, frame=frame, pos=[0, -20, 0], room="street", **m))
    say("leg", 0, leg="start")
    for visit in ("first", "return"):
        for k in range(8):
            for i in range(8): r.add((OTHER if visit == "return" and k < back else FILM)[13 * k + i // 8], at(45 * k), 1)
            say("view", r.n - 8, place="start", visit=visit, heading=45 * k, last=r.n - 1)
        for k in range(8 if shop else 0):
            for i in range(8): r.add(FILM[13 * k + 5], at(45 * k), 1)
            ev.append(dict(what="view", frame=r.n - 8, pos=[0, -20, 0], room="hardware_shop", place="hardware_shop", visit=visit, heading=45 * k, last=r.n - 1))
    n = np.array([0., -1, 0]); box = [[-.5, -17.2, 0], [.5, -16.8, 2]]
    for i in range(8): r.add(FILM[0], at(0), 1)
    say("door_seen", r.n - 8, into="hardware_shop", state="closed", key="door:1", box=box, last=r.n - 1)
    say("push", r.n, place="closed hardware_shop door", heading=90, first=r.n)
    for i in range(8): r.add(FILM[0], at(0), 1)
    say("closed_door", r.n, into="hardware_shop", key="door:1", passed=slam, walked_m=walked)
    for i in range(8): r.add((OTHER if door_moves else FILM)[0], at(0), 1)
    say("door_open_view", r.n - 8, into="hardware_shop", key="door:1", box=box, last=r.n - 1)
    for k in range(7):
        say("push", r.n, place="start", heading=45 * k, first=r.n)
        for i in range(8): r.add(FILM[9 * k], at(45 * k), 1)
        say("pushed", r.n, place="start", walked_m=walked)
    say("door_state", r.n, key="door:1", left="open", now="closed" if leaves else "open", visit="return")
    if finished: say("finished", r.n)
    r.close(); f = d / "frames.f64"; a = np.fromfile(f).reshape(-1, 18); a[:, 16] = np.arange(len(a)) / 24; a[len(a) // 2:, 16] += pause; a.tofile(f)
    (d / "K.json").write_text(json.dumps(K)); (d / "events.jsonl").write_text("\n".join(map(json.dumps, ev))); (d / "process.json").write_text(json.dumps(dict(code=0 if finished else 1, end="test", plan="test", options=[], offline=True)))
    Judge.detector = staticmethod(lambda p, names: [dict(box_xyxy=[200 + 400 * k, 150 + 90 * k, 340 + 400 * k, 300 + 90 * k], score=.5 - .1 * k, label="shop sign" if "poster" in names else "bench") for k in range(3)] if "poster" in names or "bench" in names else [])        # the real detector is tried in eval/objects.py
    Judge.broken = staticmethod(lambda pics: [(0., np.zeros((44, 80), bool))] * len(pics))                                # likewise eval/broken.py
    Judge.depth = staticmethod(lambda p, fov: np.full(p.shape[:2], 2.4 if wall == 9. else wall)); return {k: v[0] for k, v in Judge(out).judge().items()}


# Every made-up run is cut together from stills, so C3 (popping) has to fail in all of them.
CASES = [("nothing wrong", {}, dict(P1="pass", P2="pass", P3="pass", C1="pass", K2="not tested", P4="not tested", P5="not tested", C3="fail")),
         ("nobody went inside", dict(shop=False), dict(P1="pass", P2="not tested")), ("one view of eight is another place", dict(back=1), dict(P1="fail")), ("three views of eight are another place", dict(back=3), dict(P1="fail", P2="fail")), ("door shut again behind your back", dict(leaves=(1,)), dict(P3="fail")), ("opened door still looks shut", dict(door_moves=False), dict(P3="fail")),
         ("walked 1.9 m where the wall is 1 m away", dict(wall=1.), dict(C1="fail")), ("walked through a closed door", dict(slam=True), dict(C1="fail")), ("picture stops for 3 s", dict(pause=3.), dict(K2="fail")), ("game crashed", dict(finished=False), dict(K2="fail"))]
if __name__ == "__main__":
    import contextlib, io
    wrong = 0
    for name, how, want in CASES:
        with tempfile.TemporaryDirectory() as t:
            with contextlib.redirect_stdout(io.StringIO()): got = run(Path(t) / "r", **how)
            off = {k: got[k] for k in want if got[k] != want[k]}; wrong += bool(off); print(("ok   " if not off else "WRONG"), name, off or "")
            assert "pass" not in {got[k] for k in ("C4", "R1", "R2", "R3", "K1", "E1", "E2", "M1")}, "a pass without evidence"
    raise SystemExit(wrong)
