"""Does the night's run go on when something breaks? A stand-in game that dies, hangs, or sees the card fail. No card, no pictures, under a minute.

  neural/.venv/bin/python tests/test_long_run.py
"""
import json, os, sys, tempfile
from pathlib import Path
os.environ["EVAL_DEVICE"] = "cpu"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_run, walk_game

GAME = """
import json, os, sys, time
from pathlib import Path
out, how = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[3:]); part = f"{out.parent.name}/{out.name}"; do = how.get(part, "fine"); out.mkdir(parents=True, exist_ok=True)
print("[gpu lock after 0s]", flush=True); ev = (out / "events.jsonl").open("w"); say = lambda what: (ev.write(json.dumps(dict(what=what, frame=0)) + "\\n"), ev.flush())
if do == "early": raise SystemExit("no weights")
(out / "frames.f64").write_bytes(bytes(144 * 100)); (out / "places.json").write_text("{}"); say("leg")
if do == "dies": raise RuntimeError("out of memory")
if do == "hangs": time.sleep(300)
if do == "slow":
    while not (out / "stop").exists(): (out / "frames.f64").touch(); time.sleep(.2)
    say("stopped")
else: say("finished")
save = Path(how["save"]); save.mkdir(exist_ok=True); (save / "emergent_state.json").write_text("{}")
"""


def night(errors=0, ready=True, **how):
    """-> {part: verdict}, {requirement: verdict}"""
    with tempfile.TemporaryDirectory(dir=walk_game.ROOT / "sprint/out") as t:       # /tmp is memory here, and small
        t = Path(t); (t / "s/mem").mkdir(parents=True); (t / "s/mem/kf_0.npz").touch(); (t / "out").mkdir(); (t / "out/commit.txt").write_text("test"); (t / "game.py").write_text(GAME); seen = [0]
        def xids(): seen[0] += 1; return int(errors and seen[0] > errors)
        long_run.xids = walk_game.xids = xids; n = long_run.Night(t / "out", t / "s", t, [f"game={t / 'game.py'}", f"second={t / 's'}", *(f"{k}={v}" for k, v in how.items())]); n.tool = lambda *a: False
        if not ready: n.card = lambda: "sprint/GPU_READY is gone"
        n.run(); r = json.loads((t / "out/report.json").read_text()); assert (t / "out/status.txt").read_text().count("\n") >= 5; return {a: b for a, b, _ in r["parts"]}, {k: v["verdict"] for k, v in r["verdicts"].items()}


CASES = [("all fine", {}, {"walk": "finished", "walk, reload": "finished", "second": "finished"}, dict(K2="not tested", E2="not tested")),
         ("walk dies, the second try works", {"walk/play": "dies"}, {"walk": "FAILED", "walk, reload": "not run", "again": "finished", "again, reload": "finished", "second": "finished"}, dict(K2="fail")),
         ("walk never shows a picture", {"walk/play": "early"}, {"walk": "FAILED", "again": "finished"}, dict(K2="fail")), ("walk hangs", {"walk/play": "hangs"}, {"walk": "FAILED", "again": "finished"}, dict(K2="fail")),
         ("the save cannot be loaded", {"walk/reload": "dies"}, {"walk": "finished", "walk, reload": "FAILED", "second": "finished"}, dict(P5="fail")), ("second district dies", {"second/play": "dies"}, {"walk": "finished", "second": "FAILED"}, dict(E2="fail")),
         ("the card fails while walking", {"walk/play": "hangs", "errors": 4}, {"walk": "FAILED", "again": "not run", "second": "not run"}, dict(K2="fail", E2="not tested")), ("the card is not cleared for use", {"ready": False}, {"walk": "not run", "second": "not run"}, dict(K2="not tested"))]
if __name__ == "__main__":
    wrong = 0
    for name, how, parts, want in CASES:
        got, v = night(**how); off = {k: got.get(k) for k in parts if got.get(k) != parts[k]} | {k: v[k] for k in want if v[k] != want[k]}; wrong += bool(off); print("ok   " if not off else "WRONG", name, off or "", "\n")
    raise SystemExit(wrong)
