"""The page's code and this file's reader must agree, and the verdict must be able to fail. Processor only."""
import json, re, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import contextlib, io
import numpy as np
from eval.vote import PAGE, check, read, tally


def code(bits, who): h = f"{int(''.join('01'[int(b)] for b in bits), 2):x}"; return f"SS-{h}-{who}-{check(h, who)}"


if __name__ == "__main__":
    js = re.search(r"const check=.*?;\n", PAGE)[0]; got = subprocess.run(["node", "-e", js + "console.log(check('a3f9c1'+'K4QZ'))"], capture_output=True, text=True).stdout.strip(); assert got == check("a3f9c1", "K4QZ"), got
    kinds = ["early"] * 6 + ["late"] * 6 + ["real"] * 12
    def vote(p_early, p_late, voters=10, minutes=61):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            (Path(t) / "key.json").write_text(json.dumps(dict(minutes=minutes, clips=[dict(id=f"{i}.mp4", kind=k) for i, k in enumerate(kinds)]))); p = np.array([dict(early=p_early, late=p_late, real=.8)[k] for k in kinds]); r = tally(t, [code(rng.random(24) < p, f"V{i:03d}") for i in range(voters)]); return r["R1"], r["R2"]
    assert vote(.6, .6) == ("pass", "pass"); assert vote(.1, .1)[0] == "fail"; assert vote(.8, .2)[1] == "fail"; assert vote(.6, .6, voters=9) == ("not tested",) * 2; assert vote(.6, .6, minutes=20)[1] == "not tested"
    c = code([1] + [0] * 23, "ABCD"); assert read(c, 24)[1].tolist() == [True] + [False] * 23
    try: read(c.replace("ABCD", "ABCE"), 24); raise SystemExit("a mistyped code was accepted")
    except AssertionError: pass
    print("ok: the page and the reader agree; R1 and R2 fail when they should")
