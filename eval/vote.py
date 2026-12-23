"""The vote for R1 (looks filmed) and R2 (does not drift): ten people, 10 second clips, "real footage or computer?".

  neural/.venv/bin/python -m eval.vote make <run folder> [out=<folder>]      page/ to put online, key.json to keep
  neural/.venv/bin/python -m eval.vote tally <folder> <code> <code> ...      what the voters sent back -> R1 and R2

Clips are drawn at random by this script and nobody swaps one. Game clips: street, really walking (6 m in 10 s), shown at the speed the
player saw. Real clips: eval/reference/vote (Wikimedia Commons, CC BY). Both kinds are 1280x704, 24 frames/s, 10 s, silent, and
compressed by the same command. The page does not know which is which: that is only in key.json.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; REAL = HERE / "reference/vote"; sys.path.insert(0, str(ROOT / "tests"))
N, FPS, EACH = 240, 24, 6                    # frames per clip, and game clips from the start and from the end of the run


def write(frames, path):
    h, w = frames[0].shape[:2]; p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-map_metadata", "-1", "-fflags", "+bitexact", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-maxrate", "4500k", "-bufsize", "9M", "-pix_fmt", "yuv420p", "-threads", "4", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close(); assert p.wait() == 0 and len(frames) == N, (path, len(frames))


def game_windows(r, lo, hi, n, draw):
    """Random moments between two minutes at which the player walks along a street for ten seconds."""
    t = (r.when - r.when[0]) / 60; indoors = np.zeros(r.n, bool); ev = r.events
    for a, b in zip(ev, ev[1:] + [dict(frame=r.n)]): indoors[a["frame"]:b["frame"]] = a["room"] != "street"
    at, tries = [], 0
    while len(at) < n and tries < 4000:
        tries += 1; s = draw.uniform(lo * 60 + 5, hi * 60 - 10.5); i = np.searchsorted(r.when - r.when[0], s + np.arange(N) / FPS, "right") - 1
        if i[-1] >= r.n - 1 or indoors[i].any() or np.linalg.norm(np.diff(r.c2w[i, :2, 3], axis=0), axis=1).max() > .5 or np.linalg.norm(np.diff(r.c2w[i, :2, 3], axis=0), axis=1).sum() < 6 or any(abs(s - q) < 10 for q, _ in at): continue
        at.append((s, i))
    return at


def make(run, out=None, seed=None):
    from walk_game import Run
    r, draw = Run(Path(run) / "play" if (Path(run) / "play").exists() else run), random.Random(seed); out = Path(out or ROOT / "sprint/out/vote"); page = out / "page"; page.mkdir(parents=True, exist_ok=True); minutes = r.minute(r.n - 1); clips = []
    for old in page.glob("*.mp4"): old.unlink()
    spans = [("early", 0, min(5, minutes), EACH if minutes >= 20 else 2 * EACH)] + ([("late", minutes - 5, minutes, EACH)] if minutes >= 20 else [])
    for kind, lo, hi, n in spans:
        got = game_windows(r, lo, hi, n, draw)
        while kind == "late" and len(got) < n and lo > minutes / 2: lo -= 2.5; got = game_windows(r, lo, hi, n, draw)       # the last minutes may be spent indoors
        clips += [dict(kind=kind, second=round(s, 2), frames=i) for s, i in got]
    real = sorted(REAL.glob("*.mp4")); clips += [dict(kind="real", file=f.name) for f in draw.sample(real, min(len(real), 2 * EACH))]; names = draw.sample(range(1000, 9999), len(clips)); shots = r.pictures([i for c in clips if "frames" in c for i in c["frames"]])
    for c, name in zip(clips, names):
        if c["kind"] == "real": cap = cv2.VideoCapture(str(REAL / c["file"])); f = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for _ in range(N)]
        else: f = [shots[i] for i in c.pop("frames")]
        c["id"] = f"{name}.mp4"; write(f, page / c["id"])
    clips.sort(key=lambda c: c["id"]); src = json.loads((REAL / "manifest.json").read_text())["sources"]; used = {c["file"].rsplit("_", 1)[0] for c in clips if c["kind"] == "real"}
    credits = [dict(title=src[k]["page"].split("File:")[-1].replace("_", " "), page=src[k]["page"], license=src[k]["license"]) for k in src if k in used]
    (page / "index.html").write_text(PAGE.replace("__CLIPS__", json.dumps([c["id"] for c in clips])).replace("__CREDITS__", json.dumps(credits, ensure_ascii=False))); (out / "key.json").write_text(json.dumps(dict(run=str(run), minutes=round(minutes, 1), clips=clips), indent=1))
    count = {k: sum(c["kind"] == k for c in clips) for k in ("real", "early", "late")}; print(count, page, f"{sum(f.stat().st_size for f in page.iterdir()) / 2**20:.0f} MiB"); return count


def check(bits, who): return f"{(sum((i + 1) * ord(c) for i, c in enumerate(bits + who)) * 7919) % 65521:04x}"


def read(code, n):
    """SS-<answers in hex>-<voter>-<check> -> list of True for 'real'. Raises if it was mistyped."""
    _, bits, who, c = code.strip().split("-"); assert check(bits, who) == c, f"{code}: mistyped"; b = f"{int(bits, 16):0{n}b}"; assert len(b) == n, f"{code}: belongs to another vote"; return who, np.array([x == "1" for x in b])


def tally(folder, codes):
    key = json.loads((Path(folder) / "key.json").read_text()); kind = np.array([c["kind"] for c in key["clips"]]); votes = dict(read(c, len(kind)) for c in codes); V = np.stack(list(votes.values())); game = kind != "real"; rng = np.random.default_rng(0)
    part = lambda m, V=V: 100 * float(V[:, m].mean()) if m.any() else None; spread = lambda m: [round(x) for x in np.percentile([part(m, V[rng.integers(0, len(V), len(V))]) for _ in range(2000)], (5, 95))]
    res = dict(voters=len(V), game_taken_for_real=round(part(game), 1), range_90=spread(game), real_taken_for_real=round(part(~game), 1), early=part(kind == "early"), late=part(kind == "late"), per_clip={c["id"]: dict(kind=c["kind"], real=int(v), of=len(V)) for c, v in zip(key["clips"], V.sum(0))})
    res["R1"] = "not tested" if len(V) < 10 else "pass" if part(game) >= 100 / 3 else "fail"; two = (kind == "late").any()
    if two: gap = [part(kind == "early", W) - part(kind == "late", W) for W in (V[rng.integers(0, len(V), len(V))] for _ in range(2000))]; res["early_minus_late_90"] = [round(x) for x in np.percentile(gap, (5, 95))]
    res["R2"] = "not tested" if len(V) < 10 or not two or key["minutes"] < 60 else "pass" if part(kind == "late") >= part(kind == "early") - 5 else "fail"       # five points is one or two of sixty answers
    (Path(folder) / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return res


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Real or computer?</title>
<meta name="claude:search" content="A short vote. You watch silent 10 second street clips one at a time and say whether each is real footage or made by a computer. At the end you copy a short code and send it back.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f5f2;--ink:#1c1c1a;--soft:#63625d;--line:#d6d4cd;--key:#1f4f46;--on:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--ink:#ecebe6;--soft:#a3a199;--line:#3a3935;--key:#8fcabb;--on:#10201c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:0 auto;padding:24px 16px 48px}h1{font-size:28px;line-height:1.2;margin:0 0 12px}p{margin:0 0 16px;max-width:62ch}
video{display:block;width:100%;aspect-ratio:1280/704;background:#000;border-radius:6px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:16px 0}button{font:inherit;font-weight:600;min-height:56px;padding:10px 16px;border-radius:6px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
button.main{background:var(--key);border-color:var(--key);color:var(--on)}button:disabled{opacity:.45;cursor:default}button:focus-visible{outline:3px solid var(--key);outline-offset:2px}
.top{display:flex;justify-content:space-between;color:var(--soft);margin-bottom:8px;font-variant-numeric:tabular-nums}.quiet{border:0;min-height:44px;color:var(--soft);font-weight:400;padding:8px 0;text-decoration:underline}
code{display:block;font:600 20px/1.4 ui-monospace,monospace;padding:16px;border:1px solid var(--line);border-radius:6px;overflow-wrap:anywhere;user-select:all;margin-bottom:12px}ul{padding-left:20px;color:var(--soft);font-size:14px}a{color:inherit}[hidden]{display:none!important}
</style></head><body><main>
<section id="start"><h1>Real or computer?</h1><p>You will see <span id="n"></span> silent street clips, 10 seconds each. Some were filmed. Some were made by a computer. For each one, say which you think it is. Go with your first impression.</p><p>It takes about five minutes. A big screen works best.</p><button class="main" id="go">Start</button></section>
<section id="vote" hidden><div class="top"><span id="where"></span></div><video id="v" muted playsinline autoplay loop></video>
<div class="row"><button id="real">Real footage</button><button id="fake">Made by a computer</button></div><button class="quiet" id="back">Go back one clip</button></section>
<section id="end" hidden><h1>Done, thank you</h1><p>Please send this code back to the person who asked you. Your answers are in it, and nothing else.</p><code id="code"></code><button class="main" id="copy">Copy the code</button>
<p style="margin-top:32px">The filmed clips are cut from these videos, resized and without sound:</p><ul id="credits"></ul></section>
</main><script>
const CLIPS=__CLIPS__,CREDITS=__CREDITS__,$=i=>document.getElementById(i),KEY="vote-"+CLIPS.join("").length+CLIPS[0];
let s;try{s=JSON.parse(localStorage.getItem(KEY))}catch(e){}
if(!s){const o=CLIPS.map((_,i)=>i);for(let i=o.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[o[i],o[j]]=[o[j],o[i]]}s={order:o,a:{},at:-1,who:Math.random().toString(36).slice(2,6).padEnd(4,"x").toUpperCase()}}
const keep=()=>{try{localStorage.setItem(KEY,JSON.stringify(s))}catch(e){}};
const check=t=>{let n=0;for(let i=0;i<t.length;i++)n+=(i+1)*t.charCodeAt(i);return((n*7919)%65521).toString(16).padStart(4,"0")};
let next=null,ready;
function show(){keep();const n=CLIPS.length;$("start").hidden=s.at>=0;$("vote").hidden=s.at<0||s.at>=n;$("end").hidden=s.at<n;$("n").textContent=n;
 if(s.at>=0&&s.at<n){$("where").textContent="Clip "+(s.at+1)+" of "+n;$("back").hidden=s.at===0;const v=$("v");v.src=CLIPS[s.order[s.at]];v.play().catch(()=>{});for(const b of["real","fake"])$(b).disabled=true;clearTimeout(ready);v.onplaying=()=>{ready=setTimeout(()=>{for(const b of["real","fake"])$(b).disabled=false},2500)};
  if(s.at+1<n){next=document.createElement("video");next.preload="auto";next.muted=true;next.src=CLIPS[s.order[s.at+1]]}}
 if(s.at>=n){$("v").removeAttribute("src");let b="";for(let i=0;i<n;i++)b+=s.a[i]?"1":"0";const h=BigInt("0b"+b).toString(16);$("code").textContent=["SS",h,s.who,check(h+s.who)].join("-");$("credits").replaceChildren(...CREDITS.map(c=>{const l=document.createElement("li"),a=document.createElement("a");a.href=c.page;a.textContent=c.title;l.append(a," ("+c.license+")");return l}))}}
const say=r=>{s.a[s.order[s.at]]=r;s.at++;show()};
$("go").onclick=()=>{s.at=0;show()};$("real").onclick=()=>say(true);$("fake").onclick=()=>say(false);$("back").onclick=()=>{s.at--;show()};
$("copy").onclick=()=>navigator.clipboard.writeText($("code").textContent).then(()=>$("copy").textContent="Copied",()=>{$("copy").textContent="Select the code above and copy it"});
show();
</script></body></html>
"""

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["make"]: make(a[1], *(x[4:] for x in a[2:] if x.startswith("out=")))
    elif a[:1] == ["tally"]: tally(a[1], a[2:])
    else: raise SystemExit(__doc__)
