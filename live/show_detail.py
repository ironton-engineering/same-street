"""`detail=1` (live/detail.py) on a recorded run, on the processor: the painted pictures at the run's own poses, and the shown frames with their detail.

python live/show_detail.py paint <street folder> <run folder> <cache folder> <frame or a-b> ...      draws and keeps the painted pictures
python live/show_detail.py sheet <run folder> <cache folder> <out.jpg> <frame:x:y:title> ...           shown | with detail | the painting, crops of 520 x 330
python live/show_detail.py pick <run folder> <out folder> <seed> <how many>                           ten second windows as the vote draws them (eval/vote.py), at random; nobody picks one
python live/show_detail.py clips <run folder> <cache folder> <out folder> [name of the version: after]  those windows as before/<name>.mp4 and after/<name>.mp4, compressed like the voting clips
python live/show_detail.py film <run folder> <cache folder> <out.mp4> <a-b>                           shown on the left, with detail on the right

The recorded frames went through the lens already; in the game the detail is added before it. Where people stood is not recorded, so here only the comparison of the
two pictures keeps the detail off them; in the game their outline does it too."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
if len(sys.argv) > 1 and sys.argv[1] == "paint": os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import cpu_card  # noqa: F401  before the memory is loaded
import cv2
import numpy as np
import torch

from live.detail import Detail
from live.weather import Air
from neural.film import Door, Painted, Recall
from world.emergent import EmergentWorld

CW, CH, HANDS = 520, 330, 8


def span(a):
    x = [int(v) for v in a.split("-")]
    return range(x[0], x[-1] + 1)


def run_of(run):
    log = np.fromfile(run / "frames.f64").reshape(-1, 18)
    return log[:, :16].reshape(-1, 4, 4), np.array(json.loads((run / "K.json").read_text()))


def shown(run, want):
    film, out, i = cv2.VideoCapture(str(run / "video.mp4")), {}, 0
    while i <= max(want):
        if i in want: out[i] = film.read()[1][..., ::-1].copy()
        else: film.grab()
        i += 1
    return out


def load(street, near):
    """Only the places in reach: loading all takes minutes."""
    with tempfile.TemporaryDirectory(dir=ROOT / "live/out") as d:
        for p in sorted((street / "mem").glob("kf_*.npz")):
            with np.load(p) as z:
                if json.loads(str(z["meta"]))["spot"] in near: (Path(d) / p.name).symlink_to(p.resolve())
        for n in ("sky.npz", "edits.json"):
            if (street / "mem" / n).exists(): (Path(d) / n).symlink_to((street / "mem" / n).resolve())
        Painted.__init__.__defaults__ = ("cpu", 9999)
        return Painted.load(Path(d), device="cpu")


@torch.no_grad()
def paint(street, run, cache, want):
    torch.set_num_threads(1); cv2.setNumThreads(1); poses, K = run_of(run); cache.mkdir(parents=True, exist_ok=True)
    want = [n for n in want if not (cache / f"{n}.npz").exists()]
    spots, doors = json.loads((street / "spots.json").read_text()), json.loads((street / "doors.json").read_text()); rooms = {d["target_zone"] for d in doors}
    spec = (street / "spec.txt").read_text().strip() if (street / "spec.txt").exists() else "coral_mile"
    events = [json.loads(l) for l in (run / "events.jsonl").read_text().splitlines()]; names = {q["name"]: q["zone"] for q in spots if q["zone"] in rooms}
    where = lambda n: next((names.get(e["room"]) for e in reversed(events) if e["frame"] <= n and "room" in e), None)
    far = lambda n: sorted((q for q in spots if (q["zone"] in rooms) == (where(n) is not None)), key=lambda q: np.hypot(*(np.array(q["pos"][:2]) - poses[n][:2, 3])))
    t = time.time(); hint = load(street, {q["spot"] for n in want for q in far(n)[:2]}); print(f"{len(hint.frames)} pictures loaded in {time.time() - t:.0f} s", flush=True)
    w = EmergentWorld.from_spec(ROOT / "specs" / spec, device="cpu", memory=None); w.add_doors(doors); rec = Recall(hint, None, K); rec.faint = True

    def one(n):
        t, p = time.time(), poses[n]; w.player.pos[:] = p[:3, 3] - [0, 0, 1.65]; w.player.room_id = where(n)
        for a in w.affordances.items.values():
            use = [e["state"] for e in events if e["what"] == "door_used" and e["key"] == a.state_key and e["frame"] <= n]; a.state = use[-1] if use else "closed"
        rec.doors = [Door(d, hint._t) for d in w.doorways()]; z, sky, ds = rec.side(p, w.own_zone_ids(), w.player.room_id is None)
        b = rec.painted(p, 704, 1280, dict(w.state), sky, z, ds, limit=8)
        np.savez(cache / f"{n}.npz", rgb=b["rgb"].numpy().astype(np.float16), depth=b["depth"].numpy().astype(np.float32), known=b["known"].numpy(), sharp=b["sharp"].numpy().astype(np.float16), **({"src": b["src"].numpy()} if "src" in b else {}))
        print(f"frame {n}: {far(n)[0]['spot']} at {np.hypot(*(np.array(far(n)[0]['pos'][:2]) - p[:2, 3])):.2f} m, {time.time() - t:.0f} s", flush=True)
    kids = []
    for k in range(HANDS):
        if (pid := os.fork()) == 0:
            try:
                for n in want[k::HANDS]: one(n)
            finally:
                sys.stdout.flush(); os._exit(0)
        kids.append(pid)
    for pid in kids: os.waitpid(pid, 0)


def painted(cache, n):
    with np.load(cache / f"{n}.npz") as z: b = {k: torch.from_numpy(z[k]) for k in z.files}
    return {**b, "rgb": b["rgb"].float(), "sharp": b["sharp"].float()}


def maker(K):
    rec = type("R", (), dict(K=torch.as_tensor(K, dtype=torch.float32), doors=[]))()
    return Detail(rec, Air(type("S", (), dict(height=None))(), blows=0, clouds=0, leaves=1.0))


def label(a, text):
    a = np.ascontiguousarray(a).copy(); cv2.rectangle(a, (0, 0), (12 + 11 * len(text), 26), (0, 0, 0), -1)
    return cv2.putText(a, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 1, cv2.LINE_AA)


@torch.no_grad()
def sheet(run, cache, out, want):
    torch.set_num_threads(8); cv2.setNumThreads(8); poses, K = run_of(run); want = [a.split(":", 3) for a in want]; f, rows = shown(run, {int(a[0]) for a in want}), []
    for n, x, y, title in want:
        n, x, y = int(n), int(x), int(y); d, b = maker(K), painted(cache, n); t = time.time(); r = d.one(torch.from_numpy(f[n]), b, poses[n]).numpy()
        print(f"frame {n}: share {d.share[-1]:.2f}, gain {d.gain or 0:.2f}, {time.time() - t:.1f} s", flush=True); np.save(cache / f"with_{n}.npy", r); cv2.imwrite(str(cache / f"w_{n}.png"), (d.was[0][0, 0].numpy() * 255).astype(np.uint8) if d.was else np.zeros((8, 8)))
        c = lambda a: a[y:y + CH, x:x + CW]; p = (b["rgb"].clamp(0, 1) * 255).byte().numpy()
        rows.append(np.hstack([label(c(f[n]), f"{title}: shown"), label(c(r), "with detail"), label(c(p), "painting")]))
    cv2.imwrite(str(out), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])


@torch.no_grad()
def film(run, cache, out, want):
    torch.set_num_threads(8); cv2.setNumThreads(8); poses, K = run_of(run); f, d = shown(run, set(want)), maker(K); e = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1600x704", "-r", "24", "-i", "-", "-threads", "4", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    all_ = []
    for n in want:
        r = d.one(torch.from_numpy(f[n]), painted(cache, n), poses[n]).numpy(); all_.append(r)
        e.stdin.write(np.hstack([label(a[:, 240:1040], s) for a, s in ((f[n], "shown"), (r, "with detail"))]).tobytes())
    e.stdin.close(); e.wait(); np.save(cache / f"film_{want[0]}.npy", np.stack(all_)); print("shares", " ".join(f"{s:.2f}" for s in d.share))


def pick(run, out, seed, many):
    import random
    sys.path.insert(0, str(ROOT / "eval"))
    from vote import game_windows
    from walk_game import Run
    r = Run(run); got = game_windows(r, 0, r.minute(r.n - 1), many, random.Random(seed)); out.mkdir(parents=True, exist_ok=True)
    clips = [dict(name=f"clip{k + 1}", second=round(s, 1), frames=[int(v) for v in i]) for k, (s, i) in enumerate(got)]
    (out / "windows.json").write_text(json.dumps(dict(run=str(run), seed=seed, clips=clips)))
    for c in clips: print(c["name"], "second", c["second"], "frames", c["frames"][0], "to", c["frames"][-1], "-", len(set(c["frames"])), "different ones")


@torch.no_grad()
def clips(run, cache, out, version="after", only=None):
    sys.path.insert(0, str(ROOT / "eval"))
    from vote import write
    k = len(os.sched_getaffinity(0)); torch.set_num_threads(k); cv2.setNumThreads(k); poses, K = run_of(run)
    for c in json.loads((out / "windows.json").read_text())["clips"]:
        want = sorted(set(c["frames"]))
        if only and c["name"] != only: continue
        if not all((cache / f"{n}.npz").exists() for n in want): print(c["name"], "isn't painted yet"); continue
        f, d, r = shown(run, set(want)), maker(K), {}
        for n in want: r[n] = d.one(torch.from_numpy(f[n]), painted(cache, n), poses[n]).numpy(); len(r) % 20 or print(time.strftime("%T"), c["name"], len(r), "of", len(want), flush=True)
        for side, x in ((("before", f),) if version == "after" else ()) + ((version, r),): (out / side).mkdir(exist_ok=True); write([x[n] for n in c["frames"]], out / side / f"{c['name']}.mp4")
        print(c["name"], f"detail covers {100 * np.mean(d.share):.0f}% of the picture on average, {100 * min(d.share):.0f} to {100 * max(d.share):.0f}%", flush=True)
        old = []
        if version != "after" and (out / "after" / f"{c['name']}.mp4").exists():
            film = cv2.VideoCapture(str(out / "after" / f"{c['name']}.mp4")); old = [{n: film.read()[1][..., ::-1] for n in c["frames"]}]
        cv2.imwrite(str(cache / f"{c['name']}_{version}.jpg"), np.vstack([np.hstack([cv2.resize(x[c["frames"][k]], (800, 440), interpolation=cv2.INTER_AREA) for x in (f, r, *old)]) for k in (20, 100, 180, 235)])[..., ::-1])


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "pick": pick(Path(a[0]), Path(a[1]), int(a[2]), int(a[3]))
    if sys.argv[1] == "clips": clips(Path(a[0]), Path(a[1]), Path(a[2]), *a[3:5])
    if sys.argv[1] == "paint": paint(Path(a[0]), Path(a[1]), Path(a[2]), [n for s in a[3:] for n in span(s)])
    if sys.argv[1] == "sheet": sheet(Path(a[0]), Path(a[1]), Path(a[2]), a[3:])
    if sys.argv[1] == "film": film(Path(a[0]), Path(a[1]), Path(a[2]), list(span(a[3])))
