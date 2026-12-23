"""Preview on a recorded run: the painted guide shown directly, next to what the video model and the small codec made of it. Processor only.
neural/.venv/bin/python sim/direct.py <run/play folder> <cache of painted pictures> <folder with windows.json>
No people and cars in the painted half: the recording does not say where they stood. The game knows (their outlines)."""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import cv2, numpy as np, torch
from neural.memory import fill_holes
run, cache, out = map(Path, sys.argv[1:4]); torch.set_num_threads(12); lum = lambda a: a.mean()


def shown(want):
    film, got, i = cv2.VideoCapture(str(run / "video.mp4")), {}, 0
    while i <= max(want):
        if i in want: got[i] = film.read()[1][..., ::-1].copy()
        else: film.grab()
        i += 1
    return got


for c in json.loads((out / "windows.json").read_text())["clips"]:
    want = sorted(set(c["frames"])); f, r = shown(set(want)), {}
    for n in want:
        with np.load(cache / f"{n}.npz") as z: rgb, known, depth = (torch.from_numpy(z[k]) for k in ("rgb", "known", "depth"))
        r[n] = (fill_holes(rgb.float().clamp(0, 1), known, depth).clamp(0, 1) * 255 + .5).byte().numpy()
    for name, d in (("shown", f), ("direct", r)):       # how much the picture trembles: change between neighbouring frames in the finest detail
        g = [cv2.cvtColor(d[n], cv2.COLOR_RGB2GRAY).astype(np.float32) for n in want]; print(c["name"], name, "finest detail", round(float(np.mean([np.abs(a - cv2.GaussianBlur(a, (0, 0), 1.5)).mean() for a in g])), 2))
    e = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x1408", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{c['name']}_direct.mp4")], stdin=subprocess.PIPE)
    for n in c["frames"]:
        a = [np.ascontiguousarray(q[n]).copy() for q in (f, r)]
        for q, t in zip(a, ("now", "painting shown directly")): cv2.rectangle(q, (0, 0), (30 + 19 * len(t), 48), (0, 0, 0), -1); cv2.putText(q, t, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        e.stdin.write(np.vstack(a).tobytes())
    e.stdin.close(); e.wait(); k = [c["frames"][i] for i in (20, 100, 180, 235)]
    cv2.imwrite(str(out / f"{c['name']}_direct.jpg"), np.hstack([np.vstack([cv2.resize(q[n], (960, 528), interpolation=cv2.INTER_AREA) for n in k]) for q in (f, r)])[..., ::-1]); print(c["name"], "done", flush=True)
