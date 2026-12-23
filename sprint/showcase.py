"""The clips in README.md, cut from the recordings of the test runs. They play at the speed the game ran at: frames are placed by the time they were shown.
neural/.venv/bin/python sprint/showcase.py [name ...]        writes media/*.webp; without names also media/same_street.mp4"""
import subprocess, sys
from pathlib import Path
import numpy as np
A, B, N = Path("sprint/out/run2/walk/play"), Path("sprint/out/run1/second/play"), Path("live/out/jobs/detail/walk"); OUT = Path("media"); OUT.mkdir(exist_ok=True); FPS, W, H = 12, 1280, 704
CLIPS = [("new_picture_walk", N, 59.0, 72.5), ("new_picture_turn", N, 27.5, 42.0), ("coral_mile_shop", A, 43.5, 53.4), ("calder_bend", B, 18.5, 31.0), ("coral_mile_turn", A, 12.5, 25.5), ("harbour", A, 446.0, 459.0), ("viaduct_lane", A, 733.0, 749.0), ("hardware_shop", A, 253.0, 261.5)]
WANT = sys.argv[1:]; CLIPS = [c for c in CLIPS if not WANT or c[0] in WANT]; FILM = "/dev/null" if WANT else f"{OUT}/same_street.mp4"
reel = subprocess.Popen(f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -r 24 -c:v libx264 -crf 27 -preset medium -pix_fmt yuv420p -threads 6 -f mp4 {FILM}".split(), stdin=subprocess.PIPE)
for name, run, t0, t1 in CLIPS:
    t = np.fromfile(run / "frames.f64").reshape(-1, 18)[:, 16]; t = t - t[0]; want = np.searchsorted(t, np.arange(t0, t1, 1 / FPS), side="right") - 1; first = int(want[0])
    p = subprocess.Popen(f"ffmpeg -v error -threads 4 -ss {first / 24 - .001 if first else 0} -i {run}/video.mp4 -f rawvideo -pix_fmt rgb24 -frames:v {int(want[-1]) - first + 1} -".split(), stdout=subprocess.PIPE)
    film = [p.stdout.read(W * H * 3) for _ in range(int(want[-1]) - first + 1)]; p.wait()
    e = subprocess.Popen(f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -vf scale=880:484:flags=lanczos -c:v libwebp_anim -quality 58 -compression_level 4 -loop 0 -threads 4 {OUT}/{name}.webp".split(), stdin=subprocess.PIPE)
    for k in want: e.stdin.write(film[int(k) - first]); reel.stdin.write(film[int(k) - first])
    e.stdin.close(); e.wait(); print(name, len(set(want.tolist())), "different frames in", round(t1 - t0, 1), "s,", round((OUT / f"{name}.webp").stat().st_size / 1e6, 1), "MB", flush=True)
reel.stdin.close(); reel.wait(); WANT or print("reel", round((OUT / "same_street.mp4").stat().st_size / 1e6, 1), "MB")
