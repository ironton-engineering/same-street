"""The live trial of direct=1 next to the same views in test run 2, matched by where the player stood and looked. Plays at the speed of the trial.
neural/.venv/bin/python sprint/side_by_side.py <out.mp4> <from s> <to s> [webp]"""
import subprocess, sys
import cv2, numpy as np
A, B, FPS = "sprint/out/run2/walk/play", "live/out/jobs/detail/walk", 12; out, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
def load(r): a = np.fromfile(r + "/frames.f64").reshape(-1, 18); m = a[:, :16].reshape(-1, 4, 4); return a[:, 16] - a[0, 16], m[:, :3, 3], m[:, :3, 2]
(ta, pa, fa), (tb, pb, fb) = load(A), load(B); n = min(len(ta), 1100); kb = np.searchsorted(tb, np.arange(t0, t1, 1 / FPS), side="right") - 1; ka, last = [], 0
for k in kb:
    lo = max(0, last - 3); d = np.linalg.norm(pa[lo:n] - pb[k], axis=1) + 2.5 * np.linalg.norm(fa[lo:n] - fb[k], axis=1); d = d + .002 * np.arange(n - lo); last = lo + int(np.argmin(d)); ka.append(last)
def frames(r, want):
    v = cv2.VideoCapture(r + "/video.mp4"); lo = min(want); v.set(cv2.CAP_PROP_POS_FRAMES, lo); got = {}
    for i in range(lo, max(want) + 1):
        ok, f = v.read()
        if ok and i in want: got[i] = f
    return got
X, Y = frames(A, set(ka)), frames(B, set(kb.tolist())); size = "1280x1408"
e = subprocess.Popen(f"ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s {size} -r {FPS} -i - -r 24 -c:v libx264 -crf 20 -preset fast -pix_fmt yuv420p -movflags +faststart {out}".split(), stdin=subprocess.PIPE)
def tag(f, t): f = f.copy(); cv2.rectangle(f, (0, 0), (30 + 19 * len(t), 48), (0, 0, 0), -1); cv2.putText(f, t, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA); return f
for a, b in zip(ka, kb): e.stdin.write(np.vstack([tag(X[a], "test run 2"), tag(Y[int(b)], "new")]).tobytes())
e.stdin.close(); e.wait(); sharp = lambda F, K: np.mean([np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)).mean() for g in (cv2.cvtColor(F[k], cv2.COLOR_BGR2GRAY).astype(np.float32) for k in list(dict.fromkeys(K))[::6])])
print(out, "finest detail: test run 2", round(float(sharp(X, ka)), 1), "new", round(float(sharp(Y, [int(k) for k in kb])), 1), "| frames matched", len(set(ka)), len(set(kb.tolist())))
m = [len(kb) * i // 5 for i in range(1, 5)]; cv2.imwrite(out.replace(".mp4", ".jpg"), np.hstack([np.vstack([cv2.resize(X[ka[i]], (800, 440), interpolation=cv2.INTER_AREA), cv2.resize(Y[int(kb[i])], (800, 440), interpolation=cv2.INTER_AREA)]) for i in m[:3]]))
