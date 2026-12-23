"""Which painted place puts something solid in the street?   python3 sim/blockers.py <street folder> x0,x1,y0,y1 [...]   (processor only)
Counts, per place, stored points between 0.4 and 1.9 m above the ground inside each box."""
import glob, json, sys
import numpy as np
D = sys.argv[1]; S = json.load(open(D + "/spots.json")); B = [tuple(map(float, a.split(","))) for a in sys.argv[2:]]
N = {s["spot"]: np.zeros(len(B), int) for s in S}; R = {}
for p in sorted(glob.glob(D + "/mem/kf_*.npz")):
    z = np.load(p, allow_pickle=True); c, k = z["c2w"], z["K"]; n = min(S, key=lambda s: np.linalg.norm(np.array(s["pos"]) - c[:3, 3]))["spot"]
    d = z["depth"][::4, ::4]; v, u = np.mgrid[0:704:4, 0:1280:4]; ok = np.isfinite(d) & z["own"][::4, ::4]
    q = np.stack([(u - k[0, 2]) / k[0, 0] * d, (v - k[1, 2]) / k[1, 1] * d, d], -1)[ok] @ c[:3, :3].T + c[:3, 3]
    q = q[(q[:, 2] > .4) & (q[:, 2] < 1.9)]
    for i, (a, b, e, f) in enumerate(B):
        m = (q[:, 0] > a) & (q[:, 0] < b) & (q[:, 1] > e) & (q[:, 1] < f); N[n][i] += m.sum()
        if m.sum() > 200: R.setdefault((n, i), []).append((int(m.sum()), p[-9:-4], round(float(np.degrees(np.arctan2(c[1, 2], c[0, 2]))))))
for s in S:
    if N[s["spot"]].any(): print(s["spot"], s["name"], np.round(s["pos"][:2]).tolist(), N[s["spot"]].tolist(), {i: sorted(R.get((s["spot"], i), []), reverse=True)[:2] for i in range(len(B)) if (s["spot"], i) in R})
