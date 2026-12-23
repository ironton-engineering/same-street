"""Does a street folder's stored distance cut buildings off and call them sky?   python3 sim/skycut.py <street folder>   (processor only)
Per place: the highest elevation (degrees) at which anything solid is stored, and the share of 'sky' that does not look like sky (not blue, not white)."""
import glob, json, sys
import numpy as np
D = sys.argv[1]; S = {d["spot"]: d for d in json.load(open(D + "/spots.json"))}; K = {}
for p in sorted(glob.glob(D + "/mem/kf_*.npz")):
    z = np.load(p, allow_pickle=True); c = z["c2w"]
    if abs(c[2, 2]) > .1: continue
    n = min(S, key=lambda k: np.linalg.norm(np.array(S[k]["pos"]) - c[:3, 3])); d, r, k, own = z["depth"], z["rgb"].astype(float) / 255, z["K"], z["own"]
    u, v = np.meshgrid(np.arange(1280) - k[0, 2], np.arange(704) - k[1, 2]); el = np.degrees(np.arctan2(-v, np.hypot(u, k[0, 0])))
    sky, m = np.isinf(d), own & (el > 2)
    looks = (r[..., 2] > r[..., 0] + .06) & (r[..., 2] >= r[..., 1] - .02) | (r.min(-1) > .72)
    a = K.setdefault(n, [[], 0, 0]); a[0].append(np.percentile(el[m & ~sky], 99) if (m & ~sky).sum() > 500 else 0); a[1] += (m & sky & ~looks).sum(); a[2] += m.sum()
print(D); bad = 0
for n in sorted(K):
    a = K[n]; share = 100 * a[1] / max(a[2], 1); bad += share > 5
    print(f"{n:3d} {S[n]['name']:16s} at {np.round(S[n]['pos'][:2]).tolist()}  solid up to {max(a[0]):4.0f} deg   wrongly sky {share:5.1f}% {'  <-- cut off' if share > 5 else ''}")
print("places cut off:", bad, "of", len(K))
