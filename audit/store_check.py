"""Which stored frames should never have been stored? Three signals per frame, each using only what was known before it.
near: share of the view filled by something solid within 1.5 m of the eye. empty: share standing in space that the start station
or an earlier frame saw straight through. off: LPIPS against the station where it is sharp.
python audit/store_check.py <hint memory> <film folder>=<bad frames, e.g. 6-7,9> ..."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import lpips, numpy as np, torch
from live.gpu import gpu_lock
from neural.memory import Memory, pixel_rays
from audit.used import Film


def signals(H, film, every, i, net=None):
    f = every[i]; h, w = f.depth.shape; c = f.c2w; rays = pixel_rays(f.K, h, w); z = f.depth
    pts = c[:3, 3] + (rays * torch.where(torch.isfinite(z), z, 1e4)[..., None]) @ c[:3, :3].T
    solid = torch.isfinite(z) & (z < 60) & (pts[..., 2] > 0.3)
    near = float((solid & (z * rays.norm(dim=-1) < 1.5)).float().mean())
    past = every[:i]; d = np.array([float((g.c2w[:3, 3] - c[:3, 3]).norm()) for g in past]); out = []
    old = [past[j] for j in np.argsort(d) if d[j] > 1.0][:8]                          # not the frames it was just copied from
    for frames in (H.frames, old):
        film.frames = frames
        out.append(film.seen_empty(pts, slack=0.25) & solid if frames else torch.zeros_like(solid))
    r = H.render(c, f.K, h, w); ok = r["known"] & (r["depth"] < 60) & (r["sharp"] > 0.45); off = float("nan")
    if net is not None and float(ok.float().mean()) > 0.05:
        x = f.rgb.float() / 255; pr = lambda v: v.permute(2, 0, 1)[None] * 2 - 1
        off = float(net(pr(x), pr(torch.where(ok[..., None], r["rgb"].clamp(0, 1), x)))[0, 0][ok].mean())
    return near, float(out[0].float().mean()), float(out[1].float().mean()), off


if __name__ == "__main__":
    span = lambda s: {k for p in s.split(",") if p for k in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)}
    with gpu_lock(), torch.no_grad():
        H = Memory.load(sys.argv[1]); net = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda(); rows = []
        for a in sys.argv[2:]:
            d, bad = a.split("="); F = Film.load(d); every = F.frames; bad = span(bad); print(d)
            for i in range(len(every)):
                s = signals(H, F, every, i, net); rows.append((i in bad, *s)); print(f"  {i:3d} {'BAD' if i in bad else '   '} near {s[0]:.2f}  empty(station) {s[1]:.2f}  empty(film) {s[2]:.2f}  off {s[3]:.2f}")
        v = np.array(rows, float); b = v[:, 0] > 0
        for k, name in enumerate(("near", "empty station", "empty film", "off"), 1):
            ok = np.isfinite(v[:, k]); p, q = v[b & ok, k], v[~b & ok, k]
            print(f"{name}: a bad frame scores higher than a good one {((p[:, None] > q[None]).mean() + 0.5 * (p[:, None] == q[None]).mean()) * 100:.0f}% of the time; bad median {np.median(p):.2f}, good median {np.median(q):.2f}, good 95th {np.quantile(q, .95):.2f}; bad above that {(p > np.quantile(q, .95)).sum()} of {len(p)}")
