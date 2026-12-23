"""The card's rasterizer, done on the processor: with it the game's own guide code (neural/memory.py, neural/film.py, live/actors.py) runs while the card is busy.
`import tests.cpu_card` or `import cpu_card` before `neural.memory` is used. A picture of 1280x704 takes seconds instead of milliseconds."""
import ctypes
import hashlib
import subprocess
import types
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch

C = r"""
#include <math.h>
#include <stdint.h>
/* rast: u, v, z/w, triangle + 1 as nvdiffrast gives them; db: du/dX, du/dY, dv/dX, dv/dY per pixel */
void raster(const float *p, const int32_t *tri, long nt, int H, int W, float *rast, float *db) {
    for (long t = 0; t < nt; t++) {
        const float *q[3] = {p + 4 * tri[3 * t], p + 4 * tri[3 * t + 1], p + 4 * tri[3 * t + 2]};
        if (q[0][3] <= 0 && q[1][3] <= 0 && q[2][3] <= 0) continue;
        double e[3][3];
        for (int i = 0; i < 3; i++) {
            const float *a = q[(i + 1) % 3], *b = q[(i + 2) % 3];
            e[i][0] = (double)a[1] * b[3] - (double)a[3] * b[1]; e[i][1] = (double)a[3] * b[0] - (double)a[0] * b[3]; e[i][2] = (double)a[0] * b[1] - (double)a[1] * b[0];
        }
        double det = q[0][0] * e[0][0] + q[0][1] * e[0][1] + q[0][3] * e[0][2];
        if (fabs(det) < 1e-14) continue;
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) e[i][k] /= det;
        int x0 = 0, x1 = W - 1, y0 = 0, y1 = H - 1;
        if (q[0][3] > 1e-5 && q[1][3] > 1e-5 && q[2][3] > 1e-5) {
            double lx = 1e30, hx = -1e30, ly = 1e30, hy = -1e30;
            for (int i = 0; i < 3; i++) { double x = q[i][0] / q[i][3], y = q[i][1] / q[i][3]; lx = fmin(lx, x); hx = fmax(hx, x); ly = fmin(ly, y); hy = fmax(hy, y); }
            lx = (lx + 1) / 2 * W - .5; hx = (hx + 1) / 2 * W - .5; ly = (ly + 1) / 2 * H - .5; hy = (hy + 1) / 2 * H - .5;
            if (hx < 0 || hy < 0 || lx > W - 1 || ly > H - 1) continue;
            x0 = lx > 0 ? (int)ceil(lx) : 0; x1 = hx < W - 1 ? (int)floor(hx) : W - 1; y0 = ly > 0 ? (int)ceil(ly) : 0; y1 = hy < H - 1 ? (int)floor(hy) : H - 1;
        }
        for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
            double X = (x + .5) / W * 2 - 1, Y = (y + .5) / H * 2 - 1, b[3];
            for (int i = 0; i < 3; i++) b[i] = e[i][0] * X + e[i][1] * Y + e[i][2];
            if (b[0] < 0 || b[1] < 0 || b[2] < 0) continue;
            double z = b[0] * q[0][2] + b[1] * q[1][2] + b[2] * q[2][2], S = b[0] + b[1] + b[2];
            float *r = rast + 4 * ((long)y * W + x), *d = db + 4 * ((long)y * W + x);
            if (z < -1 || z > 1 || S <= 0 || (r[3] > 0 && z >= r[2])) continue;
            double Sx = e[0][0] + e[1][0] + e[2][0], Sy = e[0][1] + e[1][1] + e[2][1];
            r[0] = b[0] / S; r[1] = b[1] / S; r[2] = z; r[3] = t + 1;
            for (int i = 0; i < 2; i++) { d[2 * i] = (e[i][0] * S - b[i] * Sx) / (S * S) * 2 / W; d[2 * i + 1] = (e[i][1] * S - b[i] * Sy) / (S * S) * 2 / H; }
        }
    }
}
"""
so = Path(__file__).resolve().parents[1] / f"live/out/cpu_raster_{hashlib.sha1(C.encode()).hexdigest()[:8]}.so"
if not so.exists():
    so.parent.mkdir(parents=True, exist_ok=True); so.with_suffix(".c").write_text(C)
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(so.with_suffix(".c")), "-lm"], check=True)
lib = ctypes.CDLL(str(so))


def rasterize(ctx, pos, tri, resolution, **_):
    h, w = resolution
    p, t = pos[0].detach().cpu().float().contiguous().numpy(), tri.detach().cpu().int().contiguous().numpy()
    r, d = np.zeros((h, w, 4), np.float32), np.zeros((h, w, 4), np.float32)
    f = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    lib.raster(f(p), f(t), ctypes.c_long(len(t)), h, w, f(r), f(d))
    return torch.from_numpy(r)[None], torch.from_numpy(d)[None]


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    a, r = attr[0].float(), rast[0]
    hit = r[..., 3] > 0
    t = tri[(r[..., 3].long() - 1).clamp(min=0)].long()
    u, v = r[..., :1], r[..., 1:2]
    a0, a1, a2 = a[t[..., 0]], a[t[..., 1]], a[t[..., 2]]
    out = torch.where(hit[..., None], u * a0 + v * a1 + (1 - u - v) * a2, 0.0)
    if rast_db is None:
        return out[None], None
    d, k = rast_db[0], list(range(a.shape[1])) if diff_attrs in (None, "all") else diff_attrs
    du, dv = (a0 - a2)[..., k], (a1 - a2)[..., k]
    da = torch.stack([du * d[..., 0:1] + dv * d[..., 2:3], du * d[..., 1:2] + dv * d[..., 3:4]], -1).flatten(-2)
    return out[None], torch.where(hit[..., None], da, 0.0)[None]


dr.RasterizeCudaContext = lambda device=None: types.SimpleNamespace()
dr.rasterize, dr.interpolate, dr.antialias = rasterize, interpolate, lambda color, rast, pos, tri: color

if __name__ == "__main__":                                              # a slanted square with a known picture on it
    h, w, K = 120, 200, np.array([[150.0, 0, 100], [0, 150, 60], [0, 0, 1]])
    pts = torch.tensor([[-1.0, -.8, 2], [1.2, -.8, 4], [1.2, .9, 4], [-1, .9, 2]]); uv = torch.tensor([[0.0, 0], [1, 0], [1, 1], [0, 1]]); tri = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
    clip = torch.stack([2 * K[0, 0] / w * pts[:, 0] + (2 * K[0, 2] / w - 1) * pts[:, 2], 2 * K[1, 1] / h * pts[:, 1] + (2 * K[1, 2] / h - 1) * pts[:, 2], 1.002 * pts[:, 2] - .2, pts[:, 2]], -1).float()
    r, db = rasterize(None, clip[None], tri, (h, w)); a, da = interpolate(torch.cat([uv, pts], -1)[None], r, tri, db, [0, 1])
    hit = r[0, ..., 3] > 0; y, x = torch.nonzero(hit, as_tuple=True); p = a[0][hit][:, 2:]
    assert hit.sum() > 5000 and (p[:, 0] / p[:, 2] * 150 + 100 - x - .5).abs().max() < 1e-2 and (p[:, 1] / p[:, 2] * 150 + 60 - y - .5).abs().max() < 1e-2, "every pixel lands where it came from"
    assert (p[:, 2] - (2 + (p[:, 0] + 1) / 1.1)).abs().max() < 1e-3
    i = (hit[:, 1:] & hit[:, :-1]); num = (a[0, :, 1:, 0] - a[0, :, :-1, 0])[i]; assert (num - da[0, :, :-1, 0][i]).abs().max() < 1e-3, "slopes"
    print("the processor's rasterizer: ok")
