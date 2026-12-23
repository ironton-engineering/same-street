"""Where does the sun stand in a painted street? The engine never decided it: the painter did, and its shadows show it.
For many directions the shadows are worked out that the painted shapes would throw on the painted ground; the direction whose shadows fall where the ground
is dark is the sun. People, cars and their shadows are then lit from there."""
from __future__ import annotations

import numpy as np
import torch

CELL, SIDE, TALL = 0.3, 45.0, 30.0      # metres: size of a block, and how far around and up the shapes count


@torch.no_grad()
def find(frames, most: int = 4) -> dict:
    """frames: painted pictures (rgb, depth, c2w, K, own, spot) of places in the open. Every place has a say, the first `most` are asked.
    -> dict(sun=unit vector towards it, round, up (degrees), score, sure)"""
    say = [q for q in (_ask(frames, s) for s in sorted({f.spot for f in frames})[:most]) if q]
    if not say:
        return dict(sun=None, sure=False)
    table = sorted(((sum(q[k] for q in say) / len(say), *k) for k in say[0]), reverse=True)
    score, a, up = table[0]
    other = next((q[0] for q in table if abs((q[1] - a + 180) % 360 - 180) > 45), 0.0)
    r, e = np.radians(a), np.radians(up)
    return dict(sun=[float(np.cos(r) * np.cos(e)), float(np.sin(r) * np.cos(e)), float(np.sin(e))], round=a, up=up, score=round(float(score), 3), next=round(float(other), 3), sure=bool(score > 0.10 and score > 1.10 * other))


def _ask(frames, spot, steps: int = 36, heights=(35, 45, 55, 65, 75)) -> dict:
    """(degrees round, degrees up) -> how well the shadows of a sun there tell the dark ground from the light."""
    fr = [f for f in frames if (spot is None or f.spot == spot) and f.own is not None]
    P, G, L = [], [], []
    for f in fr:
        d, h, w = f.depth.float().cpu(), *f.depth.shape
        v, u = torch.meshgrid(torch.arange(4, h, 8), torch.arange(4, w, 8), indexing="ij")
        z, K, c = d[v, u], f.K.cpu(), f.c2w.cpu()
        ok = torch.isfinite(z) & f.own.cpu()[v, u] & (z < 60)
        ray = torch.stack([(u + .5 - K[0, 2]) / K[0, 0], (v + .5 - K[1, 2]) / K[1, 1], torch.ones_like(z)], -1)
        p = ((ray * z[..., None])[ok] @ c[:3, :3].T) + c[:3, 3]
        l = (f.rgb.cpu()[v, u].float() @ torch.tensor([.299, .587, .114]) / 255)[ok]
        P.append(p[p[:, 2] > 0.6]); on = (p[:, 2].abs() < 0.12) & (z[ok] < 22) & (z[ok] > 1.5); G.append(p[on]); L.append(l[on])
    if not P:
        return {}
    P, G, L = torch.cat(P), torch.cat(G), torch.cat(L)
    if len(G) < 500:
        return {}
    if len(G) > 12000:
        k = torch.randperm(len(G), generator=torch.Generator().manual_seed(0))[:12000]; G, L = G[k], L[k]
    mid, n, m = fr[0].c2w.cpu()[:2, 3], int(2 * SIDE / CELL), int(TALL / CELL)
    grid = torch.zeros(n, n, m, dtype=torch.bool)
    cell = lambda q: (((q[..., 0] - mid[0] + SIDE) / CELL).long(), ((q[..., 1] - mid[1] + SIDE) / CELL).long(), (q[..., 2] / CELL).long())
    def inside(i, j, k): return (i >= 0) & (i < n) & (j >= 0) & (j < n) & (k >= 0) & (k < m)
    i, j, k = cell(P); ok = inside(i, j, k); grid[i[ok], j[ok], k[ok]] = True
    dark = ((L - L.median()) / (L.std() + 1e-6)).clamp(-2, 2)
    rise, table = torch.arange(0.7, TALL, CELL * 0.8), {}
    for up in heights:
        for a in range(steps):
            r = 2 * np.pi * a / steps
            s = torch.tensor([np.cos(r) / np.tan(np.radians(up)), np.sin(r) / np.tan(np.radians(up)), 1.0], dtype=torch.float32)
            i, j, k = cell(G[:, None] + rise[None, :, None] * s)
            ok = inside(i, j, k)
            shade = (grid[i.clamp(0, n - 1), j.clamp(0, n - 1), k.clamp(0, m - 1)] & ok).any(1)
            f = float(shade.float().mean())
            score = float(dark[~shade].mean() - dark[shade].mean()) * np.sqrt(f * (1 - f)) if 0.01 < f < 0.95 else 0.0      # how well light and shade are told apart
            table[a * 360 / steps, up] = score
    return table


if __name__ == "__main__":
    import glob, json, sys, types
    fr = []
    for f in sorted(glob.glob(sys.argv[1] + "/kf_*.npz")):
        d = np.load(f); m = json.loads(str(d["meta"]))
        fr.append(types.SimpleNamespace(rgb=torch.from_numpy(d["rgb"]), depth=torch.from_numpy(d["depth"]).float(), c2w=torch.from_numpy(d["c2w"]).float(), K=torch.from_numpy(d["K"]).float(),
                                        own=torch.from_numpy(d["own"]), spot=m.get("spot"), zone=m.get("zone")))
    out = [f for f in fr if f.zone is None or f.zone < 5]
    for s in sorted({f.spot for f in out}): print(s, find([f for f in out if f.spot == s]))
    print("all", find(out))
