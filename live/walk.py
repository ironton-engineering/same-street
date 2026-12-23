"""Shared test walk: a loop on Tram Street that ends exactly where and how it began, over Claude's exp13 memory."""
import numpy as np, torch
from pathlib import Path
from neural.memory import Memory, fill_holes, look_pose
ROOT = Path(__file__).resolve().parents[1]
MIAMI = ROOT / "live/out/miami/dusk"
MEM = ROOT / "bench/out/exp13/mem_0"
PROMPT = ("Tram Street in a small northern English mill town: a wide wet asphalt street with tram tracks, dark red brick "
          "terraces and shopfronts, yorkstone pavements, overhead tram wires, heavy overcast sky, light drizzle. Unedited documentary footage, first-person walking view.")
ease = lambda t: t * t * (3 - 2 * t)


def pose(u):
    """u 0..1: look right 60 degrees, walk 2.5 m ahead, look left past the shop, come back, face the start."""
    keys = np.array([[0, 90, 0], [.2, 30, 0], [.45, 60, 2.5], [.6, 120, 2.5], [.85, 110, 0], [.95, 90, 0], [1, 90, 0]], dtype=float)
    i = min(np.searchsorted(keys[:, 0], u, "right") - 1, len(keys) - 2)
    a, b = keys[i], keys[i + 1]
    k = a + (b - a) * ease((u - a[0]) / (b[0] - a[0]))
    return look_pose((0.4 * k[2], -20 + 0.9 * k[2], 1.65), k[1])


def pictures(mem, K, us, H=704, W=1280):
    """Memory pictures f32 n H W 3 with holes filled, and the known masks."""
    rgb, known = [], []
    for u in us:
        r = mem.render(pose(u), K, H, W)
        rgb.append(fill_holes(r["rgb"], r["known"], r["depth"])); known.append(r["known"])
    return torch.stack(rgb).clamp(0, 1), torch.stack(known)
