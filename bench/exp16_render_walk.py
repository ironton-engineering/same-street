"""Re-render a saved walk memory along its path: python bench/exp16_render_walk.py memdir out.mp4 far [limit]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, imageio.v2 as iio
from neural.memory import Memory, look_pose, fill_holes
src, out, far = sys.argv[1], sys.argv[2], float(sys.argv[3]); limit = int(sys.argv[4]) if len(sys.argv) > 4 else 24; HEAD = 40.
m = Memory.load(src); K = m.frames[0].K; d = look_pose((0, 0, 0), HEAD)[:2, 2]; at = lambda s: (float(d[0] * s), float(-20 + d[1] * s), 1.65)
n = int(far / 1.4 * 24); path = [(far * i / n, HEAD) for i in range(n)] + [(far, HEAD + 180 * i / 96) for i in range(96)] + [(far * (1 - i / n), HEAD + 180) for i in range(n)] + [(0, HEAD + 180 - 130 * i / 72) for i in range(73)]
T, N, hole = [], [], []
with iio.get_writer(out, fps=24, codec="libx264", quality=8, macro_block_size=None) as wr:
    for s, y in path:
        c = look_pose(at(s), y); torch.cuda.synchronize(); t = time.time(); r = m.render(c, K, 704, 1280, limit=limit); im = fill_holes(r["rgb"], r["known"], r["depth"]); torch.cuda.synchronize(); T.append(time.time() - t)
        N.append(len(m._candidates(m._t(c), K, 704, 1280, limit))); hole.append(float((~r["known"]).float().mean())); wr.append_data((im * 255).clamp(0, 255).byte().cpu().numpy())
print(f"limit {limit}, {len(m.frames)} pictures: render+fill mean {np.mean(T) * 1e3:.1f} ms, p95 {np.percentile(T, 95) * 1e3:.1f}; pictures used mean {np.mean(N):.1f}; holes mean {np.mean(hole):.3f}, worst {max(hole):.3f}")
