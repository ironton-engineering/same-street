"""Does a place look the same on a later visit? Compares frames of one run, or of a run after a restart, taken from the same camera.

python live/check_return.py <first run folder> [later run folder]     (processor only; runs made with record=1)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import lpips, numpy as np, torch
from PIL import Image
from eval.capture import Capture
A = Capture.load(sys.argv[1]); B = Capture.load(sys.argv[2]) if len(sys.argv) > 2 else A; net = lpips.LPIPS(net="alex", verbose=False); rows, out = [], []
pr = lambda x: torch.from_numpy(x.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
for j in range(20, len(B.c2w), 12):
    d = np.linalg.norm(A.c2w[:, :3, 3] - B.c2w[j, :3, 3], axis=1) + 2 * np.arccos(np.clip(A.c2w[:, :3, 2] @ B.c2w[j, :3, 2], -1, 1))
    ok = np.flatnonzero(d < .06); ok = ok[ok > 8]
    if A is B: ok = ok[ok < j - 96]                                     # at least 4 seconds apart
    if len(ok): i = int(ok[0]); rows.append((i, j, float(d[i]), float(net(pr(A.frames[i]), pr(B.frames[j]))), float(net(pr(A.frames[i]), pr(A.frames[min(i + 1, len(A.frames) - 1)])))))
if not rows: raise SystemExit("no two frames from the same camera")
r = np.array(rows); print(f"{len(r)} pairs, camera gap {r[:, 2].mean():.3f}: LPIPS {r[:, 3].mean():.3f}, worst {r[:, 3].max():.3f}; neighbouring frames for scale {r[:, 4].mean():.3f}")
for i, j, _, v, _ in rows[::max(1, len(rows) // 5)][:5]: out.append(np.vstack([np.asarray(Image.fromarray(x).resize((640, 352), Image.LANCZOS)) for x in (A.frames[i], B.frames[j])])); print(f"  frame {i} and {j}: {v:.3f}")
f = Path(sys.argv[-1]) / "return.jpg"; Image.fromarray(np.hstack(out)).save(f, quality=90); print("first visit above, later visit below:", f)
