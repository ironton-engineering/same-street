"""How much does the renderer change a picture it already drew? The limit for any return visit, however good memory is.

python audit/redraw_floor.py <walk.mp4 drawn by the renderer> <scene.txt> <frames> [level ...]

The first <frames> frames are handed back as the memory picture at exactly their own poses. Each level is run without look-ahead (the last
picture is held, as neural/film.py did) and with it (the next 3 pictures). Level 0 changes nothing in the model, so it is the small encoder
and decoder alone.
  same   LPIPS to the frame that went in, over every position in the chunk
  jump   largest / smallest median change between neighbouring frames by position in the chunk. The input's own value is the target
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio
import lpips
import numpy as np
import torch
from PIL import Image

from live.gpu import gpu_lock
from live.render import LiveRenderer

src, scene, n = sys.argv[1], open(sys.argv[2]).read().strip(), int(sys.argv[3])
LEVELS = [float(v) for v in sys.argv[4:]] or [0.0, 0.1, 0.2, 0.3, 0.4]
OUT = ROOT / "audit/out"
OUT.mkdir(parents=True, exist_ok=True)
n = 5 + 8 * ((n - 5) // 8)
reader = imageio.get_reader(src)
clip = torch.from_numpy(np.stack([reader.get_data(i) for i in range(n + 3)]))


def by_position(x):
    """Median change from the frame before, for each of the 8 positions in a chunk."""
    g = x[:, ::4, ::4].float().mean(-1)
    d = (g[1:] - g[:-1]).abs().mean((1, 2)).numpy()                      # d[i] is frame i -> i + 1
    at = (np.arange(1, len(x)) - 5) % 8
    keep = np.arange(1, len(x)) >= 13
    return np.array([np.median(d[keep & (at == k)]) for k in range(8)])


R = LiveRenderer(chunk=2, window=8, sink=2, start=400.0)
with gpu_lock(), torch.no_grad():
    R.set_prompt(scene + " Unedited documentary video, first-person walking view.")
    R.to_gpu()
    net = lpips.LPIPS(net="alex", verbose=False).cuda()
    pr = lambda x: x.cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    p = by_position(clip[:n])
    print(f"input: jump {p.max() / p.min():.1f}", flush=True)
    rows, pick = [clip[[20, 60, 100]].numpy()], [20, 60, 100]
    for level in LEVELS:
        for look in (False, True):
            R.begin()
            R.sig, out, i = [level], [], 0
            while i < n:
                m = 8 - (3 if i == 0 else 0)
                pics = clip[i:i + m + 3].cuda().float() / 255
                z = R.tae.encode(pics[:m], pics[m:] if look else None)
                out.append(R.tae.decode(R.step(z, R.control(pics[:m]))).cpu())
                i += m
            out = torch.cat(out)
            e = np.array([float(net(pr(out[k:k + 1]), pr(clip[k:k + 1]))) for k in range(5, n)])
            at = (np.arange(5, n) - 5) % 8
            p = by_position(out)
            print(f"level {level:.1f} {'look-ahead' if look else 'held      '}: same {e.mean():.3f}, by position "
                  + " ".join(f"{e[at == k].mean():.2f}" for k in range(8)) + f"; jump {p.max() / p.min():.1f}", flush=True)
            if look:
                rows.append(out[pick].numpy())
    near = np.mean([float(net(pr(clip[k:k + 1]), pr(clip[k + 1:k + 2]))) for k in range(5, n, 4)])
    print(f"for scale, neighbouring input frames: {near:.3f}; Peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
Image.fromarray(np.vstack([np.hstack(list(r)) for r in rows])).resize((1920, 352 * len(rows))).save(OUT / "redraw_floor.jpg", quality=92)
