"""NOT USED: the owner compared the pictures on 2026-12-23 and prefers the original paintings; the added detail is invented.

Draws the soft paintings of a street folder sharp, on the processor, without moving anything: distances and cameras stay as they are.

python sim/sharpen.py <street folder> <new folder> [threads] [places to do first, comma separated]
Real-ESRGAN general x4v3 (BSD-3-Clause, github.com/xinntao/Real-ESRGAN), in neural/weights/sharpen/. The picture is shrunk to the size its detail
really has, drawn four times as large, and mixed 70 to 30 with the painting. Level pictures first. Can be started again: finished pictures are kept."""
import json, os, shutil, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


class Compact(nn.Module):
    def __init__(s, f=64, n=32, up=4):
        super().__init__(); s.up = up; b = [nn.Conv2d(3, f, 3, 1, 1), nn.PReLU(f)]
        for _ in range(n): b += [nn.Conv2d(f, f, 3, 1, 1), nn.PReLU(f)]
        s.body = nn.ModuleList(b + [nn.Conv2d(f, 3 * up * up, 3, 1, 1)])

    def forward(s, x):
        o = x
        for l in s.body: o = l(o)
        return F.pixel_shuffle(o, s.up) + F.interpolate(x, scale_factor=s.up, mode="nearest")


def fine(im):
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32); return float((g - cv2.GaussianBlur(g, (0, 0), 1)).std() / g.std() * 100)


if __name__ == "__main__":
    old, new = Path(sys.argv[1]), Path(sys.argv[2]); torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    net = Compact(); net.load_state_dict(torch.load(ROOT / "neural/weights/sharpen/realesr-general-x4v3.pth", map_location="cpu", weights_only=True)["params"]); net = net.eval().to(memory_format=torch.channels_last)
    if not new.exists(): shutil.copytree(old, new, ignore=shutil.ignore_patterns("kf_*.npz", "people_one"))
    first = {int(k) for k in sys.argv[4].split(",")} if len(sys.argv) > 4 else set(); todo = []
    for p in sorted((old / "mem").glob("kf_*.npz")):
        with np.load(p) as d: todo.append((json.loads(str(d["meta"])).get("spot") not in first, abs(float(d["c2w"][2, 2])) > .2, p))
    todo.sort(key=lambda t: t[:2]); t0, before, after = time.time(), [], []
    for i, (*_, p) in enumerate(todo):
        out = new / "mem" / p.name
        if out.exists(): continue
        with np.load(p) as z: d = {k: z[k] for k in z.files}
        im = d["rgb"]; h, w = im.shape[:2]; x = torch.from_numpy(im.copy()).float().permute(2, 0, 1)[None] / 255
        with torch.no_grad(): y = F.interpolate(net(F.interpolate(x, scale_factor=.5, mode="area").to(memory_format=torch.channels_last)), size=(h, w), mode="area")
        y = y + F.avg_pool2d(F.pad(x - y, (15,) * 4, mode="reflect"), 31, 1)          # its colours stay the painting's
        d["rgb"] = ((0.7 * y + 0.3 * x).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        np.savez(out.with_suffix(".tmp.npz"), **d); os.replace(out.with_suffix(".tmp.npz"), out); before.append(fine(im)); after.append(fine(d["rgb"]))
        if i % 24 == 0: print(f"{time.strftime('%T')} {i + 1} of {len(todo)}, {(time.time() - t0) / len(after):.1f} s each, finest detail {np.mean(before):.1f} -> {np.mean(after):.1f}", flush=True)
    print(f"{time.strftime('%T')} done, finest detail {np.mean(before):.1f} -> {np.mean(after):.1f}")
