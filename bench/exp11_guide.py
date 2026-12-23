"""A low-resolution plan of a view -> a sharp full-size view that obeys it. Truth is a reference photo with its right half hidden."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, lpips
import torch.nn.functional as F
from PIL import Image
from neural.imagine import INSTRUCTION, SPREAD, Painter
OUT = ROOT / "bench/out/exp11"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280; net = lpips.LPIPS(net="alex", verbose=False).cuda(); P = Painter(fast=True)
SC = {"calder_bend": "Small northern English mill town, wet dark red brick, heavy overcast sky, light drizzle, muted natural colours. Unedited documentary photograph.",
      "saffron_wells": "Desert medina of ochre mudbrick, strong sun, muted natural colours. Unedited documentary photograph."}
SHARP = "Turn the low-resolution right part of this photograph into full-resolution detail: exactly the same layout, objects, colours and light, in crisp focus like the left part. "
P.encode([a + s for a in (SHARP, INSTRUCTION, SPREAD, "") for s in SC.values()])
files = [ROOT / "specs/calder_bend/references" / f for f in ()] or sorted((ROOT / "specs/calder_bend/references").glob("*.png"))[:3] + sorted((ROOT / "specs/saffron_wells/references").glob("*.png"))[:1]
keep = torch.zeros(H, W, dtype=torch.bool, device="cuda"); keep[:, :512] = True
hid = slice(560, W)
fine = lambda x: float((x - F.avg_pool2d(F.pad(x, (2,) * 4, mode="replicate"), 5, 1)).abs().mean())
table, rows = {}, []
for f in files:
    spec = f.parts[-3]
    t = torch.from_numpy(np.asarray(Image.open(f).convert("RGB").resize((W, H), Image.LANCZOS)).copy()).cuda()
    x = t.permute(2, 0, 1)[None].float()
    row = [t]
    for k in (4, 2):
        low = F.interpolate(F.interpolate(x, scale_factor=1 / k, mode="area"), size=(H, W), mode="bicubic").clamp(0, 255)[0].permute(1, 2, 0).byte()
        g = torch.where(keep[..., None], t, low); grey = torch.where(keep[..., None], t, 128).byte()
        if k == 4: row.append(g)
        runs = {"show guide, start 1": dict(prompt=SHARP), "show guide, .95": dict(prompt=SHARP, start=.95), "show guide, .85": dict(prompt=SHARP, start=.85),
                "show grey, .95": dict(prompt=INSTRUCTION, show=grey, start=.95), "show grey, .85": dict(prompt=INSTRUCTION, show=grey, start=.85), "show grey, .7": dict(prompt=INSTRUCTION, show=grey, start=.7),
                "show nothing, .85": dict(prompt="", show=False, start=.85), "show nothing, .7": dict(prompt="", show=False, start=.7)}
        for name, kw in runs.items():
            kw = dict(kw); o = P.paint(g, keep, kw.pop("prompt") + SC[spec], seed=1, **kw)
            y = o.permute(2, 0, 1)[None].float(); a, b = x[..., hid], y[..., hid]
            r = (float(net(a / 127.5 - 1, b / 127.5 - 1)), float((F.avg_pool2d(a, 16) - F.avg_pool2d(b, 16)).abs().mean()), fine(b) / fine(a))
            table.setdefault((k, name), []).append(r)
            if k == 4: row.append(o)
    rows.append(torch.cat(row, 1))
for (k, name), v in table.items():
    print(f"1/{k} | {name:22s} | LPIPS {np.mean([q[0] for q in v]):.3f} | colour error {np.mean([q[1] for q in v]):.1f} | fine detail x{np.mean([q[2] for q in v]):.2f}", flush=True)
Image.fromarray(torch.cat(rows)[::3, ::3].cpu().numpy()).save(OUT / "sheet.jpg", quality=90)
