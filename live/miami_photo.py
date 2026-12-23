"""Original reference photos for a Miami-style street. Text only: no picture of any place or game goes in."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image
from live.gpu import gpu_lock
from neural import imagine
OUT = ROOT / "live/out/miami"; OUT.mkdir(parents=True, exist_ok=True); imagine.EMB_CACHE = ROOT / "live/out/prompt_cache"
SHOP = "a two-storey corner hardware shop in faded coral-pink stucco with rounded corners, white window ledges and a turquoise painted sign reading 'SOLANO HARDWARE', shop windows full of tools and paint tins, glass door"
LOOK = {
 "gold": "Late afternoon golden sun, long palm shadows across the road, warm haze, deep blue sky with towering white clouds.",
 "noon": "Bright humid midday sun, hard shadows, saturated blue sky with scattered white clouds.",
 "dusk": "Just after sunset, pink and violet sky, pink and turquoise neon tubes glowing on the building edges, street lamps on, road still wet from a shower and reflecting the neon.",
}
P = imagine.Painter(fast=True); W, H = 1280, 704
pr = {k: (f"Unedited documentary photograph taken at eye height from the middle of a Miami Beach side street, looking straight across the road at {SHOP}. "
          f"Pastel art deco buildings on both sides, tall palm trees, concrete pavement, a parked car, overhead cables. {v} Natural colours, 24mm lens, sharp focus.") for k, v in LOOK.items()}
with gpu_lock():
    P.encode(list(pr.values())); P.load(); rows = []
    grey = torch.full((H, W, 3), 128, dtype=torch.uint8, device="cuda"); none = torch.zeros(H, W, dtype=torch.bool, device="cuda")
    for k, p in pr.items():
        r = []
        for s in range(3):
            im = Image.fromarray(P.paint(grey, none, p, seed=s, show=False).cpu().numpy()); im.save(OUT / f"photo_{k}_{s}.png"); r.append(np.asarray(im.resize((640, 352))))
        rows.append(np.hstack(r))
Image.fromarray(np.vstack(rows)).save(OUT / "photos.jpg", quality=90)
