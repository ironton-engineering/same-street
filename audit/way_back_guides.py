"""What was the model shown when it drew the way back? Rebuilds each guide from only the frames stored before it.
python audit/way_back_guides.py <hint memory> <film folder> <out.jpg> <frame index> [<frame index> ...]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from neural.memory import Memory
from audit.used import Film, Recall
hint, film, out, at = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
def show(x, text):
    im = Image.fromarray((x.clamp(0, 1) * 255).byte().cpu().numpy()).resize((480, 264), Image.LANCZOS); ImageDraw.Draw(im).text((5, 5), text, fill=(255, 0, 0)); return np.asarray(im)
with gpu_lock(), torch.no_grad():
    H, F = Memory.load(hint), Film.load(film); every = F.frames; rec = Recall(H, None, H.frames[0].K); rec.film = F; cols = []
    for i in at:
        F.frames, F._probe = every[:i], []; c = every[i].c2w; n = np.argsort(F.distance(c))[:3]
        g, a, b = rec.guide(c), F.recall(c, rec.K, 704, 1280), H.render(c, rec.K, 704, 1280)
        black = lambda r: torch.where(r["known"][..., None], r["rgb"], 0.0)
        known = lambda r: f"{float(r['known'].float().mean()) * 100:.0f}% of the view"
        cols.append(np.vstack([show(black(a), f"film: frames {n.tolist()} for frame {i}, {known(a)}"), show(black(b), f"painted station: {known(b)}, sharp {float((b['sharp'] > 0.45).float().mean()) * 100:.0f}%"),
                               show(g["rgb"], f"guide, {known(g)} known"), show(every[i].rgb.float() / 255, "drawn and stored")]))
        print(i, "film", known(a), "| station", known(b), "sharp", f"{float((b['sharp'] > 0.45).float().mean()) * 100:.0f}%", "| guide", known(g), flush=True)
    Image.fromarray(np.hstack(cols)).save(out, quality=90)
