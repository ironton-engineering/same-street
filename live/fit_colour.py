"""How colour sits in the video model's latents: two small matrices, so a drawn chunk can be held to the painted colours
without decoding it (LiveRenderer.anchor).  python live/fit_colour.py   -> live/colour.pt   (processor only, about a minute)

read:  latent 48 -> colour of its 16x16 pixels.   push: a change of colour -> the change of latent that makes it."""
import glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from live.tae import TAE
torch.manual_seed(0); torch.set_num_threads(8); T = TAE("cpu", torch.float32); Z, C, DZ, DC = [], [], [], []
shots = [np.load(f)["rgb"] for f in sorted(glob.glob(str(ROOT / "bench/out/exp35/mem_0/kf_*.npz")))[::2]]
for f in ("coral_shop", "coral_bathroom", "calder_street", "calder_shop"):
    p = Image.open(ROOT / f"bench/out/sprint_probe/{f}.jpg").convert("RGB").resize((2880, 960)); shots += [np.asarray(p)[128:832, a:a + 1280] for a in (0, 1500)]
pool = lambda x: F.avg_pool2d(x.permute(2, 0, 1)[None], 16)[0].flatten(1).T
for s in shots:
    s = torch.from_numpy(np.asarray(s).copy()).float() / 255
    if s.shape[:2] != (704, 1280): s = F.interpolate(s.permute(2, 0, 1)[None], (704, 1280), mode="area")[0].permute(1, 2, 0)
    z = T.encode_still(s, moving=True)[0, :, 0].flatten(1).T; Z.append(z); C.append(pool(s))
    d = F.interpolate(torch.randn(1, 3, 3, 5) * .08 + torch.randn(1, 1, 3, 5) * .08, (704, 1280), mode="bicubic")[0].permute(1, 2, 0); q = (s + d).clamp(0, 1)
    DZ.append(T.encode_still(q, moving=True)[0, :, 0].flatten(1).T - z); DC.append(pool(q) - pool(s))
Z, C, DZ, DC = map(torch.cat, (Z, C, DZ, DC)); n = len(Z) * 3 // 4; one = lambda x: torch.cat([x, torch.ones(len(x), 1)], 1)
read = torch.linalg.lstsq(one(Z[:n]), C[:n]).solution; push = torch.linalg.lstsq(DC[:n], DZ[:n]).solution                 # 49x3, 3x48
r2 = lambda y, p: (1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0))
print("colour read from the latent, share explained on unseen pictures", r2(C[n:], one(Z[n:]) @ read).numpy().round(3))
print("a push of colour read back as", (push @ read[:48]).numpy().round(2).tolist())
torch.save(dict(read=read.clone(), push=push.clone()), ROOT / "live/colour.pt")
# does it do what it says once decoded?
s = torch.from_numpy(np.asarray(shots[0]).copy()).float() / 255; z = T.encode_still(s, moving=True); T.reset(); a = T.decode(z.expand(-1, -1, 2, -1, -1))[-1].float() / 255
for want in ([-.1, -.1, -.1], [0, 0, .08], [.06, 0, -.06]):
    T.reset(); b = T.decode((z + (torch.tensor(want) @ push)[None, :, None, None, None]).expand(-1, -1, 2, -1, -1))[-1].float() / 255; print("asked", want, "got", (b - a).mean((0, 1)).numpy().round(3))
    Image.fromarray((torch.cat([a, b], 1)[::2, ::2].numpy() * 255).astype(np.uint8)).save(ROOT / f"live/out/colour_{want[0]}.jpg")
