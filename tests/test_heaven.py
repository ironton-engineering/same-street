"""The sky without the card: smears get clouds, a mended sky is left nearly alone, and from a room only the sky in an open door moves.  python tests/test_heaven.py [mem/sky.npz [picture.jpg]]"""
import sys; from pathlib import Path; from types import SimpleNamespace as N; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from live.heaven import mend
from neural.film import Walker

torch.manual_seed(0); H, W = 1600, 5760
blue = torch.tensor([45, 95, 170.]).expand(H, W, 3) + torch.randn(H, W, 1) * 1.5; clouds = torch.nn.functional.interpolate((torch.rand(1, 1, 20, 72) > .6).float(), (H, W), mode="bilinear")[0, 0, ..., None]
rgb = torch.lerp(blue, torch.full((3,), 225.) + torch.randn(H, W, 1) * 1.5, clouds).clamp(0, 255); rgb[500:1500, 3300:4100] = torch.tensor([160, 186, 220.])          # a smear 50 degrees wide
s = N(rgb=rgb.byte(), have=torch.full((H, W), 255, dtype=torch.uint8), height=1.65, _tex=1); was = s.rgb.clone(); share = mend(s)
mid = np.s_[800:1300, 3500:3900]; assert float(s.rgb[mid].float().std()) > 20 > 2 > float(was[mid].float().std(0).max()), "the smear is still there"
assert (s.rgb[:, 1000:2500] == was[:, 1000:2500]).float().mean() > .97, "good sky was changed"
assert mend(N(rgb=was, have=s.have, height=None, _tex=1)) == 0
g = dict(rgb=torch.zeros(4, 4, 3), depth=torch.ones(4, 4)); g["depth"][:2] = torch.inf; door = lambda turned: N(sky=True, turned=lambda p: turned); air = lambda rgb, depth, p: rgb + 1
look = lambda out, *doors: Walker.moving(N(air=air, rec=N(doors=doors)), g, None, out)[..., 0]
assert (look(True) == 1).all() and (look(False) == 0).all() and (look(False, door(0.0)) == 0).all(); q = look(False, door(1.0)); assert (q[:2] == 1).all() and (q[2:] == 0).all()
print(f"sky ok, {100 * share:.0f}% mended")
if len(sys.argv) > 1:
    import cv2
    z = np.load(sys.argv[1]); s = N(rgb=torch.from_numpy(z["rgb"]), have=torch.from_numpy(z["have"]), height=float(z["height"]), _tex=1); a = s.rgb.numpy().copy(); print("this sky:", round(100 * mend(s)), "% mended, again:", round(100 * mend(s)), "%")
    if len(sys.argv) > 2: q = lambda im: cv2.resize(im, (1440, 400), interpolation=cv2.INTER_AREA); cv2.imwrite(sys.argv[2], np.vstack([q(a), q(s.rgb.numpy())])[..., ::-1])
