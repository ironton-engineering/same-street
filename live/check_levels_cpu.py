"""Per-patch noise levels with several steps, checked on the processor with a small picture and the real weights."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from live.render import WEIGHTS, LiveRenderer, Wan22DiffusersAdapter, enable_wan_channel_concat, wan_ops
from diffusers import WanTransformer3DModel
H, W = 8, 12; g = torch.Generator().manual_seed(0); rn = lambda *s: torch.randn(*s, generator=g)
d = Wan22DiffusersAdapter._load_widened_transformer(WanTransformer3DModel, WEIGHTS / "dit-5b", torch.float32)
enable_wan_channel_concat(d, 1024, condition_rmsnorm=isinstance(getattr(d.patch_embedding, "condition_norm", None), torch.nn.Module)); wan_ops.patch_wan_transformer_forward(d); d.to(torch.float32)
R = object.__new__(LiveRenderer); R.dit, R.n, R.window, R.sink, R.seed, R.commit, R.quick, R.compile, R.fast, R.t, R.text = d, 2, 8, 2, 0, "step", True, False, None, {}, rn(1, 64, 4096) * .1
R.tae = type("T", (), {"reset": lambda s: None})()
zs, cs = [rn(1, 48, 2, H, W) for _ in range(6)], [torch.nn.functional.normalize(rn(1, 1024, 2, H, W), dim=1) for _ in range(6)]
import live.render as LR; LR.ctrl_fit = lambda c, z: c
# begin() and the plain path are written for the card; send their "cuda" to the processor here
real_gen, real_full, real_randn = torch.Generator, torch.full, torch.randn
torch.Generator = lambda dev=None: real_gen(); torch.full = lambda *a, device=None, **k: real_full(*a, **k); torch.randn = lambda *a, device=None, **k: real_randn(*a, **k)
def go(sig, level=None, spy=None):
    R.sig = sig; R.begin(); out = []
    f = R._forward
    if spy is not None: R._forward = lambda x, t, c, keep: (spy.append((x.clone(), t.clone())), f(x, t, c, keep))[1]
    for z, c in zip(zs, cs): out.append(R.step(z, c, None if level is None else level.clone()))
    if spy is not None: del R._forward
    return out
rms = lambda a, b: max(float((x - y).abs().max()) for x, y in zip(a, b)); flat = lambda v: real_full((2, H // 2, W // 2), v)
with torch.no_grad():
    print("one step, same level everywhere vs the plain path   :", f"{rms(go([.4]), go([.4], flat(.4))):.1e}")
    print("two steps, same level everywhere vs the plain path  :", f"{rms(go([.8333, .4]), go([.8333, .4], flat(.8333))):.1e}")
    lv = flat(.4); lv[:, :, 3:] = .8333; spy = []; out = go([.8333, .625, .4], lv, spy); low = slice(0, 6)
    a, b, c = spy[3], spy[4], spy[5]   # the three passes of the second chunk
    print("levels seen by a low and a high patch, pass by pass :", [(round(float(s[1][0, 0])), round(float(s[1][0, 5]))) for s in (a, b, c)])
    print("low patches wait untouched                          :", torch.equal(a[0][..., low], b[0][..., low]) and torch.equal(b[0][..., low], c[0][..., low]), "| high patches move:", not torch.equal(a[0][..., 6:], b[0][..., 6:]))
    print("first frame of the walk stays exact                 :", torch.equal(out[0][:, :, 0], zs[0][:, :, 0]))
    R.sig = [.4]; R.begin(); o1 = [R.step(z, c) for z, c in zip(zs[:3], cs[:3])]; K = [k.clone() for k in R.fast.K]; done = R.fast.done; R.fast.put(zs[4], cs[4]); per = 2 * H * W // 4
    print("stored pictures replace the start and nothing else  :", all(not torch.equal(a[:, :, :per], b[:, :, :per]) and torch.equal(a[:, :, per:], b[:, :, per:]) for a, b in zip(K, R.fast.K)) and R.fast.done == done)
