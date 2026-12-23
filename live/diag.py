"""Where does the softness come from? Same memory pictures, one change at a time."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw
from live.gpu import gpu_lock
from live.render import LiveRenderer, WEIGHTS
from live.tae import _run
from live.walk import MIAMI, Memory, pictures
from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
from diffusers import AutoencoderKLWan
import lpips
L = 30; N = 1 + 4 * (L - 1); OUT = ROOT / "live/out/diag"; OUT.mkdir(parents=True, exist_ok=True)
R = LiveRenderer(); vae = A._load_vae_from_original(AutoencoderKLWan, str(WEIGHTS / "vae-5b/Wan2.2_VAE.pth"), str(WEIGHTS / "vae-5b"), torch.bfloat16)
fine = lambda x: (x - F.avg_pool2d(x, 5, 1, 2)).abs().mean((1, 2, 3))
with gpu_lock(), torch.no_grad():
    R.set_prompt((MIAMI / "scene.txt").read_text()); R.to_gpu(); m = Memory.load(MIAMI / "mem"); net = lpips.LPIPS(net="alex", verbose=False).cuda()
    rgb, known = pictures(m, m.frames[0].K, np.linspace(0, .5, N)); print("known", float(known.float().mean())); del m
    R.dit.cpu(); vae.cuda(); torch.cuda.empty_cache(); mean, std = R.tae.mean.float()[..., None], R.tae.std.float()[..., None]
    x = rgb.permute(3, 0, 1, 2)[None]
    wan = ((vae.encode((x * 2 - 1).bfloat16()).latent_dist.mode().float()) - mean) / std
    def tae_enc(kind):
        px = rgb.permute(0, 3, 1, 2)
        if kind == "lead3": y = torch.cat([px[:1].expand(3, -1, -1, -1), px])
        if kind == "peek": y = torch.cat([px, px[-1:].expand(3, -1, -1, -1)])                      # sees 3 pictures ahead
        if kind == "hold": y = px[::4].repeat_interleave(4, 0)                                        # last picture of each group, four times
        z = torch.cat([_run(R.tae.encoder, F.pixel_unshuffle(c.half(), 2), st) for st in [{}] for c in y.split(12)])
        return ((z.float()[None].transpose(1, 2)) - mean) / std
    zs = {"wan": wan, **{k: tae_enc(k) for k in ("lead3", "peek", "hold")}}
    c = lambda a, b: float(torch.corrcoef(torch.stack([a[:, :, 1:].flatten(), b[:, :, 1:].flatten()]))[0, 1])
    print("latents vs Wan:", {k: round(c(z, wan), 3) for k, z in zs.items()})
    def small(z): R.tae.reset(); return torch.cat([R.tae.decode(c) for c in z.split(3, 2)])
    def big(z): return ((vae.decode((z * std + mean).bfloat16()).sample[0].permute(1, 2, 3, 0).float() + 1) * 127.5).clamp(0, 255).byte()
    R.at = 0; ctrl = []
    for k in range(0, L, 3): ctrl.append(R.control(rgb[max(0, 4 * k - 3):4 * k + 9])); R.at = 1
    ref = rgb.permute(0, 3, 1, 2); lat = {"mem_small": wan, "mem_big": wan}; vae.cpu(); torch.cuda.empty_cache(); R.dit.cuda()
    for tag, z, st in [("wan_625", "wan", 625), ("lead3_625", "lead3", 625), ("peek_625", "peek", 625), ("hold_625", "hold", 625), ("wan_400", "wan", 400), ("wan_250", "wan", 250), ("wan_833_625", "wan", (833.33, 625)), ("wan_4step", "wan", (1000, 937.5, 833.33, 625))]:
        R.sig = [v / 1000 for v in (st if isinstance(st, tuple) else (st,))]; R.begin(first_z=wan[:, :, :1])
        lat[tag] = torch.cat([R.step(zs[z][:, :, 3 * i:3 * i + 3], ctrl[i]) for i in range(L // 3)], 2)
    R.dit.cpu(); R.cache = None; torch.cuda.empty_cache(); vae.cuda(); pick = [40, 76, 112]; rows = []
    def show(tag, u):
        o = u.permute(0, 3, 1, 2).float() / 255; lp = np.mean([float(net(o[i:i + 1] * 2 - 1, ref[i:i + 1] * 2 - 1)) for i in range(8, N, 8)])
        print(f"{tag:22s} LPIPS to memory {lp:.3f}  fine detail {float((fine(o) / fine(ref))[8:].mean()):.2f}x", flush=True)
        im = Image.fromarray(np.hstack([u[i, 180:480, 380:900].cpu().numpy() for i in pick])); ImageDraw.Draw(im).text((6, 6), tag, fill=(255, 255, 0)); rows.append(np.asarray(im))
    show("memory", (rgb * 255).byte())
    for tag, z in lat.items():
        if tag != "mem_big": show(tag + " small dec", small(z))
        if tag in ("mem_big", "wan_625", "lead3_625", "hold_625", "wan_400"): show(tag + " Wan dec", big(z)); torch.cuda.empty_cache()
Image.fromarray(np.vstack(rows)).save(OUT / "sheet.jpg", quality=88)
