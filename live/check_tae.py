"""Is the small autoencoder a fair stand-in for the Wan VAE? Latent match, picture match, streaming match, time."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "neural/third_party/EdenLive")]
import imageio.v2 as imageio, numpy as np, torch
from live.gpu import gpu_lock
from live.tae import TAE, WEIGHTS

fr = np.stack([f for f in imageio.get_reader(ROOT / "bench/out/exp05/case/recording.mp4")][:49])
from diffusers import AutoencoderKLWan
from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
vae = A._load_vae_from_original(AutoencoderKLWan, str(WEIGHTS / "vae-5b/Wan2.2_VAE.pth"), str(WEIGHTS / "vae-5b"), torch.bfloat16)
psnr = lambda a, b: float(-10 * torch.log10(((a.float() - b.float()) / 255).pow(2).mean()))
with gpu_lock(), torch.no_grad():
    x = torch.from_numpy(fr).cuda()
    vae.cuda(); tae = TAE()
    def timed(f, n=1):
        torch.cuda.synchronize(); t = time.time()
        for _ in range(n): o = f()
        torch.cuda.synchronize(); return o, (time.time() - t) / n * 1000
    v = (x.permute(3, 0, 1, 2)[None].float() / 127.5 - 1).bfloat16()
    raw, t_ve = timed(lambda: vae.encode(v).latent_dist.mode().float())
    mean, std = tae.mean.float().view(1, 48, 1, 1, 1), tae.std.float().view(1, 48, 1, 1, 1)
    zv = (raw - mean) / std
    dv, t_vd = timed(lambda: vae.decode(raw.bfloat16()).sample)
    dv = ((dv[0].permute(1, 2, 3, 0).float() + 1) * 127.5).clamp(0, 255).byte()
    print(f"Wan VAE: encode {t_ve:.0f} ms, decode {t_vd:.0f} ms for {len(fr)} pictures; round trip {psnr(dv, x):.1f} dB")
    def enc(cuts):
        tae.reset(); return torch.cat([tae.encode(x[a:b].float() / 255) for a, b in zip(cuts, cuts[1:])], 2)
    def dec(z, cuts):
        tae._dec, tae._dec_first = {}, True; return torch.cat([tae.decode(z[:, :, a:b]) for a, b in zip(cuts, cuts[1:])])
    zt, t_te = timed(lambda: enc([0, 49]), 3)
    err = lambda a, b: f"latent error {float((a - b).abs().mean()):.3f}, correlation {float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]):.4f}"
    print("small encoder vs Wan encoder:", err(zt, zv), "| latent 0 only:", err(zt[:, :, :1], zv[:, :, :1]))
    print("  Wan latent mean abs", round(float(zv.abs().mean()), 3))
    d1, t_td = timed(lambda: dec(zv, [0, 13]), 3)
    print(f"small decoder on Wan latents {psnr(d1, x):.1f} dB (vs Wan decode {psnr(d1, dv):.1f}), on its own latents {psnr(dec(zt, [0, 13]), x):.1f} dB")
    print("Wan decoder on small-encoder latents:", round(psnr(((vae.decode((zt * std + mean).bfloat16()).sample[0].permute(1, 2, 3, 0).float() + 1) * 127.5).clamp(0, 255).byte(), x), 1), "dB")
    print("streaming = one go:", "encode", float((enc([0, 9, 21, 33, 45, 49]) - zt).abs().max()), "decode", int((dec(zv, [0, 3, 6, 7, 10, 13]).int() - d1.int()).abs().max()))
    for n in (3, 1):
        z = zv[:, :, 3:3 + n]; f = x[9:9 + 4 * n].float() / 255
        for _ in range(3): tae.encode(f); tae.decode(z)
        print(f"{4 * n} pictures: encode {timed(lambda: tae.encode(f), 20)[1]:.1f} ms, decode {timed(lambda: tae.decode(z), 20)[1]:.1f} ms")
    print(f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
