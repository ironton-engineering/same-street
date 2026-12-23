"""Least-squares map from the small encoder's latents to the Wan encoder's. No training loop: one linear solve on our own streets."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn.functional as F
from live import tae as T
from live.gpu import gpu_lock
from live.render import WEIGHTS
from live.walk import MEM, MIAMI, Memory, pictures
from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
from diffusers import AutoencoderKLWan
vae = A._load_vae_from_original(AutoencoderKLWan, str(WEIGHTS / "vae-5b/Wan2.2_VAE.pth"), str(WEIGHTS / "vae-5b"), torch.bfloat16); T.FIX.unlink(missing_ok=True)
with gpu_lock(), torch.no_grad():
    vae.cuda(); tae = T.TAE(); mean, std = tae.mean.float()[..., None], tae.std.float()[..., None]
    def pair(path, a, b, n=49):
        m = Memory.load(path); rgb, _ = pictures(m, m.frames[0].K, np.linspace(a, b, n)); tae.reset(); del m
        z = tae.encode(rgb)[0].transpose(0, 1); w = ((vae.encode((rgb.permute(3, 0, 1, 2)[None] * 2 - 1).bfloat16()).latent_dist.mode().float()) - mean) / std
        f = torch.cat([z, torch.cat([z[:1], z[:-1]])], 1); torch.cuda.empty_cache()
        return f[1:-1], w[0].transpose(0, 1)[1:-1], z[1:-1]
    X = torch.zeros(865, 865, dtype=torch.float64, device="cuda"); Y = torch.zeros(865, 48, dtype=torch.float64, device="cuda")
    noon = MIAMI.parent / "noon/mem"
    for path in (MEM, noon):
        for a in (0, .2, .45, .6, .85):
            f, w, _ = pair(path, a, a + .2 if a < .85 else 1.0)
            u = F.unfold(F.pad(f, (1,) * 4, mode="replicate"), 3).transpose(1, 2).reshape(-1, 864); u = torch.cat([u, torch.ones_like(u[:, :1])], 1).double()
            X += u.T @ u; Y += u.T @ w.permute(0, 2, 3, 1).reshape(-1, 48).double()
    W = torch.linalg.solve(X + 1e-4 * X.diagonal().mean() * torch.eye(865, device="cuda", dtype=torch.float64), Y).float()
    fix = {"w": W[:864].T.reshape(48, 96, 3, 3), "b": W[864]}
    c = lambda a, b: round(float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]), 4)
    for a in (0, .3, .6):   # the dusk street was not used in the fit
        f, w, z = pair(MIAMI / "mem", a, a + .2); g = F.conv2d(F.pad(f, (1,) * 4, mode="replicate"), fix["w"], fix["b"])
        print(f"dusk from {a}: agreement with Wan {c(z, w)} -> {c(g, w)}, error {float((z - w).pow(2).mean().sqrt()):.3f} -> {float((g - w).pow(2).mean().sqrt()):.3f}")
    torch.save({k: v.cpu() for k, v in fix.items()}, T.FIX)
