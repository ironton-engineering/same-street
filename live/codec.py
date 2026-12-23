"""The full Wan 2.2 autoencoder with a memory from chunk to chunk, in place of the small one (live/tae.py): `codec=full`.

The small one keeps 57% of the finest detail of a picture, this one 95% (sim/out/detail/codecs.png), and it works on everything, also on people and
unpainted parts, which live/detail.py can't help. It is many times slower. Pictures are grouped as the model was trained: latent 0 is picture 0,
latent i the pictures 4i-3..4i, so unlike the small one it wants nothing from beyond the chunk but all pictures of the chunk itself (`whole`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from live.tae import WEIGHTS

ROOT = Path(__file__).resolve().parents[1]


class Slots(dict):
    """What every convolution remembers of the pictures before; None before the first."""

    def __missing__(self, k):
        return None


class Full:
    whole, fix = True, None

    def __init__(self, device="cuda", dtype=torch.bfloat16, net=None):
        if net is None:
            if str(ROOT / "neural/third_party/EdenLive") not in sys.path: sys.path.insert(0, str(ROOT / "neural/third_party/EdenLive"))
            from diffusers import AutoencoderKLWan
            from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
            net = A._load_vae_from_original(AutoencoderKLWan, str(WEIGHTS / "vae-5b/Wan2.2_VAE.pth"), str(WEIGHTS / "vae-5b"), dtype).to(device, dtype).eval().requires_grad_(False)
        self.net, self.dtype, self.device = net, dtype, torch.device(device)
        cfg = json.loads((WEIGHTS / "vae-5b/config.json").read_text())
        self.mean, self.std = (torch.tensor(cfg[k], device=device).view(1, 48, 1, 1) for k in ("latents_mean", "latents_std"))
        self.reset()

    def another(self) -> "Full":
        """The same weights with a memory of its own."""
        return Full(self.device, self.dtype, self.net)

    def reset(self):
        self._enc, self._dec, self._enc_first, self._dec_first, self._last = {}, {}, True, True, None        # the same names as in TAE, LiveRenderer.mark copies them

    @torch.no_grad()
    def encode(self, rgb: torch.Tensor, ahead=None) -> torch.Tensor:
        """rgb f32 0..1, n H W 3 (n = 1 + 4k for the first call, 4k after) -> normalised latents 1 48 t h w, f32. `ahead` isn't needed."""
        assert len(rgb) % 4 == (1 if self._enc_first else 0), "first call takes 1 + 4k pictures, later calls 4k"
        x = (rgb.permute(3, 0, 1, 2)[None] * 2 - 1).to(self.dtype); b, c, n, h, w = x.shape
        x = x.view(b, c, n, h // 2, 2, w // 2, 2).permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * 4, n, h // 2, w // 2)
        self._enc, out, i = Slots(self._enc), [], 0
        while i < n:
            k = 1 if self._enc_first else 4
            out.append(self.net.encoder(x[:, :, i:i + k], feat_cache=self._enc, feat_idx=[0])); i, self._enc_first = i + k, False
        z = self.net.quant_conv(torch.cat(out, 2))[:, :48].float()
        return (z - self.mean[:, :, None]) / self.std[:, :, None]

    def follow(self, last: torch.Tensor, lead=None):
        """Pick up after frames this encoder never saw. last: the last 5 frames shown, f32 0..1. The decoder carries on undisturbed."""
        self._enc, self._enc_first = {}, True
        self.encode(last)

    def encode_still(self, rgb: torch.Tensor, moving: bool) -> torch.Tensor:
        """One picture H W 3 -> one latent: as the first of a clip, or (`moving`) as a later one of a clip that stands still."""
        self.reset()
        return self.encode(rgb[None].expand(5 if moving else 1, -1, -1, -1))[:, :, -1:]

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Normalised latents 1 48 t h w -> rgb u8 n H W 3."""
        x = self.net.post_quant_conv((z.float() * self.std[:, :, None] + self.mean[:, :, None]).to(self.dtype)); self._dec, out = Slots(self._dec), []
        for i in range(x.shape[2]):
            kw, self._dec_first = dict(first_chunk=True) if self._dec_first else {}, False
            y = self.net.decoder(x[:, :, i:i + 1], feat_cache=self._dec, feat_idx=[0], **kw)[0].float(); c, n, h, w = y.shape
            y = y.view(c // 4, 2, 2, n, h, w).permute(3, 4, 2, 5, 1, 0).reshape(n, h * 2, w * 2, c // 4)
            out.append(((y.clamp(-1, 1) + 1) * 127.5 + 0.5).byte())
        return torch.cat(out)
