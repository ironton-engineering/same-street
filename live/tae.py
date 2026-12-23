"""Small streaming autoencoder for Wan 2.2 latents (LightTAE 2.2, both directions).

The full Wan VAE is too slow to run live. This one carries its state from chunk to chunk, so
encoding or decoding a clip in pieces gives the same frames as doing it in one go.

Frame grouping follows Wan: latent 0 is picture 0 alone, every later latent is the next 4 pictures.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = Path(__file__).resolve().parents[1] / "neural/weights/EdenLive"
FIX = Path(__file__).resolve().parent / "weights/tae_fix.pt"


def _conv(a, b, **kw):
    return nn.Conv2d(a, b, 3, padding=1, **kw)


class Mem(nn.Module):
    """Residual block that also sees the previous time step."""

    def __init__(self, n):
        super().__init__()
        self.conv = nn.Sequential(_conv(2 * n, n), nn.ReLU(True), _conv(n, n), nn.ReLU(True), _conv(n, n))

    def forward(self, x, past):
        return F.relu(self.conv(torch.cat([x, past], 1)) + x)


class Pool(nn.Module):
    def __init__(self, n, stride):
        super().__init__()
        self.stride, self.conv = stride, nn.Conv2d(n * stride, n, 1, bias=False)

    def forward(self, x):
        return self.conv(x.reshape(-1, self.stride * x.shape[1], *x.shape[2:]))


class Grow(nn.Module):
    def __init__(self, n, stride):
        super().__init__()
        self.stride, self.conv = stride, nn.Conv2d(n, n * stride, 1, bias=False)

    def forward(self, x):
        return self.conv(x).reshape(-1, x.shape[1], *x.shape[2:])


class Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


def _run(blocks, x, state: dict):
    """x is T C H W. `state` holds the last time step each Mem block saw."""
    for i, b in enumerate(blocks):
        if isinstance(b, Mem):
            last = state.get(i)
            past = torch.cat([torch.zeros_like(x[:1]) if last is None else last, x[:-1]])
            state[i] = x[-1:].clone()
            x = b(x, past)
        else:
            x = b(x)
    return x


class TAE(nn.Module):
    def __init__(self, device="cuda", dtype=torch.float16):
        super().__init__()
        self.encoder = nn.Sequential(
            _conv(12, 64), nn.ReLU(True),
            Pool(64, 2), _conv(64, 64, stride=2, bias=False), Mem(64), Mem(64), Mem(64),
            Pool(64, 2), _conv(64, 64, stride=2, bias=False), Mem(64), Mem(64), Mem(64),
            Pool(64, 1), _conv(64, 64, stride=2, bias=False), Mem(64), Mem(64), Mem(64),
            _conv(64, 48))
        self.decoder = nn.Sequential(
            Clamp(), _conv(48, 256), nn.ReLU(True),
            Mem(256), Mem(256), Mem(256), nn.Upsample(scale_factor=2), Grow(256, 1), _conv(256, 128, bias=False),
            Mem(128), Mem(128), Mem(128), nn.Upsample(scale_factor=2), Grow(128, 2), _conv(128, 64, bias=False),
            Mem(64), Mem(64), Mem(64), nn.Upsample(scale_factor=2), Grow(64, 2), _conv(64, 64, bias=False),
            nn.ReLU(True), _conv(64, 12))
        self.load_state_dict(torch.load(WEIGHTS / "decoder-5b/lighttaew2_2.pth", map_location="cpu", weights_only=True))
        cfg = json.loads((WEIGHTS / "vae-5b/config.json").read_text())
        self.register_buffer("mean", torch.tensor(cfg["latents_mean"]).view(1, 48, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["latents_std"]).view(1, 48, 1, 1), persistent=False)
        self.to(device=device, dtype=dtype, memory_format=torch.channels_last).eval().requires_grad_(False)
        self.dtype = dtype
        self.fix = {k: v.to(device).float() for k, v in torch.load(FIX).items()} if FIX.exists() else None
        self.reset()

    def reset(self):
        self._enc, self._dec, self._enc_first, self._dec_first, self._last = {}, {}, True, True, None

    @torch.no_grad()
    def encode(self, rgb: torch.Tensor, ahead: torch.Tensor | None = None) -> torch.Tensor:
        """rgb f32 0..1, n H W 3 (n = 1 + 4k for the first call, 4k after) -> normalised latents 1 48 t h w, f32.

        This encoder groups pictures 3 later than Wan does: its latent i looks at pictures 4i..4i+3, Wan's at 4i-3..4i.
        Measured agreement with Wan is 0.93-0.94 that way round and 0.72-0.80 the naive way. So it wants 3 pictures from
        beyond the chunk: `ahead`, the memory drawn at the poses the camera is heading for. Without it the last one is held.
        """
        ahead = rgb[-1:].expand(3, -1, -1, -1) if ahead is None else ahead
        x = torch.cat([rgb if self._enc_first else rgb[3:], ahead]).permute(0, 3, 1, 2)
        self._enc_first = False
        assert x.shape[0] % 4 == 0, "first call takes 1 + 4k pictures, later calls 4k, plus 3 ahead"
        x = F.pixel_unshuffle(x.to(self.dtype), 2).contiguous(memory_format=torch.channels_last)
        z = ((_run(self.encoder, x, self._enc).float() - self.mean.float()) / self.std.float())
        return self._fix(z).transpose(0, 1)[None]

    def follow(self, last: torch.Tensor, lead: torch.Tensor):
        """Pick up after frames this encoder never saw, such as ones drawn from noise. The decoder carries on undisturbed.

        last: the last 5 frames shown, f32 0..1. lead: the pictures at the next 3 poses, as `ahead` in `encode`.
        """
        self._enc, self._enc_first, self._last = {}, True, None
        self.encode(last, lead)

    def encode_still(self, rgb: torch.Tensor, moving: bool) -> torch.Tensor:
        """One picture H W 3 -> one latent: as the first of a clip, or (`moving`) as a later one of a clip that stands still."""
        self.reset()
        return self.encode(rgb[None].expand(5 if moving else 1, -1, -1, -1))[:, :, -1:]

    def _fix(self, z):
        """A fixed linear map from this encoder's latents to what the Wan encoder would have said (live/fit_tae.py)."""
        if self.fix is None:
            return z
        last = self._last if self._last is not None else z[:1]
        self._last = z[-1:].clone()
        return F.conv2d(F.pad(torch.cat([z, torch.cat([last, z[:-1]])], 1), (1,) * 4, mode="replicate"), self.fix["w"], self.fix["b"])

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Normalised latents 1 48 t h w -> rgb u8 n H W 3."""
        x = z[0].transpose(0, 1).float() * self.std.float() + self.mean.float()
        x = _run(self.decoder, x.to(self.dtype).contiguous(memory_format=torch.channels_last), self._dec)
        if self._dec_first:
            x, self._dec_first = x[3:], False
        x = F.pixel_shuffle(x, 2).clamp(0, 1)
        return (x.float() * 255 + 0.5).byte().permute(0, 2, 3, 1)
