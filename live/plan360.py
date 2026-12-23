"""Plan everything around one spot in a single small picture, so no view is painted without knowing the others.

The spot is painted once all the way round (equirectangular, a band `tall` degrees high, 180 = full sphere)
with whatever memory already knows pinned in it. The picture is rolled by half its width on every other step, so its two ends are painted
as one continuous place. Full-size views are then painted from crops of it, one step from the plan.

A plan is a hint. It is never stored in Memory; only full-size pictures are.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from neural.memory import fill_holes, look_pose, pixel_rays

HERE = Path(__file__).resolve().parent
LORA = HERE / "weights/erp-lora/flux-2-klein-4B-360-erp-outpaint-lora_V1.safetensors"   # nomadoor, Apache-2.0
BASE = HERE / "weights/klein-base-4b"                                                       # Klein 4B before distillation, Apache-2.0
TRIGGER = ("Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). "
           "Keep the horizon level. Match left and right edges. ")
PLAIN = ("Complete this unfinished 360 degree street view panorama. Replace the flat grey area with the rest of the same place, "
         "keeping the existing part exactly as it is. Seamless equirectangular panorama, documentary photo. ")


def sphere_dirs(H: int, W: int, yaw0: float, tall: float = 180.0, device="cuda") -> torch.Tensor:
    """World direction of every plan pixel. The middle column faces yaw0; going right turns right."""
    yaw = np.radians(yaw0) - (torch.arange(W, device=device) + 0.5 - W / 2) / W * 2 * np.pi
    lat = (H / 2 - torch.arange(H, device=device) - 0.5) / H * np.radians(tall)
    c = torch.cos(lat)[:, None]
    return torch.stack([c * torch.cos(yaw), c * torch.sin(yaw), torch.sin(lat)[:, None].expand(H, W)], -1).float()


def seen_from(mem, pos, yaw0: float, H: int, W: int, tall: float = 180.0, state=None, allow_sky=True, min_sharp: float = 0.1):
    """What memory already knows around `pos`, as a plan-shaped picture f32, a mask, and which of it is sky. Six square views, stitched."""
    d = sphere_dirs(H, W, yaw0, tall, mem.device)
    S = int(W / 4 * 1.6) // 16 * 16
    K = np.array([[S / 2.2, 0, S / 2], [0, S / 2.2, S / 2], [0, 0, 1]], np.float32)       # a little over 90 degrees
    out, best = torch.zeros(H, W, 3, device=mem.device), torch.zeros(H, W, device=mem.device)
    known, sky = (torch.zeros(H, W, dtype=torch.bool, device=mem.device) for _ in range(2))
    for yaw, pitch in ((yaw0, 0), (yaw0 - 90, 0), (yaw0 + 90, 0), (yaw0 + 180, 0), (yaw0, 89.9), (yaw0, -89.9)):
        c2w = look_pose(pos, yaw, pitch)
        r = mem.render(c2w, K, S, S, state, limit=64, allow_sky=allow_sky)
        c = d @ torch.as_tensor(c2w[:3, :3], device=mem.device)
        z = c[..., 2]
        g = torch.stack([(c[..., 0] / z.clamp(min=1e-3) * K[0, 0] + K[0, 2]) / S, (c[..., 1] / z.clamp(min=1e-3) * K[1, 1] + K[1, 2]) / S], -1) * 2 - 1
        ok = (r["known"] & (r["sharp"] > min_sharp)).float()
        inf = torch.isinf(r["depth"]).float()
        smp = F.grid_sample(torch.cat([r["rgb"] * ok[..., None], ok[..., None], inf[..., None]], -1).permute(2, 0, 1)[None], g[None], mode="bilinear", align_corners=False)[0]
        take = (z > best) & (g.abs().amax(-1) < 1)
        best = torch.where(take, z, best)
        known, sky = torch.where(take, smp[3] > 0.99, known), torch.where(take, smp[4] > 0.01, sky)
        out = torch.where(take[..., None], (smp[:3] / smp[3:4].clamp(min=1e-3)).permute(1, 2, 0), out)
    return out.clamp(0, 1), known, sky & known


class Plan:
    """A painted band around one spot."""

    def __init__(self, rgb: torch.Tensor, yaw0: float, pos, tall: float = 180.0):
        self.rgb, self.yaw0, self.pos, self.tall = rgb, float(yaw0), np.asarray(pos, dtype=np.float32), float(tall)

    def guide(self, c2w, K, H: int, W: int) -> torch.Tensor:
        """The plan as this camera would see it, f32 0..1 H W 3. Uses direction only: right at `pos`, a hint near it."""
        dev = self.rgb.device
        c2w, K = (torch.as_tensor(m).to(dev).float() for m in (c2w, K))
        d = F.normalize(pixel_rays(K, H, W), dim=-1) @ c2w[:3, :3].T
        h, w = self.rgb.shape[:2]
        right = (np.radians(self.yaw0) - torch.atan2(d[..., 1], d[..., 0])) / (2 * np.pi)
        u, v = ((right + 0.5) % 1.0) * w, (0.5 - torch.asin(d[..., 2].clamp(-1, 1)) / np.radians(self.tall)) * h
        pad = torch.cat([self.rgb[:, -8:], self.rgb, self.rgb[:, :8]], 1).permute(2, 0, 1)[None]
        g = torch.stack([(u + 8) / (w + 16), v / h], -1)[None] * 2 - 1
        return F.grid_sample(pad, g, mode="bicubic", padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)


@torch.no_grad()
def paint_round(painter, img: torch.Tensor, keep: torch.Tensor, prompt: str, seed: int = 0, steps: int = 4, cfg: float = 1.0,
                dit=None, blank=0.5) -> torch.Tensor:
    """img f32 0..1 H W 3, keep bool = pixels to hold on to -> the finished band, f32.

    The model is shown the kept part on a flat `blank` colour. What gets pinned is encoded separately on a
    soft fill, because the flat colour would tint the kept part's own latents.
    """
    soft = fill_holes(img, keep)
    img = torch.where(keep[..., None], img, torch.as_tensor(blank, device=img.device, dtype=img.dtype))
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    pipe = painter.load()
    dit, vae = dit or pipe.transformer, pipe.vae
    H, W = keep.shape
    h, w = H // 16, W // 16
    gen = torch.Generator("cuda").manual_seed(seed)
    embs = [torch.load(painter._path(p)).to("cuda") for p in ((prompt, "") if cfg > 1 else (prompt,))]
    enc = lambda im: pipe.prepare_image_latents(images=[(im.permute(2, 0, 1)[None] * 2 - 1).to(vae.dtype)], batch_size=1,
                                                generator=gen, device="cuda", dtype=vae.dtype)
    x0 = enc(soft)[0].float()
    shown, ref_ids = enc(img)
    rolled = enc(torch.roll(img, W // 2, 1))[0]
    pin = (F.avg_pool2d(keep[None, None].float(), 16) > 0.995).reshape(1, -1, 1)
    noise = torch.randn(x0.shape, generator=gen, device="cuda")
    _, ids = pipe.prepare_latents(batch_size=1, num_latents_channels=dit.config.in_channels // 4, height=H, width=W,
                                  dtype=embs[0].dtype, device="cuda", generator=gen, latents=None)
    ids = torch.cat([ids, ref_ids], 1)
    roll = lambda t: torch.roll(t.view(1, h, w, -1), w // 2, 2).reshape(1, h * w, -1)
    mu = compute_empirical_mu(image_seq_len=x0.shape[1], num_steps=steps)
    t = torch.linspace(1.0, 1 / steps, steps, dtype=torch.float64)
    sig = [float(s) for s in np.exp(mu) / (np.exp(mu) + (1 / t - 1))] + [0.0]
    x = noise if sig[0] == 1 else (1 - sig[0]) * x0 + sig[0] * noise
    for i in range(steps):
        turned = i % 2 == 1
        inp = torch.cat([roll(x), rolled] if turned else [x, shown], 1).to(dit.dtype)
        vs = []
        for e in embs:
            tid = torch.zeros(1, e.shape[1], 4, device="cuda", dtype=torch.long)
            tid[..., 3] = torch.arange(e.shape[1], device="cuda")
            vs.append(dit(hidden_states=inp, timestep=torch.full((1,), sig[i], device="cuda", dtype=dit.dtype), guidance=None,
                          encoder_hidden_states=e, txt_ids=tid, img_ids=ids, return_dict=False)[0][:, :h * w].float())
        v = vs[0] if len(vs) == 1 else vs[1] + cfg * (vs[0] - vs[1])
        x = x + (sig[i + 1] - sig[i]) * (roll(v) if turned else v)
        x = torch.where(pin, (1 - sig[i + 1]) * x0 + sig[i + 1] * noise, x)
    z = pipe._unpack_latents_with_ids(x, ids[:, :h * w], h, w)
    z = torch.cat([z[..., -4:], z, z[..., :4]], -1)
    z = z * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z) + vae.bn.running_mean.view(1, -1, 1, 1).to(z)
    out = vae.decode(pipe._unpatchify_latents(z).to(vae.dtype), return_dict=False)[0][0].float()
    return ((out.permute(1, 2, 0) + 1) / 2).clamp(0, 1)[:, 64:-64]


def plan(painter, mem, pos, yaw0: float, scene: str, H: int = 720, W: int = 2880, seed: int = 0, state=None, allow_sky=True) -> Plan:
    """Paint the surroundings of `pos`, keeping everything memory already knows there. Call painter.encode([PLAIN + scene]) first.

    Known sky is shown but not pinned: it has no edges to hold on to, and pinning it leaves a bright patch.
    """
    tall = 360 * H / W
    img, known, sky = seen_from(mem, pos, yaw0, H, W, tall, state, allow_sky)
    return Plan(paint_round(painter, img, known & ~sky, PLAIN + scene, seed), yaw0, pos, tall)
