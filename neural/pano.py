"""One spot = one picture. A panorama is painted whole, tidied whole and enlarged whole, so it has no joins.

Views used to be painted one after another and stitched: sky and clouds broke at every join. Here overlapping windows of a
single canvas are denoised together, step by step, and agree before anything is decoded. The canvas is a circle: its left
and right ends are neighbours.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TIDY = ("Clean up this 360 degree street view panorama. Repair broken, torn, cut-off and floating pieces so that every building, tree and "
        "cloud is whole and natural, with one even sky and no visible joins or rectangles. Remove every person. Keep the same place: the same "
        "buildings, streets, trees, signs, furniture, parked cars, shadows and light in the same positions. Seamless equirectangular "
        "panorama, documentary photo. ")
ENLARGE = ("Turn this low-resolution photograph into a full-resolution one: exactly the same layout, objects, colours and light, "
           "with crisp natural detail everywhere. Unedited documentary photograph. ")


def _schedule(tokens: int, steps: int, start: float) -> list[float]:
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    mu, t = compute_empirical_mu(image_seq_len=tokens, num_steps=steps), torch.linspace(1.0, 1 / steps, steps, dtype=torch.float64)
    return [float(v) * start for v in np.exp(mu) / (np.exp(mu) + (1 / t - 1))] + [0.0]


def _spans(size: int, win: int, lap: int, ring: bool) -> list[int]:
    """Starts of windows that cover `size` with at least `lap` in common. ring: the last one overlaps the first."""
    if size <= win and not ring:
        return [0]
    n = int(np.ceil((size if ring else size - lap) / (win - lap)))
    return [round(i * size / n) for i in range(n)] if ring else [round(i * (size - win) / max(1, n - 1)) for i in range(n)]


def _ramp(n: int, lap: int, open_ends: tuple[bool, bool], device) -> torch.Tensor:
    r = torch.ones(n, device=device)
    up = (torch.arange(lap, device=device) + 1.0) / (lap + 1)
    if open_ends[0]:
        r[:lap] = up
    if open_ends[1]:
        r[-lap:] = torch.minimum(r[-lap:], up.flip(0))
    return r


@torch.no_grad()
def redraw(painter, img: torch.Tensor, prompt: str, start: float = 0.7, seed: int = 0, steps: int = 4, win=(60, 90), lap: int = 20,
           ring: bool = True, also: tuple = (), hold: torch.Tensor | None = None, free: int = 1) -> torch.Tensor:
    """img f32 0..1 H W 3, sides multiples of 16 -> the same picture drawn again. The model always sees `img`; `start` < 1 also
    begins from it. win, lap: window and overlap in tokens of 16 pixels. ring: left and right ends meet.
    also: more pictures of the same size, shown window by window as "image 2" and so on.
    hold: bool H W, parts that are right already: they stay as they are until the last `free` steps, which only blend them in."""
    pipe = painter.load()
    dit, vae = pipe.transformer, pipe.vae
    H, W = img.shape[0] // 16, img.shape[1] // 16
    h, w = min(win[0], H), min(win[1], W)
    ring = ring and W > w
    ys, xs = _spans(H, h, lap, False), _spans(W, w, lap, ring)
    gen = torch.Generator("cuda").manual_seed(seed)
    emb = torch.load(painter._path(prompt)).to("cuda")
    tid = torch.zeros(1, emb.shape[1], 4, device="cuda", dtype=torch.long)
    tid[..., 3] = torch.arange(emb.shape[1], device="cuda")
    _, ids = pipe.prepare_latents(batch_size=1, num_latents_channels=dit.config.in_channels // 4, height=h * 16, width=w * 16,
                                  dtype=emb.dtype, device="cuda", generator=gen, latents=None)
    wins, x0, tot = [], torch.zeros(H, W, dit.config.in_channels, device="cuda"), torch.zeros(H, W, 1, device="cuda")
    for y in ys:
        for x in xs:
            col = (torch.arange(w, device="cuda") + x) % W
            wt = _ramp(h, min(lap, h - 1), (y > 0, y + h < H), "cuda")[:, None] * _ramp(w, min(lap, w - 1), (ring or x > 0, ring or x + w < W), "cuda")[None]
            px = (torch.arange(w * 16, device="cuda") + x * 16) % (W * 16)
            pics = [(p[y * 16:(y + h) * 16][:, px].permute(2, 0, 1)[None] * 2 - 1).to(vae.dtype) for p in (img, *also)]
            z, zid = pipe.prepare_image_latents(images=pics, batch_size=1, generator=gen, device="cuda", dtype=vae.dtype)
            wins.append((y, col, wt[..., None], z, zid))
            x0[y:y + h, col] += z[:, :h * w].view(h, w, -1).float() * wt[..., None]
            tot[y:y + h, col] += wt[..., None]
    x0 = x0 / tot
    sig = _schedule(h * w, steps, start)
    noise = torch.randn(x0.shape, generator=gen, device="cuda")
    pin = None if hold is None else F.avg_pool2d(hold[None, None].float(), 16)[0, 0, ..., None] > 0.99
    x = (1 - sig[0]) * x0 + sig[0] * noise
    for i in range(steps):
        v = torch.zeros_like(x)
        for y, col, wt, z, zid in wins:
            part = x[y:y + h, col].reshape(1, h * w, -1)
            out = dit(hidden_states=torch.cat([part, z.float()], 1).to(dit.dtype), timestep=torch.full((1,), sig[i], device="cuda", dtype=dit.dtype),
                      guidance=None, encoder_hidden_states=emb, txt_ids=tid, img_ids=torch.cat([ids, zid], 1), return_dict=False)[0][:, :h * w]
            v[y:y + h, col] += out.float().view(h, w, -1) * wt
        x = x + (sig[i + 1] - sig[i]) * v / tot
        if pin is not None and i < steps - free:
            x = torch.where(pin, (1 - sig[i + 1]) * x0 + sig[i + 1] * noise, x)
    # decoded window by window as well, on the finished canvas
    rgb, tot = torch.zeros(H * 16, W * 16, 3, device="cuda"), torch.zeros(H * 16, W * 16, 1, device="cuda")
    big = lambda t: F.interpolate(t.permute(2, 0, 1)[None], scale_factor=16, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    for y, col, wt, _, _ in wins:
        z = pipe._unpack_latents_with_ids(x[y:y + h, col].reshape(1, h * w, -1), ids, h, w)
        z = z * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z) + vae.bn.running_mean.view(1, -1, 1, 1).to(z)
        o = vae.decode(pipe._unpatchify_latents(z).to(vae.dtype), return_dict=False)[0][0].float().permute(1, 2, 0)
        px, k = (col[:, None] * 16 + torch.arange(16, device="cuda")).flatten(), big(wt)
        rgb[y * 16:(y + h) * 16, px] += (o + 1) / 2 * k
        tot[y * 16:(y + h) * 16, px] += k
    return (rgb / tot).clamp(0, 1)


def alike(a: torch.Tensor, b: torch.Tensor, win: int = 65) -> torch.Tensor:
    """-1..1 H W: do two pictures show the same shapes around each pixel? (correlation of brightness, blind to colour and contrast)"""
    mean = lambda t: F.avg_pool2d(t[None, None], win, 1, win // 2, count_include_pad=False)[0, 0]
    a, b = (F.avg_pool2d(t.mean(-1)[None, None], 5, 1, 2)[0, 0] for t in (a, b))
    ma, mb = mean(a), mean(b)
    return (mean(a * b) - ma * mb) / ((mean(a * a) - ma ** 2).clamp(min=1e-5) * (mean(b * b) - mb ** 2).clamp(min=1e-5)).sqrt()


def enlarge(painter, img: torch.Tensor, scale: int = 2, start: float = 0.7, seed: int = 0, prompt: str = ENLARGE, lend=None) -> torch.Tensor:
    """lend: (picture, mask) at the final size, a sharp photograph of part of the same view. It lends its fine detail, not its colours."""
    pad = 8                                                     # the ends of a ring are neighbours for the resampling too
    x = torch.cat([img[:, -pad:], img, img[:, :pad]], 1).permute(2, 0, 1)[None]
    x = F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False)[0].permute(1, 2, 0)[:, pad * scale:-pad * scale]
    if lend is not None:
        from .imagine import _erode
        blur = lambda t: F.avg_pool2d(t.permute(2, 0, 1)[None], 33, 1, 16, count_include_pad=False)[0].permute(1, 2, 0)
        photo, m = lend
        m = _erode(m & (alike(photo, x) > 0.6), 12)
        soft = blur(m[..., None].float()).clamp(0, 1) * m[..., None]
        base = torch.where(m[..., None], photo, x)
        x = x + soft * (base - blur(base) + blur(x) - x)
    return redraw(painter, x.clamp(0, 1), prompt, start, seed)
