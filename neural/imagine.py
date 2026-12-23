"""IMAGINE: paint what nobody has seen yet, continuing what has been seen.

The image model gets the memory re-rendered at the new pose. Latents that are fully covered by
memory are pinned to it at every denoising step, so the model can only invent the uncovered part
and has to make it meet the covered part. Runs ahead of the player at keyframe rate, not frame rate.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .extend import extend
from .lift import Lifter, align_depth, ground_scale
from .memory import FEATHER, Memory, fill_holes, pixel_rays

HERE = Path(__file__).resolve().parent
MODEL = HERE / "weights/EdenLive/flux-c2f"          # FLUX.2 Klein 9B base, non-commercial licence
FAST = HERE / "weights/klein4b"                      # FLUX.2 Klein 4B distilled, Apache-2.0: 4 steps, no guidance
EMB_CACHE = HERE / "weights/prompt_cache"
INSTRUCTION = ("Complete this unfinished photograph. Replace every flat grey area with a seamless, natural "
               "continuation of the same place, keeping the existing parts exactly as they are: same camera, "
               "perspective, light, weather and materials. ")
SHARPEN = ("Turn the low-resolution parts of this photograph into full-resolution detail: exactly the same layout, objects, "
           "colours and light, in crisp focus like the sharp parts. ")
SPREAD = ("Restore this photograph. Part of it is a smeared blur. Replace the blurred area with sharp, natural detail that "
          "continues the same place, keeping the sharp parts exactly as they are: one single photograph, same camera, "
          "perspective, light, weather and materials. ")


def _erode(m: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d((~m)[None, None].float(), 2 * r + 1, 1, r)[0, 0] < 0.5


def _dilate(m: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(m[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def split_rows(depth: torch.Tensor, big: torch.Tensor, gap: int = 10) -> float:
    """Share of the left/right join where the new picture's depth jumps: the mark of a split screen.

    A wall or road is a straight line in 1/z along a row, so what the slope on either side does not
    explain is a jump. A real corner seldom falls exactly on the join, and never along all of it.
    """
    solid = _erode(_dilate(big, 3), 24)
    solid = _dilate(solid, 24) & _dilate(big, 3)
    inv = torch.where(torch.isfinite(depth), 1 / depth.clamp(min=0.05), 0.0)
    y, x = torch.nonzero(solid[:, 1:] != solid[:, :-1], as_tuple=True)
    ok = (x > 3 * gap) & (x < depth.shape[1] - 3 * gap - 1)
    y, x = y[ok], x[ok]
    if y.numel() < 80:
        return 0.0
    a2, a1, b1, b2 = inv[y, x - 2 * gap], inv[y, x - gap], inv[y, x + gap], inv[y, x + 2 * gap]
    slope = torch.maximum((a1 - a2).abs(), (b2 - b1).abs()) / gap
    jump = ((b1 - a1).abs() - 2 * gap * slope * 1.3).clamp(min=0) / torch.maximum(a1, b1).clamp(min=1e-4)
    return float((jump > 0.08).float().mean())


def borrow_colour(img: torch.Tensor, guide: torch.Tensor, new: torch.Tensor, reach: int = 32) -> torch.Tensor:
    """Broad colour and light from the guide, detail from the picture. Only where the picture is new."""
    d = (guide * 255 - img.float()).permute(2, 0, 1)[None]
    for _ in range(3):
        d = F.avg_pool2d(F.pad(d, (reach // 2,) * 4, mode="replicate"), reach + 1, 1)
    m = F.avg_pool2d(F.pad(new[None, None].float(), (8,) * 4, mode="replicate"), 17, 1)
    return (img.float() + (d * m)[0].permute(1, 2, 0) + 0.5).clamp(0, 255).byte()


class Painter:
    """FLUX.2 Klein with pinned latents. Text encoder and transformer take turns on the card."""

    def __init__(self, fast: bool = False):
        self.model, self.fast, self.pipe = (FAST if fast else MODEL), fast, None

    def _path(self, p: str) -> Path:
        return EMB_CACHE / (("4b_" if self.fast else "") + hashlib.sha1(p.encode()).hexdigest() + ".pt")

    def encode(self, prompts: list[str]) -> None:
        EMB_CACHE.mkdir(parents=True, exist_ok=True)
        todo = [p for p in dict.fromkeys([*prompts, ""]) if not self._path(p).exists()]
        if not todo:
            return
        from diffusers import Flux2KleinPipeline
        had = self.pipe is not None
        if had:
            self.pipe.to("cpu")
            torch.cuda.empty_cache()
        enc = Flux2KleinPipeline.from_pretrained(self.model, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        enc.text_encoder.to("cuda")
        with torch.no_grad():
            for p in todo:
                emb, _ = enc.encode_prompt(prompt=p, device="cuda", num_images_per_prompt=1, max_sequence_length=512)
                torch.save(emb.cpu(), self._path(p))
        del enc
        torch.cuda.empty_cache()
        if had:
            self.pipe.to("cuda")

    def load(self):
        if self.pipe is None:
            from diffusers import Flux2KleinPipeline
            self.pipe = Flux2KleinPipeline.from_pretrained(self.model, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16)
            self.pipe.to("cuda")
            self.pipe.set_progress_bar_config(disable=True)
        return self.pipe

    @torch.no_grad()
    def paint(self, picture: torch.Tensor, keep: torch.Tensor, prompt: str, seed: int = 0, steps: int | None = None,
              cfg: float | None = None, refs: list[torch.Tensor] | None = None, show: bool | torch.Tensor = True, start: float = 1.0) -> torch.Tensor:
        """picture u8 HxWx3 with a guess in the holes; keep bool HxW = pixels that must survive.

        `start` < 1 begins from the picture itself with that much noise, so the guess steers the layout.
        `show` is what the model may look at: the picture (True), nothing (False), or another image.
        """
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
        pipe, dit, vae = self.load(), self.pipe.transformer, self.pipe.vae
        steps, cfg = steps or (4 if self.fast else 28), cfg or (1.0 if self.fast else 4.0)
        h, w = keep.shape
        gen = torch.Generator("cuda").manual_seed(seed)
        emb = torch.load(self._path(prompt)).to("cuda")
        neg = torch.load(self._path("")).to("cuda") if cfg > 1 else None
        enc = lambda im: im.permute(2, 0, 1)[None].to(vae.dtype) / 127.5 - 1
        x0, _ = pipe.prepare_image_latents(images=[enc(picture)], batch_size=1, generator=gen, device="cuda", dtype=vae.dtype)
        x0 = x0.float()
        cond = ([enc(show)] if torch.is_tensor(show) else [enc(picture)] if show else []) + [enc(r) for r in (refs or [])]
        ref, ref_ids = pipe.prepare_image_latents(images=cond, batch_size=1, generator=gen, device="cuda", dtype=vae.dtype) if cond else (None, None)
        pin = (F.avg_pool2d(keep[None, None].float(), 16) > 0.995).reshape(1, -1, 1)
        noise = torch.randn(x0.shape, generator=gen, device="cuda")
        _, ids = pipe.prepare_latents(batch_size=1, num_latents_channels=dit.config.in_channels // 4, height=h, width=w,
                                      dtype=emb.dtype, device="cuda", generator=gen, latents=None)
        mu = compute_empirical_mu(image_seq_len=x0.shape[1], num_steps=steps)
        t = torch.linspace(1.0, 1 / steps, steps, dtype=torch.float64)
        sig = [float(v) * start for v in np.exp(mu) / (np.exp(mu) + (1 / t - 1))] + [0.0]
        x = (1 - sig[0]) * x0 + sig[0] * noise
        n = x.shape[1]

        def velocity(e):
            inp = x if ref is None else torch.cat([x, ref.float()], 1)
            tid = torch.zeros(1, e.shape[1], 4, device="cuda"); tid[..., 3] = torch.arange(e.shape[1], device="cuda")
            return dit(hidden_states=inp.to(dit.dtype), timestep=torch.full((1,), sig[i], device="cuda", dtype=dit.dtype), guidance=None,
                       encoder_hidden_states=e, txt_ids=tid.long(), img_ids=ids if ref is None else torch.cat([ids, ref_ids], 1),
                       return_dict=False)[0][:, :n].float()

        for i in range(steps):
            v = velocity(emb)
            if neg is not None:
                u = velocity(neg)
                v = u + cfg * (v - u)
            x = x + (sig[i + 1] - sig[i]) * v
            x = torch.where(pin, (1 - sig[i + 1]) * x0 + sig[i + 1] * noise, x)
        z = pipe._unpack_latents_with_ids(x, ids, h // 16, w // 16)
        z = z * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z) + vae.bn.running_mean.view(1, -1, 1, 1).to(z)
        img = vae.decode(pipe._unpatchify_latents(z).to(vae.dtype), return_dict=False)[0][0].float()
        return ((img.permute(1, 2, 0) + 1) * 127.5 + 0.5).clamp(0, 255).byte()


class Imaginer:
    def __init__(self, memory: Memory, K, h: int = 704, w: int = 1280, painter: Painter | None = None, lifter: Lifter | None = None,
                 eye: float = 1.65):
        self.mem, self.K, self.h, self.w = memory, np.asarray(K, dtype=np.float32), h, w
        self.fov_x = float(2 * np.degrees(np.arctan(w / 2 / self.K[0, 0])))
        self.painter, self.lifter, self.eye = painter or Painter(), lifter or Lifter(), eye

    def _layout(self, r, cw, Kt, big, good, scene, seed, tries, hint) -> tuple[torch.Tensor, dict]:
        """Stage 1, half size: decide what is there. Cheap enough to check and try again."""
        h, w = self.h // 2, self.w // 2
        down = lambda x: F.interpolate(x.permute(2, 0, 1)[None], size=(h, w), mode="area")[0].permute(1, 2, 0)
        guess = extend(r, cw, Kt, float(cw[2, 3]) - self.eye) if hint == "extend" else torch.full_like(r["rgb"], 0.5)
        pic = (down(torch.where(r["known"][..., None], r["rgb"], guess)) * 255 + 0.5).clamp(0, 255).byte()
        half = lambda m: F.avg_pool2d(m[None, None].float(), 2)[0, 0]
        hole = half(big & ~r["known"]) > 0
        prompt = (SPREAD if hint == "extend" else INSTRUCTION) + scene
        self.painter.encode([prompt])
        old = torch.where(r["known"], r["depth"], torch.nan)[::2, ::2]
        best = None
        for k in range(tries):
            img = self.painter.paint(pic, _erode(~hole, 1), prompt, seed=seed + 1000 * k)
            g = self.lifter(img, self.fov_x)
            _, fit = align_depth(g["depth"], old, _erode(r["known"][::2, ::2], 2))
            fit["split"] = split_rows(g["depth"], hole, gap=6)
            cost = (fit["resid_pct"] or 0) / 8 + (fit["p90_pct"] or 0) / 40 + fit["split"] / 0.3
            if best is None or cost < best[0]:
                best = (cost, img, fit)
            if cost < 1.0:
                break
        up = F.interpolate(best[1].permute(2, 0, 1)[None].float() / 255, size=(self.h, self.w), mode="bicubic", align_corners=False)
        return up[0].permute(1, 2, 0).clamp(0, 1), {"tries": k + 1, "cost": best[0], "split": best[2]["split"]}

    def look(self, c2w, scene: str, seed: int = 0, state: dict | None = None, tries: int = 3, guide: torch.Tensor | None = None,
             hint: str = "extend", start: float = 0.95, enough: float = 0.02, sharp: float = 0.5, zone=None, zones=None,
             allow_sky: bool = True) -> dict:
        """Make sure the memory covers this view sharply enough; paint only what is missing or too coarse.

        Two stages. Layout: what is there, at half size, or taken from `guide` (f32 HxWx3, a wider plan).
        Detail: the same thing at full size. What memory already holds but too coarsely (the player
        walked up to it) skips the first stage, because memory itself is the half-size plan.
        """
        t0 = time.time()
        r = self.mem.render(c2w, self.K, self.h, self.w, state, allow_sky=allow_sky, zones=zones)
        cw, Kt = self.mem._t(c2w), self.mem._t(self.K)
        # Hairline cracks are the renderer's business. Repainting them would hand settled areas to new pictures.
        bad = ~(r["known"] & (r["sharp"] > sharp))
        big = _dilate(_erode(bad, 5), 9) & bad
        good, unseen = ~big, big & ~r["known"]
        missing, info = float(big.float().mean()), {"tries": 0, "cost": 0.0, "split": 0.0}
        if missing < enough:
            return {"painted": False, "missing": missing, "unseen": float(unseen.float().mean())}
        mem_rgb = fill_holes(r["rgb"], r["known"], r["depth"])
        if guide is None and float(unseen.float().mean()) > 0.005:
            guide, info = self._layout(r, cw, Kt, big, good, scene, seed, tries, hint)
        plan = mem_rgb if guide is None else torch.where(_dilate(unseen, 2)[..., None], guide, mem_rgb)
        prompt = SHARPEN + scene
        self.painter.encode([prompt])
        # Sharpening works from about half size. Where memory is coarser than that, first redraw it at half
        # size from pure noise (the coarse version is still shown, and still sets the broad colours).
        if float((big & r["known"] & (r["sharp"] < 0.35)).float().mean()) > 0.03:
            small = F.interpolate(plan.permute(2, 0, 1)[None], size=(self.h // 2, self.w // 2), mode="area")[0].permute(1, 2, 0)
            keep = F.avg_pool2d((good | (r["sharp"] > 0.35))[None, None].float(), 2)[0, 0] > 0.99
            mid = self.painter.paint((small * 255 + 0.5).clamp(0, 255).byte(), _erode(keep, 1), prompt, seed=seed, start=1.0)
            mid = borrow_colour(mid, small, ~keep, 16)
            mid = F.interpolate(mid.permute(2, 0, 1)[None].float() / 255, size=(self.h, self.w), mode="bicubic", align_corners=False)[0].permute(1, 2, 0).clamp(0, 1)
            plan = torch.where(big[..., None], mid, plan)
        shown = (plan * 255 + 0.5).clamp(0, 255).byte()
        old_ok, best = _erode(r["known"], 3), None
        for k in range(3 if float(unseen.float().mean()) > 0.02 else 1):
            new = borrow_colour(self.painter.paint(shown, _erode(good, 2), prompt, seed=seed + 1000 * k, start=start), plan, big)
            g = self.lifter(new, self.fov_x)
            ruler = ground_scale(g["depth"], Kt, cw, self.eye)
            depth, fit = align_depth(g["depth"], r["depth"], old_ok, ruler)
            err = (fit["resid_pct"] or 0) / 12 + (fit["p90_pct"] or 0) / 60
            if best is None or err < best[0]:
                best = (err, new, g, ruler, depth, fit)
            if err < 1:
                break
        err, new, g, ruler, depth, fit = best
        # Shapes that contradict what is remembered are not stored. The gap stays open for a better view of it.
        trust = err < 1.5
        info["trust"] = trust
        # A surface keeps the shape it was given by the first sharp look. One known only from far away may be
        # corrected by this closer look, within limits; sky stays sky.
        old, coarse = r["depth"], (r["sharp"] < 0.45) & torch.isfinite(r["depth"]) & torch.isfinite(depth)
        w8 = F.avg_pool2d(F.pad(_erode(~(r["known"] & ~coarse), 4)[None, None].float(), (12,) * 4, mode="replicate"), 25, 1)[0, 0]
        ratio = torch.where(coarse, (depth / old.clamp(min=0.05)).clamp(0.75, 1.33), 1.0) if trust else torch.ones_like(old)
        depth = torch.where(r["known"], old * ratio ** w8, depth)
        pts = cw[:3, 3] + torch.where(torch.isfinite(depth), depth, 1e4)[..., None] * (pixel_rays(Kt, self.h, self.w) @ cw[:3, :3].T)
        ghost = ~r["known"] & self.mem.seen_empty(pts, zones=zones)
        k_id = self.mem.add(new, depth, c2w, self.K, _dilate(big, FEATHER) & ~_dilate(ghost, 1) & (r["known"] | trust), scene, state, zone)
        info["ghost"] = float(ghost.float().mean())
        return {"painted": True, "id": k_id, "missing": missing, "unseen": float(unseen.float().mean()), "seconds": time.time() - t0,
                "shown": shown, "new": new, "depth": depth, "normal": g["normal"], "ruler": ruler, **fit, **info}
