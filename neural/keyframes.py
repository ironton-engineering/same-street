"""Generate photographic keyframes from the engine's clay view, continuing whatever memory already shows.

FLUX.2 Klein 9B + EdenLive's coarse-to-fine LoRA turns a clay frame into a photograph with the same
layout. Where the memory already covers part of the view, those latents are pinned at every denoising
step, so the model only invents what has never been seen and has to match what has.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL = HERE / "weights/EdenLive/flux-c2f"
EMB_CACHE = HERE / "weights/prompt_cache"
EDIT = ("Convert the coarse 3D proxy image into a detailed fine image while preserving "
        "the camera, layout, object positions, rough scale, and scene structure.")


def scene_caption(bundle: dict, captions: dict[int, str], style: str, max_items: int = 10, min_frac: float = 0.002) -> str:
    """Describe what is visible, largest first, from the engine's own instance captions."""
    ids, n = torch.unique(bundle["instance_id"], return_counts=True)
    order = torch.argsort(n, descending=True)
    total, out = bundle["instance_id"].numel(), []
    for i in order.tolist():
        iid = int(ids[i])
        if iid in captions and n[i] / total >= min_frac and captions[iid] not in out:
            out.append(captions[iid])
        if len(out) >= max_items:
            break
    return f"{style} " + " ".join(c.rstrip(".") + "." for c in out)


class Keyframer:
    def __init__(self, lora: bool = True):
        self.lora = lora
        self.pipe = None

    # -- prompts: the 8B text encoder and the 9B transformer do not fit on the card together
    def encode(self, prompts: list[str]) -> None:
        EMB_CACHE.mkdir(parents=True, exist_ok=True)
        todo = [p for p in dict.fromkeys([*prompts, ""]) if not self._path(p).exists()]
        if not todo:
            return
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(MODEL, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        pipe.text_encoder.to("cuda")
        with torch.no_grad():
            for p in todo:
                emb, _ = pipe.encode_prompt(prompt=p, device="cuda", num_images_per_prompt=1, max_sequence_length=512)
                torch.save(emb.cpu(), self._path(p))
        del pipe
        torch.cuda.empty_cache()

    @staticmethod
    def _path(p: str) -> Path:
        return EMB_CACHE / (hashlib.sha1(p.encode()).hexdigest() + ".pt")

    def _load(self):
        if self.pipe is None:
            from diffusers import Flux2KleinPipeline
            self.pipe = Flux2KleinPipeline.from_pretrained(MODEL, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16)
            if self.lora:
                self.pipe.load_lora_weights(str(MODEL), weight_name="c2f_lora.safetensors")
                self.pipe.fuse_lora()
            self.pipe.to("cuda")
            self.pipe.set_progress_bar_config(disable=True)
        return self.pipe

    @torch.no_grad()
    def generate(self, guide: torch.Tensor, prompt: str, known: torch.Tensor | None = None,
                 known_mask: torch.Tensor | None = None, seed: int = 0, steps: int = 28, cfg: float = 4.0,
                 refs: list[Image.Image] | None = None) -> torch.Tensor:
        """guide: u8 HxWx3 clay (or clay + memory). known/known_mask: pinned picture and bool mask."""
        pipe = self._load()
        h, w = guide.shape[:2]
        gen = torch.Generator("cuda").manual_seed(seed)
        full = f"{EDIT} Scene: {prompt}"
        emb = torch.load(self._path(full)).to("cuda")
        neg = torch.load(self._path("")).to("cuda")
        cb = None
        if known_mask is not None and bool(known_mask.any()):
            img = known.permute(2, 0, 1)[None].float().to("cuda") / 127.5 - 1
            x0, _ = pipe.prepare_image_latents(images=[img.to(pipe.vae.dtype)], batch_size=1, generator=gen,
                                               device="cuda", dtype=pipe.vae.dtype)
            frac = torch.nn.functional.avg_pool2d(known_mask[None, None].float(), 16)
            keep = (frac > 0.98).reshape(1, -1, 1)
            noise = torch.randn(x0.shape, generator=gen, device="cuda", dtype=torch.float32)

            def cb(p, i, t, kw):
                s = float(p.scheduler.sigmas[i + 1])
                lat = kw["latents"]
                return {"latents": torch.where(keep, ((1 - s) * x0.float() + s * noise).to(lat.dtype), lat)}
        out = pipe(image=[Image.fromarray(guide.cpu().numpy())] + (refs or []), prompt_embeds=emb,
                   negative_prompt_embeds=neg, height=h, width=w, num_inference_steps=steps, guidance_scale=cfg,
                   generator=gen, callback_on_step_end=cb).images[0]
        return torch.from_numpy(np.asarray(out).copy()).to("cuda")

    @staticmethod
    def full_prompt(prompt: str) -> str:
        return f"{EDIT} Scene: {prompt}"
