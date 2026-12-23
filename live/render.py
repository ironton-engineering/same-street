"""Live renderer: turns pictures of the memory into finished video, a few frames at a time.

EdenLive 5B, one denoising step per chunk, started from the memory's own latents instead of pure noise.
A chunk is `chunk` latents; the first makes 1 + 4*(chunk-1) frames, every later one 4*chunk.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "neural/third_party/EdenLive")]
from edenlive.core.types import RuntimeContext  # noqa: E402
from edenlive.models.adapters.wan22_diffusers import wan_ops  # noqa: E402
from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter  # noqa: E402
from edenlive.models.adapters.wan22_diffusers.channel_concat import enable_wan_channel_concat  # noqa: E402
from edenlive.models.proxy_dino import create_checkpoint_dinov3_encoder, encode_proxy_dino  # noqa: E402
from live.fast_dit import FastDiT  # noqa: E402
from live.tae import TAE  # noqa: E402

WEIGHTS = ROOT / "neural/weights/EdenLive"
PROMPTS = ROOT / "live/out/live_prompts"


@torch.no_grad()
def encode_prompt(text: str, device="cuda") -> torch.Tensor:
    """Prompt -> 1 512 4096. Kept on disk, so the 11 GB text encoder is only loaded for text it hasn't seen."""
    f = PROMPTS / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".pt")
    if not f.exists():
        from diffusers import WanPipeline
        from transformers import AutoTokenizer, UMT5EncoderModel
        te = UMT5EncoderModel.from_pretrained(WEIGHTS / "umt5/text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
        me = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(WEIGHTS / "umt5/tokenizer"), text_encoder=te, _execution_device=device)
        e = WanPipeline._get_t5_prompt_embeds(me, prompt=[text], max_sequence_length=512, device=device, dtype=torch.bfloat16)
        PROMPTS.mkdir(parents=True, exist_ok=True)
        torch.save(e.cpu(), f)
        del te, me
        torch.cuda.empty_cache()
    return torch.load(f).to(device)


def ctrl_fit(ctrl, z):
    return (ctrl if ctrl.shape[-2:] == z.shape[-2:] else torch.nn.functional.interpolate(ctrl.float(), size=z.shape[2:], mode="trilinear")).to(torch.bfloat16)


def level_map(masks, base: float, first: bool) -> torch.Tensor:
    """[(mask n H W, level)] -> noise level per patch, n' H/32 W/32. The highest wins; a mask counts from a tenth of a patch."""
    n, h, w = masks[0][0].shape
    out = torch.full(((n + 3) // 4, h // 32, w // 32), base, device=masks[0][0].device)
    for m, v in masks:
        m = torch.nn.functional.avg_pool2d(m[:, None].float(), 32)[:, 0]
        m = torch.cat([m[:1], m[1:].unflatten(0, (-1, 4)).amax(1)]) if first else m.unflatten(0, (-1, 4)).amax(1)
        out = torch.where(m > .1, out.clamp(min=v), out)
    return out


class LiveRenderer:
    codec = "small"             # or "full", set before `to_gpu`: the full Wan autoencoder, live/codec.py

    def __init__(self, chunk: int = 3, window: int = 18, sink: int = 6, start=625.0, seed: int = 0, commit: str = "step", fast: bool = True):
        """Reads the weights into RAM; `.to_gpu()` moves them over, so the GPU lock can be taken in between.

        commit: "clean" runs the model again on the finished chunk before remembering it, as it was trained;
                "step" remembers what the denoising step already computed, which costs nothing.
        """
        self.n, self.window, self.sink, self.seed, self.commit, self.quick = chunk, window, sink, seed, commit, fast
        self.sig = [t / 1000 for t in (start if isinstance(start, (list, tuple)) else [start])]   # one entry per denoising step
        from diffusers import WanTransformer3DModel
        self.dit = Wan22DiffusersAdapter._load_widened_transformer(WanTransformer3DModel, WEIGHTS / "dit-5b", torch.bfloat16)
        enable_wan_channel_concat(self.dit, 1024, condition_rmsnorm=isinstance(getattr(self.dit.patch_embedding, "condition_norm", None), torch.nn.Module))
        wan_ops.patch_wan_transformer_forward(self.dit)
        self.fast = None
        self.dino = create_checkpoint_dinov3_encoder(str(WEIGHTS / "vision-encoder/backbone"), str(WEIGHTS / "vision-encoder/projection.safetensors"))
        self.t: dict[str, list[float]] = {}
        self.anchor = None          # (colours n 3 h w, weight n 1 h w, how): what the next chunk's colours should be, one per latent
        self.bias = None

    def to_gpu(self):
        self.dit.to("cuda", torch.bfloat16).requires_grad_(False)
        self.dino.to("cuda")
        c = Path(__file__).resolve().parent / "colour.pt"
        self.colour = {k: v.to("cuda") for k, v in torch.load(c).items()} if c.exists() else None
        if self.codec == "full":
            from live.codec import Full
            self.tae = Full(); self.look = self.tae.another()
        else:
            self.tae, self.look = TAE(), TAE()  # the second one encodes stored pictures without disturbing the walk
        return self

    def set_prompt(self, text: str):
        self.text = encode_prompt(text)
        if self.fast:
            self.fast.set_text(self.text)

    def begin(self, first_z: torch.Tensor | None = None):
        """Start a new walk. `first_z` is the clean latent of the very first frame, if a better one than ours exists."""
        self.tae.reset()
        self.first_z, self.at = first_z, 0
        self.gen = torch.Generator("cuda").manual_seed(self.seed)
        self.cache = None
        if self.quick:
            if self.fast is None or (self.fast.n, self.fast.window, self.fast.sink) != (self.n, self.window, self.sink):
                self.fast = FastDiT(self.dit, self.n, self.window, self.sink, self.compile)
                self.fast.set_text(self.text)
            self.fast.begin()
            return
        self.fast = None
        self.ctx = RuntimeContext(device=torch.device("cuda"), dtype=torch.bfloat16)
        self.ctx.cache["kv_cache"] = {"enabled": True, "chunk_size": self.n,
                                      "context": {"max_latent_frames": self.window, "sink_latent_frames": self.sink, "rope_mode": "fixed_window"}}

    def mark(self):
        """Remember this moment, so the next chunk can be drawn again with `back`. Costs nothing: only the counters and small states."""
        t = self.tae
        return self.at, self.fast.done if self.fast else None, (dict(t._enc), dict(t._dec), t._enc_first, t._dec_first, t._last), self.first_z

    def back(self, m):
        """Undo the one chunk drawn since `mark`. Its place in the model's memory is simply written over."""
        assert self.fast and self.at - m[0] == self.n, "only the last chunk can be undone"
        self.at, self.fast.done, t, self.first_z = *m[:2], self.tae, m[3]
        t._enc, t._dec, t._enc_first, t._dec_first, t._last = dict(m[2][0]), dict(m[2][1]), *m[2][2:]

    def _tick(self, name, t):
        if self.timed:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.t.setdefault(name, []).append(now - t)
        return now

    timed, compile = False, True
    let_go = None      # noise level from which a patch no longer gets the control picture, which shows the same smear as memory

    def control(self, rgb: torch.Tensor, every: int = 4) -> torch.Tensor:
        """One DINO map per latent, from the last picture of each group of `every`. rgb f32 n H W 3."""
        pick = torch.arange(0, len(rgb), every) if self.at == 0 else torch.arange(every - 1, len(rgb), every)
        f = encode_proxy_dino(self.dino, rgb[pick].permute(0, 3, 1, 2), image_size=(480, 832), projection_autocast=True)
        f = f.squeeze(2).permute(1, 0, 2, 3)[None]
        return f

    def _forward(self, z, t, ctrl, keep):
        if self.fast:
            return self.fast(z, t, ctrl, keep)
        h, w = z.shape[-2:]
        per = h * w // 4
        if self.cache is None:
            self.cache = wan_ops.allocate_wan_kv_cache(self.dit, 1, self.window * per, dtype=torch.bfloat16, device=z.device)
            for c in self.cache:   # plain counters: on the GPU each read would stall it, 30 layers a pass
                c["global_end_index"], c["local_end_index"] = c["global_end_index"].cpu(), c["local_end_index"].cpu()
        x = torch.cat([z.to(torch.bfloat16), ctrl], 1)
        return self.dit(hidden_states=x, timestep=t, encoder_hidden_states=self.text, kv_cache=self.cache, current_start=self.at * per,
                        max_attention_tokens=self.window * per, sink_attention_tokens=self.sink * per, cache_update=keep,
                        eden_runtime_context=self.ctx, return_dict=False)[0].float()

    @torch.no_grad()
    def step(self, z_mem: torch.Tensor, ctrl: torch.Tensor, level: torch.Tensor | None = None) -> torch.Tensor:
        """Memory latents 1 48 n h w + control -> finished latents, and remember them.

        `level` (n h/2 w/2, 0..1) gives every patch its own noise level instead of one for all: high where the model
        should invent (people, holes), low where it should keep what memory holds. With several denoising steps, a patch
        that starts low waits untouched until the schedule has come down to its level, then joins in.
        """
        if level is not None:
            return self._step_by_patch(z_mem, ctrl_fit(ctrl, z_mem), level)
        ctrl = ctrl_fit(ctrl, z_mem)
        n = z_mem.shape[2]
        t0, out = time.perf_counter(), z_mem
        for k, sig in enumerate(self.sig):
            t = torch.full((1, n), sig * 1000, device="cuda")
            x = (1 - sig) * out + sig * torch.randn(z_mem.shape, generator=self.gen, device="cuda")
            if self.at == 0:
                clean = z_mem[:, :, :1] if self.first_z is None else self.first_z.to(z_mem)
                x[:, :, :1], t[:, 0] = clean, 0
            out = x - sig * self._forward(x, t if self.at == 0 else t[:, 0], ctrl, keep=self.commit == "step" and k == len(self.sig) - 1)
            if k == 0 or self.anchor is not None and self.anchor[2] == "broad":
                out = self._true(out)
            if self.at == 0:
                out[:, :, :1] = clean
        t0 = self._tick("denoise", t0)
        if self.commit == "clean":
            self._forward(out, torch.zeros(1, device="cuda"), ctrl, keep=True)
            self._tick("commit", t0)
        self.at += n
        return out

    def _colours(self, z):
        read = self.colour["read"]
        return torch.einsum("cnhw,cd->ndhw", z[0].float(), read[:48]) + read[48][None, :, None, None]

    def learn(self, z, frames):
        """How far the colours read from a finished chunk are off from its pictures, so `_true` can allow for it."""
        if self.colour is not None:
            off = frames[-8:, ::8, ::8].float().mean((0, 1, 2)) / 255 - self._colours(z).mean((0, 2, 3))
            self.bias = off if self.bias is None else 0.7 * self.bias + 0.3 * off

    def _true(self, z, broad: int = 9, most: float = 0.2):
        """Push the colours of a half finished chunk towards `anchor`. The model copies its own last frames, so without
        this a road gets a little whiter with every chunk. "all": one shift for the whole picture, the middle one of all differences,
        so a car that wasn't painted doesn't count. "broad": a shift that changes slowly across the picture (looks overdone)."""
        if self.anchor is None or self.colour is None:
            return z
        want, w, how = self.anchor
        push, now = self.colour["push"], self._colours(z)
        if self.bias is not None:
            now = now + self.bias[None, :, None, None]
        if how == "all":
            sure = w[:, 0] > 0.5
            if float(sure.float().mean()) < 0.1:
                return z
            d = (want - now).permute(0, 2, 3, 1)[sure].median(0).values
            self.off = float(d.abs().mean())
            return z + ((0.8 * d).clamp(-0.1, 0.1) @ push)[None, :, None, None, None].to(z.dtype)
        soft = lambda x: torch.nn.functional.avg_pool2d(torch.nn.functional.avg_pool2d(x, 2 * broad + 1, 1, broad), 2 * broad + 1, 1, broad)
        have = soft(w)
        d = soft((want - now) * w) / have.clamp(min=1e-3) * (have * 4).clamp(0, 1)
        self.off = float((d.abs().mean(1) * w[:, 0]).sum() / w.sum().clamp(min=1))
        return z + torch.einsum("ndhw,dc->cnhw", d.clamp(-most, most), push)[None].to(z.dtype)

    def _step_by_patch(self, z, ctrl, level):
        noise = lambda: torch.randn(z.shape, generator=self.gen, device=z.device)
        wide = lambda v: v.repeat_interleave(2, 1).repeat_interleave(2, 2)[None, None]
        level = level.clone()
        if self.at == 0:
            level[0] = 0
            if self.first_z is not None:
                z = torch.cat([self.first_z.to(z), z[:, :, 1:]], 2)
        if self.let_go is not None:
            ctrl = ctrl * (wide(level) < self.let_go).to(ctrl.dtype)
        t0, now = time.perf_counter(), level
        x = (1 - wide(now)) * z + wide(now) * noise()
        for k in range(len(self.sig)):
            last = k == len(self.sig) - 1
            guess = x - wide(now) * self._forward(x, now.reshape(1, -1) * 1000, ctrl, keep=last and self.commit == "step")
            if k == 0 or self.anchor is not None and self.anchor[2] == "broad":       # early, so the last pass and the model's own memory agree with it
                guess = self._true(guess)
            if last:
                break
            to = level.clamp(max=self.sig[k + 1])
            x = torch.where(wide(to < now), (1 - wide(to)) * guess + wide(to) * noise(), x)
            now = to
        t0 = self._tick("denoise", t0)
        if self.commit == "clean":
            self._forward(guess, torch.zeros(1, device=z.device), ctrl, keep=True)
            self._tick("commit", t0)
        self.at += z.shape[2]
        return guess

    @torch.no_grad()
    def show(self, pictures: torch.Tensor):
        """Put clean stored pictures where the model keeps the start of the walk, so it has real detail to copy from.

        pictures f32 0..1, one per latent of the fixed start (`sink`), H W 3. Untrained use: the model isn't told where they
        were taken. Call after the first chunk, and again when the nearest pictures change.
        """
        assert self.fast and self.at >= self.sink and len(pictures) == self.sink
        zs, cs = [], []
        for i, p in enumerate(pictures):
            z = self.look.encode_still(p, moving=i > 0)
            zs.append(z)
            cs.append(encode_proxy_dino(self.dino, p.permute(2, 0, 1)[None], image_size=(480, 832), projection_autocast=True).squeeze(2)[:, :, None])
        self.fast.put(torch.cat(zs, 2), ctrl_fit(torch.cat(cs, 2), torch.cat(zs, 2)))

    @torch.no_grad()
    def chunk(self, rgb: torch.Tensor, ahead: torch.Tensor | None = None, masks=None) -> torch.Tensor:
        """Memory pictures f32 0..1 n H W 3, holes already filled -> finished frames u8 n H W 3.

        `ahead`: the memory at the next 3 expected poses. It only steadies the encoder and is never shown.
        `masks`: [(mask n H W, noise level)] for places the model should make up more freely, such as people and holes.
        """
        assert len(rgb) == 4 * self.n - (3 if self.at == 0 else 0)
        t = time.perf_counter()
        z = self.tae.encode(rgb, ahead); t = self._tick("encode", t)
        c = self.control(rgb); t = self._tick("control", t)
        z = self.step(z, c, None if masks is None else level_map(masks, self.sig[-1], self.at == 0)); t = time.perf_counter()
        out = self.tae.decode(z); self._tick("decode", t)
        return out

    @torch.no_grad()
    def draw(self, guides: torch.Tensor, first: torch.Tensor | None = None) -> torch.Tensor:
        """Every pixel from noise; memory is only looked at, never copied. `sig` has to start at 1.

        guides f32 0..1, n H W 3, any size: memory at the LAST frame of each group of 4, one per latent. The first chunk's
        first guide is the very first frame, and `first` (704 1280 3) is that frame at full size. -> frames u8 as `chunk`.
        """
        assert self.sig[0] == 1 and len(guides) == self.n and (self.at > 0 or first is not None)
        t = time.perf_counter()
        if self.at == 0:
            self.first_z = self.look.encode_still(first, moving=False)
        c = self.control(guides, 1); t = self._tick("control", t)
        z = self.step(torch.zeros(1, 48, self.n, 44, 80, device="cuda"), c); t = time.perf_counter()
        out = self.tae.decode(z); self._tick("decode", t)
        return out
