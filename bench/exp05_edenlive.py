"""Live renderer candidate 1: EdenLive 5B, four steps, fed a re-render of the memory."""
import json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch, imageio.v2 as imageio
from PIL import Image
from neural.memory import Memory, look_pose, fill_holes
OUT = ROOT / "bench/out/exp05"; OUT.mkdir(parents=True, exist_ok=True)
H, W = 704, 1280
STREET = ("Tram Street in a small northern English mill town: a wide wet asphalt street with tram tracks, dark red brick "
          "terraces and shopfronts, yorkstone pavements, overhead tram wires, heavy overcast sky, light drizzle. Unedited documentary footage, first-person walking view.")
def path(t):   # t 0..1: look right, walk forward, look back left
    yaw = 90 - 30 * min(1, t / .4) if t < .7 else 60 + 25 * (t - .7) / .3
    fwd = max(0, t - .3) / .7 * 2.5
    return look_pose((0.5 * fwd, 0.8 * fwd, 1.65), yaw)
if "prep" in sys.argv:
    m = Memory.load(ROOT / "bench/out/mem_two"); K = m.frames[0].K
    n = 117; d = OUT / "case"; d.mkdir(exist_ok=True)
    known, src = [], []
    with imageio.get_writer(d / "recording.mp4", fps=24, codec="libx264", quality=9, macro_block_size=None) as wr:
        for i in range(n):
            r = m.render(path(i / (n - 1)), K, H, W)
            wr.append_data((fill_holes(r["rgb"], r["known"], r["depth"]) * 255).clamp(0, 255).byte().cpu().numpy())
            known.append(r["known"].cpu().numpy()); src.append(r["src"].cpu().numpy().astype(np.int8))
    np.savez_compressed(d / "masks.npz", known=np.stack(known), src=np.stack(src))
    Image.fromarray(m.frames[0].rgb.cpu().numpy()).save(d / "cover.png")
    (d / "prompts.json").write_text(json.dumps({"staticPrompt": STREET, "dynamicPrompts": []}))
    (OUT / "manifest.csv").write_text("id,proxy_video,first_frame\ncase,case/recording.mp4,case/cover.png\n")
if "run" in sys.argv:   # official BF16 path, text encoder parked on the CPU after use, VAE decode after the DiT is parked
    import time
    ED = ROOT / "neural/third_party/EdenLive"; sys.path.insert(0, str(ED)); os.chdir(ED)
    from edenlive.core.config import apply_overrides, load_config
    from edenlive.inference.offline import run_offline_inference
    from edenlive.models.adapters.wan22_diffusers.adapter import Wan22DiffusersAdapter as A
    enc, dec = A.encode_prompts, A.decode_video_latents
    T = {}
    def encode(self, *a, **k):
        self.load_components(a[1] if len(a) > 1 else k.get("runtime_context"))
        te = self.components["text_encoder"]; te.to(self.device)
        out = enc(self, *a, **k); te.to("cpu"); torch.cuda.empty_cache()
        torch.cuda.synchronize(); T["start"] = time.time(); torch.cuda.reset_peak_memory_stats()
        return out
    def decode(self, z, *a, **k):
        torch.cuda.synchronize(); s = time.time() - T["start"]
        n = z.shape[2]
        print(f"DiT+conditions {s:.1f}s for {n} latents = {n * 4 / s:.1f} fps, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        self.components["transformer"].to("cpu")
        if self.components.get("proxy_dino") is not None and hasattr(self.components["proxy_dino"], "to"): self.components["proxy_dino"].to("cpu")
        torch.cuda.empty_cache(); t = time.time()
        out = dec(self, z, *a, **k); torch.cuda.synchronize(); print(f"VAE decode {time.time() - t:.1f}s", flush=True)
        return out
    A.encode_prompts, A.decode_video_latents = encode, decode
    # START < 1000: begin each chunk from the memory's own latents, noised to that timestep, not from pure noise.
    start = float(os.environ.get("START", 1000)); steps = [t for t in (1000, 937.5, 833.3333333333, 625) if t <= start]
    tag = f"start{start:.0f}"
    if start < 1000:
        gen_lat = A.prepare_generation_latents
        def from_memory(self, *a, **k):
            noise = gen_lat(self, *a, **k)
            fr = np.stack([f for f in imageio.get_reader(OUT / "case/recording.mp4")])
            x = torch.from_numpy(fr).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
            z = self._encode_pixel_video_latents(x, output_dtype=torch.float32); torch.cuda.empty_cache()
            s = steps[0] / 1000
            return ((1 - s) * z + s * noise.float()).to(noise.dtype)
        A.prepare_generation_latents = from_memory
    cfg = apply_overrides(load_config("edenlive/configs/wan22_5b_720p_few_step.yaml"), [
        f"data.dataset.params.path={OUT}/manifest.csv", f"data.dataset.params.root={OUT}", f"inference.output_dir={OUT}/{tag}", f"inference.num_inference_steps={len(steps)}", f"inference.scheduler.timesteps={json.dumps(steps)}",
        *[a for a in sys.argv[1:] if "=" in a]])
    run_offline_inference(cfg)
if "score" in sys.argv:   # does the output keep what only the memory knows? split by where the content came from
    import lpips
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda()
    m = np.load(OUT / "case/masks.npz"); known, src = m["known"], m["src"]
    rd = lambda p: np.stack([f for f in imageio.get_reader(p)])
    ref = rd(OUT / "case/recording.mp4")
    import torch.nn.functional as F
    for p in sorted(OUT.glob("*/save/inference/base/case.mp4")):
        out = rd(p); acc = {0: [], 1: []}
        for i in range(12, len(ref), 8):
            a, b = (torch.from_numpy(x[i]).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1 for x in (ref, out))
            lp = net(a, b)[0, 0]; low = (F.avg_pool2d(a, 16) - F.avg_pool2d(b, 16)).abs().mean(1)[0] * 127.5
            for s in (0, 1):
                k = torch.from_numpy(known[i] & (src[i] == s)).cuda()
                if k.float().mean() < .03: continue
                kl = F.avg_pool2d(k[None, None].float(), 16)[0, 0] > .95
                acc[s].append((float(lp[k].mean()), float(low[kl].mean())))
        print(p.parts[-5], *[f"| {n}: LPIPS {np.mean([x[0] for x in acc[s]]):.3f} colour error {np.mean([x[1] for x in acc[s]]):.1f}/255" for s, n in ((0, "in first frame"), (1, "memory only"))], flush=True)
