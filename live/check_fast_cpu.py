"""Is the gap between fast_dit.py and EdenLive's own code only 16-bit rounding? All 30 layers on the processor, small picture, 32-bit against 16-bit."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from live.render import WEIGHTS, RuntimeContext, Wan22DiffusersAdapter, enable_wan_channel_concat, wan_ops
from live.fast_dit import FastDiT
from diffusers import WanTransformer3DModel
N, WIN, SINK, H, W = 2, 8, 2, 8, 12; per = H * W // 4
g = torch.Generator().manual_seed(0); rn = lambda *s: torch.randn(*s, generator=g)
zs, cs, text = [rn(1, 48, N, H, W) for _ in range(9)], [torch.nn.functional.normalize(rn(1, 1024, N, H, W), dim=1) for _ in range(9)], rn(1, 64, 4096) * .1
def run(dtype):
    d = Wan22DiffusersAdapter._load_widened_transformer(WanTransformer3DModel, WEIGHTS / "dit-5b", torch.float32)
    enable_wan_channel_concat(d, 1024, condition_rmsnorm=isinstance(getattr(d.patch_embedding, "condition_norm", None), torch.nn.Module)); wan_ops.patch_wan_transformer_forward(d); d = d.to(dtype)
    ctx = RuntimeContext(device=torch.device("cpu"), dtype=dtype); ctx.cache["kv_cache"] = {"enabled": True, "chunk_size": N, "context": {"max_latent_frames": WIN, "sink_latent_frames": SINK, "rope_mode": "fixed_window"}}
    cache = wan_ops.allocate_wan_kv_cache(d, 1, WIN * per, dtype=dtype, device=torch.device("cpu")); f = FastDiT(d, N, WIN, SINK, compile=False); f.set_text(text.to(dtype)); f.begin(); a, b = [], []
    for i, (z, c) in enumerate(zip(zs, cs)):
        t = torch.tensor([[0., 400.]]) if i == 0 else torch.tensor([400.])
        a.append(d(hidden_states=torch.cat([z, c], 1).to(dtype), timestep=t, encoder_hidden_states=text.to(dtype), kv_cache=cache, current_start=i * N * per, max_attention_tokens=WIN * per, sink_attention_tokens=SINK * per, cache_update=True, eden_runtime_context=ctx, return_dict=False)[0].float())
        b.append(f(z, t, c, True))
    return a, b
rms = lambda x, y: float((x - y).pow(2).mean().sqrt())
with torch.no_grad():
    a32, b32 = run(torch.float32); a16, b16 = run(torch.bfloat16)
print("output spread", round(float(a32[-1].std()), 3))
for n, x, y in (("32-bit: mine vs EdenLive", b32, a32), ("16-bit: mine vs EdenLive", b16, a16), ("EdenLive 16-bit vs its own 32-bit", a16, a32), ("mine 16-bit vs EdenLive 32-bit", b16, a32)): print(f"{n:36s}", ["%.1e" % rms(p, q) for p, q in zip(x, y)])
