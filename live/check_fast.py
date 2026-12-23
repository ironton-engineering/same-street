"""Does the rewritten transformer say the same as EdenLive's own code? Same input, 12 chunks (the window fills after 6)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import torch
from live.gpu import gpu_lock
from live.render import LiveRenderer
from live.walk import MIAMI
R = LiveRenderer()
with gpu_lock(), torch.no_grad():
    R.set_prompt((MIAMI / "scene.txt").read_text()); R.to_gpu(); g = torch.Generator("cuda").manual_seed(1)
    zs = [torch.randn(1, 48, 3, 44, 80, generator=g, device="cuda") for _ in range(12)]; cs = [torch.nn.functional.normalize(torch.randn(1, 1024, 3, 30, 52, generator=g, device="cuda"), dim=1) for _ in range(12)]
    def go(**k):
        for a, v in k.items(): setattr(R, a, v)
        R.fast = None; R.begin(); r = [R.step(z, c).cpu() for z, c in zip(zs, cs)]; R.fast = R.cache = None; torch.cuda.empty_cache(); return r
    for commit in ("clean", "step"):
        ref = go(quick=False, commit=commit)
        for comp in (False, True):
            new = go(quick=True, compile=comp, commit=commit)
            print(commit, "compiled" if comp else "plain", "difference per chunk (output spread is %.2f):" % float(ref[-1].std()), [round(float((a - b).pow(2).mean().sqrt()), 3) for a, b in zip(ref, new)], flush=True)
