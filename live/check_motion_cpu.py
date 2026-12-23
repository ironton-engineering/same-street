"""Do steady movements stay steady through the small encoder and decoder? Processor only: CUDA_VISIBLE_DEVICES="" python live/check_motion_cpu.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, torch
from live.tae import TAE
flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); im = cv2.resize(cv2.imread(str(ROOT / "live/out/miami/day_clean.png"))[..., ::-1].copy(), (1600, 880), interpolation=cv2.INTER_AREA); H, W = 352, 640
def steps(x, drop=5):
    a = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in x]; s = np.array([np.median(-flow.calc(p, q, None)[40:-40, 60:-60, 0]) for p, q in zip(a[:-1], a[1:])])[drop - 1:]; return " ".join(f"{np.median(s[k::4]):5.2f}" for k in range(4)) + f"   mean {s.mean():.2f}"
T = TAE("cpu", torch.float32)
for px in (3, 8):
    v = np.stack([im[300:300 + H, px * j:px * j + W] for j in range(45)]); f = torch.from_numpy(v).float() / 255
    print(f"slide of {px} px a frame, steps into frames 1 2 3 4 of each group:\n  input            {steps(v[:41])}")
    T.reset(); z = T.encode(f[:41], f[41:44]); T.reset(); print(f"  through both     {steps(T.decode(z).numpy())}")
    keep, T.fix = T.fix, None; T.reset(); z = T.encode(f[:41], f[41:44]); T.reset(); print(f"  without tae_fix  {steps(T.decode(z).numpy())}"); T.fix = keep
