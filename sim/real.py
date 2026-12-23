"""How much do the simulated scenes look like filmed streets? Share of each picture whose patches are further from real footage than 95% of patches in real clips are (DINOv2, eval/metrics.py). Real clips score 5%.
CUDA_VISIBLE_DEVICES= neural/.venv/bin/python sim/real.py <picture> ...        runs on the processor"""
import glob, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from eval.metrics import Realism
OWN = "dubai_naif_00179 shanghai_00179 bristol_00268".split()                         # the three videos the scenes are modelled after: kept out of the bank, they set the mark
def frames(p, k):
    v = cv2.VideoCapture(p); n = int(v.get(7)); out = []
    for i in np.linspace(0, n - 2, k).astype(int): v.set(1, i); ok, x = v.read(); out += [cv2.cvtColor(x, cv2.COLOR_BGR2RGB)] if ok else []
    return out
net = Realism(); clips = [c for c in sorted(glob.glob("eval/reference/*.mp4")) if not any(o in c for o in OWN)]
bank = torch.cat([net.patches(f).reshape(-1, 1536) for c in clips for f in frames(c, 3)]); real = {o: torch.stack([net.far(net.patches(f), bank) for f in frames(f"eval/reference/{o}.mp4", 5)]) for o in OWN}
mark = torch.quantile(torch.cat([r.flatten() for r in real.values()]), 0.95).item(); print(f"{len(clips)} real clips in the bank, mark {mark:.3f}")
for o, r in real.items(): print(f"{o:40s} real   {100 * (r > mark).float().mean():5.1f}% strange, mean distance {r.mean():.3f}")
for p in sys.argv[1:]: d = net.far(net.patches(cv2.cvtColor(cv2.resize(cv2.imread(p), (1120, 616), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)), bank); print(f"{'/'.join(p.split('/')[-2:]):40s} sim    {100 * (d > mark).float().mean():5.1f}% strange, mean distance {d.mean():.3f}")
