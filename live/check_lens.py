"""The camera look next to real clips, in numbers and side by side.  python live/check_lens.py <run made with filmed=0> [frame ...]   (processor only)"""
import glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cv2, numpy as np, torch
from eval.capture import Capture
from live.lens import Lens
def st(x):
    x = x.astype(np.float32) / 255; l = x.mean(-1); s = (x.max(-1) - x.min(-1)) / np.maximum(x.max(-1), 1e-3); return [float(v) for v in (np.median(l), np.percentile(l, 5), np.percentile(l, 95), l.std(), s.mean(), cv2.Laplacian((l * 255).astype(np.uint8), cv2.CV_32F).std() / 255)]
real = []
for f in sorted(glob.glob(str(ROOT / "eval/reference/*.mp4"))):
    c = cv2.VideoCapture(f); c.set(cv2.CAP_PROP_POS_FRAMES, 40); ok, x = c.read()
    if ok: real.append(cv2.resize(x, (1280, 704), interpolation=cv2.INTER_AREA)[..., ::-1])
a = Capture.load(sys.argv[1]); at = [int(v) for v in sys.argv[2:]] or list(range(40, len(a.frames), len(a.frames) // 6))[:6]; new = []
for i in at: L = Lens(); new.append(L(torch.from_numpy(a.frames[i][None].copy()))[0].numpy())
print("middle dark bright spread colour sharp"); [print(n, np.round(v, 3)) for n, v in (("real 25%", np.percentile([st(x) for x in real], 25, 0)), ("real    ", np.median([st(x) for x in real], 0)), ("real 75%", np.percentile([st(x) for x in real], 75, 0)), ("before  ", np.median([st(a.frames[i]) for i in at], 0)), ("after   ", np.median([st(x) for x in new], 0)))]
small = lambda x: cv2.resize(x, (640, 352), interpolation=cv2.INTER_AREA)
cv2.imwrite(str(ROOT / "live/out/lens.jpg"), np.vstack([np.hstack([small(x) for x in q]) for q in (real[2::len(real) // 3][:3], new[:3], new[3:6])])[..., ::-1])
