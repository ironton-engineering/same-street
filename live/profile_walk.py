"""Where does the time of one chunk go, for a new place and for storing it?  python live/profile_walk.py [street]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from live.gpu import gpu_lock
from live.render import LiveRenderer
from neural.film import Recall, Walker
from neural.lift import Lifter
from neural.memory import Memory, look_pose
street = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "live/out/streets/day"); R = LiveRenderer(chunk=2, window=8, sink=2, start=[1000., 625.])
def clock(f, k=8):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1000
with gpu_lock(), torch.no_grad():
    R.set_prompt((street / "scene.txt").read_text().strip() + " Unedited documentary video, first-person walking view."); R.to_gpu(); hint = Memory.load(street / "mem"); rec = Recall(hint, Lifter(), hint.frames[0].K); W = Walker(R, rec, ""); R.begin()
    d = look_pose((0, 0, 0), 58)[:2, 2]; at = lambda j: look_pose((d[0] * j * 1.4 / 24, -20 + d[1] * j * 1.4 / 24, 1.65), 58); i = 0
    for k in range(12): m = 8 - (3 if k == 0 else 0); o, _ = W.step([at(i + q) for q in range(m)], [at(i + m + q) for q in range(3)]); i += m
    p = at(i + 4); g = rec.guide(p); g8 = torch.stack([torch.nn.functional.interpolate(g["rgb"].permute(2, 0, 1)[None], (480, 832))[0].permute(1, 2, 0)] * 2); R.sig = [1.0, .625]
    print(f"{len(rec.film.frames)} stored frames")
    print(f"guide 704x1280 {clock(lambda: rec.guide(p)):.0f} ms, 480x832 {clock(lambda: rec.guide(p, 480, 832)):.0f} ms; film part alone {clock(lambda: rec.guide(p, quick=True)):.0f}, painted part alone {clock(lambda: hint.render(p, rec.K, 704, 1280)):.0f}")
    print(f"R.draw {clock(lambda: R.draw(g8)):.0f} ms for 8 frames; lifter {clock(lambda: rec.lifter(o[-1], rec.fov, quick=True)):.0f}; storing one frame {clock(lambda: rec.store(o[-1], p, g, force=True), 3):.0f}")
    # Which frames of a group of 4 move too little: the video model or the small decoder? A photo sliding past at a steady 12 pixels a frame, straight through encoder and decoder.
    import cv2
    im = cv2.resize(cv2.imread(str(ROOT / "live/out/miami/day_clean.png"))[..., ::-1].copy(), (2560, 1408), interpolation=cv2.INTER_AREA); v = torch.from_numpy(np.stack([im[300:1004, 12 * j:12 * j + 1280] for j in range(77)])).cuda().float() / 255
    def steps(x):
        a = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in x]; w = cv2.createHanningWindow((1280, 704), cv2.CV_32F); s = np.array([abs(cv2.phaseCorrelate(p, q, w)[0][0]) for p, q in zip(a[:-1], a[1:])]); return " ".join(f"{np.median(s[4 + k::4]):.1f}" for k in range(4))
    T = R.tae; T.reset(); z = T.encode(v[:73], v[73:76]); T.reset(); x = T.decode(z).cpu().numpy(); print("steady 12 px a frame through the small encoder and decoder comes out as", steps(x), "(by place in the group of 4)")
    T.reset(); q = [T.decode(z[:, :, :2])] + [T.decode(z[:, :, k:k + 2]) for k in range(2, z.shape[2] - 1, 2)]; print("same, two latents at a time:", steps(torch.cat(q).cpu().numpy()))
    R.begin(); R.sig = [1.0, .625]; y = [R.draw(v[[0, 4]], v[0])]; [y.append(R.draw(v[[k + 3, k + 7]])) for k in range(5, 69, 8)]; print("the same slide drawn from noise by the video model:", steps(torch.cat(y).cpu().numpy()[8:]))
