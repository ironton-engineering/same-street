"""Does the film keep doors, places and late frames apart? Real recall and storing, a stand-in for the video model.
python bench/check_film.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import tempfile, numpy as np, torch
from live.gpu import gpu_lock
from neural.film import Film, Recall, Walker
from neural.memory import Memory, look_pose, pixel_rays
K = np.array([[1108., 0, 640], [0, 1108., 352], [0, 0, 1]], np.float32); pose = lambda x=0., z=1.65, yaw=90: look_pose((x, 0, z), yaw); paint = {"c": 128}
def wall(d=4.0): return torch.full((704, 1280), d, device="cuda")
class Tae:
    _enc, _enc_first, _last = {}, True, None
    def encode(self, a, b=None): self.pics = a; return a
    def decode(self, z): return (self.pics * 255).byte()
    def follow(self, last, lead): pass
class Fake:                                                                     # draws one flat colour, or hands back the guide
    at, sig, tae = 0, [1], Tae()
    def draw(self, g, first=None): n = 5 if self.at == 0 else 8; self.at += 2; return torch.full((n, 704, 1280, 3), paint["c"], dtype=torch.uint8, device="cuda")
    def control(self, p, every=4): return p
    def mark(self): return self.at
    def back(self, m): self.at = m; self.undone = getattr(self, "undone", 0) + 1
    def step(self, z, c, level): self.at += 2; return z
shape = {"z": None}                                                             # what the depth model says: a wall at 4 m unless set
lift = lambda rgb, fov, quick=False: {"depth": wall() if shape["z"] is None else shape["z"].clone()}
with gpu_lock(), torch.no_grad():
    hint = Memory(); hint.add(torch.full((704, 1280, 3), 60, dtype=torch.uint8, device="cuda"), wall(), pose(), K); hint.invalidate(((-1, 3.5, 0), (1, 4.5, 2.4)), "door:1", "closed")
    R = Fake(); W = Walker(R, Recall(hint, lift, K), hold=None); film = lambda: W.rec.film; step = lambda n=8, x=0., **k: W.step([pose(x)] * n, **k)[1]
    def ok(name, v): print(("ok   " if v else "FAIL ") + name); assert v
    paint["c"] = 100; a = step(5, state={"door:1": "closed"}, zone="street", zones=("street",)); ok("new place is drawn and stored once", not a["recalled"] and len(film().frames) == 1)
    a = step(state={"door:1": "closed"}, zone="street", zones=("street",)); ok("same place, door closed: recalled, nothing stored", a["recalled"] and len(film().frames) == 1)
    paint["c"] = 200; a = step(state={"door:1": "open"}, zone="street", zones=("street",)); ok("same pose, door open: drawn and stored", not a["recalled"] and len(film().frames) == 2 and film().frames[1].state == {"door:1": "open"})
    g = {s: float(W.rec.guide(pose(), state={"door:1": s}, zones=("street",))["rgb"][352, 640].mean()) * 255 for s in ("closed", "open")}; ok(f"each door position brings back its own picture {g}", abs(g["closed"] - 100) < 2 and abs(g["open"] - 200) < 2)
    away = lambda s: W.known([pose(yaw=-90)] * 2, {"door:1": s}, ("street",)); W.rec.store(torch.full((704, 1280, 3), 50, dtype=torch.uint8, device="cuda"), pose(yaw=-90), W.rec.guide(pose(yaw=-90)), "", {"door:1": "closed"}, "street", force=True)
    ok("a view that can't show the door doesn't care about it", away("open") < 0.01 and away("closed") < 0.01)
    a = step(state={"door:1": "open"}, zone="sewer", zones=("sewer",)); ok("same pose, other zone: drawn and stored", not a["recalled"] and film().frames[-1].zone == "sewer")
    st = {"door:1": "open"}; n = len(film().frames); paint["c"] = 150; step(x=3., state=st, zone="street", zones=("street",), later=True); st["door:1"] = "closed"; ok("late storing waits", len(film().frames) == n and W.wait); W.settle(); f = film().frames[-1]; ok("and keeps the door and zone of its moment", f.state == {"door:1": "open"} and f.zone == "street")
    n = len(film().frames); step(x=6., over=lambda rgb, depth, p: rgb); W.settle(); ok("people without a mask: the frame is not stored", len(film().frames) == n)
    who = torch.zeros(704, 1280, dtype=torch.bool, device="cuda"); who[200:500, 600:700] = True; paint["c"] = 170; step(x=6., over=lambda rgb, depth, p: (rgb, who)); W.settle(); f = film().frames[-1]
    ok("people with a mask: stored without them", len(film().frames) == n + 1 and not bool(f.own[350, 650]) and bool(f.own[350, 100])); q = film().recall(pose(6.), K, 704, 1280, {}, None); ok("and their spot stays open for a later look", not bool(film().frames[-1].own[350, 650]) and bool(q["known"][350, 100]))
    seen = []; keep = R.step; R.step = lambda z, c, level: (seen.append(level), keep(z, c, level))[1]; a = step(x=6., over=lambda rgb, depth, p: (rgb, who)); ok("a recalled place: people from a high noise level, the rest low", a["recalled"] and abs(float(seen[0][-1, 10, 20]) - .8333) < 1e-3 and float(seen[0][-1, 10, 3]) < .45); R.step = keep
    for k in range(9): step(x=10. + k, later=True)
    ok("the waiting list stays short", len(W.wait) <= 6); W.settle()
    # Damaged frames: drawn again, and not stored. A real wall close by is fine.
    post = wall(); post[:, 300:660] = 0.8; g = lambda c, **k: W.rec.guide(c, **k); air = lambda z, c, **k: W.rec.doubt(z, c, g(c), **k)
    d = air(post, pose()); ok(f"something in the face, in air that was seen through: {d}", d["near"] > .2 and d["empty"] > .2)
    d = air(wall(), pose()); ok(f"the wall everyone knows: {d}", W.rec.bad(d) == 0)
    d = W.rec.doubt(wall(0.6), pose(40.), g(pose(40.)), indoors=True); ok(f"a bathroom wall 0.6 m away, never seen before: {d}", W.rec.bad(d) == 0)
    d = W.rec.doubt(wall(0.2), pose(40.), g(pose(40.)), indoors=True); ok(f"a wall inside the player's own body: {d}", W.rec.bad(d) > 0)
    shape["z"] = post; n = len(film().frames); R.undone = 0; a = step(x=1.); ok(f"a damaged place is drawn twice and not stored {a}", a["tries"] == 2 and R.undone == 1 and len(film().frames) == n and W.rec.refused > 0); shape["z"] = None
    a = step(x=1.); ok("a sound one is drawn once and stored", a["tries"] == 1 and len(film().frames) == n + 1)
    V = Walker(Fake(), Recall(hint, lift, K)); f, a = V.step([pose()] * 5); ok(f"what a station shows sharply is kept, not drawn from noise {a}", a["held"] > .5 and abs(float(f[-1].float().mean()) - 60) < 2)
    with tempfile.TemporaryDirectory() as d:
        film().save(d); b = Film.load(d); W.rec.film = b; g2 = float(W.rec.guide(pose(), state={"door:1": "open"}, zones=("street",))["rgb"][352, 640].mean()) * 255; ok("the same after saving and loading", abs(g2 - 200) < 2 and W.known([pose()], {"door:1": "closed"}, ("street",)) < 0.01)
