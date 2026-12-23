"""How much of ONE picture is broken, and where: torn or floating pieces, straight seams, smears, bent and melted things.

  neural/.venv/bin/python -m eval.broken <picture or 360 panorama> [...]     share and a map each, in eval/out/broken/
  neural/.venv/bin/python -m eval.broken train                               build the faults, test on unseen cities and faults, save the head

A small head on DINOv2 patch features. It learns from real street footage that was broken on purpose, mostly with the project's own
fault: lift a real frame to 3D, move the camera, fill the holes. The label comes from the renderer, so nobody has to draw it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .capture import read_video
from .metrics import DEV, card

HERE = Path(__file__).resolve().parent; REF, OUT, HEAD = HERE / "reference", HERE / "out/broken", HERE / "weights/broken.pt"
H, W, GH, GW = 704, 1280, 44, 80            # picture and patch grid (616x1120 in patches of 14)
LAYERS = (3, 6, 9, 12); FAULTS = ("torn", "pieces", "seam", "smear", "bent", "filled")
clip = lambda x: np.clip(x + .5, 0, 255).astype(np.uint8)
cells = lambda m: cv2.resize(m.astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA)
grow = lambda m, n: cv2.dilate(m.astype(np.uint8), np.ones((2 * n + 1,) * 2, np.uint8)) > 0


# ------------------------------------------------------------------ faults: picture -> (picture, label 44x80: 1 broken, 0 whole, -1 not judged)
def _blob(rng, size, h=H, w=W):
    """A ragged island about `size` pixels across."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); cy, cx = rng.uniform(.05, .95) * h, rng.uniform(.05, .95) * w
    n = cv2.resize(rng.standard_normal((h // 40, w // 40)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); a = rng.uniform(0, np.pi); r = rng.uniform(.4, 1)
    u, v = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a), (-(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)) / r
    return np.hypot(u, v) / (size / 2) + .35 * n < 1


def _label(bad, near=None, lo=.05, hi=.3):
    """Patches mostly bad are 1, untouched ones 0, the rest is not judged."""
    c = cells(bad); y = np.where(c > hi, 1, np.where(c > lo, -1, 0)); return np.where((y == 0) & grow(y == 1, 1), -1, y) if near is None else np.where((y == 0) & near, -1, y)


def _border(mask, a, b, least):
    """Label a join: patches on it are broken where the two sides differ, not judged where they happen to agree."""
    edge = cells(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0) > .02
    diff = cells(cv2.blur(np.abs(a.astype(np.float32) - b).mean(-1), (9, 9))) > least
    return np.where(edge & diff, 1, np.where(grow(edge, 1), -1, 0))


def pieces(x, other, rng):
    """Parts of the same street, from another moment or shifted, dropped in with a hard ragged edge."""
    out, y = x.copy(), np.zeros((GH, GW), int)
    for _ in range(rng.integers(1, 5)):
        m = _blob(rng, rng.uniform(90, 600)); src = np.roll(other if rng.random() < .6 else x, (rng.integers(-200, 200), rng.integers(-500, 500)), (0, 1))
        l = _border(m, out, src, 14); inside = (cells(m) > .9) & (l == 0); out[m] = src[m]; y = np.where(l == 1, 1, np.where((l == -1) | inside, np.where(y == 1, 1, -1), y))
    return out, y


def seam(x, other, rng):
    """A straight-edged rectangle whose light, colour or sharpness does not match its surroundings, or that sits a little off."""
    a, b = sorted(rng.uniform(-.2, 1.2, 2) * W), sorted(rng.uniform(-.3, 1.3, 2) * H); m = np.zeros((H, W), np.uint8)
    box = np.array([(a[0], b[0]), (max(a[1], a[0] + 200), b[0]), (max(a[1], a[0] + 200), max(b[1], b[0] + 150)), (a[0], max(b[1], b[0] + 150))]) + rng.uniform(-40, 40, (4, 2))
    m = cv2.fillPoly(m, [box.round().astype(np.int32)], 1) > 0; f = x.astype(np.float32); how = rng.integers(3)
    if how < 2: f = 255 * np.clip(f / 255, 0, 1) ** rng.uniform(.75, 1.3) * (1 + rng.uniform(-.18, .18)) + rng.uniform(-16, 16, 3)
    if how == 1: f = cv2.GaussianBlur(f, (0, 0), rng.uniform(.8, 2.5))
    if how == 2: f = np.roll(f, (rng.integers(8, 40) * rng.choice((-1, 1)), rng.integers(8, 60) * rng.choice((-1, 1))), (0, 1))
    f = clip(f); y = _border(m, x, f, 7); return np.where(m[..., None], f, x), y


def _busy(x): g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32); return cells(np.sqrt(np.maximum(cv2.blur(g * g, (25, 25)) - cv2.blur(g, (25, 25)) ** 2, 0))) > 8


def _warp(x, u, v, how=cv2.INTER_LINEAR): return cv2.remap(x, u.astype(np.float32), v.astype(np.float32), how, borderMode=cv2.BORDER_REFLECT)


def _region(x, new, m): y = _label(m); return np.where(m[..., None], new, x), np.where((y == 1) & ~_busy(x), -1, y)       # a smeared plain wall looks like a plain wall


def smear(x, other, rng):
    m = _blob(rng, rng.uniform(150, 700)); yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); a = rng.uniform(0, np.pi); k = 1 - 1 / rng.uniform(4, 20)
    cy, cx = [np.average(g, weights=m + 1e-6) for g in (yy, xx)]; along = ((xx - cx) * np.cos(a) + (yy - cy) * np.sin(a)) * k
    return _region(x, _warp(x, xx - along * np.cos(a), yy - along * np.sin(a)), m)


def bent(x, other, rng):
    m = _blob(rng, rng.uniform(200, 800)); s = int(rng.integers(35, 110)); f = rng.standard_normal((H // s + 2, W // s + 2, 2)).astype(np.float32); f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) * s * rng.uniform(.22, .5)
    f *= cv2.GaussianBlur(m.astype(np.float32), (0, 0), 15)[..., None]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); return _region(x, _warp(x, xx + f[..., 0], yy + f[..., 1], cv2.INTER_CUBIC), m)


def filled(x, other, rng):
    """Holes closed with a smooth guess."""
    m = np.zeros((H, W), bool)
    for _ in range(rng.integers(1, 6)): m |= _blob(rng, rng.uniform(60, 400))
    v, a = x.astype(np.float32) * ~m[..., None], (~m).astype(np.float32); s = rng.uniform(8, 60); g = lambda t: cv2.GaussianBlur(t, (0, 0), s) + 1e-4 * cv2.GaussianBlur(t, (0, 0), 200)
    return _region(x, clip(g(v) / np.maximum(g(a), 1e-6)[..., None]), m)


def torn(x, lift, rng, tries=5):
    """The project's own fault: lift to 3D, move the camera, fill what was never seen. The renderer says where."""
    from neural.memory import Memory, fill_holes, look_pose
    t = torch.from_numpy(x.copy()).to(DEV); g = lift(t, quick=True); mem = Memory(); K = g["K"].cpu().numpy(); mem.add(t, g["depth"], look_pose((0, 0, 1.65), 90.), K)
    for _ in range(tries):
        pos = (rng.uniform(-3, 3), rng.uniform(-2.5, 9), 1.65 + rng.uniform(-.2, .6)); r = mem.render(look_pose(pos, 90 + rng.uniform(-30, 30), rng.uniform(-4, 8)), K, H, W)
        sky = torch.isinf(r["depth"]); bad = ~r["known"] | (r["sharp"] < .4) & ~sky; s = float(bad.float().mean())
        if .04 < s < .6: return clip(fill_holes(r["rgb"], r["known"], r["depth"]).clamp(0, 1).cpu().numpy() * 255), _label(bad.cpu().numpy(), hi=.35)
    return None


def camera(x, y, rng):
    """What any camera, encoder or painter does to a whole picture. The same for whole and broken ones, so it cannot give them away."""
    if rng.random() < .6:                                   # closer look, often at the upper part, as when looking up
        s = rng.uniform(.55, 1); h, w = int(H * s), int(W * s); t, l = int((H - h) * rng.random() ** 1.7), int((W - w) * rng.random()); x = cv2.resize(x[t:t + h, l:l + w], (W, H), interpolation=cv2.INTER_CUBIC)
        M = np.float32([[s, 0, l / W * GW + s / 2 - .5], [0, s, t / H * GH + s / 2 - .5]]); y = cv2.warpAffine(y.astype(np.float32), M, (GW, GH), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=-1).astype(int)
    if rng.random() < .5: x, y = x[:, ::-1], y[:, ::-1]
    f = x.astype(np.float32)
    if rng.random() < .5: s = rng.uniform(.5, 1); f = cv2.resize(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_CUBIC)
    if rng.random() < .5: f = f + rng.uniform(.2, 1.5) * (f - cv2.GaussianBlur(f, (0, 0), rng.uniform(.8, 2)))
    if rng.random() < .3: f = cv2.bilateralFilter(np.ascontiguousarray(f), 7, rng.uniform(10, 35), 3)            # painted pictures have flatter surfaces
    if rng.random() < .7: g = f.mean(-1, keepdims=True); f = g + (f - g) * rng.uniform(.7, 1.6); f = (f - 128) * rng.uniform(.85, 1.25) + 128 + rng.uniform(-18, 18, 3) * rng.random()
    if rng.random() < .3: f = f + rng.normal(0, rng.uniform(1, 5), f.shape[:2] + (1,))
    f = clip(f)
    if rng.random() < .6: f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 97))])[1], 1)
    return np.ascontiguousarray(f), np.ascontiguousarray(y)


# ------------------------------------------------------------------ the measure
class Features:
    MEAN, STD = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]

    def __init__(self):
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(HERE / "weights/dinov2-base").eval().to(DEV)

    @torch.no_grad()
    def __call__(self, pics, batch=8):
        """list of u8 H W 3 -> f16 N 44 80 3072. Call it under card()."""
        out = []
        for i in range(0, len(pics), batch):
            x = torch.stack([torch.from_numpy(np.ascontiguousarray(p)).permute(2, 0, 1) for p in pics[i:i + batch]]).to(DEV).float() / 255
            x = (F.interpolate(x, (GH * 14, GW * 14), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1) - self.MEAN.to(DEV)) / self.STD.to(DEV)
            with torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"): h = self.net(x, output_hidden_states=True).hidden_states
            out.append(torch.cat([F.layer_norm(h[l][:, 1:].float(), (768,)) for l in LAYERS], -1).view(-1, GH, GW, 768 * len(LAYERS)).half())
        return torch.cat(out)


class Head(nn.Module):
    """Patch features -> how broken it looks. Each patch on its own: DINOv2 has already looked at its surroundings."""

    def __init__(self, d=768 * len(LAYERS), n=256):
        super().__init__(); self.net = nn.Sequential(nn.Dropout(.3), nn.Linear(d, n), nn.GELU(), nn.Dropout(.3), nn.Linear(n, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, f): return self.net(f)[..., 0]


def fit(X, y, take, steps=600, batch=4096, seed=0):
    """X patches x features on the card, y 0/1, take: which to learn from. Half of every batch is broken."""
    torch.manual_seed(seed); net = Head().to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    a, b = (torch.nonzero(take & (y == v))[:, 0] for v in (1, 0)); t = torch.cat([torch.ones(batch // 2), torch.zeros(batch // 2)]).to(DEV)
    for _ in range(steps):
        i = torch.cat([k[torch.randint(len(k), (batch // 2,), device=DEV)] for k in (a, b)]); loss = F.binary_cross_entropy_with_logits(net(X[i].float()), t); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()


class Broken:
    """share(picture) -> percent, map. A patch counts when it looks more broken than 99 in 100 patches of whole pictures from unseen cities."""

    def __init__(self, path=HEAD):
        d = torch.load(path, map_location=DEV, weights_only=True); self.net = Head().to(DEV); self.net.load_state_dict(d["head"]); self.net.eval(); self.cut = d["cut"]; self.feat = Features()

    def raw(self, pics):
        pics = [p if p.shape[:2] == (H, W) else cv2.resize(p, (W, H), interpolation=cv2.INTER_AREA if p.shape[1] > W else cv2.INTER_CUBIC) for p in pics]
        out = []
        for i in range(0, len(pics), 16):
            with card(), torch.no_grad(): out.append((self.net(self.feat(pics[i:i + 16]).float()) - self.cut).cpu())
        return torch.cat(out).numpy()

    def share(self, pic):
        """u8 H W 3 (16:9) -> percent of the picture that is broken, bool 44 80"""
        m = self.raw([pic])[0] > 0; return 100 * float(m.mean()), m

    def pano(self, pic, tall=120., seen=45.):
        """u8 360 degree picture, `tall` degrees high -> percent broken of what a player can see (`seen` degrees up and down: the game stops
        the view at 25, and half a picture is 19 more), bool map of the whole picture in its own layout"""
        h, w = pic.shape[:2]; gh, gw = 48, 48 * w // h; s, n = np.zeros((2, gh * gw)); top = tall / 2 - 19; views = [(y, p) for p in np.linspace(-top, top, 5) for y in range(0, 360, 40)]; got = self.raw([look(pic, y, p, tall)[0] for y, p in views])
        for (y, p), m in zip(views, got):
            _, lon, lat = look(None, y, p, tall, GH * 2, GW * 2); ok = np.abs(lat) < tall / 2 - .5; at = ((.5 - lat / tall) * gh).astype(int).clip(0, gh - 1) * gw + (lon % 360 / 360 * gw).astype(int) % gw
            v = cv2.resize(m, (GW * 2, GH * 2), interpolation=cv2.INTER_NEAREST); s += np.bincount(at[ok], v[ok], gh * gw); n += np.bincount(at[ok], minlength=gh * gw)
        m = (s / np.maximum(n, 1) > 0).reshape(gh, gw); lat = (.5 - (np.arange(gh) + .5) / gh) * tall; area = (np.cos(np.radians(lat)) * (np.abs(lat) < seen))[:, None] * (n.reshape(gh, gw) > 0)
        return 100 * float((m * area).sum() / area.sum()), m


def look(pic, yaw, pitch, tall, h=H, w=W, fov=64.):
    """A flat view into a panorama -> picture, longitude, latitude in degrees."""
    f = w / 2 / np.tan(np.radians(fov / 2)); yy, xx = np.mgrid[0:h, 0:w] + .5; x, y = (xx - w / 2) / f, (h / 2 - yy) / f; c, s = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
    z, y = c - s * y, s + c * y; lon, lat = np.degrees(np.arctan2(x, z)) + yaw, np.degrees(np.arctan2(y, np.hypot(x, z)))
    if pic is None: return None, lon, lat
    H0, W0 = pic.shape[:2]; pad = np.concatenate([pic, pic[:, :8]], 1); return cv2.remap(pad, (lon % 360 / 360 * W0).astype(np.float32), ((.5 - lat / tall) * H0).clip(0, H0 - 1).astype(np.float32), cv2.INTER_LINEAR), lon, lat


def paint(pic, m, wide=1920):
    """The picture with its broken parts in red."""
    p = cv2.resize(pic, (wide, wide * pic.shape[0] // pic.shape[1]), interpolation=cv2.INTER_AREA); k = cv2.resize(m.astype(np.uint8), p.shape[1::-1], interpolation=cv2.INTER_NEAREST)[..., None] > 0
    return np.where(k, clip(p * .5 + np.array([255, 0, 0]) * .5), p)


# ------------------------------------------------------------------ learn and test
def build(at=(0, 24, 48, 72, 96), seed=0):
    from neural.lift import Lifter
    rng = np.random.default_rng(seed); films = json.loads((REF / "manifest.json").read_text()); films = films["clips"] if isinstance(films, dict) else films; X, Y, who = [], [], []
    base = [(c["source"], [f[i] for i in at]) for c in films for f in [read_video(REF / c["file"], 0, max(at) + 1)]]
    def put(p, y, src, kind): p, y = camera(p, y, rng); X.append(p); Y.append(y); who.append((src, kind))
    with card():                                            # one short turn on the card, and nothing left on it afterwards
        lift = Lifter(DEV)
        for src, fr in base:
            for x in fr:
                for _ in range(2):
                    t = torn(x, lift, rng)
                    if t is not None: put(*t, src, "torn")
        del lift; torch.cuda.empty_cache()
    for src, fr in base:
        for i, x in enumerate(fr):
            other = fr[(i + 1 + rng.integers(len(fr) - 1)) % len(fr)]
            for _ in range(2): put(x, np.zeros((GH, GW), int), src, "whole")
            for k in FAULTS[1:]: put(*globals()[k](x, other, rng), src, k)
    return X, torch.from_numpy(np.stack(Y)), np.array(who)


def ranked(a, b):
    """Chance that a broken patch scores above a whole one (area under the curve)."""
    v = np.concatenate([a, b]); r = np.empty(len(v)); r[np.argsort(v, kind="stable")] = np.arange(len(v)); return float((r[:len(a)].mean() - (len(a) - 1) / 2) / len(b))


def train():
    OUT.mkdir(parents=True, exist_ok=True); pics, Y, who = build(); src, kind = who.T; print({k: int((kind == k).sum()) for k in ("whole",) + FAULTS}, flush=True)
    sheet = [paint(p, y == 1, 480) for k in FAULTS for p, y in [(pics[i], Y[i].numpy()) for i in np.flatnonzero(kind == k)[[3, 40, 77, 101]]]]
    cv2.imwrite(str(OUT / "faults.jpg"), cv2.cvtColor(np.concatenate([np.concatenate(sheet[i:i + 4], 1) for i in range(0, len(sheet), 4)]), cv2.COLOR_RGB2BGR))
    place = np.array([s.split("_")[0] for s in src]); places = sorted(set(place)); rng, n = np.random.default_rng(1), 400
    keep, X = [], []                                        # up to 400 judged patches of every picture, half of them broken where there are enough
    for y in Y.numpy().reshape(len(Y), -1): one, zero = (rng.permutation(np.flatnonzero(y == v)) for v in (1, 0)); one = one[:n // 2]; keep.append(np.sort(np.concatenate([one, zero[:n - len(one)]])))
    with card():                                            # and one more for the features and the heads
        feat = Features()
        for i in range(0, len(pics), 32):
            with card(): f = feat(pics[i:i + 32]).flatten(1, 2); X += [f[j][torch.from_numpy(k).to(DEV)] for j, k in enumerate(keep[i:i + 32])]
        X = torch.cat(X); y = torch.cat([Y[i].flatten()[torch.from_numpy(k)] for i, k in enumerate(keep)]).to(DEV); of = np.repeat(np.arange(len(Y)), [len(k) for k in keep]); pick = lambda m: torch.from_numpy(m[of]).to(DEV)
        city, blind = {}, {}
        for s in places:                                        # whole cities held out: this is the honest number
            with card(): city[s] = fit(X, y, pick(place != s))
        for k in FAULTS:                                        # a fault it was never shown, in cities it was never shown
            for odd in (0, 1):
                with card(): blind[k, odd] = fit(X, y, pick(~np.isin(place, places[odd::2]) & (kind != k)))
        with card(): net = fit(X, y, pick(np.ones(len(Y), bool)), steps=900)
        del X; torch.cuda.empty_cache(); P, Q = torch.zeros(Y.shape), torch.zeros(Y.shape)
        for i in range(0, len(pics), 32):
            with card(), torch.no_grad():
                for j, f in enumerate(feat(pics[i:i + 32]), i):
                    P[j] = city[place[j]](f.float()).cpu()
                    if kind[j] != "whole": Q[j] = blind[kind[j], places.index(place[j]) % 2](f.float()).cpu()
    whole, report = P[kind == "whole"].numpy(), {}; cut = float(np.quantile(whole, .99)); report["cut"] = cut; report["share_on_whole"] = {s: 100 * float((P[(kind == "whole") & (place == s)] > cut).float().mean()) for s in places}
    def row(P, k): a, b = P[kind == k][Y[kind == k] == 1].numpy(), P[kind == k][Y[kind == k] == 0].numpy(); return dict(found=100 * float((a > cut).mean()), false=100 * float((b > cut).mean()), auc=ranked(a, b))
    share = lambda P, k: [(100 * float((P[i] > cut).float().mean()), src[i]) for i in np.flatnonzero((kind == k) & ((Y == 1).float().mean((1, 2)).numpy() > .02 if k != "whole" else True))]; w = share(P, "whole")
    pairs = lambda P: {k: 100 * float(np.mean([a > b for a, s in share(P, k) for b, t in w if s == t])) for k in FAULTS}         # only where at least 2% of the picture was broken
    report["unseen_city"], report["unseen_fault_and_city"] = {k: row(P, k) for k in FAULTS}, {k: row(Q, k) for k in FAULTS}; report["worse_picture_picked"] = dict(unseen_city=pairs(P), unseen_fault_and_city=pairs(Q))
    torch.save(dict(head=net.state_dict(), cut=cut), HEAD); (OUT / "report.json").write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1, default=float))


def main(paths):
    B = Broken(); OUT.mkdir(parents=True, exist_ok=True)
    for p in paths:
        x = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB); s, m = B.pano(x) if x.shape[1] > 2.4 * x.shape[0] else B.share(x); q = OUT / ("_".join(Path(p).with_suffix("").parts[-3:]) + ".jpg")
        cv2.imwrite(str(q), cv2.cvtColor(paint(x, m), cv2.COLOR_RGB2BGR)); print(f"{s:5.1f}% broken  {p}  map: {q}")


if __name__ == "__main__":
    train() if sys.argv[1:] == ["train"] else main(sys.argv[1:])
