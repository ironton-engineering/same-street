"""The measurements. The networks run on the graphics card, a moment at a time under the project's lock; point tracking runs on a few
processor threads. EVAL_DEVICE=cpu keeps everything off the card. They use only frames and the requested camera (see capture.py).

consistency   rigid()    follow points for a second, place them in 3D, see how far the picture strays from any solid world
              revisit()  same camera, later: how far things moved, how much they look different
              flicker()  brightness that changes with no motion to explain it
fidelity      rigid()    the same fit says how far the shown camera is from the requested one
              frozen(), lag()   frames that stand still during a move; delay in frames
              revisit()  the start picture against frame 0
quality       Realism    share of the picture unlike anything in real street footage (patch features, nearest neighbour)
              detail()   fine detail against real footage: below 0 soft, above 0 grainy or over-sharpened
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEV = "cuda" if os.environ.get("EVAL_DEVICE", "cuda") == "cuda" and torch.cuda.is_available() else "cpu"
cv2.setNumThreads(4); torch.set_num_threads(int(os.environ.get('EVAL_THREADS', 4)))           # leave the rest of the machine alone


@contextlib.contextmanager
def card():
    """The project's one-job-at-a-time lock (live/gpu.py), held only while a network runs. May be nested: hold it once around many short calls."""
    if DEV == "cpu":
        yield; return
    from live.gpu import gpu_lock
    with gpu_lock(quiet=True): yield


gray = lambda f: cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)


# ------------------------------------------------------------------ a solid world, and the camera that was asked for
def tracks(g, n=900, back=1.0):
    """Follow points from the first grey frame through all of them. -> P T 2 for points that survive a forward-backward check."""
    h, w = g[0].shape; pts = []
    for y in range(0, h, h // 4):                       # spread them out, or one shop sign takes them all
        for x in range(0, w, w // 8):
            p = cv2.goodFeaturesToTrack(g[0][y:y + h // 4, x:x + w // 8], max(4, n // 32), 0.02, 7)
            if p is not None: pts.append(p[:, 0] + (x, y))
    if not pts: return np.zeros((0, len(g), 2)), 0.0, 0
    p0 = np.concatenate(pts).astype(np.float32); ok = np.ones(len(p0), bool); out = [p0]; lk = dict(winSize=(21, 21), maxLevel=4)
    inside = np.ones(len(p0), bool)
    for a, b in zip(g[:-1], g[1:]):
        q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, out[-1][:, None], None, **lk); r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk); q = q[:, 0]
        inn = (q[:, 0] > 8) & (q[:, 0] < w - 8) & (q[:, 1] > 8) & (q[:, 1] < h - 8); inside &= inn | ~ok
        ok &= (s[:, 0] > 0) & (s2[:, 0] > 0) & (np.abs(r[:, 0] - out[-1]).max(1) < back) & inn; out.append(q)
    lost = float((inside & ~ok).sum() / max(1, (inside | ok).sum()))      # vanished while still in view
    return np.stack(out, 1)[ok].astype(float), lost, int((inside | ok).sum())


def triangulate(x, P, ridge=1e-3):
    """x N T 2 normalised image points, P T 3 4 cameras relative to the first -> N 4 points (ray in the first camera, 1 / depth).

    Written this way a turn on the spot, which says nothing about depth, still has one answer: far away."""
    N, T = x.shape[:2]; A = np.zeros((N, 2 * T + 1, 3)); c = np.zeros((N, 2 * T + 1))
    for k in range(2):                                        # x_k * (row 2 . X) = row k . X, with X = (a, b, 1, q)
        r = x[..., k, None] * P[None, :, 2] - P[None, :, k]   # N T 4
        A[:, k * T:(k + 1) * T] = r[..., [0, 1, 3]]; c[:, k * T:(k + 1) * T] = -r[..., 2]
    A[:, -1, 2] = ridge
    s = np.linalg.solve(A.transpose(0, 2, 1) @ A + 1e-12 * np.eye(3), (A.transpose(0, 2, 1) @ c[..., None]))[..., 0]
    return np.stack([s[:, 0], s[:, 1], np.ones(N), np.maximum(s[:, 2], 0)], -1)


def project(X, P):
    c = np.einsum("tij,nj->nti", P, X); return c[..., :2] / np.where(np.abs(c[..., 2:]) < 1e-9, 1e-9, c[..., 2:])


WORST_PX = 20.0      # stands for 'could not be followed at all'
MOST_TURN = 4.0      # degrees a frame (96 a second at 24 fps): the exact control is still followed at 3.75 and not at 5.6


def _so3(w):
    return cv2.Rodrigues(w)[0]


def _turned(x, P):
    """A first guess when the camera may have turned by quite another amount: the best turn on the spot for each frame, keeping the asked steps."""
    r = np.concatenate([x, np.ones_like(x[..., :1])], -1); r /= np.linalg.norm(r, axis=-1, keepdims=True); Q = P.copy()
    for k in range(1, len(P)):
        w = np.ones(len(x))
        for _ in range(6):
            U, _, V = np.linalg.svd((r[:, k] * w[:, None]).T @ r[:, 0]); R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V; e = np.linalg.norm(r[:, k] - r[:, 0] @ R.T, axis=1); w = 1 / (e + 0.2 * np.median(e) + 1e-5)
        Q[k, :, :3] = R; Q[k, :, 3] = R @ P[k, :, :3].T @ P[k, :, 3]
    return Q


def rigid(frames, c2w, K, span=12, hop=6, every=2, limit=2.0):
    """One row per window of `span` frames.

    asked_px  how far tracked points are from where a solid world and the requested camera would put them (median over points)
    solid_px  the same after the camera may correct itself: what is left cannot be blamed on the camera
    loose     share of points off by more than `limit` px in that fit
    cam_deg   how far the corrected camera is turned from the requested one at worst in the window; cam_pct as a share of the turn asked for
    lost      share of points that vanished while still in view
    """
    rows, f = [], K[0, 0]; G = [gray(x) for x in frames]; w2c = np.linalg.inv(c2w)[:, :3]
    for s in range(0, len(frames) - span, hop):
        t, lost, began = tracks(G[s:s + span + 1])
        idx = np.arange(0, span + 1, every)
        row = dict(frame=s + span // 2, lost=lost, points=len(t), asked_px=np.nan, solid_px=np.nan, loose=np.nan, cam_deg=np.nan, turn=np.nan, walk=np.nan)
        rel = c2w[s:s + span + 1, :3, :3]; row["turn"] = float(np.degrees(np.arccos(np.clip((np.einsum("ij,ij->", rel[0], rel[-1]) - 1) / 2, -1, 1))))
        row["walk"] = float(np.linalg.norm(c2w[s + span, :3, 3] - c2w[s, :3, 3]))
        if row["turn"] / span > MOST_TURN: rows.append(row); continue                       # too fast for the tracker, so no verdict either way
        if len(t) < 40 and began >= 200: row["solid_px"] = WORST_PX              # plenty to follow, and none of it could be followed
        if len(t) >= 40:
            x = (t[:, idx] - K[:2, 2]) / f; base = np.linalg.inv(np.vstack([w2c[s], [0, 0, 0, 1]])); P = np.stack([(np.vstack([w2c[s + i], [0, 0, 0, 1]]) @ base)[:3] for i in idx])
            err = lambda X, P: np.linalg.norm(project(X, P) - x, axis=-1) * f
            X = triangulate(x, P); row["asked_px"] = float(np.median(err(X, P).max(1))); Q = _turned(x, P)
            if np.median(err(triangulate(x, Q), Q).max(1)) > row["asked_px"]: Q = P.copy()
            X = triangulate(x, Q)
            for width in (64, 32, 16, 8, 4, 2, 1, 1, 1, 1, 1, 1):   # turn and shift each camera a little, place the points again; trust far-off points less each time
                y = np.einsum("tij,nj->nti", Q, X); z = np.where(np.abs(y[..., 2]) < 1e-9, 1e-9, y[..., 2]); iz, u, v = X[:, 3:] / z, y[..., 0] / z, y[..., 1] / z
                r = np.stack([u, v], -1) - x; e = np.linalg.norm(r, axis=-1) * f; wt = 1 / (1 + (e / width) ** 2) ** 2
                for k in range(1, len(idx)):
                    a, b, q, o, l = u[:, k], v[:, k], iz[:, k], np.zeros(len(x)), np.ones(len(x))
                    J = np.stack([np.stack([-a * b, l + a * a, -b, q, o, -a * q], -1), np.stack([-l - b * b, a * b, a, o, q, -b * q], -1)], 1)
                    W = wt[:, k, None, None]; H = (J * W).transpose(0, 2, 1) @ J; g = ((J * W).transpose(0, 2, 1) @ r[:, k, :, None])[..., 0]
                    reg = np.diag([1e-6] * 3 + [1e-2 * max(np.median(iz[:, k] ** 2), 1e-6)] * 3) * len(x)         # hold on to the asked path where parallax says nothing
                    d = -np.linalg.solve(H.sum(0) + reg, g.sum(0)); R = _so3(d[:3]); Q[k, :, :3], Q[k, :, 3] = R @ Q[k, :, :3], R @ Q[k, :, 3] + d[3:]
                X = triangulate(x, Q)
            e = err(X, Q).max(1); row["solid_px"], row["loose"] = min(WORST_PX, float(np.median(e))), float((e > limit).mean())
            ang = [np.degrees(np.linalg.norm(cv2.Rodrigues(Q[k, :, :3] @ P[k, :, :3].T)[0])) for k in range(len(idx))]; row["cam_deg"] = float(max(ang))
        rows.append(row)
    return rows


def motion(frames, K=None):
    """From the picture alone, between neighbouring frames: yaw in degrees, and how far points move in pixels (median)."""
    G = [gray(cv2.resize(f, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)) for f in frames]; yaw, move = [0.0], [0.0]
    f, cx = (G[0].shape[1], G[0].shape[1] / 2) if K is None else (K[0, 0] / 2, K[0, 2] / 2)
    for a, b in zip(G[:-1], G[1:]):
        p = cv2.goodFeaturesToTrack(a, 500, 0.01, 8)
        if p is None: yaw.append(np.nan); move.append(np.nan); continue
        q, s, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=4); k = s[:, 0] > 0
        if k.sum() < 20: yaw.append(np.nan); move.append(np.nan); continue
        d = np.arctan((p[k, 0, 0] - cx) / f) - np.arctan((q[k, 0, 0] - cx) / f); yaw.append(-float(np.degrees(np.median(d)))); move.append(2 * float(np.median(np.linalg.norm(q[k, 0] - p[k, 0], axis=1))))
    return np.array(yaw), np.array(move)


def frozen(move, c2w=None, K=None, reach=8):
    """Per frame: 1 where the picture stands still while on average it moves, just before and after. nan where nothing moves anyway.

    With the requested camera, frames where the player was slowing down on purpose are left out."""
    out = np.full(len(move), np.nan); ask = None
    if c2w is not None:                              # requested motion per frame in pixels, a step counted as seen 8 m away
        ask = np.r_[0, np.abs(np.diff(np.unwrap(np.arctan2(c2w[:, 1, 2], c2w[:, 0, 2])))) + np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1) / 8] * K[0, 0]
    for i in range(1, len(move)):
        near = slice(max(1, i - reach), i + reach + 1); m = np.nanmean(move[near])
        if m > 1.0 and (ask is None or ask[i] > 0.5 * ask[near].mean()): out[i] = float(move[i] < 0.2 * m)
    return out


def lag(yaw_seen, c2w, most=24):
    """Frames by which the picture trails the requested turn, by sliding one against the other. nan if the route hardly turns."""
    want = np.r_[0, np.diff(np.degrees(np.unwrap(np.arctan2(c2w[:, 1, 2], c2w[:, 0, 2]))))]; got = np.nan_to_num(yaw_seen)
    if np.std(want) < 0.05: return np.nan
    sm = lambda x: np.convolve(x, np.ones(9) / 9, "same"); want, got = sm(want), sm(got)          # a stutter is not a delay
    return float(np.argmax([np.corrcoef(want[:len(want) - k], got[k:])[0, 1] for k in range(min(most, len(want) // 3))]))


# ------------------------------------------------------------------ the same place, later
def _dis():
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); d.setUseSpatialPropagation(True); return d


def warp(img, flow):
    h, w = flow.shape[:2]; xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def revisit(a, b, net, allow=6.0):
    """Two pictures of one place from one camera.

    moved_px  90th percentile of how far detail has moved, over textured parts (layout, P1)
    look      LPIPS after undoing shifts of up to `allow` px, so a small slide is counted once, as movement (look, P2)
    colour    mean colour change, of 255
    gone      share of textured cells where nothing in b matches a any more
    """
    ga, gb = gray(a), gray(b); fl, bk = _dis().calc(ga, gb, None), _dis().calc(gb, ga, None)
    tex = cv2.blur(cv2.magnitude(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)), (15, 15)) > 24
    size = np.linalg.norm(fl, axis=-1); there = np.linalg.norm(fl + warp(bk, fl), axis=-1) < 1.5 + 0.1 * size
    m = tex & there; moved = float(np.percentile(size[m], 90)) if m.sum() > 500 else np.nan
    k = np.minimum(1, allow / np.maximum(size, 1e-6))[..., None].astype(np.float32); al = warp(b, cv2.GaussianBlur(fl * k, (0, 0), 6))
    cells = lambda x: cv2.resize(x.astype(np.float32), (40, 22), interpolation=cv2.INTER_AREA)
    ca, cb = (ga.astype(np.float32), gray(al).astype(np.float32)); mu = lambda x: cv2.blur(x, (31, 31)); va, vb = mu(ca * ca) - mu(ca) ** 2, mu(cb * cb) - mu(cb) ** 2
    ncc = (mu(ca * cb) - mu(ca) * mu(cb)) / np.sqrt(np.maximum(va * vb, 1)); t = cells(tex) > .5
    return dict(moved_px=moved, look=net(a, al), colour=float(np.abs(a.astype(np.float32) - al).mean()), gone=float((cells(ncc)[t] < 0.35).mean()) if t.any() else np.nan)


class LPIPS:
    def __init__(self):
        import lpips
        self.net = lpips.LPIPS(net="alex", verbose=False).eval().to(DEV)

    @torch.no_grad()
    def __call__(self, a, b):
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(DEV) / 127.5 - 1
        with card(): return float(self.net(t(a), t(b)))


def flicker(frames, step=1):
    """One row per neighbouring pair: brightness left over once motion is undone, against how much detail is there.

    flicker  mean leftover / local contrast;  pops  share of 32 px cells that change outright
    """
    rows, D = [], _dis(); S = [gray(cv2.resize(f, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)) for f in frames]
    for i in range(0, len(S) - 1, step):
        a, b = S[i], S[i + 1]; fl, bk = D.calc(a, b, None), D.calc(b, a, None); h, w = a.shape
        ok = np.linalg.norm(fl + warp(bk, fl), axis=-1) < 1.0; xx, yy = np.meshgrid(np.arange(w), np.arange(h)); u, v = xx + fl[..., 0], yy + fl[..., 1]; ok &= (u > 2) & (u < w - 3) & (v > 2) & (v < h - 3)
        A, B = a.astype(np.float32), warp(b, fl).astype(np.float32); r = np.abs(A - B); r = np.maximum(0, r - np.abs(cv2.blur(A - B, (61, 61))))      # exposure drift is not flicker
        con = np.sqrt(np.maximum(cv2.blur(A * A, (31, 31)) - cv2.blur(A, (31, 31)) ** 2, 0)) + 4
        cell = cv2.resize(r / con, (w // 16, h // 16), interpolation=cv2.INTER_AREA)
        rows.append(dict(frame=i, flicker=float((r / con)[ok].mean()) if ok.any() else np.nan, pops=float((cell > 0.6).mean()), occluded=float(1 - ok.mean())))
    return rows


def exposure(frames):
    """Per neighbouring pair: how many grey levels (of 255) the same surfaces got brighter or darker, motion undone. A camera adapts over many frames; a game that redraws jumps in one."""
    D, out = _dis(), []; S = [gray(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA)).astype(np.float32) for f in frames]
    even = lambda x: np.clip(128 + 45 * (x - cv2.blur(x, (25, 25))) / (np.sqrt(np.maximum(cv2.blur(x * x, (25, 25)) - cv2.blur(x, (25, 25)) ** 2, 0)) + 6), 0, 255).astype(np.uint8)      # so the flow follows shapes, not light
    N = [even(x) for x in S]
    for a, b, p, q in zip(S, S[1:], N, N[1:]):
        fl, bk = D.calc(p, q, None), D.calc(q, p, None); ok = np.linalg.norm(fl + warp(bk, fl), axis=-1) < 1.0; ok[:3] = ok[-3:] = False; ok[:, :3] = ok[:, -3:] = False
        out.append(float(np.median((warp(b, fl).astype(np.float32) - a)[ok])) if ok.mean() > .15 else np.nan)
    return np.array(out)


# ------------------------------------------------------------------ looks filmed
def detail(frame, cell=64):
    """log2 of the finest detail over coarser detail in every textured 64 px cell -> 1D array. Compared with real footage in score.py."""
    x = gray(frame).astype(np.float32); bands = []
    for _ in range(3):
        y = cv2.pyrDown(x); up = cv2.pyrUp(y, dstsize=(x.shape[1], x.shape[0])); bands.append(x - up); x = y
    e = [np.sqrt(cv2.resize(b * b, (frame.shape[1] // cell, frame.shape[0] // cell), interpolation=cv2.INTER_AREA)) for b in bands]
    return np.log2((e[0] + .25) / (e[2] + .25))[e[2] > 4]


class Realism:
    """Share of the picture whose patches look like nothing in real street footage (nearest neighbour in DINOv2 features)."""
    MEAN, STD = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]

    def __init__(self, layers=(3, 6), size=(616, 1120)):
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(HERE / "weights/dinov2-base").eval().to(DEV); self.layers, self.size = layers, size; self.bank = self.cut = None

    @torch.no_grad()
    def patches(self, frame):
        """u8 H W 3 -> 44 80 D, unit length, averaged over 3x3 patches so one odd pixel does not decide."""
        x = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float()[None] / 255
        x = (F.interpolate(x, self.size, mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)[0] - self.MEAN) / self.STD
        with card(): h = [y.cpu() for y in self.net(x[None].to(DEV), output_hidden_states=True).hidden_states]
        gh, gw = self.size[0] // 14, self.size[1] // 14; f = []
        for l in self.layers:
            y = h[l][0, 1:].T.view(-1, gh, gw)[None]; f.append(F.normalize(F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)[0], dim=0))
        return F.normalize(torch.cat(f), dim=0).permute(1, 2, 0)

    @staticmethod
    def far(p, bank):
        """Distance of every patch to its nearest real patch, 0..2."""
        q = p.reshape(-1, p.shape[-1])
        with card(): b = bank.to(DEV); return torch.cat([(1 - (c.to(DEV) @ b.T).amax(1)).cpu() for c in q.split(4096)]).view(p.shape[:-1])
