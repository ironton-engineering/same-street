"""Known damage at four strengths, to learn what each measurement reacts to. Nothing here is used to score an engine."""
import cv2
import numpy as np

LEVELS = {                      # strength 1..4
    "blur": (0.6, 1.0, 1.8, 3.5),            # px
    "grain": (3, 6, 12, 24),                 # of 255, new every frame
    "stretch": (2, 4, 8, 16),                # texture pulled out this many times, over a quarter of the picture
    "melt": (1, 2, 4, 8),                    # px, surfaces swim with a 1 s period
    "pop": (.01, .03, .08, .2),              # share of the picture replaced for 3 frames at a time
    "slow_turn": (.03, .08, .2, .4),         # share of the requested turn that is missing (see asked_more)
    "freeze": (1, 2, 3, 6),                  # frames held in every 12
    "delay": (2, 4, 8, 16),                  # frames
    "moved": (2, 4, 8, 16),                  # px, layout on return
    "recolour": (4, 8, 16, 32),              # of 255, on return
    "swapped": (.02, .05, .15, .4),          # share of the picture that is something else on return
}
WHOLE = ("blur", "grain", "stretch", "melt", "pop", "slow_turn", "freeze", "delay")       # act on a clip
RETURN = ("blur", "grain", "moved", "recolour", "swapped")                                # act on the second look


def _field(h, w, rng, scale):
    f = rng.standard_normal((max(2, h // scale), max(2, w // scale), 2)).astype(np.float32); f = cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)
    return f / np.sqrt((f ** 2).sum(-1).mean())


def _move(img, fl):
    h, w = img.shape[:2]; xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + fl[..., 0].astype(np.float32), yy + fl[..., 1].astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def asked_more(c2w, strength):
    """Pretend the player asked for a faster turn than the pictures show, so no picture has to be faked."""
    v = LEVELS["slow_turn"][strength - 1]; yaw = np.unwrap(np.arctan2(c2w[:, 1, 2], c2w[:, 0, 2])); more = (yaw - yaw[0]) * (1 / (1 - v) - 1); out = c2w.copy()
    for i, a in enumerate(more): out[i, :3, :3] = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ c2w[i, :3, :3]
    return out


def damage(frames, kind, strength, seed=0):
    """frames u8 N H W 3 -> same shape. strength 1..4, or 0 for none."""
    if strength == 0: return frames
    v = LEVELS[kind][strength - 1]; rng = np.random.default_rng(seed); n, h, w = frames.shape[:3]; clip = lambda x: np.clip(x + .5, 0, 255).astype(np.uint8)
    if kind == "blur": return np.stack([cv2.GaussianBlur(f, (0, 0), v) for f in frames])
    if kind == "grain": return np.stack([clip(f + rng.normal(0, v, (h, w, 1)) * np.ones(3)) for f in frames])
    if kind == "recolour": return clip(frames + np.array([1., -.2, -.8]) * v)
    if kind == "delay": return frames[np.maximum(0, np.arange(n) - int(v))]
    if kind == "freeze": return frames[[i - max(0, i % 12 - (11 - v)) if i % 12 > 11 - v else i for i in range(n)]]
    if kind == "slow_turn": return frames                                # the pictures stay, the request changes: asked_more()
    if kind == "moved": f = _field(h, w, rng, 160) * v; return np.stack([_move(x, f) for x in frames])
    if kind == "melt": a, b = _field(h, w, rng, 90) * v, _field(h, w, rng, 90) * v; return np.stack([_move(x, a * np.sin(2 * np.pi * i / 24) + b * np.cos(2 * np.pi * i / 24)) for i, x in enumerate(frames)])
    out = frames.copy(); size = 64
    if kind == "stretch":
        for y in range(0, h - size + 1, size * 2):
            for x in range(size * 2 * (y // size % 4 // 2), w - 2 * size + 1, size * 4):
                m = max(2, int(2 * size / v)); out[:, y:y + 2 * size, x:x + 2 * size] = np.stack([cv2.resize(f[y:y + 2 * size, x:x + m], (2 * size, min(2 * size, h - y)), interpolation=cv2.INTER_LINEAR) for f in frames])
        return out
    cells = [(y, x) for y in range(0, h - size + 1, size) for x in range(0, w - size + 1, size)]; k = max(1, round(v * len(cells))); held = 3 if kind == "pop" else n
    for t in range(0, n, held):
        if kind == "pop" and t // held % 2: continue
        for c in rng.permutation(len(cells))[:k]:
            (y, x), (a, b) = cells[c], cells[rng.integers(len(cells))]; out[t:t + held, y:y + size, x:x + size] = frames[t:t + held, a:a + size, b:b + size]
    return out
