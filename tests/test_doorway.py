"""Processor only: a door drawn from outside, from inside and shut. The painted pictures are flat colours: street red, room green, door blue."""
import numpy as np
import torch

from neural.film import Door, Recall
from neural.memory import look_pose, pixel_rays

T = lambda x: torch.as_tensor(x, dtype=torch.float32)
K = T([[404, 0, 320], [0, 404, 176], [0, 0, 1.0]])
LEAF = [[-.5, 0, 0], [.5, 0, 0], [.5, 0, 2.1], [-.5, 0, 2.1]]       # in the wall y = 0; the room lies towards +y


class Hint:
    device, frames, edits = "cpu", [], {}
    _t = staticmethod(T)

    def render(self, c2w, K, h, w, state=None, limit=24, allow_sky=True, zones=None):
        c = T(c2w); r = pixel_rays(K, h, w) @ c[:3, :3].T
        y = 6.0 if 5 in zones else (0.0 if c[1, 3] < 0 else -9.0)       # room: its far wall; street: the shop front, or what lies across the road
        k = (y - c[1, 3]) / torch.where(r[..., 1].abs() < 1e-5, 1e-5, r[..., 1]); known = k > 0
        return dict(rgb=T([0, 1, 0] if 5 in zones else [1, 0, 0]).expand(h, w, 3).clone(), depth=torch.where(known, k, torch.nan), known=known, sharp=known.float())


def recall(opened, inside, turn=None):
    r = object.__new__(Recall); r.hint, r.K = Hint(), K
    r._film = type("F", (), dict(frames=[], closest=lambda *a: []))()
    d = Door(dict(key="door:1", leaf=LEAF, into=[0, 1], open=opened, inside=inside, zones=[1] if inside else [5], sky=inside), T, turn)
    r.doors, r._rounds, r._leaves = [d], {}, {("door:1", q): (T([0, 0, 1]).expand(64, 32, 3), 1e4) for q in (False, True)}
    return r


def see(r, pos, yaw, zones, sky):
    p = look_pose(pos, yaw); z, s, d = r.side(p, zones, sky)
    b = r.painted(p, 352, 640, {}, s, z, d)
    return z, [round(float(((b["rgb"] - T(c)).abs().sum(-1) < .01).float().mean()), 3) for c in ([1, 0, 0], [0, 1, 0], [0, 0, 1])], b


def test_doorway():
    z, share, b = see(recall(False, False), (0, -3, 1.65), 90, [1], True)
    assert share == [1, 0, 0], share                                                    # shut: only the street
    z, (red, green, blue), b = see(recall(True, False), (0, -3, 1.65), 90, [1], True)
    gap = 404 / 3 * 404 * min(1.65, 3 * 176 / 404) / 3 / (352 * 640) + 404 / 3 * 404 * .45 / 3 / (352 * 640)
    assert abs(green + blue - gap) < .01 and blue > .005 and green > blue, (red, green, blue, gap)       # open: the room and the leaf, in the opening only
    assert abs(float(b["depth"][176, 330]) - 9) < .01                                   # the room's far wall, 6 m behind the door
    z, (red, green, blue), b = see(recall(True, True), (0, 3, 1.65), 270, [5], False)
    assert red > .1 and red + blue < .5, (red, green, blue)                             # from inside: the street through the opening, nowhere else
    z, (red, green, blue), _ = see(recall(True, True), (0, 3, 1.65), 90, [5], False)
    assert (red, green, blue) == (0, 1, 0)                                              # the other way: no street in the room
    z, *_ = see(recall(True, True), (0, -.2, 1.65), 90, [5], False)
    assert z == [1]                                                                     # still a step outside at the start of the chunk
    p = look_pose((0, -3, 1.65), 90); r = recall(True, False, {id(p): 0.5}); assert r.doors[0].turned(p) == .5


if __name__ == "__main__":
    test_doorway(); print("doorway ok")
