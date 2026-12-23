"""Processor only: from the street into the shop, on into the bathroom, and back out, on walls made here. Doors come as the block painter writes them."""
import math
import tempfile

import numpy as np

from world import EmergentWorld

DOORS = [dict(center=[0, -9, 1.05], normal=[0, -1], half_width=.5, height=2.1, source_zone=1, target_zone=5),
         dict(center=[2, -6.5, 1.05], normal=[-1, 0], half_width=.5, height=2.1, source_zone=5, target_zone=6)]


def wall(field, a, b, side):
    """An upright wall from a to b, facing `side`."""
    a, b, n = np.array(a, float), np.array(b, float), np.array(side, float)
    for q in np.linspace(a, b, int(np.linalg.norm(b - a) / .07) + 2):
        for z in np.arange(.07, 2.4, .14): field._voxels[field._to_key(*q, z)] = [4., 4., *(4 * n), 0., 4 * z]


def go(w, x, y, n=400):
    for _ in range(n):
        d = np.array([x, y]) - w.player.pos[:2]
        if np.hypot(*d) < .1: return True
        w.player.yaw = math.atan2(d[1], d[0]); w.step({"forward": 1}, 1 / 24)
    return False


def test_two_doors():
    w = EmergentWorld.from_spec("specs/coral_mile", device="cpu"); w.player.pos = [0., -14., 0.]; w.add_doors(DOORS)
    wall(w.occupancy, (-6, -9), (6, -9), (0, -1)); shop, wc = w.field(5), w.field(6)
    for a, b, n in (((-3, -9), (2, -9), (0, 1)), ((-3, -9), (-3, -4), (1, 0)), ((-3, -4), (2, -4), (0, -1)), ((2, -9), (2, -4), (-1, 0))): wall(shop, a, b, n)
    for a, b, n in (((2, -8), (2, -5), (1, 0)), ((2, -8), (4.5, -8), (0, 1)), ((2, -5), (4.5, -5), (0, -1)), ((4.5, -8), (4.5, -5), (-1, 0))): wall(wc, a, b, n)
    assert not go(w, 0, -7, 200) and w.player.room_id is None and w.player.pos[1] < -9            # shut
    assert w.step({"interact": True}, 1 / 24)["triggered_affordance"]["target_room"] == 5
    assert go(w, 0, -6.5) and w.player.room_id == 5 and w.own_zone_ids() == [5]
    assert {(d["key"], d["inside"]) for d in w.doorways()} == {("door:1", True), ("door:2", False)}
    assert not go(w, 0, -2, 150) and w.player.pos[1] < -4                                           # the shop's own back wall
    assert go(w, .9, -6.5); w.player.yaw = 0.; assert w.step({"interact": True}, 1 / 24)["triggered_affordance"]["target_room"] == 6
    assert go(w, 3.3, -6.5) and w.player.room_id == 6 and [d["zones"] for d in w.doorways()] == [[5]]
    with tempfile.TemporaryDirectory() as t: w.save(t); w = EmergentWorld.load(t, device="cpu")
    assert go(w, .9, -6.5) and w.player.room_id == 5 and go(w, 0, -6.5) and go(w, 0, -12) and w.player.room_id is None
    assert w.state == {"door:1": "open", "door:2": "open"}


if __name__ == "__main__":
    test_two_doors(); print("two doors ok")
