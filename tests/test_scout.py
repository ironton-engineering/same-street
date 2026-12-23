"""Processor only: the engine's own walk reaches both street places, the shop and the bathroom, comes back to the start and shuts every door."""
import math
from types import SimpleNamespace

import numpy as np

from live.scout import Scout
from tests.test_two_doors import DOORS, wall
from world import EmergentWorld


def floor(field, x0, x1, y0, y1):
    for x in np.arange(x0, x1, .14):
        for y in np.arange(y0, y1, .14): field._voxels[field._to_key(x, y, .02)] = [4., 4., 0., 0., 4., .08]


def test_scout():
    w = EmergentWorld.from_spec("specs/coral_mile", device="cpu"); w.player.pos, w.WALK_SPEED = [-4., -14., 0.], 1.4; w.add_doors(DOORS)
    wall(w.occupancy, (-10, -9), (10, -9), (0, -1)); wall(w.occupancy, (0, -16), (0, -12), (1, 0)); floor(w.occupancy, -10, 10, -18, -8.8)     # a wall to walk round
    shop, wc = w.field(5), w.field(6); floor(shop, -3, 2.1, -9.2, -4); floor(wc, 1.9, 4.5, -8, -5)
    for a, b, n in (((-3, -9), (2, -9), (0, 1)), ((-3, -9), (-3, -4), (1, 0)), ((-3, -4), (2, -4), (0, -1)), ((2, -9), (2, -4), (-1, 0))): wall(shop, a, b, n)
    for a, b, n in (((2, -8), (2, -5), (1, 0)), ((2, -8), (4.5, -8), (0, 1)), ((2, -5), (4.5, -5), (0, -1)), ((4.5, -8), (4.5, -5), (-1, 0))): wall(wc, a, b, n)
    s, seen, far = Scout(SimpleNamespace(w=w), [(-4, -14, 1), (4, -14, 1), (-.3, -6.8, 5), (3.2, -6.5, 6)]), set(), 0.; chunks = 0
    for f, turn, use in s.run():
        chunks += 1; assert chunks < 800
        for i in range(8): w.step(dict(forward=f, yaw_delta=math.radians(turn) / 8, interact=use and i == 0), 1 / 24)
        seen.add(w.player.room_id); far = max(far, w.player.pos[0])
    print(f"{chunks} chunks, places {seen}, missed {s.missed}, ends {np.round(w.player.pos, 2)}, doors {w.state}")
    assert seen == {None, 5, 6} and far > 3.4 and not s.missed and math.dist(w.player.pos[:2], (-4, -14)) < .2 and set(w.state.values()) == {"closed"}


if __name__ == "__main__":
    test_scout(); print("scout ok")
