"""The 2 m limit in rooms (live/reach.py), without the card: held inside it, slides along it, both doors reachable, planners know it.  python tests/test_reach.py [street folder with two doors]"""
import math, sys; from pathlib import Path; from types import SimpleNamespace as N; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from live.ground import Ground
from live.reach import Reach, limit
from world.depth_collider import SparseOccupancyField

f = SparseOccupancyField(); v, up, side = f.voxel_size, [0., 0., 1.], [1., 0., 0.]
def put(x, y, z, n): f._voxels[tuple(int(math.floor(q / v)) for q in (x, y, z))] = [5., 1., *n, z]
for x in np.arange(-5, 5, v / 2):                                              # a room of 10 x 8 m with a counter between its middle and the back door
    for y in np.arange(-4, 4, v / 2):
        put(x, y, 0.01, up)
        if abs(x) > 4.9 or abs(y) > 3.9 or (abs(x) < 1.5 and 2.2 < y < 2.8): put(x, y, 1.0, side)
door = lambda key, c, n, s, t: N(kind="door", state_key=key, center=[*c, 1.], normal=[*n, 0.], source_room=s, target_room=t, leaf=[[c[0] - .4, c[1], 0], [c[0] + .4, c[1], 0]])
front, back = door("front", (0, -4), (0, -1), None, 5), door("back", (0, 4), (0, -1), 5, 6)
w = N(router=N(anchors=[N(zone_id=5, kind="interior")]), field=lambda z: f, affordances=N(items=dict(a=front, b=back)))
r = limit(w, [(0., 0., 5), (9., 9., 1)])[5]
def walk(x, y, a, steps=200):
    for _ in range(steps): x, y, _ = f.resolve_horizontal_collision(x + .06 * math.cos(a), y + .06 * math.sin(a), 0.)
    return x, y
for a in np.radians(range(0, 360, 10)):
    x, y = walk(0, 0, a); assert r.off((x, y))[0][0] < .07, (np.degrees(a), x, y)
x, y = walk(0, 0, 0.); assert 1.9 < x < 2.1 and abs(y) < .1, (x, y)            # sideways: held at 2 m, though the wall is 5 m away
x, y = walk(0, 0, -math.pi / 2); assert y < -3.4, y                            # to the front door, 4 m away
way = Ground(f).way((0, 0), (0, 3.4)); assert way is not None and r.inside(way).all()        # round the counter to the back door
p, i = np.zeros(2), 0
for q in way:
    while math.dist(p, q) > .1 and i < 400: d = (q - p) / math.dist(p, q) * .06; p = np.array(f.resolve_horizontal_collision(*(p + d), 0.)[:2]); i += 1
assert math.dist(p, way[-1]) < .15, (p, way[-1])
assert f.resolve_horizontal_collision(4., 0., 0.)[2] and not f.resolve_horizontal_collision(1., 0., 0.)[2]
assert SparseOccupancyField().near is None                                      # streets have no limit
print("ok: held at 2 m, both doors reachable, the way round furniture known")
