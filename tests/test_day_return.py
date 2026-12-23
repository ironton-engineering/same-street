"""Offline CPU integration check using the saved daytime depth and the local detector."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from world import EmergentWorld


def test_day_return():
    root = Path(__file__).resolve().parents[1]
    street = root / 'live/out/streets/day/mem'
    if not (street / 'kf_00000.npz').exists():
        from unittest import SkipTest
        raise SkipTest('Saved daytime street required')
    w = EmergentWorld.from_spec(root / 'specs/coral_mile', device='cpu')
    w.hydrate_from_memory(mem_dir=street, snap_player_to_first=True)
    with np.load(street / 'kf_00000.npz') as data:
        frame = SimpleNamespace(**dict(data), zone=w.tick_state()['zone_id'])
    door, = [a for a in w.discover_doors(frame) if not a.locked]
    start = np.array(w.player.pos)
    for _ in range(175):
        tick = w.step({'forward': 1}, 1/24)
        assert tick['zone_kind'] == 'street'
    assert tick['collided'] and abs(w.player.pos[1] - door.center[1]) < 1
    assert w.step({'interact': True}, 1/24)['triggered_affordance']['state'] == 'open'
    for _ in range(35):
        tick = w.step({'forward': 1}, 1/24)
    assert tick['zone_id'] == door.target_room
    inside = w.player.pos.copy()
    with TemporaryDirectory() as path:
        w.save(path)
        w = EmergentWorld.load(path, device='cpu')
        assert w.player.pos == inside and w.player.room_id == door.target_room
        assert w.state[door.state_key] == 'open'
    for _ in range(210):
        tick = w.step({'forward': -1}, 1/24)
        if w.player.pos[1] <= start[1]:
            break
    assert tick['zone_kind'] == 'street'
    error = np.linalg.norm(start - w.player.pos)
    print(f'Entrance depth estimate, floor at entry {inside[2]:.3f} m, return error {error:.3f} m')
    assert error < 0.15


if __name__ == '__main__':
    test_day_return()
