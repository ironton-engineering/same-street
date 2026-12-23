"""Run under the GPU lock. The writer exits before the reader starts."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def door_camera():
    from neural.memory import look_pose
    return look_pose((0., -15., 1.65), 90.)


def write(path):
    import torch
    from neural.film import Film, Recall
    from world.affordances import Affordance
    from neural.memory import Memory
    from world import EmergentWorld

    hint = Memory.load(ROOT / 'bench/out/mem_two')
    w = EmergentWorld.from_spec(ROOT / 'specs/calder_bend', memory=hint)
    w.hydrate_from_memory(snap_player_to_first=True)
    w.film = Film(hot=1)
    w.film.edits = hint.edits
    zone = w.tick_state()['zone_id']
    for f in hint.frames:
        f.zone = zone
        w.film.add(f.rgb, f.depth, f.c2w, f.K, f.own, f.prompt, f.state, zone)
    assert w.film.frames[0].mesh is None  # Includes a frame with half-precision depth in RAM.
    w.save(path)
    # Same camera for the different states. Only depth and RGB are fixtures.
    door = Affordance('door:42', 'door', 'shop door', .86, [-1, -11.3, 0], [1, -10.7, 2.4],
                      [-1, -11, 0], [-1, -11, 2.4], [0, -1, 0], [0, -11, 1.2], 0,
                      [1, .3, 1.2], locked=False, target_room=5)
    w.affordances.register_affordance(door)
    depth = torch.full_like(f.depth, 4.)
    guide = dict(known=torch.ones_like(depth, dtype=torch.bool), depth=depth, seen=torch.ones_like(depth))
    recorder = Recall(hint, lambda *a, **kw: {"depth": depth.clone()}, f.K)
    recorder.film = w.film
    for opened, room, value in ((False, 1, 36), (True, 1, 160), (True, 5, 210)):
        w.toggle_affordance(door.state_key, opened)
        picture = torch.full_like(f.rgb, value)
        assert recorder.store(picture, door_camera(), guide, state=w.state, zone=room) is not None
        assert recorder.store(picture, door_camera(), guide, state=w.state, zone=room) is None
    w.step({'yaw_delta': .5}, 1/24)
    w.save(path)


def read(path):
    import torch
    from world import EmergentWorld

    w = EmergentWorld.load(path)
    assert w.film.edits is w.memory.edits
    assert len(w.film.frames) == len(w.memory.frames) + 3
    assert len(w.occupancy) > 500 and w.player.sim_time == 1/24
    for film, hint in zip(w.film.frames, w.memory.frames):
        assert torch.equal(film.rgb, hint.rgb) and torch.equal(film.own, hint.own)
        assert torch.equal(film.depth, hint.depth) or torch.equal(film.depth, hint.depth.half().float())
        assert film.zone == hint.zone and film.state == hint.state
    f = w.film.frames[0]
    recalled = w.film.recall(f.c2w, f.K, *f.depth.shape, w.state, [f.zone])
    assert float(recalled['known'].float().mean()) > .85
    assert w.state['door:42'] == 'open'
    for opened, room, value in ((False, 1, 36), (True, 1, 160), (True, 5, 210)):
        w.toggle_affordance('door:42', opened)
        image = w.film.recall(door_camera(), f.K, *f.depth.shape, w.state, [room])
        y, x = (i // 2 for i in f.depth.shape)
        assert image["known"][y, x]
        assert abs(float(image["rgb"][y, x].mean()) * 255 - value) < 1


def test_film_restart():
    with TemporaryDirectory() as path:
        for action in ('write', 'read'):
            subprocess.run([sys.executable, __file__, action, path], check=True, cwd=ROOT)
    print('PASS. Separate processes saved and recovered both image stores and the player.')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        test_film_restart()
    else:
        {'write': write, 'read': read}[sys.argv[1]](sys.argv[2])
