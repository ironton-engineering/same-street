"""The scripted player without the picture: the real world code (walls, doors, rooms) on the processor, blank frames. Checks the player, not the game:
walls more than 14 m from a painted spot are not known yet here, the real game finds them on the way.
  neural/.venv/bin/python tests/pilot_dry.py <out folder> <legs> [folder with kf_*.npz]"""
import json, os, sys, threading, time
from pathlib import Path
from types import SimpleNamespace
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np
from pilot import Pilot
from world import EmergentWorld


def world(street="live/out/streets/day/mem", spec="specs/coral_mile"):
    w = EmergentWorld.from_spec(ROOT / spec, device="cpu"); w.hydrate_from_memory(mem_dir=ROOT / street, snap_player_to_first=True)
    doors = next((f for f in (ROOT / street / "doors.json", ROOT / street / "../doors.json") if f.exists()), None)
    if doors: w.add_doors(json.loads(doors.read_text())); return w
    with np.load(ROOT / street / "kf_00000.npz") as d: w.discover_doors(SimpleNamespace(**dict(d), zone=w.tick_state()["zone_id"]))
    return w


class Me:
    """Player.ahead of live/play.py, keys and mouse only."""

    def __init__(self, w): self.w, self.p, self.lock, self.mouse, self.use, self.keys, self.change = w, w.player, threading.Lock(), [0., 0.], False, (0, 0, 0, 0), 0; w.WALK_SPEED = 1.4
    def press(self, k): self.keys = k

    def ahead(self, frames, extra=0):
        (f, *_), (mx, _), use = self.keys, self.mouse, self.use; self.mouse, self.use = [0., 0.], False; door = None
        for i in range(frames): r = self.w.step(dict(forward=f, yaw_delta=-mx * np.radians(.12) / frames, interact=use and i == 0), 1 / 24); door = r["triggered_affordance"] or door
        return door


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); t = time.time(); w = world(*sys.argv[3:4]); me = Me(w); print(f"world {time.time() - t:.1f} s, doors:", [(a.state_key, a.target_room, [round(v, 1) for v in a.center]) for a in w.affordances.items.values() if not a.locked])
    p = Pilot(me, out, sys.argv[2], .12); original, n, t = me.ahead, 0, time.time()
    while not p.done and n < 40000: p.ahead(original, 8, 3); n += 1
    print(f"{n} chunks = {n / 3:.0f} s of play, {time.time() - t:.1f} s here, finished: {p.done}")
