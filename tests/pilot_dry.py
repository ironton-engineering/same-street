"""The scripted player without the picture: the real world code (walls, doors, rooms) on the processor, blank frames. Checks the player, not the game:
walls more than 14 m from a painted spot are not known yet here, the real game finds them on the way.
  neural/.venv/bin/python tests/pilot_dry.py <out folder> <legs> [folder with kf_*.npz]
It can also stand in for the whole game, to try the night's run without the card: sprint/test_run.sh <street> <name> rehearse=1 game=tests/pilot_dry.py
Then it films the painted panorama of the place, saves and loads the real world state, and its clock runs as fast as the processor.
DRY_CRASH=<part of the run folder's path>:<chunk> makes it die there. DRY_TRAP=1: nobody gets out of a room they have been in for 25 seconds."""
import json, os, sys, threading, time
from pathlib import Path
from types import SimpleNamespace
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import numpy as np
from pilot import Pilot
Pilot.patient = True
from world import EmergentWorld


def world(street=ROOT / "live/out/streets/day/mem", spec="specs/coral_mile"):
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


def game(out, plan, options):
    """Same command line, files and exit code as tests/pilot.py."""
    import cv2, pilot, shutil
    pilot.Pilot.patient = True
    from neural.memory import look_pose
    g = dict(o.split("=", 1) for o in options); street, save, clock = Path(g["street"]), Path(g["save"]), [time.time()]; pilot.time = SimpleNamespace(time=lambda: clock[0]); pilot.no_network(); out.mkdir(parents=True, exist_ok=True)
    if (save / "emergent_state.json").exists() and g.get("new") != "1": w = EmergentWorld.load(save, device="cpu")
    else: shutil.rmtree(save, ignore_errors=True); w = world(street / "mem", f"specs/{g.get('spec', 'coral_mile')}")
    spots = json.loads((street / "spots.json").read_text()); pano = {s["spot"]: cv2.cvtColor(cv2.resize(cv2.imread(str(next((street / "panos").glob(f"{s['spot']:02d}_*.jpg")))), (4224, 2112)), cv2.COLOR_BGR2RGB) for s in spots}; known = json.loads((out / "places_before.json").read_text()) if (out / "places_before.json").exists() else {}
    (out / "K.json").write_text(json.dumps([[704., 0, 640], [0, 704., 352], [0, 0, 1]])); me, rec = Me(w), pilot.Recorder(out); p = Pilot(me, out, plan, .12, known.get("places")); p.left = known.get("left", {}); original, n = me.ahead, 0; part, _, at = os.environ.get("DRY_CRASH", "").partition(":")
    inside = 0
    while not p.done:
        inside = inside + 1 if w.player.room_id is not None else 0; w.WALK_SPEED = 0. if inside > 75 and os.environ.get("DRY_TRAP") else 1.4
        p.ahead(original, 8, 3); n += 1; q = w.player; near = min(spots, key=lambda s: np.linalg.norm(np.array(s["pos"][:2]) - q.pos[:2])); shift = int(4224 * ((near["head"] - np.degrees(q.yaw)) % 360) / 360); f = np.ascontiguousarray(np.roll(pano[near["spot"]], -shift, 1)[704:1408, 1472:2752])
        for i in range(8): clock[0] += 1 / 24; rec.add(f, look_pose((*q.pos[:2], q.pos[2] + 1.65), np.degrees(q.yaw)), 1)
        if part and part in str(out) and n >= int(at): rec.cams.flush(); raise SystemExit("made to crash here") if n % 2 else os._exit(9)
    rec.close(); w.save(save)


if __name__ == "__main__" and any(a.startswith("save=") for a in sys.argv): game(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
elif __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); t = time.time(); w = world(*sys.argv[3:4]); me = Me(w); print(f"world {time.time() - t:.1f} s, doors:", [(a.state_key, a.target_room, [round(v, 1) for v in a.center]) for a in w.affordances.items.values() if not a.locked])
    p = Pilot(me, out, sys.argv[2], .12); original, n, t = me.ahead, 0, time.time()
    while not p.done and n < 40000: p.ahead(original, 8, 3); n += 1
    print(f"{n} chunks = {n / 3:.0f} s of play, {time.time() - t:.1f} s here, finished: {p.done}")
