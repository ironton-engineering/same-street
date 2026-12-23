"""The scripted player without the picture: the real world code (walls, doors, rooms) on the processor, blank frames. Checks the player, not the game:
walls more than 14 m from a painted spot are not known yet here, the real game finds them on the way.
  neural/.venv/bin/python tests/pilot_dry.py <out folder> <legs> [folder with kf_*.npz]
It can also stand in for the whole game, to try the night's run without the card: sprint/test_run.sh <street> <name> rehearse=1 game=tests/pilot_dry.py
Then it films the painted panorama of the place, saves and loads the real world state, and its clock runs as fast as the processor.
DRY_FPS=10.4: a clock as slow as the real game's was in test run 1.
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


def painted(street):
    """The painted places as the game has them, without the card's renderer."""
    import shutil, torch
    torch.set_num_threads(4); frames = []
    for f in sorted(street.glob("kf_*.npz")):
        d, k = np.load(f), SimpleNamespace()
        k.rgb=torch.from_numpy(d["rgb"]); k.depth=torch.from_numpy(d["depth"]).float(); k.c2w=torch.from_numpy(d["c2w"]).float(); k.K=torch.from_numpy(d["K"]).float(); k.own=torch.from_numpy(d["own"]) if "own" in d else torch.ones_like(k.depth,dtype=torch.bool)
        m=json.loads(str(d["meta"])); k.zone,k.spot,k.state,k.prompt=m.get("zone"),m.get("spot"),m.get("state") or {},m.get("prompt",""); frames.append(k)
    return SimpleNamespace(frames=frames, edits={}, render=lambda *a, **k: None, invalidate=lambda *a, **k: None, save=lambda to: shutil.copytree(street, to))


def world(street=ROOT / "live/out/streets/day/mem", spec="specs/coral_mile", save=None):
    """As live/play.py builds it (live/check_block.py does the same): walls and floors from the painted places, doors, and how far one gets in a room."""
    from live.reach import limit
    street = Path(street); w = EmergentWorld.load(save, device="cpu", memory=painted(street)) if save else EmergentWorld.from_spec(ROOT / spec, device="cpu", memory=painted(street))
    if not save: w.hydrate_from_memory(snap_player_to_first=True)
    doors, spots = (next((f for f in (street / n, street.parent / n) if f.exists()), None) for n in ("doors.json", "spots.json"))
    if doors and not save: w.add_doors(json.loads(doors.read_text()))
    if spots: limit(w, [(*q["pos"][:2], q["zone"]) for q in json.loads(spots.read_text())])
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
    if (save / "emergent_state.json").exists() and g.get("new") != "1": w = world(street / "mem", save=save)
    else: shutil.rmtree(save, ignore_errors=True); w = world(street / "mem", f"specs/{g.get('spec', 'coral_mile')}")
    spots = json.loads((street / "spots.json").read_text()); pano = {s["spot"]: cv2.cvtColor(cv2.resize(cv2.imread(str(next((street / "panos").glob(f"{s['spot']:02d}_*.jpg")))), (4224, 2112)), cv2.COLOR_BGR2RGB) for s in spots}; known = json.loads((out / "places_before.json").read_text()) if (out / "places_before.json").exists() else {}
    (out / "K.json").write_text(json.dumps([[704., 0, 640], [0, 704., 352], [0, 0, 1]])); me, rec = Me(w), pilot.Recorder(out); p = Pilot(me, out, plan, .12, known.get("places")); p.left = known.get("left", {}); p.things = pilot.near_things(street); fps = float(os.environ.get("DRY_FPS", 24)); original, n = me.ahead, 0; part, _, at = os.environ.get("DRY_CRASH", "").partition(":")
    inside = 0
    while not p.done:
        inside = inside + 1 if w.player.room_id is not None else 0; w.WALK_SPEED = 0. if inside > 75 and os.environ.get("DRY_TRAP") else 1.4
        p.ahead(original, 8, 3); n += 1; q = w.player; near = min(spots, key=lambda s: np.linalg.norm(np.array(s["pos"][:2]) - q.pos[:2])); shift = int(4224 * ((near["head"] - np.degrees(q.yaw)) % 360) / 360); f = np.ascontiguousarray(np.roll(pano[near["spot"]], -shift, 1)[704:1408, 1472:2752])
        for i in range(8): clock[0] += 1 / fps; rec.add(f, look_pose((*q.pos[:2], q.pos[2] + 1.65), np.degrees(q.yaw)), 1)
        if part and part in str(out) and n >= int(at): rec.cams.flush(); raise SystemExit("made to crash here") if n % 2 else os._exit(9)
    rec.close(); w.save(save)


if __name__ == "__main__" and any(a.startswith("save=") for a in sys.argv): game(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
elif __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); t = time.time(); w = world(*sys.argv[3:4]); me = Me(w); print(f"world {time.time() - t:.1f} s, doors:", [(a.state_key, a.target_room, [round(v, 1) for v in a.center]) for a in w.affordances.items.values() if not a.locked])
    import pilot; clock = [time.time()]; pilot.time = SimpleNamespace(time=lambda: clock[0])       # seconds of play, as in the game, not of this processor
    p = Pilot(me, out, sys.argv[2], .12); original, n, t = me.ahead, 0, time.time()
    while not p.done and n < 40000: p.ahead(original, 8, 3); n += 1; clock[0] += 1 / 3
    print(f"{n} chunks = {n / 3:.0f} s of play, {time.time() - t:.1f} s here, finished: {p.done}")
