"""Walk around in a street. Every frame on screen comes from the video model.

W A S D to walk, mouse or arrow keys to look, E to use a door, Esc to save and quit.  python live/play.py [option=value ...]
  mode=walk   places you have seen are recalled, new ones are drawn from noise and remembered (neural/film.py). No limit on where you go.
  mode=draw   every pixel from noise, nothing remembered; mode=keep: starts from the painted pictures' own pixels, tears included.
              Both only have pictures from one spot, so they stay within 4 m of it.
  street=folder   painted pictures (kf_*.npz) in it or in its mem/, and, there or one folder up: scene.txt, way.txt (the street's heading), spec.txt, doors.json
  spec=name (folder in specs/)   scene=file   way=degrees   save=folder (walk only; none = don't save)   new=1 (start over; the old save is set aside, not deleted)
  people=N cars=N (0 = none; never indoors; they keep to ways found in the pictures)    test=1 (scripted keys, no window)   secs=N   test=block (fixed route: 16 m down the street, back, and 7 m out again)
              test=off (28 m down the street, past everything that was painted, and half of it back; with grow=1)
              test=out / again / door (fixed route, same cameras every time: out 7 m, turn, back, turn, out again; `again` starts where `out` ended and does the last three legs, for after a restart;
              `door` walks to the hardware store, opens it with E, goes in, looks round and comes out)
   grow=1 (places beyond what was painted are painted while you walk towards them, live/beyond.py)
   room=N (metres one gets away from the spot a room was painted from, and to its doors, live/reach.py; 2, 0 = no limit)
   scout=1 (no window: the engine walks its own block and rooms, checks and remembers every frame, and saves; live/scout.py. scout=rooms or streets: only those)
   wind=N (0 = clouds and leaves stand still, 1 = a sea breeze, live/weather.py)
   true=0 (new places are no longer held to the painted colours)
   filmed=0 (switches off the phone camera look and the walker's sway, live/lens.py)
   cut=film,look,pass (what a new place may do without, neural/film.py `Walker.cuts`; all three by default, cut= for none)   prof=1 (where the time of a chunk goes, live/prof.py)
   faint=0 (painted surfaces right in front of the eye and in rooms no longer keep their layout where they are blurred, neural/film.py `Recall.faint`)
   home=N (metres round a painted place in which its painted pictures win over the walked ones on every visit; 1, 0 = never, neural/film.py `Recall.home`)
   detail=1 (what is smaller than a few pixels comes from the painting, where frame and painting show the same, live/detail.py)
   direct=1 (the painting itself is shown wherever a place is painted; the model's frame only for people, cars, water and wide holes, live/direct.py; goes before detail=1)
   codec=full (the full Wan autoencoder instead of the small one: finer everywhere, people too, but slow, live/codec.py)
   folk=0 (rough shapes instead of painted people)   alive=N (noise level painted people start from)
   record=1 (video and camera of every frame, for eval/)
Every run writes live/out/runs/<time>_<mode>/: frames.jsonl, keys.jsonl (key change -> first frame drawn after it), run.json, sheet.jpg.
"""
import copy, json, os, sys, threading, time
from collections import deque
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "live/vendor")]
G = dict(a.split("=", 1) for a in sys.argv[1:]); SCOUT = G.get("scout"); TEST = "test" in G or SCOUT is not None
if TEST: os.environ["SDL_VIDEODRIVER"] = "dummy"
sys.setswitchinterval(5e-4)      # every time the drawing thread waits for the card another thread may take over, and keeps it for this long (5 ms by default)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pygame, torch
from live.actors import ALIVE, Street as Passers
from live.beyond import Beyond
from live.car_shop import Shape
from live.detail import Detail
from live.direct import Direct
from live.people_shop import Person
from live.prof import watch
from live.gpu import gpu_lock
from live.heaven import mend
from live.lens import Lens, sway
from live.reach import limit
from live.render import LiveRenderer, encode_prompt
from live.scout import Scout
from live.sun import find as find_sun
from live.weather import Air
from neural.film import Door, Painted, Recall, Walker
from neural.lift import Lifter
from neural.memory import fill_holes, look_pose, pixel_rays
from world.context_router import ContextRouter
from world.emergent import EmergentWorld
from world.telemetry import TelemetryLogger

WIND = float(G.get("wind", 0 if SCOUT else 1))
FILMED, LENS = G.get("filmed", "0" if SCOUT else "1") == "1", Lens()
SWING = 16                                                  # frames a door takes to open or shut
FPS, WALK, TURN, MOUSE, REACH = 24, 1.4, 60.0, 0.12, 4.0    # frames/s, m/s, deg/s, deg/pixel, m from a painted spot (draw and keep)
MODE = G.get("mode", "walk"); assert MODE in ("walk", "draw", "keep"), MODE
street = Path(G.get("street", ROOT / "live/out/streets/day")).resolve(); home = street == ROOT / "live/out/streets/day"
painted = street if any(street.glob("kf_*.npz")) else street / "mem"; assert any(painted.glob("kf_*.npz")), f"no painted pictures in {street}"
def beside(name): return next((d / name for d in (street, street.parent) if (d / name).exists()), None)     # a file that came with the street
def told(option, name): return G.get(option) or (beside(name).read_text().strip() if beside(name) else None)
SPEC = ROOT / "specs" / (told("spec", "spec.txt") or "coral_mile"); assert SPEC.is_dir(), SPEC
save = None if MODE != "walk" or G.get("save", "none" if TEST and not SCOUT else "") == "none" else Path(G.get("save") or ROOT / f"live/out/saves/{street.name}")
crowd, cars = int(G.get("people", 0 if SCOUT else 5)), int(G.get("cars", 0))      # on ways found in the engine's own walls and floors
n = 2 if MODE == "walk" else int(G.get("chunk", 2))
RUN = ROOT / f"live/out/runs/{time.strftime('%Y%m%d_%H%M%S')}_{MODE}"
R = LiveRenderer(chunk=n, window={1: 9, 2: 8, 3: 9}[n], sink={1: 3, 2: 2, 3: 3}[n], start=[1000.0, 625.0] if MODE == "draw" else 400.0)


quit_, FIXED = threading.Event(), G.get("test") in ("block", "off", "out", "again", "door")
HALF, LEG = [(0, -20.0, False)] * 9, [(1, 0.0, False)] * 15                    # half a turn to the right; 15 chunks of 8 frames = 7 m
ROUTE = {"off": [(0, 0.0, False)] * 2 + LEG * 4 + HALF + LEG * 2,
         "block": [(0, 0.0, False)] * 2 + LEG * 2 + LEG[:5] + HALF + LEG * 2 + LEG[:5] + HALF + LEG,
         "out": [(0, 0.0, False)] * 3 + [(0, -16.0, False)] * 2 + LEG + HALF + LEG + HALF + LEG, "again": HALF + LEG + HALF + LEG,
         "door": [(0, 0.0, False)] * 2 + LEG + LEG[:7] + [(0, 0.0, True)] + [(0, 0.0, False)] * 2 + LEG[:5] + [(0, 0.0, False)] * 3 + HALF + [(0, 0.0, False)] * 2 + LEG[:9] + HALF + [(0, 0.0, False)] * 2}


class Player:
    """Keys in, camera poses out. Walls, floor and doors come from Neon's world."""

    def __init__(self, world, spots=None):
        self.w, self.p, self.spots, self.z = world, world.player, spots, world.player.pos[2]
        world.WALK_SPEED, world.MAX_PITCH = WALK, np.radians(25)
        self.walked, self.pace = 0.0, 0.0
        self.scout, self.route = None, []                                      # fixed route: (forward, degrees to turn left, use) per chunk
        self.keys, self.change, self.mouse, self.use, self.lock = (0, 0, 0, 0), 0, [0.0, 0.0], False, threading.Lock()

    def press(self, keys):
        """Called by the window. True if this is a change; `change` counts them."""
        with self.lock:
            if keys == self.keys: return False
            self.keys, self.change = keys, self.change + 1; return True

    def ahead(self, frames, extra=0):
        """Poses for the next frames if the keys stay as they are; `extra` more are only looked at, not walked.
        -> poses, number of the last key change they answer, door that was used."""
        with self.lock: (f, s, t, u), (mx, my), use, change = self.keys, self.mouse, self.use, self.change; self.mouse, self.use = [0.0, 0.0], False
        if self.scout:
            step = next(self.scout, None)
            if step is None: quit_.set(); step = (0, 0.0, False)
            f, turned, use = step; mx, my, s, t, u = -turned / MOUSE, 0.0, 0, 0, 0
        elif self.route: f, turned, use = self.route.pop(0); mx, my, s, t, u = -turned / MOUSE, 0.0, 0, 0, 0
        elif FIXED: f = s = t = u = 0; quit_.set()
        out, p, turn, look, door = [], self.p, np.radians(TURN / FPS), np.radians(MOUSE) / frames, None
        for i in range(frames + extra):
            if i == frames: keep, z = copy.deepcopy(vars(p)), (self.z, self.walked, self.pace)
            was, mouse = list(p.pos), i < frames
            r = self.w.step(dict(forward=f, right=s, yaw_delta=-t * turn - mx * look * mouse, pitch_delta=u * turn - my * look * mouse, interact=use and i == 0), 1 / FPS)
            door = r["triggered_affordance"] or door
            if self.spots is not None:                                         # stay where the street has been painted
                far = lambda q: np.hypot(*(self.spots - q[:2]).T).min()
                if far(p.pos) > max(REACH, far(was)): p.pos = was
            self.z += (p.pos[2] - self.z) * .12                                # the stored floor is bumpy: ease the eye over it
            gone = float(np.hypot(p.pos[0] - was[0], p.pos[1] - was[1])); self.walked += gone; self.pace += (min(1.0, gone * FPS / WALK) - self.pace) * .12; self.pace *= self.pace > .004
            if FILMED: up, side, yaw, tilt, lean = sway(self.walked, self.pace)
            else: up = side = yaw = tilt = lean = 0.0
            c = look_pose((p.pos[0] + side * np.sin(p.yaw), p.pos[1] - side * np.cos(p.yaw), self.z + p.eye_height + up), np.degrees(p.yaw) + yaw, np.degrees(p.pitch) + tilt)
            if lean: a, b = np.cos(np.radians(lean)), np.sin(np.radians(lean)); c[:3, :3] = c[:3, :3] @ np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]], np.float32)
            out.append(c)
        if extra: vars(p).update(keep); self.z, self.walked, self.pace = z
        return out, change, door


class Spot:
    """draw and keep: the painted pictures of one spot, with people drawn over them."""

    def __init__(self, hint, folk): self.m, self.K, self.folk = hint, hint.frames[0].K, folk

    def see(self, poses, t, where, h=704, w=1280):
        pic, who = [], []; k = torch.as_tensor(self.K).clone().float(); k[0] *= w / 1280; k[1] *= h / 704
        for i, c in poses:
            r = self.m.render(c, k, h, w, **where); f = fill_holes(r["rgb"], r["known"], r["depth"]); m = None
            if self.folk: f, m = self.folk.over(f, r["depth"], c, k, t + i / FPS)
            pic.append(f); who.append(m)
        return torch.stack(pic).clamp(0, 1), torch.stack(who) if self.folk else None

    def step(self, poses, ahead, t, where, zone, inside):
        m, at = len(poses), list(enumerate(poses + ahead)); first = R.at == 0
        if MODE == "draw": return R.draw(self.see(at[0:m:4] if first else at[3:m:4], t, where, 480, 832)[0], self.see(at[:1], t, where)[0][0] if first else None), {}
        pic, who = self.see(at, t, where); return R.chunk(pic[:m], pic[m:], masks=[(who[:m] > 0, .83333)] if self.folk else None), {}

    def rest(self, spare): return False


class Street:
    """walk: recall what was seen, draw and remember the rest. Walls come from the painted places, never from the frames drawn (world.absorb)."""

    def __init__(self, hint, lifter, scene, world, folk=None):
        self.folk = folk
        self.rec, self.world = Recall(hint, lifter, hint.frames[0].K), world
        if getattr(world, "film", None) is not None: self.rec.film = world.film
        world.film = self.rec.film; self.walled = len(world.film.frames); self.w = Walker(R, self.rec, scene)
        self.air = Air(hint.sky, blows=np.degrees(world.player.yaw) + 70, clouds=6 * WIND, leaves=WIND) if WIND else None
        if self.air: self.rec.sky_hold = 0.55
        self.w.cuts = set(G.get("cut", "film,look,pass").split(",")) - {""}; self.rec.spare = "film" in self.w.cuts; self.rec.faint = G.get("faint", "1") == "1"; self.rec.home = float(G.get("home", 1))
        self.detail = Direct(self.rec, self.air) if G.get("direct", "0") == "1" else Detail(self.rec, self.air) if G.get("detail", "0") == "1" else None
        self.w.true = {"1": "all", "0": False}.get(G.get("true", "1"), G.get("true"))

    def step(self, poses, ahead, t, where, zone, inside):
        when = {id(p): t + i / FPS for i, p in enumerate(poses + ahead)}
        if self.air: self.w.air = lambda rgb, depth, p: self.air(rgb, depth, p, self.rec.K, when[id(p)])
        over = (lambda rgb, depth, p: self.folk.over(rgb, depth, p, self.rec.K, when[id(p)], shadows=True)) if self.folk else None
        if over and inside:                                                    # from a room they are only seen through an open door
            ways = [d for d in self.rec.doors if d.sky and any(d.turned(p) > 0 for p in poses + ahead)]
            over = self.through(over, ways) if ways else None
        if self.detail is None: return self.w.step(poses, ahead=ahead, later=True, zone=zone, over=over, **where)
        who, draw = {}, over; self.detail.when = when
        def noted(rgb, depth, p): r = draw(rgb, depth, p); who[id(p)] = r[1]; return r
        self.rec.kept = {}; f, info = self.w.step(poses, ahead=ahead, later=True, zone=zone, over=noted if draw else None, **where)
        kept, self.rec.kept = self.rec.kept, None
        there = lambda k, b: who[id(poses[k])] if id(poses[k]) in who else draw(b["rgb"], b["depth"], poses[k])[1]
        return self.detail(f, poses, kept=kept, people=there if draw else None, **where), info        # memory has its own copy of the model's frame

    def through(self, over, doors):
        def look(rgb, depth, p):
            c = self.rec.hint._t(p); rays = pixel_rays(self.rec.K, *depth.shape) @ c[:3, :3].T
            gap = torch.stack([d.gap(c[:3, 3], rays)[3] for d in doors]).any(0); pic, who = over(rgb, depth, p)
            return torch.where(gap[..., None], pic, rgb), who * gap
        return look

    def doors(self, poses, swing):
        """What the recorder has to know about the doors here. swing: {key: (poses since it began to move, opening)}"""
        out = []
        for d in self.world.doorways():
            turn, (age, opening) = {}, swing.get(d["key"], (SWING, True))
            if age < SWING:
                for i, p in enumerate(poses): x = min(1.0, (age + i + 1) / SWING); x = x * x * (3 - 2 * x); turn[id(p)] = x if opening else 1 - x
            out.append(Door(d, self.rec.hint._t, turn))
        self.rec.doors = out

    def rest(self, spare: float):
        """After a chunk: store one frame, more while there is time. -> did it do anything"""
        busy = bool(self.w.wait)
        if busy: self.w.settle(1)
        while self.w.wait and spare > 0.1: t = time.perf_counter(); self.w.settle(1); spare -= time.perf_counter() - t
        for f in self.rec.film.frames[self.walled:]:
            self.world.absorb(f); self.walled += 1                             # adds walls only round places painted during play
        return busy


beyond = prof = None
frames, log = deque(), {"make": [], "rest": [], "recalled": [], "doors": [], "zones": [], "redrawn": [], "off": [], "free": [], "error": None}; pace = [1 / FPS]
def work(view, me, texts):
    cost, first, t0, text, swing = 0.3, True, 0.0, None, {}
    try:
        while not quit_.is_set():
            spare = len(frames) * pace[0] - cost - 0.03
            if spare > 0:                                                      # look at the keys as late as we can afford
                if not view.rest(spare): time.sleep(0.002)
                continue
            t = time.perf_counter(); m = 4 * n - (3 if first else 0)
            if view.folk: view.folk.tend(me.w.occupancy, me.p.pos, t0)
            poses, change, door = me.ahead(m, 3); tick = me.w.tick_state()
            if beyond: beyond.tend(me.p)
            if door: log["doors"].append(door["state_key"] + " " + door["state"]); swing[door["state_key"]] = (0, door["state"] == "open")
            if MODE == "walk": view.doors(poses, swing); swing = {k: (a + m, o) for k, (a, o) in swing.items() if a + m < SWING}
            if texts.get(tick["zone_id"], texts[None]) != text:                # each room has its own text; every street shares the launch scene
                text = texts.get(tick["zone_id"], texts[None]); R.set_prompt(text); log["zones"].append([round(t0, 2), tick["zone_name"]])
                if MODE == "walk": view.w.scene = text
            o, info = view.step(poses[:m], poses[m:], t0, dict(state=tick["state"], zones=me.w.own_zone_ids(), allow_sky=tick["allow_sky"]), tick["zone_id"], tick["zone_kind"] == "interior")
            o = (LENS(o) if FILMED else o).cpu().numpy(); first = False; t0 += m / FPS
            log["off"].append(getattr(R, "off", 0.0)); log["free"] += [(info["free"], info["passes"])] if "free" in info else []
            if prof: prof.end("recalled" if info.get("recalled") else "new")
            if info.get("bad") or info.get("tries", 1) > 1: log["redrawn"].append(dict(at=[round(float(v), 2) for v in poses[m - 1][:3, 3]], tries=info["tries"], still_bad=round(info["bad"], 2), near=round(info["near"], 3), empty=round(info["empty"], 3), picture=o[-1][::2, ::2].copy()))
            frames.extend((f, change, c, info.get("recalled")) for f, c in zip(o, poses)); dt = time.perf_counter() - t; log["make"].append(dt / m); log["recalled"].append(bool(info.get("recalled")))
            t = time.perf_counter(); view.rest(0); log["rest"].append((time.perf_counter() - t) / m)
            cost = max(dt, 0.9 * cost + 0.1 * dt); each = (time.perf_counter() - t + dt) / m
            pace[0] = max(1 / FPS, each * 1.02 if each * FPS > .97 else 0, pace[0] * .9)       # too slow for 24: play evenly slower, never stop and go
    except BaseException as e: log["error"] = e; quit_.set(); raise


SCRIPT = [(1, "."), (.53, "R"), (.5, "."), (5, "W"), (.3, "."), (3, "R"), (.3, "."), (5, "W"), (.3, "."), (3, "R"), (.3, "."), (5, "W"), (1, "E")] if MODE == "walk" else [(1.37, k) for k in ".WR.LSD"] * 4
KEY = {".": (0, 0, 0, 0), "E": (0, 0, 0, 0), "W": (1, 0, 0, 0), "S": (-1, 0, 0, 0), "D": (0, 1, 0, 0), "R": (0, 0, 1, 0), "L": (0, 0, -1, 0)}; UNTIL = np.cumsum([d for d, _ in SCRIPT])


def warm_up(hint, folk, lifter, world):
    """Run every path once on a throwaway memory, so nothing compiles while someone is walking."""
    c = world.camera_pose(); o = c[:3, 3]; yaw = np.degrees(world.player.yaw); at = lambda a: [look_pose(o, yaw + a)] * 8
    film = getattr(world, "film", None); world.film = None; where = dict(state={}, zones=None, allow_sky=True)
    for _ in range(2):
        view = Street(hint, lifter, "", world, folk) if MODE == "walk" else Spot(hint, folk); view.walled = 10 ** 9 if MODE == "walk" else 0; R.begin()
        for i in range(2 * R.window // n + 2):
            m = 4 * n - (3 if i == 0 else 0); q = at(30 * min(i, 5)) + at(30 * min(i, 5)); view.step(q[:m], q[m:m + 3], 0.0, where, None, False); view.rest(1)
    world.film = film; torch.cuda.empty_cache()


with gpu_lock():
    scene = Path(G["scene"]).read_text().strip() if "scene" in G else told("scene", "scene.txt") or json.loads(str(np.load(next(iter(sorted(painted.glob("kf_*.npz")))))["meta"]))["prompt"]
    bare = scene
    if crowd: scene = scene.replace("The street is quiet and empty.", "").strip() + " People in summer clothes walk along the pavements and cross the road."
    if "Unedited" not in scene or crowd: scene += " Unedited documentary video, first-person walking view."
    texts, P = {None: scene}, None
    if G.get("grow", "0") == "1" and MODE == "walk":
        from neural.imagine import Painter
        P = Painter(fast=True); P.encode(Beyond.prompts(bare))
    for a in ContextRouter.from_spec(SPEC).anchors if MODE == "walk" else []:
        if a.kind == "interior": texts[a.zone_id] = a.prompt.replace("Unedited documentary photograph.", "").strip() + " Unedited documentary video, first-person walking view."
    for v in texts.values(): encode_prompt(v)                                  # now, while the 11 GB text encoder still fits
    R.codec = G.get("codec", "small"); R.set_prompt(scene); R.to_gpu(); lifter = Lifter() if MODE == "walk" else None; back = save is not None and (save / "emergent_state.json").exists()
    if back and G.get("new") == "1": save.rename(save.with_name(f"{save.name}_{time.strftime('%Y%m%d_%H%M%S')}")); back = False
    if back: world = EmergentWorld.load(save, device="cuda", memory_cls=Painted); hint = world.memory; print(f"welcome back: {len(world.film.frames)} pictures of where you have been", flush=True)
    else:
        hint = Painted.load(painted); print(f"sky: {100 * mend(hint.sky):.0f}% mended", flush=True)      # once: a saved world keeps the sky it had
        world = EmergentWorld.from_spec(SPEC, device="cuda", memory=hint); world.hydrate_from_memory(snap_player_to_first=True)
        if beside("doors.json"): world.add_doors(json.loads(beside("doors.json").read_text()))
        else:
            for i in range(12 if hint.frames[0].spot is not None else 1): world.discover_doors(hint.frames[i], kf_id=i)     # a spot starts with its level views
        for f in hint.frames:                                                  # an untagged picture belongs to the place it was taken from
            if f.zone is None: f.zone = world.tick_state(c2w=f.c2w.cpu().numpy())["zone_id"]
    folk = Passers(crowd, cars, shapes=[Shape(q) for q in sorted(beside("cars").glob("*.npz"))] if cars and beside("cars") else (),
                   folk=[Person(q) for q in sorted(beside("people").glob("*.npz"))] if crowd and beside("people") and G.get("folk", "1") == "1" else (), alive=float(G.get("alive", ALIVE))) if crowd or cars else None
    if folk:                                                                   # people cast their shadows the way the painted street does
        if not beside("sun.json"):
            rooms = {q.zone_id for q in world.router.anchors if q.kind == "interior"}
            (street / "sun.json").write_text(json.dumps(find_sun([f for f in hint.frames if f.zone not in rooms])))
        light = json.loads(beside("sun.json").read_text()); print("sun", light, flush=True)
        if light["sure"]: folk.shine(light["sun"])
    print("warming up", flush=True); warm_up(hint, folk, lifter, world)
    view = Street(hint, lifter, scene, world, folk) if MODE == "walk" else Spot(hint, folk)
    if G.get("prof") == "1": prof = watch(R, view, torch.cuda.synchronize)
    if folk: folk.tend(world.occupancy, world.player.pos, 0.0, wait=True)
    if P is not None: P.load(); beyond = Beyond(world, hint, lifter, P, bare, hint.frames[0].K.cpu().numpy(), lambda s: print(s, flush=True))
    me = Player(world, None if MODE == "walk" else np.stack([f.c2w.cpu().numpy()[:2, 3] for f in hint.frames]))
    spots = beside("spots.json"); places = [(*q["pos"][:2], q["zone"]) for q in json.loads(spots.read_text())] if spots else [(*v[1:], v[0]) for v in {f.spot: (f.zone, *f.c2w[:2, 3].tolist()) for f in hint.frames}.values()]
    if MODE == "walk" and float(G.get("room", 2)): limit(world, places, float(G.get("room", 2)), lambda s: print(s, flush=True))
    if SCOUT: quick = Scout(me, places, lambda s: print(s, flush=True), rooms=SCOUT != "streets", streets=SCOUT != "rooms"); me.scout = quick.run()
    if FIXED:
        me.route = list(ROUTE[G["test"]])
        if G["test"] in ("block", "off") and told("way", "way.txt"):                    # face down the street first
            by = (float(told("way", "way.txt")) - np.degrees(me.p.yaw) + 180) % 360 - 180; k = int(np.ceil(abs(by) / 20)); me.route[2:2] = [(0, by / max(k, 1), False)] * k + [(0, 0.0, False)]
    R.begin(); torch.cuda.reset_peak_memory_stats(); RUN.mkdir(parents=True); tel = TelemetryLogger(RUN / "frames.jsonl", build_tag=f"live_{MODE}{4 * n}"); keylog = (RUN / "keys.jsonl").open("w")
    pygame.init(); win = pygame.display.set_mode((1280, 704), 0 if TEST else pygame.SCALED | pygame.RESIZABLE); pygame.display.set_caption("Same Street")
    if not TEST: pygame.event.set_grab(True); pygame.mouse.set_visible(False); pygame.mouse.get_rel()
    font = pygame.font.Font(None, 24); th = threading.Thread(target=work, args=(view, me, texts), daemon=True); th.start()
    # The first chunk has only 4*n-3 frames. Pacing can pause the
    # producer until the display consumes one of them.
    while not frames and not quit_.is_set(): time.sleep(0.005)
    alive = nxt = t0 = time.perf_counter(); shown, lost, late, dry, wait, delay, shots, film, used = 0, 0, 0, 0.0, deque(), [], [], [], False
    while not quit_.is_set():
        now = time.perf_counter(); el = now - t0
        if el > float(G.get("secs", UNTIL[-1] if TEST and not FIXED and not SCOUT else 1e9)): quit_.set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT or e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE: quit_.set()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_e: me.use = True
        if FIXED or SCOUT: keys = me.keys
        elif TEST:
            name = SCRIPT[min(int(np.searchsorted(UNTIL, el, "right")), len(SCRIPT) - 1)][1]; keys = KEY[name]
            if name == "E" and not used: me.use = used = True
        else:
            k = pygame.key.get_pressed(); keys = (k[pygame.K_w] - k[pygame.K_s], k[pygame.K_d] - k[pygame.K_a], k[pygame.K_RIGHT] - k[pygame.K_LEFT], k[pygame.K_UP] - k[pygame.K_DOWN])
            dx, dy = pygame.mouse.get_rel()
            with me.lock: me.mouse[0] += dx; me.mouse[1] += dy
        if me.press(keys): wait.append((me.change, now, keys))
        if SCOUT: nxt = now
        if now < nxt: time.sleep(min(0.002, nxt - now)); continue
        if frames: alive = now
        elif TEST and now - alive > 20: log["error"] = RuntimeError("no new frame for 20 s"); quit_.set()      # never sit on the GPU lock
        if not frames: late += 1; dry += 0.004; nxt = now + 0.004; time.sleep(0.004); continue
        f, change, pose, old = frames.popleft(); nxt = max(nxt + pace[0], now)
        win.blit(pygame.image.frombuffer(f.tobytes(), (1280, 704), "RGB"), (0, 0)); shown += 1
        win.blit(font.render(f"{shown / max(el, 1e-6):.1f} frames/s   key to screen {np.mean(delay[-8:]) if delay else 0:.0f} ms" + ("" if old is None else "   recalled" if old else "   new"), True, (255, 255, 255), (0, 0, 0)), (8, 8)); pygame.display.flip()
        seen, ms = time.perf_counter(), None
        while wait and wait[0][0] <= change:                                   # the first frame made after this key change
            c, t, k = wait.popleft(); skipped = bool(wait) and wait[0][0] <= change          # changed again before a chunk could use it
            if not skipped: ms = (seen - t) * 1000; delay.append(ms)
            keylog.write(json.dumps(dict(change=c, keys=[int(v) for v in k], pressed_s=round(t - t0, 4), shown_s=round(seen - t0, 4), ms=round((seen - t) * 1000, 1), frame=shown - 1, skipped=skipped)) + "\n"); lost += skipped
        tel.log_frame(704, 1280, input_delays_ms=[] if ms is None else [ms], extra=dict(recalled=old, answers_change=change))
        if G.get("record") == "1": film.append((f, pose))
        if TEST and shown % 40 == 0: shots.append(f[::2, ::2])
    th.join(30 if log["error"] else None)                                                                  # nothing may still be drawing or storing when we save
    if beyond: beyond.close()
    while FIXED and frames: f, _, pose, old = frames.popleft(); film.append((f, pose)); shown += 1
    el = time.perf_counter() - t0; summary = tel.close(); keylog.close(); pygame.quit(); d = np.array(delay or [0]); mk, rs, rc = np.array(log["make"][5:]) * 1000 * 4 * n, np.array(log["rest"][5:]) * 1000 * 4 * n, np.array(log["recalled"][5:], bool)
    if prof: print(prof.table(), flush=True); (RUN / "prof.txt").write_text(prof.table() + "\n")
    res = dict(mode=MODE, street=str(street.relative_to(ROOT)) if street.is_relative_to(ROOT) else str(street), people=crowd, cars=cars, fps_shown=round(shown / el, 2), times_dry=late, seconds_dry=round(dry, 2), key_changes=len(delay), key_changes_skipped=lost, key_ms_mean=round(d.mean()), key_ms_worst=round(d.max()),
               chunk_ms_recalled=round(float(np.median(mk[rc]))) if rc.any() else None, chunk_ms_new=round(float(np.median(mk[~rc]))) if (~rc).any() else None, store_ms=round(float(np.median(rs))), recalled=round(float(rc.mean()), 2),
               pictures=len(world.film.frames) if MODE == "walk" else None, waiting=len(view.w.wait) if MODE == "walk" else None, doors=log["doors"], zones=log["zones"], new_chunks=int((~rc).sum()), one_pass=round(float(np.mean([p == 1 for _, p in log["free"]])), 2) if log["free"] else None, nearly_all_painted=round(float(np.mean([f < .05 for f, _ in log["free"]])), 2) if log["free"] else None, colour_off=[round(float(np.mean(q)), 3) for q in np.array_split(np.array(log["off"] or [0.0]), min(8, max(1, len(log["off"]))))], redrawn=[{k: v for k, v in r.items() if k != "picture"} for r in log["redrawn"]], missed=quick.missed if SCOUT else None, painted_on_the_way=beyond.made if beyond else None, beyond_error=beyond.error if beyond else None, end=[round(float(v), 2) for v in me.p.pos], peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1), error=repr(log["error"]) if log["error"] else None)
    if save and not log["error"]:
        while view.rest(1): pass
        t = time.perf_counter(); save.parent.mkdir(parents=True, exist_ok=True); world.save(save, film=view.rec.film); res["save_s"] = round(time.perf_counter() - t, 1); print(f"saved to {save}")
    (RUN / "run.json").write_text(json.dumps(dict(args=G, result=res, telemetry=summary), indent=2)); print(json.dumps(res)); print(RUN)
    if log["redrawn"]:
        from PIL import Image
        q = [r["picture"] for r in log["redrawn"]][-24:]; q += [np.zeros_like(q[0])] * (-len(q) % 4)
        Image.fromarray(np.vstack([np.hstack(q[i:i + 4]) for i in range(0, len(q), 4)])).save(RUN / "redrawn.jpg", quality=88)
    if shots:
        from PIL import Image
        columns = min(4, len(shots))
        q = len(shots) // columns * columns
        Image.fromarray(np.vstack([np.hstack(shots[i:i + columns]) for i in range(0, q, columns)])).save(RUN / "sheet.jpg", quality=88)
if film:
    from eval.capture import Capture
    Capture(RUN.name, np.stack([f for f, _ in film]), np.stack([p for _, p in film]).astype(float), hint.frames[0].K.cpu().numpy().astype(float), FPS).save(RUN)
if log["error"]: raise SystemExit(1)
