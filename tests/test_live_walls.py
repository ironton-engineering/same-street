"""Walls come from the painted places only: a recorded walk is played back, every picture the game stored on the way is offered to the world again,
and the way the player walked must stay free. Processor only.
  python tests/test_live_walls.py                 the rule on a made-up street
  python tests/test_live_walls.py <run folder>    <run>/play/frames.f64 and <run>/save/film, about 1 minute; also shows what the old rule did"""
import glob, json, math, sys, time; from pathlib import Path; from types import SimpleNamespace as N; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from world import EmergentWorld

SPEC = ROOT / "specs/coral_mile"


def rule():
    def frame(w, x, y, zone, spot=None, d=1.2):
        w.player.pos, w.player.yaw = [x, y, 0.0], math.pi / 2
        z = np.full((180, 320), d, dtype=np.float32)
        return N(depth=torch.from_numpy(z), own=torch.ones(z.shape, dtype=torch.bool), K=torch.from_numpy(w.default_intrinsics(*z.shape)).float(), c2w=torch.from_numpy(w.camera_pose()).float(), zone=zone, spot=spot, state={})
    mem = N(frames=[], edits={}, render=lambda *a, **k: None, invalidate=lambda *a, **k: None)
    w = EmergentWorld.from_spec(SPEC, device="cpu", memory=mem)
    mem.frames += [frame(w, 0.0, -20.0, 1, 0, 9.0), frame(w, 0.0, -10.0, 5, 1, 3.0)]
    w.hydrate_from_memory(snap_player_to_first=True)
    solid = lambda: {z: len(w.field(z)) for z in (None, 5, 6)}
    def film(x, y, zone, d=1.2):
        for dx in (0.0, 0.3, 0.6): w.player.room_id = zone if zone in (5, 6) else None; w.absorb(frame(w, x + dx, y, zone, None, d))
        w.player.room_id = None
    n = solid(); film(3.0, -20.0, 1); film(1.0, -10.0, 5); assert solid() == n, "a live frame added a wall in a painted place"
    film(60.0, -20.0, 1); assert solid() == n, "a live frame added a wall where nothing is painted"
    mem.frames.append(frame(w, 60.0, -20.0, 1, 2, 9.0)); film(60.0, -20.0, 1); assert solid()[None] > n[None], "round a place painted during play it may"
    k = len(w.field(None)); w._body, w._body_at = set(), None; w.player.pos = [66.0, -18.8, 0.0]; w._stand(); film(66.0, -20.0, 1)
    v = w.occupancy.voxel_size; assert len(w.field(None)) > k and not any((i, j) in w._body and (h + .5) * v > .3 for i, j, h in w.occupancy._voxels), "a wall where the player had stood"
    print("rule ok: nothing solid from live frames, except round places painted during play and never where the player has been")


def replay(run, old=False):
    from live.reach import limit
    opts = dict(o.split("=", 1) for o in json.loads((run / "play/process.json").read_text())["options"]); street = Path(opts["street"]); frames = []
    for p in sorted(glob.glob(str(street / "mem/kf_*.npz"))):
        d = np.load(p); m = json.loads(str(d["meta"])); t = torch.from_numpy
        frames.append(N(rgb=t(d["rgb"]), depth=t(d["depth"]).float(), c2w=t(d["c2w"]).float(), K=t(d["K"]).float(), own=t(d["own"]), zone=m.get("zone"), spot=m.get("spot"), state=m.get("state") or {}, prompt=""))
    w = EmergentWorld.from_spec(SPEC, device="cpu", memory=N(frames=frames, edits={}, render=lambda *a, **k: None, invalidate=lambda *a, **k: None))
    w.hydrate_from_memory(snap_player_to_first=True); w.add_doors(json.loads((street / "doors.json").read_text())); limit(w, [(*q["pos"][:2], q["zone"]) for q in json.loads((street / "spots.json").read_text())])
    if old: w._painted, w.off_body = {}, lambda p: np.ones(len(p), bool)
    P = np.fromfile(run / "play/frames.f64").reshape(-1, 18); P = P[:, :16].reshape(-1, 4, 4); track, look = P[:, :2, 3], P[:, :3, 2]
    events = [json.loads(l) for l in (run / "play/events.jsonl").read_text().splitlines()]; used = {e["frame"]: (e["key"], e["state"]) for e in events if e["what"] == "door_used"}
    stuck = next((e for e in events if e["what"] == "blocked" and "shop door" in e.get("name", "")), None); end = stuck["frame"] if stuck else len(P)
    film, i = {}, 0                                                              # which stored picture belongs to which moment
    for p in sorted(glob.glob(str(run / "save/film/kf_*.npz"))):
        d = np.load(p); c = d["c2w"]; far = np.hypot(*(track[i:] - c[:2, 3]).T) + 2 * (1 - look[i:] @ c[:3, 2]); hit = np.flatnonzero(far < 1e-3); i += int(hit[0] if len(hit) else far.argmin())
        m = json.loads(str(d["meta"])); film.setdefault(i, []).append(N(rgb=d["rgb"], depth=d["depth"].astype(np.float32), own=d["own"].astype(np.float32), c2w=c.astype(np.float32), K=d["K"].astype(np.float32), zone=m.get("zone"), state=m.get("state") or {}))
    size = lambda: sum(len(f) for f in (w.occupancy, *w.rooms.values())); before, been, taken = size(), {}, 0
    for n in range(end):
        for at in [k for k in used if k <= n and used[k]]: w.toggle_affordance(used[at][0], used[at][1] == "open"); used[at] = None
        (x, y), (a, b) = track[max(n - 1, 0)], track[n]; w._cross_door(x, y, a, b); w.player.pos[:2] = [float(a), float(b)]
        if hasattr(w, "_stand"): w._stand()
        been.setdefault((w.player.room_id, round(a * 5), round(b * 5)), (float(a), float(b), n))
        for f in film.get(n, ()): taken += bool(w.absorb(f)["accepted"])
    blocked = []
    for (room, *_), (a, b, n) in been.items():                                   # everywhere the player had been: does the body still fit there?
        x, y, _ = w.field(room).resolve_horizontal_collision(a, b, 0.0)
        if math.dist((x, y), (a, b)) > 0.1: blocked.append((n, room, round(a, 2), round(b, 2)))
    print(f"{'old rule' if old else 'new rule'}: {end} frames, {sum(map(len, film.values()))} stored pictures offered up to the end, {taken} added walls, {size() - before} new cells; {len(blocked)} of {len(been)} places the player had been are blocked now", blocked[:4])
    out = leave(w, stuck) if stuck else None
    if old and stuck:                                                            # and with the walls as the run itself saved them
        from world.depth_collider import SparseOccupancyField
        st, near = json.loads((run / "save/emergent_state.json").read_text()), w.field(5).near
        with np.load(run / "save/occupancy.npz") as z:
            for r in st["rooms"]: w.rooms[r] = SparseOccupancyField.deserialize(st["occupancy"], {k: z[f"room{r}_{k}"] for k in ("occ_coords", "occ_vals")})
        w.rooms[5].near, w.player.room_id = near, 5
        print("  the same with the walls the run saved:", end=""); leave(w, stuck)
    return blocked, out, taken


def leave(w, stuck):
    """The Tester's own player (tests/pilot.py) from where the run got stuck, out through the front door."""
    import tempfile; sys.path.insert(0, str(ROOT / "tests")); from pilot import Pilot; from pilot_dry import Me
    w.player.pos, w.player.yaw, w.player.room_id = list(stuck["pos"]), math.radians(stuck["yaw"]), 5; me = Me(w); p = Pilot(me, Path(tempfile.mkdtemp()), "start", .12); n = 0
    for f, left, use in p.through("hardware_shop", inward=False):
        for i in range(8): w.step(dict(forward=f, yaw_delta=math.radians(left) / 8, interact=use and i == 0), 1 / 24)
        n += 1
        if n > 400: break
    out = w.player.room_id is None; print(f"  from {stuck['pos'][:2]}, where the run got stuck: {'out on the street' if out else 'NOT out'}, at {np.round(w.player.pos[:2], 2)}, {n} chunks"); return out


if __name__ == "__main__":
    if len(sys.argv) < 2: rule()
    else:
        replay(Path(sys.argv[1]), old=True); blocked, out, taken = replay(Path(sys.argv[1]))
        assert not blocked and out is not False and not taken; print("replay ok: the way out stays free")
