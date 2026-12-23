"""Synthetic GPU regression suite for projection, collision, routing and serialization.

No complete MVP requirement is certified here. Even with a custom first image,
the remaining images, hatch and route are fixtures. No real absence is timed.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from world import EmergentWorld, Affordance


def _make_planar_keyframe(
    c2w: np.ndarray,
    K: np.ndarray,
    h: int,
    w: int,
    wall_dist: float = 4.0,
    floor_z: float = 0.0,
    wall_rgb: tuple[int, int, int] = (150, 92, 74),
    floor_rgb: tuple[int, int, int] = (86, 90, 94),
    door_rgb: tuple[int, int, int] | None = (42, 96, 62),
    mirror_patch: bool = False,
    state: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Synthesize a clean metric depth + normal + RGB keyframe purely in camera space (zero 3D mesh)."""
    ys = np.arange(h, dtype=np.float32) + 0.5
    xs = np.arange(w, dtype=np.float32) + 0.5
    xx, yy = np.meshgrid(xs, ys)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ray_c = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)
    R = c2w[:3, :3].astype(np.float32)
    cam_o = c2w[:3, 3].astype(np.float32)
    ray_w = ray_c @ R.T  # (H, W, 3)

    # Distance along ray to wall plane perpendicular to camera forward at `wall_dist`
    t_wall = np.full((h, w), wall_dist, dtype=np.float32)
    wall_n = np.broadcast_to((-c2w[:3, 2]).astype(np.float32), (h, w, 3)).copy()

    # Distance to horizontal floor plane at z = floor_z
    rz = ray_w[..., 2]
    hits_floor = rz < -1e-4
    t_floor = np.where(hits_floor, (floor_z - cam_o[2]) / np.where(hits_floor, rz, -1.0), np.inf).astype(np.float32)
    t_floor = np.where((t_floor > 0.2) & (t_floor < t_wall), t_floor, np.inf)

    is_floor = np.isfinite(t_floor)
    depth = np.where(is_floor, t_floor, t_wall).astype(np.float32)
    normal = np.where(is_floor[..., None], np.array([0.0, 0.0, 1.0], dtype=np.float32), wall_n).astype(np.float32)
    conf = np.full((h, w), 0.92, dtype=np.float32)

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[~is_floor] = wall_rgb
    rgb[is_floor] = floor_rgb

    # Paint distinct central doorway patch if requested (pixels roughly matching a 1.1m x 2.1m door at wall_dist)
    door_box = None
    if door_rgb is not None:
        x1, x2 = int(w * 0.42), int(w * 0.58)
        y1, y2 = int(h * 0.28), int(h * 0.80)
        rgb[y1:y2, x1:x2] = door_rgb
        door_box = [float(x1), float(y1), float(x2), float(y2)]

    # Optional adversarial bathroom mirror depth glitch: raw mono depth punches virtual hole behind wall,
    # while predicted normal contradicts depth finite-difference normal -> collision firewall must reject!
    if mirror_patch:
        mx1, mx2 = int(w * 0.64), int(w * 0.80)
        my1, my2 = int(h * 0.30), int(h * 0.62)
        # Virtual reflection depth jumps 4.5m deeper behind wall while surface normal tilts erratically
        depth[my1:my2, mx1:mx2] = wall_dist + 4.5
        normal[my1:my2, mx1:mx2] = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # disagrees with vertical wall
        conf[my1:my2, mx1:mx2] = 0.75

    return {
        "rgb": rgb,
        "depth": depth,
        "conf": conf,
        "normal": normal,
        "dynamic_mask": np.zeros((h, w), dtype=bool),
        "c2w": c2w.copy(),
        "K": K.copy(),
        "state": dict(state) if state else {},
        "door_box": door_box,
    }


def run_emergent_walk_and_sewer_suite(
    spec_dir: str | Path,
    h: int = 352,
    w: int = 640,
    imagine_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run component checks, including a continuous physics loop in a partly empty field."""
    ew = EmergentWorld.from_spec(spec_dir, device="cuda")
    district = ew.router.district_name
    print(f"\n=== Synthetic component checks: {district} ({spec_dir}) ===")

    # 1. C2 Hint-only StreetGraph Euclidean loop closure check (zero blocking walls!)
    closure_vec = ew.router.street_graph.loop_closure_vector()
    closure_err = math.hypot(closure_vec[0], closure_vec[1])
    assert closure_err < 1e-5, f"C2 street graph does not close! err={closure_err}"
    print(f"[PASS] Hint-only StreetGraph Euclidean loop closure error = {closure_err:.6f}m (4 streets)")

    # 2. Step 1 of Walk Test: Start on Street 0, verify directional prompt_sides (no quoted street names!)
    v0 = ew.query_view(h=h, w=w)
    assert v0["unseen_ratio"] > 0.99, "Fresh world must start completely unseen (zero pre-built mesh!)"
    assert set(v0["prompt_sides"].keys()) == {"left", "ahead", "right", "up"}
    assert "no people" in v0["prompt"].lower() and v0["prompt_live"] and "no people" not in v0["prompt_live"].lower()
    for side, txt in v0["prompt_sides"].items():
        assert txt and '"' not in txt and "'" not in txt, f"Side prompt '{side}' must be quote-free: {txt}"
    for st_edge in ew.router.street_graph.edges:
        assert st_edge.name.lower() not in v0["prompt"].lower(), f"Street name '{st_edge.name}' leaked into painter prompt!"

    # Verify depth-residual quality gate rejects bad copy paints (>8% residual or bad scale)!
    bad_kf = _make_planar_keyframe(v0["c2w"], v0["K"], h, w, state=v0["state"])
    bad_kf["resid_pct"] = 30.0
    bad_kf["scale"] = 1.83
    bad_res = ew.on_keyframe(bad_kf)
    assert bad_res["accepted"] is False, "Quality gate must reject 30% residual / 1.83 scale copy failure!"
    assert len(ew.memory) == 0 and len(ew.occupancy) == 0, "Rejected keyframe must not pollute memory or occupancy!"
    print(f"[PASS] Directional prompt_sides (left/ahead/right, 0 quoted street names) + 8% depth-residual quality gate OK")

    kf_closed = imagine_fn(v0) if imagine_fn else _make_planar_keyframe(
        v0["c2w"], v0["K"], h, w,
        wall_dist=3.5, floor_z=0.0,
        wall_rgb=(145, 84, 68), floor_rgb=(78, 82, 86), door_rgb=(36, 98, 58),
        mirror_patch=True, state=v0["state"],
    )
    dets = [{"box_xyxy": kf_closed["door_box"], "label": "wooden shop door", "score": 0.92}] if kf_closed.get("door_box") else []
    # Ingest twice from slight parallax offset to build strong multi-view consensus occupancy!
    res1 = ew.on_keyframe(kf_closed, detect_affordances=True, detections_override=dets)
    assert len(res1["new_affordances"]) == 1, f"Expected 1 emergent door affordance, got {res1['new_affordances']}"
    door_key = res1["new_affordances"][0]["state_key"]
    door_aff = ew.affordances.items[door_key]
    assert door_key.startswith("door:") and door_aff.state == "closed"
    assert math.dist(door_aff.hinge_p0, door_aff.hinge_p1) > 0.8, "Door must have a valid 3D vertical hinge line"

    # Second slight-offset keyframe to solidify walls via multi-view consensus & verify deduplication (no duplicate door!)
    ew.step({"right": 0.4}, dt=0.25)
    v0b = ew.query_view(h=h, w=w)
    kf_closed_b = _make_planar_keyframe(
        v0b["c2w"], v0b["K"], h, w,
        wall_dist=3.5, floor_z=0.0,
        wall_rgb=(145, 84, 68), floor_rgb=(78, 82, 86), door_rgb=(36, 98, 58),
        mirror_patch=True, state=v0b["state"],
    )
    res1b = ew.on_keyframe(
        kf_closed_b, detect_affordances=True,
        detections_override=[{"box_xyxy": kf_closed_b["door_box"], "label": "shop door", "score": 0.88}],
    )
    assert len(res1b["new_affordances"]) == 0, "Spatial deduplication must NOT spawn a duplicate door on revisit!"
    ew.step({"right": -0.4}, dt=0.25)
    print(f"[PASS] Emergent door '{door_key}' discovered from pixels+depth with hinge line & AABB (dedup OK)")

    # 3. C1 Collision check: walk forward toward the CLOSED crystallized wall/door -> MUST STOP!
    start_y = ew.player.pos[1]
    for _ in range(90):
        ew.step({"forward": 1.0}, dt=0.05)
    stopped_y = ew.player.pos[1]
    assert stopped_y < start_y + 3.45, f"C1 FAILED: player walked through crystallized wall/closed door! y={stopped_y:.2f} vs wall={start_y+3.5:.2f}"
    # Also verify mirror depth glitch behind wall (at wall_dist + 4.5m = start_y + 8.0m) was REJECTED by firewall!
    mirror_z_check = any(
        (key[1] * ew.occupancy.voxel_size > start_y + 6.0 and val[0] >= ew.occupancy.occ_threshold)
        for key, val in ew.occupancy._voxels.items()
    )
    assert not mirror_z_check, "Mirror collision firewall FAILED: phantom voxels created behind mirror!"
    print(f"[PASS] Synthetic depth collision blocked player at dy={stopped_y - start_y:.2f}m (wall at 3.5m); mirror firewall rejected 100% of phantom mirror depth")

    # 4. Step 2 & P3 Lossless State-Tagged Keyframe Toggling!
    # Step back to original view, measure closed-door warped pixel colour, open door, paint open-door keyframe!
    ew.step({"forward": -1.0}, dt=(stopped_y - start_y) / ew.WALK_SPEED)
    assert math.dist(ew.player.pos, [0.0, start_y, 0.0]) < 0.01
    v_closed_check = ew.query_view(h=h, w=w)
    cy, cx = h // 2, w // 2
    rgb_when_closed = v_closed_check["warped_rgb"][cy, cx].cpu().numpy()
    assert v_closed_check["coverage_mask"][cy, cx].item() > 0.4, "Closed door should be recalled from memory"
    assert rgb_when_closed[1] > rgb_when_closed[0], f"Expected green closed door RGB, got {rgb_when_closed}"

    # Toggle door OPEN -> doorway pixels drop to coverage ~ 0 while surrounding wall stays pinned!
    ew.toggle_affordance(door_key, open_state=True)
    assert ew.state[door_key] == "open"
    v_after_open = ew.query_view(h=h, w=w)
    wall_cover = float(v_after_open["coverage_mask"][cy, int(w * 0.20)].item())
    door_cover = float(v_after_open["coverage_mask"][cy, cx].item())
    assert wall_cover > 0.4, f"Opening door must NOT erase surrounding brick wall! wall_cover={wall_cover:.3f}"
    assert door_cover < 0.05, f"Opening door must invalidate stale closed-door pixels! door_cover={door_cover:.3f}"

    # Imagine & crystallize the OPEN-DOOR view (warm golden interior visible through open doorway!)
    kf_open = _make_planar_keyframe(
        v_after_open["c2w"], v_after_open["K"], h, w,
        wall_dist=3.5, floor_z=0.0,
        wall_rgb=(145, 84, 68), floor_rgb=(78, 82, 86), door_rgb=(235, 190, 95),
        state=v_after_open["state"],
    )
    ew.on_keyframe(kf_open, detect_affordances=False)

    # Now test lossless P3 toggling: close -> recalls green door; reopen -> recalls warm golden interior!
    ew.toggle_affordance(door_key, open_state=False)
    v_reclosed = ew.query_view(h=h, w=w)
    rgb_reclosed = v_reclosed["warped_rgb"][cy, cx].cpu().numpy()
    assert np.allclose(rgb_reclosed, rgb_when_closed, atol=0.08), f"Re-closing door lost original paint! {rgb_reclosed} vs {rgb_when_closed}"

    ew.toggle_affordance(door_key, open_state=True)
    v_reopen = ew.query_view(h=h, w=w)
    rgb_reopen = v_reopen["warped_rgb"][cy, cx].cpu().numpy()
    assert rgb_reopen[0] > 0.75 and rgb_reopen[1] > 0.60, f"Re-opening door lost open interior paint! {rgb_reopen}"
    print(f"[PASS] Synthetic state-tagged toggling: closed={rgb_reclosed.round(2).tolist()} <-> open={rgb_reopen.round(2).tolist()} (wall pinned cover={wall_cover:.2f})")

    # Verify player can now walk right THROUGH the open door carve volume!
    for _ in range(90):
        ew.step({"forward": 1.0}, dt=0.05)
    assert ew.player.pos[1] > start_y + 4.2, f"Open door failed to carve passage! y={ew.player.pos[1]:.2f}"
    print(f"[PASS] Walked cleanly through opened emergent doorway (dy={ew.player.pos[1] - start_y:.2f}m)")

    assert ew.player.room_id == door_aff.target_room
    for _ in range(90):
        ew.step({"forward": -1.0}, dt=0.05)
    assert ew.player.room_id is None
    assert math.dist(ew.player.pos[:2], [0, start_y]) < 0.01

    # Explicit test fixture. Player input never creates a portal.
    ew.player.pitch = -0.35
    y = start_y + 0.25
    fixture = Affordance("hatch:fixture", "hatch", "manhole", 1.0,
                         [-.4, y-.4, -1], [.4, y+.4, .25], [-.4, y, 0], [.4, y, 0],
                         [0, 0, 1], [0, y, 0], 0, [.4, .4, .7], locked=False)
    ew.affordances.register_affordance(fixture)
    manhole_aff = ew.interact_portal("hatch", open_state=True)
    assert manhole_aff is fixture
    hatch_key = manhole_aff.state_key
    assert ew.state[hatch_key] == "open"

    # Climb vertically down the manhole shaft to z = -3.5m!
    for _ in range(50):
        ew.step({"vertical": -1.0, "action_intent": "climb down manhole into storm sewer"}, dt=0.05)
    assert ew.player.pos[2] < -3.0, f"Player should have descended into sewer, z={ew.player.pos[2]:.2f}"
    sewer_pos = list(ew.player.pos)
    ew.player.pitch = 0.0

    # Query view down in the sewer: MUST have 0% street memory bleed-through and subterranean prompt!
    v_sewer = ew.query_view(h=h, w=w)
    assert v_sewer["zone_kind"] == "subterranean", f"Expected subterranean zone kind, got {v_sewer['zone_kind']}"
    assert v_sewer["discovered_live"] is True, "Sewer must be dynamically discovered live, never pre-authored!"
    assert v_sewer["unseen_ratio"] > 0.99, f"Street keyframes leaked into sewer! unseen={v_sewer['unseen_ratio']:.3f}"
    assert "sewer" in v_sewer["prompt"].lower() or "subterranean" in v_sewer["prompt"].lower()

    # Crystallize an unplanned brick storm sewer tunnel (distinct cool teal/dark-brick palette + floor at z_sewer)
    kf_sewer = _make_planar_keyframe(
        v_sewer["c2w"], v_sewer["K"], h, w,
        wall_dist=3.0, floor_z=sewer_pos[2],
        wall_rgb=(54, 78, 88), floor_rgb=(32, 46, 52), door_rgb=None,
        state=v_sewer["state"],
    )
    ew.on_keyframe(kf_sewer, detect_affordances=False)
    ew.on_keyframe(kf_sewer, detect_affordances=False)  # second view solidifies sewer walls!

    # Verify unplanned sewer wall stops player cleanly (C1 works underground too!)
    sy0 = ew.player.pos[1]
    for _ in range(60):
        ew.step({"forward": 1.0}, dt=0.05)
    assert ew.player.pos[1] < sy0 + 2.95, f"Sewer wall failed C1 collision! dy={ew.player.pos[1]-sy0:.2f}"
    print(f"[PASS] SEWER TEST part 1: unplanned descent to z={sewer_pos[2]:.2f}m -> live subterranean zone '{v_sewer['zone_name']}', 0% street bleed, sewer walls solid!")

    # Retrace the approach to the shaft, then climb to street level.
    ew.step({"forward": -1.0}, dt=(ew.player.pos[1] - sy0) / ew.WALK_SPEED)
    for _ in range(50):
        ew.step({"vertical": 1.0}, dt=0.05)
    assert math.dist(ew.player.pos, [0.0, start_y, 0.0]) < 0.01
    v_back_street = ew.query_view(h=h, w=w)
    assert v_back_street["zone_kind"] == "street"
    assert float(v_back_street["coverage_mask"][cy, cx].item()) > 0.4, "Street memory lost after sewer visit!"

    # Walk the hint rectangle with normal collision and bounded steps.
    # This tests movement only. Most of this field has no visual evidence.
    waypoints = ew.router.street_graph.waypoints_around_block((0.0, start_y))
    visited_streets = set()
    began = ew.player.sim_time
    for x, y, _ in waypoints[1:]:
        for _ in range(400):
            dx, dy = x - ew.player.pos[0], y - ew.player.pos[1]
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                break
            yaw = math.atan2(dy, dx)
            ew.step({"yaw_delta": yaw - ew.player.yaw, "forward": 1},
                    min(0.1, dist / ew.WALK_SPEED))
        else:
            raise AssertionError(f"Blocked on route to {(x, y)} at {ew.player.pos}")
        visited_streets.add(ew.tick_state()["zone_slug"])
    ew.step({"yaw_delta": math.pi / 2 - ew.player.yaw}, 0)
    assert len(visited_streets) == 4
    assert math.dist(ew.player.pos[:2], [0, start_y]) < 1e-5
    print(f"[PASS] Physics loop, {ew.player.sim_time - began:.2f} simulation seconds")
    before_save = ew.query_view(h=h, w=w)
    assert torch.allclose(before_save["warped_rgb"][cy, cx], v_reopen["warped_rgb"][cy, cx], atol=0.05)

    # Reload in the same process.
    with tempfile.TemporaryDirectory() as tmpd:
        save_dir = Path(tmpd) / f"saved_{district}"
        ew.save(save_dir)
        ew2 = EmergentWorld.load(save_dir, device="cuda")

        assert ew2.state == ew.state, f"State drifted across reload: {ew2.state} != {ew.state}"
        assert ew2.state[door_key] == "open" and ew2.state[hatch_key] == "open"

        # Compare street view before and after reload
        v_street_reload = ew2.query_view(h=h, w=w)
        diff_street = float((v_street_reload["warped_rgb"] - before_save["warped_rgb"]).abs().max().item())
        assert diff_street < 1e-5, f"Street memory drifted across save/reload! max_diff={diff_street}"

        # Test memory.depth_at probe API directly
        d_probe = ew2.memory.depth_at(v_street_reload["c2w"], v_street_reload["K"], h, w, current_state=ew2.state)
        assert d_probe.is_cuda and tuple(d_probe.shape) == (h, w) and torch.isfinite(d_probe[cy, cx])

        # Descend back into the unplanned SEWER after save/reload -> EXACT SAME sewer must return!
        for _ in range(50):
            ew2.step({"vertical": -1.0}, dt=0.05)
        assert math.dist(ew2.player.pos, sewer_pos) < 0.01
        v_sewer_reload = ew2.query_view(h=h, w=w)
        assert v_sewer_reload["zone_kind"] == "subterranean"
        assert v_sewer_reload["zone_id"] == v_sewer["zone_id"], "Reloaded sewer did not match original emergent zone_id!"
        sewer_rgb = v_sewer_reload["warped_rgb"][cy, cx].cpu().numpy()
        expected_sewer = np.array([54, 78, 88], dtype=np.float32) / 255.0
        assert float(v_sewer_reload["coverage_mask"][cy, cx].item()) > 0.4, "Reloaded sewer lost visual memory!"
        assert np.allclose(sewer_rgb, expected_sewer, atol=0.05), f"Reloaded sewer RGB mismatch: {sewer_rgb} vs {expected_sewer}"

    # Benchmark GPU Triton forward projector latency at 1280x704!
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        _ = ew.query_view(h=704, w=1280)
    torch.cuda.synchronize()
    ms_proj = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[PASS] Synthetic street and sewer reload checks. (Triton Z-buf project @ 1280x704: {ms_proj:.2f} ms / {1000.0/ms_proj:.0f} FPS)")

    return {
        "district": district,
        "loop_closure_err_m": closure_err,
        "door_key": door_key,
        "hatch_key": hatch_key,
        "sewer_zone_id": v_sewer["zone_id"],
        "project_ms_704p": ms_proj,
    }


def main() -> None:
    root = Path("/home/ironton/coding/same-street/specs")
    # Primary Miami-style District: Coral Mile (requested by the owner)
    r0 = run_emergent_walk_and_sewer_suite(root / "coral_mile")
    # Contrasting District (Northern industrial river town): Calder Bend
    r1 = run_emergent_walk_and_sewer_suite(root / "calder_bend")
    # Contrasting District (Arid desert medina): Saffron Wells
    r2 = run_emergent_walk_and_sewer_suite(root / "saffron_wells")
    print("\nSYNTHETIC COMPONENT CHECKS PASSED (no MVP certification)")
    print("Coral Mile:", r0)
    print("Calder Bend:", r1)
    print("Saffron Wells:", r2)


if __name__ == "__main__":
    main()
