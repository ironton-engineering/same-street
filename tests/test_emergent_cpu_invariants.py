"""Fast CPU-only invariant test suite (0 GPU contention) for emergent physics, mirror firewall,
street graph C2 closure, subterranean sewer routing, affordance 3D lifting, and telemetry."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from world import (
    AffordanceRegistry,
    ContextRouter,
    SparseOccupancyField,
    TelemetryLogger,
)
from world.physics import camera_pose_opencv, default_intrinsics


def main() -> None:
    root = Path("/home/ironton/coding/same-street/specs")

    # 1. Domain-agnostic ContextRouter + StreetGraph C2 closure on Coral Mile, Calder Bend & Saffron Wells
    for name in ("coral_mile", "calder_bend", "saffron_wells"):
        router = ContextRouter.from_spec(root / name)
        cv = router.street_graph.loop_closure_vector()
        assert math.hypot(cv[0], cv[1]) < 1e-6, f"{name} street graph failed loop closure: {cv}"
        assert len(router.street_graph.edges) == 4

        # Verify street-level routing & loop hint
        r_start = router.route([0.0, -20.0, 0.0], yaw=math.pi * 0.5)
        assert r_start["zone_kind"] == "street" and r_start["loop_hint"]

        # Verify ALL FIVE prompt rules across a full 24-heading 360-deg spin at Start Street!
        # Rule 1: opens with underfoot + standing position ("Standing ...")
        # Rule 2: strictly 64-deg FOV scoped -> ZERO river/canal/water/canyon/gorge leak at Start Street (0, -20, 0)!
        # Rule 3: strictly concrete visible facts -> ZERO meta phrases, ZERO street names, ZERO quotes!
        # Rule 4: identical invariant light & weather string on every single outdoor heading!
        lightings = set()
        underfoots = set()
        distinct_prompts = set()
        forbidden_leaks = (
            "blocking outward passage",
            "matching the street",
            "weathered architectural building facade",
            "the player ",
            "river",
            "canal",
            "canyon",
            "gorge",
        )
        for deg in range(0, 360, 15):
            r_h = router.route([0.0, -20.0, 0.0], yaw=math.radians(deg))
            p = r_h["prompt"]
            pl = p.lower()
            p_live = r_h["prompt_live"]
            assert p.startswith("Standing "), f"{name} yaw={deg}: prompt must open with underfoot standing: {p}"
            assert "no people" in pl and "no moving traffic" in pl, f"{name}: static prompt must exclude people/traffic: {p}"
            assert p_live and "no people" not in p_live.lower(), f"{name}: prompt_live must describe living street: {p_live}"
            assert set(r_h["prompt_sides"].keys()) == {"left", "ahead", "right", "up"}
            assert r_h["prompt_sides"]["up"].startswith("Looking "), f"{name}: prompt_sides['up'] missing upward view"
            assert '"' not in p and "'" not in p, f"{name} yaw={deg}: quote leaked into prompt: {p}"
            for bad in forbidden_leaks:
                assert bad not in pl, f"{name} yaw={deg}: forbidden/occluded phrase '{bad}' leaked into Start Street prompt: {p}"
            for edge in router.street_graph.edges:
                assert edge.name.lower() not in pl, f"{name} yaw={deg}: street name '{edge.name}' leaked: {p}"
            assert r_h["lighting"] in p, f"{name} yaw={deg}: invariant lighting missing from prompt"
            lightings.add(r_h["lighting"])
            underfoots.add(r_h["underfoot"])
            distinct_prompts.add(p)
        # Also verify steep upward pitch (+45 deg) routes cleanly to upward tower/sky view!
        r_up = router.route([0.0, -20.0, 0.0], yaw=math.pi * 0.5, pitch=math.radians(45.0))
        assert r_up["prompt"].startswith("Looking steeply upward"), f"{name}: pitch=+45 deg should use upward prompt: {r_up['prompt']}"
        assert len(lightings) == 1, f"{name}: outdoor lighting must be identical across all 24 headings, got {lightings}"
        assert len(underfoots) == 1, f"{name}: underfoot must be identical at same standing spot, got {underfoots}"
        assert len(distinct_prompts) >= 4, f"{name}: expected distinct directional prompts across 360 deg, got {len(distinct_prompts)}"

        # Verify natural west boundary (river / canyon) DOES appear when on West Street looking West,
        # and does NOT appear when standing on West Street with back turned looking East!
        r_west_out = router.route([-24.0, 0.0, 0.0], yaw=math.pi)
        r_west_in = router.route([-24.0, 0.0, 0.0], yaw=0.0)
        assert any(w in r_west_out["prompt"].lower() for w in ("river", "gorge", "canyon", "parapet")), (
            f"{name}: west boundary should appear when facing west on West Street: {r_west_out['prompt']}"
        )
        assert not any(w in r_west_in["prompt"].lower() for w in ("river", "gorge", "canyon")), (
            f"{name}: west boundary must NOT appear when facing east away from it: {r_west_in['prompt']}"
        )

        # Verify Rule 5 on unplanned subterranean sewer discovery at z = -3.5m!
        r_sewer = router.route([0.0, -20.0, -3.5], yaw=0.0, action_intent="climb down manhole into storm sewer")
        assert r_sewer["zone_kind"] == "subterranean" and r_sewer["discovered_live"] is True
        assert r_sewer["prompt"].startswith("Standing ")
        assert "sewer" in r_sewer["prompt"].lower() and "lit only by" in r_sewer["prompt"].lower()
        assert "drainage channel" in r_sewer["prompt"].lower()

        # Verify save/reload preserves discovered emergent sewer zone_id + visual_meta!
        router2 = ContextRouter.deserialize(router.serialize())
        r_sewer2 = router2.route([0.5, -19.5, -3.4], yaw=0.0)
        assert r_sewer2["zone_id"] == r_sewer["zone_id"]
        assert r_sewer2["prompt"] == r_sewer["prompt"]
        print(f"[PASS] {name}: StreetGraph C2 closure + 360-deg 5-rule prompt audit + live sewer + serialize OK")

    # 2. SparseOccupancyField: floor support, solid wall block, open door carve, mirror firewall
    occ = SparseOccupancyField(voxel_size=0.14, occ_threshold=1.2)
    h, w = 180, 320
    c2w = camera_pose_opencv([0.0, 0.0, 0.0], 1.65, math.pi * 0.5, 0.0)
    K = default_intrinsics(h, w, fov_y_deg=60.0)

    ys = np.arange(h, dtype=np.float32) + 0.5
    xs = np.arange(w, dtype=np.float32) + 0.5
    xx, yy = np.meshgrid(xs, ys)
    ray_c = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], -1)
    ray_w = ray_c @ c2w[:3, :3].T
    hits_fl = ray_w[..., 2] < -1e-4
    t_fl = np.where(hits_fl, -1.65 / np.where(hits_fl, ray_w[..., 2], -1.0), np.inf).astype(np.float32)
    t_fl = np.where((t_fl > 0.2) & (t_fl < 3.5), t_fl, np.inf)
    is_fl = np.isfinite(t_fl)
    depth = np.where(is_fl, t_fl, 3.5).astype(np.float32)
    normal = np.where(is_fl[..., None], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]).astype(np.float32)
    conf = np.full((h, w), 0.90, dtype=np.float32)

    # Inject mirror depth spike behind wall with conflicting normal -> MUST BE REJECTED!
    depth[40:100, 210:270] = 8.0
    normal[40:100, 210:270] = [0.0, 0.0, 1.0]

    occ.ingest_depth_frame(depth, c2w, K, normal_world=normal, confidence=conf, stride=2, min_confidence=0.5)
    occ.ingest_depth_frame(depth, c2w, K, normal_world=normal, confidence=conf, stride=2, min_confidence=0.5)

    # Floor at y=3.1m (visible inside 60 deg FOV from eye z=1.65m) holds player cleanly at z=0.00m
    fz = occ.query_floor_height(0.0, 3.1, 0.0)
    assert fz is not None and abs(fz) < 0.05, f"Expected crystallized floor near z=0.0, got {fz}"

    # Wall at y=3.5 stops player walking north
    px, py, hit = occ.resolve_horizontal_collision(0.0, 3.4, 0.0, radius=0.30)
    assert hit and py < 3.35, f"Wall failed to block player: py={py}, hit={hit}"

    # Mirror spike at y=8.0 produced ZERO solid voxels
    phantom = [k for k, v in occ._voxels.items() if k[1] * occ.voxel_size > 6.0 and v[0] >= occ.occ_threshold]
    assert not phantom, f"Mirror firewall leaked {len(phantom)} phantom voxels!"

    # Opening a door edit carves passage cleanly through y=3.5
    occ.add_or_toggle_edit("door", "door:1", center=[0.0, 3.5, 1.1], half_extents=[0.65, 0.40, 1.15], open_state=True)
    _, py_open, hit_open = occ.resolve_horizontal_collision(0.0, 3.5, 0.0, radius=0.30)
    assert (not hit_open) and abs(py_open - 3.5) < 1e-4, f"Open door failed to carve passage: py={py_open}"

    # Serialize/deserialize round-trip
    meta, arrs = occ.serialize()
    occ2 = SparseOccupancyField.deserialize(meta, arrs)
    assert len(occ2) == len(occ) and len(occ2.edits) == 1
    print(f"[PASS] SparseOccupancyField ({len(occ)} voxels): floor, wall, open-door carve, mirror firewall, reload OK")

    # 3. AffordanceRegistry 3D hinge-line lifting + deduplication + save/reload
    reg = AffordanceRegistry()
    det_door = [{"box_xyxy": [125.0, 35.0, 195.0, 145.0], "label": "door", "score": 0.85}]
    affs = reg.detect_and_register(np.zeros((h, w, 3), dtype=np.uint8), depth, conf, c2w, K, normal_world=normal, detections_override=det_door)
    assert len(affs) == 1 and affs[0].state_key == "door:1"
    # Second identical detection must deduplicate
    affs2 = reg.detect_and_register(np.zeros((h, w, 3), dtype=np.uint8), depth, conf, c2w, K, normal_world=normal, detections_override=det_door)
    assert len(affs2) == 0 and len(reg.items) == 1
    reg2 = AffordanceRegistry.deserialize(reg.serialize())
    assert "door:1" in reg2.items
    print("[PASS] AffordanceRegistry 3D lifting, hinge line, dedup, reload OK")

    # 4. TelemetryLogger + P2Verifier check (mesh-free 20-object catalog + revisit scoring)
    from world import P2Verifier
    for dname in ("coral_mile", "calder_bend", "saffron_wells"):
        pv = P2Verifier(root / dname)
        assert len(pv.catalog) == 20, f"{dname} must have 20 P2 objects"
        fake_rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        fake_rgb[40:100, 120:180] = (35, 110, 62)
        s = pv.record_first_visit("P2_01", fake_rgb, depth, [120, 40, 180, 100], c2w, K, kf_id=0)
        assert s is not None
        rev = pv.evaluate_return(fake_rgb, depth, c2w, K)
        assert rev["P2_01"]["passed"] is True and rev["P2_01"]["depth_err_m"] < 0.05
    with tempfile.TemporaryDirectory() as tmpd:
        log = TelemetryLogger(Path(tmpd) / "perf.jsonl", build_tag="cpu_test")
        for i in range(5):
            log.log_frame(h=704, w=1280, input_delay_ms=14.2 + i, frame_time_ms=16.6)
        summ = log.close()
        assert summ["frames"] == 5 and (Path(tmpd) / "perf.summary.json").exists()
    print("[PASS] P2Verifier (20-object mesh-free revisit scorer) + TelemetryLogger OK")
    print("ALL CPU EMERGENT INVARIANTS PASSED!")


if __name__ == "__main__":
    main()
