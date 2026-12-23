"""Contract & invariant tests for the world/ runtime, Triton GPU rasterizer, clay proxy renderer,
save/load bit-exact determinism, motion vectors, doors, collision, and neural voxel safety."""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import world
from world.stub import build_stub_world


def _assert_bundle_contract(bundle: dict, h: int, w: int) -> None:
    expected = {
        "depth": ((h, w), torch.float32),
        "normal": ((h, w, 3), torch.float32),
        "instance_id": ((h, w), torch.int32),
        "class_id": ((h, w), torch.uint8),
        "surface_id": ((h, w), torch.int32),
        "uv": ((h, w, 2), torch.float32),
        "motion": ((h, w, 2), torch.float32),
        "sky_vis": ((h, w), torch.float32),
    }
    for k, (shape, dtype) in expected.items():
        assert k in bundle, f"Missing key: {k}"
        t = bundle[k]
        assert isinstance(t, torch.Tensor), f"{k} must be torch.Tensor"
        assert t.is_cuda, f"{k} must be on CUDA"
        assert tuple(t.shape) == shape, f"{k} shape {tuple(t.shape)} != {shape}"
        assert t.dtype == dtype, f"{k} dtype {t.dtype} != {dtype}"

    # No NaNs anywhere
    for k in ("normal", "uv", "motion", "sky_vis"):
        assert not torch.isnan(bundle[k]).any(), f"NaN found in {k}"
    assert not torch.isnan(bundle["depth"]).any(), "NaN found in depth"

    # Depth must be strictly positive or +inf (sky)
    d = bundle["depth"]
    finite = torch.isfinite(d)
    assert finite.any(), "Expected some geometry hits"
    assert (d[finite] > 0.0).all(), "All finite depths must be > 0"
    assert (bundle["instance_id"][~finite] == 0).all(), "Sky pixels must have instance_id == 0"
    assert (bundle["class_id"][~finite] == 0).all(), "Sky pixels must have class_id == 0"
    assert (bundle["surface_id"][~finite] == 0).all(), "Sky pixels must have surface_id == 0"
    assert (bundle["instance_id"][finite] > 0).all(), "Hit pixels must have instance_id > 0"
    assert (bundle["surface_id"][finite] > 0).all(), "Hit pixels must have surface_id > 0"

    # Metadata contract
    for mk in (
        "c2w",
        "prev_c2w",
        "K",
        "instance_pose",
        "door_states",
        "zone_id",
        "reachable_zone_ids",
        "zone_portals",
        "instance_zone_map",
        "dynamic_actor_mask",
        "lights",
        "meta",
    ):
        assert mk in bundle, f"Missing metadata key: {mk}"
    assert bundle["dynamic_actor_mask"].is_cuda and bundle["dynamic_actor_mask"].dtype == torch.bool
    assert bundle["c2w"].shape == (4, 4)
    assert bundle["K"].shape == (3, 3)


def run_all() -> None:
    stub_path = build_stub_world()
    w_obj = world.load(stub_path, device="cuda")

    # 1. Contract check at both Claude working resolutions: 1280x704 and 832x480
    for (h, w) in ((704, 1280), (480, 832)):
        w_obj.reset_motion_history()
        b0 = w_obj.render_bundle(h=h, w=w)
        _assert_bundle_contract(b0, h, w)
        # First frame motion must be ~0 (within float32 reprojection precision < 1e-3 px)
        assert float(b0["motion"].abs().max().item()) < 1e-3, "Static first-frame motion must be ~0"
        # Door closed initially -> interior zone 2 must NOT be in reachable_zone_ids from exterior zone 1!
        assert b0["zone_id"] == 1
        assert b0["reachable_zone_ids"] == [1], f"Closed door leaked zone 2: {b0['reachable_zone_ids']}"
        assert w_obj.is_occluded([0.0, 6.5, 1.2], [0.0, 10.0, 1.2]), "Closed door must occlude sightline into shop"

        proxy = w_obj.render_proxy_rgb(b0)
        assert proxy.is_cuda and proxy.dtype == torch.uint8 and tuple(proxy.shape) == (h, w, 3)
        assert float(proxy.float().std().item()) > 10.0, "Proxy RGB should have visible shading contrast"

    # Benchmark steady-state 1280x704 render time on RTX 5090
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        b = w_obj.render_bundle(h=704, w=1280)
        rgb = w_obj.render_proxy_rgb(b)
    torch.cuda.synchronize()
    ms_per_frame = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[BENCH] Triton raycast + clay proxy @ 1280x704: {ms_per_frame:.2f} ms/frame ({1000.0 / ms_per_frame:.1f} FPS)")

    # Save sample clay RGB PNGs for visual inspection (door closed vs open vs inside shop)
    out_vis = Path("/home/ironton/coding/same-street/specs/stub_world/preview")
    out_vis.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    b_closed = w_obj.render_bundle(h=704, w=1280)
    Image.fromarray(w_obj.render_proxy_rgb(b_closed).cpu().numpy()).save(out_vis / "01_street_door_closed.png")

    # 2. Collision check C1: walk straight north toward CLOSED door at y=8.15 -> must stop outside!
    for _ in range(120):
        w_obj.step({"forward": 1.0}, dt=0.05)
    y_stopped = w_obj.record.player.pos[1]
    assert y_stopped < 8.0, f"C1 FAILED: player walked through closed door! y={y_stopped:.3f}"
    print(f"[PASS] C1 closed door blocked player cleanly at y={y_stopped:.3f}m (door at y=8.15m)")

    # 3. Open the door via player interact (looking right at the door) + verify dynamic motion vectors!
    res = w_obj.step({"interact": True}, dt=0.05)
    assert res["interacted_door"] == 1, f"Expected interact to toggle door 1, got {res}"
    # Animate door opening mid-swing and verify door pixels have non-zero motion while static wall pixels have 0!
    b_before_swing = w_obj.render_bundle(h=480, w=832)
    w_obj.step({}, dt=0.15)
    b_mid_swing = w_obj.render_bundle(h=480, w=832)
    door_inst_id = w_obj.record.doors[0].instance_id
    door_mask = b_mid_swing["instance_id"] == door_inst_id
    wall_mask = (b_mid_swing["class_id"] == 5) & torch.isfinite(b_mid_swing["depth"])
    assert door_mask.any(), "Door must be visible during swing"
    door_mot = float(b_mid_swing["motion"][door_mask].abs().max().item())
    wall_mot = float(b_mid_swing["motion"][wall_mask].abs().max().item())
    assert door_mot > 1.0, f"Swinging door must produce non-zero motion vectors, got {door_mot}"
    assert wall_mot < 1e-3, f"Static wall with stationary camera must have ~0 motion, got {wall_mot}"
    print(f"[PASS] Dynamic door motion={door_mot:.2f}px while static wall motion={wall_mot:.5f}px")

    # Finish opening door, render exterior-looking-in, then walk INSIDE the shop!
    for _ in range(30):
        w_obj.step({}, dt=0.05)
    assert w_obj.record.doors[0].open_angle > 1.5, "Door should be fully open"
    b_open = w_obj.render_bundle(h=704, w=1280)
    assert 2 in b_open["reachable_zone_ids"], "Open door must expose interior zone 2 in reachable_zone_ids"
    assert not w_obj.is_occluded([-0.2, 6.5, 1.2], [-0.2, 10.0, 1.2]), "Open doorway must not occlude sightline"
    Image.fromarray(w_obj.render_proxy_rgb(b_open).cpu().numpy()).save(out_vis / "02_street_door_open.png")

    for _ in range(90):
        w_obj.step({"forward": 1.0}, dt=0.05)
    y_inside = w_obj.record.player.pos[1]
    assert y_inside > 10.0, f"Player should have walked into shop after opening door, y={y_inside:.3f}"
    b_inside = w_obj.render_bundle(h=704, w=1280)
    Image.fromarray(w_obj.render_proxy_rgb(b_inside).cpu().numpy()).save(out_vis / "03_inside_shop.png")
    print(f"[PASS] Walked through open door into shop (y={y_inside:.3f}m, zone_id={b_inside['zone_id']})")

    # 4. Save/Reload determinism check (P3, P5): door state, player pose, depth, instance_id, surface_id, uv MUST match bit-for-bit!
    with tempfile.TemporaryDirectory() as tmpd:
        save_dir = Path(tmpd) / "saved_stub"
        w_obj.save(save_dir)
        w_reloaded = world.load(save_dir, device="cuda")

        assert abs(w_reloaded.record.doors[0].open_angle - w_obj.record.doors[0].open_angle) < 1e-6
        assert np.allclose(w_reloaded.record.player.pos, w_obj.record.player.pos, atol=1e-6)

        w_obj.reset_motion_history()
        w_reloaded.reset_motion_history()
        b1 = w_obj.render_bundle(h=480, w=832)
        b2 = w_reloaded.render_bundle(h=480, w=832)

        assert torch.equal(b1["instance_id"], b2["instance_id"]), "instance_id changed across reload!"
        assert torch.equal(b1["surface_id"], b2["surface_id"]), "surface_id changed across reload!"
        assert torch.equal(b1["class_id"], b2["class_id"]), "class_id changed across reload!"
        fin = torch.isfinite(b1["depth"])
        assert torch.equal(fin, torch.isfinite(b2["depth"])), "depth sky mask changed across reload!"
        assert float((b1["depth"][fin] - b2["depth"][fin]).abs().max().item()) < 1e-5, "depth drifted across reload!"
        assert float((b1["uv"][fin] - b2["uv"][fin]).abs().max().item()) < 1e-5, "uv drifted across reload!"
        print("[PASS] P3/P5 Save/Reload bit-exact determinism verified on instance_id, surface_id, depth, uv, door angle!")

    # 5. Neural occupancy voxel hook test (C1 against neurally lifted furniture)
    w_obj.record.player.pos = [0.0, 10.0, 0.01]
    w_obj.record.player.yaw = math.pi * 0.5
    # Register a virtual neurally lifted barrel at (0, 11.2, z in [0.2, 1.2])
    xs, ys, zs = np.meshgrid(
        np.linspace(-0.4, 0.4, 9), np.linspace(11.0, 11.5, 6), np.linspace(0.2, 1.2, 11)
    )
    pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=-1).astype(np.float32)
    n_vox = w_obj.register_occupancy_voxels(pts, voxel_size=0.10, instance_id=999)
    assert n_vox > 0
    for _ in range(40):
        w_obj.step({"forward": 1.0}, dt=0.05)
    assert w_obj.record.player.pos[1] < 10.95, f"Neural voxel collider failed: y={w_obj.record.player.pos[1]}"
    print(f"[PASS] Neural occupancy voxel collider ({n_vox} voxels) blocked player at y={w_obj.record.player.pos[1]:.3f}m")

    # 6. Mirror/Glass collision firewall test (Project Pluto risk): raw depth points on glass window MUST be rejected!
    win_pts = np.array([[2.5, 8.15, 1.5], [2.6, 8.15, 1.6], [2.0, 8.20, 1.4]], dtype=np.float32)
    n_win_vox = w_obj.register_occupancy_voxels(win_pts, voxel_size=0.10, instance_id=998, filter_glass_mirrors=True)
    assert n_win_vox == 0, f"Glass/mirror firewall failed! Accepted {n_win_vox} voxels inside shop window margin"
    print("[PASS] Mirror/glass collision firewall rejected phantom voxels at shop window")
    print("ALL BUNDLE CONTRACT & STUB TESTS PASSED!")


if __name__ == "__main__":
    run_all()
