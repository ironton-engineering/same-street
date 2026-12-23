"""Single-process integration test inside `neural/.venv/bin/python`:
Injects Claude's real `neural.memory.Memory` (loaded from `bench/out/mem_two`) into `EmergentWorld`.

Tests:
1. Shared single-memory injection (`EmergentWorld.from_spec(..., memory=mem)`).
2. Directional `prompt_sides` (`left`/`ahead`/`right`) rotating with heading + 0 quoted street names.
3. Real `MoGe-3` Calder Bend keyframes -> `EmergentWorld.on_keyframe(...)` -> real emergent collision
   occupancy + real Apache-2.0 GroundingDINO door discovery!
4. Diagnostic audit of `neural.memory.Memory` on the two edge cases Neon found:
   (a) sewer/underground sky & backface leak at z = -3.5m;
   (b) state default `None` vs `"closed"` after an affordance is discovered post-capture.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from neural.memory import Memory as NeuralMemory, look_pose
from world import EmergentWorld, GroundingDinoDetector


def main() -> None:
    root = Path("/home/ironton/coding/same-street")
    mem_dir = root / "bench/out/mem_two"
    assert mem_dir.exists(), f"Missing Claude's saved memory: {mem_dir}"

    mem = NeuralMemory.load(mem_dir, device="cuda")
    print(f"[INFO] Loaded Claude's real neural.memory.Memory from {mem_dir}: {len(mem.frames)} frames, {mem.bytes()/2**20:.1f} MiB")

    det = GroundingDinoDetector(device="cpu", box_threshold=0.30, text_threshold=0.25)
    ew = EmergentWorld.from_spec(root / "specs/calder_bend", device="cuda", memory=mem, affordance_detector=det)
    assert ew._is_neural_memory()

    # 1. Feed both real MoGe-3 keyframes into EmergentWorld.on_keyframe (add_to_memory=False since already in mem!)
    for idx, kf in enumerate(mem.frames):
        c2w_np = kf.c2w.cpu().numpy()
        K_np = kf.K.cpu().numpy()
        rep = ew.on_keyframe(
            {
                "id": idx,
                "rgb": kf.rgb,
                "depth": kf.depth,
                "conf": torch.isfinite(kf.depth).float(),
                "c2w": c2w_np,
                "K": K_np,
                "state": kf.state,
            },
            detect_affordances=True,
        )
        assert rep["accepted"] is True
        print(
            f"[REAL KF {idx}] voxels={rep['total_voxels']} accepted_pts={rep['accepted_pts']} "
            f"new_affordances={[a['state_key'] + ':' + a['label'] for a in rep['new_affordances']]}"
        )

    assert len(ew.occupancy) > 500, "Real MoGe-3 keyframes should populate rich emergent collision occupancy!"
    assert len(ew.affordances.items) >= 1, "Expected GroundingDINO to discover >= 1 real door on mem_two!"

    # 2. Verify directional prompt_sides + FOV-scoped prompt across a full 24-heading 360-deg spin
    seen_ahead = set()
    seen_light = set()
    for yaw_deg in range(0, 360, 15):
        ew.player.yaw = math.radians(yaw_deg)
        tk = ew.tick_state(h=704, w=1280)
        ps = tk["prompt_sides"]
        seen_ahead.add(ps["ahead"])
        seen_light.add(tk["lighting"])
        assert tk["prompt"].startswith("Standing "), f"Prompt must start with underfoot: {tk['prompt']}"
        assert "river" not in tk["prompt"].lower(), f"River leaked into Tram Street yaw={yaw_deg}: {tk['prompt']}"
        assert "canal" not in tk["prompt"].lower(), f"Canal leaked into Tram Street yaw={yaw_deg}: {tk['prompt']}"
        for sname in ("tram street", "quay street", "ferry row", "mill lane"):
            assert sname not in tk["prompt"].lower(), f"Street name {sname} leaked into prompt!"
        if yaw_deg in (0, 90, 180, 270):
            print(f"[HEADING {yaw_deg:5.1f} deg] {tk['prompt'][:130]}...")
    assert len(seen_ahead) >= 4, f"Directional prompts did not vary with heading: {seen_ahead}"
    assert len(seen_light) == 1, f"Lighting must be invariant across all headings: {seen_light}"

    # Verify visible_zones isolates subterranean sewer cleanly from street zones!
    tk_street = ew.tick_state(h=704, w=1280)
    assert tk_street["allow_sky"] is True and tk_street["zone_id"] in tk_street["visible_zones"]
    sewer_c2w_chk = look_pose((0.0, -20.0, -3.5 + 1.65), yaw_deg=90.0, pitch_deg=10.0)
    tk_sewer = ew.tick_state(h=704, w=1280, c2w=sewer_c2w_chk)
    assert tk_sewer["zone_kind"] == "subterranean" and tk_sewer["allow_sky"] is False
    assert tk_street["zone_id"] not in tk_sewer["visible_zones"], (
        f"Street zone leaked into sewer visible_zones: {tk_sewer['visible_zones']}"
    )
    print(f"[PASS] Zone visibility isolation: street visible={tk_street['visible_zones']} vs sewer visible={tk_sewer['visible_zones']}")

    # 3. Render through the SINGLE injected neural.memory.Memory via EmergentWorld.query_view + depth_at
    c2w0 = mem.frames[0].c2w.cpu().numpy()
    K0 = mem.frames[0].K.cpu().numpy()
    h, w = mem.frames[0].depth.shape
    t0 = time.perf_counter()
    v0 = ew.query_view(c2w=c2w0, K=K0, h=h, w=w)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    assert v0["warped_rgb"].is_cuda and float(v0["known"].float().mean().item()) > 0.90
    d_probe = ew.depth_at(c2w0, K0, h, w)
    assert d_probe.shape == (h, w)
    print(f"[PASS] Single injected neural.memory.Memory rendered via EmergentWorld in {ms:.2f} ms (known={float(v0['known'].float().mean()):.3f})")

    # 4. Save & reload EmergentWorld with injected neural.memory.Memory!
    with tempfile.TemporaryDirectory() as tmpd:
        save_p = Path(tmpd) / "saved_shared"
        ew.save(save_p)
        ew_rel = EmergentWorld.load(save_p, device="cuda")
        assert ew_rel._is_neural_memory() and len(ew_rel.memory.frames) == len(mem.frames)
        assert len(ew_rel.occupancy) == len(ew.occupancy)
        assert ew_rel.state == ew.state
    print("[PASS] Save/reload round-trip with injected neural.memory.Memory OK")

    # 5. Verify Claude's zone-filtered Memory API (zone= / zones= / allow_sky=False) eliminates sewer leak -> 0.0000!
    sewer_c2w = look_pose((0.0, 0.0, -3.5 + 1.65), yaw_deg=90.0, pitch_deg=10.0)
    # (a) A raw render without a zone filter is the negative control.
    assert all(f.zone is not None for f in mem.frames)
    assert not ew.query_view(c2w=sewer_c2w, K=K0, h=h, w=w)["known"].any()
    assert not torch.isfinite(ew.depth_at(sewer_c2w, K0, h, w)).any()
    r_sewer_untagged = mem.render(sewer_c2w, K0, h, w, ew.state, allow_sky=False)
    leak_untagged = float(r_sewer_untagged["known"].float().mean().item())
    sky_untagged = float((r_sewer_untagged["known"] & ~torch.isfinite(r_sewer_untagged["depth"])).float().mean().item())
    print(f"[DIAG no zone filter @ sewer z=-3.5m] known_leak={leak_untagged:.4f} (sky_leak={sky_untagged:.4f})")

    # (b) Zone-tagged street keyframes (zone=tk_street['zone_id']) rendered via EmergentWorld.query_view at sewer!
    z_mem = NeuralMemory(device="cuda")
    for kf in mem.frames:
        z_mem.add(kf.rgb, kf.depth, kf.c2w.cpu().numpy(), kf.K.cpu().numpy(), kf.own, kf.prompt, kf.state, zone=tk_street["zone_id"])
    ew_z = EmergentWorld.from_spec(root / "specs/calder_bend", device="cuda", memory=z_mem)
    v_sewer_z = ew_z.query_view(c2w=sewer_c2w, K=K0, h=h, w=w)
    leak_tagged = float(v_sewer_z["known"].float().mean().item())
    sky_tagged = float((v_sewer_z["known"] & ~torch.isfinite(v_sewer_z["warped_depth"])).float().mean().item())
    assert leak_tagged == 0.0 and sky_tagged == 0.0, f"Zone-filtered sewer leak must be 0.0000, got known={leak_tagged}, sky={sky_tagged}"
    # Verify street view STILL sees all zone-tagged street keyframes normally!
    v_street_z = ew_z.query_view(c2w=c2w0, K=K0, h=h, w=w)
    assert float(v_street_z["known"].float().mean().item()) > 0.90
    # Verify save/reload preserves zone tags on neural.memory.Memory!
    with tempfile.TemporaryDirectory() as tmpd:
        z_mem.save(Path(tmpd) / "zmem")
        z_mem_rel = NeuralMemory.load(Path(tmpd) / "zmem", device="cuda")
        assert all(f.zone == tk_street["zone_id"] for f in z_mem_rel.frames), "Memory.save/load dropped zone tags!"
    print(f"[PASS zone-filtered neural.memory.Memory @ sewer z=-3.5m] known_leak={leak_tagged:.4f}, sky_leak={sky_tagged:.4f}, street_known={float(v_street_z['known'].float().mean()):.3f}, zone save/reload OK")

    # (c) Verify trust=False gate rejects untrusted frames before building collision occupancy!
    vox_before = len(ew_z.occupancy)
    untrusted_rep = ew_z.on_keyframe(
        {
            "id": 99,
            "rgb": mem.frames[0].rgb,
            "depth": mem.frames[0].depth,
            "conf": torch.isfinite(mem.frames[0].depth).float(),
            "c2w": c2w0,
            "K": K0,
            "state": {},
            "trust": False,
        },
        detect_affordances=False,
    )
    assert untrusted_rep["accepted"] is False and len(ew_z.occupancy) == vox_before
    print("[PASS] trust=False keyframe rejected cleanly without mutating collision occupancy")

    first_key = next(iter(ew.affordances.items))
    # Exercise EmergentWorld.toggle_affordance directly against injected neural.memory.Memory!
    ew.toggle_affordance(first_key, open_state=False)
    r_before = mem.render(c2w0, K0, h, w, {})
    r_closed = mem.render(c2w0, K0, h, w, {first_key: "closed"})
    diff_closed = float((r_before["known"].float() - r_closed["known"].float()).abs().mean().item())
    assert diff_closed == 0.0, f"Expected 0.0000 diff for None vs 'closed', got {diff_closed}"
    print(f"[PASS neural.memory.Memory state None vs 'closed' on {first_key}] known_mask_diff={diff_closed:.4f}")

    # 6. Smoke-test NeuralWorldBridge.seed_first_keyframe (prompt= + zone= fix + single shared memory!)
    from world import NeuralWorldBridge

    class _DummyImaginer:
        def __init__(self, m, K_in):
            self.mem = m
            self.K = K_in

    fresh_mem = NeuralMemory(device="cuda")
    bridge = NeuralWorldBridge(root / "specs/calder_bend", _DummyImaginer(fresh_mem, K0), h=h, w=w, enable_affordances=False)
    assert bridge.world.memory is fresh_mem, "NeuralWorldBridge must share imaginer.mem as single memory!"
    kf0 = mem.frames[0]
    seed_rep = bridge.seed_first_keyframe(kf0.rgb, kf0.depth, K0)
    assert seed_rep["accepted"] and len(fresh_mem.frames) == 1
    assert fresh_mem.frames[0].prompt.startswith("Standing ")
    assert fresh_mem.frames[0].zone == 1, f"Expected seed_first_keyframe to tag zone=1, got {fresh_mem.frames[0].zone}"
    print(f"[PASS] NeuralWorldBridge.seed_first_keyframe OK (shared mem frames={len(fresh_mem.frames)}, zone={fresh_mem.frames[0].zone}, voxels={seed_rep['total_voxels']})")

    # 7. Also verify Coral Mile (Miami) on real live/out/miami/dusk/mem with zone-filtered sewer check!
    miami_mem_dir = root / "live/out/miami/dusk/mem"
    if miami_mem_dir.exists():
        mm = NeuralMemory.load(miami_mem_dir, device="cuda")
        mz = NeuralMemory(device="cuda")
        for f in mm.frames[:4]:
            mz.add(f.rgb, f.depth, f.c2w.cpu().numpy(), f.K.cpu().numpy(), f.own, f.prompt, f.state, zone=1)
        ew_m = EmergentWorld.from_spec(root / "specs/coral_mile", device="cuda", memory=mz)
        f0 = mm.frames[0]
        vm_st = ew_m.query_view(c2w=f0.c2w.cpu().numpy(), K=f0.K.cpu().numpy(), h=f0.depth.shape[0], w=f0.depth.shape[1])
        vm_sw = ew_m.query_view(c2w=look_pose((0.0, -20.0, -3.5 + 1.65), yaw_deg=90.0, pitch_deg=10.0), K=f0.K.cpu().numpy(), h=f0.depth.shape[0], w=f0.depth.shape[1])
        assert float(vm_st["known"].float().mean()) > 0.90 and float(vm_sw["known"].float().mean()) == 0.0
        print(f"[PASS] Coral Mile (Miami dusk mem): street_known={float(vm_st['known'].float().mean()):.3f}, sewer_leak={float(vm_sw['known'].float().mean()):.4f}")

    # 7. Also verify loading Claude's 24-KF full-turn memory (bench/out/exp08/mem_calder_bend) if present
    exp08_mem = root / "bench/out/exp08/mem_calder_bend"
    if exp08_mem.exists():
        m24 = NeuralMemory.load(exp08_mem, device="cuda")
        ew24 = EmergentWorld.from_spec(root / "specs/calder_bend", device="cuda", memory=m24)
        c2w_24 = m24.frames[0].c2w.cpu().numpy()
        K_24 = m24.frames[0].K.cpu().numpy()
        h24, w24 = m24.frames[0].depth.shape
        t0 = time.perf_counter()
        v24 = ew24.query_view(c2w=c2w_24, K=K_24, h=h24, w=w24)
        torch.cuda.synchronize()
        ms24 = (time.perf_counter() - t0) * 1000.0
        print(f"[PASS] Loaded 24-KF full-turn memory ({m24.bytes()/2**20:.1f} MiB): query_view @ {w24}x{h24} in {ms24:.2f} ms (known={float(v24['known'].float().mean()):.3f})")

    print("SHARED NEURAL MEMORY INTEGRATION TEST COMPLETE!")


if __name__ == "__main__":
    main()
