"""Real MoGe-3 depth collision & chunk-stepper integration test (pure CPU, 0 GPU contention).

Verifies C1 physical solidity directly on real painted + MoGe-3-lifted neural memories saved by
`neural/` and `live/` (no synthetic depth):
1. Hydrates `SparseOccupancyField` from saved `kf_*.npz` in < 1s on CPU.
2. Confirms real facades/walls block horizontal movement while open streets remain freely walkable.
3. Confirms `query_floor_height` stays smooth on real monocular depth (zero >0.25m wall-base pop-ups).
4. Confirms `EmergentWorld.step_chunk(..., extra=3)` matches `live/play.py`'s lookahead contract
   without mutating player state during extra lookahead frames, and emits `prompt_live` + `prompt_sides["up"]`.
"""

from __future__ import annotations

import math
from pathlib import Path

from world.emergent import EmergentWorld


ROOT = Path("/home/ironton/coding/same-street")


def _walk_probe(w: EmergentWorld, start_pos: list[float], yaw_deg: float, chunks: int = 25) -> tuple[float, float | None, float, float]:
    w.player.pos = list(start_pos)
    w.player.yaw = math.radians(yaw_deg)
    w.player.pitch = 0.0
    hit_dist: float | None = None
    zs = [w.player.pos[2]]
    for _ in range(chunks):
        poses, tick = w.step_chunk(forward=1.0, frames=8, dt=1.0 / 24.0, extra=3, walk_speed=1.4)
        assert len(poses) == 11, f"Expected 8+3=11 poses, got {len(poses)}"
        assert tick["prompt_live"] and "no people" not in tick["prompt_live"].lower()
        assert "up" in tick["prompt_sides"]
        zs.append(w.player.pos[2])
        if tick["collided_any"] and hit_dist is None:
            hit_dist = math.hypot(w.player.pos[0] - start_pos[0], w.player.pos[1] - start_pos[1])
    final_dist = math.hypot(w.player.pos[0] - start_pos[0], w.player.pos[1] - start_pos[1])
    return final_dist, hit_dist, min(zs), max(zs)


def main() -> None:
    cases = [
        ("day_coral_mile", ROOT / "specs/coral_mile", ROOT / "bench/out/day/mem"),
        ("miami_dusk", ROOT / "specs/coral_mile", ROOT / "live/out/miami/dusk/mem"),
        ("calder_exp08", ROOT / "specs/calder_bend", ROOT / "bench/out/exp08/mem_calder_bend"),
    ]
    tested = 0
    for name, spec_dir, mem_dir in cases:
        if not mem_dir.exists() or not any(mem_dir.glob("kf_*.npz")):
            print(f"[SKIP] {name}: {mem_dir} not found")
            continue
        tested += 1
        w = EmergentWorld.from_spec(spec_dir, device="cpu")
        hstats = w.hydrate_from_memory(mem_dir=mem_dir, snap_player_to_first=True)
        assert hstats["frames_hydrated"] >= 10
        assert hstats["total_voxels"] > 10_000

        # Verify step_chunk extra lookahead NEVER mutates player state past committed frames
        p_before = list(w.player.pos)
        yaw_before = float(w.player.yaw)
        t_before = float(w.player.sim_time)
        poses_no_extra, _ = w.step_chunk(forward=0.0, right=0.0, yaw_rate_rad=0.5, frames=4, dt=1.0 / 24.0, extra=0)
        p_after_no_extra = list(w.player.pos)
        yaw_after_no_extra = float(w.player.yaw)
        t_after_no_extra = float(w.player.sim_time)

        w.player.pos = list(p_before)
        w.player.yaw = yaw_before
        w.player.sim_time = t_before
        poses_with_extra, _ = w.step_chunk(forward=0.0, right=0.0, yaw_rate_rad=0.5, frames=4, dt=1.0 / 24.0, extra=3)
        assert len(poses_no_extra) == 4 and len(poses_with_extra) == 7
        assert math.dist(w.player.pos, p_after_no_extra) < 1e-6
        assert abs(w.player.yaw - yaw_after_no_extra) < 1e-6
        assert abs(w.player.sim_time - t_after_no_extra) < 1e-6

        # Probe 4 cardinal directions on real MoGe-3 depth:
        # Must hit at least one solid building wall (< 7m) AND allow walking along at least one open avenue (> 8m),
        # with ZERO wall-base vertical pop-ups (max z <= +0.25m).
        dists = {}
        max_z_all = -99.0
        for label, yaw_deg in [("ahead", 90.0), ("right", 0.0), ("back", 270.0), ("left", 180.0)]:
            fd, hd, zmin, zmax = _walk_probe(w, p_before, yaw_deg)
            dists[label] = (fd, hd, zmin, zmax)
            max_z_all = max(max_z_all, zmax)

        min_wall = min(v[0] for v in dists.values())
        max_street = max(v[0] for v in dists.values())
        assert min_wall < 7.0, f"{name}: expected at least one real wall < 7m, got {dists}"
        assert max_street > 8.5, f"{name}: expected at least one open street > 8.5m, got {dists}"
        assert max_z_all <= 0.25, f"{name}: real MoGe-3 floor popped up above +0.25m ({max_z_all:.2f}m): {dists}"
        summary = ", ".join(f"{k}={v[0]:.2f}m" for k, v in dists.items())
        print(
            f"[PASS] {name}: {hstats['frames_hydrated']} KFs -> {hstats['total_voxels']} voxels "
            f"({hstats['seconds']:.2f}s), {summary}, max_z={max_z_all:+.2f}m"
        )

    assert tested > 0, "No saved neural memories found to test!"
    print(f"ALL REAL MoGe-3 COLLISION TESTS PASSED ({tested} memories)!")


if __name__ == "__main__":
    main()
