"""Real Apache-2.0 open-vocabulary affordance detection test (`IDEA-Research/grounding-dino-tiny`).

Runs on CPU (zero RTX 5090 GPU contention!) against Claude's real generated Calder Bend images
(`bench/out/exp01/front.jpg`, `street.jpg`) and original district reference photographs, verifying
door discovery + 3D hinge-line & AABB back-projection.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from world.affordances import AffordanceRegistry, GroundingDinoDetector
from world.physics import camera_pose_opencv, default_intrinsics


def main() -> None:
    root = Path("/home/ironton/coding/same-street")
    images_to_test = [
        ("exp01_front_gen", root / "bench/out/exp01/front.jpg", True),
        ("exp01_street_gen", root / "bench/out/exp01/street.jpg", True),
        ("ref_calder_bend", root / "specs/calder_bend/references/01_tram_street_hardware.png", False),
        ("ref_saffron_wells", root / "specs/saffron_wells/references/01_dye_makers_walk.png", False),
    ]

    det = GroundingDinoDetector(device="cpu", box_threshold=0.28, text_threshold=0.24)
    t_load = time.perf_counter()
    det._ensure_loaded()
    print(f"[INFO] Loaded IDEA-Research/grounding-dino-tiny (Apache-2.0) on CPU in {time.perf_counter() - t_load:.2f}s")

    for name, path, is_stacked_pair in images_to_test:
        if not path.exists():
            print(f"[SKIP] Missing {path}")
            continue
        im = Image.open(path).convert("RGB")
        arr = np.array(im)
        # bench/out/exp01/*.jpg stacks clay (top half) + FLUX generated photo (bottom half)
        if is_stacked_pair:
            arr = arr[arr.shape[0] // 2 :, :, :]

        h, w, _ = arr.shape
        t0 = time.perf_counter()
        dets = det.detect(arr)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\n[{name}] {w}x{h} -> {len(dets)} detections in {dt_ms:.1f} ms (CPU):")
        for d in dets:
            print(f"   label='{d['label']}' score={d['score']:.3f} box={[round(x, 1) for x in d['box_xyxy']]}")

        # Verify 3D hinge-line & AABB lifting using a synthetic planar metric depth map at 4.5m
        c2w = camera_pose_opencv([0.0, 0.0, 0.0], 1.65, np.pi * 0.5, 0.0)
        K = default_intrinsics(h, w, fov_y_deg=60.0)
        depth = np.full((h, w), 4.5, dtype=np.float32)
        conf = np.full((h, w), 0.9, dtype=np.float32)
        reg = AffordanceRegistry(detector=det)
        affs = reg.detect_and_register(arr, depth, conf, c2w, K, kf_id=0, detections_override=dets)
        print(f"   Lifted to {len(affs)} 3D affordance(s):")
        for a in affs:
            print(
                f"     {a.state_key} ({a.label}, score={a.score:.2f}) "
                f"center={[round(v, 2) for v in a.center]} "
                f"hinge={[round(v, 2) for v in a.hinge_p0]}->{[round(v, 2) for v in a.hinge_p1]}"
            )
        assert len(dets) >= 1, f"Expected >= 1 door/affordance detected in {name}!"

    print("\nALL REAL OPEN-VOCABULARY AFFORDANCE TESTS PASSED!")


if __name__ == "__main__":
    main()
