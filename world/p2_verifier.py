"""Automated, mesh-free P2 object persistence verifier (`P2Verifier`).

GOAL.md P2: "Signs, furniture, shop stock and other fixed objects stay put and look the same.
20 objects listed on the first visit are all found, unchanged, on return."

Works with ZERO pre-built 3D meshes:
- Loads any district's `p2_objects.json` (Calder Bend, Saffron Wells, or any E2 district).
- On first visit to a zone, locates objects via Apache-2.0 GroundingDINO + MoGe metric depth,
  recording each object's 3D world position, reference RGB crop, and appearance signature.
- On revisit (after walking around the block, 5/30 min away, or save/reload), projects each
  recorded 3D anchor into the return frame and scores positional & visual persistence.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class P2Sighting:
    object_id: str
    name: str
    zone: str
    world_xyz: list[float]
    first_kf_id: int
    crop_mean_rgb: list[float]
    crop_std_rgb: list[float]
    crop_hist: list[float]  # 24-bin normalized RGB histogram (8 per channel)
    box_xyxy: list[float]
    score: float


def _crop_signature(rgb: np.ndarray, box_xyxy: list[float]) -> tuple[list[float], list[float], list[float]]:
    h, w = rgb.shape[:2]
    x1 = max(0, min(w - 1, int(math.floor(box_xyxy[0]))))
    y1 = max(0, min(h - 1, int(math.floor(box_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(math.ceil(box_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(math.ceil(box_xyxy[3]))))
    crop = rgb[y1:y2, x1:x2].astype(np.float32) / 255.0
    mean = crop.reshape(-1, 3).mean(axis=0).tolist()
    std = crop.reshape(-1, 3).std(axis=0).tolist()
    hists = []
    for c in range(3):
        hc, _ = np.histogram(crop[..., c], bins=8, range=(0.0, 1.0))
        hc = hc.astype(np.float32)
        hc /= max(float(hc.sum()), 1.0)
        hists.extend(hc.tolist())
    return mean, std, hists


def _hist_similarity(h1: list[float], h2: list[float]) -> float:
    a = np.asarray(h1, dtype=np.float32)
    b = np.asarray(h2, dtype=np.float32)
    # Bhattacharyya coefficient in [0, 1] per channel averaged
    sim = 0.0
    for c in range(3):
        sim += float(np.sqrt(np.maximum(a[c * 8 : (c + 1) * 8] * b[c * 8 : (c + 1) * 8], 0.0)).sum())
    return sim / 3.0


class P2Verifier:
    """Mesh-free first-visit / return-visit P2 object persistence tracker & scorer."""

    def __init__(self, spec_dir: str | Path) -> None:
        self.spec_dir = Path(spec_dir)
        p2_path = self.spec_dir / "p2_objects.json"
        if not p2_path.exists():
            raise FileNotFoundError(f"Missing P2 catalog: {p2_path}")
        raw = json.loads(p2_path.read_text(encoding="utf-8"))
        self.district = str(raw.get("district", self.spec_dir.name))
        self.catalog: dict[str, dict[str, Any]] = {str(o["id"]): o for o in raw.get("objects", [])}
        self.sightings: dict[str, P2Sighting] = {}
        self.revisit_scores: dict[str, dict[str, Any]] = {}

    def record_first_visit(
        self,
        object_id: str,
        rgb: np.ndarray,
        depth: np.ndarray,
        box_xyxy: list[float],
        c2w: np.ndarray,
        K: np.ndarray,
        kf_id: int = 0,
        score: float = 1.0,
    ) -> P2Sighting | None:
        if object_id not in self.catalog:
            raise KeyError(f"Unknown P2 object_id: {object_id}")
        h, w = depth.shape
        cx_px = max(0, min(w - 1, int(round(0.5 * (box_xyxy[0] + box_xyxy[2])))))
        cy_px = max(0, min(h - 1, int(round(0.5 * (box_xyxy[1] + box_xyxy[3])))))
        # Robust median depth inside inner box
        x1 = max(0, min(w - 1, int(box_xyxy[0])))
        y1 = max(0, min(h - 1, int(box_xyxy[1])))
        x2 = max(x1 + 1, min(w, int(box_xyxy[2])))
        y2 = max(y1 + 1, min(h, int(box_xyxy[3])))
        d_patch = depth[y1:y2, x1:x2]
        fin = d_patch[np.isfinite(d_patch) & (d_patch > 0.2)]
        if len(fin) == 0:
            return None
        d_med = float(np.median(fin))
        ray_c = np.array(
            [(cx_px + 0.5 - float(K[0, 2])) / float(K[0, 0]), (cy_px + 0.5 - float(K[1, 2])) / float(K[1, 1]), 1.0],
            dtype=np.float32,
        )
        pt_w = (c2w[:3, :3] @ (ray_c * d_med) + c2w[:3, 3]).astype(np.float32)

        mean, std, hist = _crop_signature(rgb, box_xyxy)
        item = self.catalog[object_id]
        s = P2Sighting(
            object_id=object_id,
            name=str(item["name"]),
            zone=str(item["zone"]),
            world_xyz=pt_w.tolist(),
            first_kf_id=int(kf_id),
            crop_mean_rgb=mean,
            crop_std_rgb=std,
            crop_hist=hist,
            box_xyxy=[float(v) for v in box_xyxy],
            score=float(score),
        )
        self.sightings[object_id] = s
        return s

    def evaluate_return(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        c2w: np.ndarray,
        K: np.ndarray,
        pos_tol_m: float = 0.45,
        hist_min_sim: float = 0.78,
        rgb_max_l1: float = 0.14,
    ) -> dict[str, dict[str, Any]]:
        """Project every previously recorded P2 object into the return frame and score persistence."""
        h, w = depth.shape
        w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64)).astype(np.float32)
        checked: dict[str, dict[str, Any]] = {}

        for oid, s in self.sightings.items():
            pw = np.asarray(s.world_xyz, dtype=np.float32)
            pc = w2c[:3, :3] @ pw + w2c[:3, 3]
            z = float(pc[2])
            if z <= 0.25:
                continue
            u = float(K[0, 0]) * (float(pc[0]) / z) + float(K[0, 2]) - 0.5
            v = float(K[1, 1]) * (float(pc[1]) / z) + float(K[1, 2]) - 0.5
            if not (8 <= u < w - 8 and 8 <= v < h - 8):
                continue

            # Sample local patch around projected 3D anchor
            half_w = max(12.0, 0.35 * (s.box_xyxy[2] - s.box_xyxy[0]))
            half_h = max(12.0, 0.35 * (s.box_xyxy[3] - s.box_xyxy[1]))
            ret_box = [u - half_w, v - half_h, u + half_w, v + half_h]
            iu, iv = int(round(u)), int(round(v))
            d_ret = float(depth[iv, iu])
            if not math.isfinite(d_ret):
                continue
            depth_err = abs(d_ret - z)
            mean_r, _std_r, hist_r = _crop_signature(rgb, ret_box)
            h_sim = _hist_similarity(s.crop_hist, hist_r)
            rgb_l1 = float(np.mean(np.abs(np.asarray(s.crop_mean_rgb) - np.asarray(mean_r))))
            passed = (depth_err <= pos_tol_m) and (h_sim >= hist_min_sim) and (rgb_l1 <= rgb_max_l1)

            res = {
                "object_id": oid,
                "name": s.name,
                "depth_err_m": round(depth_err, 4),
                "hist_sim": round(h_sim, 4),
                "rgb_l1": round(rgb_l1, 4),
                "passed": bool(passed),
            }
            self.revisit_scores[oid] = res
            checked[oid] = res
        return checked

    def summary(self) -> dict[str, Any]:
        total = len(self.catalog)
        sighted = len(self.sightings)
        evaluated = len(self.revisit_scores)
        passed = sum(1 for r in self.revisit_scores.values() if r["passed"])
        return {
            "district": self.district,
            "catalog_total": total,
            "first_visit_sighted": sighted,
            "revisit_evaluated": evaluated,
            "revisit_passed": passed,
            "p2_pass_all_20": (total >= 20 and passed >= 20),
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "district": self.district,
                    "summary": self.summary(),
                    "sightings": {k: asdict(v) for k, v in self.sightings.items()},
                    "revisit_scores": self.revisit_scores,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return p
