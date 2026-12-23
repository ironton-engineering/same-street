"""Compare registered image regions and depth at a matched return pose.

Callers supply object IDs and boxes. These checks do not recognize text or
certify the identity of an object in a new viewpoint. Use a distinct visit_id
per tour to collect evidence across views. A single call is a visit by default.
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
    sample: list
    focal_over_depth: list[float]


def _sample(rgb, box):
    """Retain spatial detail, including local changes with unchanged histograms."""
    x1, y1, x2, y2 = box
    # Vary the offset within each bin. Fixed centres can sample only even
    # pixels on a 128-pixel sign and miss a complete change of stripe direction.
    def indices(lo, hi):
        bins = np.arange(64)
        offset = ((bins * 37) % 64 + 0.5) / 64 if hi - lo > 64 else 0.5
        return np.floor(lo + (bins + offset) * (hi - lo) / 64).astype(int)
    return rgb[np.ix_(indices(y1, y2), indices(x1, x2))].astype(np.uint8)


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
        self.visit_id = None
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
        x0, y0, x_end, y_end = box_xyxy
        if not (0 <= x0 < x_end <= w and 0 <= y0 < y_end <= h) or not math.isfinite(score) or score <= 0:
            return None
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

        if object_id in self.sightings:
            return self.sightings[object_id]  # the first visit is immutable
        for key, old in self.sightings.items():
            if key != object_id and math.dist(old.world_xyz, pt_w) < 0.01:
                return None  # one physical anchor cannot count as two objects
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
            sample=_sample(rgb, box_xyxy).tolist(),
            focal_over_depth=[float(K[i, i]) / d_med for i in (0, 1)],
        )
        self.revisit_scores.clear()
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
        *,
        visit_id: str | None = None,
        zone: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Project every previously recorded P2 object into the return frame and score persistence."""
        h, w = depth.shape
        w2c = np.linalg.inv(np.asarray(c2w, dtype=np.float64)).astype(np.float32)
        if visit_id is None or visit_id != self.visit_id:
            self.revisit_scores.clear()
        self.visit_id = visit_id
        checked: dict[str, dict[str, Any]] = {}

        for oid, s in self.sightings.items():
            if zone is not None and s.zone != zone:
                continue
            pw = np.asarray(s.world_xyz, dtype=np.float32)
            pc = w2c[:3, :3] @ pw + w2c[:3, 3]
            z = float(pc[2])
            if z <= 0.25:
                continue
            u = float(K[0, 0]) * (float(pc[0]) / z) + float(K[0, 2]) - 0.5
            v = float(K[1, 1]) * (float(pc[1]) / z) + float(K[1, 2]) - 0.5
            if not (8 <= u < w - 8 and 8 <= v < h - 8):
                continue

            x1, y1, x2, y2 = s.box_xyxy
            sx, sy = (float(K[i, i]) / z / s.focal_over_depth[i] for i in (0, 1))
            # Offset the original box relative to the exact pixel used for the depth ray.
            du = u - sx * round((x1 + x2) / 2)
            dv = v - sy * round((y1 + y2) / 2)
            ret_box = [round(x1*sx + du, 4), round(y1*sy + dv, 4),
                       round(x2*sx + du, 4), round(y2*sy + dv, 4)]
            if min(ret_box[:2]) < 0 or ret_box[2] > w or ret_box[3] > h:
                continue
            iu, iv = int(round(u)), int(round(v))
            d_ret = float(depth[iv, iu])
            if not math.isfinite(d_ret) or d_ret <= 0:
                self.revisit_scores.pop(oid, None)
                continue
            depth_err = abs(d_ret - z)
            mean_r, _std_r, hist_r = _crop_signature(rgb, ret_box)
            h_sim = _hist_similarity(s.crop_hist, hist_r)
            rgb_l1 = float(np.mean(np.abs(np.asarray(s.crop_mean_rgb) - np.asarray(mean_r))))
            diff = np.abs(_sample(rgb, ret_box).astype(float) - np.asarray(s.sample)) / 255
            # Large local changes matter even on a small part of a sign.
            tile_error = float(diff.reshape(8, 8, 8, 8, 3).mean(axis=(1, 3, 4)).max())
            passed = tile_error <= 0.20 and diff.mean() <= 0.08 and (depth_err <= pos_tol_m) and (h_sim >= hist_min_sim) and (rgb_l1 <= rgb_max_l1)

            res = {
                "object_id": oid,
                "name": s.name,
                "depth_err_m": round(depth_err, 4),
                "max_tile_error": round(tile_error, 4),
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
            "visit_id": self.visit_id,
            "catalog_total": total,
            "first_visit_sighted": sighted,
            "revisit_evaluated": evaluated,
            "revisit_passed": passed,
            "p2_pass_all_20": (total == 20 and passed == total),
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
