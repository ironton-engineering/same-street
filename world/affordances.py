"""Open-vocabulary emergent affordance detector: finds doors, hatches, and manholes in generated keyframes.

No pre-authored list of doors or manholes: every interactive affordance is discovered directly from
a newly painted keyframe's RGB + MoGe-2 metric depth and registered with a 3D hinge line, 3D AABB,
surface normal, and stable state key (`door:<id>` or `hatch:<id>`).

Default detector backbone: `IDEA-Research/grounding-dino-tiny` (Apache-2.0, zero territorial limits,
natively loaded via `transformers`), running on CPU by default so it uses 0 VRAM and never blocks
the GPU rendering loop (optional `device="cuda"` supported).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np
import torch


DEFAULT_AFFORDANCE_QUERIES = [
    "door",
    "gate",
    "sewer manhole",
    "drain grate",
    "floor hatch",
]


def _is_valid_affordance_label(label: str) -> bool:
    low = label.lower().strip()
    if low in ("", "man", "cover", "man cover", "floor"):
        return False
    return any(k in low for k in ("door", "gate", "manhole", "grate", "hatch", "sewer", "trapdoor"))


@dataclass
class Affordance:
    state_key: str           # e.g. "door:1" or "hatch:2"
    kind: str                # "door" | "hatch"
    label: str               # raw open-vocab label ("wooden door", "manhole cover", ...)
    score: float
    aabb_min: list[float]    # [x0, y0, z0] world metres
    aabb_max: list[float]    # [x1, y1, z1] world metres
    hinge_p0: list[float]    # [x, y, z] hinge segment start (bottom for door, rim edge for hatch)
    hinge_p1: list[float]    # [x, y, z] hinge segment end (top for door, rim edge for hatch)
    normal: list[float]      # [nx, ny, nz] unit outward normal
    center: list[float]      # [x, y, z]
    yaw: float               # radians in XY plane
    half_extents: list[float]
    state: str = "closed"    # "closed" | "open"
    source_kf_id: int = -1
    caption: str = ""
    locked: bool = True
    source_room: int | None = None
    target_room: int | None = None
    leaf: list | None = None    # the door itself, flat in its wall: [hinge bottom, far bottom, far top, hinge top], world metres
    inner: list | None = None   # the same door as it was painted in the picture of the room behind it, same order; None if it isn't in there

    def aabb_tuple(self) -> tuple[list[float], list[float]]:
        return (list(self.aabb_min), list(self.aabb_max))


def _classify_label(label: str) -> str:
    low = label.lower()
    if any(k in low for k in ("manhole", "grate", "hatch", "sewer", "trapdoor")):
        return "hatch"
    return "door"


class GroundingDinoDetector:
    """Apache-2.0 open-vocabulary detector (`IDEA-Research/grounding-dino-tiny`) via transformers."""

    MODEL_ID = "IDEA-Research/grounding-dino-tiny"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str = "cpu",
        box_threshold: float = 0.28,
        text_threshold: float = 0.24,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.local_files_only = bool(local_files_only)
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        )
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_id, local_files_only=self.local_files_only
        ).to(self.device)
        self._model.eval()

    @torch.no_grad()
    def detect(
        self,
        rgb: np.ndarray | torch.Tensor,
        queries: list[str] | None = None,
        max_side: int = 768,
    ) -> list[dict[str, Any]]:
        """Run open-vocab detection on HxWx3 uint8 RGB. Returns list of {box_xyxy, label, score}."""
        from PIL import Image

        self._ensure_loaded()
        arr = rgb.detach().cpu().numpy() if isinstance(rgb, torch.Tensor) else np.asarray(rgb)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        pil = Image.fromarray(arr)
        orig_w, orig_h = pil.size

        # Downscale oversized frames cleanly for faster CPU/GPU detection, scaling boxes back to orig coords
        scale = 1.0
        if max(orig_w, orig_h) > max_side:
            scale = float(max_side) / float(max(orig_w, orig_h))
            pil = pil.resize((int(round(orig_w * scale)), int(round(orig_h * scale))), Image.BILINEAR)
        w, h = pil.size

        q_list = queries or DEFAULT_AFFORDANCE_QUERIES
        # GroundingDINO expects lowercase dot-separated labels ending with '.'
        prompt = ". ".join(q.strip().lower() for q in q_list) + "."
        inputs = self._processor(images=pil, text=prompt, return_tensors="pt").to(self.device)
        outputs = self._model(**inputs)

        # transformers 4.x/5.x compatible post-processing call
        try:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(orig_h, orig_w)],
            )[0]
        except TypeError:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(orig_h, orig_w)],
            )[0]

        labels_key = "text_labels" if "text_labels" in results else "labels"
        dets: list[dict[str, Any]] = []
        boxes = results["boxes"].detach().cpu().numpy()
        scores = results["scores"].detach().cpu().numpy()
        labels = results[labels_key]
        for box, sc, lab in zip(boxes, scores, labels):
            lab_s = str(lab).strip()
            if not _is_valid_affordance_label(lab_s):
                continue
            bw = float(box[2] - box[0])
            bh = float(box[3] - box[1])
            # Reject full-width pavement/wall false positives (> 60% of frame width)
            if bw > 0.60 * float(orig_w) or bh < 16.0 or bw < 16.0:
                continue
            dets.append(
                {
                    "box_xyxy": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    "label": lab_s,
                    "score": float(sc),
                }
            )
        return dets


def _wall_line(depth, conf, c2w, K, box, min_conf) -> tuple[np.ndarray, float] | None:
    """The upright wall a door sits in, from the depth around its box: (unit normal in XY towards the camera, offset n.p)."""
    h, w = depth.shape
    x1, y1, x2, y2 = box
    bw = x2 - x1
    ax, bx = max(0, int(x1 - 0.9 * bw)), min(w, int(x2 + 0.9 * bw))
    ay, by = max(0, int(y1)), min(h, int(y2))
    yy, xx = np.mgrid[ay:by:4, ax:bx:4]
    d = depth[ay:by:4, ax:bx:4]
    ok = np.isfinite(d) & (d > 0.25) & (d < 14.0) & (conf[ay:by:4, ax:bx:4] >= min_conf)
    d, xx, yy = d[ok], xx[ok] + 0.5, yy[ok] + 0.5
    if len(d) < 60:
        return None
    p = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(d)], -1) * d[:, None] @ c2w[:3, :3].T + c2w[:3, 3]
    p = p[p[:, 2] > c2w[2, 3] - 1.3][:, :2]             # not the ground
    if len(p) < 60:
        return None
    rng, best, eye = np.random.default_rng(0), None, c2w[:2, 3]
    for _ in range(200):
        a, b = p[rng.integers(len(p), size=2)]
        t = b - a
        if np.hypot(*t) < 0.5:
            continue
        n = np.array([t[1], -t[0]]) / np.hypot(*t)
        near = np.abs((p - a) @ n) < 0.08
        if best is None or near.sum() > best.sum():
            best = near
    if best is None or best.mean() < 0.3:
        return None
    q = p[best]
    n = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][1]
    n = n if (eye - q.mean(0)) @ n > 0 else -n
    v = eye - q.mean(0)
    if v @ n < 0.26 * np.hypot(*v):                     # seen from the side: the fit can't be trusted
        return None
    return n, float(q.mean(0) @ n)


def lift_detection_to_affordance(
    det: dict[str, Any],
    depth: np.ndarray,
    conf: np.ndarray,
    normal_world: np.ndarray | None,
    c2w: np.ndarray,
    K: np.ndarray,
    state_key: str,
    kf_id: int = -1,
    min_conf: float = 0.5,
) -> Affordance | None:
    """Back-project a 2D affordance detection + metric depth into a 3D AABB and hinge line."""
    h, w = depth.shape
    x1, y1, x2, y2 = det["box_xyxy"]
    ix1 = max(0, min(w - 1, int(math.floor(x1))))
    iy1 = max(0, min(h - 1, int(math.floor(y1))))
    ix2 = max(ix1 + 1, min(w, int(math.ceil(x2))))
    iy2 = max(iy1 + 1, min(h, int(math.ceil(y2))))

    # Trim outer 12% box margin so background wall/sky edges don't corrupt depth statistics
    bw, bh = ix2 - ix1, iy2 - iy1
    mx = max(0, int(0.12 * bw))
    my = max(0, int(0.12 * bh))
    cx1, cx2 = ix1 + mx, max(ix1 + mx + 1, ix2 - mx)
    cy1, cy2 = iy1 + my, max(iy1 + my + 1, iy2 - my)

    d_crop = depth[cy1:cy2, cx1:cx2]
    c_crop = conf[cy1:cy2, cx1:cx2]
    valid = np.isfinite(d_crop) & (d_crop > 0.25) & (d_crop < 14.0) & (c_crop >= min_conf)
    if int(valid.sum()) < 16:
        return None

    ys = np.arange(cy1, cy2, dtype=np.float32) + 0.5
    xs = np.arange(cx1, cx2, dtype=np.float32) + 0.5
    xx, yy = np.meshgrid(xs, ys)
    fx, fy, cx_k, cy_k = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    ray_c = np.stack([(xx[valid] - cx_k) / fx, (yy[valid] - cy_k) / fy, np.ones(int(valid.sum()), dtype=np.float32)], axis=-1)
    pts_c = ray_c * d_crop[valid, None]
    R = c2w[:3, :3].astype(np.float32)
    t = c2w[:3, 3].astype(np.float32)
    pts_w = pts_c @ R.T + t[None, :]

    # Robust 8th-92nd percentile AABB (rejects foreground/background depth edge outliers)
    aabb_min = np.percentile(pts_w, 8.0, axis=0).astype(np.float32)
    aabb_max = np.percentile(pts_w, 92.0, axis=0).astype(np.float32)
    span = aabb_max - aabb_min
    center = 0.5 * (aabb_min + aabb_max)

    # Estimate dominant surface normal
    if normal_world is not None:
        n_crop = normal_world[cy1:cy2, cx1:cx2][valid]
        n_mean = n_crop.mean(axis=0)
        n_norm = float(np.linalg.norm(n_mean))
        normal = (n_mean / n_norm) if n_norm > 1e-5 else (-c2w[:3, 2])
    else:
        # Fallback: face camera
        v_cam = t - center
        vn = float(np.linalg.norm(v_cam))
        normal = (v_cam / vn) if vn > 1e-5 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
        if _classify_label(det["label"]) == "door":
            wall = _wall_line(depth, conf, c2w, K, (x1, y1, x2, y2), min_conf)
            if wall is not None:
                normal = np.array([*wall[0], 0.0], dtype=np.float32)

    kind, leaf = _classify_label(det["label"]), None
    # Sanity check orientation & physical dimensions (filter obvious false positives)
    if kind == "hatch" or abs(float(normal[2])) > 0.72:
        kind = "hatch"
        horiz_span = max(float(span[0]), float(span[1]))
        if horiz_span < 0.25 or horiz_span > 2.8:
            return None
        # Ensure vertical carve envelope extends into the floor/shaft below the manhole cover
        aabb_min[2] = float(center[2]) - 1.0
        aabb_max[2] = float(center[2]) + 0.35
        hx = max(0.35, 0.5 * float(span[0]))
        hy = max(0.35, 0.5 * float(span[1]))
        hz = 0.68
        # Hinge line along one horizontal rim edge of the hatch
        hinge_p0 = [float(aabb_min[0]), float(aabb_min[1]), float(center[2])]
        hinge_p1 = [float(aabb_max[0]), float(aabb_min[1]), float(center[2])]
        yaw = 0.0
    else:
        kind = "door"
        door_h = float(span[2])
        door_w = float(math.hypot(float(span[0]), float(span[1])))
        if door_h < 0.85 or door_h > 3.6 or door_w < 0.30 or door_w > 3.2:
            return None
        # Tangent along the door plane in XY (rightward from viewer facing the door)
        nx, ny = float(normal[0]), float(normal[1])
        nh = math.hypot(nx, ny)
        if nh < 1e-5:
            nx, ny = float(-c2w[0, 2]), float(-c2w[1, 2])
            nh = max(math.hypot(nx, ny), 1e-5)
        nx, ny = nx / nh, ny / nh
        tx, ty = ny, -nx  # unit horizontal tangent along door leaf
        yaw = math.atan2(ty, tx)
        # Project points onto tangent axis to locate exact left-edge hinge line!
        rel_xy = pts_w[:, :2] - center[:2]
        s_proj = rel_xy[:, 0] * tx + rel_xy[:, 1] * ty
        s_min = float(np.percentile(s_proj, 4.0))
        s_max = float(np.percentile(s_proj, 96.0))
        # Ensure traversable doorway clearance (accounts for 12% box-trim + 14cm voxelization + 30cm player radius)
        half_w = max(0.54, 0.5 * (s_max - s_min) + 0.12)
        half_t = 0.36  # clean carve thickness across wall depth noise
        # Extend bottom of walkable door down toward threshold so player shins never snag on uncarved base voxels
        z_bot = float(aabb_min[2]) - 0.55
        z_top = float(aabb_max[2]) + 0.15
        center[2] = 0.5 * (z_bot + z_top)
        half_h = max(0.95, 0.5 * (z_top - z_bot))
        hx, hy, hz = half_w, half_t, half_h
        # Hinge line stands vertically along the left edge (s = s_min)
        hx_pos = float(center[0]) + s_min * tx
        hy_pos = float(center[1]) + s_min * ty
        hinge_p0 = [hx_pos, hy_pos, float(aabb_min[2])]
        hinge_p1 = [hx_pos, hy_pos, float(aabb_max[2])]
        # The door itself: the four corners of the box, on the upright plane through the door
        n2, o2 = np.array([nx, ny]), c2w[:2, 3]
        off = float(np.median(pts_w[:, :2] @ n2))
        def on_plane(u, v):
            r = np.array([(u - cx_k) / fx, (v - cy_k) / fy, 1.0]) @ R.T
            k = (off - float(o2 @ n2)) / min(float(r[:2] @ n2), -1e-3)
            return t + r * k
        ym = 0.5 * (y1 + y2)
        a, b = on_plane(x1, ym), on_plane(x2, ym)
        left, right = (a, b) if (a[:2] - b[:2]) @ np.array([tx, ty]) < 0 else (b, a)
        low = min(on_plane(0.5 * (x1 + x2), y2)[2], float(aabb_min[2]))
        high = on_plane(0.5 * (x1 + x2), y1)[2]
        leaf = [[float(q[0]), float(q[1]), float(k)] for q, k in ((left, low), (right, low), (right, high), (left, high))]
        # Pad AABB slightly along normal so invalidation cleanly covers door leaf & recess
        aabb_min = np.minimum(aabb_min, center - np.array([max(half_w, half_t), max(half_w, half_t), half_h]))
        aabb_max = np.maximum(aabb_max, center + np.array([max(half_w, half_t), max(half_w, half_t), half_h]))

    return Affordance(
        state_key=state_key,
        kind=kind,
        label=str(det["label"]),
        score=float(det["score"]),
        aabb_min=[float(v) for v in aabb_min],
        aabb_max=[float(v) for v in aabb_max],
        hinge_p0=hinge_p0,
        hinge_p1=hinge_p1,
        normal=[float(normal[0]), float(normal[1]), float(normal[2])],
        center=[float(center[0]), float(center[1]), float(center[2])],
        yaw=float(yaw),
        half_extents=[float(hx), float(hy), float(hz)],
        state="closed",
        locked=(kind == "door"),
        source_kf_id=int(kf_id),
        leaf=leaf,
        caption=f"{det['label']} discovered at ({center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f})",
    )


class AffordanceRegistry:
    """Tracks all emergently discovered doors, hatches, and manholes with spatial deduplication."""

    def __init__(
        self,
        detector: Any | None = None,
        dedup_radius_m: float = 0.95,
    ) -> None:
        self.detector = detector
        self.dedup_radius_m = float(dedup_radius_m)
        self.items: dict[str, Affordance] = {}
        self._next_id = 1

    def state_dict(self) -> dict[str, str]:
        return {k: v.state for k, v in sorted(self.items.items())}

    def register_affordance(self, aff: Affordance) -> Affordance:
        # Spatial deduplication: revisiting the same door/manhole reuses its exact existing state_key!
        for existing in self.items.values():
            if existing.kind == aff.kind and math.dist(existing.center, aff.center) <= self.dedup_radius_m:
                if aff.score > existing.score:
                    existing.score = aff.score
                    existing.label = aff.label
                return existing
        self.items[aff.state_key] = aff
        return aff

    def detect_and_register(
        self,
        rgb: np.ndarray | torch.Tensor,
        depth: np.ndarray | torch.Tensor,
        conf: np.ndarray | torch.Tensor,
        c2w: np.ndarray,
        K: np.ndarray,
        normal_world: np.ndarray | torch.Tensor | None = None,
        kf_id: int = -1,
        detections_override: list[dict[str, Any]] | None = None,
        min_conf: float = 0.5,
    ) -> list[Affordance]:
        dets = detections_override
        if dets is None:
            if self.detector is None:
                return []
            dets = self.detector.detect(rgb)

        depth_np = depth.detach().cpu().numpy() if isinstance(depth, torch.Tensor) else np.asarray(depth, dtype=np.float32)
        conf_np = conf.detach().cpu().numpy() if isinstance(conf, torch.Tensor) else np.asarray(conf, dtype=np.float32)
        norm_np = None
        if normal_world is not None:
            norm_np = normal_world.detach().cpu().numpy() if isinstance(normal_world, torch.Tensor) else np.asarray(normal_world, dtype=np.float32)
        c2w_np = np.asarray(c2w, dtype=np.float32).reshape(4, 4)
        K_np = np.asarray(K, dtype=np.float32).reshape(3, 3)

        newly_registered: list[Affordance] = []
        for det in dets:
            kind = _classify_label(str(det.get("label", "door")))
            provisional_key = f"{kind}:{self._next_id}"
            aff = lift_detection_to_affordance(
                det=det,
                depth=depth_np,
                conf=conf_np,
                normal_world=norm_np,
                c2w=c2w_np,
                K=K_np,
                state_key=provisional_key,
                kf_id=kf_id,
                min_conf=min_conf,
            )
            if aff is None:
                continue
            # Check deduplication before incrementing ID
            before_keys = set(self.items.keys())
            kept = self.register_affordance(aff)
            if kept.state_key not in before_keys:
                self._next_id += 1
                newly_registered.append(kept)
        return newly_registered

    def find_nearest(
        self,
        eye_pos: np.ndarray | list[float],
        fwd_dir: np.ndarray | list[float],
        max_dist: float = 2.8,
        kind_filter: str | None = None,
    ) -> Affordance | None:
        eye = np.asarray(eye_pos, dtype=np.float32)
        fwd = np.asarray(fwd_dir, dtype=np.float32)
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        best: Affordance | None = None
        best_score = float("inf")
        for aff in self.items.values():
            if kind_filter is not None and aff.kind != kind_filter:
                continue
            vec = np.asarray(aff.center, dtype=np.float32) - eye
            if aff.kind == "door":          # a door is as tall as a person: facing any height of it counts
                vec[2] = np.sign(vec[2]) * max(0.0, abs(float(vec[2])) - aff.half_extents[2])
            dist = float(np.linalg.norm(vec))
            if dist > max_dist or dist < 1e-4:
                continue
            cos_ang = float(np.dot(vec / dist, fwd))
            # Allow looking downward at floor hatches with relaxed angle
            min_cos = -0.2 if aff.kind == "hatch" else 0.65
            if cos_ang < min_cos:
                continue
            sc = dist - 0.5 * cos_ang
            if sc < best_score:
                best_score = sc
                best = aff
        return best

    def serialize(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "dedup_radius_m": self.dedup_radius_m,
            "items": {k: asdict(v) for k, v in sorted(self.items.items())},
        }

    @classmethod
    def deserialize(cls, doc: dict[str, Any], detector: Any | None = None) -> "AffordanceRegistry":
        reg = cls(detector=detector, dedup_radius_m=float(doc.get("dedup_radius_m", 0.95)))
        reg._next_id = int(doc.get("next_id", 1))
        reg.items = {k: Affordance(**v) for k, v in doc.get("items", {}).items()}
        return reg
