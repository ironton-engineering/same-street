"""Emergent multi-view sparse voxel occupancy & collision solver crystallized from neural depth.

Zero pre-built 3D environment required: walls, floors, furniture, stairs, and unplanned spaces
(e.g. storm sewers beneath a street) solidify lazily from incoming metric depth frames.

Includes a strict Mirror/Glass/Dynamic-Actor Collision Firewall:
- Rejects dynamic actors (pedestrians/vehicles), low-confidence pixels, sharp depth discontinuities,
  and normal-vs-depth geometric disagreements (where mirrors/glass punch false depth holes).
- Supports a second-view check before video depth can add collision geometry.
- Supports localized InteractiveEdit volumes (doors, manhole covers, hatches) that carve open
  passages when open and block cleanly when closed, persisting across save/reload.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class InteractiveEdit:
    """Localized interactive portal or state change (door, manhole hatch, gate) in 3D space."""
    edit_id: int
    kind: str  # "door" | "hatch" | "portal"
    name: str
    center: list[float]  # [x, y, z] world metres
    half_extents: list[float]  # [hx, hy, hz]
    yaw: float = 0.0
    state: str = "closed"  # "open" | "closed"
    open_angle: float = 0.0  # radians (0 = closed, ~1.6 = open)
    caption: str = ""
    epoch: int = 1

    def contains_point(self, x: float, y: float, z: float, margin: float = 0.0) -> bool:
        dx = x - self.center[0]
        dy = y - self.center[1]
        dz = z - self.center[2]
        if abs(dz) > self.half_extents[2] + margin:
            return False
        c = math.cos(-self.yaw)
        s = math.sin(-self.yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy
        return (
            abs(lx) <= self.half_extents[0] + margin
            and abs(ly) <= self.half_extents[1] + margin
        )


class SparseOccupancyField:
    """Online multi-view sparse voxel hash map separating floors, walls/obstacles, and ceilings."""

    near = None                 # live/reach.py: how far one gets from the spots this room was painted from

    def __init__(
        self,
        voxel_size: float = 0.14,
        occ_threshold: float = 1.2,
        max_log_odds: float = 8.0,
        min_log_odds: float = -4.0,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.occ_threshold = float(occ_threshold)
        self.max_log_odds = float(max_log_odds)
        self.min_log_odds = float(min_log_odds)

        # (ix, iy, iz) -> [log_odds, hit_count, nx_sum, ny_sum, nz_sum, z_sum]
        self._voxels: dict[tuple[int, int, int], list[float]] = {}
        self.edits: list[InteractiveEdit] = []
        # Unconfirmed video evidence expires and is never saved as solid geometry.
        self._recent = deque(maxlen=4)
        self._next_edit_id = 1
        self._epoch = 1

    def __len__(self) -> int:
        return len(self._voxels)

    def _to_key(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        inv = 1.0 / self.voxel_size
        return (int(math.floor(x * inv)), int(math.floor(y * inv)), int(math.floor(z * inv)))

    def _voxel_center(self, key: tuple[int, int, int]) -> tuple[float, float, float]:
        vs = self.voxel_size
        return ((key[0] + 0.5) * vs, (key[1] + 0.5) * vs, (key[2] + 0.5) * vs)

    def is_carved_by_open_edit(self, x: float, y: float, z: float) -> bool:
        for ed in self.edits:
            if ed.state == "open" and ed.contains_point(x, y, z, margin=0.06):
                return True
        return False

    def add_or_toggle_edit(
        self,
        kind: str,
        name: str,
        center: list[float],
        half_extents: list[float],
        yaw: float = 0.0,
        open_state: bool = True,
        caption: str = "",
    ) -> InteractiveEdit:
        # Use stable IDs. Nearby locked and open doors must not share an edit.
        cx, cy, cz = center
        for ed in self.edits:
            if ed.kind == kind and ed.name == name:
                self._epoch += 1
                ed.state = "open" if open_state else "closed"
                ed.open_angle = 1.60 if open_state else 0.0
                ed.epoch = self._epoch
                if caption:
                    ed.caption = caption
                return ed

        self._epoch += 1
        ed = InteractiveEdit(
            edit_id=self._next_edit_id,
            kind=kind,
            name=name,
            center=[float(cx), float(cy), float(cz)],
            half_extents=[float(half_extents[0]), float(half_extents[1]), float(half_extents[2])],
            yaw=float(yaw),
            state="open" if open_state else "closed",
            open_angle=1.60 if open_state else 0.0,
            caption=caption,
            epoch=self._epoch,
        )
        self._next_edit_id += 1
        self.edits.append(ed)
        return ed

    def ingest_depth_frame(
        self,
        depth: np.ndarray,
        c2w: np.ndarray,
        K: np.ndarray,
        normal_world: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
        dynamic_actor_mask: np.ndarray | None = None,
        hazard_mask: np.ndarray | None = None,
        stride: int = 4,
        min_depth: float = 0.30,
        max_depth: float = 12.0,
        min_confidence: float = 0.40,
        carve_freespace: bool = True,
        require_confirmation: bool = False,
        view_group: Any = None,
        allow: Any = None,
    ) -> dict[str, int]:
        """Fuse a single neural metric depth frame into the emergent sparse voxel field.

        Applies strict mirror/glass/discontinuity filtering so raw monocular depth spikes cannot
        create phantom walls. allow: world points -> which of them may be added at all.
        """
        d_full = np.asarray(depth, dtype=np.float32)
        h, w = d_full.shape
        c2w = np.asarray(c2w, dtype=np.float32).reshape(4, 4)
        K = np.asarray(K, dtype=np.float32).reshape(3, 3)

        # Compute local log-depth discontinuity mask on full/strided grid to reject depth edges & mirror jumps
        d_sub = d_full[::stride, ::stride]
        sh, sw = d_sub.shape
        valid = np.isfinite(d_sub) & (d_sub >= min_depth) & (d_sub <= max_depth)

        if confidence is not None:
            conf_sub = np.asarray(confidence, dtype=np.float32)[::stride, ::stride]
            valid &= conf_sub >= min_confidence
        else:
            conf_sub = np.ones((sh, sw), dtype=np.float32)

        if dynamic_actor_mask is not None:
            dyn_sub = np.asarray(dynamic_actor_mask, dtype=bool)[::stride, ::stride]
            valid &= ~dyn_sub

        if hazard_mask is not None:
            haz_sub = np.asarray(hazard_mask, dtype=bool)[::stride, ::stride]
            valid &= ~haz_sub

        # Depth discontinuity filter (rejects sharp grazing jumps and mirror boundary spikes)
        safe_d = np.where(valid, d_sub, 1.0)
        log_d = np.log(np.maximum(safe_d, 1e-3))
        grad_x = np.zeros_like(log_d)
        grad_y = np.zeros_like(log_d)
        grad_x[:, 1:-1] = 0.5 * np.abs(log_d[:, 2:] - log_d[:, :-2])
        grad_y[1:-1, :] = 0.5 * np.abs(log_d[2:, :] - log_d[:-2, :])
        discont = (grad_x > 0.14) | (grad_y > 0.14)
        valid &= ~discont

        # Unproject subsampled grid to 3D world points
        ys = np.arange(0, h, stride, dtype=np.float32) + 0.5
        xs = np.arange(0, w, stride, dtype=np.float32) + 0.5
        xx, yy = np.meshgrid(xs, ys)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        ray_c = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)  # (sh, sw, 3)
        R = c2w[:3, :3]
        cam_o = c2w[:3, 3]
        ray_w = ray_c @ R.T
        pts_w = cam_o[None, None, :] + ray_w * safe_d[:, :, None]

        # Estimate geometric surface normals from finite differences on the unprojected 3D point map
        dp_dx = np.zeros_like(pts_w)
        dp_dy = np.zeros_like(pts_w)
        dp_dx[:, 1:-1] = pts_w[:, 2:] - pts_w[:, :-2]
        dp_dy[1:-1, :] = pts_w[2:, :] - pts_w[:-2, :]
        # OpenCV image coords: +x right, +y down -> dp_dy x dp_dx points toward camera
        n_geom = np.cross(dp_dy, dp_dx)
        n_norm = np.linalg.norm(n_geom, axis=-1, keepdims=True)
        good_n = n_norm[..., 0] > 1e-5
        n_geom = np.where(good_n[..., None], n_geom / np.maximum(n_norm, 1e-6), 0.0)
        # Ensure normal faces camera
        flip = (n_geom * ray_w).sum(axis=-1) > 0.0
        n_geom = np.where(flip[..., None], -n_geom, n_geom)

        if normal_world is not None:
            n_pred = np.asarray(normal_world, dtype=np.float32)[::stride, ::stride]
            pn = np.linalg.norm(n_pred, axis=-1, keepdims=True)
            n_pred = n_pred / np.maximum(pn, 1e-6)
            # Mirror / glass consistency check: reject pixels where predicted normal sharply contradicts depth geometry!
            align = np.abs((n_pred * n_geom).sum(axis=-1))
            valid &= (~good_n) | (align >= 0.55)
            use_n = n_pred
        else:
            valid &= good_n
            use_n = n_geom

        if allow is not None and valid.any():
            valid[valid] = allow(pts_w[valid])
        valid_pts = pts_w[valid]
        valid_n = use_n[valid]
        valid_c = conf_sub[valid]

        if len(valid_pts) == 0:
            return {"accepted_pts": 0, "updated_voxels": 0, "carved_voxels": 0}

        # Aggregate hits per voxel in vectorized numpy (63-bit packed int64 keys -> ~15x faster than Python loop)
        inv = 1.0 / self.voxel_size
        vcoords = np.floor(valid_pts * inv).astype(np.int64)
        bias = np.int64(1 << 20)
        codes = ((vcoords[:, 0] + bias) << 42) | ((vcoords[:, 1] + bias) << 21) | (vcoords[:, 2] + bias)
        if require_confirmation:
            # Correlated pixels in one picture are one observation. Require a
            # second camera centre at least one voxel away in the same context.
            carve_freespace = False
            visible = np.unique(codes)
            support = np.zeros(len(codes), dtype=bool)
            for group, origin, previous in self._recent:
                if group == view_group and math.dist(origin, cam_o) >= self.voxel_size:
                    support |= np.isin(codes, previous)
            self._recent.append((view_group, cam_o.copy(), visible))
            if not support.any():
                return {"accepted_pts": 0, "updated_voxels": 0, "carved_voxels": 0}
            codes, vcoords = codes[support], vcoords[support]
            valid_pts, valid_n, valid_c = valid_pts[support], valid_n[support], valid_c[support]
        _, first_idx, inv_idx = np.unique(codes, return_index=True, return_inverse=True)
        uniq_coords = vcoords[first_idx]
        w_sum = np.bincount(inv_idx, weights=0.75 * valid_c)
        c_sum = np.bincount(inv_idx).astype(np.float64)
        nx_sum = np.bincount(inv_idx, weights=valid_n[:, 0])
        ny_sum = np.bincount(inv_idx, weights=valid_n[:, 1])
        nz_sum = np.bincount(inv_idx, weights=valid_n[:, 2])
        z_sum = np.bincount(inv_idx, weights=valid_pts[:, 2])

        voxels = self._voxels
        max_lo = self.max_log_odds
        updated = 0
        for ui in range(len(uniq_coords)):
            key = (int(uniq_coords[ui, 0]), int(uniq_coords[ui, 1]), int(uniq_coords[ui, 2]))
            cell = voxels.get(key)
            if require_confirmation and cell is not None and cell[0] >= self.occ_threshold:
                continue  # New video cannot change an established wall into a floor or vice versa.
            updated += 1
            if cell is None:
                voxels[key] = [
                    min(max_lo, float(w_sum[ui])),
                    float(c_sum[ui]),
                    float(nx_sum[ui]),
                    float(ny_sum[ui]),
                    float(nz_sum[ui]),
                    float(z_sum[ui]),
                ]
            else:
                cell[0] = min(max_lo, cell[0] + float(w_sum[ui]))
                cell[1] += float(c_sum[ui])
                cell[2] += float(nx_sum[ui])
                cell[3] += float(ny_sum[ui])
                cell[4] += float(nz_sum[ui])
                cell[5] += float(z_sum[ui])

        # Sparse free-space carving along a subsampled set of rays to clear stale/transient obstacles
        carved = 0
        if carve_freespace and len(valid_pts) > 0:
            step_ray = max(1, len(valid_pts) // 400)
            sample_pts = valid_pts[::step_ray]
            for pt in sample_pts:
                vec = pt - cam_o
                dist = float(np.linalg.norm(vec))
                if dist < 0.6:
                    continue
                # Sample points strictly in front of the hit surface (stop 0.28m before surface)
                n_steps = min(18, max(2, int((dist - 0.28) / (self.voxel_size * 1.6))))
                for s_i in range(1, n_steps):
                    frac = s_i / float(n_steps + 1)
                    q = cam_o + vec * frac
                    key = (int(math.floor(q[0] * inv)), int(math.floor(q[1] * inv)), int(math.floor(q[2] * inv)))
                    cell = self._voxels.get(key)
                    if cell is not None:
                        cell[0] = max(self.min_log_odds, cell[0] - 0.45)
                        carved += 1

        return {"accepted_pts": int(len(valid_pts)), "updated_voxels": updated, "carved_voxels": carved}

    def query_floor_height(
        self,
        x: float,
        y: float,
        current_z: float,
        radius: float = 0.28,
        max_step_up: float = 0.32,
        max_drop: float = 1.6,
    ) -> float | None:
        """Query robust crystallized floor surface under (x, y) within physical step/drop bounds.

        Uses the exact same normal cutoff (`nz >= 0.78`) and vertical knee height (`max_step_up = 0.32 m`)
        as `resolve_horizontal_collision` so wall-base voxels never overlap with walkable floors, and takes
        the median across footprint columns so single-voxel monocular depth spikes cannot lift the camera.
        """
        vs = self.voxel_size
        inv = 1.0 / vs
        gx0 = int(math.floor(x * inv))
        gy0 = int(math.floor(y * inv))
        r_cells = max(1, int(math.ceil(radius * inv)))
        gz_min = int(math.floor((current_z - max_drop) * inv))
        gz_max = int(math.floor((current_z + max_step_up) * inv))

        col_zs: list[float] = []
        for gx in range(gx0 - r_cells, gx0 + r_cells + 1):
            for gy in range(gy0 - r_cells, gy0 + r_cells + 1):
                for gz in range(gz_max, gz_min - 1, -1):
                    cell = self._voxels.get((gx, gy, gz))
                    if cell is None or cell[0] < self.occ_threshold:
                        continue
                    # Floor check: average normal points strongly upward (nz >= 0.78, matching wall cutoff)
                    n_len = math.sqrt(cell[2] ** 2 + cell[3] ** 2 + cell[4] ** 2)
                    if n_len < 1e-6:
                        continue
                    nz = cell[4] / n_len
                    if nz < 0.78:
                        continue
                    vcx, vcy, vcz = self._voxel_center((gx, gy, gz))
                    if self.is_carved_by_open_edit(vcx, vcy, vcz):
                        continue
                    mean_z = (cell[5] / max(cell[1], 1.0)) if len(cell) >= 6 else (gz + 0.5) * vs
                    if current_z - max_drop <= mean_z <= current_z + max_step_up:
                        col_zs.append(mean_z)
                    break
        if not col_zs:
            return None
        col_zs.sort()
        return float(col_zs[len(col_zs) // 2])

    def _resolve_closed_edits_2d(
        self,
        px: float,
        py: float,
        pz: float,
        radius: float,
        height: float,
    ) -> tuple[float, float, bool]:
        hit_any = False
        for ed in self.edits:
            if ed.state != "closed":
                continue
            z_min = ed.center[2] - ed.half_extents[2]
            z_max = ed.center[2] + ed.half_extents[2]
            if z_max <= pz + 0.25 or z_min >= pz + height - 0.05:
                continue
            dx = px - ed.center[0]
            dy = py - ed.center[1]
            c = math.cos(-ed.yaw)
            s = math.sin(-ed.yaw)
            lx = c * dx - s * dy
            ly = s * dx + c * dy
            hx, hy = ed.half_extents[0], ed.half_extents[1]
            clx = max(-hx, min(hx, lx))
            cly = max(-hy, min(hy, ly))
            rx, ry = lx - clx, ly - cly
            d2 = rx * rx + ry * ry
            if d2 < radius * radius - 1e-12:
                hit_any = True
                if d2 > 1e-10:
                    d = math.sqrt(d2)
                    push = radius - d
                    nlx = lx + (rx / d) * push
                    nly = ly + (ry / d) * push
                else:
                    if hx - abs(lx) < hy - abs(ly):
                        nlx = (hx + radius) if lx >= 0.0 else -(hx + radius)
                        nly = ly
                    else:
                        nlx = lx
                        nly = (hy + radius) if ly >= 0.0 else -(hy + radius)
                cw, sw = math.cos(ed.yaw), math.sin(ed.yaw)
                px = ed.center[0] + cw * nlx - sw * nly
                py = ed.center[1] + sw * nlx + cw * nly
        return px, py, hit_any

    def resolve_horizontal_collision(
        self,
        px: float,
        py: float,
        pz: float,
        radius: float = 0.30,
        height: float = 1.75,
        iterations: int = 3,
    ) -> tuple[float, float, bool]:
        """Resolve player cylinder against solid crystallized wall/obstacle voxels + closed edits."""
        vs = self.voxel_size
        inv = 1.0 / vs
        half = 0.5 * vs
        collided = False
        if self.near is not None:                       # walls have the last word, so nobody is held inside one
            px, py, collided = self.near.hold(px, py)

        for _ in range(iterations):
            step_hit = False
            px, py, eh = self._resolve_closed_edits_2d(px, py, pz, radius, height)
            step_hit = step_hit or eh

            gx0 = int(math.floor(px * inv))
            gy0 = int(math.floor(py * inv))
            r_cells = int(math.ceil(radius * inv)) + 1
            gz_min = int(math.floor((pz + 0.32) * inv))
            gz_max = int(math.floor((pz + height - 0.12) * inv))

            # Collect nearest solid obstacle columns first so head-on collisions push straight back
            candidates: list[tuple[float, float, float]] = []
            for gx in range(gx0 - r_cells, gx0 + r_cells + 1):
                for gy in range(gy0 - r_cells, gy0 + r_cells + 1):
                    blocked = False
                    for gz in range(gz_min, gz_max + 1):
                        cell = self._voxels.get((gx, gy, gz))
                        if cell is None or cell[0] < self.occ_threshold:
                            continue
                        n_len = math.sqrt(cell[2] ** 2 + cell[3] ** 2 + cell[4] ** 2)
                        if n_len > 1e-6 and (cell[4] / n_len) > 0.78:
                            # Skip gentle floor voxels
                            continue
                        vcx, vcy, vcz = self._voxel_center((gx, gy, gz))
                        if self.is_carved_by_open_edit(vcx, vcy, vcz):
                            continue
                        blocked = True
                        break
                    if not blocked:
                        continue
                    vcx = (gx + 0.5) * vs
                    vcy = (gy + 0.5) * vs
                    clx = max(vcx - half, min(vcx + half, px))
                    cly = max(vcy - half, min(vcy + half, py))
                    d2 = (px - clx) ** 2 + (py - cly) ** 2
                    if d2 < radius * radius:
                        candidates.append((d2, vcx, vcy))

            candidates.sort(key=lambda item: item[0])
            for _d2, vcx, vcy in candidates:
                clx = max(vcx - half, min(vcx + half, px))
                cly = max(vcy - half, min(vcy + half, py))
                rx, ry = px - clx, py - cly
                d2 = rx * rx + ry * ry
                if d2 < radius * radius:
                    step_hit = True
                    if d2 > 1e-10:
                        d = math.sqrt(d2)
                        push = radius - d
                        px += (rx / d) * push
                        py += (ry / d) * push
                    else:
                        if half - abs(px - vcx) < half - abs(py - vcy):
                            px = vcx + (half + radius if px >= vcx else -(half + radius))
                        else:
                            py = vcy + (half + radius if py >= vcy else -(half + radius))
            if step_hit:
                collided = True
            else:
                break

        return px, py, collided

    def serialize(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        meta = {
            "voxel_size": self.voxel_size,
            "occ_threshold": self.occ_threshold,
            "max_log_odds": self.max_log_odds,
            "min_log_odds": self.min_log_odds,
            "next_edit_id": self._next_edit_id,
            "epoch": self._epoch,
            "edits": [asdict(e) for e in self.edits],
        }
        if self._voxels:
            keys = sorted(self._voxels.keys())
            coords = np.array(keys, dtype=np.int32)
            vals = np.array([self._voxels[k] for k in keys], dtype=np.float32)
        else:
            coords = np.zeros((0, 3), dtype=np.int32)
            vals = np.zeros((0, 6), dtype=np.float32)
        return meta, {"occ_coords": coords, "occ_vals": vals}

    @classmethod
    def deserialize(cls, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> "SparseOccupancyField":
        obj = cls(
            voxel_size=float(meta["voxel_size"]),
            occ_threshold=float(meta["occ_threshold"]),
            max_log_odds=float(meta["max_log_odds"]),
            min_log_odds=float(meta["min_log_odds"]),
        )
        obj._next_edit_id = int(meta.get("next_edit_id", 1))
        obj._epoch = int(meta.get("epoch", 1))
        obj.edits = [InteractiveEdit(**e) for e in meta.get("edits", [])]
        coords = arrays["occ_coords"]
        vals = arrays["occ_vals"]
        for i in range(len(coords)):
            k = (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2]))
            obj._voxels[k] = [float(v) for v in vals[i]]
        return obj
