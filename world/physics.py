"""First-person player controller, solid collision (walls, doors, neural voxels, sloped ground), and door interaction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from .schema import ColliderBox, Door, WorldRecord, Zone


@dataclass
class PlayerInput:
    forward: float = 0.0   # [-1, 1], W=+1, S=-1
    right: float = 0.0     # [-1, 1], D=+1, A=-1
    yaw_delta: float = 0.0 # radians (+CCW left, -CW right)
    pitch_delta: float = 0.0  # radians (+up, -down)
    interact: bool = False # press E to open/close targeted door
    sprint: bool = False

    @classmethod
    def from_any(cls, inp: Any) -> "PlayerInput":
        if inp is None:
            return cls()
        if isinstance(inp, cls):
            return inp
        if isinstance(inp, dict):
            return cls(
                forward=float(inp.get("forward", 0.0)),
                right=float(inp.get("right", 0.0)),
                yaw_delta=float(inp.get("yaw_delta", 0.0)),
                pitch_delta=float(inp.get("pitch_delta", 0.0)),
                interact=bool(inp.get("interact", False)),
                sprint=bool(inp.get("sprint", False)),
            )
        raise TypeError(f"Unsupported input type: {type(inp)}")


def camera_pose_opencv(pos_feet: list[float], eye_height: float, yaw: float, pitch: float) -> np.ndarray:
    """Compute 4x4 OpenCV c2w matrix (+x right, +y down, +z forward) in Z-up world."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    # Forward (+z in camera)
    fwd = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
    # Right (+x in camera): normalize(fwd x world_up) = (sy, -cy, 0)
    right = np.array([sy, -cy, 0.0], dtype=np.float64)
    # Down (+y in camera): fwd x right -> ensures det([right, down, fwd]) = +1
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-9)

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right.astype(np.float32)
    c2w[:3, 1] = down.astype(np.float32)
    c2w[:3, 2] = fwd.astype(np.float32)
    c2w[:3, 3] = np.array([pos_feet[0], pos_feet[1], pos_feet[2] + eye_height], dtype=np.float32)
    return c2w


def default_intrinsics(h: int, w: int, fov_y_deg: float = 60.0) -> np.ndarray:
    fy = 0.5 * float(h) / math.tan(math.radians(fov_y_deg) * 0.5)
    fx = fy
    return np.array(
        [
            [fx, 0.0, 0.5 * float(w)],
            [0.0, fy, 0.5 * float(h)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


class PhysicsWorld:
    """Deterministic collision & movement solver supporting walls, hinged doors, sloped floors, and neural voxels."""

    WALK_SPEED = 1.65       # m/s realistic walking speed
    SPRINT_SPEED = 3.2      # m/s brisk jog
    DOOR_ANGULAR_SPEED = 2.6  # rad/s (~0.6s to open)
    MAX_PITCH = math.radians(82.0)
    INTERACT_DIST = 2.6     # metres

    def __init__(self, record: WorldRecord) -> None:
        self.record = record
        self._zone_polys: list[tuple[Zone, Polygon]] = []
        for z in record.zones:
            if len(z.polygon_2d) >= 3:
                self._zone_polys.append((z, Polygon(z.polygon_2d)))

        # Precompute 2D/3D neural occupancy voxel spatial hash for fast C1 checks
        self._voxel_sets: list[tuple[float, int, set[tuple[int, int, int]]]] = []
        self.rebuild_voxel_index()

    def rebuild_voxel_index(self) -> None:
        self._voxel_sets = []
        for entry in self.record.neural_voxels:
            vs = float(entry["voxel_size"])
            iid = int(entry["instance_id"])
            coords = np.asarray(entry["coords"], dtype=np.int32)
            s = {(int(c[0]), int(c[1]), int(c[2])) for c in coords}
            if s:
                self._voxel_sets.append((vs, iid, s))

    def register_occupancy_voxels(
        self,
        points_xyz: np.ndarray,
        voxel_size: float,
        instance_id: int,
        filter_glass_mirrors: bool = True,
    ) -> int:
        """Ingest neurally reconstructed 3D obstacle points with strict mirror/glass collision firewall.

        Drops points near transparent windows, mirrors, or outside outer building walls so raw
        monocular depth failures on reflective/transparent surfaces can never spawn phantom walls.
        """
        pts = np.asarray(points_xyz, dtype=np.float32).reshape(-1, 3)
        if len(pts) == 0:
            return 0
        vs = max(float(voxel_size), 0.02)

        if filter_glass_mirrors:
            # Build exclusion AABBs around window (class 12) and mirror-tagged instances
            excl: list[tuple[np.ndarray, np.ndarray]] = []
            margin = 0.35
            for inst in self.record.instances:
                is_hazard = (inst.class_id == 12) or ("mirror" in inst.tags) or ("mirror" in inst.name.lower())
                if is_hazard and inst.tri_count > 0:
                    mn = np.asarray(inst.aabb_local[0], dtype=np.float32) - margin
                    mx = np.asarray(inst.aabb_local[1], dtype=np.float32) + margin
                    excl.append((mn, mx))
            if excl:
                keep = np.ones(len(pts), dtype=bool)
                for mn, mx in excl:
                    inside = np.all((pts >= mn) & (pts <= mx), axis=1)
                    keep &= ~inside
                pts = pts[keep]
            # Also drop points outside district XY bounds
            if len(pts) > 0:
                x0, y0, x1, y1 = self.record.meta.bounds_xy
                in_b = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
                pts = pts[in_b]

        if len(pts) == 0:
            return 0
        coords = np.floor(pts / vs).astype(np.int32)
        uniq = np.unique(coords, axis=0)
        # Replace any existing entry for same instance_id + voxel_size
        self.record.neural_voxels = [
            v for v in self.record.neural_voxels
            if not (int(v["instance_id"]) == int(instance_id) and abs(float(v["voxel_size"]) - vs) < 1e-6)
        ]
        self.record.neural_voxels.append(
            {"instance_id": int(instance_id), "voxel_size": vs, "coords": uniq}
        )
        self.rebuild_voxel_index()
        return int(len(uniq))

    def is_segment_occluded(self, p0: np.ndarray | list[float], p1: np.ndarray | list[float]) -> bool:
        """Fast ray-vs-OBB occlusion check against all solid walls and current hinged door poses."""
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        d = b - a
        seg_len = float(np.linalg.norm(d))
        if seg_len < 1e-5:
            return False
        rd = d / seg_len

        colliders = list(self.record.static_colliders) + self._dynamic_door_colliders()
        for box in colliders:
            # Transform ray into box local frame
            rel = a - np.asarray(box.center, dtype=np.float64)
            c = math.cos(-box.yaw)
            s = math.sin(-box.yaw)
            lo = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]], dtype=np.float64)
            ld = np.array([c * rd[0] - s * rd[1], s * rd[0] + c * rd[1], rd[2]], dtype=np.float64)
            he = np.asarray(box.half_extents, dtype=np.float64)

            tmin = 1e-3
            tmax = seg_len - 1e-3
            hit = True
            for axis in range(3):
                if abs(ld[axis]) < 1e-9:
                    if lo[axis] < -he[axis] or lo[axis] > he[axis]:
                        hit = False
                        break
                else:
                    inv = 1.0 / ld[axis]
                    t1 = (-he[axis] - lo[axis]) * inv
                    t2 = (he[axis] - lo[axis]) * inv
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        hit = False
                        break
            if hit:
                return True
        return False

    def zone_at(self, x: float, y: float, z: float | None = None) -> Zone | None:
        pt = Point(x, y)
        # Prefer interior zones when inside a building footprint
        interior_match: Zone | None = None
        exterior_match: Zone | None = None
        for zone, poly in self._zone_polys:
            if poly.covers(pt):
                if zone.kind == "interior":
                    if z is None or (zone.floor_z - 0.5 <= z <= zone.ceiling_z + 0.5):
                        interior_match = zone
                else:
                    exterior_match = zone
        return interior_match if interior_match is not None else exterior_match

    def ground_height_at(self, x: float, y: float, current_z: float) -> float:
        zone = self.zone_at(x, y, current_z)
        if zone is not None:
            return zone.floor_height_at(x, y)
        # Nearest zone fallback
        best_z = current_z
        best_d = float("inf")
        pt = Point(x, y)
        for z_obj, poly in self._zone_polys:
            d = poly.distance(pt)
            if d < best_d:
                best_d = d
                best_z = z_obj.floor_height_at(x, y)
        return best_z

    def _dynamic_door_colliders(self) -> list[ColliderBox]:
        boxes: list[ColliderBox] = []
        for door in self.record.doors:
            yaw = door.closed_yaw + door.open_sign * door.open_angle
            c, s = math.cos(yaw), math.sin(yaw)
            hx, hy, hz = door.hinge_pos
            cx = hx + c * (0.5 * door.width)
            cy = hy + s * (0.5 * door.width)
            cz = hz + 0.5 * door.height
            boxes.append(
                ColliderBox(
                    instance_id=door.instance_id,
                    center=[cx, cy, cz],
                    half_extents=[0.5 * door.width, max(0.5 * door.thickness, 0.04), 0.5 * door.height],
                    yaw=yaw,
                )
            )
        return boxes

    def _resolve_circle_obb_2d(
        self,
        px: float,
        py: float,
        pz: float,
        radius: float,
        height: float,
        box: ColliderBox,
    ) -> tuple[float, float, bool]:
        # Vertical overlap check (ignore overhead lintels or below-floor slabs)
        z_min = box.center[2] - box.half_extents[2]
        z_max = box.center[2] + box.half_extents[2]
        if z_max <= pz + 0.25 or z_min >= pz + height - 0.05:
            return px, py, False

        dx = px - box.center[0]
        dy = py - box.center[1]
        c = math.cos(-box.yaw)
        s = math.sin(-box.yaw)
        lx = c * dx - s * dy
        ly = s * dx + c * dy

        hx, hy = box.half_extents[0], box.half_extents[1]
        clx = max(-hx, min(hx, lx))
        cly = max(-hy, min(hy, ly))
        rx = lx - clx
        ry = ly - cly
        dist2 = rx * rx + ry * ry
        if dist2 >= radius * radius - 1e-12:
            return px, py, False

        if dist2 > 1e-10:
            dist = math.sqrt(dist2)
            push = radius - dist
            nlx = lx + (rx / dist) * push
            nly = ly + (ry / dist) * push
        else:
            # Circle center inside OBB: push out along nearest face
            pen_x = hx - abs(lx)
            pen_y = hy - abs(ly)
            if pen_x < pen_y:
                nlx = (hx + radius) if lx >= 0.0 else -(hx + radius)
                nly = ly
            else:
                nlx = lx
                nly = (hy + radius) if ly >= 0.0 else -(hy + radius)

        # Rotate back to world
        cw = math.cos(box.yaw)
        sw = math.sin(box.yaw)
        wx = box.center[0] + cw * nlx - sw * nly
        wy = box.center[1] + sw * nlx + cw * nly
        return wx, wy, True

    def _resolve_neural_voxels(
        self,
        px: float,
        py: float,
        pz: float,
        radius: float,
        height: float,
    ) -> tuple[float, float, bool]:
        hit_any = False
        for vs, _iid, vset in self._voxel_sets:
            r_cells = int(math.ceil(radius / vs)) + 1
            gx0 = int(math.floor(px / vs))
            gy0 = int(math.floor(py / vs))
            gz_min = int(math.floor((pz + 0.25) / vs))
            gz_max = int(math.floor((pz + height - 0.05) / vs))
            # Collect occupied candidate columns sorted nearest-first so head-on hits push straight back cleanly
            candidates: list[tuple[float, float, float]] = []
            half = 0.5 * vs
            for gx in range(gx0 - r_cells, gx0 + r_cells + 1):
                for gy in range(gy0 - r_cells, gy0 + r_cells + 1):
                    occupied = False
                    for gz in range(gz_min, gz_max + 1):
                        if (gx, gy, gz) in vset:
                            occupied = True
                            break
                    if not occupied:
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
                rx = px - clx
                ry = py - cly
                d2 = rx * rx + ry * ry
                if d2 < radius * radius:
                    hit_any = True
                    if d2 > 1e-10:
                        d = math.sqrt(d2)
                        push = radius - d
                        px += (rx / d) * push
                        py += (ry / d) * push
                    else:
                        pen_x = half - abs(px - vcx)
                        pen_y = half - abs(py - vcy)
                        if pen_x < pen_y:
                            px = vcx + (half + radius if px >= vcx else -(half + radius))
                        else:
                            py = vcy + (half + radius if py >= vcy else -(half + radius))
        return px, py, hit_any

    def _clamp_to_bounds(self, px: float, py: float, radius: float) -> tuple[float, float]:
        x0, y0, x1, y1 = self.record.meta.bounds_xy
        return (
            max(x0 + radius, min(x1 - radius, px)),
            max(y0 + radius, min(y1 - radius, py)),
        )

    def resolve_position(
        self,
        target_x: float,
        target_y: float,
        current_z: float,
        radius: float,
        height: float,
        iterations: int = 4,
    ) -> tuple[float, float, float, bool]:
        px, py = target_x, target_y
        pz = self.ground_height_at(px, py, current_z)
        colliders = list(self.record.static_colliders) + self._dynamic_door_colliders()
        collided = False
        for _ in range(iterations):
            step_hit = False
            for box in colliders:
                px, py, h = self._resolve_circle_obb_2d(px, py, pz, radius, height, box)
                step_hit = step_hit or h
            px, py, vh = self._resolve_neural_voxels(px, py, pz, radius, height)
            step_hit = step_hit or vh
            px, py = self._clamp_to_bounds(px, py, radius)
            if step_hit:
                collided = True
            else:
                break
        pz = self.ground_height_at(px, py, current_z)
        return px, py, pz, collided

    def find_target_door(self) -> Door | None:
        """Find nearest openable door within reach in front of the player's gaze."""
        pl = self.record.player
        c2w = camera_pose_opencv(pl.pos, pl.eye_height, pl.yaw, pl.pitch)
        eye = c2w[:3, 3]
        fwd = c2w[:3, 2]

        best_door: Door | None = None
        best_score = float("inf")
        for door in self.record.doors:
            if door.locked:
                continue
            center = door.center_world()
            vec = center - eye
            dist = float(np.linalg.norm(vec))
            if dist > self.INTERACT_DIST or dist < 1e-4:
                continue
            cos_ang = float(np.dot(vec / dist, fwd))
            if cos_ang < 0.35:
                continue
            score = dist - 0.6 * cos_ang
            if score < best_score:
                best_score = score
                best_door = door
        return best_door

    def toggle_door(self, door: Door, instant: bool = False) -> bool:
        if door.locked:
            return False
        is_open = door.target_angle > 0.5 * door.max_open_angle
        door.target_angle = 0.0 if is_open else door.max_open_angle
        if instant:
            door.open_angle = door.target_angle
        return True

    def step(self, inp: PlayerInput, dt: float) -> dict[str, Any]:
        dt = max(0.0, float(dt))
        pl = self.record.player
        pl.sim_time += dt

        # 1. Update view orientation
        pl.yaw = (pl.yaw + inp.yaw_delta) % (2.0 * math.pi)
        pl.pitch = max(-self.MAX_PITCH, min(self.MAX_PITCH, pl.pitch + inp.pitch_delta))

        # 2. Interact with targeted door
        interacted_door: int | None = None
        if inp.interact:
            d = self.find_target_door()
            if d is not None and self.toggle_door(d, instant=False):
                interacted_door = d.door_id

        # 3. Animate doors toward target_angle
        for door in self.record.doors:
            diff = door.target_angle - door.open_angle
            if abs(diff) > 1e-5:
                step_a = min(abs(diff), self.DOOR_ANGULAR_SPEED * dt)
                door.open_angle += math.copysign(step_a, diff)

        # 4. Advance dynamic pedestrians & vehicles
        for agent in self.record.agents:
            agent.phase += agent.speed * dt

        # 5. Substep horizontal player motion to prevent tunneling through thin doors/walls
        speed = self.SPRINT_SPEED if inp.sprint else self.WALK_SPEED
        cy, sy = math.cos(pl.yaw), math.sin(pl.yaw)
        fwd_xy = np.array([cy, sy], dtype=np.float64)
        right_xy = np.array([sy, -cy], dtype=np.float64)

        move = inp.forward * fwd_xy + inp.right * right_xy
        mag = float(np.linalg.norm(move))
        if mag > 1.0:
            move /= mag
        disp = move * (speed * dt)
        total_dist = float(np.linalg.norm(disp))
        n_sub = max(1, int(math.ceil(total_dist / 0.12)))
        sub_dx = disp[0] / n_sub
        sub_dy = disp[1] / n_sub

        px, py, pz = pl.pos[0], pl.pos[1], pl.pos[2]
        collided = False
        for _ in range(n_sub):
            nx, ny, nz, hit = self.resolve_position(
                px + sub_dx, py + sub_dy, pz, pl.radius, pl.height
            )
            # Prevent stepping up cliffs > 0.65m
            if nz - pz > 0.65:
                collided = True
                break
            px, py, pz = nx, ny, nz
            collided = collided or hit

        if dt > 1e-6:
            pl.vel = [(px - pl.pos[0]) / dt, (py - pl.pos[1]) / dt, (pz - pl.pos[2]) / dt]
        pl.pos = [float(px), float(py), float(pz)]

        return {
            "collided": collided,
            "interacted_door": interacted_door,
            "pos": list(pl.pos),
            "sim_time": pl.sim_time,
        }
