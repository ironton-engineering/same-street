"""Domain-agnostic world record schema, metre-UV mesh builder, and deterministic save/load.

Conventions:
- World space: right-handed, metres, Z up (+X East, +Y North, +Z Up).
- Camera space: OpenCV (+x right, +y down, +z forward).
- instance_id: int32, 1-based (0 = sky). Deterministic and immutable across save/reload.
- surface_id: int32, 1-based (0 = sky). Deterministic and immutable across save/reload.
- uv: float32 (2,), metre coordinates on the surface's canonical tangent frame.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np

CLASSES_PATH = Path(__file__).parent / "classes.json"


def load_class_table() -> tuple[dict[int, str], dict[str, int]]:
    raw = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    id_to_name = {int(k): str(v) for k, v in raw.items()}
    name_to_id = {v: k for k, v in id_to_name.items()}
    return id_to_name, name_to_id


ID_TO_CLASS, CLASS_TO_ID = load_class_table()


@dataclass
class Zone:
    zone_id: int
    name: str
    kind: str  # "exterior" | "interior"
    polygon_2d: list[list[float]]  # [[x, y], ...] CCW
    floor_z: float
    ceiling_z: float  # inf or sky height for exterior
    caption: str
    parent_building_id: int | None = None
    ambient_rgb: list[float] = field(default_factory=lambda: [0.55, 0.58, 0.62])
    floor_slope: list[float] = field(default_factory=lambda: [0.0, 0.0])  # [dz/dx, dz/dy]
    slope_origin: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def floor_height_at(self, x: float, y: float) -> float:
        dx = x - self.slope_origin[0]
        dy = y - self.slope_origin[1]
        return self.floor_z + self.floor_slope[0] * dx + self.floor_slope[1] * dy


@dataclass
class Building:
    building_id: int
    name: str
    footprint_2d: list[list[float]]  # [[x, y], ...] CCW
    base_z: float
    height: float
    enterable: bool
    caption: str
    interior_zone_ids: list[int] = field(default_factory=list)


@dataclass
class Instance:
    instance_id: int
    name: str
    class_id: int
    zone_id: int
    caption: str
    is_dynamic: bool = False
    solid: bool = True
    tri_start: int = 0
    tri_count: int = 0
    aabb_local: list[list[float]] = field(
        default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    transform: list[list[float]] = field(
        default_factory=lambda: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    p2_object_id: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class Surface:
    surface_id: int
    instance_id: int
    class_id: int
    origin: list[float]  # [x, y, z] in instance-local space
    u_axis: list[float]  # unit vector
    v_axis: list[float]  # unit vector
    normal: list[float]  # unit vector
    width_m: float
    height_m: float
    caption: str = ""


@dataclass
class Door:
    door_id: int
    instance_id: int
    name: str
    zone_a: int
    zone_b: int
    hinge_pos: list[float]  # [x, y, z] world bottom of hinge
    width: float
    height: float
    thickness: float
    closed_yaw: float  # radians in XY plane, direction from hinge to latch when closed
    open_sign: float = 1.0  # +1 CCW or -1 CW around +Z
    max_open_angle: float = 1.65  # ~95 degrees
    open_angle: float = 0.0
    target_angle: float = 0.0
    locked: bool = False
    caption: str = ""

    def current_transform(self) -> np.ndarray:
        """4x4 local-to-world transform. Local door occupies x in [0, width], y in [-t/2, t/2], z in [0, height]."""
        yaw = self.closed_yaw + self.open_sign * self.open_angle
        c, s = math.cos(yaw), math.sin(yaw)
        hx, hy, hz = self.hinge_pos
        return np.array(
            [
                [c, -s, 0.0, hx],
                [s, c, 0.0, hy],
                [0.0, 0.0, 1.0, hz],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def center_world(self) -> np.ndarray:
        M = self.current_transform()
        local_c = np.array([self.width * 0.5, 0.0, self.height * 0.5, 1.0], dtype=np.float32)
        return (M @ local_c)[:3]


@dataclass
class LightSource:
    light_id: int
    zone_id: int
    kind: str  # "directional" | "point" | "area"
    pos_or_dir: list[float]  # world position for point/area, unit direction TO light for directional
    color_rgb: list[float]
    intensity: float
    radius: float = 8.0


@dataclass
class DynamicAgent:
    agent_id: int
    instance_id: int
    kind: str  # "pedestrian" | "vehicle"
    waypoints: list[list[float]]  # [[x, y, z], ...]
    speed: float  # m/s
    phase: float = 0.0  # distance along polyline in metres
    closed_loop: bool = True
    radius: float = 0.35
    height: float = 1.75
    length: float = 0.6
    width: float = 0.5
    caption: str = ""

    def evaluate_pose(self) -> tuple[np.ndarray, float]:
        """Return (world_pos [3], yaw radians) at current phase."""
        pts = np.asarray(self.waypoints, dtype=np.float64)
        n = len(pts)
        if n == 0:
            return np.zeros(3, dtype=np.float32), 0.0
        if n == 1:
            return pts[0].astype(np.float32), 0.0

        segs = []
        lengths = []
        count = n if self.closed_loop else n - 1
        for i in range(count):
            a = pts[i]
            b = pts[(i + 1) % n]
            d = float(np.linalg.norm(b - a))
            if d > 1e-6:
                segs.append((a, b, d))
                lengths.append(d)
        total = sum(lengths)
        if total < 1e-6:
            return pts[0].astype(np.float32), 0.0

        if self.closed_loop:
            dist = self.phase % total
        else:
            # Ping-pong for open paths
            cycle = 2.0 * total
            d_mod = self.phase % cycle
            if d_mod <= total:
                dist = d_mod
            else:
                dist = cycle - d_mod

        acc = 0.0
        for a, b, seg_len in segs:
            if acc + seg_len >= dist - 1e-9:
                t = max(0.0, min(1.0, (dist - acc) / seg_len))
                pos = a + t * (b - a)
                delta = b - a
                yaw = math.atan2(delta[1], delta[0])
                return pos.astype(np.float32), float(yaw)
            acc += seg_len
        a, b, _ = segs[-1]
        return b.astype(np.float32), math.atan2(b[1] - a[1], b[0] - a[0])

    def current_transform(self) -> np.ndarray:
        pos, yaw = self.evaluate_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                [c, -s, 0.0, float(pos[0])],
                [s, c, 0.0, float(pos[1])],
                [0.0, 0.0, 1.0, float(pos[2])],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )


@dataclass
class PlayerState:
    pos: list[float]  # [x, y, z] feet position in world metres
    yaw: float = 0.0  # radians, 0 = +X, pi/2 = +Y
    pitch: float = 0.0  # radians, +up
    vel: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    eye_height: float = 1.65
    radius: float = 0.30
    height: float = 1.78
    sim_time: float = 0.0


@dataclass
class ColliderBox:
    """Axis-aligned or oriented 2D/3D solid collider box."""
    instance_id: int
    center: list[float]  # [x, y, z]
    half_extents: list[float]  # [hx, hy, hz]
    yaw: float = 0.0  # rotation around +Z


@dataclass
class DistrictMeta:
    name: str
    style_prompt: str
    weather: str
    time_of_day: str
    ambient_sky_rgb: list[float] = field(default_factory=lambda: [0.58, 0.62, 0.67])
    sun_direction: list[float] = field(default_factory=lambda: [0.3, -0.4, 0.866])
    sun_rgb: list[float] = field(default_factory=lambda: [0.92, 0.94, 0.98])
    sun_intensity: float = 0.75
    reference_images: list[str] = field(default_factory=list)
    source_spec: str = ""
    bounds_xy: list[float] = field(default_factory=lambda: [-100.0, -100.0, 100.0, 100.0])


@dataclass
class MeshBuffers:
    """Packed triangle buffers (either static world-space or dynamic local-space)."""
    v0: np.ndarray  # (N, 3) float32
    v1: np.ndarray  # (N, 3) float32
    v2: np.ndarray  # (N, 3) float32
    normal: np.ndarray  # (N, 3) float32
    uv0: np.ndarray  # (N, 2) float32 (metres)
    uv1: np.ndarray  # (N, 2) float32
    uv2: np.ndarray  # (N, 2) float32
    instance_id: np.ndarray  # (N,) int32
    class_id: np.ndarray  # (N,) uint8
    surface_id: np.ndarray  # (N,) int32

    @staticmethod
    def empty() -> "MeshBuffers":
        return MeshBuffers(
            v0=np.zeros((0, 3), dtype=np.float32),
            v1=np.zeros((0, 3), dtype=np.float32),
            v2=np.zeros((0, 3), dtype=np.float32),
            normal=np.zeros((0, 3), dtype=np.float32),
            uv0=np.zeros((0, 2), dtype=np.float32),
            uv1=np.zeros((0, 2), dtype=np.float32),
            uv2=np.zeros((0, 2), dtype=np.float32),
            instance_id=np.zeros((0,), dtype=np.int32),
            class_id=np.zeros((0,), dtype=np.uint8),
            surface_id=np.zeros((0,), dtype=np.int32),
        )

    def __len__(self) -> int:
        return int(self.v0.shape[0])


@dataclass
class WorldRecord:
    meta: DistrictMeta
    player: PlayerState
    zones: list[Zone]
    buildings: list[Building]
    instances: list[Instance]
    surfaces: list[Surface]
    doors: list[Door]
    lights: list[LightSource]
    agents: list[DynamicAgent]
    static_colliders: list[ColliderBox]
    static_mesh: MeshBuffers
    dynamic_mesh: MeshBuffers
    # Optional neurally registered occupancy voxels: dict[str, {voxel_size, coords (K,3) int32, instance_id}]
    neural_voxels: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = "0.1"

    def save(self, path: str | Path) -> Path:
        """Save world deterministically to a directory containing world.json + meshes.npz."""
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Persist current dynamic transforms inside instances too
        door_by_inst = {d.instance_id: d for d in self.doors}
        agent_by_inst = {a.instance_id: a for a in self.agents}
        for inst in self.instances:
            if inst.instance_id in door_by_inst:
                inst.transform = door_by_inst[inst.instance_id].current_transform().tolist()
            elif inst.instance_id in agent_by_inst:
                inst.transform = agent_by_inst[inst.instance_id].current_transform().tolist()

        doc = {
            "schema_version": self.schema_version,
            "meta": asdict(self.meta),
            "player": asdict(self.player),
            "zones": [asdict(z) for z in self.zones],
            "buildings": [asdict(b) for b in self.buildings],
            "instances": [asdict(i) for i in self.instances],
            "surfaces": [asdict(s) for s in self.surfaces],
            "doors": [asdict(d) for d in self.doors],
            "lights": [asdict(l) for l in self.lights],
            "agents": [asdict(a) for a in self.agents],
            "static_colliders": [asdict(c) for c in self.static_colliders],
            "neural_voxels_meta": [
                {
                    "instance_id": int(v["instance_id"]),
                    "voxel_size": float(v["voxel_size"]),
                    "count": int(len(v["coords"])),
                }
                for v in self.neural_voxels
            ],
        }
        (out_dir / "world.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
        )

        arrays: dict[str, np.ndarray] = {
            "s_v0": self.static_mesh.v0,
            "s_v1": self.static_mesh.v1,
            "s_v2": self.static_mesh.v2,
            "s_normal": self.static_mesh.normal,
            "s_uv0": self.static_mesh.uv0,
            "s_uv1": self.static_mesh.uv1,
            "s_uv2": self.static_mesh.uv2,
            "s_instance_id": self.static_mesh.instance_id,
            "s_class_id": self.static_mesh.class_id,
            "s_surface_id": self.static_mesh.surface_id,
            "d_v0": self.dynamic_mesh.v0,
            "d_v1": self.dynamic_mesh.v1,
            "d_v2": self.dynamic_mesh.v2,
            "d_normal": self.dynamic_mesh.normal,
            "d_uv0": self.dynamic_mesh.uv0,
            "d_uv1": self.dynamic_mesh.uv1,
            "d_uv2": self.dynamic_mesh.uv2,
            "d_instance_id": self.dynamic_mesh.instance_id,
            "d_class_id": self.dynamic_mesh.class_id,
            "d_surface_id": self.dynamic_mesh.surface_id,
        }
        for idx, v in enumerate(self.neural_voxels):
            arrays[f"nvox_{idx}"] = np.asarray(v["coords"], dtype=np.int32)

        np.savez(out_dir / "meshes.npz", **arrays)
        return out_dir

    @classmethod
    def load(cls, path: str | Path) -> "WorldRecord":
        in_dir = Path(path)
        if in_dir.is_file() and in_dir.name == "world.json":
            in_dir = in_dir.parent
        doc = json.loads((in_dir / "world.json").read_text(encoding="utf-8"))
        npz = np.load(in_dir / "meshes.npz")

        static_mesh = MeshBuffers(
            v0=npz["s_v0"].astype(np.float32),
            v1=npz["s_v1"].astype(np.float32),
            v2=npz["s_v2"].astype(np.float32),
            normal=npz["s_normal"].astype(np.float32),
            uv0=npz["s_uv0"].astype(np.float32),
            uv1=npz["s_uv1"].astype(np.float32),
            uv2=npz["s_uv2"].astype(np.float32),
            instance_id=npz["s_instance_id"].astype(np.int32),
            class_id=npz["s_class_id"].astype(np.uint8),
            surface_id=npz["s_surface_id"].astype(np.int32),
        )
        dynamic_mesh = MeshBuffers(
            v0=npz["d_v0"].astype(np.float32),
            v1=npz["d_v1"].astype(np.float32),
            v2=npz["d_v2"].astype(np.float32),
            normal=npz["d_normal"].astype(np.float32),
            uv0=npz["d_uv0"].astype(np.float32),
            uv1=npz["d_uv1"].astype(np.float32),
            uv2=npz["d_uv2"].astype(np.float32),
            instance_id=npz["d_instance_id"].astype(np.int32),
            class_id=npz["d_class_id"].astype(np.uint8),
            surface_id=npz["d_surface_id"].astype(np.int32),
        )

        neural_voxels = []
        for idx, vm in enumerate(doc.get("neural_voxels_meta", [])):
            neural_voxels.append(
                {
                    "instance_id": int(vm["instance_id"]),
                    "voxel_size": float(vm["voxel_size"]),
                    "coords": npz[f"nvox_{idx}"].astype(np.int32),
                }
            )

        return cls(
            meta=DistrictMeta(**doc["meta"]),
            player=PlayerState(**doc["player"]),
            zones=[Zone(**z) for z in doc["zones"]],
            buildings=[Building(**b) for b in doc["buildings"]],
            instances=[Instance(**i) for i in doc["instances"]],
            surfaces=[Surface(**s) for s in doc["surfaces"]],
            doors=[Door(**d) for d in doc["doors"]],
            lights=[LightSource(**l) for l in doc["lights"]],
            agents=[DynamicAgent(**a) for a in doc["agents"]],
            static_colliders=[ColliderBox(**c) for c in doc["static_colliders"]],
            static_mesh=static_mesh,
            dynamic_mesh=dynamic_mesh,
            neural_voxels=neural_voxels,
            schema_version=doc.get("schema_version", "0.1"),
        )


class GeometryBuilder:
    """Deterministic builder for static and dynamic meshes with metre-scale surface UVs.

    Every logical surface gets a unique surface_id and canonical orthonormal (u_axis, v_axis)
    originated at its local bottom-left corner so UV is in exact metres.
    """

    def __init__(self) -> None:
        self._next_instance_id = 1
        self._next_surface_id = 1
        self.instances: list[Instance] = []
        self.surfaces: list[Surface] = []
        self.static_colliders: list[ColliderBox] = []

        self._s_tris: list[tuple] = []
        self._d_tris: list[tuple] = []

    def alloc_instance(
        self,
        name: str,
        class_name: str,
        zone_id: int,
        caption: str,
        is_dynamic: bool = False,
        solid: bool = True,
        p2_object_id: str | None = None,
        tags: list[str] | None = None,
    ) -> Instance:
        inst = Instance(
            instance_id=self._next_instance_id,
            name=name,
            class_id=CLASS_TO_ID[class_name],
            zone_id=zone_id,
            caption=caption,
            is_dynamic=is_dynamic,
            solid=solid,
            tri_start=len(self._d_tris) if is_dynamic else len(self._s_tris),
            tri_count=0,
            p2_object_id=p2_object_id,
            tags=list(tags or []),
        )
        self._next_instance_id += 1
        self.instances.append(inst)
        return inst

    def add_quad(
        self,
        inst: Instance,
        p00: np.ndarray | list[float],
        p10: np.ndarray | list[float],
        p11: np.ndarray | list[float],
        p01: np.ndarray | list[float],
        class_name: str | None = None,
        caption: str = "",
        double_sided: bool = False,
    ) -> int:
        """Add a planar quad with exact metre-scaled UVs rooted at p00.

        Winding (p00, p10, p11) and (p00, p11, p01) gives outward normal (p10 - p00) x (p01 - p00).
        """
        a = np.asarray(p00, dtype=np.float64)
        b = np.asarray(p10, dtype=np.float64)
        c = np.asarray(p11, dtype=np.float64)
        d = np.asarray(p01, dtype=np.float64)

        u_vec = b - a
        u_len = float(np.linalg.norm(u_vec))
        v_raw = d - a
        if u_len < 1e-6:
            return 0
        u_axis = u_vec / u_len
        n_vec = np.cross(u_vec, v_raw)
        n_len = float(np.linalg.norm(n_vec))
        if n_len < 1e-6:
            return 0
        normal = n_vec / n_len
        v_axis = np.cross(normal, u_axis)
        v_axis = v_axis / max(float(np.linalg.norm(v_axis)), 1e-9)

        def proj_uv(p: np.ndarray) -> np.ndarray:
            rel = p - a
            return np.array([float(np.dot(rel, u_axis)), float(np.dot(rel, v_axis))], dtype=np.float32)

        uv00 = proj_uv(a)
        uv10 = proj_uv(b)
        uv11 = proj_uv(c)
        uv01 = proj_uv(d)

        cls_id = CLASS_TO_ID[class_name] if class_name is not None else inst.class_id
        surf_id = self._next_surface_id
        self._next_surface_id += 1

        max_u = max(uv00[0], uv10[0], uv11[0], uv01[0]) - min(uv00[0], uv10[0], uv11[0], uv01[0])
        max_v = max(uv00[1], uv10[1], uv11[1], uv01[1]) - min(uv00[1], uv10[1], uv11[1], uv01[1])
        self.surfaces.append(
            Surface(
                surface_id=surf_id,
                instance_id=inst.instance_id,
                class_id=cls_id,
                origin=a.astype(np.float32).tolist(),
                u_axis=u_axis.astype(np.float32).tolist(),
                v_axis=v_axis.astype(np.float32).tolist(),
                normal=normal.astype(np.float32).tolist(),
                width_m=float(max_u),
                height_m=float(max_v),
                caption=caption or inst.caption,
            )
        )

        target = self._d_tris if inst.is_dynamic else self._s_tris
        n32 = normal.astype(np.float32)
        target.append((a.astype(np.float32), b.astype(np.float32), c.astype(np.float32), n32, uv00, uv10, uv11, inst.instance_id, cls_id, surf_id))
        target.append((a.astype(np.float32), c.astype(np.float32), d.astype(np.float32), n32, uv00, uv11, uv01, inst.instance_id, cls_id, surf_id))
        inst.tri_count += 2

        if double_sided:
            self.add_quad(inst, d, c, b, a, class_name=class_name, caption=caption, double_sided=False)
        return surf_id

    def add_polygon_planar(
        self,
        inst: Instance,
        pts_3d: list[list[float]] | np.ndarray,
        normal_hint: list[float] | None = None,
        class_name: str | None = None,
        caption: str = "",
    ) -> int:
        """Add a convex or ear-clipped simple planar polygon as one deterministic surface."""
        pts = np.asarray(pts_3d, dtype=np.float64)
        if len(pts) < 3:
            return 0
        # Compute Newell normal
        n = np.zeros(3, dtype=np.float64)
        for i in range(len(pts)):
            p = pts[i]
            q = pts[(i + 1) % len(pts)]
            n[0] += (p[1] - q[1]) * (p[2] + q[2])
            n[1] += (p[2] - q[2]) * (p[0] + q[0])
            n[2] += (p[0] - q[0]) * (p[1] + q[1])
        n_len = float(np.linalg.norm(n))
        if n_len < 1e-8:
            return 0
        normal = n / n_len
        if normal_hint is not None and float(np.dot(normal, np.asarray(normal_hint, dtype=np.float64))) < 0:
            pts = pts[::-1].copy()
            normal = -normal

        # Canonical UV basis in metres: if horizontal, align u=+X, v=+Y; else u horizontal
        if abs(normal[2]) > 0.9:
            u_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            u_axis = u_axis - np.dot(u_axis, normal) * normal
            u_axis /= np.linalg.norm(u_axis)
        else:
            u_axis = np.cross(np.array([0.0, 0.0, 1.0]), normal)
            u_axis /= max(float(np.linalg.norm(u_axis)), 1e-9)
        v_axis = np.cross(normal, u_axis)
        v_axis /= max(float(np.linalg.norm(v_axis)), 1e-9)

        # Project to 2D for ear-clipping & metric UVs rooted at min corner
        rel = pts - pts[0]
        uv2d = np.stack([rel @ u_axis, rel @ v_axis], axis=-1)
        uv_min = uv2d.min(axis=0)
        uv2d_m = (uv2d - uv_min).astype(np.float32)
        origin = pts[0] + uv_min[0] * u_axis + uv_min[1] * v_axis

        tris_idx = _ear_clip_2d(uv2d)
        if not tris_idx:
            return 0

        cls_id = CLASS_TO_ID[class_name] if class_name is not None else inst.class_id
        surf_id = self._next_surface_id
        self._next_surface_id += 1

        span = uv2d.max(axis=0) - uv_min
        self.surfaces.append(
            Surface(
                surface_id=surf_id,
                instance_id=inst.instance_id,
                class_id=cls_id,
                origin=origin.astype(np.float32).tolist(),
                u_axis=u_axis.astype(np.float32).tolist(),
                v_axis=v_axis.astype(np.float32).tolist(),
                normal=normal.astype(np.float32).tolist(),
                width_m=float(span[0]),
                height_m=float(span[1]),
                caption=caption or inst.caption,
            )
        )

        target = self._d_tris if inst.is_dynamic else self._s_tris
        n32 = normal.astype(np.float32)
        pts32 = pts.astype(np.float32)
        for i0, i1, i2 in tris_idx:
            target.append((pts32[i0], pts32[i1], pts32[i2], n32, uv2d_m[i0], uv2d_m[i1], uv2d_m[i2], inst.instance_id, cls_id, surf_id))
            inst.tri_count += 1
        return surf_id

    def add_box(
        self,
        inst: Instance,
        min_xyz: list[float] | np.ndarray,
        max_xyz: list[float] | np.ndarray,
        yaw: float = 0.0,
        pivot_xy: tuple[float, float] | None = None,
        add_collider: bool = True,
        face_classes: dict[str, str] | None = None,
        skip_faces: set[str] | None = None,
    ) -> list[int]:
        """Add an oriented 6-face box with outward normals and metre UVs per face."""
        mn = np.asarray(min_xyz, dtype=np.float64)
        mx = np.asarray(max_xyz, dtype=np.float64)
        x0, y0, z0 = mn
        x1, y1, z1 = mx

        cx = 0.5 * (x0 + x1) if pivot_xy is None else pivot_xy[0]
        cy = 0.5 * (y0 + y1) if pivot_xy is None else pivot_xy[1]
        c_y, s_y = math.cos(yaw), math.sin(yaw)

        def rot(p: tuple[float, float, float]) -> np.ndarray:
            dx, dy = p[0] - cx, p[1] - cy
            return np.array([cx + c_y * dx - s_y * dy, cy + s_y * dx + c_y * dy, p[2]], dtype=np.float64)

        # 8 corners
        p000 = rot((x0, y0, z0))
        p100 = rot((x1, y0, z0))
        p110 = rot((x1, y1, z0))
        p010 = rot((x0, y1, z0))
        p001 = rot((x0, y0, z1))
        p101 = rot((x1, y0, z1))
        p111 = rot((x1, y1, z1))
        p011 = rot((x0, y1, z1))

        faces = [
            ("-y", p000, p100, p101, p001),
            ("+y", p110, p010, p011, p111),
            ("-x", p010, p000, p001, p011),
            ("+x", p100, p110, p111, p101),
            ("+z", p001, p101, p111, p011),
            ("-z", p010, p110, p100, p000),
        ]
        skip = skip_faces or set()
        fcls = face_classes or {}
        surf_ids = []
        for fname, a, b, c, d in faces:
            if fname in skip:
                continue
            sid = self.add_quad(inst, a, b, c, d, class_name=fcls.get(fname))
            if sid:
                surf_ids.append(sid)

        if add_collider and inst.solid and not inst.is_dynamic:
            center_local = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)], dtype=np.float64)
            center_w = rot((center_local[0], center_local[1], center_local[2]))
            half = 0.5 * (mx - mn)
            self.static_colliders.append(
                ColliderBox(
                    instance_id=inst.instance_id,
                    center=center_w.astype(np.float32).tolist(),
                    half_extents=half.astype(np.float32).tolist(),
                    yaw=float(yaw),
                )
            )
        return surf_ids

    def add_wall_segment(
        self,
        inst: Instance,
        p0_xy: tuple[float, float],
        p1_xy: tuple[float, float],
        z0: float,
        z1: float,
        thickness: float,
        openings: list[dict[str, float]] | None = None,
        out_class: str = "wall_exterior",
        in_class: str = "wall_interior",
        add_collider: bool = True,
    ) -> list[int]:
        """Build a solid wall segment with optional rectangular openings (doors/windows).

        `openings`: list of {s0, s1, z0, z1} where s is distance along p0->p1 in metres.
        Left of p0->p1 is "in_class" (+local y), right of p0->p1 is "out_class" (-local y).
        """
        dx = p1_xy[0] - p0_xy[0]
        dy = p1_xy[1] - p0_xy[1]
        length = math.hypot(dx, dy)
        if length < 1e-4 or z1 <= z0:
            return []
        yaw = math.atan2(dy, dx)
        tx, ty = dx / length, dy / length
        nx, ny = -ty, tx  # left normal (+local y)
        half_t = 0.5 * thickness

        ops = sorted(openings or [], key=lambda o: o["s0"])
        # Partition length into solid strips and opening strips
        s_cuts = [0.0, length]
        for o in ops:
            s_cuts.extend([max(0.0, min(length, o["s0"])), max(0.0, min(length, o["s1"]))])
        s_cuts = sorted(set(round(s, 5) for s in s_cuts))

        surf_ids: list[int] = []
        for i in range(len(s_cuts) - 1):
            sa, sb = s_cuts[i], s_cuts[i + 1]
            if sb - sa < 1e-4:
                continue
            smid = 0.5 * (sa + sb)
            matching = [o for o in ops if o["s0"] <= smid <= o["s1"]]
            if not matching:
                z_intervals = [(z0, z1)]
            else:
                # Subtract opening z intervals from [z0, z1]
                z_intervals = [(z0, z1)]
                for o in matching:
                    oz0, oz1 = o["z0"], o["z1"]
                    next_iv = []
                    for za, zb in z_intervals:
                        if oz1 <= za or oz0 >= zb:
                            next_iv.append((za, zb))
                        else:
                            if oz0 > za + 1e-4:
                                next_iv.append((za, oz0))
                            if oz1 < zb - 1e-4:
                                next_iv.append((oz1, zb))
                    z_intervals = next_iv

            for za, zb in z_intervals:
                if zb - za < 1e-4:
                    continue
                # Build oriented box for strip [sa, sb] x [-half_t, +half_t] x [za, zb]
                # Express in coordinates rotated around p0_xy
                cx = p0_xy[0] + tx * 0.5 * (sa + sb)
                cy = p0_xy[1] + ty * 0.5 * (sa + sb)
                half_l = 0.5 * (sb - sa)
                surf_ids.extend(
                    self.add_box(
                        inst,
                        [cx - half_l, cy - half_t, za],
                        [cx + half_l, cy + half_t, zb],
                        yaw=yaw,
                        pivot_xy=(cx, cy),
                        add_collider=add_collider,
                        face_classes={"-y": out_class, "+y": in_class},
                    )
                )
        return surf_ids

    def finalize(self) -> tuple[MeshBuffers, MeshBuffers]:
        static_buf = _pack_tris(self._s_tris)
        dynamic_buf = _pack_tris(self._d_tris)

        # Compute exact local AABB per instance
        for inst in self.instances:
            buf = dynamic_buf if inst.is_dynamic else static_buf
            if inst.tri_count > 0:
                s, e = inst.tri_start, inst.tri_start + inst.tri_count
                verts = np.concatenate([buf.v0[s:e], buf.v1[s:e], buf.v2[s:e]], axis=0)
                inst.aabb_local = [verts.min(axis=0).tolist(), verts.max(axis=0).tolist()]
        return static_buf, dynamic_buf


def _pack_tris(tris: list[tuple]) -> MeshBuffers:
    if not tris:
        return MeshBuffers.empty()
    return MeshBuffers(
        v0=np.stack([t[0] for t in tris], axis=0).astype(np.float32),
        v1=np.stack([t[1] for t in tris], axis=0).astype(np.float32),
        v2=np.stack([t[2] for t in tris], axis=0).astype(np.float32),
        normal=np.stack([t[3] for t in tris], axis=0).astype(np.float32),
        uv0=np.stack([t[4] for t in tris], axis=0).astype(np.float32),
        uv1=np.stack([t[5] for t in tris], axis=0).astype(np.float32),
        uv2=np.stack([t[6] for t in tris], axis=0).astype(np.float32),
        instance_id=np.array([t[7] for t in tris], dtype=np.int32),
        class_id=np.array([t[8] for t in tris], dtype=np.uint8),
        surface_id=np.array([t[9] for t in tris], dtype=np.int32),
    )


def _ear_clip_2d(pts: np.ndarray) -> list[tuple[int, int, int]]:
    """Simple CCW ear-clipping triangulation for planar polygons."""
    n = len(pts)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]
    # Signed area
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i, 0] * pts[j, 1] - pts[j, 0] * pts[i, 1]
    indices = list(range(n))
    if area < 0:
        indices.reverse()

    def cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        c1 = cross2(a, b, p)
        c2 = cross2(b, c, p)
        c3 = cross2(c, a, p)
        return (c1 >= -1e-9) and (c2 >= -1e-9) and (c3 >= -1e-9)

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(indices) > 3 and guard < n * n + 10:
        guard += 1
        clipped = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]
            a, b, c = pts[i_prev], pts[i_curr], pts[i_next]
            if cross2(a, b, c) <= 1e-9:
                continue
            inside = False
            for j in indices:
                if j in (i_prev, i_curr, i_next):
                    continue
                if point_in_tri(pts[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((i_prev, i_curr, i_next))
                indices.pop(i)
                clipped = True
                break
        if not clipped:
            # Degenerate fallback: fan remaining vertices
            for k in range(1, len(indices) - 1):
                tris.append((indices[0], indices[k], indices[k + 1]))
            indices = []
            break
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    return tris
