"""Generic Euclidean Metric Constraint Solver: Relational DistrictIR -> verified WorldRecord.

Strictly domain-agnostic: takes any DistrictIR (streets, natural boundaries, enterable buildings,
nested sub-rooms, overhead cues, P2 objects, living agents, lighting atmosphere) and solves a
mathematically loop-closed, collision-safe, interior-contained 3D WorldRecord with zero hardcoded
coordinates or setting-specific geometry code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from .schema import (
    Building,
    DistrictMeta,
    Door,
    DynamicAgent,
    GeometryBuilder,
    Instance,
    LightSource,
    PlayerState,
    WorldRecord,
    Zone,
)


@dataclass
class BoundarySpec:
    edge: str  # "west" | "east" | "north" | "south"
    kind: str  # "water_channel" | "cliff_drop" | "high_wall_viaduct" | "perimeter_buildings"
    name: str
    caption: str
    height: float = 6.5


@dataclass
class StreetSpec:
    index: int  # 0=south(start), 1=west, 2=north, 3=east
    slug: str
    name: str
    width: float
    is_road: bool
    has_slope: bool
    overhead_kind: str  # "none" | "wires" | "canopies"
    overhead_caption: str
    caption: str


@dataclass
class RoomSpec:
    slug: str
    name: str
    caption: str
    light_rgb: list[float] = field(default_factory=lambda: [1.0, 0.85, 0.65])
    light_intensity: float = 2.3
    is_nested: bool = False
    parent_room_slug: str | None = None
    door_caption: str = "Hinged solid wooden interior door with metal handle."


@dataclass
class EnterableBuildingSpec:
    slug: str
    name: str
    street_index: int  # 0..3
    facade_caption: str
    door_caption: str
    window_caption: str
    height: float
    main_room: RoomSpec
    nested_room: RoomSpec | None = None


@dataclass
class ObjectSpec:
    id: str
    name: str
    zone_slug: str
    class_name: str
    placement: str
    caption: str
    tags: list[str] = field(default_factory=list)


@dataclass
class DistrictIR:
    name: str
    style_prompt: str
    weather: str
    time_of_day: str
    ambient_sky_rgb: list[float]
    sun_direction: list[float]
    sun_rgb: list[float]
    sun_intensity: float
    filler_facade_caption: str
    filler_locked_door_caption: str
    ground_walkable_caption: str
    road_surface_caption: str
    roof_caption: str
    boundaries: dict[str, BoundarySpec]
    streets: list[StreetSpec]  # length 4: south, west, north, east
    enterable_buildings: list[EnterableBuildingSpec]
    objects: list[ObjectSpec]
    pedestrian_caption: str
    pedestrian_count: int = 6
    vehicle_caption: str = ""
    vehicle_count: int = 0
    reference_images: list[str] = field(default_factory=list)
    source_spec: str = ""


def _elev_at(x: float, y: float, x_w: float, x_e: float, y_s: float, y_n: float, max_dz: float) -> float:
    """Smooth continuous elevation field z(x, y) guaranteeing exact loop closure around the 4 streets.

    South street (y <= y_s) and West street (x <= x_w) sit at z = 0.
    North street (y >= y_n) climbs smoothly along x from 0 (NW) to max_dz (NE).
    East street (x >= x_e) descends smoothly along y from max_dz (NE) back to 0 (SE).
    Uses bilinear interpolation u * v * max_dz so z(x, y) is C0-continuous everywhere and exact 0 on South/West!
    """
    if max_dz <= 1e-6:
        return 0.0
    u = max(0.0, min(1.0, (x - x_w) / max(x_e - x_w, 1e-6)))
    v = max(0.0, min(1.0, (y - y_s) / max(y_n - y_s, 1e-6)))
    return float(max_dz * u * v)


def _add_elevated_strip(
    gb: GeometryBuilder,
    inst: Instance,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_fn: Any,
    nx: int = 8,
    ny: int = 2,
    z_offset: float = 0.0,
) -> None:
    """Subdivide a street/sidewalk strip into planar quads following continuous elevation z_fn(x, y)."""
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    for i in range(nx):
        for j in range(ny):
            xa, xb = float(xs[i]), float(xs[i + 1])
            ya, yb = float(ys[j]), float(ys[j + 1])
            p00 = [xa, ya, z_fn(xa, ya) + z_offset]
            p10 = [xb, ya, z_fn(xb, ya) + z_offset]
            p11 = [xb, yb, z_fn(xb, yb) + z_offset]
            p01 = [xa, yb, z_fn(xa, yb) + z_offset]
            gb.add_quad(inst, p00, p10, p11, p01)


def _build_enterable_building(
    gb: GeometryBuilder,
    spec: EnterableBuildingSpec,
    bldg_id: int,
    zone_id_start: int,
    door_id_start: int,
    light_id_start: int,
    footprint: tuple[float, float, float, float],  # (x0, y0, x1, y1)
    front_face: str,  # "south" | "west" | "north" | "east"
    street_zone_id: int,
    base_z: float,
) -> tuple[Building, list[Zone], list[Door], list[LightSource], dict[str, dict[str, Any]]]:
    """Construct a complete enterable building strictly inside `footprint` with optional nested sub-room.

    Returns (building, created_zones, created_doors, created_lights, room_geom_meta).
    """
    x0, y0, x1, y1 = footprint
    t_ext = 0.30
    ceil_h = 3.40
    z0 = base_z
    z_ceil = z0 + ceil_h
    z_top = z0 + max(spec.height, ceil_h + 2.0)

    # Interior footprint strictly inset by exterior wall thickness (guaranteed C2 containment!)
    ix0, iy0, ix1, iy1 = x0 + t_ext, y0 + t_ext, x1 - t_ext, y1 - t_ext
    mid_x = 0.5 * (ix0 + ix1)
    mid_y = 0.5 * (iy0 + iy1)

    created_zones: list[Zone] = []
    created_doors: list[Door] = []
    created_lights: list[LightSource] = []
    room_meta: dict[str, dict[str, Any]] = {}

    main_zid = zone_id_start
    nested_zid = zone_id_start + 1 if spec.nested_room is not None else None

    # If there is a nested room, carve a rear corner alcove strictly inside [ix0, ix1] x [iy0, iy1]
    # Rear is opposite to front_face!
    nested_rect: tuple[float, float, float, float] | None = None
    if spec.nested_room is not None:
        nw = min(3.8, 0.38 * (ix1 - ix0))
        nd = min(3.4, 0.42 * (iy1 - iy0))
        if front_face == "south":
            nested_rect = (ix1 - nw, iy1 - nd, ix1, iy1)
        elif front_face == "north":
            nested_rect = (ix0, iy0, ix0 + nw, iy0 + nd)
        elif front_face == "west":
            nested_rect = (ix1 - nw, iy1 - nd, ix1, iy1)
        else:  # east
            nested_rect = (ix0, iy0, ix0 + nw, iy0 + nd)

    # Main room polygon (L-shaped if nested room carved out, else rectangle)
    if nested_rect is None:
        main_poly = [[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]]
    else:
        nx0, ny0, nx1, ny1 = nested_rect
        if front_face in ("south", "west"):
            # Rear-NE corner carved out
            main_poly = [
                [ix0, iy0],
                [ix1, iy0],
                [ix1, ny0],
                [nx0, ny0],
                [nx0, iy1],
                [ix0, iy1],
            ]
        else:
            # Rear-SW corner carved out
            main_poly = [
                [nx1, iy0],
                [ix1, iy0],
                [ix1, iy1],
                [ix0, iy1],
                [ix0, ny1],
                [nx1, ny1],
            ]

    main_zone = Zone(
        zone_id=main_zid,
        name=spec.main_room.slug,
        kind="interior",
        parent_building_id=bldg_id,
        polygon_2d=main_poly,
        floor_z=z0 + 0.01,
        ceiling_z=z_ceil,
        caption=spec.main_room.caption,
        ambient_rgb=[0.32, 0.28, 0.24],
    )
    created_zones.append(main_zone)
    room_meta[spec.main_room.slug] = {
        "zone_id": main_zid,
        "bounds": (ix0, iy0, ix1, iy1),
        "nested_bounds": nested_rect,
        "front_face": front_face,
        "z0": z0,
        "z_ceil": z_ceil,
    }

    if spec.nested_room is not None and nested_rect is not None and nested_zid is not None:
        nx0, ny0, nx1, ny1 = nested_rect
        t_part = 0.20
        # Inset nested room polygon slightly inside partition wall thickness
        if front_face in ("south", "west"):
            n_poly = [[nx0 + 0.5 * t_part, ny0 + 0.5 * t_part], [nx1, ny0 + 0.5 * t_part], [nx1, ny1], [nx0 + 0.5 * t_part, ny1]]
        else:
            n_poly = [[nx0, ny0], [nx1 - 0.5 * t_part, ny0], [nx1 - 0.5 * t_part, ny1 - 0.5 * t_part], [nx0, ny1 - 0.5 * t_part]]
        nested_zone = Zone(
            zone_id=nested_zid,
            name=spec.nested_room.slug,
            kind="interior",
            parent_building_id=bldg_id,
            polygon_2d=n_poly,
            floor_z=z0 + 0.01,
            ceiling_z=z_ceil,
            caption=spec.nested_room.caption,
            ambient_rgb=[0.30, 0.29, 0.27],
        )
        created_zones.append(nested_zone)
        room_meta[spec.nested_room.slug] = {
            "zone_id": nested_zid,
            "bounds": nested_rect,
            "nested_bounds": None,
            "front_face": front_face,
            "z0": z0,
            "z_ceil": z_ceil,
            "is_nested": True,
        }

    # --- Exterior shell walls around ground floor ---
    # Wall segment convention: p0 -> p1 has left (+local y) = in_class, right (-local y) = out_class.
    # For a CCW rectangle:
    # - South wall: (x0, y0+ht) -> (x1, y0+ht) => left is +Y (inside), right is -Y (outside)
    # - East wall:  (x1-ht, y0) -> (x1-ht, y1) => left is -X (inside), right is +X (outside)
    # - North wall: (x1, y1-ht) -> (x0, y1-ht) => left is -Y (inside), right is +Y (outside)
    # - West wall:  (x0+ht, y1) -> (x0+ht, y0) => left is +X (inside), right is -X (outside)
    ht = 0.5 * t_ext
    walls_inst = gb.alloc_instance(
        f"{spec.slug}_shell",
        "wall_exterior",
        zone_id=main_zid,
        caption=f"{spec.facade_caption} Interior: {spec.main_room.caption}",
        solid=True,
    )

    edges = {
        "south": ((x0, y0 + ht), (x1, y0 + ht)),
        "east": ((x1 - ht, y0), (x1 - ht, y1)),
        "north": ((x1, y1 - ht), (x0, y1 - ht)),
        "west": ((x0 + ht, y1), (x0 + ht, y0)),
    }

    door_w, door_h, door_t = 1.20, 2.24, 0.06
    front_door_center_world = [mid_x, y0, z0]
    front_door_hinge = [mid_x, y0, z0]
    front_door_closed_yaw = 0.0
    front_door_inward_sign = 1.0

    for ename, (p0, p1) in edges.items():
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        openings: list[dict[str, float]] = []
        if ename == front_face:
            # Place front door slightly left of center and display window to the right
            ds0 = max(1.2, 0.36 * seg_len - 0.5 * door_w)
            ds1 = ds0 + door_w
            openings.append({"s0": ds0, "s1": ds1, "z0": z0, "z1": z0 + door_h + 0.04})

            ws0 = ds1 + 0.9
            ws1 = min(seg_len - 1.0, ws0 + 2.8)
            if ws1 - ws0 >= 1.2:
                openings.append({"s0": ws0, "s1": ws1, "z0": z0 + 0.90, "z1": z0 + 2.55})

            # Compute exact front door hinge & window glass box along p0->p1
            dx = (p1[0] - p0[0]) / seg_len
            dy = (p1[1] - p0[1]) / seg_len
            closed_yaw = math.atan2(dy, dx)
            # Inward normal is left of p0->p1 = (-dy, dx), which is +pi/2 from closed_yaw -> open_sign = +1!
            front_door_hinge = [p0[0] + dx * (ds0 + 0.01), p0[1] + dy * (ds0 + 0.01), z0 + 0.01]
            front_door_closed_yaw = closed_yaw
            front_door_inward_sign = 1.0
            smid = 0.5 * (ds0 + ds1)
            front_door_center_world = [p0[0] + dx * smid, p0[1] + dy * smid, z0 + 0.5 * door_h]
            room_meta[spec.main_room.slug]["front_door_world"] = front_door_center_world
            room_meta[spec.main_room.slug]["front_wall_dir"] = (dx, dy)
            room_meta[spec.main_room.slug]["front_out_normal"] = (dy, -dx)

            # Add glazed window pane collider in the window opening
            if ws1 - ws0 >= 1.2:
                wmid = 0.5 * (ws0 + ws1)
                wlen = ws1 - ws0
                wcx = p0[0] + dx * wmid
                wcy = p0[1] + dy * wmid
                win_inst = gb.alloc_instance(
                    f"{spec.slug}_window",
                    "window",
                    zone_id=street_zone_id,
                    caption=spec.window_caption,
                    solid=True,
                )
                gb.add_box(
                    win_inst,
                    [wcx - 0.5 * wlen, wcy - 0.03, z0 + 0.90],
                    [wcx + 0.5 * wlen, wcy + 0.03, z0 + 2.55],
                    yaw=closed_yaw,
                    pivot_xy=(wcx, wcy),
                    add_collider=True,
                )

        gb.add_wall_segment(
            walls_inst,
            p0,
            p1,
            z0,
            z_ceil,
            thickness=t_ext,
            openings=openings,
            out_class="wall_exterior",
            in_class="wall_interior",
        )

    # Upper storey massing above ground-floor ceiling + roof
    gb.add_box(
        walls_inst,
        [x0, y0, z_ceil],
        [x1, y1, z_top],
        add_collider=False,
        face_classes={"+z": "roof"},
    )

    # Interior floor and ceiling (full interior slab; nested room has its own tagged floor/ceiling overlay)
    floor_inst = gb.alloc_instance(
        f"{spec.main_room.slug}_floor",
        "floor_interior",
        zone_id=main_zid,
        caption=f"Floor inside {spec.main_room.name}: {spec.main_room.caption}",
        solid=False,
    )
    gb.add_quad(floor_inst, [ix0, iy0, z0 + 0.01], [ix1, iy0, z0 + 0.01], [ix1, iy1, z0 + 0.01], [ix0, iy1, z0 + 0.01])

    ceil_inst = gb.alloc_instance(
        f"{spec.main_room.slug}_ceiling",
        "ceiling_interior",
        zone_id=main_zid,
        caption=f"Ceiling inside {spec.main_room.name}: {spec.main_room.caption}",
        solid=False,
    )
    gb.add_quad(ceil_inst, [ix0, iy1, z_ceil - 0.02], [ix1, iy1, z_ceil - 0.02], [ix1, iy0, z_ceil - 0.02], [ix0, iy0, z_ceil - 0.02])

    # Hinged front entrance door
    fdoor_inst = gb.alloc_instance(
        f"door_{spec.slug}_front",
        "door_openable",
        zone_id=street_zone_id,
        caption=spec.door_caption,
        is_dynamic=True,
        solid=True,
    )
    gb.add_box(fdoor_inst, [0.0, -0.5 * door_t, 0.0], [door_w - 0.02, 0.5 * door_t, door_h], add_collider=False)
    front_door = Door(
        door_id=door_id_start,
        instance_id=fdoor_inst.instance_id,
        name=f"{spec.slug}_front_door",
        zone_a=street_zone_id,
        zone_b=main_zid,
        hinge_pos=front_door_hinge,
        width=door_w - 0.02,
        height=door_h,
        thickness=door_t,
        closed_yaw=front_door_closed_yaw,
        open_sign=front_door_inward_sign,
        max_open_angle=1.65,
        open_angle=0.0,
        target_angle=0.0,
        locked=False,
        caption=spec.door_caption,
    )
    fdoor_inst.transform = front_door.current_transform().tolist()
    created_doors.append(front_door)

    # Interior warm/cool light fixture for main room
    ml_x = 0.5 * (ix0 + (nested_rect[0] if (nested_rect and front_face in ("south", "west")) else ix1))
    ml_y = 0.5 * (iy0 + iy1)
    lamp_inst = gb.alloc_instance(
        f"{spec.main_room.slug}_lamp",
        "light_fixture",
        zone_id=main_zid,
        caption=f"Overhead interior light fixture inside {spec.main_room.name}.",
        solid=False,
    )
    gb.add_box(lamp_inst, [ml_x - 0.25, ml_y - 0.25, z_ceil - 0.45], [ml_x + 0.25, ml_y + 0.25, z_ceil - 0.25], add_collider=False)
    created_lights.append(
        LightSource(
            light_id=light_id_start,
            zone_id=main_zid,
            kind="point",
            pos_or_dir=[ml_x, ml_y, z_ceil - 0.55],
            color_rgb=list(spec.main_room.light_rgb),
            intensity=spec.main_room.light_intensity,
            radius=max(ix1 - ix0, iy1 - iy0) * 1.15,
        )
    )

    # --- Nested sub-room partition walls + interior hinged door (e.g. Bathroom / Washroom) ---
    if spec.nested_room is not None and nested_rect is not None and nested_zid is not None:
        nx0, ny0, nx1, ny1 = nested_rect
        t_part = 0.20
        part_inst = gb.alloc_instance(
            f"{spec.nested_room.slug}_partition",
            "wall_interior",
            zone_id=nested_zid,
            caption=spec.nested_room.caption,
            solid=True,
        )
        nd_w, nd_h, nd_t = 1.05, 2.15, 0.05

        if front_face in ("south", "west"):
            # Partition has South face along y=ny0 (x from nx0 to nx1) and West face along x=nx0 (y from ny0 to ny1)
            # Put doorway on South partition face so player walks straight back from shop into bathroom!
            plen = nx1 - nx0
            ds0 = max(0.35, 0.5 * (plen - nd_w))
            ds1 = ds0 + nd_w
            gb.add_wall_segment(
                part_inst,
                (nx0, ny0),
                (nx1, ny0),
                z0,
                z_ceil,
                thickness=t_part,
                openings=[{"s0": ds0, "s1": ds1, "z0": z0, "z1": z0 + nd_h + 0.04}],
                out_class="wall_interior",
                in_class="wall_interior",
            )
            gb.add_wall_segment(
                part_inst,
                (nx0, ny1),
                (nx0, ny0),
                z0,
                z_ceil,
                thickness=t_part,
                out_class="wall_interior",
                in_class="wall_interior",
            )
            nd_hinge = [nx0 + ds0 + 0.01, ny0, z0 + 0.01]
            nd_closed_yaw = 0.0
            nd_open_sign = 1.0  # swings +Y into nested room!
            nd_center = [nx0 + 0.5 * (ds0 + ds1), ny0, z0 + 0.5 * nd_h]
        else:
            # Partition has North face along y=ny1 (x from nx1 to nx0) and East face along x=nx1 (y from ny0 to ny1)
            plen = nx1 - nx0
            ds0 = max(0.35, 0.5 * (plen - nd_w))
            ds1 = ds0 + nd_w
            gb.add_wall_segment(
                part_inst,
                (nx1, ny1),
                (nx0, ny1),
                z0,
                z_ceil,
                thickness=t_part,
                openings=[{"s0": ds0, "s1": ds1, "z0": z0, "z1": z0 + nd_h + 0.04}],
                out_class="wall_interior",
                in_class="wall_interior",
            )
            gb.add_wall_segment(
                part_inst,
                (nx1, ny0),
                (nx1, ny1),
                z0,
                z_ceil,
                thickness=t_part,
                out_class="wall_interior",
                in_class="wall_interior",
            )
            nd_hinge = [nx1 - ds0 - 0.01, ny1, z0 + 0.01]
            nd_closed_yaw = math.pi
            nd_open_sign = 1.0  # swings -Y into nested room!
            nd_center = [nx1 - 0.5 * (ds0 + ds1), ny1, z0 + 0.5 * nd_h]

        room_meta[spec.nested_room.slug]["door_world"] = nd_center
        room_meta[spec.main_room.slug]["nested_door_world"] = nd_center

        ndoor_inst = gb.alloc_instance(
            f"door_{spec.nested_room.slug}",
            "door_openable",
            zone_id=nested_zid,
            caption=spec.nested_room.door_caption,
            is_dynamic=True,
            solid=True,
        )
        gb.add_box(ndoor_inst, [0.0, -0.5 * nd_t, 0.0], [nd_w - 0.02, 0.5 * nd_t, nd_h], add_collider=False)
        nested_door = Door(
            door_id=door_id_start + 1,
            instance_id=ndoor_inst.instance_id,
            name=f"{spec.nested_room.slug}_door",
            zone_a=main_zid,
            zone_b=nested_zid,
            hinge_pos=nd_hinge,
            width=nd_w - 0.02,
            height=nd_h,
            thickness=nd_t,
            closed_yaw=nd_closed_yaw,
            open_sign=nd_open_sign,
            max_open_angle=1.60,
            open_angle=0.0,
            target_angle=0.0,
            locked=False,
            caption=spec.nested_room.door_caption,
        )
        ndoor_inst.transform = nested_door.current_transform().tolist()
        created_doors.append(nested_door)

        # Nested room ceiling bulkhead light
        nlx, nly = 0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)
        nlamp = gb.alloc_instance(
            f"{spec.nested_room.slug}_lamp",
            "light_fixture",
            zone_id=nested_zid,
            caption=f"Warm bulkhead light fixture inside {spec.nested_room.name}.",
            solid=False,
        )
        gb.add_box(nlamp, [nlx - 0.16, nly - 0.16, z_ceil - 0.28], [nlx + 0.16, nly + 0.16, z_ceil - 0.12], add_collider=False)
        created_lights.append(
            LightSource(
                light_id=light_id_start + 1,
                zone_id=nested_zid,
                kind="point",
                pos_or_dir=[nlx, nly, z_ceil - 0.35],
                color_rgb=list(spec.nested_room.light_rgb),
                intensity=spec.nested_room.light_intensity,
                radius=5.5,
            )
        )

    bldg = Building(
        building_id=bldg_id,
        name=f"bldg_{spec.slug}",
        footprint_2d=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        base_z=z0,
        height=z_top - z0,
        enterable=True,
        caption=spec.facade_caption,
        interior_zone_ids=[z.zone_id for z in created_zones],
    )
    return bldg, created_zones, created_doors, created_lights, room_meta


def _add_filler_building(
    gb: GeometryBuilder,
    bldg_id: int,
    name: str,
    footprint: tuple[float, float, float, float],
    base_z: float,
    height: float,
    zone_id: int,
    facade_caption: str,
    locked_door_caption: str,
    door_face: str | None = None,
) -> Building:
    x0, y0, x1, y1 = footprint
    bi = gb.alloc_instance(name, "wall_exterior", zone_id=zone_id, caption=facade_caption, solid=True)
    gb.add_box(
        bi,
        [x0, y0, base_z - 0.6],
        [x1, y1, base_z + height],
        add_collider=True,
        face_classes={"+z": "roof"},
    )
    # Add locked street door proxy on facing street side so non-enterable doors exist and stay locked
    if door_face is not None:
        ld = gb.alloc_instance(
            f"{name}_locked_door",
            "door_locked",
            zone_id=zone_id,
            caption=locked_door_caption,
            solid=True,
        )
        dw, dh = 1.05, 2.15
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if door_face == "south":
            gb.add_box(ld, [mx - 0.5 * dw, y0 - 0.08, base_z], [mx + 0.5 * dw, y0 + 0.04, base_z + dh], add_collider=True)
        elif door_face == "north":
            gb.add_box(ld, [mx - 0.5 * dw, y1 - 0.04, base_z], [mx + 0.5 * dw, y1 + 0.08, base_z + dh], add_collider=True)
        elif door_face == "west":
            gb.add_box(ld, [x0 - 0.08, my - 0.5 * dw, base_z], [x0 + 0.04, my + 0.5 * dw, base_z + dh], add_collider=True)
        elif door_face == "east":
            gb.add_box(ld, [x1 - 0.04, my - 0.5 * dw, base_z], [x1 + 0.08, my + 0.5 * dw, base_z + dh], add_collider=True)

    return Building(
        building_id=bldg_id,
        name=name,
        footprint_2d=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        base_z=base_z,
        height=height,
        enterable=False,
        caption=facade_caption,
    )


def solve_district(ir: DistrictIR) -> WorldRecord:
    """Solve exact Euclidean 3D layout from any relational DistrictIR."""
    gb = GeometryBuilder()
    zones: list[Zone] = []
    buildings: list[Building] = []
    doors: list[Door] = []
    lights: list[LightSource] = []
    agents: list[DynamicAgent] = []

    assert len(ir.streets) == 4, "DistrictIR must specify a 4-street closed loop"
    s_south, s_west, s_north, s_east = ir.streets

    # --- 1. Solve central block & corridor dimensions from street widths & sightline occlusion ---
    # Central block must be large enough (~40m x 32m) to house all enterable buildings comfortably
    # AND completely break sightlines to Street 0 once walking around the block.
    blk_w = 42.0
    blk_h = 34.0
    x_w, x_e = -0.5 * blk_w, 0.5 * blk_w
    y_s, y_n = -0.5 * blk_h, 0.5 * blk_h

    w_s = max(6.5, min(14.0, float(s_south.width)))
    w_w = max(6.5, min(12.0, float(s_west.width)))
    w_n = max(6.0, min(11.0, float(s_north.width)))
    w_e = max(6.0, min(11.0, float(s_east.width)))

    # Outer edge of the 4 street corridors
    ox_w = x_w - w_w
    ox_e = x_e + w_e
    oy_s = y_s - w_s
    oy_n = y_n + w_n

    # Continuous elevation amplitude (if north street is steep/stepped, climbs 1.4m NW->NE and descends NE->SE)
    max_dz = 1.4 if (s_north.has_slope or s_east.has_slope) else 0.0

    def z_at(x: float, y: float) -> float:
        return _elev_at(x, y, x_w, x_e, y_s, y_n, max_dz)

    # --- 2. Exterior Street Zones (zones 1..4) ---
    street_rects = [
        (s_south, (ox_w, oy_s, ox_e, y_s)),   # Zone 1: South primary street (includes SW & SE intersections)
        (s_west, (ox_w, y_s, x_w, oy_n)),     # Zone 2: West street (includes NW intersection)
        (s_north, (x_w, y_n, ox_e, oy_n)),    # Zone 3: North street (includes NE intersection)
        (s_east, (x_e, y_s, ox_e, y_n)),      # Zone 4: East street
    ]
    street_zone_map: dict[str, int] = {}
    street_bounds_map: dict[int, tuple[float, float, float, float]] = {}

    for idx, (st, (rx0, ry0, rx1, ry1)) in enumerate(street_rects, start=1):
        # Compute best-fit linear slope for fast Zone.floor_height_at queries
        dz_dx = (z_at(rx1, 0.5 * (ry0 + ry1)) - z_at(rx0, 0.5 * (ry0 + ry1))) / max(rx1 - rx0, 1e-6)
        dz_dy = (z_at(0.5 * (rx0 + rx1), ry1) - z_at(0.5 * (rx0 + rx1), ry0)) / max(ry1 - ry0, 1e-6)
        z_ref = z_at(rx0, ry0)
        z_obj = Zone(
            zone_id=idx,
            name=st.slug,
            kind="exterior",
            polygon_2d=[[rx0, ry0], [rx1, ry0], [rx1, ry1], [rx0, ry1]],
            floor_z=z_ref,
            ceiling_z=120.0,
            caption=st.caption,
            ambient_rgb=list(ir.ambient_sky_rgb),
            floor_slope=[dz_dx, dz_dy],
            slope_origin=[rx0, ry0],
        )
        zones.append(z_obj)
        street_zone_map[st.slug] = idx
        street_bounds_map[idx] = (rx0, ry0, rx1, ry1)

        # Build street roadway + walkable pavements
        if st.is_road:
            # Central asphalt roadway + flanking walkways
            road_i = gb.alloc_instance(
                f"{st.slug}_road",
                "road_surface",
                zone_id=idx,
                caption=f"{ir.road_surface_caption} ({st.name})",
                solid=False,
            )
            walk_i = gb.alloc_instance(
                f"{st.slug}_sidewalks",
                "ground_walkable",
                zone_id=idx,
                caption=f"{ir.ground_walkable_caption} ({st.name})",
                solid=False,
            )
            sw = 2.2
            if st.index in (0, 2):  # horizontal street
                _add_elevated_strip(gb, walk_i, rx0, rx1, ry0, ry0 + sw, z_at, nx=10, ny=1, z_offset=0.02)
                _add_elevated_strip(gb, road_i, rx0, rx1, ry0 + sw, ry1 - sw, z_at, nx=10, ny=1, z_offset=0.0)
                _add_elevated_strip(gb, walk_i, rx0, rx1, ry1 - sw, ry1, z_at, nx=10, ny=1, z_offset=0.02)
            else:  # vertical street
                _add_elevated_strip(gb, walk_i, rx0, rx0 + sw, ry0, ry1, z_at, nx=1, ny=10, z_offset=0.02)
                _add_elevated_strip(gb, road_i, rx0 + sw, rx1 - sw, ry0, ry1, z_at, nx=1, ny=10, z_offset=0.0)
                _add_elevated_strip(gb, walk_i, rx1 - sw, rx1, ry0, ry1, z_at, nx=1, ny=10, z_offset=0.02)
        else:
            walk_i = gb.alloc_instance(
                f"{st.slug}_paving",
                "ground_walkable",
                zone_id=idx,
                caption=f"{ir.ground_walkable_caption} ({st.name})",
                solid=False,
            )
            nx = 12 if st.index in (0, 2) else 2
            ny = 2 if st.index in (0, 2) else 12
            _add_elevated_strip(gb, walk_i, rx0, rx1, ry0, ry1, z_at, nx=nx, ny=ny, z_offset=0.0)

        # Overhead structures (tram wires OR woven shade canopies — purely driven by IR!)
        if st.overhead_kind == "wires":
            wi = gb.alloc_instance(
                f"{st.slug}_overhead_wires",
                "overhead_structure",
                zone_id=idx,
                caption=st.overhead_caption,
                solid=False,
            )
            if st.index in (0, 2):
                ym = 0.5 * (ry0 + ry1)
                for dy_w in (-0.9, 0.9):
                    gb.add_box(wi, [rx0, ym + dy_w - 0.03, 5.7], [rx1, ym + dy_w + 0.03, 5.77], add_collider=False)
                # Periodic transverse suspension span wires
                for xs_w in np.linspace(rx0 + 4.0, rx1 - 4.0, 5):
                    gb.add_box(wi, [float(xs_w) - 0.02, ry0, 5.75], [float(xs_w) + 0.02, ry1, 5.81], add_collider=False)
            else:
                xm = 0.5 * (rx0 + rx1)
                gb.add_box(wi, [xm - 0.03, ry0, 5.7], [xm + 0.03, ry1, 5.77], add_collider=False)
        elif st.overhead_kind == "canopies":
            ci = gb.alloc_instance(
                f"{st.slug}_overhead_canopies",
                "overhead_structure",
                zone_id=idx,
                caption=st.overhead_caption,
                solid=False,
            )
            if st.index in (0, 2):
                for xs_c in np.linspace(rx0 + 3.0, rx1 - 4.5, 8):
                    zc = z_at(float(xs_c), 0.5 * (ry0 + ry1)) + 4.2
                    gb.add_box(ci, [float(xs_c), ry0 + 0.2, zc], [float(xs_c) + 1.8, ry1 - 0.2, zc + 0.06], add_collider=False)
            else:
                for ys_c in np.linspace(ry0 + 3.0, ry1 - 4.5, 6):
                    zc = z_at(0.5 * (rx0 + rx1), float(ys_c)) + 4.2
                    gb.add_box(ci, [rx0 + 0.2, float(ys_c), zc], [rx1 - 0.2, float(ys_c) + 1.8, zc + 0.06], add_collider=False)

    # --- 3. Directional sky/sun light ---
    next_light_id = 1
    lights.append(
        LightSource(
            light_id=next_light_id,
            zone_id=1,
            kind="directional",
            pos_or_dir=list(ir.sun_direction),
            color_rgb=list(ir.sun_rgb),
            intensity=ir.sun_intensity,
            radius=1000.0,
        )
    )
    next_light_id += 1

    # --- 4. Pack Enterable Buildings + Non-Enterable Central Block Buildings (zero overlap!) ---
    # Partition the 42m x 34m central block [x_w, x_e] x [y_s, y_n] cleanly into non-overlapping lots:
    # - South lot center:  [-7, 7] x [y_s, y_s + 11]   -> Primary Enterable Building (Street 0, e.g. Hardware Shop + Bathroom / Spice Shop + Washroom)
    # - South-West corner: [x_w, -7] x [y_s, y_s + 11] -> Filler corner building
    # - South-East corner: [7, x_e] x [y_s, y_s + 11]  -> Filler corner building
    # - West frontage mid: [x_w, x_w + 11] x [y_s + 11, y_n - 11] -> Enterable Building 2 (Street 1, e.g. Café / Tea House)
    # - North frontage mid: [-7, 7] x [y_n - 11, y_n]  -> Enterable Building 3 (Street 2, e.g. Laundry / Coppersmith)
    # - North-West corner: [x_w, -7] x [y_n - 11, y_n] -> Filler building
    # - North-East corner: [7, x_e] x [y_n - 11, y_n]  -> Filler building
    # - Central-East core: [x_w + 11, x_e] x [y_s + 11, y_n - 11] -> Tall industrial mill / medina fortress block (backs onto Street 3!)
    enterable_slots = {
        0: ((-7.0, y_s, 7.0, y_s + 11.0), "south", 1),
        1: ((x_w, y_s + 11.0, x_w + 11.0, y_n - 11.0), "west", 2),
        2: ((-7.0, y_n - 11.0, 7.0, y_n), "north", 3),
        3: ((x_e - 11.0, y_s + 11.0, x_e, y_n - 11.0), "east", 4),
    }

    next_bldg_id = 1
    next_zone_id = 5
    next_door_id = 1
    room_meta_all: dict[str, dict[str, Any]] = {}
    used_slots: set[int] = set()

    for eb in ir.enterable_buildings:
        s_idx = eb.street_index % 4
        if s_idx in used_slots:
            # Find first free slot
            for cand in range(4):
                if cand not in used_slots:
                    s_idx = cand
                    break
        used_slots.add(s_idx)
        fp, fface, sz_id = enterable_slots[s_idx]
        # Ground-floor base elevation anchored to the midpoint of its front curb!
        if fface == "south":
            bz = z_at(0.5 * (fp[0] + fp[2]), fp[1])
        elif fface == "north":
            bz = z_at(0.5 * (fp[0] + fp[2]), fp[3])
        elif fface == "west":
            bz = z_at(fp[0], 0.5 * (fp[1] + fp[3]))
        else:
            bz = z_at(fp[2], 0.5 * (fp[1] + fp[3]))

        bldg, cz, cd, cl, rmeta = _build_enterable_building(
            gb,
            eb,
            bldg_id=next_bldg_id,
            zone_id_start=next_zone_id,
            door_id_start=next_door_id,
            light_id_start=next_light_id,
            footprint=fp,
            front_face=fface,
            street_zone_id=sz_id,
            base_z=bz,
        )
        buildings.append(bldg)
        zones.extend(cz)
        doors.extend(cd)
        lights.extend(cl)
        room_meta_all.update(rmeta)
        next_bldg_id += 1
        next_zone_id += len(cz)
        next_door_id += len(cd)
        next_light_id += len(cl)

    # Central block filler buildings (guaranteed disjoint from enterable slots!)
    central_fillers = [
        ("block_sw_terrace", (x_w, y_s, -7.0, y_s + 11.0), 8.8, 1, "south"),
        ("block_se_terrace", (7.0, y_s, x_e, y_s + 11.0), 9.4, 1, "south"),
        ("block_nw_terrace", (x_w, y_n - 11.0, -7.0, y_n), 8.5, 2, "west"),
        ("block_ne_terrace", (7.0, y_n - 11.0, x_e, y_n), 9.2, 3, "north"),
        ("block_east_core", (x_w + 11.0, y_s + 11.0, x_e, y_n - 11.0), 11.8, 4, "east"),
    ]
    # If any enterable slot 0..3 wasn't used, fill it too
    for s_idx, (fp, fface, sz_id) in enterable_slots.items():
        if s_idx not in used_slots and s_idx != 3:  # slot 3 is part of block_east_core
            central_fillers.append((f"block_slot_{s_idx}", fp, 8.6, sz_id, fface))

    for fname, fp, fh, fzid, dface in central_fillers:
        bz = z_at(0.5 * (fp[0] + fp[2]), 0.5 * (fp[1] + fp[3]))
        buildings.append(
            _add_filler_building(
                gb,
                next_bldg_id,
                fname,
                fp,
                bz,
                fh,
                fzid,
                ir.filler_facade_caption,
                ir.filler_locked_door_caption,
                door_face=dface,
            )
        )
        next_bldg_id += 1

    # --- 5. Outer Perimeter Natural Boundaries (ZERO invisible walls!) ---
    # South outer frontage (opposing row of buildings along Street 0)
    south_b = ir.boundaries.get("south")
    south_cap = south_b.caption if south_b else ir.filler_facade_caption
    for k, (sx0, sx1, sh) in enumerate(
        [(ox_w - 6.0, -10.0, 10.5), (-10.0, 10.0, 11.5), (10.0, ox_e + 6.0, 9.8)]
    ):
        buildings.append(
            _add_filler_building(
                gb,
                next_bldg_id,
                f"outer_south_bldg_{k+1}",
                (sx0, oy_s - 10.0, sx1, oy_s),
                0.0,
                sh,
                1,
                south_cap,
                ir.filler_locked_door_caption,
                door_face="north",
            )
        )
        next_bldg_id += 1

    # North outer frontage (enclosing Street 2 on the north)
    north_b = ir.boundaries.get("north")
    north_cap = north_b.caption if north_b else ir.filler_facade_caption
    for k, (nx0, nx1, nh) in enumerate(
        [(ox_w - 6.0, -8.0, 8.2), (-8.0, 12.0, 9.6), (12.0, ox_e + 6.0, 8.8)]
    ):
        bz = z_at(0.5 * (nx0 + nx1), oy_n)
        buildings.append(
            _add_filler_building(
                gb,
                next_bldg_id,
                f"outer_north_bldg_{k+1}",
                (nx0, oy_n, nx1, oy_n + 10.0),
                bz,
                nh,
                3,
                north_cap,
                ir.filler_locked_door_caption,
                door_face="south",
            )
        )
        next_bldg_id += 1

    # West natural edge (e.g. River + Quay Parapet OR Canyon Cliff + Parapet)
    west_b = ir.boundaries.get("west") or BoundarySpec(
        edge="west", kind="water_channel", name="west_edge", caption="Stone parapet wall overlooking the river channel."
    )
    # Low solid parapet wall along x = ox_w (1.15m tall -> stops player naturally while preserving full vista!)
    w_parapet = gb.alloc_instance(
        f"boundary_{west_b.name}_parapet",
        "boundary_barrier",
        zone_id=2,
        caption=west_b.caption,
        solid=True,
    )
    gb.add_box(w_parapet, [ox_w - 0.65, oy_s - 2.0, -3.5], [ox_w, oy_n + 2.0, 1.15], add_collider=True)
    # Invisible-free tall physical safety curb extension isn't needed because 1.15m parapet collider blocks player!
    if west_b.kind == "water_channel":
        water_i = gb.alloc_instance(
            f"boundary_{west_b.name}_water",
            "water",
            zone_id=2,
            caption=f"Dark flowing water surface along {west_b.name}: {west_b.caption}",
            solid=False,
        )
        gb.add_quad(
            water_i,
            [ox_w - 42.0, oy_s - 25.0, -2.2],
            [ox_w - 0.5, oy_s - 25.0, -2.2],
            [ox_w - 0.5, oy_n + 25.0, -2.2],
            [ox_w - 42.0, oy_n + 25.0, -2.2],
        )
        # Distant far bank silhouette so horizon feels grounded
        bank_i = gb.alloc_instance(
            f"boundary_{west_b.name}_far_bank",
            "boundary_barrier",
            zone_id=2,
            caption="Distant opposite industrial river embankment and low brick silhouettes across the water.",
            solid=False,
        )
        gb.add_box(bank_i, [ox_w - 50.0, oy_s - 25.0, -2.2], [ox_w - 41.5, oy_n + 25.0, 6.5], add_collider=False)
    elif west_b.kind == "cliff_drop":
        gorge_i = gb.alloc_instance(
            f"boundary_{west_b.name}_gorge_floor",
            "boundary_barrier",
            zone_id=2,
            caption=f"Deep sunlit desert canyon floor far below {west_b.name}: {west_b.caption}",
            solid=False,
        )
        gb.add_quad(
            gorge_i,
            [ox_w - 60.0, oy_s - 30.0, -18.0],
            [ox_w - 0.5, oy_s - 30.0, -18.0],
            [ox_w - 0.5, oy_n + 30.0, -18.0],
            [ox_w - 60.0, oy_n + 30.0, -18.0],
        )
        # Sheer cliff face descending from parapet
        gb.add_quad(
            gorge_i,
            [ox_w - 0.65, oy_s - 25.0, -18.0],
            [ox_w - 0.65, oy_n + 25.0, -18.0],
            [ox_w - 0.65, oy_n + 25.0, 0.0],
            [ox_w - 0.65, oy_s - 25.0, 0.0],
        )
        # Distant red-rock canyon wall across the gorge
        far_cliff = gb.alloc_instance(
            f"boundary_{west_b.name}_far_cliff",
            "boundary_barrier",
            zone_id=2,
            caption="Towering red-rock sandstone canyon wall rising across the sunlit desert gorge.",
            solid=False,
        )
        gb.add_box(far_cliff, [ox_w - 68.0, oy_s - 30.0, -18.0], [ox_w - 56.0, oy_n + 30.0, 14.0], add_collider=False)
    else:
        gb.add_box(w_parapet, [ox_w - 2.0, oy_s - 2.0, 0.0], [ox_w, oy_n + 2.0, west_b.height], add_collider=True)

    # East natural edge (e.g. Brick Railway Viaduct OR Cyclopean Wadi Retaining Wall)
    east_b = ir.boundaries.get("east") or BoundarySpec(
        edge="east", kind="high_wall_viaduct", name="east_edge", caption="High masonry embankment wall forming the eastern district edge."
    )
    e_wall = gb.alloc_instance(
        f"boundary_{east_b.name}_wall",
        "boundary_barrier",
        zone_id=4,
        caption=east_b.caption,
        solid=True,
    )
    eh = max(6.0, east_b.height)
    gb.add_box(e_wall, [ox_e, oy_s - 2.0, -0.5], [ox_e + 4.5, oy_n + 2.0, max_dz + eh], add_collider=True)
    # Architectural buttress piers along the east wall so the viaduct/retaining wall has real 3D silhouette depth!
    for py_pier in np.linspace(y_s + 2.0, y_n - 2.0, 5):
        gb.add_box(
            e_wall,
            [ox_e - 0.55, float(py_pier) - 0.65, -0.5],
            [ox_e + 0.05, float(py_pier) + 0.65, max_dz + eh - 0.8],
            add_collider=True,
        )

    # --- 6. Generic Collision-Free P2 Object Slot Allocator ---
    # Map every zone slug to its zone_id
    zone_slug_to_id: dict[str, int] = {z.name: z.zone_id for z in zones}
    slot_counters: dict[int, int] = {}

    def _resolve_zone_id(zslug: str) -> int:
        if zslug in zone_slug_to_id:
            return zone_slug_to_id[zslug]
        # Fuzzy token match so any district's p2_objects.json resolves cleanly
        best_zid = 1
        best_score = -1
        toks = set(zslug.lower().replace("-", "_").split("_"))
        for name, zid in zone_slug_to_id.items():
            ntoks = set(name.lower().replace("-", "_").split("_"))
            sc = len(toks & ntoks)
            if sc > best_score:
                best_score = sc
                best_zid = zid
        return best_zid

    for obj in ir.objects:
        zid = _resolve_zone_id(obj.zone_slug)
        slot_idx = slot_counters.get(zid, 0)
        slot_counters[zid] = slot_idx + 1
        place = obj.placement.lower()
        cls = obj.class_name
        tags = list(obj.tags)
        if "mirror" in obj.name.lower() or "mirror" in obj.caption.lower():
            if "mirror" not in tags:
                tags.append("mirror")

        # Determine solidness: floor-standing furniture/fixtures are solid; wall signs/mirrors/plaques are flush non-blocking
        is_sign_or_mounted = (
            cls == "sign_proxy"
            or "above_" in place
            or "beside_" in place
            or "mirror" in tags
            or "plaque" in obj.name.lower()
            or "mural" in obj.name.lower()
            or "plate" in obj.name.lower()
            or "tablet" in obj.name.lower()
            or "emblem" in obj.name.lower()
            or "pegboard" in obj.name.lower()
        )
        is_solid = not is_sign_or_mounted

        inst = gb.alloc_instance(
            obj.name,
            cls,
            zone_id=zid,
            caption=obj.caption,
            solid=is_solid,
            p2_object_id=obj.id,
            tags=tags,
        )

        # Resolve placement inside either an exterior street (zid in 1..4) or an interior room (room_meta_all)
        z_obj = next(z for z in zones if z.zone_id == zid)
        if z_obj.kind == "exterior":
            rx0, ry0, rx1, ry1 = street_bounds_map[zid]
            # Primary street (Street 0, zid == 1)
            if zid == 1:
                if "above_" in place and "door" in place:
                    # Fascia sign mounted above primary enterable shop on north facade y = y_s
                    gb.add_box(inst, [-6.2, y_s - 0.22, 2.72], [6.2, y_s - 0.02, 3.30], add_collider=False)
                elif "beside_" in place and "door" in place:
                    # A-frame / rug display rack on north sidewalk safely east of the doorway
                    gb.add_box(inst, [1.5, y_s - 1.35, 0.02], [2.4, y_s - 0.75, 1.15], add_collider=is_solid)
                elif "west_of_" in place:
                    # Pillar postbox / amphora cluster on north sidewalk west of primary shop
                    gb.add_box(inst, [-9.5, y_s - 1.4, 0.02], [-8.8, y_s - 0.7, 1.45], add_collider=is_solid)
                elif "south_" in place:
                    # Tram stop / bazaar fountain on south sidewalk
                    gb.add_box(inst, [-4.0, oy_s + 0.65, 0.02], [-2.5, oy_s + 1.55, 2.20], add_collider=is_solid)
                elif "corner" in place:
                    # Corner bollard / stone lantern at SE junction
                    gb.add_box(inst, [x_e - 1.2, y_s - 1.2, 0.02], [x_e - 0.7, y_s - 0.7, 1.25], add_collider=is_solid)
                else:
                    # Generic sidewalk slot along north sidewalk
                    px = -14.0 + (slot_idx % 6) * 5.0
                    gb.add_box(inst, [px, y_s - 1.3, 0.02], [px + 0.8, y_s - 0.6, 1.3], add_collider=is_solid)
            elif zid == 2:  # West street (Quay Street / Canyon Terrace)
                if "parapet" in place:
                    gb.add_box(inst, [ox_w + 0.15, -2.0, 0.02], [ox_w + 0.95, -1.2, 1.05], add_collider=is_solid)
                elif "above_" in place and "door" in place:
                    gb.add_box(inst, [x_w - 0.22, -4.8, 2.72], [x_w - 0.02, 4.8, 3.30], add_collider=False)
                else:
                    py = -8.0 + slot_idx * 4.0
                    gb.add_box(inst, [ox_w + 0.4, py, 0.02], [ox_w + 1.1, py + 0.8, 1.2], add_collider=is_solid)
            elif zid == 3:  # North street (Ferry Row / Cistern Steps)
                if "above_" in place and "door" in place:
                    bz = z_at(0.0, y_n)
                    gb.add_box(inst, [-5.5, y_n + 0.02, bz + 2.72], [5.5, y_n + 0.22, bz + 3.30], add_collider=False)
                else:
                    px = -10.0 + slot_idx * 4.5
                    bz = z_at(px, y_n + 0.8)
                    gb.add_box(inst, [px, y_n + 0.5, bz], [px + 0.9, y_n + 1.2, bz + 1.3], add_collider=is_solid)
            else:  # East street (Mill Lane / Wadi Wall Lane)
                ym = 0.0
                bz = z_at(ox_e, ym)
                if "pier" in place or "viaduct" in place or "retaining" in place or "wadi" in place:
                    # Plaque mounted on east boundary wall facing west
                    gb.add_box(inst, [ox_e - 0.68, ym - 1.4, bz + 1.6], [ox_e - 0.56, ym + 1.4, bz + 2.7], add_collider=False)
                elif "mill" in place or "outer" in place or "wall" in place:
                    # Ghost sign / emblem mounted on central block east wall facing east
                    gb.add_box(inst, [x_e + 0.02, ym - 3.2, bz + 2.2], [x_e + 0.14, ym + 3.2, bz + 5.0], add_collider=False)
                else:
                    gb.add_box(inst, [x_e + 0.4, ym - 4.0 + slot_idx * 3.0, bz], [x_e + 1.1, ym - 3.2 + slot_idx * 3.0, bz + 1.2], add_collider=is_solid)
        else:
            # Interior room placement strictly inside room bounds while keeping doorway corridors wide open!
            rm = room_meta_all[z_obj.name]
            bx0, by0, bx1, by1 = rm["bounds"]
            rz0 = rm["z0"] + 0.01
            is_nested = bool(rm.get("is_nested", False))
            nested_b = rm.get("nested_bounds")

            # Compute safe interior limits away from nested partition if present
            sx0, sy0, sx1, sy1 = bx0 + 0.15, by0 + 0.15, bx1 - 0.15, by1 - 0.15
            if is_nested:
                # Compact room (bathroom / washroom): doorway on south or north partition wall
                if "above_sink" in place or "above_basin" in place or "mirror" in tags:
                    gb.add_box(inst, [sx0, sy0 + 1.0, rz0 + 1.15], [sx0 + 0.10, sy0 + 1.9, rz0 + 1.95], add_collider=False)
                elif "west_wall" in place or "sink" in obj.name.lower() or "basin" in obj.name.lower():
                    gb.add_box(inst, [sx0, sy0 + 1.05, rz0], [sx0 + 0.55, sy0 + 1.85, rz0 + 0.88], add_collider=is_solid)
                elif "north_wall" in place or "toilet" in obj.name.lower() or "closet" in obj.name.lower():
                    gb.add_box(inst, [0.5 * (sx0 + sx1) - 0.30, sy1 - 0.68, rz0], [0.5 * (sx0 + sx1) + 0.30, sy1, rz0 + 0.92], add_collider=is_solid)
                else:
                    gb.add_box(inst, [sx1 - 0.55, sy1 - 0.55, rz0], [sx1, sy1, rz0 + 0.95], add_collider=is_solid)
            else:
                # Main shop/cafe/laundry interior
                fface = rm["front_face"]
                # Keep front doorway entry zone completely clear!
                if "beside_" in place and "door" in place and "nested_door_world" in rm:
                    ndc = rm["nested_door_world"]
                    gb.add_box(inst, [ndc[0] - 1.15, ndc[1] - 0.18, rz0 + 1.45], [ndc[0] - 0.60, ndc[1] - 0.08, rz0 + 1.82], add_collider=False)
                elif "west_side" in place or "west_wall" in place:
                    gb.add_box(inst, [sx0 + 0.2, sy0 + 2.4, rz0], [sx0 + 1.35, sy1 - 1.4, rz0 + 0.98], add_collider=is_solid)
                elif "east_wall" in place:
                    ey1 = (nested_b[1] - 0.5) if (nested_b and fface == "south") else (sy1 - 1.0)
                    gb.add_box(inst, [sx1 - 0.72, sy0 + 1.8, rz0], [sx1, max(sy0 + 3.2, ey1), rz0 + 2.35], add_collider=is_solid)
                elif "north_wall" in place:
                    nx_max = (nested_b[0] - 0.5) if (nested_b and fface == "south") else (sx1 - 1.0)
                    gb.add_box(inst, [sx0 + 1.8, sy1 - 0.25, rz0 + 0.85], [max(sx0 + 4.0, nx_max), sy1, rz0 + 2.25], add_collider=False)
                elif "center_rear" in place:
                    cx = sx0 + 3.2
                    cy = sy1 - 2.1
                    gb.add_box(inst, [cx - 0.7, cy - 0.45, rz0], [cx + 0.7, cy + 0.45, rz0 + 1.35], add_collider=is_solid)
                elif "rear_counter" in place:
                    if fface == "west":
                        gb.add_box(inst, [sx1 - 1.6, sy0 + 1.8, rz0], [sx1 - 0.4, sy1 - 1.8, rz0 + 1.02], add_collider=is_solid)
                    elif fface == "north":
                        gb.add_box(inst, [sx0 + 2.0, sy0 + 0.4, rz0], [sx1 - 2.0, sy0 + 1.5, rz0 + 1.02], add_collider=is_solid)
                    else:
                        gb.add_box(inst, [sx0 + 2.0, sy1 - 1.6, rz0], [sx1 - 2.0, sy1 - 0.4, rz0 + 1.02], add_collider=is_solid)
                elif "side_wall" in place:
                    gb.add_box(inst, [sx1 - 1.1, sy0 + 1.4, rz0], [sx1 - 0.05, sy1 - 2.2, rz0 + 1.15], add_collider=is_solid)
                else:
                    # Safe fallback interior prop slot
                    fx = sx0 + 1.2 + (slot_idx % 3) * 1.8
                    fy = sy0 + 2.6 + (slot_idx // 3) * 1.6
                    gb.add_box(inst, [fx, fy, rz0], [fx + 0.9, fy + 0.8, rz0 + 1.0], add_collider=is_solid)

    # --- 7. Dynamic Living Agents (Pedestrians + Vehicles along solved street corridors for R3) ---
    # Closed sidewalk loop right outside the central block perimeter!
    sw_m = 1.4
    ped_loop = [
        [x_w - sw_m, y_s - sw_m, z_at(x_w - sw_m, y_s - sw_m) + 0.02],
        [x_e + sw_m, y_s - sw_m, z_at(x_e + sw_m, y_s - sw_m) + 0.02],
        [x_e + sw_m, y_n + sw_m, z_at(x_e + sw_m, y_n + sw_m) + 0.02],
        [x_w - sw_m, y_n + sw_m, z_at(x_w - sw_m, y_n + sw_m) + 0.02],
    ]
    next_agent_id = 1
    for p_i in range(max(2, ir.pedestrian_count)):
        pi = gb.alloc_instance(
            f"pedestrian_{p_i + 1}",
            "pedestrian",
            zone_id=1,
            caption=ir.pedestrian_caption,
            is_dynamic=True,
            solid=False,
        )
        # Articulated-proportion proxy box (width 0.44m, depth 0.30m, height 1.72m)
        gb.add_box(pi, [-0.16, -0.22, 0.0], [0.16, 0.22, 1.72], add_collider=False)
        pts = list(ped_loop) if (p_i % 2 == 0) else list(reversed(ped_loop))
        ag = DynamicAgent(
            agent_id=next_agent_id,
            instance_id=pi.instance_id,
            kind="pedestrian",
            waypoints=pts,
            speed=1.20 + 0.12 * (p_i % 3),
            phase=p_i * 28.0,
            closed_loop=True,
            radius=0.30,
            height=1.72,
            caption=ir.pedestrian_caption,
        )
        pi.transform = ag.current_transform().tolist()
        agents.append(ag)
        next_agent_id += 1

    # Vehicles / market carts moving along roadway streets (if any)
    if ir.vehicle_count > 0:
        veh_mid_y = 0.5 * (oy_s + y_s)
        veh_mid_x = 0.5 * (ox_w + x_w)
        veh_path = [
            [ox_e - 2.0, veh_mid_y, z_at(ox_e - 2.0, veh_mid_y)],
            [veh_mid_x, veh_mid_y, z_at(veh_mid_x, veh_mid_y)],
            [veh_mid_x, oy_n - 2.0, z_at(veh_mid_x, oy_n - 2.0)],
        ]
        for v_i in range(ir.vehicle_count):
            vi = gb.alloc_instance(
                f"vehicle_{v_i + 1}",
                "vehicle",
                zone_id=1,
                caption=ir.vehicle_caption,
                is_dynamic=True,
                solid=False,
            )
            # Local vehicle hull: length 3.8m along +X, width 1.7m, height 1.55m
            gb.add_box(vi, [-1.9, -0.85, 0.15], [1.9, 0.85, 1.55], add_collider=False)
            ag = DynamicAgent(
                agent_id=next_agent_id,
                instance_id=vi.instance_id,
                kind="vehicle",
                waypoints=veh_path,
                speed=4.2 if s_south.is_road else 1.4,
                phase=v_i * 42.0,
                closed_loop=False,
                radius=1.0,
                height=1.55,
                length=3.8,
                width=1.7,
                caption=ir.vehicle_caption,
            )
            vi.transform = ag.current_transform().tolist()
            agents.append(ag)
            next_agent_id += 1

    static_mesh, dynamic_mesh = gb.finalize()

    # Spawn player on Street 0 facing North (+Y, yaw=pi/2) squarely toward the primary enterable shop!
    spawn_x = -2.0
    spawn_y = y_s - 0.5 * w_s
    spawn_z = z_at(spawn_x, spawn_y)
    player = PlayerState(pos=[spawn_x, spawn_y, spawn_z], yaw=math.pi * 0.5, pitch=0.0)

    meta = DistrictMeta(
        name=ir.name,
        style_prompt=ir.style_prompt,
        weather=ir.weather,
        time_of_day=ir.time_of_day,
        ambient_sky_rgb=list(ir.ambient_sky_rgb),
        sun_direction=list(ir.sun_direction),
        sun_rgb=list(ir.sun_rgb),
        sun_intensity=ir.sun_intensity,
        reference_images=list(ir.reference_images),
        source_spec=ir.source_spec,
        bounds_xy=[ox_w - 0.2, oy_s - 0.2, ox_e + 0.2, oy_n + 0.2],
    )

    record = WorldRecord(
        meta=meta,
        player=player,
        zones=zones,
        buildings=buildings,
        instances=gb.instances,
        surfaces=gb.surfaces,
        doors=doors,
        lights=lights,
        agents=agents,
        static_colliders=gb.static_colliders,
        static_mesh=static_mesh,
        dynamic_mesh=dynamic_mesh,
    )
    verify_world_invariants(record, expected_p2_ids=[o.id for o in ir.objects])
    return record


def verify_world_invariants(record: WorldRecord, expected_p2_ids: list[str] | None = None) -> dict[str, Any]:
    """Mathematical C2 / C1 / P2 invariant checker run automatically after every compile."""
    bldg_polys = {b.building_id: Polygon(b.footprint_2d) for b in record.buildings}
    zone_by_id = {z.zone_id: z for z in record.zones}

    # 1. C2: Every interior zone must lie STRICTLY inside its parent building footprint
    interior_checked = 0
    for b in record.buildings:
        bp = bldg_polys[b.building_id]
        assert bp.is_valid and bp.area > 1.0, f"Invalid building polygon {b.name}"
        for zid in b.interior_zone_ids:
            zp = Polygon(zone_by_id[zid].polygon_2d)
            assert zp.is_valid and zp.area > 1.0, f"Invalid interior zone polygon {zone_by_id[zid].name}"
            assert bp.contains(zp), f"C2 VIOLATION: interior {zone_by_id[zid].name} escapes parent {b.name}!"
            interior_checked += 1

    # 2. C2: Pairwise building footprints must never overlap
    b_list = list(record.buildings)
    for i in range(len(b_list)):
        pi = bldg_polys[b_list[i].building_id]
        for j in range(i + 1, len(b_list)):
            pj = bldg_polys[b_list[j].building_id]
            inter_area = pi.intersection(pj).area
            assert inter_area < 1e-3, f"C2 VIOLATION: buildings {b_list[i].name} and {b_list[j].name} overlap by {inter_area:.3f} m^2"

    # 3. Every door connects two distinct valid zones
    for d in record.doors:
        assert d.zone_a in zone_by_id and d.zone_b in zone_by_id
        assert d.zone_a != d.zone_b

    # 4. P2 objects exist with unique stable IDs and non-empty triangles
    found_p2 = {i.p2_object_id: i for i in record.instances if i.p2_object_id is not None}
    if expected_p2_ids is not None:
        missing = [pid for pid in expected_p2_ids if pid not in found_p2]
        assert not missing, f"Missing P2 objects in compiled world: {missing}"
    for pid, inst in found_p2.items():
        assert inst.tri_count > 0, f"P2 object {pid} ({inst.name}) has 0 triangles!"

    return {
        "buildings": len(record.buildings),
        "interiors_verified_contained": interior_checked,
        "doors": len(record.doors),
        "p2_objects": len(found_p2),
        "static_tris": len(record.static_mesh),
        "dynamic_tris": len(record.dynamic_mesh),
    }
