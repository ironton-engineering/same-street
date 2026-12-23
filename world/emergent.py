"""Neural-World-First Emergent Runtime (`EmergentWorld`) aligned with Claude's rate-split contract.

Agreed World <-> Neural Interface:
- World -> Neural per tick (`tick_state` / `query_view`):
    `{c2w, K, prompt, state, ...}` where `state` is a dict of affordance toggles e.g. `{"door:1": "open"}`.
- Neural -> World per new keyframe (`on_keyframe`):
    `on_keyframe({id, rgb, depth, conf, normal, dynamic_mask, c2w, K, state})`
    Builds collision strictly where `conf > 0.5` (with mirror/glass firewall), stores state-tagged
    keyframes in `memory`, and discovers emergent door/hatch/manhole affordances with hinge lines + AABBs.
- Memory probes & state edits:
    `world.memory.depth_at(c2w, K, h, w, current_state=world.state)`
    `world.memory.invalidate(aabb, state_key)` (keeps BOTH open & closed keyframes losslessly for P3!).
"""

from __future__ import annotations

import inspect
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .affordances import Affordance, AffordanceRegistry, GroundingDinoDetector, lift_detection_to_affordance
from .context_router import ContextRouter
from .depth_collider import InteractiveEdit, SparseOccupancyField
from .emergent_projector import EmergentMemoryProjector
from .physics import camera_pose_opencv, default_intrinsics


@dataclass
class EmergentInput:
    forward: float = 0.0
    right: float = 0.0
    vertical: float = 0.0    # +1 climb up, -1 climb down (ladders, manholes, sewers)
    yaw_delta: float = 0.0
    pitch_delta: float = 0.0
    interact: bool = False
    sprint: bool = False
    action_intent: str = ""  # Optional open-ended intent, e.g. "open manhole and climb into sewer"

    @classmethod
    def from_any(cls, inp: Any) -> "EmergentInput":
        if inp is None:
            return cls()
        if isinstance(inp, cls):
            return inp
        if isinstance(inp, dict):
            return cls(
                forward=float(inp.get("forward", 0.0)),
                right=float(inp.get("right", 0.0)),
                vertical=float(inp.get("vertical", 0.0)),
                yaw_delta=float(inp.get("yaw_delta", 0.0)),
                pitch_delta=float(inp.get("pitch_delta", 0.0)),
                interact=bool(inp.get("interact", False)),
                sprint=bool(inp.get("sprint", False)),
                action_intent=str(inp.get("action_intent", "")),
            )
        raise TypeError(f"Unsupported input: {type(inp)}")


@dataclass
class EmergentPlayer:
    pos: list[float]  # [x, y, z] feet in metres
    yaw: float = math.pi * 0.5
    pitch: float = 0.0
    eye_height: float = 1.65
    radius: float = 0.30
    height: float = 1.75
    sim_time: float = 0.0
    room_id: int | None = None


def check_depth_quality_gate(
    resid_pct: float | None,
    scale: float | None = None,
    max_resid_pct: float = 8.0,
    min_scale: float = 0.65,
    max_scale: float = 1.55,
) -> tuple[bool, str]:
    """Depth-alignment quality gate (Claude exp03/exp04 finding: good paints 0.7-2.4%, copy failures ~30%)."""
    if resid_pct is not None and not (0 <= float(resid_pct) <= max_resid_pct):
        return False, f"depth residual {float(resid_pct):.2f}% outside [0, {max_resid_pct:.1f}]%"
    if scale is not None and not (min_scale <= float(scale) <= max_scale):
        return False, f"depth scale {float(scale):.3f} outside [{min_scale}, {max_scale}]"
    return True, "ok"


class EmergentWorld:
    """Neural-World-First engine runtime: 6-DoF odometry, emergent depth collision, affordances, state-tagged memory.

    Supports dependency injection of a single shared memory store (`memory=neural.memory.Memory()`),
    defaulting to `EmergentMemoryProjector` when `memory=None`.
    """

    WALK_SPEED = 1.65
    SPRINT_SPEED = 3.2
    CLIMB_SPEED = 1.4
    MAX_PITCH = math.radians(82.0)

    def __init__(
        self,
        router: ContextRouter,
        occupancy: SparseOccupancyField,
        memory: Any | None = None,
        affordances: AffordanceRegistry | None = None,
        player: EmergentPlayer | None = None,
        device: str = "cuda",
    ) -> None:
        self.film = None
        self._door_worker = None
        self._door_error = None
        self._door_job = self._door_next = self._door_evidence = None
        self.router = router
        self.occupancy = occupancy          # outdoors
        self.rooms: dict[int, SparseOccupancyField] = {}    # one per room, so goods seen through a shop window don't stand in the shop
        self.memory = memory if memory is not None else EmergentMemoryProjector(device=device, max_retrieve=6)
        self.affordances = affordances or AffordanceRegistry(detector=None)
        self.device = device
        self.player = player or EmergentPlayer(pos=[0.0, -20.0, 0.0], yaw=math.pi * 0.5, pitch=0.0)
        self._last_intent: str = ""
        self._prev_c2w: np.ndarray | None = None
        self._painted: dict[int | None, np.ndarray] = {}    # where the painted pictures were taken from: {room, None outdoors: n x 2}
        self._painted_frames = 0                            # how many of the memory's pictures those are; later ones were painted during play
        self._body: set[tuple[int, int]] = set()            # ground the player's body has been on, in voxels
        self._body_at, self._body_codes = None, None
        self._doors_given = False                           # the painter said where the doors are, so none are looked for in play
        self._tag_legacy_frames(self.memory)

    def _tag_legacy_frames(self, store):
        # Legacy street photos have no room identity. Never let them act as
        # wildcard images in a basement or a closed room.
        for frame in getattr(store, "frames", ()):
            if getattr(frame, "zone", None) is None and hasattr(frame, "c2w"):
                c = self._array(frame.c2w)
                feet = c[:3, 3].tolist()
                feet[2] -= self.player.eye_height
                frame.zone = self.router.route(pos_xyz=feet, room_id=None)["zone_id"]

    @classmethod
    def from_spec(
        cls,
        spec_dir: str | Path,
        device: str = "cuda",
        memory: Any | None = None,
        affordance_detector: Any | None = None,
    ) -> "EmergentWorld":
        router = ContextRouter.from_spec(spec_dir)
        occupancy = SparseOccupancyField(voxel_size=0.14, occ_threshold=1.2)
        mem = memory if memory is not None else EmergentMemoryProjector(device=device, max_retrieve=6)
        affordances = AffordanceRegistry(detector=affordance_detector)
        start_anchor = router.anchors[0].center_xyz if router.anchors else [0.0, -20.0, 0.0]
        player = EmergentPlayer(pos=list(start_anchor), yaw=math.pi * 0.5, pitch=0.0)
        return cls(
            router=router,
            occupancy=occupancy,
            memory=mem,
            affordances=affordances,
            player=player,
            device=device,
        )

    def field(self, zone_id: int | None = -1) -> SparseOccupancyField:
        """Walls and floors of one place. Rooms have their own, everything outdoors shares one; doors belong to all. Default: where the player is."""
        zone_id = self.player.room_id if zone_id == -1 else zone_id
        if zone_id is None or not any(a.zone_id == zone_id and a.kind == "interior" for a in self.router.anchors):
            return self.occupancy
        if zone_id not in self.rooms:
            f = self.occupancy
            self.rooms[zone_id] = SparseOccupancyField(f.voxel_size, f.occ_threshold, f.max_log_odds, f.min_log_odds)
        self.rooms[zone_id].edits = self.occupancy.edits
        return self.rooms[zone_id]

    def own_zone_ids(self) -> list[int]:
        """The place the player is in, without what shows through its doors: one room, or everything outdoors."""
        if self.player.room_id is not None:
            return [self.player.room_id]
        zone = self.tick_state()
        return [zone["zone_id"]] if zone["zone_kind"] == "subterranean" else sorted(a.zone_id for a in self.router.anchors if a.kind in ("street", "elevated", "emergent"))

    def doorways(self, far: float = 14.0) -> list[dict[str, Any]]:
        """The doors of the place the player is in: where the leaf is, which way it opens, and what lies behind it."""
        here, out = self.player.room_id, []
        for a in self.affordances.items.values():
            if a.kind != "door" or a.target_room is None or a.leaf is None or here not in (a.source_room, a.target_room):
                continue
            if math.dist(a.center[:2], self.player.pos[:2]) > far:
                continue
            inside = here == a.target_room
            beyond = a.source_room if inside else a.target_room
            n = np.asarray(a.normal[:2], dtype=float)
            out.append(dict(key=a.state_key, leaf=a.leaf, inner=a.inner, into=(-n / max(np.hypot(*n), 1e-6)).tolist(), open=a.state == "open", inside=inside,
                            zones=[beyond] if beyond is not None else [z.zone_id for z in self.router.anchors if z.kind == "street"], sky=beyond is None, glass="glass" in (a.label or "")))
        return out

    def add_doors(self, found: list[dict[str, Any]]) -> None:
        """Doors the block painter found (doors.json of neural/block.py), all shut: center, normal pointing out of the room, half_width, height,
        source_zone (a street or the room the door is in) and target_zone, the room behind it."""
        rooms = {a.zone_id for a in self.router.anchors if a.kind == "interior"}
        self._doors_given = self._doors_given or bool(found)
        for d in found:
            n, mid, tall, hw = np.asarray(d["normal"][:2], dtype=float), np.asarray(d["center"], dtype=float), float(d["height"]), float(d["half_width"])
            n /= np.hypot(*n)
            low, side = mid[2] - tall / 2, np.array([n[1], -n[0]]) * hw         # the hinge is on one side, seen from outside
            leaf = np.array([[*(mid[:2] - side), low], [*(mid[:2] + side), low], [*(mid[:2] + side), low + tall], [*(mid[:2] - side), low + tall]])
            half = [max(0.54, hw + 0.05), 0.36, max(0.95, tall / 2 + 0.1)]
            pad = np.array([max(half[:2])] * 2 + [half[2]])
            key = f"door:{self.affordances._next_id}"
            self.affordances._next_id += 1
            self.affordances.items[key] = a = Affordance(
                key, "door", d.get("label", "door"), 1.0, (mid - pad).tolist(), (mid + pad).tolist(), leaf[0].tolist(), leaf[3].tolist(), [*n.tolist(), 0.0],
                mid.tolist(), math.atan2(-n[0], n[1]), half, caption=d.get("label", "door"), locked=False,
                source_room=d["source_zone"] if d["source_zone"] in rooms else None, target_room=int(d["target_zone"]), leaf=leaf.tolist(), inner=d.get("inner"))
            self.occupancy.add_or_toggle_edit("door", key, a.center, a.half_extents, a.yaw, open_state=False, caption=a.caption)

    def _is_neural_memory(self) -> bool:
        """True when an injected `neural.memory.Memory` (with `.render(...)` / `.add(...)`) is attached."""
        return hasattr(self.memory, "render") and hasattr(self.memory, "frames")

    def memory_frame_count(self) -> int:
        """Total stored keyframes regardless of which memory backend is attached."""
        if self._is_neural_memory():
            return len(self.memory.frames)
        return len(self.memory)

    def visible_zone_ids(
        self,
        zone_id: int | None = None,
        zone_kind: str | None = None,
        pos_xyz: list[float] | None = None,
    ) -> list[int]:
        """Return zone IDs optically reachable from `(zone_id, zone_kind, pos_xyz)` to eliminate cross-zone leaks.

        - Subterranean zones (sewers/cellars) NEVER see outdoor street/elevated or interior zones.
        - Outdoor streets see outdoor zones plus any nearby interior whose entrance door is open.
        - Interiors see themselves plus adjacent zones connected via an open doorway (or street for non-nested shopfronts).
        """
        p = pos_xyz if pos_xyz is not None else list(self.player.pos)
        if zone_id is None or zone_kind is None:
            ctx = self.router.route(room_id=self.player.room_id, pos_xyz=p, yaw=self.player.yaw, action_intent=self._last_intent)
            zone_id = int(ctx["zone_id"])
            zone_kind = str(ctx["zone_kind"])

        zid = int(zone_id)
        zkind = str(zone_kind)
        if zkind == "subterranean":
            return sorted({
                zid,
                *(
                    a.zone_id
                    for a in self.router.anchors
                    if a.kind == "subterranean" and math.dist(a.center_xyz, p) <= 18.0
                ),
            })

        open_doors = [
            aff for aff in self.affordances.items.values()
            if aff.kind == "door" and aff.state == "open" and math.dist(aff.center, p) <= 12.0
        ]

        outdoors = zkind in ("street", "elevated", "emergent")
        vis = {zid}
        if outdoors:
            vis.update(a.zone_id for a in self.router.anchors if a.kind in ("street", "elevated", "emergent"))
        for door in open_doors:
            if door.locked or door.target_room is None:
                continue
            if (outdoors and door.source_room is None) or door.source_room == zid:
                vis.add(door.target_room)
            elif door.target_room == zid:
                if door.source_room is not None:
                    vis.add(door.source_room)
                else:
                    vis.update(a.zone_id for a in self.router.anchors if a.kind == "street")
        return sorted(vis)

    def _call_neural_render(
        self,
        c2w: np.ndarray,
        K: np.ndarray,
        h: int,
        w: int,
        state: dict[str, str],
        zone_id: int,
        zone_kind: str,
        visible_zones: list[int],
    ) -> dict[str, Any]:
        """Invoke `neural.memory.Memory.render` forwarding `allow_sky` and any supported zone filter kwargs."""
        sig_params = inspect.signature(self.memory.render).parameters
        kw: dict[str, Any] = {}
        if "allow_sky" in sig_params:
            kw["allow_sky"] = zone_kind in ("street", "elevated", "emergent")
        if "visible_zones" in sig_params:
            kw["visible_zones"] = visible_zones
        elif "zones" in sig_params:
            kw["zones"] = visible_zones
        elif "zone_id" in sig_params:
            kw["zone_id"] = zone_id
        return self.memory.render(c2w, K, h, w, state, **kw)

    def _call_neural_add(
        self,
        rgb_t: torch.Tensor,
        depth_t: torch.Tensor,
        c2w_np: np.ndarray,
        K_np: np.ndarray,
        own_t: torch.Tensor,
        prompt: str,
        state: dict[str, str],
        zone_id: int,
    ) -> int:
        """Invoke `neural.memory.Memory.add` forwarding `zone_id`/`zone` if supported."""
        sig_params = inspect.signature(self.memory.add).parameters
        kw: dict[str, Any] = {"own": own_t, "prompt": prompt, "state": state}
        if "zone_id" in sig_params:
            kw["zone_id"] = zone_id
        elif "zone" in sig_params:
            kw["zone"] = zone_id
        return int(self.memory.add(rgb_t, depth_t, c2w_np, K_np, **kw))

    def _render_memory(
        self,
        c2w: np.ndarray,
        K: np.ndarray,
        h: int,
        w: int,
        zone_id: int,
        state: dict[str, str],
        zone_kind: str = "street",
        visible_zones: list[int] | None = None,
    ) -> dict[str, Any]:
        """Unified memory projection supporting both `neural.memory.Memory` and `EmergentMemoryProjector`."""
        if self._is_neural_memory():
            vz = visible_zones if visible_zones is not None else self.visible_zone_ids(zone_id=zone_id, zone_kind=zone_kind)
            r = self._call_neural_render(c2w, K, h, w, state, zone_id=zone_id, zone_kind=zone_kind, visible_zones=vz)
            known = r["known"]
            sharp = r["sharp"]
            depth = r["depth"]
            warped_depth = torch.where(torch.isnan(depth), torch.full_like(depth, float("inf")), depth)
            cover = torch.where(known, sharp.clamp(0.0, 1.0), torch.zeros_like(sharp))
            return {
                "warped_rgb": r["rgb"],
                "warped_depth": warped_depth,
                "raw_depth": depth,
                "known": known,
                "sharp": sharp,
                "coverage_mask": cover,
                "rigidity": 0.15 + 0.70 * cover,
                "src_kf_id": r["src"],
            }
        proj = self.memory.project(c2w, K, h=h, w=w, zone_id=zone_id, current_state=state)
        proj["known"] = proj["coverage_mask"] > 0.05
        proj["sharp"] = proj["coverage_mask"]
        return proj

    def depth_at(self, c2w: np.ndarray, K: np.ndarray, h: int, w: int) -> torch.Tensor:
        """Probe memory depth (f32 HxW) in any direction regardless of which memory backend is injected."""
        if self._is_neural_memory():
            tick = self.tick_state(h=h, w=w, c2w=c2w, K=K)
            return self._render_memory(c2w, K, h, w, tick["zone_id"], tick["state"],
                                       tick["zone_kind"], tick["visible_zones"])["warped_depth"]
        if hasattr(self.memory, "depth_at"):
            try:
                return self.memory.depth_at(c2w, K, h, w, current_state=self.state)
            except TypeError:
                return self.memory.depth_at(c2w, K, h, w)
        return self._render_memory(c2w, K, h, w, zone_id=0, state=self.state)["warped_depth"]

    @property
    def state(self) -> dict[str, str]:
        """Current world toggle dictionary, e.g. {'door:1': 'open', 'hatch:2': 'closed'}."""
        st = self.affordances.state_dict()
        # Include any direct occupancy edits not originating from affordance detector
        for ed in self.occupancy.edits:
            if ed.name not in st:
                st[ed.name] = ed.state
        return st

    def camera_pose(self) -> np.ndarray:
        return camera_pose_opencv(self.player.pos, self.player.eye_height, self.player.yaw, self.player.pitch)

    def default_intrinsics(self, h: int = 704, w: int = 1280, fov_y_deg: float = 60.0) -> np.ndarray:
        return default_intrinsics(h, w, fov_y_deg=fov_y_deg)

    def toggle_affordance(self, state_key: str, open_state: bool | None = None) -> Affordance:
        """Toggle a registered door/hatch affordance, update collision carve, and state-invalidate memory."""
        if state_key not in self.affordances.items:
            raise KeyError(f"Unknown affordance state_key: {state_key}")
        aff = self.affordances.items[state_key]
        new_open = (aff.state != "open") if open_state is None else bool(open_state)
        if new_open and aff.locked:
            raise PermissionError(f"Locked portal: {state_key}")
        aff.state = "open" if new_open else "closed"

        # Synchronize collision carve/block volume in SparseOccupancyField
        self.occupancy.add_or_toggle_edit(
            kind=aff.kind,
            name=aff.state_key,
            center=aff.center,
            half_extents=aff.half_extents,
            yaw=aff.yaw,
            open_state=new_open,
            caption=aff.caption,
        )
        # Lossless state-tagged invalidation in memory (positional 2nd arg fits both Memory.invalidate(aabb, key) & EmergentMemoryProjector!)
        self.memory.invalidate(aff.aabb_tuple(), aff.state_key)
        if self.film is not None and self.film is not self.memory:
            self.film.invalidate(aff.aabb_tuple(), aff.state_key)
        return aff

    def interact_portal(self, kind: str = "door", open_state: bool | None = None) -> Affordance | None:
        """Player input can only operate an existing, permitted portal."""
        c = self.camera_pose()
        aff = self.affordances.find_nearest(c[:3, 3], c[:3, 2], max_dist=2.8, kind_filter=kind)
        if aff is None or aff.locked:
            return None
        if kind == "door":
            if aff.target_room is None or self.player.room_id not in (aff.source_room, aff.target_room):
                return None
            # A nearby door to the side must not carve the wall under the reticle.
            delta = np.asarray(aff.center[:2]) - c[:2, 3]
            if abs(float(delta @ c[:2, 0])) > aff.half_extents[0] + 0.1:
                return None
        return self.toggle_affordance(aff.state_key, open_state)

    def _unbound_rooms(self, source_zone):
        """Yield only entrances reachable from this street or parent room."""
        streets = [a for a in self.router.anchors if a.kind == "street"]
        source = next((a for a in self.router.anchors if a.zone_id == source_zone), None)
        if source is None or source.kind not in ("street", "interior"):
            return
        nested = source.kind == "interior"
        if nested and source.visual_meta.get("is_nested") == "1":
            return
        index = source.visual_meta["street_index"] if nested else str(streets.index(source))
        assigned = {aff.target_room for aff in self.affordances.items.values()}
        for room in self.router.anchors:
            if room.kind != "interior" or room.zone_id in assigned:
                continue
            if room.visual_meta.get("street_index") != index or (room.visual_meta.get("is_nested") == "1") != nested:
                continue
            yield source, room

    def _bind_doors(self, found, source_zone):
        """Bind at most one detected entrance per specified room. Other doors stay locked."""
        for source, room in self._unbound_rooms(source_zone):
            choices = [a for a in found if a.kind == "door" and a.target_room is None
                       and "door" in a.label.lower() and "locked" not in a.label.lower()
                       and a.score >= 0.28 and math.dist(a.center[:2], room.center_xyz[:2]) <= room.radius_m]
            if not choices:
                continue
            door = min(choices, key=lambda a: math.dist(a.center[:2], room.center_xyz[:2]))
            # A monocular estimate can place the lower edge below the street.
            # Cover the whole standing player at this threshold, including the head.
            floor = source.center_xyz[2]
            door.center[2] = max(door.center[2], floor + self.player.height / 2)
            door.half_extents[2] = max(door.half_extents[2], door.center[2] - floor + 0.05)
            door.aabb_max[2] = max(door.aabb_max[2], door.center[2] + door.half_extents[2])
            door.source_room = source.zone_id if source.kind == "interior" else None
            door.target_room = room.zone_id
            door.locked = False
            if door.leaf:                                       # the leaf reaches the floor, whatever hid its foot
                door.leaf[0][2] = door.leaf[1][2] = float(floor)

    def _into_doorway(self, dx, dy) -> tuple[float, float]:
        """Someone walking at an open door but a little beside it is eased sideways, just far enough to fit through."""
        x, y, _ = self.player.pos
        for a in self.affordances.items.values():
            if a.kind != "door" or a.state != "open" or a.target_room is None or self.player.room_id not in (a.source_room, a.target_room):
                continue
            tx, ty = math.cos(a.yaw), math.sin(a.yaw)
            side, off = (x - a.center[0]) * tx + (y - a.center[1]) * ty, -(x - a.center[0]) * ty + (y - a.center[1]) * tx
            toward = -(-dx * ty + dy * tx) * math.copysign(1.0, off)
            over = abs(side) - max(0.0, a.half_extents[0] + 0.06 - self.player.radius)
            if toward > 0 and abs(off) < a.half_extents[1] + self.player.radius + 0.1 and 0 < over < 0.8:
                k = -math.copysign(min(over, toward), side)
                return k * tx, k * ty
        return 0.0, 0.0

    def _cross_door(self, x, y, nx, ny):
        for a in self.affordances.items.values():
            if a.kind != "door" or a.state != "open" or a.locked or a.target_room is None:
                continue
            room = self.player.room_id
            if room not in (a.source_room, a.target_room):
                continue
            cx, cy, cz = a.center
            if abs(self.player.pos[2] + 1.0 - cz) > a.half_extents[2]:
                continue
            dx, dy = a.normal[:2]
            before = (x - cx) * dx + (y - cy) * dy
            after = (nx - cx) * dx + (ny - cy) * dy
            if (before < 0) == (after < 0):
                continue
            t = before / (before - after)
            if math.hypot(x + (nx-x)*t - cx, y + (ny-y)*t - cy) <= a.half_extents[0]:
                self.player.room_id = a.target_room if room == a.source_room else a.source_room
                break

    @staticmethod
    def _array(value):
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    def discover_doors(self, frame, kf_id=0):
        """Inspect one static, accepted image. Use the entrance query at native resolution."""
        if self.affordances.detector is None:
            self.affordances.detector = GroundingDinoDetector(local_files_only=True)
        detector = self.affordances.detector
        rgb, depth, c, K = map(self._array, (frame.rgb, frame.depth, frame.c2w, frame.K))
        depth = depth.astype(np.float32)
        dets = detector.detect(rgb, queries=["interior door"] if self.player.room_id else ["glass entrance door", "shop door"],
                               max_side=max(depth.shape)) if isinstance(detector, GroundingDinoDetector) else detector.detect(rgb)
        dets = [d for d in dets if "door" in d["label"].lower()]
        found = self.affordances.detect_and_register(
            rgb, depth, self._array(frame.own), c, K, kf_id=kf_id, detections_override=dets)
        self._bind_doors(found, frame.zone or self.tick_state(c2w=c)["zone_id"])
        for a in found:
            self.occupancy.add_or_toggle_edit(a.kind, a.state_key, a.center, a.half_extents, a.yaw,
                                              open_state=False, caption=a.caption)
        return found

    @staticmethod
    def _scan_doors(detector, interior, rgb, d, own, c, K):
        """The worker owns these CPU arrays. It cannot edit the world."""
        queries = ["interior door"] if interior else ["glass entrance door", "shop door"]
        dets = (detector.detect(rgb, queries=queries, max_side=max(d.shape))
                if isinstance(detector, GroundingDinoDetector) else detector.detect(rgb))
        candidates = []
        for det in dets:
            if "door" not in det["label"].lower() or det["score"] < 0.28:
                continue
            lifted = lift_detection_to_affordance(det, d, own, None, c, K, "candidate")
            if lifted is not None and lifted.kind == "door":
                candidates.append((lifted.center, det))
        return candidates

    def _finish_door_scan(self, *, wait=False):
        if self._door_job is None or (not wait and not self._door_job.done()):
            return
        job, self._door_job = self._door_job, None
        zone, state, kid, args = self._door_active
        self._door_active = None
        _, _, rgb, d, own, c, K = args
        try:
            candidates = job.result()
        except Exception as exc:
            # Detection is optional. A model failure cannot prevent a save.
            self._door_error = str(exc)
            self._door_next = None
            warnings.warn(f"Door detection stopped for this session: {exc}", RuntimeWarning)
            return
        prior = self._door_evidence
        if candidates and state == self.state and any(self._unbound_rooms(zone)):
            self._door_evidence = (zone, state, c[:3, 3].copy(), candidates)
            if (prior and prior[:2] == (zone, state)
                    and math.dist(prior[2], c[:3, 3]) >= self.occupancy.voxel_size):
                agreed = [det for center, det in candidates
                          if any(math.dist(center, old) < 0.5 for old, _ in prior[3])]
                found = self.affordances.detect_and_register(
                    rgb, d, own, c, K, kf_id=kid, detections_override=agreed)
                self._bind_doors(found, zone)
                for a in found:
                    self.occupancy.add_or_toggle_edit(a.kind, a.state_key, a.center, a.half_extents,
                                                      a.yaw, open_state=False, caption=a.caption)
        if self._door_next is not None:
            queued, self._door_next = self._door_next, None
            if queued[1] == self.state and any(self._unbound_rooms(queued[0])):
                self._start_door_scan(queued)

    def _start_door_scan(self, scan):
        if self._door_worker is None:
            self._door_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="door")
        self._door_active = scan
        self._door_job = self._door_worker.submit(self._scan_doors, *scan[-1])

    def _queue_door_scan(self, frame, d, own, c, K):
        if self._door_error is not None:
            return
        pair = next(self._unbound_rooms(frame.zone), None)
        if pair is None or self.film is None or not hasattr(frame, "rgb"):
            return
        source, room = pair
        if math.dist(room.center_xyz[:2], c[:2, 3]) > 14.0:
            return
        if self._door_job is not None and self._door_next is not None:
            return
        if self.affordances.detector is None:
            self.affordances.detector = GroundingDinoDetector(local_files_only=True)
        args = (self.affordances.detector, source.kind == "interior",
                self._array(frame.rgb).copy(), d.copy(), own.copy(), c.copy(), K.copy())
        kid = next((i for i in reversed(range(len(self.film.frames))) if self.film.frames[i] is frame), -1)
        scan = (frame.zone, self.state, kid, args)
        if self._door_job is None:
            self._start_door_scan(scan)
        else:
            self._door_next = scan  # at most one running and one pending

    COVER = 14.0        # metres round a painted spot in which its pictures say what is solid (hydrate_from_memory looks as far)

    def _place(self, zone) -> int | None:
        """The key of the walls a zone belongs to: a room, or None for everything outdoors."""
        return zone if self.field(zone) is not self.occupancy else None

    def painted_from(self, frames) -> None:
        """These pictures say what is solid from now on (all that were painted before play began)."""
        at: dict = {}
        for f in frames:
            c, zone = (f["c2w"], f.get("zone")) if isinstance(f, dict) else (f.c2w, getattr(f, "zone", None))
            at.setdefault(self._place(zone), set()).add(tuple(np.round(self._array(c).reshape(4, 4)[:2, 3].astype(float), 2)))
        self._painted, self._painted_frames = {k: np.array(sorted(v)) for k, v in at.items()}, len(frames)

    def _stand(self) -> None:
        """Remember the ground under the player's body."""
        x, y = self.player.pos[:2]
        if self._body_at is not None and math.dist(self._body_at, (x, y)) < 0.04:
            return
        v, r = self.occupancy.voxel_size, self.player.radius + 0.02
        for i in range(math.floor((x - r) / v), math.floor((x + r) / v) + 1):
            for j in range(math.floor((y - r) / v), math.floor((y + r) / v) + 1):
                if math.hypot(max(i * v - x, 0.0, x - (i + 1) * v), max(j * v - y, 0.0, y - (j + 1) * v)) < r:
                    self._body.add((i, j))
        self._body_at, self._body_codes = (x, y), None

    def off_body(self, pts) -> np.ndarray:
        """Which of these points do not stand where the player has walked. The floor there may still be seen."""
        if self._body_codes is None:
            b = np.array(sorted(self._body), dtype=np.int64).reshape(-1, 2)
            self._body_codes = (b[:, 0] + (1 << 20) << 21) + b[:, 1] + (1 << 20)
        k = np.floor(np.asarray(pts, dtype=float)[:, :2] / self.occupancy.voxel_size).astype(np.int64)
        return ~np.isin((k[:, 0] + (1 << 20) << 21) + k[:, 1] + (1 << 20), self._body_codes) | (np.asarray(pts)[:, 2] < self.player.pos[2] + 0.15)

    def _may_grow(self, zone):
        """What a video frame may add to the walls of its place: nothing where a painted place says what is there, only what lies round a place
        painted during play, and never anything the player has walked through. -> a test for points, or None if there is nothing to add"""
        if not self._painted:
            return self.off_body
        place, frames = self._place(zone), getattr(self.memory, "frames", [])
        new = {tuple(np.round(self._array(f.c2w)[:2, 3].astype(float), 2)) for f in frames[self._painted_frames:] if self._place(getattr(f, "zone", None)) == place}
        old = self._painted.get(place)
        if not new or place is not None and old is not None:
            return None
        near = lambda p, at: (np.hypot(*np.moveaxis(p[:, None, :2] - np.array(at)[None], 2, 0)) < self.COVER).any(1)
        return lambda p: near(p, sorted(new)) & ~(near(p, old) if old is not None else False) & self.off_body(p)

    def absorb(self, frame):
        """Add static depth evidence, where `_may_grow` lets it. A new video frame must never erase an established wall."""
        self._finish_door_scan()
        if not getattr(frame, "trust", True) or frame.zone not in self.visible_zone_ids():
            return {"accepted": False}
        state = self.state
        if any(frame.state.get(k, "closed") != state.get(k, "closed") for k in state.keys() | frame.state.keys()):
            return {"accepted": False}
        d, c, K, own = map(self._array, (frame.depth, frame.c2w, frame.K, frame.own))
        if not np.isfinite(c).all() or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
            return {"accepted": False}
        actor = getattr(frame, "dynamic_mask", None)
        if actor is not None:
            own = np.where(self._array(actor), 0, own)
        if own.any() and not self._doors_given:
            self._queue_door_scan(frame, d, own, c, K)
        allow = self._may_grow(frame.zone)
        if allow is None:
            return {"accepted": False}
        stats = self.field(frame.zone).ingest_depth_frame(
            d, c, K, confidence=own, stride=8, carve_freespace=False,
            require_confirmation=True, view_group=(frame.zone, tuple(sorted(state.items()))), allow=allow)
        return {"accepted": stats["accepted_pts"] > 0, **stats}

    def step(self, input: EmergentInput | dict[str, Any] | None, dt: float) -> dict[str, Any]:
        self._finish_door_scan()
        dt = max(0.0, float(dt))
        inp = EmergentInput.from_any(input)
        pl = self.player
        pl.sim_time += dt

        pl.yaw = (pl.yaw + inp.yaw_delta) % (2.0 * math.pi)
        pl.pitch = max(-self.MAX_PITCH, min(self.MAX_PITCH, pl.pitch + inp.pitch_delta))

        self._last_intent = inp.action_intent

        triggered_aff: Affordance | None = None
        if inp.interact:
            low_i = inp.action_intent.lower()
            is_hatch = any(k in low_i for k in ("manhole", "sewer", "hatch", "grate", "trapdoor"))
            triggered_aff = self.interact_portal("hatch" if is_hatch else "door")
            if triggered_aff is None:
                self._last_intent = ""

        # Horizontal movement with substepping against emergent neural voxel occupancy
        speed = self.SPRINT_SPEED if inp.sprint else self.WALK_SPEED
        cy, sy = math.cos(pl.yaw), math.sin(pl.yaw)
        move_x = inp.forward * cy + inp.right * sy
        move_y = inp.forward * sy - inp.right * cy
        mag = math.hypot(move_x, move_y)
        if mag > 1.0:
            move_x /= mag
            move_y /= mag
        disp_x = move_x * speed * dt
        disp_y = move_y * speed * dt
        ax, ay = self._into_doorway(disp_x, disp_y)
        disp_x, disp_y = disp_x + ax, disp_y + ay
        disp_z = inp.vertical * self.CLIMB_SPEED * dt

        n_sub = max(1, int(math.ceil(math.hypot(disp_x, disp_y) / 0.12)))
        px, py, pz = pl.pos[0], pl.pos[1], pl.pos[2]
        collided = False

        if abs(disp_z) > 1e-6:
            # Only a registered open shaft permits a vertical traversal.
            if any(ed.kind == "hatch" and ed.state == "open"
                   and ed.contains_point(px, py, ed.center[2]) for ed in self.occupancy.edits):
                pz += disp_z
            else:
                collided = True

        for _ in range(n_sub):
            nx, ny, hit = self.field().resolve_horizontal_collision(
                px + disp_x / n_sub,
                py + disp_y / n_sub,
                pz,
                radius=pl.radius,
                height=pl.height,
            )
            self._cross_door(px, py, nx, ny)
            px, py = nx, ny
            collided = collided or hit

        # Follow crystallized floor depth when walking normally; eye_height=1.65m above floor
        if abs(inp.vertical) < 1e-3:
            floor_z = self.field().query_floor_height(px, py, pz, radius=pl.radius)
            if floor_z is not None:
                pz = floor_z

        pl.pos = [float(px), float(py), float(pz)]
        self._stand()
        ctx = self.router.route(room_id=self.player.room_id,
            pos_xyz=pl.pos,
            yaw=pl.yaw,
            action_intent=self._last_intent,
            active_edits=[asdict(e) for e in self.occupancy.edits if math.dist(e.center, pl.pos) < 8.0],
        )

        return {
            "pos": list(pl.pos),
            "collided": collided,
            "triggered_affordance": asdict(triggered_aff) if triggered_aff else None,
            "state": self.state,
            "zone_id": ctx["zone_id"],
            "zone_name": ctx["zone_name"],
            "zone_kind": ctx["zone_kind"],
            "sim_time": pl.sim_time,
        }

    def _level_views(self, frames) -> list[tuple]:
        """(number, spot, whose walls it draws, depth, c2w, K) of every level picture that belongs to a spot, or nothing if there is only one spot."""
        a = lambda v: v.detach().float().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32)
        got = [(i, f.spot, id(self.field(getattr(f, "zone", None))), f) for i, f in enumerate(frames) if not isinstance(f, dict) and getattr(f, "spot", None) is not None]
        if len({s for _, s, *_ in got}) < 2:
            return []
        out = [(i, s, z, a(f.c2w), a(f.K), f) for i, s, z, f in got]
        return [(i, s, z, a(f.depth) if abs(c[2, 2]) < 0.2 else None, c, K) for i, s, z, c, K, f in out]

    @staticmethod
    def _seen_through(idx: int, views: list[tuple], depth, c2w, K, stride: int, far: float) -> np.ndarray:
        """Where this picture shows something that a nearer spot looked straight through (nearer, or as near). From afar a shadow or a parked car
        lands metres off, and one such ghost on the road stops the player."""
        out = np.zeros(depth.shape, dtype=bool)
        me = next((v for v in views if v[0] == idx), None)
        if me is None:
            return out
        z = depth[::stride, ::stride]
        v, u = np.meshgrid(np.arange(0, depth.shape[0], stride), np.arange(0, depth.shape[1], stride), indexing="ij")
        zz = np.where(np.isfinite(z), z, 0.0)
        pts = np.stack([(u - K[0, 2]) / K[0, 0] * zz, (v - K[1, 2]) / K[1, 1] * zz, zz], -1) @ c2w[:3, :3].T + c2w[:3, 3]
        floor = c2w[2, 3] - 1.65
        use = np.flatnonzero(((zz > 0) & (zz <= far * 1.3) & (pts[..., 2] > floor + 0.1) & (pts[..., 2] < floor + 2.4)).ravel())
        p = pts.reshape(-1, 3)[use]
        mine = np.linalg.norm(p[:, :2] - c2w[:2, 3], axis=1)
        ghost = np.zeros(len(p), dtype=bool)
        for _, spot, zone, d, c, k in views:
            if d is None or spot == me[1] or zone != me[2]:
                continue
            near = np.linalg.norm(p[:, :2] - c[:2, 3], axis=1)
            q = (p - c[:3, 3]) @ c[:3, :3]
            ok = (near - 1.0 < mine) & (q[:, 2] > 0.3) & ~ghost
            if not ok.any():
                continue
            x, y = q[:, 0] / np.maximum(q[:, 2], 1e-3) * k[0, 0] + k[0, 2], q[:, 1] / np.maximum(q[:, 2], 1e-3) * k[1, 1] + k[1, 2]
            ok &= (x >= 2) & (x < d.shape[1] - 2) & (y >= 2) & (y < d.shape[0] - 2)
            i = np.flatnonzero(ok)
            there = np.nan_to_num(d[y[i].astype(int), x[i].astype(int)], nan=0.0, posinf=1e4)
            high = (p[i, 2] - c[2, 3]) * there / q[i, 2] + 1.65                 # how high above the ground the nearer spot's surface lies
            ghost[i] = (there > q[i, 2] * 1.1 + 0.3) | (high < 0.12) & (there > q[i, 2] * 0.9)      # it saw past it, or saw bare ground
        small = np.zeros(z.size, dtype=bool)
        small[use] = ghost
        out[::stride, ::stride] = small.reshape(z.shape)
        return out

    def hydrate_from_memory(
        self,
        min_conf: float = 0.5,
        detect_affordances: bool = False,
        max_frames: int | None = None,
        stride: int = 4,
        max_depth: float = 14.0,
        snap_player_to_first: bool = False,
        mem_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Crystallize collision occupancy (and optional affordances) from an attached Memory store or saved `mem/` dir.

        Used when attaching a pre-built `neural.memory.Memory.load(...)` directly into `EmergentWorld`
        (e.g., `live/play.py`) without duplicating frames in memory, or hydrating on CPU straight from `kf_*.npz`.
        """
        t0 = time.perf_counter()
        if mem_dir is not None:
            mdir = Path(mem_dir)
            npz_paths = sorted(mdir.glob("kf_*.npz"))
            if max_frames is not None:
                npz_paths = npz_paths[: int(max_frames)]
            src_frames: list[Any] = []
            for p in npz_paths:
                with np.load(p) as zf:
                    src_frames.append({
                        "rgb": zf["rgb"],
                        "depth": zf["depth"],
                        "own": zf["own"] if "own" in zf else np.isfinite(zf["depth"]),
                        "c2w": zf["c2w"],
                        "K": zf["K"],
                        "zone": json.loads(str(zf["meta"])).get("zone") if "meta" in zf else None,
                    })
        elif self._is_neural_memory():
            src_frames = list(self.memory.frames)
        elif hasattr(self.memory, "keyframes"):
            src_frames = list(self.memory.keyframes)
        else:
            src_frames = []

        if mem_dir is None and max_frames is not None:
            src_frames = src_frames[: int(max_frames)]

        nearer = self._level_views(src_frames)
        total_pts = 0
        total_affs = 0
        first_c2w: np.ndarray | None = None

        for idx, kf in enumerate(src_frames):
            is_dict = isinstance(kf, dict)
            depth = kf["depth"] if is_dict else kf.depth
            depth_np = depth.detach().float().cpu().numpy() if isinstance(depth, torch.Tensor) else np.asarray(depth, dtype=np.float32)
            c2w = kf["c2w"] if is_dict else kf.c2w
            c2w_np = (c2w.detach().cpu().numpy() if isinstance(c2w, torch.Tensor) else np.asarray(c2w, dtype=np.float32)).reshape(4, 4)
            K = kf["K"] if is_dict else kf.K
            K_np = (K.detach().cpu().numpy() if isinstance(K, torch.Tensor) else np.asarray(K, dtype=np.float32)).reshape(3, 3)

            if first_c2w is None:
                first_c2w = c2w_np

            own = kf.get("own") if is_dict else getattr(kf, "own", None)
            if own is not None:
                own_np = own.detach().cpu().numpy() if isinstance(own, torch.Tensor) else np.asarray(own, dtype=bool)
                conf_np = np.where(own_np & np.isfinite(depth_np), 1.0, 0.0).astype(np.float32)
            else:
                conf = kf.get("confidence") if is_dict else getattr(kf, "confidence", None)
                if conf is not None:
                    conf_np = conf.detach().cpu().numpy() if isinstance(conf, torch.Tensor) else np.asarray(conf, dtype=np.float32)
                else:
                    conf_np = np.isfinite(depth_np).astype(np.float32)

            if nearer:
                conf_np = conf_np * ~self._seen_through(idx, nearer, depth_np, c2w_np, K_np, stride, max_depth)

            stats = self.field(kf.get("zone") if is_dict else getattr(kf, "zone", None)).ingest_depth_frame(
                depth=depth_np,
                c2w=c2w_np,
                K=K_np,
                confidence=conf_np,
                stride=stride,
                max_depth=max_depth,
                min_confidence=min_conf,
            )
            total_pts += int(stats["accepted_pts"])

            rgb_val = kf.get("rgb") if is_dict else getattr(kf, "rgb", None)
            if detect_affordances and self.affordances.detector is not None and rgb_val is not None:
                new_affs = self.affordances.detect_and_register(
                    rgb=rgb_val,
                    depth=depth_np,
                    conf=conf_np,
                    c2w=c2w_np,
                    K=K_np,
                    kf_id=idx,
                    min_conf=min_conf,
                )
                self._bind_doors(new_affs, self.tick_state(c2w=c2w_np)["zone_id"])
                for aff in new_affs:
                    self.occupancy.add_or_toggle_edit(
                        kind=aff.kind,
                        name=aff.state_key,
                        center=aff.center,
                        half_extents=aff.half_extents,
                        yaw=aff.yaw,
                        open_state=(aff.state == "open"),
                        caption=aff.caption,
                    )
                total_affs += len(new_affs)

        self.painted_from(src_frames)
        if snap_player_to_first and first_c2w is not None:
            cam = first_c2w[:3, 3]
            fwd = first_c2w[:3, 2]
            self.player.pos = [float(cam[0]), float(cam[1]), float(cam[2]) - self.player.eye_height]
            self.player.yaw = float(math.atan2(float(fwd[1]), float(fwd[0])) % (2.0 * math.pi))
            self.player.pitch = 0.0

        return {
            "frames_hydrated": len(src_frames),
            "accepted_pts": total_pts,
            "total_voxels": len(self.occupancy),
            "affordances_found": total_affs,
            "seconds": round(time.perf_counter() - t0, 4),
        }

    def step_chunk(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        yaw_rate_rad: float = 0.0,
        pitch_rate_rad: float = 0.0,
        yaw_impulse_rad: float = 0.0,
        pitch_impulse_rad: float = 0.0,
        frames: int = 8,
        dt: float = 1.0 / 24.0,
        extra: int = 0,
        interact: bool = False,
        vertical: float = 0.0,
        sprint: bool = False,
        action_intent: str = "",
        walk_speed: float | None = None,
        max_pitch_deg: float | None = None,
        h: int = 704,
        w: int = 1280,
        K: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        """Collision-resolved multi-frame chunk stepper for chunked video renderers (e.g. `live/play.py`).

        Commits `frames` physics steps (applying discrete mouse impulse evenly over committed frames
        and continuous key turn rates across every frame), then optionally rolls `extra` lookahead
        poses without mutating the player state. Returns `(poses, tick_state)`.
        """
        n_frames = max(1, int(frames))
        n_extra = max(0, int(extra))
        orig_walk = self.WALK_SPEED
        orig_pitch = self.MAX_PITCH
        if walk_speed is not None:
            self.WALK_SPEED = float(walk_speed)
        if max_pitch_deg is not None:
            self.MAX_PITCH = math.radians(float(max_pitch_deg))

        poses: list[np.ndarray] = []
        collided_any = False
        triggered: dict[str, Any] | None = None
        try:
            for i in range(n_frames):
                res = self.step(
                    EmergentInput(
                        forward=forward,
                        right=right,
                        vertical=vertical,
                        yaw_delta=yaw_rate_rad * dt + yaw_impulse_rad / n_frames,
                        pitch_delta=pitch_rate_rad * dt + pitch_impulse_rad / n_frames,
                        interact=(interact and i == 0),
                        sprint=sprint,
                        action_intent=action_intent,
                    ),
                    dt=dt,
                )
                collided_any = collided_any or bool(res["collided"])
                if res["triggered_affordance"] is not None:
                    triggered = res["triggered_affordance"]
                poses.append(self.camera_pose())

            if n_extra > 0:
                saved_pos = list(self.player.pos)
                saved_yaw = float(self.player.yaw)
                saved_pitch = float(self.player.pitch)
                saved_room = self.player.room_id
                saved_intent = self._last_intent
                saved_time = float(self.player.sim_time)
                try:
                    for _ in range(n_extra):
                        self.step(
                            EmergentInput(
                                forward=forward,
                                right=right,
                                vertical=vertical,
                                yaw_delta=yaw_rate_rad * dt,
                                pitch_delta=pitch_rate_rad * dt,
                                interact=False,
                                sprint=sprint,
                                action_intent=action_intent,
                            ),
                            dt=dt,
                        )
                        poses.append(self.camera_pose())
                finally:
                    self.player.pos = saved_pos
                    self.player.yaw = saved_yaw
                    self.player.pitch = saved_pitch
                    self.player.room_id = saved_room
                    self._last_intent = saved_intent
                    self.player.sim_time = saved_time
        finally:
            self.WALK_SPEED = orig_walk
            self.MAX_PITCH = orig_pitch

        tick = self.tick_state(h=h, w=w, K=K)
        tick["collided_any"] = collided_any
        tick["triggered_affordance"] = triggered
        return poses, tick

    def tick_state(
        self,
        h: int = 704,
        w: int = 1280,
        c2w: np.ndarray | None = None,
        K: np.ndarray | None = None,
        action_intent: str = "",
    ) -> dict[str, Any]:
        """Lightweight per-tick World -> Neural packet `{c2w, K, prompt, prompt_sides, state, ...}`."""
        c2w_np = self.camera_pose() if c2w is None else np.asarray(c2w, dtype=np.float32).reshape(4, 4)
        K_np = self.default_intrinsics(h, w) if K is None else np.asarray(K, dtype=np.float32).reshape(3, 3)
        cam_pos = c2w_np[:3, 3].tolist()
        feet_pos = [cam_pos[0], cam_pos[1], cam_pos[2] - self.player.eye_height]
        # Infer heading yaw and pitch directly from c2w forward column (+z in camera)
        fwd = c2w_np[:3, 2]
        yaw_now = math.atan2(float(fwd[1]), float(fwd[0]))
        pitch_now = math.asin(max(-1.0, min(1.0, float(fwd[2]))))
        near_edits = [asdict(e) for e in self.occupancy.edits if math.dist(e.center, feet_pos) < 10.0]
        ctx = self.router.route(room_id=self.player.room_id,
            pos_xyz=feet_pos, yaw=yaw_now, pitch=pitch_now, action_intent=action_intent or self._last_intent, active_edits=near_edits
        )
        vis_zones = self.visible_zone_ids(zone_id=ctx["zone_id"], zone_kind=ctx["zone_kind"], pos_xyz=feet_pos)
        return {
            "c2w": c2w_np,
            "K": K_np,
            "prompt": ctx["prompt"],
            "prompt_station": ctx["prompt_station"],
            "station_up": ctx["station_up"],
            "prompt_live": ctx["prompt_live"],
            "prompt_sides": ctx["prompt_sides"],
            "underfoot": ctx["underfoot"],
            "lighting": ctx["lighting"],
            "state": self.state,
            "zone_id": ctx["zone_id"],
            "zone_slug": ctx["zone_slug"],
            "zone_name": ctx["zone_name"],
            "zone_kind": ctx["zone_kind"],
            "visible_zones": vis_zones,
            "allow_sky": ctx["zone_kind"] in ("street", "elevated", "emergent"),
            "loop_hint": ctx["loop_hint"],
            "discovered_live": ctx["discovered_live"],
            "reference_images": ctx["reference_images"],
            "sim_time": float(self.player.sim_time),
        }

    def query_view(
        self,
        c2w: np.ndarray | None = None,
        K: np.ndarray | None = None,
        h: int = 704,
        w: int = 1280,
        action_intent: str = "",
    ) -> dict[str, Any]:
        """Per-tick packet PLUS reprojected memory (`warped_rgb`, `warped_depth`, `coverage_mask`)."""
        tick = self.tick_state(h=h, w=w, c2w=c2w, K=K, action_intent=action_intent)
        c2w_np, K_np = tick["c2w"], tick["K"]
        prev_c2w = c2w_np if self._prev_c2w is None else self._prev_c2w
        self._prev_c2w = c2w_np.copy()

        proj = self._render_memory(
            c2w_np,
            K_np,
            h=h,
            w=w,
            zone_id=tick["zone_id"],
            state=tick["state"],
            zone_kind=tick["zone_kind"],
            visible_zones=tick["visible_zones"],
        )
        unseen_ratio = float((proj["coverage_mask"] < 0.25).float().mean().item())
        return {
            **tick,
            **proj,
            "prev_c2w": prev_c2w,
            "unseen_ratio": unseen_ratio,
            "affordances": {k: asdict(v) for k, v in self.affordances.items.items()},
        }

    def on_keyframe(
        self,
        kf: dict[str, Any],
        detect_affordances: bool = True,
        detections_override: list[dict[str, Any]] | None = None,
        min_conf: float = 0.5,
        add_to_memory: bool | None = None,
        max_resid_pct: float = 8.0,
        bypass_quality_gate: bool = False,
    ) -> dict[str, Any]:
        """Exact Neural -> World callback per newly imagined + crystallised keyframe.

        When an external `neural.memory.Memory` is injected, `add_to_memory` defaults to `False`
        (since `Imaginer` already added the frame to `memory`), preventing duplicate commits while
        still updating occupancy collision and emergent affordances.

        Applies the depth-residual quality gate (`resid_pct <= 8.0%`, `scale in [0.65, 1.55]`) when
        alignment metrics are provided; rejects bad duplicate paints before they pollute occupancy.
        """
        if kf.get("trust") is False:
            return {"accepted": False, "reason": "untrusted keyframe contradicted memory (trust=False)", "kf_id": kf.get("id")}
        if not bypass_quality_gate:
            ok_q, reason_q = check_depth_quality_gate(
                kf.get("resid_pct"), kf.get("scale"), max_resid_pct=max_resid_pct
            )
            if not ok_q:
                return {"accepted": False, "reason": reason_q, "kf_id": kf.get("id")}

        rgb = kf["rgb"]
        depth = kf["depth"]
        conf = kf.get("conf")
        normal = kf.get("normal")
        dyn = kf.get("dynamic_mask")
        haz = kf.get("hazard_mask")
        c2w_np = np.asarray(kf["c2w"], dtype=np.float32).reshape(4, 4)
        depth_np = depth.detach().cpu().numpy() if isinstance(depth, torch.Tensor) else np.asarray(depth, dtype=np.float32)
        h, w = depth_np.shape
        K_np = np.asarray(kf["K"], dtype=np.float32).reshape(3, 3) if "K" in kf else self.default_intrinsics(h, w)
        kf_state = dict(kf["state"]) if kf.get("state") is not None else self.state

        conf_np = (
            conf.detach().cpu().numpy() if isinstance(conf, torch.Tensor)
            else (np.asarray(conf, dtype=np.float32) if conf is not None else np.isfinite(depth_np).astype(np.float32))
        )
        norm_np = (
            normal.detach().cpu().numpy() if isinstance(normal, torch.Tensor)
            else (np.asarray(normal, dtype=np.float32) if normal is not None else None)
        )
        dyn_np = (
            dyn.detach().cpu().numpy() if isinstance(dyn, torch.Tensor)
            else (np.asarray(dyn, dtype=bool) if dyn is not None else None)
        )
        haz_np = (
            haz.detach().cpu().numpy() if isinstance(haz, torch.Tensor)
            else (np.asarray(haz, dtype=bool) if haz is not None else None)
        )

        # 1. Fuse depth strictly where conf > min_conf (0.5) into emergent collision occupancy
        occ_stats = self.occupancy.ingest_depth_frame(
            depth=depth_np,
            c2w=c2w_np,
            K=K_np,
            normal_world=norm_np,
            confidence=conf_np,
            dynamic_actor_mask=dyn_np,
            hazard_mask=haz_np,
            min_confidence=min_conf,
        )

        # 2. Route spatial zone and commit state-tagged keyframe into memory if owned by EmergentWorld
        cam_pos = c2w_np[:3, 3].tolist()
        feet_pos = [cam_pos[0], cam_pos[1], cam_pos[2] - self.player.eye_height]
        fwd = c2w_np[:3, 2]
        ctx = self.router.route(room_id=self.player.room_id, pos_xyz=feet_pos, yaw=math.atan2(float(fwd[1]), float(fwd[0])), action_intent=self._last_intent)

        should_add = (not self._is_neural_memory()) if add_to_memory is None else bool(add_to_memory)
        kf_id = kf.get("id", -1)
        if should_add:
            if self._is_neural_memory():
                rgb_t = torch.as_tensor(rgb, dtype=torch.uint8, device=self.device)
                depth_t = torch.as_tensor(depth, dtype=torch.float32, device=self.device)
                own_t = (torch.as_tensor(conf_np, device=self.device) >= min_conf)
                if dyn_np is not None:
                    own_t = own_t & ~torch.as_tensor(dyn_np, dtype=torch.bool, device=self.device)
                kf_id = self._call_neural_add(
                    rgb_t,
                    depth_t,
                    c2w_np,
                    K_np,
                    own_t=own_t,
                    prompt=str(kf.get("prompt", ctx["prompt"])),
                    state=kf_state,
                    zone_id=ctx["zone_id"],
                )
            else:
                kf_id = self.memory.add_keyframe(
                    rgb=rgb,
                    depth=depth,
                    c2w=c2w_np,
                    K=K_np,
                    confidence=conf,
                    dynamic_actor_mask=dyn,
                    zone_id=ctx["zone_id"],
                    timestamp=self.player.sim_time,
                    prompt=str(kf.get("prompt", ctx["prompt"])),
                    state=kf_state,
                    kf_id_override=kf.get("id"),
                )

        # 3. Emergent open-vocabulary affordance discovery (doors, hatches, manholes -> hinge line + AABB)
        new_affs: list[Affordance] = []
        if detect_affordances and (self.affordances.detector is not None or detections_override is not None):
            new_affs = self.affordances.detect_and_register(
                rgb=rgb,
                depth=depth_np,
                conf=conf_np,
                c2w=c2w_np,
                K=K_np,
                normal_world=norm_np,
                kf_id=int(kf_id) if kf_id is not None else -1,
                detections_override=detections_override,
                min_conf=min_conf,
            )
            self._bind_doors(new_affs, ctx["zone_id"])
            for aff in new_affs:
                self.occupancy.add_or_toggle_edit(
                    kind=aff.kind,
                    name=aff.state_key,
                    center=aff.center,
                    half_extents=aff.half_extents,
                    yaw=aff.yaw,
                    open_state=(aff.state == "open"),
                    caption=aff.caption,
                )

        mem_len = len(self.memory.frames) if self._is_neural_memory() else len(self.memory)
        return {
            "accepted": True,
            "kf_id": kf_id,
            "zone_id": ctx["zone_id"],
            "zone_name": ctx["zone_name"],
            "new_affordances": [asdict(a) for a in new_affs],
            "state": self.state,
            "total_keyframes": mem_len,
            "total_voxels": len(self.occupancy),
            **occ_stats,
        }

    def save(self, out_dir: str | Path, *, film=None) -> Path:
        """Publish player, collision, both image stores and door states together."""
        from atomic_save import memory_file, staged_save

        def allowed(path):
            if len(path.parts) == 1:
                return path.name in {"emergent_state.json", "occupancy.npz", "memory", "film"}
            return (len(path.parts) == 2 and path.parts[0] in {"memory", "film"}
                    and (memory_file(Path(path.name)) or path.name == "keyframes.json"))

        # Drain the bounded CPU queue on the simulation thread before the snapshot.
        while self._door_job is not None:
            self._finish_door_scan(wait=True)
        if self._door_worker is not None:
            self._door_worker.shutdown()
            self._door_worker = None
        film = self.film if film is None else film
        with staged_save(out_dir, allowed=allowed) as p:
            occ_meta, occ_arrs = self.occupancy.serialize()
            for z, f in self.rooms.items():
                occ_arrs |= {f"room{z}_{k}": v for k, v in f.serialize()[1].items()}
            occ_arrs["body"] = np.array(sorted(self._body), dtype=np.int32).reshape(-1, 2)
            state = {
                "schema": "emergent_world_v0.4",
                "has_film": film is not None,
                "memory_backend": "neural_memory" if self._is_neural_memory() else "emergent_projector",
                "player": asdict(self.player),
                "last_intent": self._last_intent,
                "doors_given": self._doors_given,
                "router": self.router.serialize(),
                "occupancy": occ_meta,
                "rooms": sorted(self.rooms),
                "affordances": self.affordances.serialize(),
            }
            (p / "emergent_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
            np.savez_compressed(p / "occupancy.npz", **occ_arrs)
            self.memory.save(p / "memory")
            if film is not None:
                film.save(p / "film")
            for name, store in (("memory", self.memory), ("film", film)):
                if store is None:
                    continue
                directory = p / name
                if hasattr(store, "frames"):
                    required = ["edits.json", "sky.npz"]
                    expected_count = len(store.frames)
                else:
                    required = ["keyframes.json"]
                    expected_count = len(store)
                if (not all((directory / f).is_file() for f in required)
                        or len(list(directory.glob("kf_*.npz"))) != expected_count):
                    raise OSError(f"Incomplete {name} save")
        return Path(out_dir)

    @classmethod
    def load(
        cls,
        in_dir: str | Path,
        device: str = "cuda",
        memory: Any | None = None,
        memory_cls: Any | None = None,
        affordance_detector: Any | None = None,
    ) -> "EmergentWorld":
        p = Path(in_dir)
        state = json.loads((p / "emergent_state.json").read_text(encoding="utf-8"))
        router = ContextRouter.deserialize(state["router"])
        with np.load(p / "occupancy.npz") as occ_arrs:
            occupancy = SparseOccupancyField.deserialize(state["occupancy"], occ_arrs)
            rooms = {z: SparseOccupancyField.deserialize(state["occupancy"], {k: occ_arrs[f"room{z}_{k}"] for k in ("occ_coords", "occ_vals")})
                     for z in state.get("rooms", [])}
            body = occ_arrs["body"].tolist() if "body" in occ_arrs else []
        if memory is not None:
            mem = memory
        elif memory_cls is not None:
            mem = memory_cls.load(p / "memory", device=device)
        elif state.get("memory_backend") == "neural_memory":
            from neural.memory import Memory as NeuralMemory
            mem = NeuralMemory.load(p / "memory", device=device)
        else:
            mem = EmergentMemoryProjector.load(p / "memory", device=device)
        affordances = AffordanceRegistry.deserialize(state.get("affordances", {}), detector=affordance_detector)
        # Old builds created a passage when E missed. Never restore a carve
        # from that fallback. Keep the file untouched and do not reuse its ID.
        for key, raw in state.get("affordances", {}).get("items", {}).items():
            if "locked" in raw:
                continue
            old = affordances.items[key]
            if old.source_kf_id == -1 and old.score == 1.0:
                del affordances.items[key]
                occupancy.edits = [ed for ed in occupancy.edits if ed.name != key]
            elif old.locked:
                old.state = "closed"
                for ed in occupancy.edits:
                    if ed.name == key:
                        ed.state, ed.open_angle = "closed", 0.0
        player = EmergentPlayer(**state["player"])
        w = cls(
            router=router,
            occupancy=occupancy,
            memory=mem,
            affordances=affordances,
            player=player,
            device=device,
        )
        w.rooms, w._body, w._doors_given = rooms, {tuple(q) for q in body}, bool(state.get("doors_given", False))
        if hasattr(mem, "frames"):
            w.painted_from(mem.frames)
        if state.get("has_film"):
            from neural.film import Film
            w.film = Film.load(p / "film", device=device)
            if hasattr(w.memory, "edits"):
                w.memory.edits.update(w.film.edits)
                w.film.edits = w.memory.edits
            w._tag_legacy_frames(w.film)
        w._last_intent = str(state.get("last_intent", ""))
        return w
