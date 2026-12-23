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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .affordances import Affordance, AffordanceRegistry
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


def check_depth_quality_gate(
    resid_pct: float | None,
    scale: float | None = None,
    max_resid_pct: float = 8.0,
    min_scale: float = 0.65,
    max_scale: float = 1.55,
) -> tuple[bool, str]:
    """Depth-alignment quality gate (Claude exp03/exp04 finding: good paints 0.7-2.4%, copy failures ~30%)."""
    if resid_pct is not None and float(resid_pct) > max_resid_pct:
        return False, f"depth residual {float(resid_pct):.2f}% > {max_resid_pct:.1f}% threshold (likely duplicate/seam)"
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
        self.router = router
        self.occupancy = occupancy
        self.memory = memory if memory is not None else EmergentMemoryProjector(device=device, max_retrieve=6)
        self.affordances = affordances or AffordanceRegistry(detector=None)
        self.device = device
        self.player = player or EmergentPlayer(pos=[0.0, -20.0, 0.0], yaw=math.pi * 0.5, pitch=0.0)
        self._last_intent: str = ""
        self._prev_c2w: np.ndarray | None = None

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
            ctx = self.router.route(p, yaw=self.player.yaw, action_intent=self._last_intent)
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

        if zkind in ("street", "elevated", "emergent"):
            vis = {a.zone_id for a in self.router.anchors if a.kind in ("street", "elevated", "emergent")}
            vis.add(zid)
            if open_doors:
                for a in self.router.anchors:
                    if a.kind == "interior" and math.dist(a.center_xyz, p) <= 16.0:
                        vis.add(a.zone_id)
            return sorted(vis)

        # Interior zone
        vis = {zid}
        cur_anchor = next((a for a in self.router.anchors if a.zone_id == zid), None)
        is_nested = bool(cur_anchor and cur_anchor.visual_meta.get("is_nested") == "1")
        if not is_nested:
            # Ground-floor shops have front windows/doors onto the adjacent street
            for a in self.router.anchors:
                if a.kind == "street" and math.dist(a.center_xyz, p) <= 22.0:
                    vis.add(a.zone_id)
        if open_doors:
            for a in self.router.anchors:
                if a.kind == "interior" and math.dist(a.center_xyz, p) <= 10.0:
                    vis.add(a.zone_id)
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
        return aff

    def interact_portal(
        self,
        kind: str = "door",
        name: str = "",
        open_state: bool = True,
        caption: str = "",
        center: list[float] | None = None,
        half_extents: list[float] | None = None,
    ) -> Affordance:
        """Open/close an affordance directly in front of (or beneath, for hatches) the player.

        If a nearby registered affordance already exists, toggles it; otherwise registers a new
        emergent affordance with hinge line + AABB on the fly.
        """
        pl = self.player
        c2w = self.camera_pose()
        eye = c2w[:3, 3]
        fwd = c2w[:3, 2]
        if center is None:
            near = self.affordances.find_nearest(eye, fwd, max_dist=2.8, kind_filter=kind)
            if near is not None:
                return self.toggle_affordance(near.state_key, open_state=open_state)

        cy, sy = math.cos(pl.yaw), math.sin(pl.yaw)
        if center is None:
            if kind == "hatch":
                center = [pl.pos[0] + 0.8 * cy, pl.pos[1] + 0.8 * sy, pl.pos[2] - 0.1]
            else:
                center = [pl.pos[0] + 1.2 * cy, pl.pos[1] + 1.2 * sy, pl.pos[2] + 1.1]
        if half_extents is None:
            half_extents = [0.65, 0.65, 0.90] if kind == "hatch" else [0.65, 0.35, 1.15]

        # Build explicit Affordance with hinge line & AABB
        state_key = name if (name and ":" in name) else f"{kind}:{self.affordances._next_id}"
        if state_key not in self.affordances.items:
            self.affordances._next_id += 1
        cx, cy_p, cz = [float(v) for v in center]
        hx, hy, hz = [float(v) for v in half_extents]
        rad = math.hypot(hx, hy)
        aabb_min = [cx - rad, cy_p - rad, cz - hz]
        aabb_max = [cx + rad, cy_p + rad, cz + hz]
        if kind == "hatch":
            hinge_p0 = [cx - hx, cy_p - hy, cz]
            hinge_p1 = [cx + hx, cy_p - hy, cz]
            normal = [0.0, 0.0, 1.0]
            yaw = 0.0
        else:
            yaw = pl.yaw + math.pi * 0.5
            tx, ty = math.cos(yaw), math.sin(yaw)
            hinge_p0 = [cx - hx * tx, cy_p - hx * ty, cz - hz]
            hinge_p1 = [cx - hx * tx, cy_p - hx * ty, cz + hz]
            normal = [-cy, -sy, 0.0]

        aff = Affordance(
            state_key=state_key,
            kind=kind,
            label="manhole cover" if kind == "hatch" else "door",
            score=1.0,
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            hinge_p0=hinge_p0,
            hinge_p1=hinge_p1,
            normal=normal,
            center=[cx, cy_p, cz],
            yaw=yaw,
            half_extents=[hx, hy, hz],
            state="closed",
            caption=caption or f"{kind} at ({cx:.1f}, {cy_p:.1f}, {cz:.1f})",
        )
        kept = self.affordances.register_affordance(aff)
        return self.toggle_affordance(kept.state_key, open_state=open_state)

    def step(self, input: EmergentInput | dict[str, Any] | None, dt: float) -> dict[str, Any]:
        dt = max(0.0, float(dt))
        inp = EmergentInput.from_any(input)
        pl = self.player
        pl.sim_time += dt

        pl.yaw = (pl.yaw + inp.yaw_delta) % (2.0 * math.pi)
        pl.pitch = max(-self.MAX_PITCH, min(self.MAX_PITCH, pl.pitch + inp.pitch_delta))

        if inp.action_intent:
            self._last_intent = inp.action_intent

        triggered_aff: Affordance | None = None
        if inp.interact:
            low_i = inp.action_intent.lower()
            is_hatch = any(k in low_i for k in ("manhole", "sewer", "hatch", "grate", "trapdoor"))
            c2w = self.camera_pose()
            near = self.affordances.find_nearest(
                c2w[:3, 3], c2w[:3, 2], max_dist=2.8, kind_filter=("hatch" if is_hatch else None)
            )
            if near is not None:
                triggered_aff = self.toggle_affordance(near.state_key)
            else:
                triggered_aff = self.interact_portal(
                    kind="hatch" if is_hatch else "door",
                    open_state=True,
                    caption=inp.action_intent or ("Opened street manhole hatch" if is_hatch else "Opened doorway"),
                )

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
        disp_z = inp.vertical * self.CLIMB_SPEED * dt

        n_sub = max(1, int(math.ceil(math.hypot(disp_x, disp_y) / 0.12)))
        px, py, pz = pl.pos[0], pl.pos[1], pl.pos[2]
        collided = False

        if abs(disp_z) > 1e-6:
            pz += disp_z

        for _ in range(n_sub):
            nx, ny, hit = self.occupancy.resolve_horizontal_collision(
                px + disp_x / n_sub,
                py + disp_y / n_sub,
                pz,
                radius=pl.radius,
                height=pl.height,
            )
            px, py = nx, ny
            collided = collided or hit

        # Follow crystallized floor depth when walking normally; eye_height=1.65m above floor
        if abs(inp.vertical) < 1e-3:
            floor_z = self.occupancy.query_floor_height(px, py, pz, radius=pl.radius)
            if floor_z is not None:
                pz = floor_z

        pl.pos = [float(px), float(py), float(pz)]
        ctx = self.router.route(
            pl.pos,
            yaw=pl.yaw,
            action_intent=inp.action_intent or self._last_intent,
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
                    })
        elif self._is_neural_memory():
            src_frames = list(self.memory.frames)
        elif hasattr(self.memory, "keyframes"):
            src_frames = list(self.memory.keyframes)
        else:
            src_frames = []

        if mem_dir is None and max_frames is not None:
            src_frames = src_frames[: int(max_frames)]

        total_pts = 0
        total_affs = 0
        first_c2w: np.ndarray | None = None

        for idx, kf in enumerate(src_frames):
            is_dict = isinstance(kf, dict)
            depth = kf["depth"] if is_dict else kf.depth
            depth_np = depth.detach().cpu().numpy() if isinstance(depth, torch.Tensor) else np.asarray(depth, dtype=np.float32)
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

            stats = self.occupancy.ingest_depth_frame(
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
                    self.player.sim_time = saved_time
        finally:
            self.WALK_SPEED = orig_walk
            self.MAX_PITCH = orig_pitch

        tick = self.tick_state(h=h, w=w, K=K, action_intent=action_intent)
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
        ctx = self.router.route(
            feet_pos, yaw=yaw_now, pitch=pitch_now, action_intent=action_intent or self._last_intent, active_edits=near_edits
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
        ctx = self.router.route(feet_pos, yaw=math.atan2(float(fwd[1]), float(fwd[0])), action_intent=self._last_intent)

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

    def save(self, out_dir: str | Path) -> Path:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        occ_meta, occ_arrs = self.occupancy.serialize()
        state = {
            "schema": "emergent_world_v0.3",
            "memory_backend": "neural_memory" if self._is_neural_memory() else "emergent_projector",
            "player": asdict(self.player),
            "last_intent": self._last_intent,
            "router": self.router.serialize(),
            "occupancy": occ_meta,
            "affordances": self.affordances.serialize(),
        }
        (p / "emergent_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        np.savez_compressed(p / "occupancy.npz", **occ_arrs)
        self.memory.save(p / "memory")
        return p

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
        occ_arrs = np.load(p / "occupancy.npz")
        router = ContextRouter.deserialize(state["router"])
        occupancy = SparseOccupancyField.deserialize(state["occupancy"], occ_arrs)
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
        player = EmergentPlayer(**state["player"])
        w = cls(
            router=router,
            occupancy=occupancy,
            memory=mem,
            affordances=affordances,
            player=player,
            device=device,
        )
        w._last_intent = str(state.get("last_intent", ""))
        return w
