"""Public World API matching the frame bundle contract.

API:
- `world.load(path, device='cuda') -> World`
- `World.step(input, dt)`
- `World.render_bundle(c2w=None, K=None, h=704, w=1280) -> dict`
- `World.render_proxy_rgb(bundle) -> torch.Tensor` (uint8 HxWx3 on CUDA)
- `World.save(path)`
- `World.register_occupancy_voxels(points_xyz, voxel_size, instance_id)`
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .physics import PhysicsWorld, PlayerInput, camera_pose_opencv, default_intrinsics
from .rasterizer import TritonRasterizer, render_proxy_rgb as _render_proxy_rgb
from .schema import Door, Instance, WorldRecord


class World:
    def __init__(self, record: WorldRecord, device: str = "cuda") -> None:
        self.record = record
        self.device = device
        self.physics = PhysicsWorld(record)
        self._rasterizer: TritonRasterizer | None = None

        self._inst_by_id: dict[int, Instance] = {i.instance_id: i for i in record.instances}
        self._door_by_id: dict[int, Door] = {d.door_id: d for d in record.doors}
        self._door_by_name: dict[str, Door] = {d.name: d for d in record.doors}
        self._door_by_inst: dict[int, Door] = {d.instance_id: d for d in record.doors}
        self._agent_by_inst = {a.instance_id: a for a in record.agents}

        # Rest poses for movable instances (hinge closed pose / initial waypoint pose)
        self._rest_transforms: dict[int, np.ndarray] = {}
        for d in record.doors:
            saved_angle = d.open_angle
            d.open_angle = 0.0
            self._rest_transforms[d.instance_id] = d.current_transform()
            d.open_angle = saved_angle
        for a in record.agents:
            self._rest_transforms[a.instance_id] = np.eye(4, dtype=np.float32)

        # Previous-frame state for exact optical flow / motion vectors
        self._prev_c2w: np.ndarray | None = None
        self._prev_dyn_transforms: dict[int, np.ndarray] = self._current_dyn_transforms()

    def _ensure_rasterizer(self) -> TritonRasterizer:
        if self._rasterizer is None:
            self._rasterizer = TritonRasterizer(self.record, device=self.device)
        return self._rasterizer

    def _current_dyn_transforms(self) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for inst in self.record.instances:
            if not inst.is_dynamic:
                continue
            if inst.instance_id in self._door_by_inst:
                out[inst.instance_id] = self._door_by_inst[inst.instance_id].current_transform()
            elif inst.instance_id in self._agent_by_inst:
                out[inst.instance_id] = self._agent_by_inst[inst.instance_id].current_transform()
            else:
                out[inst.instance_id] = np.asarray(inst.transform, dtype=np.float32)
        return out

    def camera_pose(self) -> np.ndarray:
        """Current player first-person 4x4 OpenCV c2w matrix."""
        pl = self.record.player
        return camera_pose_opencv(pl.pos, pl.eye_height, pl.yaw, pl.pitch)

    def default_intrinsics(self, h: int = 704, w: int = 1280, fov_y_deg: float = 60.0) -> np.ndarray:
        return default_intrinsics(h, w, fov_y_deg=fov_y_deg)

    def step(self, input: PlayerInput | dict[str, Any] | None, dt: float) -> dict[str, Any]:
        """Advance player controller, doors, and dynamic agents by dt seconds."""
        self._prev_dyn_transforms = self._current_dyn_transforms()
        parsed = PlayerInput.from_any(input)
        return self.physics.step(parsed, dt)

    def set_door_open(self, door_id_or_name: int | str, open_fraction: float = 1.0, instant: bool = True) -> bool:
        """Direct helper for scripted walk tests to open/close a specific door."""
        door = self._door_by_id.get(door_id_or_name) if isinstance(door_id_or_name, int) else self._door_by_name.get(door_id_or_name)
        if door is None or door.locked:
            return False
        angle = max(0.0, min(1.0, float(open_fraction))) * door.max_open_angle
        door.target_angle = angle
        if instant:
            door.open_angle = angle
        return True

    def register_occupancy_voxels(
        self,
        points_xyz: np.ndarray,
        voxel_size: float = 0.10,
        instance_id: int = 0,
        filter_glass_mirrors: bool = True,
    ) -> int:
        """Register 3D occupancy voxels with mirror/glass firewall so C1 collides safely without phantom walls."""
        return self.physics.register_occupancy_voxels(
            points_xyz, voxel_size, instance_id, filter_glass_mirrors=filter_glass_mirrors
        )

    def is_occluded(self, p_from: np.ndarray | list[float], p_to: np.ndarray | list[float]) -> bool:
        """Exact wall + live hinged-door occlusion test between two 3D points (gates memory retrieval)."""
        return self.physics.is_segment_occluded(p_from, p_to)

    def reachable_zones(self, start_zone_id: int) -> list[int]:
        """BFS over the room/portal graph through currently open doors (open_angle > 0.08 rad)."""
        if start_zone_id <= 0:
            return []
        adj: dict[int, list[int]] = {}
        for z in self.record.zones:
            adj.setdefault(z.zone_id, [])
        # Exterior zones connect freely to other exterior zones
        ext_ids = [z.zone_id for z in self.record.zones if z.kind == "exterior"]
        for za in ext_ids:
            for zb in ext_ids:
                if za != zb:
                    adj[za].append(zb)
        for d in self.record.doors:
            if (not d.locked) and d.open_angle > 0.08:
                adj.setdefault(d.zone_a, []).append(d.zone_b)
                adj.setdefault(d.zone_b, []).append(d.zone_a)

        visited = {start_zone_id}
        queue = [start_zone_id]
        while queue:
            cur = queue.pop(0)
            for nxt in adj.get(cur, []):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return sorted(visited)

    def zone_portals(self) -> list[dict[str, Any]]:
        """Portal graph metadata for occlusion-aware visual memory retrieval."""
        return [
            {
                "door_id": d.door_id,
                "name": d.name,
                "instance_id": d.instance_id,
                "zone_a": d.zone_a,
                "zone_b": d.zone_b,
                "open_angle": float(d.open_angle),
                "is_open": bool((not d.locked) and d.open_angle > 0.08),
                "locked": bool(d.locked),
                "hinge_pos": list(d.hinge_pos),
                "center_world": d.center_world().tolist(),
            }
            for d in self.record.doors
        ]

    def get_instance(self, instance_id: int) -> Instance | None:
        return self._inst_by_id.get(int(instance_id))

    def instance_captions(self) -> dict[int, str]:
        return {inst.instance_id: inst.caption for inst in self.record.instances}

    def instance_poses(self) -> dict[int, dict[str, np.ndarray]]:
        """Current, rest, and previous 4x4 transforms for every movable instance (doors, agents)."""
        curr = self._current_dyn_transforms()
        poses: dict[int, dict[str, np.ndarray]] = {}
        for iid, M in curr.items():
            poses[iid] = {
                "current": M.copy(),
                "rest": self._rest_transforms.get(iid, np.eye(4, dtype=np.float32)).copy(),
                "prev": self._prev_dyn_transforms.get(iid, M).copy(),
            }
        return poses

    def render_bundle(
        self,
        c2w: np.ndarray | torch.Tensor | None = None,
        K: np.ndarray | torch.Tensor | None = None,
        h: int = 704,
        w: int = 1280,
    ) -> dict[str, Any]:
        """Render the full CUDA Frame Bundle v0 plus pose/door/light metadata."""
        if c2w is None:
            c2w_np = self.camera_pose()
        elif isinstance(c2w, torch.Tensor):
            c2w_np = c2w.detach().cpu().numpy().astype(np.float32)
        else:
            c2w_np = np.asarray(c2w, dtype=np.float32)

        if K is None:
            K_np = self.default_intrinsics(h, w)
        elif isinstance(K, torch.Tensor):
            K_np = K.detach().cpu().numpy().astype(np.float32)
        else:
            K_np = np.asarray(K, dtype=np.float32)

        prev_c2w_np = c2w_np if self._prev_c2w is None else self._prev_c2w
        curr_dyn = self._current_dyn_transforms()
        prev_dyn = self._prev_dyn_transforms

        rast = self._ensure_rasterizer()
        tensors = rast.render(c2w_np, prev_c2w_np, K_np, h, w, curr_dyn, prev_dyn)

        # Update previous camera pose after rendering this frame
        self._prev_c2w = c2w_np.copy()

        # Metadata for neural memory, surfels, door transforms, and lighting
        cam_pos = c2w_np[:3, 3]
        zone = self.physics.zone_at(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]) - self.record.player.eye_height)

        bundle: dict[str, Any] = dict(tensors)
        # Dynamic actor mask (pedestrians=18, vehicles=19) for scrubbing moving actors from static memory
        cls_t = tensors["class_id"]
        bundle["dynamic_actor_mask"] = (cls_t == 18) | (cls_t == 19)
        bundle["c2w"] = c2w_np.copy()
        bundle["prev_c2w"] = prev_c2w_np.copy()
        bundle["K"] = K_np.copy()
        bundle["instance_pose"] = self.instance_poses()
        bundle["door_states"] = {
            d.door_id: {
                "name": d.name,
                "instance_id": d.instance_id,
                "open_angle": float(d.open_angle),
                "target_angle": float(d.target_angle),
                "max_open_angle": float(d.max_open_angle),
                "locked": bool(d.locked),
            }
            for d in self.record.doors
        }
        cur_zid = zone.zone_id if zone is not None else 0
        bundle["zone_id"] = cur_zid
        bundle["zone_caption"] = zone.caption if zone is not None else self.record.meta.style_prompt
        bundle["reachable_zone_ids"] = self.reachable_zones(cur_zid)
        bundle["zone_portals"] = self.zone_portals()
        bundle["instance_zone_map"] = {inst.instance_id: inst.zone_id for inst in self.record.instances}
        bundle["lights"] = [asdict(lt) for lt in self.record.lights]
        bundle["meta"] = asdict(self.record.meta)
        bundle["sim_time"] = float(self.record.player.sim_time)
        return bundle

    def render_proxy_rgb(self, bundle: dict[str, Any]) -> torch.Tensor:
        """Render plain Lambert clay RGB (uint8 HxWx3 CUDA tensor) from a bundle."""
        return _render_proxy_rgb(bundle)

    def reset_motion_history(self) -> None:
        self._prev_c2w = None
        self._prev_dyn_transforms = self._current_dyn_transforms()

    def save(self, path: str | Path) -> Path:
        return self.record.save(path)


def load(path: str | Path, device: str = "cuda") -> World:
    record = WorldRecord.load(path)
    return World(record, device=device)


render_proxy_rgb = _render_proxy_rgb
