"""Zero-coupling bridge connecting `world.EmergentWorld` to Claude's `neural.imagine.Imaginer` + `neural.memory.Memory`.

Lets any interactive or scripted walk/sewer test run live end-to-end across BOTH teams' codebases
using ONE shared memory store (`imaginer.mem`) without either module importing the other at load time.
"""

from __future__ import annotations

import inspect
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .affordances import GroundingDinoDetector
from .emergent import EmergentInput, EmergentWorld, check_depth_quality_gate
from .telemetry import TelemetryLogger


def _filter_kwargs(fn: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """Forward only keyword arguments accepted by `fn` (stays compatible as neural API evolves)."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kw)
    return {k: v for k, v in kw.items() if k in params}


class NeuralWorldBridge:
    """Connects `world.EmergentWorld` (6-DoF, occupancy, affordances, routing) with `neural.Imaginer` & `neural.Stations`."""

    def __init__(
        self,
        spec_dir: str | Path,
        imaginer: Any,
        stations: Any | None = None,
        h: int = 704,
        w: int = 1280,
        enable_affordances: bool = True,
        affordance_device: str = "cpu",
        station_spacing_m: float = 5.0,
        telemetry_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        detector = GroundingDinoDetector(device=affordance_device) if enable_affordances else None
        shared_mem = getattr(imaginer, "mem", None)
        resolved_device = device or getattr(shared_mem, "device", "cuda")
        self.device = str(resolved_device)
        self.world = EmergentWorld.from_spec(
            spec_dir,
            device=self.device,
            memory=shared_mem,
            affordance_detector=detector,
        )
        self.imaginer = imaginer
        self.stations = stations
        self.station_spacing_m = float(station_spacing_m)
        self._station_history: list[dict[str, Any]] = []
        self.h = int(h)
        self.w = int(w)
        self.telemetry = (
            TelemetryLogger(telemetry_path, build_tag="neural_bridge_v0.3", device=self.device)
            if telemetry_path is not None
            else None
        )

    @classmethod
    def create(
        cls,
        spec_dir: str | Path,
        K: np.ndarray | None = None,
        h: int = 704,
        w: int = 1280,
        fast: bool = True,
        eye: float = 1.65,
        use_stations: bool = True,
        station_step_deg: float = 30.0,
        station_spacing_m: float = 5.0,
        enable_affordances: bool = True,
        affordance_device: str = "cpu",
        telemetry_path: str | Path | None = None,
    ) -> "NeuralWorldBridge":
        """Convenience constructor wiring `Painter(fast=True)` (Klein 4B) + `Memory()` + `Imaginer` + `Stations`."""
        from neural.imagine import Imaginer, Painter
        from neural.lift import Lifter
        from neural.memory import Memory

        mem = Memory(device="cuda")
        K_np = (
            np.asarray(K, dtype=np.float32).reshape(3, 3)
            if K is not None
            else EmergentWorld.from_spec(spec_dir, device="cuda", memory=mem).default_intrinsics(h, w)
        )
        imaginer = Imaginer(mem, K_np, h=h, w=w, painter=Painter(fast=fast), lifter=Lifter(), eye=eye)
        stations = None
        if use_stations:
            from neural.station import Stations
            stations = Stations(imaginer, step=station_step_deg)
        return cls(
            spec_dir=spec_dir,
            imaginer=imaginer,
            stations=stations,
            h=h,
            w=w,
            enable_affordances=enable_affordances,
            affordance_device=affordance_device,
            station_spacing_m=station_spacing_m,
            telemetry_path=telemetry_path,
            device="cuda",
        )

    def seed_first_keyframe(
        self,
        rgb: torch.Tensor | np.ndarray,
        depth: torch.Tensor | np.ndarray,
        K: np.ndarray,
        normal_cam: torch.Tensor | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Seed keyframe 0 (from initial image + MoGe depth) into shared neural memory and world occupancy/affordances."""
        c2w = self.world.camera_pose()
        K_np = np.asarray(K, dtype=np.float32).reshape(3, 3)
        depth_t = torch.as_tensor(depth, dtype=torch.float32, device=self.device)
        conf_t = torch.isfinite(depth_t).float()

        normal_w = None
        if normal_cam is not None:
            nc = torch.as_tensor(normal_cam, dtype=torch.float32, device=self.device)
            R = torch.from_numpy(c2w[:3, :3]).to(self.device)
            normal_w = nc @ R.T

        tick = self.world.tick_state(h=self.h, w=self.w, c2w=c2w, K=K_np)
        if hasattr(self.imaginer, "mem") and len(self.imaginer.mem.frames) == 0:
            rgb_t = torch.as_tensor(rgb, dtype=torch.uint8, device=self.device)
            add_kw = _filter_kwargs(
                self.imaginer.mem.add,
                {"prompt": tick["prompt"], "state": tick["state"], "zone_id": tick["zone_id"], "zone": tick["zone_id"]},
            )
            self.imaginer.mem.add(rgb_t, depth_t, c2w, K_np, **add_kw)

        return self.world.on_keyframe(
            {
                "id": 0,
                "rgb": rgb,
                "depth": depth_t,
                "conf": conf_t,
                "normal": normal_w,
                "c2w": c2w,
                "K": K_np,
                "state": tick["state"],
                "prompt": tick["prompt"],
            },
            add_to_memory=False,
        )

    def _ingest_new_memory_frames(
        self,
        start_idx: int,
        detect_affordances: bool = True,
        min_conf: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Crystallize collision occupancy & affordances from newly appended `mem.frames[start_idx:]`."""
        if not hasattr(self.imaginer, "mem"):
            return []
        reports: list[dict[str, Any]] = []
        frames = self.imaginer.mem.frames
        for kid in range(int(start_idx), len(frames)):
            kf = frames[kid]
            depth_t = kf.depth
            own_t = getattr(kf, "own", None)
            if own_t is not None:
                conf_t = (own_t.to(torch.bool) & torch.isfinite(depth_t)).float()
            else:
                conf_t = torch.isfinite(depth_t).float()
            rep = self.world.on_keyframe(
                {
                    "id": kid,
                    "rgb": kf.rgb,
                    "depth": depth_t,
                    "conf": conf_t,
                    "c2w": kf.c2w.detach().cpu().numpy() if isinstance(kf.c2w, torch.Tensor) else kf.c2w,
                    "K": kf.K.detach().cpu().numpy() if isinstance(kf.K, torch.Tensor) else kf.K,
                    "state": dict(getattr(kf, "state", None) or self.world.state),
                    "prompt": str(getattr(kf, "prompt", "")),
                    "trust": True,
                },
                detect_affordances=detect_affordances,
                min_conf=min_conf,
                add_to_memory=False,
                bypass_quality_gate=True,
            )
            reports.append(rep)
        return reports

    def needs_station(self, tick: dict[str, Any], min_spacing_m: float | None = None) -> bool:
        """True when current pose/zone/state has no built station within `min_spacing_m`."""
        mem_frames = getattr(getattr(self.imaginer, "mem", None), "frames", [])
        if len(mem_frames) == 0:
            return True
        spacing = self.station_spacing_m if min_spacing_m is None else float(min_spacing_m)
        eye = tick["c2w"][:3, 3]
        zid = int(tick["zone_id"])
        st_sig = tuple(sorted((str(k), str(v)) for k, v in (tick.get("state") or {}).items()))
        for rec in self._station_history:
            if rec["zone_id"] != zid or rec["state_sig"] != st_sig:
                continue
            p = rec["eye"]
            if math.dist(p, [float(eye[0]), float(eye[1]), float(eye[2])]) < spacing:
                return False
        return True

    def build_station(
        self,
        pos: list[float] | tuple[float, float, float] | None = None,
        heading_deg: float | None = None,
        photo: torch.Tensor | np.ndarray | None = None,
        yaws: list[float] | None = None,
        seed: int = 0,
        up: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None = None,
        detect_affordances: bool = True,
        **build_kw: Any,
    ) -> dict[str, Any]:
        """Build a full 360-degree (plus optional upward ring) station via `Stations.build(...)` and crystallize occupancy.

        Passes `EmergentWorld.tick_state()["prompt_station"]` (whole-surroundings static prompt), `state`,
        `zone`, `zones`, `allow_sky`, and `up` directly to `Stations.build()`, then ingests every new keyframe
        added to shared memory (`mem.frames[old_n:]`) into `SparseOccupancyField` and `AffordanceRegistry`.
        """
        if self.stations is None:
            raise RuntimeError("NeuralWorldBridge.build_station requires `stations` (pass `Stations(imaginer)` or `use_stations=True`)")

        c2w = self.world.camera_pose()
        K_np = np.asarray(getattr(self.imaginer, "K", self.world.default_intrinsics(self.h, self.w)), dtype=np.float32)
        if pos is None:
            eye_pos = tuple(float(v) for v in c2w[:3, 3])
        else:
            eye_pos = tuple(float(v) for v in pos)
        if heading_deg is None:
            fwd = c2w[:3, 2]
            heading_val = float(math.degrees(math.atan2(float(fwd[1]), float(fwd[0]))))
        else:
            heading_val = float(heading_deg)

        c2w_eval = c2w.copy()
        c2w_eval[:3, 3] = np.asarray(eye_pos, dtype=np.float32)
        tick = self.world.tick_state(h=self.h, w=self.w, c2w=c2w_eval, K=K_np)
        up_rings = tuple(tick["station_up"]) if up is None else tuple(up)

        mem = getattr(self.imaginer, "mem", None)
        old_n = len(mem.frames) if mem is not None else 0

        photo_arg = photo
        if photo is not None and not isinstance(photo, torch.Tensor):
            photo_arg = torch.as_tensor(photo, dtype=torch.uint8, device=self.device)

        call_kw = _filter_kwargs(
            self.stations.build,
            {
                "photo": photo_arg,
                "yaws": yaws,
                "seed": seed,
                "state": tick["state"],
                "zone": tick["zone_id"],
                "zones": tick["visible_zones"],
                "allow_sky": tick["allow_sky"],
                "up": up_rings,
                **build_kw,
            },
        )
        t0 = time.perf_counter()
        info = self.stations.build(eye_pos, heading_val, tick["prompt_station"], **call_kw)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        kf_reports = self._ingest_new_memory_frames(old_n, detect_affordances=detect_affordances)
        st_sig = tuple(sorted((str(k), str(v)) for k, v in tick["state"].items()))
        self._station_history.append({
            "eye": list(eye_pos),
            "heading_deg": heading_val,
            "zone_id": int(tick["zone_id"]),
            "state_sig": st_sig,
            "new_frames": len(kf_reports),
        })

        if self.telemetry is not None:
            self.telemetry.log_frame(
                h=self.h,
                w=self.w,
                input_delay_ms=None,
                frame_time_ms=elapsed_ms,
                extra={
                    "event": "station_build",
                    "new_frames": int(info.get("new", len(kf_reports))),
                    "station_s": round(float(info.get("seconds", elapsed_ms / 1000.0)), 3),
                    "hole": round(float(info.get("hole", 0.0)), 4),
                    "ghost": round(float(info.get("ghost", 0.0)), 4) if info.get("ghost") is not None else None,
                    "views_p90": round(float(info["views_p90"]), 2) if info.get("views_p90") is not None else None,
                    "memory_p90": round(float(info["memory_p90"]), 2) if info.get("memory_p90") is not None else None,
                    "zone_id": tick["zone_id"],
                    "zone_kind": tick["zone_kind"],
                    "up_rings": list(up_rings),
                    "total_voxels": len(self.world.occupancy),
                },
            )

        return {
            "station": info,
            "tick": tick,
            "kf_reports": kf_reports,
            "new_frames_ingested": len(kf_reports),
            "total_voxels": len(self.world.occupancy),
            "seconds": elapsed_ms / 1000.0,
        }

    def step_and_build_station(
        self,
        inp: EmergentInput | dict[str, Any] | None,
        dt: float = 0.25,
        seed: int = 0,
        photo: torch.Tensor | np.ndarray | None = None,
        min_spacing_m: float | None = None,
        force_build: bool = False,
        detect_affordances: bool = True,
        **build_kw: Any,
    ) -> dict[str, Any]:
        """Advance 6-DoF player with real collision, trigger `Stations.build()` when entering new space/zone/state, and render."""
        t0 = time.perf_counter()
        step_info = self.world.step(inp, dt=dt)

        trig = step_info.get("triggered_affordance")
        if (
            trig is not None
            and hasattr(self.imaginer, "mem")
            and self.world.memory is not self.imaginer.mem
            and hasattr(self.imaginer.mem, "invalidate")
        ):
            aabb = (trig["aabb_min"], trig["aabb_max"])
            self.imaginer.mem.invalidate(aabb, trig["state_key"])

        K_np = np.asarray(getattr(self.imaginer, "K", self.world.default_intrinsics(self.h, self.w)), dtype=np.float32)
        tick = self.world.tick_state(h=self.h, w=self.w, K=K_np)

        station_res = None
        if force_build or trig is not None or self.needs_station(tick, min_spacing_m=min_spacing_m):
            station_res = self.build_station(
                photo=photo,
                seed=seed,
                detect_affordances=detect_affordances,
                **build_kw,
            )

        render_kw = _filter_kwargs(
            self.imaginer.mem.render,
            {
                "allow_sky": tick["allow_sky"],
                "visible_zones": tick["visible_zones"],
                "zones": tick["visible_zones"],
                "zone_id": tick["zone_id"],
            },
        )
        rendered = self.imaginer.mem.render(tick["c2w"], K_np, self.h, self.w, tick["state"], **render_kw)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        delay_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "step": step_info,
            "tick": tick,
            "built_station": station_res is not None,
            "station_result": station_res,
            "rendered": rendered,
            "input_delay_ms": None,
            "processing_ms": delay_ms,
        }

    def step_and_imagine(
        self,
        inp: EmergentInput | dict[str, Any] | None,
        dt: float = 0.25,
        seed: int = 0,
        **imagine_kw: Any,
    ) -> dict[str, Any]:
        """Advance 6-DoF player, imagine unseen regions via `Imaginer.look()`, crystallise occupancy & affordances."""
        t0 = time.perf_counter()
        step_info = self.world.step(inp, dt=dt)

        # If EmergentWorld does NOT share imaginer.mem, mirror invalidation explicitly
        trig = step_info.get("triggered_affordance")
        if (
            trig is not None
            and hasattr(self.imaginer, "mem")
            and self.world.memory is not self.imaginer.mem
            and hasattr(self.imaginer.mem, "invalidate")
        ):
            aabb = (trig["aabb_min"], trig["aabb_max"])
            self.imaginer.mem.invalidate(aabb, trig["state_key"])

        K_np = np.asarray(getattr(self.imaginer, "K", self.world.default_intrinsics(self.h, self.w)), dtype=np.float32)
        tick = self.world.tick_state(h=self.h, w=self.w, K=K_np)

        look_extra = _filter_kwargs(
            self.imaginer.look,
            {
                "allow_sky": tick["allow_sky"],
                "zone": tick["zone_id"],
                "zone_id": tick["zone_id"],
                "visible_zones": tick["visible_zones"],
                "zones": tick["visible_zones"],
                **imagine_kw,
            },
        )
        out = self.imaginer.look(
            tick["c2w"],
            tick["prompt"],
            seed=seed,
            state=tick["state"],
            **look_extra,
        )

        kf_report = None
        quality_ok = bool(out.get("trust", True))
        quality_reason = "ok" if quality_ok else "trust=False (new shapes contradicted memory)"
        if out.get("painted"):
            if not quality_ok:
                # Per Claude's contract: when trust=False, new shapes contradicted memory and were not stored ->
                # do NOT build collision occupancy from that picture's new areas.
                kf_report = {"accepted": False, "reason": quality_reason, "kf_id": out.get("id")}
            else:
                q_ok, q_reason = check_depth_quality_gate(out.get("resid_pct"), out.get("scale"))
                quality_ok, quality_reason = q_ok, q_reason
                depth_t = out["depth"]
                conf_t = out.get("conf")
                if conf_t is None:
                    conf_t = torch.isfinite(depth_t).float()
                # Respect memory's write-once + non-ghost ownership mask so seen_empty ghost pixels never build walls
                kid = out.get("id")
                if (
                    kid is not None
                    and hasattr(self.imaginer, "mem")
                    and 0 <= int(kid) < len(self.imaginer.mem.frames)
                ):
                    own_m = self.imaginer.mem.frames[int(kid)].own
                    if own_m.shape == conf_t.shape:
                        conf_t = conf_t * own_m.to(conf_t.device, conf_t.dtype)

                normal_w = out.get("normal_world")
                if normal_w is None and out.get("normal") is not None:
                    nc = torch.as_tensor(out["normal"], dtype=torch.float32, device=self.device)
                    R = torch.from_numpy(tick["c2w"][:3, :3]).to(self.device)
                    normal_w = nc @ R.T

                kf_report = self.world.on_keyframe(
                    {
                        "id": kid,
                        "rgb": out["new"],
                        "depth": depth_t,
                        "conf": conf_t,
                        "normal": normal_w,
                        "dynamic_mask": out.get("dynamic_mask"),
                        "c2w": tick["c2w"],
                        "K": K_np,
                        "state": tick["state"],
                        "prompt": tick["prompt"],
                        "resid_pct": out.get("resid_pct"),
                        "scale": out.get("scale"),
                        "trust": True,
                    },
                    add_to_memory=False,
                    bypass_quality_gate=True,  # Imaginer already gated trust & committed to mem
                )

        render_kw = _filter_kwargs(
            self.imaginer.mem.render,
            {
                "allow_sky": tick["allow_sky"],
                "visible_zones": tick["visible_zones"],
                "zones": tick["visible_zones"],
                "zone_id": tick["zone_id"],
            },
        )
        rendered = self.imaginer.mem.render(tick["c2w"], K_np, self.h, self.w, tick["state"], **render_kw)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        delay_ms = (time.perf_counter() - t0) * 1000.0

        if self.telemetry is not None:
            self.telemetry.log_frame(
                h=self.h,
                w=self.w,
                input_delay_ms=None,
                frame_time_ms=delay_ms,
                extra={
                    "painted": bool(out.get("painted", False)),
                    "missing": round(float(out.get("missing", 0.0)), 4),
                    "unseen": round(float(out.get("unseen", 0.0)), 4),
                    "imagine_s": round(float(out.get("seconds", 0.0)), 3) if out.get("painted") else 0.0,
                    "tries": int(out.get("tries", 0)) if out.get("painted") else 0,
                    "cost": round(float(out.get("cost", 0.0)), 3) if out.get("painted") else 0.0,
                    "scale": round(float(out["scale"]), 3) if out.get("scale") is not None else None,
                    "ruler": round(float(out["ruler"]), 3) if out.get("ruler") is not None else None,
                    "resid_pct": round(float(out["resid_pct"]), 2) if out.get("resid_pct") is not None else None,
                    "p90_pct": round(float(out["p90_pct"]), 2) if out.get("p90_pct") is not None else None,
                    "ghost": round(float(out["ghost"]), 4) if out.get("ghost") is not None else None,
                    "split": round(float(out["split"]), 4) if out.get("split") is not None else None,
                    "trust": bool(out.get("trust", True)),
                    "quality_ok": quality_ok,
                    "zone_id": tick["zone_id"],
                    "zone_kind": tick["zone_kind"],
                },
            )

        return {
            "step": step_info,
            "tick": tick,
            "imagine": out,
            "quality_ok": quality_ok,
            "quality_reason": quality_reason,
            "kf_report": kf_report,
            "rendered": rendered,
            "input_delay_ms": None,
            "processing_ms": delay_ms,
        }
