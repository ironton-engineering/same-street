"""Pluggable rate-split engine loop (`EngineSession`) wiring `EmergentWorld` to Claude's neural tiers.

Separates execution cleanly by rate (Claude + Neon agreed architecture):
- Fast tick (every frame): 6-DoF player step + `world.tick_state()` + `memory.project()` -> live renderer.
- Slow IMAGINE + CRYSTALLISE trigger (~0.3–0.5 Hz when walking): fires whenever `unseen_ratio >= threshold`
  or an affordance state (`door:*`, `hatch:*`) just changed, passing `{c2w, K, prompt, state, warped_rgb,
  coverage_mask}` to `imagine_fn`, then feeding the resulting `{rgb, depth, conf, normal, ...}` back into
  `world.on_keyframe(kf)` for emergent occupancy + affordance discovery + write-once memory storage.
- Records GOAL.md required telemetry (`TelemetryLogger`: FPS, input delay, resolution, VRAM, RAM) on every run.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .emergent import EmergentInput, EmergentWorld
from .telemetry import TelemetryLogger


class EngineSession:
    """Rate-split live/scripted session driver for `EmergentWorld` + neural callbacks."""

    def __init__(
        self,
        world: EmergentWorld,
        imagine_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        render_fn: Callable[[dict[str, Any]], torch.Tensor | np.ndarray] | None = None,
        h: int = 704,
        w: int = 1280,
        novelty_threshold: float = 0.20,
        telemetry_path: str | Path | None = None,
        build_tag: str = "emergent_v0",
    ) -> None:
        self.world = world
        self.imagine_fn = imagine_fn
        self.render_fn = render_fn
        self.h = int(h)
        self.w = int(w)
        self.novelty_threshold = float(novelty_threshold)
        self.telemetry = (
            TelemetryLogger(telemetry_path, build_tag=build_tag, device=world.device)
            if telemetry_path is not None
            else None
        )
        self._last_state_snapshot: dict[str, str] = dict(world.state)
        self.keyframes_imagined = 0

    def step_frame(
        self,
        inp: EmergentInput | dict[str, Any] | None,
        dt: float = 1.0 / 24.0,
        force_imagine: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        step_info = self.world.step(inp, dt=dt)
        view = self.world.query_view(h=self.h, w=self.w)

        state_changed = view["state"] != self._last_state_snapshot
        self._last_state_snapshot = dict(view["state"])

        imagined_kf = None
        if self.imagine_fn is not None and (
            force_imagine
            or self.world.memory_frame_count() == 0
            or state_changed
            or view["unseen_ratio"] >= self.novelty_threshold
        ):
            kf_dict = self.imagine_fn(view)
            imagined_kf = self.world.on_keyframe(kf_dict)
            self.keyframes_imagined += 1
            # Re-query projected view so this frame reflects the newly imagined keyframe
            view = self.world.query_view(h=self.h, w=self.w)

        if self.render_fn is not None:
            frame_rgb = self.render_fn(view)
        else:
            # Preview fallback: reprojected memory RGB (uint8 HxWx3 CUDA)
            frame_rgb = (view["warped_rgb"].clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        delay_ms = (time.perf_counter() - t0) * 1000.0

        if self.telemetry is not None:
            self.telemetry.log_frame(
                h=self.h,
                w=self.w,
                input_delay_ms=None,
                frame_time_ms=delay_ms,
                extra={
                    "zone_id": view["zone_id"],
                    "zone_kind": view["zone_kind"],
                    "unseen_ratio": round(view["unseen_ratio"], 4),
                    "keyframes": self.world.memory_frame_count(),
                    "voxels": len(self.world.occupancy),
                },
            )

        return {
            "rgb": frame_rgb,
            "view": view,
            "step": step_info,
            "imagined": imagined_kf,
            "input_delay_ms": None,
            "processing_ms": delay_ms,
        }

    def close(self) -> dict[str, Any] | None:
        if self.telemetry is not None:
            return self.telemetry.close()
        return None
