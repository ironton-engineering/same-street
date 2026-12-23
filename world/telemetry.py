"""Lightweight performance telemetry logger required by GOAL.md on every build.

Logs frame rate, input-to-frame delay, resolution, GPU video memory (MB), and system RAM (MB)
to JSONL plus an aggregated summary report. Python 3.10+ compatible, zero extra dependencies.
"""

from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import torch


def _system_rss_mb() -> float:
    """Current process resident set size in MiB on Linux."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    # Fallback to ru_maxrss (KiB on Linux)
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _vram_stats_mb(device: str | torch.device = "cuda") -> tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    dev = torch.device(device)
    alloc = float(torch.cuda.memory_allocated(dev)) / (1024.0 * 1024.0)
    peak = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    return alloc, peak


class TelemetryLogger:
    """Records per-frame FPS, input delay, resolution, VRAM, and system RAM to JSONL."""

    def __init__(
        self,
        out_path: str | Path,
        build_tag: str = "emergent_v0",
        device: str = "cuda",
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.build_tag = build_tag
        self.device = device
        self._records: list[dict[str, Any]] = []
        self._last_t: float | None = None
        self._fh = self.out_path.open("w", encoding="utf-8")

    def log_frame(
        self,
        h: int,
        w: int,
        input_delay_ms: float,
        frame_time_ms: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.perf_counter()
        if frame_time_ms is None:
            if self._last_t is None:
                frame_time_ms = input_delay_ms
            else:
                frame_time_ms = (now - self._last_t) * 1000.0
        self._last_t = now

        fps = 1000.0 / max(frame_time_ms, 1e-3)
        vram_mb, vram_peak_mb = _vram_stats_mb(self.device)
        ram_mb = _system_rss_mb()

        rec: dict[str, Any] = {
            "build": self.build_tag,
            "frame_idx": len(self._records),
            "resolution": [int(w), int(h)],
            "fps": round(fps, 2),
            "frame_time_ms": round(float(frame_time_ms), 3),
            "input_delay_ms": round(float(input_delay_ms), 3),
            "vram_alloc_mb": round(vram_mb, 1),
            "vram_peak_mb": round(vram_peak_mb, 1),
            "system_ram_mb": round(ram_mb, 1),
        }
        if extra:
            rec.update(extra)
        self._records.append(rec)
        self._fh.write(json.dumps(rec) + "\n")
        return rec

    def summary(self) -> dict[str, Any]:
        if not self._records:
            return {"build": self.build_tag, "frames": 0}
        fps_vals = [r["fps"] for r in self._records]
        lat_vals = [r["input_delay_ms"] for r in self._records]
        ft_vals = [r["frame_time_ms"] for r in self._records]
        vram_peak = max(r["vram_peak_mb"] for r in self._records)
        ram_peak = max(r["system_ram_mb"] for r in self._records)
        return {
            "build": self.build_tag,
            "frames": len(self._records),
            "resolution": self._records[-1]["resolution"],
            "fps_mean": round(sum(fps_vals) / len(fps_vals), 2),
            "frame_time_ms_mean": round(sum(ft_vals) / len(ft_vals), 3),
            "input_delay_ms_mean": round(sum(lat_vals) / len(lat_vals), 3),
            "input_delay_ms_p95": round(sorted(lat_vals)[int(0.95 * (len(lat_vals) - 1))], 3),
            "vram_peak_mb": round(vram_peak, 1),
            "system_ram_peak_mb": round(ram_peak, 1),
        }

    def close(self) -> dict[str, Any]:
        self._fh.flush()
        self._fh.close()
        summ = self.summary()
        summary_path = self.out_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summ, indent=2), encoding="utf-8")
        return summ
