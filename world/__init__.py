"""Same Street neural game engine — Neural-World-First emergent runtime + comparator stub."""

from .affordances import Affordance, AffordanceRegistry, GroundingDinoDetector
from .context_router import ContextRouter, StreetGraph
from .depth_collider import InteractiveEdit, SparseOccupancyField
from .emergent import EmergentInput, EmergentWorld, check_depth_quality_gate
from .emergent_projector import EmergentMemoryProjector
from .engine import PlayerInput, World, load, render_proxy_rgb
from .live_bridge import NeuralWorldBridge
from .p2_verifier import P2Sighting, P2Verifier
from .runner import EngineSession
from .schema import WorldRecord, load_class_table
from .telemetry import TelemetryLogger

__all__ = [
    "EmergentWorld",
    "EmergentInput",
    "EmergentMemoryProjector",
    "SparseOccupancyField",
    "InteractiveEdit",
    "ContextRouter",
    "StreetGraph",
    "Affordance",
    "AffordanceRegistry",
    "GroundingDinoDetector",
    "EngineSession",
    "NeuralWorldBridge",
    "P2Sighting",
    "P2Verifier",
    "TelemetryLogger",
    # Comparator / ablation stub runtime
    "World",
    "PlayerInput",
    "WorldRecord",
    "load",
    "load_class_table",
    "render_proxy_rgb",
]
