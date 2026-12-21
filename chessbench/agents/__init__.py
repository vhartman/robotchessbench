"""Agents package exports for ChessBench."""

from .apex_agent import ApexBulletAgent
from .controllers import PathTrackingController, ResidualPathTrackingController, ResidualTrackingPolicy
from .base import (
    AGENT_REGISTRY,
    AsyncAgentExecutor,
    ChessAgent,
    load_external_agent,
    make_agent,
    register_agent,
)
from .estimated_agent import EstimatedStateAgent
from .magic import HumanMagicAgent, MagicAgent, SafeRandomAgent
from .never_timeout_agent import NeverTimeoutAgent
from .pick_place import SimplePickPlaceAgent
from .ponder import AsyncChessPonderer
from .time_optimal_agent import TimeOptimalPickPlaceAgent
from .vla_adapter import VLAPolicyAgent
from .vlm_harness import (
    EETargetWaypoint,
    VLMEEPoseAgent,
    VLMMoveAgent,
    VLMObservationPacket,
    build_workspace_coordinate_guide,
    parse_vlm_ee_commands,
    parse_vlm_uci_response,
)
from .vlm_providers import (
    HTTPVLMBackend,
    VLMTelemetry,
    annotate_overhead_grid,
    make_vlm_backend,
)

__all__ = [
    "AGENT_REGISTRY",
    "ApexBulletAgent",
    "AsyncAgentExecutor",
    "AsyncChessPonderer",
    "ChessAgent",
    "EETargetWaypoint",
    "EstimatedStateAgent",
    "HTTPVLMBackend",
    "HumanMagicAgent",
    "MagicAgent",
    "NeverTimeoutAgent",
    "PathTrackingController",
    "ResidualPathTrackingController",
    "ResidualTrackingPolicy",
    "SafeRandomAgent",
    "SimplePickPlaceAgent",
    "TimeOptimalPickPlaceAgent",
    "VLAPolicyAgent",
    "VLMEEPoseAgent",
    "VLMMoveAgent",
    "VLMObservationPacket",
    "VLMTelemetry",
    "annotate_overhead_grid",
    "build_workspace_coordinate_guide",
    "load_external_agent",
    "make_agent",
    "make_vlm_backend",
    "parse_vlm_ee_commands",
    "parse_vlm_uci_response",
    "register_agent",
]
