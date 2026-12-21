"""ChessBench: Over-the-board robotic bullet chess benchmark in MuJoCo."""

from __future__ import annotations

import os

# Automatically select headless EGL backend when running without a live desktop display
if not os.environ.get("MUJOCO_GL"):
    if (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")) or (
        not os.environ.get("XDG_RUNTIME_DIR")
    ):
        os.environ["MUJOCO_GL"] = "egl"

from .agents import (
    ApexBulletAgent,
    AsyncAgentExecutor,
    AsyncChessPonderer,
    ChessAgent,
    EETargetWaypoint,
    EstimatedStateAgent,
    HumanMagicAgent,
    MagicAgent,
    NeverTimeoutAgent,
    SafeRandomAgent,
    SimplePickPlaceAgent,
    TimeOptimalPickPlaceAgent,
    VLAPolicyAgent,
    VLMEEPoseAgent,
    VLMMoveAgent,
    VLMObservationPacket,
    make_agent,
    parse_vlm_ee_commands,
    parse_vlm_uci_response,
    register_agent,
)
from .benchmark import EloTracker, GameResult, run_game, run_tournament
from .config import (
    BoardConfig,
    Color,
    DynamicsRealismConfig,
    GameConfig,
    ObservationConfig,
    PieceType,
    RandomizationConfig,
    RobotSetupConfig,
    TimeControl,
)
from .env import (
    ChessBenchEnv,
    DualObservation,
    Observation,
    RobotAction,
    SapienChessBenchEnv,
    StepResult,
    make_board,
)
from .perception import EstimatedBoardState, NoisyGTStateEstimator, RGBDBoardStateEstimator

__version__ = "0.1.0"

__all__ = [
    "ApexBulletAgent",
    "AsyncAgentExecutor",
    "BoardConfig",
    "ChessAgent",
    "ChessBenchEnv",
    "Color",
    "DualObservation",
    "DynamicsRealismConfig",
    "EETargetWaypoint",
    "EloTracker",
    "EstimatedBoardState",
    "EstimatedStateAgent",
    "GameConfig",
    "GameResult",
    "HumanMagicAgent",
    "MagicAgent",
    "NeverTimeoutAgent",
    "NoisyGTStateEstimator",
    "Observation",
    "ObservationConfig",
    "PieceType",
    "RGBDBoardStateEstimator",
    "RandomizationConfig",
    "RobotAction",
    "RobotSetupConfig",
    "SafeRandomAgent",
    "SimplePickPlaceAgent",
    "StepResult",
    "TimeControl",
    "TimeOptimalPickPlaceAgent",
    "VLAPolicyAgent",
    "VLMEEPoseAgent",
    "VLMMoveAgent",
    "VLMObservationPacket",
    "make_agent",
    "make_board",
    "parse_vlm_ee_commands",
    "parse_vlm_uci_response",
    "register_agent",
    "run_game",
    "run_tournament",
]
