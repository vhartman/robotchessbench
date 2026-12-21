"""Modular MuJoCo scene generation for ChessBench."""

from .builder import BoardGeometry, BuiltScene, PieceInstance, build_chess_scene
from .end_effectors import (
    DualGripHumanEE,
    EE_REGISTRY,
    EndEffectorSpec,
    FinRayEE,
    ParallelJawEE,
    Robotiq2F85EE,
    SuctionEE,
    make_end_effector,
    register_end_effector,
)
from .pieces import (
    PIECE_SET_REGISTRY,
    BoxPieceSet,
    CylinderPieceSet,
    MeshPieceSet,
    PieceDimensions,
    PieceSet,
    SculptedPieceSet,
    make_piece_set,
    register_piece_set,
)
from .robots import (
    ROBOT_REGISTRY,
    BuiltRobotHandle,
    FrankaLikeRobot,
    RobotSpec,
    UR5eRobot,
    YaskawaGP7Robot,
    make_robot_spec,
    register_robot,
)

# Backwards-compatible alias
UR5eLikeRobot = UR5eRobot

__all__ = [
    "BoardGeometry",
    "BuiltScene",
    "PieceInstance",
    "build_chess_scene",
    "EE_REGISTRY",
    "EndEffectorSpec",
    "Robotiq2F85EE",
    "FinRayEE",
    "ParallelJawEE",
    "DualGripHumanEE",
    "SuctionEE",
    "make_end_effector",
    "register_end_effector",
    "PIECE_SET_REGISTRY",
    "BoxPieceSet",
    "CylinderPieceSet",
    "MeshPieceSet",
    "PieceDimensions",
    "PieceSet",
    "SculptedPieceSet",
    "make_piece_set",
    "register_piece_set",
    "ROBOT_REGISTRY",
    "BuiltRobotHandle",
    "FrankaLikeRobot",
    "RobotSpec",
    "UR5eLikeRobot",
    "make_robot_spec",
    "register_robot",
]
