"""Observation, Action (joint & Cartesian VLA), and StepResult types for ChessBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import numpy as np

from chessbench.chess_core import ChessOutcome, Move
from chessbench.config import Color, PieceType


class ActionMode(str, Enum):
    HOLD = "hold"                     # Hold current joint targets & gripper command
    JOINT_POS = "joint_pos"           # Target arm joint positions (rad) + gripper [0..1]
    JOINT_DELTA = "joint_delta"       # Delta from current measured arm qpos (rad) + gripper [0..1]
    JOINT_IMPEDANCE = "joint_impedance" # Native 500 Hz impedance: tau = tau_ff + kp*(q_des - q) + kv*(qd_des - qd)
    JOINT_TORQUE = "joint_torque"     # Direct 500 Hz joint torques (N*m) + gripper [0..1]
    EE_POSE = "ee_pose"               # Target Cartesian EE pose (pos xyz + optional quat wxyz) + gripper [0..1]
    EE_DELTA = "ee_delta"             # Delta Cartesian EE pose (dx,dy,dz, drx,dry,drz) + gripper [0..1] (VLA standard!)
    MAGIC_MOVE = "magic_move"         # Privileged reference opponent move (only allowed when enabled in GameConfig)


ReferenceFrame = Literal["world", "base"]


@dataclass
class RobotAction:
    """Flexible robot control command supporting classical joint control AND VLA Cartesian actions.

    `gripper`: normalized scalar in `[0.0, 1.0]` where `0.0` = open / suction off,
    and `1.0` = closed / suction on. If `None`, keeps previous gripper state.
    """

    mode: ActionMode = ActionMode.HOLD
    arm_target: Optional[np.ndarray] = None
    arm_vel_target: Optional[np.ndarray] = None  # Desired joint velocity (rad/s) for JOINT_IMPEDANCE
    arm_torque_ff: Optional[np.ndarray] = None   # Feedforward / direct joint torque (N*m)
    arm_kp: Optional[np.ndarray] = None          # Optional per-joint stiffness override (N*m/rad)
    arm_kv: Optional[np.ndarray] = None          # Optional per-joint damping override (N*m*s/rad)
    ee_pos: Optional[np.ndarray] = None
    ee_quat: Optional[np.ndarray] = None      # (w, x, y, z)
    ee_rot_delta: Optional[np.ndarray] = None # (drx, dry, drz) axis-angle / small euler rad
    gripper: Optional[float] = None
    aux_gripper: Optional[float] = None       # Optional 2nd finger-zone command for `dual_grip` human capture
    frame: ReferenceFrame = "world"
    magic_uci: Optional[str] = None
    think_time_sec: float = 0.0

    @classmethod
    def hold(cls, gripper: Optional[float] = None, aux_gripper: Optional[float] = None) -> "RobotAction":
        return cls(mode=ActionMode.HOLD, gripper=gripper, aux_gripper=aux_gripper)

    @classmethod
    def joint_pos(
        cls,
        q: Sequence[float],
        gripper: Optional[float] = None,
        aux_gripper: Optional[float] = None,
    ) -> "RobotAction":
        return cls(
            mode=ActionMode.JOINT_POS,
            arm_target=np.asarray(q, dtype=np.float64),
            gripper=gripper,
            aux_gripper=aux_gripper,
        )

    @classmethod
    def joint_delta(
        cls,
        dq: Sequence[float],
        gripper: Optional[float] = None,
        aux_gripper: Optional[float] = None,
    ) -> "RobotAction":
        return cls(
            mode=ActionMode.JOINT_DELTA,
            arm_target=np.asarray(dq, dtype=np.float64),
            gripper=gripper,
            aux_gripper=aux_gripper,
        )

    @classmethod
    def joint_impedance(
        cls,
        q_des: Sequence[float],
        qd_des: Optional[Sequence[float]] = None,
        tau_ff: Optional[Sequence[float]] = None,
        kp: Optional[Sequence[float]] = None,
        kv: Optional[Sequence[float]] = None,
        gripper: Optional[float] = None,
        aux_gripper: Optional[float] = None,
    ) -> "RobotAction":
        """Native 500 Hz joint impedance command: `tau = tau_ff + kp*(q_des - q) + kv*(qd_des - qd)`."""
        return cls(
            mode=ActionMode.JOINT_IMPEDANCE,
            arm_target=np.asarray(q_des, dtype=np.float64),
            arm_vel_target=np.asarray(qd_des, dtype=np.float64) if qd_des is not None else None,
            arm_torque_ff=np.asarray(tau_ff, dtype=np.float64) if tau_ff is not None else None,
            arm_kp=np.asarray(kp, dtype=np.float64) if kp is not None else None,
            arm_kv=np.asarray(kv, dtype=np.float64) if kv is not None else None,
            gripper=gripper,
            aux_gripper=aux_gripper,
        )

    @classmethod
    def joint_torque(
        cls,
        tau: Sequence[float],
        gripper: Optional[float] = None,
        aux_gripper: Optional[float] = None,
    ) -> "RobotAction":
        """Direct 500 Hz joint torque command (N*m)."""
        return cls(
            mode=ActionMode.JOINT_TORQUE,
            arm_torque_ff=np.asarray(tau, dtype=np.float64),
            gripper=gripper,
            aux_gripper=aux_gripper,
        )

    @classmethod
    def ee_pose(
        cls,
        pos: Sequence[float],
        quat: Optional[Sequence[float]] = None,
        gripper: Optional[float] = None,
        frame: ReferenceFrame = "world",
        aux_gripper: Optional[float] = None,
    ) -> "RobotAction":
        return cls(
            mode=ActionMode.EE_POSE,
            ee_pos=np.asarray(pos, dtype=np.float64),
            ee_quat=np.asarray(quat, dtype=np.float64) if quat is not None else None,
            gripper=gripper,
            aux_gripper=aux_gripper,
            frame=frame,
        )

    @classmethod
    def ee_delta(
        cls,
        dpos: Sequence[float],
        drot: Optional[Sequence[float]] = None,
        gripper: Optional[float] = None,
        frame: ReferenceFrame = "base",
    ) -> "RobotAction":
        return cls(
            mode=ActionMode.EE_DELTA,
            ee_pos=np.asarray(dpos, dtype=np.float64),
            ee_rot_delta=np.asarray(drot, dtype=np.float64) if drot is not None else np.zeros(3),
            gripper=gripper,
            frame=frame,
        )

    @classmethod
    def from_vla_vector(
        cls,
        vec: Sequence[float],
        action_type: Literal["ee_delta", "ee_pose", "joint_pos", "joint_delta"] = "ee_delta",
        frame: ReferenceFrame = "base",
    ) -> "RobotAction":
        """Parse a flat 1D numpy/tensor vector emitted by a VLA / RL policy.

        - `ee_delta`: 7D `[dx, dy, dz, drx, dry, drz, gripper]` (or 4D `[dx, dy, dz, gripper]`)
        - `ee_pose`:  8D `[x, y, z, qw, qx, qy, qz, gripper]` (or 4D `[x, y, z, gripper]` top-down)
        - `joint_pos` / `joint_delta`: `(dof + 1,)` `[q_1, ..., q_dof, gripper]`
        """
        arr = np.asarray(vec, dtype=np.float64).ravel()
        grip = float(np.clip(arr[-1], 0.0, 1.0))
        if action_type == "ee_delta":
            if arr.shape[0] == 4:
                return cls.ee_delta(arr[:3], np.zeros(3), gripper=grip, frame=frame)
            if arr.shape[0] == 7:
                return cls.ee_delta(arr[:3], arr[3:6], gripper=grip, frame=frame)
            raise ValueError(f"Expected 4D or 7D vector for ee_delta, got shape {arr.shape}")
        if action_type == "ee_pose":
            if arr.shape[0] == 4:
                return cls.ee_pose(arr[:3], quat=None, gripper=grip, frame=frame)
            if arr.shape[0] == 8:
                return cls.ee_pose(arr[:3], quat=arr[3:7], gripper=grip, frame=frame)
            raise ValueError(f"Expected 4D or 8D vector for ee_pose, got shape {arr.shape}")
        if action_type == "joint_pos":
            return cls.joint_pos(arr[:-1], gripper=grip)
        if action_type == "joint_delta":
            return cls.joint_delta(arr[:-1], gripper=grip)
        raise ValueError(f"Unknown VLA action_type: {action_type!r}")

    @classmethod
    def magic_move(cls, uci: str, think_time_sec: float = 0.0) -> "RobotAction":
        return cls(mode=ActionMode.MAGIC_MOVE, magic_uci=uci, think_time_sec=max(0.0, float(think_time_sec)))


@dataclass
class ClockObs:
    """Chess clock state visible to all agents."""

    white_time_sec: float
    black_time_sec: float
    active_color: Color
    white_button_travel: float
    black_button_travel: float
    white_illegal_presses: int = 0
    black_illegal_presses: int = 0
    white_off_turn_violations: int = 0
    black_off_turn_violations: int = 0
    last_rejection_reason: Optional[str] = None

    def time_left(self, color: Color) -> float:
        return self.white_time_sec if color == Color.WHITE else self.black_time_sec


@dataclass
class RobotObs:
    """Proprioceptive state of a robot manipulator (always available, just like real robot encoders)."""

    qpos: np.ndarray          # (dof,) rad
    qvel: np.ndarray          # (dof,) rad/s
    ee_pos_world: np.ndarray  # (3,) m
    ee_quat_world: np.ndarray # (4,) wxyz
    ee_pos_base: np.ndarray   # (3,) m in robot's own base frame (+X forward across board!)
    ee_quat_base: np.ndarray  # (4,) wxyz in robot's own base frame
    gripper_closed: float     # 0.0 = open, 1.0 = closed
    suction_attached: bool
    base_pos_world: np.ndarray
    base_yaw_world: float
    aux_gripper_closed: float = 1.0  # Secondary palm-pocket gripper state (`dual_grip`)
    gripper_opening_m: float = 0.0   # Measured physical jaw aperture (m) from finger slide encoders
    # Realistic 6-axis wrist F/T load cell (gravity-tared external contact wrench) & finger-pad tactile sensors
    wrist_force_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))   # (3,) N
    wrist_torque_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))  # (3,) N*m at TCP
    left_pad_force_n: float = 0.0    # Left finger-pad normal contact force (N)
    right_pad_force_n: float = 0.0   # Right finger-pad normal contact force (N)
    pad_shear_force_n: float = 0.0   # Combined finger-pad tangential shear force (N)
    peak_wrist_force_n: float = 0.0  # Peak external wrist force magnitude (N) across 500 Hz substeps of last tick


@dataclass
class PieceStateObs:
    """Continuous + discretized state of one physical chess piece (privileged state)."""

    body_name: str
    color: Color
    piece_type: PieceType
    pos: np.ndarray           # (3,) base XYZ in world frame
    grasp_pos: np.ndarray     # (3,) recommended grasp center XYZ in world frame
    height: float             # Full piece height (m)
    radius: float             # Nominal piece radius (m)
    quat: np.ndarray          # (4,) wxyz
    lin_vel: np.ndarray       # (3,) m/s
    tilt_rad: float           # Angle between piece +Z and world +Z
    is_upright: bool
    is_off_board: bool
    square: Optional[int]     # 0..63 if centered within a board square, else None
    square_offset_m: float
    crown_radius: float = 0.0        # Max upper overhang radius (for flared Staunton crowns/snouts)
    waist_radius: float = 0.0        # Pinch-zone half-width at `grasp_pos`
    asymmetric_snout: bool = False   # True for 3D Staunton Knight (+X snout, ±Y flat cheeks)


@dataclass
class PrivilegedBoardObs:
    """Privileged continuous & discrete board state (omitted in pure pixel mode!)."""

    fen: str
    turn_start_fen: str
    legal_moves_uci: Tuple[str, ...]
    move_history_uci: Tuple[str, ...]
    pieces: Tuple[PieceStateObs, ...]
    observed_grid: Tuple[Optional[str], ...]  # Current physical 64-square grid ('P'..'k' or None)
    displaced_pieces: Tuple[str, ...]         # Names of pieces currently knocked over or straddling squares
    board_top_z: float
    square_size: float
    my_clock_button_pos: np.ndarray
    my_next_capture_slot_pos: np.ndarray


@dataclass
class EnvInfo:
    """Static scene metadata passed to `agent.setup(color, env_info)` before the game begins."""

    robot_type: str
    ee_type: str
    arm_dof: int
    home_qpos: np.ndarray
    base_pos: np.ndarray
    base_yaw: float
    board_top_z: float
    square_size: float
    my_clock_button_pos: np.ndarray
    capture_slots: np.ndarray  # (16, 3) deterministic capture tray slot coordinates
    control_dt: float
    time_control_base_sec: float
    time_control_increment_sec: float
    off_turn_mode: str = "locked"
    safe_zone_xy_margin: float = 0.245  # Keep |x| > 0.245 or |y| > 0.245 on own side during opponent turn
    max_joint_vel: Optional[np.ndarray] = None
    max_joint_acc: Optional[np.ndarray] = None
    actuator_kp: Optional[np.ndarray] = None
    actuator_kv: Optional[np.ndarray] = None
    piece_style: str = "cylinder"
    mesh_dir: Optional[str] = None
    piece_scale: float = 1.0
    starting_fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    # Static hand-eye factory calibration of the eye-in-hand wrist camera relative to `ee_site` (zero GT!)
    wrist_cam_rel_pos: Optional[np.ndarray] = None  # (3,) m in `ee_site` frame
    wrist_cam_rel_rot: Optional[np.ndarray] = None  # (3, 3) R_{ee_site -> wrist_cam}
    wrist_cam_fovy: float = 62.0


@dataclass
class Observation:
    """Observation delivered to an agent at every control step."""

    player_color: Color
    turn: Color
    is_my_turn: bool
    sim_time: float
    step_count: int
    clock: ClockObs
    proprio: Optional[RobotObs]
    opponent_proprio: Optional[RobotObs] = None
    privileged: Optional[PrivilegedBoardObs] = None
    images: Dict[str, np.ndarray] = field(default_factory=dict)
    depths: Dict[str, np.ndarray] = field(default_factory=dict)
    language_instruction: str = ""

    def to_vla_dict(self) -> Dict[str, Any]:
        """Standardized dictionary format ready for OpenVLA / pi0 / LeRobot / PyTorch policies."""
        d: Dict[str, Any] = {
            "images": self.images,
            "depths": self.depths,
            "language_instruction": self.language_instruction,
            "is_my_turn": self.is_my_turn,
            "player_color": self.player_color.value,
            "time_left_sec": self.clock.time_left(self.player_color),
            "opponent_time_left_sec": self.clock.time_left(self.player_color.opponent),
            "last_clock_rejection": self.clock.last_rejection_reason,
        }
        if self.proprio is not None:
            d["proprio"] = {
                "qpos": self.proprio.qpos,
                "qvel": self.proprio.qvel,
                "ee_pos_base": self.proprio.ee_pos_base,
                "ee_quat_base": self.proprio.ee_quat_base,
                "ee_pos_world": self.proprio.ee_pos_world,
                "ee_quat_world": self.proprio.ee_quat_world,
                "gripper": np.array([self.proprio.gripper_closed], dtype=np.float64),
                # Common 8D state vector [ee_pos_base(3), ee_quat_base(4), gripper(1)]
                "state_ee_base": np.concatenate([
                    self.proprio.ee_pos_base,
                    self.proprio.ee_quat_base,
                    [self.proprio.gripper_closed],
                ]),
            }
        if self.privileged is not None:
            d["fen"] = self.privileged.fen
            d["legal_moves_uci"] = self.privileged.legal_moves_uci
        return d


@dataclass
class TurnValidationResult:
    """Diagnostic result when evaluating whether the physical board represents a valid move."""

    is_valid: bool
    matched_move: Optional[Move] = None
    observed_grid: Tuple[Optional[str], ...] = ()
    displaced_pieces: Tuple[str, ...] = ()
    error_reason: Optional[str] = None


@dataclass
class StepResult:
    """Result returned by `env.step([white_action, black_action])`."""

    done: bool
    outcome: Optional[ChessOutcome] = None
    move_committed: Optional[Move] = None
    mover: Optional[Color] = None
    clock_rejected_reason: Optional[str] = None
    info: Dict[str, Any] = field(default_factory=dict)
