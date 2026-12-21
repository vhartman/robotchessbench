"""Configuration dataclasses for ChessBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Literal, Optional, Tuple


class Color(str, Enum):
    WHITE = "white"
    BLACK = "black"

    @property
    def opponent(self) -> "Color":
        return Color.BLACK if self == Color.WHITE else Color.WHITE


class PieceType(str, Enum):
    PAWN = "P"
    KNIGHT = "N"
    BISHOP = "B"
    ROOK = "R"
    QUEEN = "Q"
    KING = "K"


PieceStyle = Literal["cylinder", "box", "sculpted", "staunton", "mesh"]
EndEffectorType = Literal["robotiq", "finray", "parallel_jaw", "suction", "dual_grip"]
RobotType = Literal["fanuc", "openarm", "agilus", "scara", "yaskawa", "ur5e", "franka", "custom"]
ObsMode = Literal["privileged", "state", "pixels", "both"]
ComputeTimeMode = Literal["sim_only", "charged_sync", "realtime_async"]
OffTurnMode = Literal["locked", "safe_zone", "unrestricted"]
SimBackend = Literal["mujoco", "sapien"]


@dataclass
class TimeControl:
    """Chess clock time control settings (in seconds)."""

    base_time_sec: float = 60.0
    increment_sec: float = 0.0
    name: str = "bullet_1+0"

    @classmethod
    def from_string(cls, spec: str) -> "TimeControl":
        """Parse time controls like '60+0', '1m+1s', 'bullet', 'blitz', '30+0'."""
        presets = {
            "hyperbullet": cls(15.0, 0.0, "hyperbullet_15+0"),
            "ultra": cls(30.0, 0.0, "ultrabullet_30+0"),
            "bullet": cls(60.0, 0.0, "bullet_60+0"),
            "bullet_inc": cls(60.0, 1.0, "bullet_60+1"),
            "bullet_2+1": cls(120.0, 1.0, "bullet_120+1"),
            "blitz": cls(180.0, 0.0, "blitz_180+0"),
            "blitz_3+2": cls(180.0, 2.0, "blitz_180+2"),
            "rapid": cls(600.0, 0.0, "rapid_600+0"),
        }
        key = spec.strip().lower()
        if key in presets:
            return presets[key]
        if "+" in key:
            base_s, inc_s = key.split("+", 1)
            base_val = float(base_s.rstrip("s"))
            inc_val = float(inc_s.rstrip("s"))
            return cls(base_val, inc_val, f"custom_{spec}")
        val = float(key.rstrip("s"))
        return cls(val, 0.0, f"custom_{val:.0f}+0")


@dataclass
class BoardConfig:
    """Physical chess board and piece geometry parameters (meters)."""

    square_size: float = 0.050          # 5.0 cm tournament square
    board_thickness: float = 0.020      # Top of board is at z = 0.020 m
    border_width: float = 0.025         # Wooden rim around the 8x8 grid
    piece_style: PieceStyle = "cylinder"
    mesh_dir: Optional[str] = None      # Directory with STL/OBJ files when piece_style == "mesh"
    piece_scale: float = 1.0
    show_piece_emblems: bool = False    # Keep pieces realistic (no colored crown dots) by default!
    use_convex_mesh_collisions: bool = True  # Use V-HACD multi-convex mesh hulls on Staunton/mesh pieces
    # Validation tolerances when pressing the chess clock:
    square_tolerance_ratio: float = 0.46   # Max XY offset from square center as fraction of square_size
    max_tilt_rad: float = 0.40             # ~23 deg max tilt before a piece counts as knocked over
    max_velocity_mps: float = 0.12         # Pieces must have settled (not flying!) when clock is hit


@dataclass
class RobotSetupConfig:
    """Configuration for one player's physical manipulator."""

    robot_type: RobotType = "agilus"
    ee_type: EndEffectorType = "robotiq"
    custom_mjcf_path: Optional[str] = None
    enabled: bool = True  # Can set False if a slot is strictly a MagicAgent and no arm is desired
    # Optional pedestal mount offset `(dx_world_toward_clock, dy_closer_to_board, dz_elevation_m)`
    base_offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional virtual actuator scaling for hardware speed/acceleration Pareto studies (`1.0` = catalog spec)
    vel_scale: float = 1.0
    accel_scale: float = 1.0


@dataclass
class ObservationConfig:
    """Per-agent observation configuration so two agents can use different modalities."""

    mode: ObsMode = "privileged"
    cameras: Tuple[str, ...] = ("overhead", "wrist")
    image_size: Tuple[int, int] = (256, 256)  # (height, width)
    include_depth: bool = False


@dataclass
class RandomizationConfig:
    """Visual, surroundings, camera-extrinsics, and RGB-D sensor domain randomization."""

    enabled: bool = False
    randomize_lighting: bool = True
    randomize_textures: bool = True
    randomize_piece_colors: bool = True
    randomize_clutter: bool = True
    num_clutter_objects: int = 8
    # Realistic hand-eye camera mount jitter (applied to overhead camera in MuJoCo)
    camera_pos_jitter_m: float = 0.008
    camera_rot_jitter_deg: float = 1.0
    camera_fovy_jitter_deg: float = 1.2
    # Realistic RGB-D camera sensor noise (applied to agent pixel/depth observations)
    rgb_noise_std: float = 4.5
    exposure_jitter: float = 0.22
    white_balance_jitter: float = 0.10
    depth_noise_std_m: float = 0.0015
    depth_dropout_prob: float = 0.012

    @classmethod
    def preset(cls, level: str) -> "RandomizationConfig":
        """Create a domain randomization preset: 'off' | 'mild' | 'medium' | 'hard'."""
        lvl = str(level or "off").strip().lower()
        if lvl in ("off", "none", "false", "0"):
            return cls(enabled=False)
        if lvl == "mild":
            return cls(
                enabled=True,
                num_clutter_objects=5,
                camera_pos_jitter_m=0.004,
                camera_rot_jitter_deg=0.5,
                camera_fovy_jitter_deg=0.6,
                rgb_noise_std=2.5,
                exposure_jitter=0.14,
                white_balance_jitter=0.06,
                depth_noise_std_m=0.0008,
                depth_dropout_prob=0.005,
            )
        if lvl == "hard":
            return cls(
                enabled=True,
                num_clutter_objects=12,
                camera_pos_jitter_m=0.014,
                camera_rot_jitter_deg=1.6,
                camera_fovy_jitter_deg=2.0,
                rgb_noise_std=7.5,
                exposure_jitter=0.32,
                white_balance_jitter=0.15,
                depth_noise_std_m=0.0025,
                depth_dropout_prob=0.025,
            )
        # Default: 'medium'
        return cls(enabled=True)


# Per-robot baseline low-level servo hardware timing: (bus_delay_sec, bus_jitter_sec, filter_tau_sec).
# Reflects real robot cabinets (EtherCAT / Stream Motion / FRI vs Ethernet FCI/RTDE vs CAN/USB).
ROBOT_SERVO_PROFILES: Dict[str, Tuple[float, float, float]] = {
    "fanuc": (0.005, 0.0012, 0.004),
    "agilus": (0.005, 0.0012, 0.004),
    "scara": (0.004, 0.0010, 0.003),
    "yaskawa": (0.006, 0.0015, 0.005),
    "franka": (0.007, 0.0018, 0.006),
    "ur5e": (0.008, 0.0020, 0.006),
    "openarm": (0.010, 0.0025, 0.008),
    "simple_6dof": (0.007, 0.0018, 0.005),
    "custom": (0.008, 0.0020, 0.006),
}


@dataclass
class DynamicsRealismConfig:
    """Real-world robot dynamics mismatch, separated servo/perception latency, contact friction, and sensor noise.

    Separates:
      1. Low-level servo bus transport delay + tight jitter + 500 Hz cabinet setpoint filter
         (robot-specific defaults via `ROBOT_SERVO_PROFILES`, randomized ±20% per game).
      2. High-level perception / board observation latency (`obs_delay_sec ± obs_delay_jitter_sec`).
      3. Rigid-body inertia, joint damping, actuator gain, piece friction/COM, and encoder/F-T/tactile noise.
    """

    enabled: bool = False
    # Legacy coarse control-tick delay fields (preserved for backwards compat & `realistic_servo_model=False`)
    action_delay_steps: int = 1
    action_delay_jitter_sec: float = 0.012
    # Realistic separated robot-aware low-level servo & high-level perception latency model
    realistic_servo_model: bool = True
    servo_delay_scale: float = 1.5                # Scales ROBOT_SERVO_PROFILES (mild=1.0, medium=1.5, hard=2.2)
    servo_delay_sec: Optional[float] = None       # Optional explicit low-level bus delay override (s)
    servo_delay_jitter_sec: Optional[float] = None  # Optional explicit low-level bus jitter override (±s)
    servo_filter_tau_sec: Optional[float] = None  # Optional 500 Hz cabinet setpoint smoother tau override (s)
    obs_delay_sec: float = 0.024                  # High-level board/camera observation latency (s)
    obs_delay_jitter_sec: float = 0.008           # ±s high-level observation jitter (s)
    robot_mass_jitter: float = 0.15               # ±% link mass & inertia mismatch vs nominal IK/ID model
    joint_damping_jitter: float = 0.20            # ±% joint friction/damping & armature mismatch
    actuator_gain_jitter: float = 0.12            # ±% actuator PD kp/kv gain mismatch
    piece_friction_range: Tuple[float, float] = (0.28, 0.58)  # Per-piece stochastic sliding friction
    piece_torsional_friction_range: Tuple[float, float] = (0.012, 0.045)  # Per-piece torsional (spin) friction
    piece_rolling_friction_range: Tuple[float, float] = (0.004, 0.018)    # Per-piece rolling friction
    board_friction_range: Tuple[float, float] = (0.45, 0.95)              # Board surface friction (glossy -> matte)
    finger_friction_scale_range: Tuple[float, float] = (0.76, 1.22)       # Gripper pad friction scale (aged -> fresh silicone)
    contact_solref_timeconst_range: Tuple[float, float] = (0.005, 0.013)  # Contact compliance/stiffness timeconst (s)
    contact_solref_dampratio_range: Tuple[float, float] = (0.82, 1.35)    # Contact damping ratio (<1.0 = physical bounce)
    contact_restitution_range: Tuple[float, float] = (0.01, 0.14)         # PhysX 5 contact restitution coefficient
    finger_stiffness_jitter: float = 0.20                                 # ±% passive FinRay flex & gripper force-limit jitter
    piece_mass_jitter: float = 0.15               # ±% chess piece mass variation
    piece_com_jitter_m: float = 0.0012            # ±m horizontal COM imperfection per piece
    joint_pos_noise_std_rad: float = 0.0015       # Joint encoder Gaussian noise (rad)
    joint_vel_noise_std_rad: float = 0.030        # Joint velocity estimator noise (rad/s)
    ft_force_noise_std_n: float = 0.12            # 6-axis wrist F/T force noise (N)
    ft_torque_noise_std_nm: float = 0.008         # 6-axis wrist F/T torque noise (N*m)
    pad_force_noise_std_n: float = 0.08           # Finger-pad tactile normal/shear force noise (N)

    def resolve_robot_servo(self, robot_type: str, control_dt: float = 0.020) -> Tuple[float, float, float]:
        """Return `(bus_delay_sec, bus_jitter_sec, filter_tau_sec)` for a specific robot hardware class."""
        if not self.enabled:
            return (0.0, 0.0, 0.0)
        if not self.realistic_servo_model:
            return (
                max(0.0, float(self.action_delay_steps) * float(control_dt)),
                max(0.0, float(self.action_delay_jitter_sec)),
                max(0.0, float(self.servo_filter_tau_sec or 0.0)),
            )
        p_del, p_jit, p_tau = ROBOT_SERVO_PROFILES.get(str(robot_type).lower(), (0.007, 0.0018, 0.005))
        sc = max(0.0, float(self.servo_delay_scale))
        del_s = float(self.servo_delay_sec) if self.servo_delay_sec is not None else (p_del * sc)
        jit_s = float(self.servo_delay_jitter_sec) if self.servo_delay_jitter_sec is not None else (p_jit * sc)
        tau_s = (
            float(self.servo_filter_tau_sec)
            if self.servo_filter_tau_sec is not None
            else (p_tau * (0.85 + 0.25 * min(sc, 2.5)))
        )
        return (max(0.0, del_s), max(0.0, jit_s), max(0.0, tau_s))

    @classmethod
    def preset(cls, level: str) -> "DynamicsRealismConfig":
        """Create a dynamics realism preset: 'off' | 'mild' | 'medium' | 'hard' | 'hard_unbuffered'."""
        lvl = str(level or "off").strip().lower()
        if lvl in ("off", "none", "false", "0"):
            return cls(
                enabled=False,
                action_delay_steps=0,
                action_delay_jitter_sec=0.0,
                servo_delay_scale=0.0,
                obs_delay_sec=0.0,
                obs_delay_jitter_sec=0.0,
                ft_force_noise_std_n=0.0,
                ft_torque_noise_std_nm=0.0,
                pad_force_noise_std_n=0.0,
            )
        if lvl == "mild":
            return cls(
                enabled=True,
                action_delay_steps=1,
                action_delay_jitter_sec=0.006,
                realistic_servo_model=True,
                servo_delay_scale=1.0,
                obs_delay_sec=0.012,
                obs_delay_jitter_sec=0.004,
                robot_mass_jitter=0.08,
                joint_damping_jitter=0.12,
                actuator_gain_jitter=0.08,
                piece_friction_range=(0.35, 0.55),
                piece_torsional_friction_range=(0.018, 0.036),
                piece_rolling_friction_range=(0.006, 0.014),
                board_friction_range=(0.60, 0.95),
                finger_friction_scale_range=(0.86, 1.14),
                contact_solref_timeconst_range=(0.006, 0.011),
                contact_solref_dampratio_range=(0.95, 1.28),
                contact_restitution_range=(0.01, 0.07),
                finger_stiffness_jitter=0.12,
                piece_mass_jitter=0.10,
                piece_com_jitter_m=0.0006,
                joint_pos_noise_std_rad=0.0008,
                joint_vel_noise_std_rad=0.015,
                ft_force_noise_std_n=0.06,
                ft_torque_noise_std_nm=0.004,
                pad_force_noise_std_n=0.04,
            )
        if lvl == "hard":
            return cls(
                enabled=True,
                action_delay_steps=2,
                action_delay_jitter_sec=0.018,
                realistic_servo_model=True,
                servo_delay_scale=2.2,
                obs_delay_sec=0.040,
                obs_delay_jitter_sec=0.014,
                robot_mass_jitter=0.22,
                joint_damping_jitter=0.28,
                actuator_gain_jitter=0.16,
                piece_friction_range=(0.22, 0.62),
                piece_torsional_friction_range=(0.008, 0.055),
                piece_rolling_friction_range=(0.002, 0.022),
                board_friction_range=(0.35, 1.05),
                finger_friction_scale_range=(0.65, 1.30),
                contact_solref_timeconst_range=(0.004, 0.015),
                contact_solref_dampratio_range=(0.72, 1.45),
                contact_restitution_range=(0.02, 0.22),
                finger_stiffness_jitter=0.30,
                piece_mass_jitter=0.22,
                piece_com_jitter_m=0.0018,
                joint_pos_noise_std_rad=0.0025,
                joint_vel_noise_std_rad=0.050,
                ft_force_noise_std_n=0.22,
                ft_torque_noise_std_nm=0.015,
                pad_force_noise_std_n=0.14,
            )
        if lvl == "hard_unbuffered":
            # Extreme legacy unbuffered 40 ± 18 ms raw packet-burst stress test
            return cls(
                enabled=True,
                action_delay_steps=2,
                action_delay_jitter_sec=0.018,
                realistic_servo_model=False,
                servo_filter_tau_sec=0.0,
                obs_delay_sec=0.040,
                obs_delay_jitter_sec=0.014,
                robot_mass_jitter=0.22,
                joint_damping_jitter=0.28,
                actuator_gain_jitter=0.16,
                piece_friction_range=(0.22, 0.62),
                piece_torsional_friction_range=(0.008, 0.055),
                piece_rolling_friction_range=(0.002, 0.022),
                board_friction_range=(0.35, 1.05),
                finger_friction_scale_range=(0.65, 1.30),
                contact_solref_timeconst_range=(0.004, 0.015),
                contact_solref_dampratio_range=(0.72, 1.45),
                contact_restitution_range=(0.02, 0.22),
                finger_stiffness_jitter=0.30,
                piece_mass_jitter=0.22,
                piece_com_jitter_m=0.0018,
                joint_pos_noise_std_rad=0.0025,
                joint_vel_noise_std_rad=0.050,
                ft_force_noise_std_n=0.22,
                ft_torque_noise_std_nm=0.015,
                pad_force_noise_std_n=0.14,
            )
        return cls(enabled=True)


@dataclass
class GameConfig:
    """Top-level configuration for a ChessBench match."""

    time_control: TimeControl = field(default_factory=TimeControl)
    board: BoardConfig = field(default_factory=BoardConfig)
    white_robot: RobotSetupConfig = field(default_factory=RobotSetupConfig)
    black_robot: RobotSetupConfig = field(default_factory=RobotSetupConfig)
    white_obs: ObservationConfig = field(default_factory=ObservationConfig)
    black_obs: ObservationConfig = field(default_factory=ObservationConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    dynamics: DynamicsRealismConfig = field(default_factory=DynamicsRealismConfig)
    sim_backend: SimBackend = "mujoco"

    # Simulation timing
    sim_dt: float = 0.002               # 500 Hz MuJoCo physics step
    control_substeps: int = 10          # 50 Hz agent control loop (control_dt = 0.020 s)

    # Rules & enforcement
    starting_fen: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    allow_off_turn_movement: bool = False  # Legacy alias: True maps off_turn_mode -> 'safe_zone' if still 'locked'
    off_turn_mode: OffTurnMode = "locked"  # 'locked' | 'safe_zone' (move outside board airspace) | 'unrestricted'
    off_turn_penalty_sec: float = 2.0      # Clock penalty if off-turn robot intrudes board airspace or disturbs pieces
    compute_time_mode: ComputeTimeMode = "sim_only"
    max_half_moves: int = 200           # Cap game length for fast benchmarking if desired
    max_sim_duration_sec: float = 600.0 # Safety timeout
    allow_magic_white: bool = True
    allow_magic_black: bool = True

    # Recording / visualization
    record_video: bool = False
    video_camera: str = "broadcast"
    video_fps: int = 25
    video_size: Tuple[int, int] = (480, 640)  # (height, width)
    seed: int = 0

    @property
    def control_dt(self) -> float:
        return self.sim_dt * self.control_substeps

    @property
    def effective_off_turn_mode(self) -> OffTurnMode:
        if self.off_turn_mode != "locked":
            return self.off_turn_mode
        if self.allow_off_turn_movement:
            return "safe_zone"
        return "locked"
