"""Core MuJoCo environment for ChessBench."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import mujoco
import numpy as np

from chessbench.chess_core import (
    ChessOutcome,
    ChessState,
    Move,
    TerminationReason,
    file_rank_to_square,
    square_to_file_rank,
)
from chessbench.config import Color, GameConfig, ObservationConfig, PieceType
from chessbench.scene import BuiltRobotHandle, BuiltScene, build_chess_scene
from .ik import (
    MinkRobotIK,
    base_to_world_pos,
    quat_conj,
    quat_mul,
    small_rot_to_quat,
    world_to_base_pos,
    yaw_quat,
)
from .types import (
    ActionMode,
    ClockObs,
    EnvInfo,
    Observation,
    PrivilegedBoardObs,
    RobotAction,
    RobotObs,
    StepResult,
)
from .validator import PhysicalBoardValidator


@dataclass
class DualObservation:
    """Container holding per-player observations (supports `obs[Color.WHITE]` and `obs.white`)."""

    white: Observation
    black: Observation

    def for_player(self, color: Color) -> Observation:
        return self.white if color == Color.WHITE else self.black

    def __getitem__(self, key: Union[Color, int, str]) -> Observation:
        if key in (Color.WHITE, 0, "white"):
            return self.white
        if key in (Color.BLACK, 1, "black"):
            return self.black
        raise KeyError(key)


class _LazyCameraDict(dict):
    """Dict of camera images/depths that renders on-demand only when an agent actually reads a key."""

    def __init__(self, loaders: Dict[str, Callable[[], np.ndarray]]) -> None:
        super().__init__({k: None for k in loaders})
        self._loaders = loaders

    def __getitem__(self, key: str) -> np.ndarray:
        val = super().__getitem__(key)
        if val is None and key in self._loaders:
            val = self._loaders[key]()
            super().__setitem__(key, val)
        return val

    def get(self, key: str, default=None):
        if key not in self:
            return default
        return self[key]

    def values(self):
        return [self[k] for k in self.keys()]

    def items(self):
        return [(k, self[k]) for k in self.keys()]


class ChessBenchEnv:
    """Physical over-the-board bullet chess environment in MuJoCo."""

    CLOCK_PRESS_TRAVEL = 0.0032    # 3.2 mm downward travel triggers clock hit
    CLOCK_RELEASE_TRAVEL = 0.0014  # 1.4 mm travel rearms button

    def __init__(self, config: Optional[GameConfig] = None) -> None:
        self.config = config or GameConfig()
        self.scene: BuiltScene = build_chess_scene(self.config)
        self.model: mujoco.MjModel = self.scene.model
        self.data: mujoco.MjData = mujoco.MjData(self.model)

        self.validator = PhysicalBoardValidator(
            model=self.model,
            geometry=self.scene.geometry,
            board_cfg=self.config.board,
            pieces=self.scene.pieces,
        )

        # Cache MuJoCo IDs for robots, clock buttons, and LEDs
        self._robot_qpos_idx: Dict[Color, np.ndarray] = {}
        self._robot_qvel_idx: Dict[Color, np.ndarray] = {}
        self._robot_arm_ctrl_idx: Dict[Color, np.ndarray] = {}
        self._robot_grip_ctrl_idx: Dict[Color, np.ndarray] = {}
        self._robot_finger_qpos_idx: Dict[Color, Tuple[int, ...]] = {}
        self._robot_ee_site_id: Dict[Color, int] = {}
        self._robot_ik: Dict[Color, MinkRobotIK] = {}

        for color in (Color.WHITE, Color.BLACK):
            rh = self.scene.robots.get(color)
            if rh is None:
                continue
            q_idx = [
                self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
                for jn in rh.joint_names
            ]
            v_idx = [
                self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
                for jn in rh.joint_names
            ]
            a_idx = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                for an in rh.arm_actuator_names
            ]
            g_idx = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, gn)
                for gn in rh.gripper_actuator_names
            ]
            self._robot_qpos_idx[color] = np.array(q_idx, dtype=np.int32)
            self._robot_qvel_idx[color] = np.array(v_idx, dtype=np.int32)
            self._robot_arm_ctrl_idx[color] = np.array(a_idx, dtype=np.int32)
            self._robot_grip_ctrl_idx[color] = np.array(g_idx, dtype=np.int32)
            f_qpos: List[int] = []
            for f_suf in ("finger_left_joint", "finger_right_joint"):
                f_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{rh.prefix}{f_suf}")
                if f_id >= 0:
                    f_qpos.append(int(self.model.jnt_qposadr[f_id]))
            self._robot_finger_qpos_idx[color] = tuple(f_qpos)
            self._robot_ee_site_id[color] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, rh.ee_site_name
            )
            rcfg = self.config.white_robot if color == Color.WHITE else self.config.black_robot
            self._robot_ik[color] = MinkRobotIK(
                robot_type=rcfg.robot_type,
                ee_type=rcfg.ee_type,
                base_pos=rh.base_pos,
                base_yaw=rh.base_yaw,
            )

        self._clock_qpos_adr: Dict[Color, int] = {
            c: self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            ]
            for c, jn in self.scene.clock_joint_names.items()
        }
        self._clock_led_id: Dict[Color, int] = {
            c: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gn)
            for c, gn in self.scene.clock_led_geom_names.items()
        }
        self._piece_body_ids: List[int] = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, p.body_name)
            for p in self.scene.pieces
        ]
        # Pre-index per-robot hand & finger-pad geoms for zero-overhead 500 Hz wrist F/T & tactile sensing
        self._robot_all_geoms: Dict[Color, set] = {Color.WHITE: set(), Color.BLACK: set()}
        self._robot_hand_geoms: Dict[Color, set] = {Color.WHITE: set(), Color.BLACK: set()}
        self._robot_left_pad_geoms: Dict[Color, set] = {Color.WHITE: set(), Color.BLACK: set()}
        self._robot_right_pad_geoms: Dict[Color, set] = {Color.WHITE: set(), Color.BLACK: set()}
        for color, rh in self.scene.robots.items():
            if rh is None:
                continue
            pref = rh.prefix
            hand_root_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{pref}gripper_base")
            hand_bids = set()
            if hand_root_bid >= 0:
                hand_bids.add(hand_root_bid)
                for bid in range(self.model.nbody):
                    cur = bid
                    while cur > 0:
                        if cur == hand_root_bid:
                            hand_bids.add(bid)
                            break
                        cur = int(self.model.body_parentid[cur])
            for gid in range(self.model.ngeom):
                gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                bid = int(self.model.geom_bodyid[gid])
                if gname.startswith(pref):
                    self._robot_all_geoms[color].add(gid)
                if bid in hand_bids:
                    self._robot_hand_geoms[color].add(gid)
                    if "_pad" in gname:
                        if "left_" in gname:
                            self._robot_left_pad_geoms[color].add(gid)
                        elif "right_" in gname:
                            self._robot_right_pad_geoms[color].add(gid)
        # Live wrist F/T + finger-pad tactile sensor state (updated every 500 Hz substep)
        self._wrist_force_world: Dict[Color, np.ndarray] = {
            Color.WHITE: np.zeros(3, dtype=np.float64),
            Color.BLACK: np.zeros(3, dtype=np.float64),
        }
        self._wrist_torque_world: Dict[Color, np.ndarray] = {
            Color.WHITE: np.zeros(3, dtype=np.float64),
            Color.BLACK: np.zeros(3, dtype=np.float64),
        }
        self._left_pad_force_n: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._right_pad_force_n: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._pad_shear_force_n: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._peak_wrist_force_n: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._f6_scratch = np.zeros(6, dtype=np.float64)
        self._has_suction: bool = (
            (self.config.white_robot.enabled and self.config.white_robot.ee_type == "suction")
            or (self.config.black_robot.enabled and self.config.black_robot.ee_type == "suction")
        )
        # Per-step & per-turn caches so `get_player_obs(W/B)` never duplicates physics/chess work
        self._obs_cache_step: int = -1
        self._obs_cache_pieces: Optional[Tuple] = None
        self._obs_cache_grid: Optional[Tuple[Optional[str], ...]] = None
        self._obs_cache_displaced: Optional[Tuple[str, ...]] = None
        self._chess_cache_key: Tuple[int, str] = (-1, "")
        self._chess_cache_fen: str = ""
        self._chess_cache_legal: Tuple[str, ...] = ()
        self._chess_cache_hist: Tuple[str, ...] = ()

        # Lazy renderers keyed by `(height, width)`
        self._renderers: Dict[Tuple[int, int], mujoco.Renderer] = {}
        self._sensor_rng = np.random.default_rng(int(self.config.seed) * 104729 + 31337)
        rcfg_s = self.config.randomization
        if rcfg_s.enabled:
            exp_j = float(rcfg_s.exposure_jitter)
            wb_j = float(rcfg_s.white_balance_jitter)
            exp_gain = float(self._sensor_rng.uniform(max(0.45, 1.0 - exp_j), 1.0 + exp_j))
            wb_gains = self._sensor_rng.uniform(max(0.70, 1.0 - wb_j), 1.0 + wb_j, size=3)
            self._cam_rgb_gain = (exp_gain * wb_gains).astype(np.float32)
        else:
            self._cam_rgb_gain = np.ones(3, dtype=np.float32)
        self.recorded_frames: List[np.ndarray] = []
        self._last_video_time: float = -1.0

        # Dynamic game state initialized in `reset()`
        self.chess_state: ChessState = ChessState.from_fen(self.config.starting_fen)
        self.turn_start_fen: str = self.config.starting_fen
        self.clocks: Dict[Color, float] = {
            Color.WHITE: self.config.time_control.base_time_sec,
            Color.BLACK: self.config.time_control.base_time_sec,
        }
        self._clock_armed: Dict[Color, bool] = {Color.WHITE: True, Color.BLACK: True}
        self._illegal_presses: Dict[Color, int] = {Color.WHITE: 0, Color.BLACK: 0}
        self._off_turn_violations: Dict[Color, int] = {Color.WHITE: 0, Color.BLACK: 0}
        self._pieces_knocked: Dict[Color, int] = {Color.WHITE: 0, Color.BLACK: 0}
        self._piece_was_upright_on_board: List[bool] = [True] * len(self.scene.pieces)
        self._cos_max_tilt: float = float(np.cos(self.config.board.max_tilt_rad))
        self._off_turn_penalized_turn: Dict[Color, int] = {Color.WHITE: -1, Color.BLACK: -1}
        self._last_rejection_reason: Optional[str] = None
        self._held_arm_target: Dict[Color, np.ndarray] = {}
        self._held_arm_mode: Dict[Color, str] = {Color.WHITE: "position", Color.BLACK: "position"}
        self._held_arm_vel_target: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        self._held_arm_torque_ff: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        self._held_arm_kp: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        self._held_arm_kv: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        # 500 Hz low-level cabinet setpoint filter states (for realistic robot servo smoothing)
        self._filt_arm_target: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        self._filt_arm_vel_target: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        self._filt_arm_torque_ff: Dict[Color, Optional[np.ndarray]] = {Color.WHITE: None, Color.BLACK: None}
        self._robot_servo_delay_sec: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._robot_servo_jitter_sec: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._robot_servo_filter_tau: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._board_obs_history: Deque[Tuple[float, Tuple, Tuple[Optional[str], ...], Tuple[str, ...]]] = deque(maxlen=20)
        self._held_ee_pos_target: Dict[Color, np.ndarray] = {}
        self._held_ee_quat_target: Dict[Color, np.ndarray] = {}
        self._held_gripper_cmd: Dict[Color, float] = {Color.WHITE: 0.0, Color.BLACK: 0.0}
        self._held_aux_gripper_cmd: Dict[Color, float] = {Color.WHITE: 1.0, Color.BLACK: 1.0}
        self._capture_counts: Dict[Color, int] = {Color.WHITE: 0, Color.BLACK: 0}
        self._suction_attached_piece: Dict[Color, Optional[int]] = {Color.WHITE: None, Color.BLACK: None}
        self.step_count: int = 0
        self.done: bool = False
        self.outcome: Optional[ChessOutcome] = None

        # Nominal MuJoCo dynamics snapshot for reproducible `DynamicsRealismConfig` perturbations
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_body_inertia = self.model.body_inertia.copy()
        self._nom_body_ipos = self.model.body_ipos.copy()
        self._nom_dof_damping = self.model.dof_damping.copy()
        self._nom_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._nom_actuator_biasprm = self.model.actuator_biasprm.copy()
        self._nom_actuator_ctrllimited = self.model.actuator_ctrllimited.copy()
        self._active_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._active_actuator_biasprm = self.model.actuator_biasprm.copy()
        self._arm_kp_scale: Dict[Color, np.ndarray] = {}
        self._arm_kv_scale: Dict[Color, np.ndarray] = {}
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_geom_solref = self.model.geom_solref.copy()
        self._nom_geom_solimp = self.model.geom_solimp.copy()
        self._nom_jnt_stiffness = self.model.jnt_stiffness.copy()
        self._nom_actuator_forcerange = self.model.actuator_forcerange.copy()
        self._sampled_contact_params: Dict[str, float] = {}
        self._dyn_rng = np.random.default_rng(int(self.config.seed) * 65537 + 9187)
        # FIFO packet queues storing `(deliver_substep, RobotAction)` for 500 Hz stochastic transport latency
        self._action_delay_queues: Dict[Color, Deque[Tuple[int, Optional[RobotAction]]]] = {
            Color.WHITE: deque(),
            Color.BLACK: deque(),
        }
        self._sim_substep_count: int = 0

        self.reset()

    def reset(self) -> DualObservation:
        """Reset physics, pieces, robot poses, and chess clocks to the starting configuration."""
        mujoco.mj_resetData(self.model, self.data)
        self.chess_state = ChessState.from_fen(self.config.starting_fen)
        self.turn_start_fen = self.chess_state.to_fen()

        for p in self.scene.pieces:
            p.current_type = p.initial_type
            qadr = self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)
            ]
            sx, sy = self.scene.geometry.square_to_xy(p.initial_square)
            self.data.qpos[qadr : qadr + 3] = [sx, sy, self.scene.geometry.board_top_z + 0.0002]
            if self.config.board.piece_style == "staunton" and p.initial_type in (PieceType.KNIGHT, PieceType.KING):
                base_face = float(0.5 * np.pi) if p.color == Color.WHITE else float(-0.5 * np.pi)
                jitter_table = (-0.62, 0.54, -0.41, 0.68)
                yaw_p = base_face + jitter_table[(p.initial_square + self.config.seed) % len(jitter_table)]
                self.data.qpos[qadr + 3 : qadr + 7] = [float(np.cos(0.5 * yaw_p)), 0.0, 0.0, float(np.sin(0.5 * yaw_p))]
            else:
                self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        for color, rh in self.scene.robots.items():
            if rh is None:
                continue
            sid = self._robot_ee_site_id[color]
            ee_pos_init, ee_quat_init = self._robot_ik[color].forward_kinematics(rh.home_qpos)
            self._held_ee_pos_target[color] = ee_pos_init
            self._held_ee_quat_target[color] = ee_quat_init.copy()
            q_idx = self._robot_qpos_idx[color]
            self.data.qpos[q_idx] = rh.home_qpos
            self._held_arm_target[color] = rh.home_qpos.copy()
            self._held_gripper_cmd[color] = 0.0
            self._held_aux_gripper_cmd[color] = 1.0
            self.data.ctrl[self._robot_arm_ctrl_idx[color]] = rh.home_qpos
            g_ctrl = rh.ee_spec.action_to_ctrl(0.0, 1.0)
            if g_ctrl:
                self.data.ctrl[self._robot_grip_ctrl_idx[color]] = g_ctrl
                # Also initialize parallel-jaw slide joints open so primary fingers start open
                for f_suffix in ("finger_left_joint", "finger_right_joint"):
                    f_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{rh.prefix}{f_suffix}")
                    if f_id >= 0:
                        self.data.qpos[self.model.jnt_qposadr[f_id]] = g_ctrl[0]

        self._action_delay_queues = {Color.WHITE: deque(), Color.BLACK: deque()}
        self._board_obs_history.clear()
        self._sim_substep_count = 0
        # Restore active actuator gains & clear held torque/impedance state on reset
        for c in (Color.WHITE, Color.BLACK):
            self._held_arm_mode[c] = "position"
            self._held_arm_vel_target[c] = None
            self._held_arm_torque_ff[c] = None
            self._held_arm_kp[c] = None
            self._held_arm_kv[c] = None
            self._filt_arm_target[c] = self._held_arm_target[c].copy() if c in self._held_arm_target else None
            self._filt_arm_vel_target[c] = None
            self._filt_arm_torque_ff[c] = None
            self._wrist_force_world[c][:] = 0.0
            self._wrist_torque_world[c][:] = 0.0
            self._left_pad_force_n[c] = 0.0
            self._right_pad_force_n[c] = 0.0
            self._pad_shear_force_n[c] = 0.0
            self._peak_wrist_force_n[c] = 0.0
            if c in self._robot_qvel_idx:
                self.data.qfrc_applied[self._robot_qvel_idx[c]] = 0.0
        self._apply_dynamics_realism()
        mujoco.mj_forward(self.model, self.data)

        self.clocks = {
            Color.WHITE: self.config.time_control.base_time_sec,
            Color.BLACK: self.config.time_control.base_time_sec,
        }
        self._clock_armed = {Color.WHITE: True, Color.BLACK: True}
        self._illegal_presses = {Color.WHITE: 0, Color.BLACK: 0}
        self._off_turn_violations = {Color.WHITE: 0, Color.BLACK: 0}
        self._pieces_knocked = {Color.WHITE: 0, Color.BLACK: 0}
        self._piece_was_upright_on_board = [True] * len(self.scene.pieces)
        self._off_turn_penalized_turn = {Color.WHITE: -1, Color.BLACK: -1}
        self._last_rejection_reason = None
        self._capture_counts = {Color.WHITE: 0, Color.BLACK: 0}
        self._suction_attached_piece = {Color.WHITE: None, Color.BLACK: None}
        self._obs_cache_step = -1
        self._chess_cache_key = (-1, "")
        self.step_count = 0
        self.done = False
        self.outcome = None
        self.recorded_frames.clear()
        self._last_video_time = -1.0
        self._update_clock_leds(rejected=False)

        if self.config.record_video:
            self._maybe_record_video_frame()

        return self.get_obs()

    def get_env_info(self, color: Color) -> EnvInfo:
        rcfg = self.config.white_robot if color == Color.WHITE else self.config.black_robot
        rh = self.scene.robots.get(color)
        slots = np.stack([self.scene.geometry.capture_slot_xyz(color, i) for i in range(16)], axis=0)
        w_rel_pos: Optional[np.ndarray] = None
        w_rel_rot: Optional[np.ndarray] = None
        w_fovy: float = 62.0
        if rh is not None:
            cam_name = f"{color.value}_wrist"
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, rh.ee_site_name)
            if cid >= 0 and sid >= 0:
                mujoco.mj_forward(self.model, self.data)
                s_pos = self.data.site_xpos[sid].copy()
                s_mat = self.data.site_xmat[sid].reshape(3, 3).copy()
                c_pos = self.data.cam_xpos[cid].copy()
                c_mat = self.data.cam_xmat[cid].reshape(3, 3).copy()
                w_rel_pos = (s_mat.T @ (c_pos - s_pos)).astype(np.float64)
                w_rel_rot = (s_mat.T @ c_mat).astype(np.float64)
                w_fovy = float(self.model.cam_fovy[cid])
        return EnvInfo(
            robot_type=rcfg.robot_type,
            ee_type=rcfg.ee_type,
            arm_dof=len(rh.joint_names) if rh is not None else 0,
            home_qpos=rh.home_qpos.copy() if rh is not None else np.zeros(0),
            base_pos=np.asarray(rh.base_pos, dtype=np.float64) if rh is not None else np.zeros(3),
            base_yaw=float(rh.base_yaw) if rh is not None else 0.0,
            board_top_z=self.scene.geometry.board_top_z,
            square_size=self.scene.geometry.square_size,
            my_clock_button_pos=self.scene.geometry.clock_button_xyz(color),
            capture_slots=slots,
            control_dt=self.config.control_dt,
            time_control_base_sec=self.config.time_control.base_time_sec,
            time_control_increment_sec=self.config.time_control.increment_sec,
            off_turn_mode=self.config.effective_off_turn_mode,
            safe_zone_xy_margin=self.scene.geometry.outer_half_width + 0.020,
            max_joint_vel=rh.max_joint_velocities.copy() if rh is not None else None,
            max_joint_acc=rh.max_joint_accelerations.copy() if rh is not None else None,
            actuator_kp=rh.actuator_kp.copy() if rh is not None else None,
            actuator_kv=rh.actuator_kv.copy() if rh is not None else None,
            piece_style=self.config.board.piece_style,
            mesh_dir=self.config.board.mesh_dir,
            piece_scale=self.config.board.piece_scale,
            starting_fen=self.config.starting_fen,
            wrist_cam_rel_pos=w_rel_pos,
            wrist_cam_rel_rot=w_rel_rot,
            wrist_cam_fovy=w_fovy,
        )

    def _get_renderer(self, height: int, width: int) -> mujoco.Renderer:
        key = (height, width)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderers[key]

    def render_camera(
        self,
        camera_name: str,
        size: Tuple[int, int] = (256, 256),
        depth: bool = False,
    ) -> np.ndarray:
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            if camera_name == "white_wrist":
                camera_name = "white_view"
            elif camera_name == "black_wrist":
                camera_name = "black_view"
            else:
                camera_name = "broadcast"
        renderer = self._get_renderer(size[0], size[1])
        renderer.update_scene(self.data, camera=camera_name)
        if depth:
            renderer.enable_depth_rendering()
            img = renderer.render().copy()
            renderer.disable_depth_rendering()
            return img
        return renderer.render().copy()

    def _maybe_record_video_frame(self) -> None:
        if not self.config.record_video:
            return
        interval = 1.0 / max(1, self.config.video_fps)
        if self._last_video_time < 0 or (self.data.time - self._last_video_time) >= (interval - 1e-6):
            frame = self.render_camera(self.config.video_camera, size=self.config.video_size)
            self.recorded_frames.append(frame)
            self._last_video_time = float(self.data.time)

    def _apply_dynamics_realism(self) -> None:
        """Apply realistic sim-to-real dynamics mismatch (link mass/damping/gain jitter + piece friction/COM)."""
        # Always restore exact nominal parameters first
        self.model.body_mass[:] = self._nom_body_mass
        self.model.body_inertia[:] = self._nom_body_inertia
        self.model.body_ipos[:] = self._nom_body_ipos
        self.model.dof_damping[:] = self._nom_dof_damping
        self.model.actuator_gainprm[:] = self._nom_actuator_gainprm
        self.model.actuator_biasprm[:] = self._nom_actuator_biasprm
        self.model.geom_friction[:] = self._nom_geom_friction
        self.model.geom_solref[:] = self._nom_geom_solref
        self.model.geom_solimp[:] = self._nom_geom_solimp
        self.model.jnt_stiffness[:] = self._nom_jnt_stiffness
        self.model.actuator_forcerange[:] = self._nom_actuator_forcerange
        self._sampled_contact_params = {
            "board_friction": 0.95,
            "finger_friction_scale": 1.0,
            "restitution": 0.04,
            "patch_radius_scale": 1.0,
        }

        dcfg = self.config.dynamics
        for color, rh in self.scene.robots.items():
            if rh is not None:
                n_arm = len(self._robot_arm_ctrl_idx[color])
                self._arm_kp_scale[color] = np.ones(n_arm, dtype=np.float64)
                self._arm_kv_scale[color] = np.ones(n_arm, dtype=np.float64)
            self._robot_servo_delay_sec[color] = 0.0
            self._robot_servo_jitter_sec[color] = 0.0
            self._robot_servo_filter_tau[color] = 0.0
        if not dcfg.enabled:
            self._active_actuator_gainprm = self.model.actuator_gainprm.copy()
            self._active_actuator_biasprm = self.model.actuator_biasprm.copy()
            return
        rng = self._dyn_rng

        # 0. Per-robot realistic low-level servo bus timing & cabinet setpoint filter (randomized ±20% per game)
        for color, rh in self.scene.robots.items():
            if rh is None:
                continue
            rcfg = self.config.white_robot if color == Color.WHITE else self.config.black_robot
            base_del, base_jit, base_tau = dcfg.resolve_robot_servo(rcfg.robot_type, control_dt=self.config.control_dt)
            if dcfg.realistic_servo_model:
                self._robot_servo_delay_sec[color] = base_del * float(rng.uniform(0.80, 1.25))
                self._robot_servo_jitter_sec[color] = base_jit * float(rng.uniform(0.80, 1.25))
                self._robot_servo_filter_tau[color] = base_tau * float(rng.uniform(0.80, 1.25))
            else:
                self._robot_servo_delay_sec[color] = base_del
                self._robot_servo_jitter_sec[color] = base_jit
                self._robot_servo_filter_tau[color] = base_tau

        # 1. Perturb robot link masses/inertias, joint damping, and actuator PD gains (mismatching nominal ID model!)
        for color, rh in self.scene.robots.items():
            if rh is None:
                continue
            pref = rh.prefix
            if dcfg.robot_mass_jitter > 0.0:
                jm = float(dcfg.robot_mass_jitter)
                for bid in range(self.model.nbody):
                    bn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                    if bn.startswith(pref):
                        sc = float(rng.uniform(max(0.5, 1.0 - jm), 1.0 + jm))
                        self.model.body_mass[bid] = self._nom_body_mass[bid] * sc
                        self.model.body_inertia[bid] = self._nom_body_inertia[bid] * sc
            if dcfg.joint_damping_jitter > 0.0:
                jd = float(dcfg.joint_damping_jitter)
                for d_idx in self._robot_qvel_idx[color]:
                    sc = float(rng.uniform(max(0.4, 1.0 - jd), 1.0 + jd))
                    self.model.dof_damping[d_idx] = self._nom_dof_damping[d_idx] * sc
            if dcfg.actuator_gain_jitter > 0.0:
                jg = float(dcfg.actuator_gain_jitter)
                for j_i, a_idx in enumerate(self._robot_arm_ctrl_idx[color]):
                    sc_kp = float(rng.uniform(max(0.6, 1.0 - jg), 1.0 + jg))
                    sc_kv = float(rng.uniform(max(0.6, 1.0 - jg), 1.0 + jg))
                    self._arm_kp_scale[color][j_i] = sc_kp
                    self._arm_kv_scale[color][j_i] = sc_kv
                    # Position actuator: gainprm[0] = kp, biasprm[1] = -kp, biasprm[2] = -kv
                    self.model.actuator_gainprm[a_idx, 0] = self._nom_actuator_gainprm[a_idx, 0] * sc_kp
                    self.model.actuator_biasprm[a_idx, 1] = self._nom_actuator_biasprm[a_idx, 1] * sc_kp
                    self.model.actuator_biasprm[a_idx, 2] = self._nom_actuator_biasprm[a_idx, 2] * sc_kv

        # 2. Perturb board, gripper pad, and chess piece contact dynamics (friction, torsion/roll, compliance, restitution!)
        bf_lo, bf_hi = float(dcfg.board_friction_range[0]), float(dcfg.board_friction_range[1])
        tc_lo, tc_hi = float(dcfg.contact_solref_timeconst_range[0]), float(dcfg.contact_solref_timeconst_range[1])
        dr_lo, dr_hi = float(dcfg.contact_solref_dampratio_range[0]), float(dcfg.contact_solref_dampratio_range[1])
        rs_lo, rs_hi = float(dcfg.contact_restitution_range[0]), float(dcfg.contact_restitution_range[1])
        board_mu = float(rng.uniform(bf_lo, bf_hi))
        board_tc = float(rng.uniform(tc_lo, tc_hi))
        board_dr = float(rng.uniform(dr_lo, dr_hi))
        restitution = float(rng.uniform(rs_lo, rs_hi))
        finger_mu_scale = float(
            rng.uniform(float(dcfg.finger_friction_scale_range[0]), float(dcfg.finger_friction_scale_range[1]))
        )
        patch_r_scale = float(rng.uniform(0.75, 1.30))
        self._sampled_contact_params = {
            "board_friction": board_mu,
            "board_solref_tc": board_tc,
            "board_solref_dr": board_dr,
            "finger_friction_scale": finger_mu_scale,
            "restitution": restitution,
            "patch_radius_scale": patch_r_scale,
        }
        board_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "board_frame_col")
        if board_gid >= 0:
            self.model.geom_friction[board_gid, 0] = board_mu
            self.model.geom_friction[board_gid, 1] = float(rng.uniform(0.010, 0.035))
            self.model.geom_friction[board_gid, 2] = float(rng.uniform(0.004, 0.016))
            self.model.geom_solref[board_gid, 0] = board_tc
            self.model.geom_solref[board_gid, 1] = board_dr

        # Randomize gripper finger pad friction, contact compliance, FinRay flex stiffness, and grip force limits
        fs_j = float(max(0.0, dcfg.finger_stiffness_jitter))
        for color, rh in self.scene.robots.items():
            if rh is None:
                continue
            pad_gids = self._robot_left_pad_geoms[color] | self._robot_right_pad_geoms[color]
            for gid in pad_gids:
                self.model.geom_friction[gid, 0] = self._nom_geom_friction[gid, 0] * finger_mu_scale
                self.model.geom_friction[gid, 1] = self._nom_geom_friction[gid, 1] * finger_mu_scale
                self.model.geom_solref[gid, 0] = float(rng.uniform(tc_lo, tc_hi))
                self.model.geom_solref[gid, 1] = float(rng.uniform(max(0.90, dr_lo), max(1.15, dr_hi)))
            if fs_j > 0.0:
                pref = rh.prefix
                for jid in range(self.model.njnt):
                    jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                    if jn.startswith(pref) and self._nom_jnt_stiffness[jid] > 0.0:
                        sc_s = float(rng.uniform(max(0.50, 1.0 - fs_j), 1.0 + fs_j))
                        self.model.jnt_stiffness[jid] = self._nom_jnt_stiffness[jid] * sc_s
                for an in rh.gripper_actuator_names:
                    aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                    if aid >= 0:
                        sc_f = float(rng.uniform(max(0.65, 1.0 - 0.7 * fs_j), 1.0 + 0.7 * fs_j))
                        self.model.actuator_forcerange[aid] = self._nom_actuator_forcerange[aid] * sc_f

        # Perturb chess piece masses, COM horizontal imperfections, 3-axis friction, and contact compliance
        f_lo, f_hi = float(dcfg.piece_friction_range[0]), float(dcfg.piece_friction_range[1])
        tf_lo, tf_hi = float(dcfg.piece_torsional_friction_range[0]), float(dcfg.piece_torsional_friction_range[1])
        rf_lo, rf_hi = float(dcfg.piece_rolling_friction_range[0]), float(dcfg.piece_rolling_friction_range[1])
        for bid in self._piece_body_ids:
            if dcfg.piece_mass_jitter > 0.0:
                pm = float(dcfg.piece_mass_jitter)
                sc = float(rng.uniform(max(0.55, 1.0 - pm), 1.0 + pm))
                self.model.body_mass[bid] = self._nom_body_mass[bid] * sc
                self.model.body_inertia[bid] = self._nom_body_inertia[bid] * sc
            if dcfg.piece_com_jitter_m > 0.0:
                cj = float(dcfg.piece_com_jitter_m)
                self.model.body_ipos[bid, 0] = self._nom_body_ipos[bid, 0] + float(rng.uniform(-cj, cj))
                self.model.body_ipos[bid, 1] = self._nom_body_ipos[bid, 1] + float(rng.uniform(-cj, cj))
            mu_slide = float(rng.uniform(f_lo, f_hi))
            mu_tors = float(rng.uniform(tf_lo, tf_hi))
            mu_roll = float(rng.uniform(rf_lo, rf_hi))
            p_tc = float(rng.uniform(tc_lo, tc_hi))
            p_dr = float(rng.uniform(dr_lo, dr_hi))
            g_start = int(self.model.body_geomadr[bid])
            g_num = int(self.model.body_geomnum[bid])
            for gid in range(g_start, g_start + g_num):
                self.model.geom_friction[gid, 0] = mu_slide
                self.model.geom_friction[gid, 1] = mu_tors
                self.model.geom_friction[gid, 2] = mu_roll
                self.model.geom_solref[gid, 0] = p_tc
                self.model.geom_solref[gid, 1] = p_dr
        self._active_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._active_actuator_biasprm = self.model.actuator_biasprm.copy()

    def _update_clock_leds(self, rejected: bool = False) -> None:
        active = self.chess_state.turn
        for c in (Color.WHITE, Color.BLACK):
            gid = self._clock_led_id[c]
            if c == active:
                if rejected:
                    self.model.geom_rgba[gid] = [0.95, 0.22, 0.15, 1.0]
                else:
                    self.model.geom_rgba[gid] = [0.15, 0.88, 0.30, 1.0]
            else:
                self.model.geom_rgba[gid] = [0.22, 0.22, 0.25, 1.0]

    def _build_robot_obs(self, color: Color) -> Optional[RobotObs]:
        rh = self.scene.robots.get(color)
        if rh is None:
            return None
        qpos = self.data.qpos[self._robot_qpos_idx[color]].copy()
        qvel = self.data.qvel[self._robot_qvel_idx[color]].copy()
        dcfg = self.config.dynamics
        if dcfg.enabled:
            if dcfg.joint_pos_noise_std_rad > 0.0:
                qpos = qpos + self._dyn_rng.normal(0.0, float(dcfg.joint_pos_noise_std_rad), size=qpos.shape)
            if dcfg.joint_vel_noise_std_rad > 0.0:
                qvel = qvel + self._dyn_rng.normal(0.0, float(dcfg.joint_vel_noise_std_rad), size=qvel.shape)
        sid = self._robot_ee_site_id[color]
        ee_pos_w = self.data.site_xpos[sid].copy()
        ee_quat_w = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(ee_quat_w, self.data.site_xmat[sid])

        base_pos = np.asarray(rh.base_pos, dtype=np.float64)
        base_yaw = float(rh.base_yaw)
        ee_pos_b = world_to_base_pos(ee_pos_w, base_pos, base_yaw)
        q_base_inv = quat_conj(yaw_quat(base_yaw))
        ee_quat_b = quat_mul(q_base_inv, ee_quat_w)

        f_idxs = self._robot_finger_qpos_idx.get(color, ())
        opening_m = float(sum(float(self.data.qpos[fi]) for fi in f_idxs)) if f_idxs else 0.0
        wf = self._wrist_force_world[color].copy()
        wt = self._wrist_torque_world[color].copy()
        lp = float(self._left_pad_force_n[color])
        rp = float(self._right_pad_force_n[color])
        ps = float(self._pad_shear_force_n[color])
        pw = float(self._peak_wrist_force_n[color])
        if dcfg.enabled:
            if dcfg.ft_force_noise_std_n > 0.0:
                wf = wf + self._dyn_rng.normal(0.0, float(dcfg.ft_force_noise_std_n), size=3)
                pw = max(pw, float(np.linalg.norm(wf)))
            if dcfg.ft_torque_noise_std_nm > 0.0:
                wt = wt + self._dyn_rng.normal(0.0, float(dcfg.ft_torque_noise_std_nm), size=3)
            if dcfg.pad_force_noise_std_n > 0.0:
                p_std = float(dcfg.pad_force_noise_std_n)
                lp = max(0.0, lp + float(self._dyn_rng.normal(0.0, p_std)))
                rp = max(0.0, rp + float(self._dyn_rng.normal(0.0, p_std)))
                ps = max(0.0, ps + float(self._dyn_rng.normal(0.0, p_std)))
        return RobotObs(
            qpos=qpos,
            qvel=qvel,
            ee_pos_world=ee_pos_w,
            ee_quat_world=ee_quat_w,
            ee_pos_base=ee_pos_b,
            ee_quat_base=ee_quat_b,
            gripper_closed=float(self._held_gripper_cmd[color]),
            suction_attached=self._suction_attached_piece[color] is not None,
            base_pos_world=base_pos,
            base_yaw_world=base_yaw,
            aux_gripper_closed=float(self._held_aux_gripper_cmd[color]),
            gripper_opening_m=opening_m,
            wrist_force_world=wf,
            wrist_torque_world=wt,
            left_pad_force_n=lp,
            right_pad_force_n=rp,
            pad_shear_force_n=ps,
            peak_wrist_force_n=pw,
        )

    def _sample_contact_sensors_substep(self) -> None:
        """Compute exact 6-axis external wrist F/T wrench & left/right finger-pad contact forces in MuJoCo."""
        for c in (Color.WHITE, Color.BLACK):
            self._wrist_force_world[c][:] = 0.0
            self._wrist_torque_world[c][:] = 0.0
            self._left_pad_force_n[c] = 0.0
            self._right_pad_force_n[c] = 0.0
            self._pad_shear_force_n[c] = 0.0

        ncon = int(self.data.ncon)
        if ncon <= 0:
            return
        f6 = self._f6_scratch
        for i in range(ncon):
            con = self.data.contact[i]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            for c in (Color.WHITE, Color.BLACK):
                hand_gs = self._robot_hand_geoms[c]
                if not hand_gs:
                    continue
                in1 = g1 in hand_gs
                in2 = g2 in hand_gs
                if not (in1 or in2):
                    continue
                # Ignore internal robot self-contacts
                other_g = g2 if in1 else g1
                if other_g in self._robot_all_geoms[c]:
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                # `frame.T @ f6[:3]` is force exerted BY geom1 ON geom2 in world frame
                f_w = con.frame.reshape(3, 3).T @ f6[:3]
                if in1:
                    f_w = -f_w
                self._wrist_force_world[c] += f_w
                ee_pos = self.data.site_xpos[self._robot_ee_site_id[c]]
                self._wrist_torque_world[c] += np.cross(con.pos - ee_pos, f_w)
                hand_g = g1 if in1 else g2
                fn = abs(float(f6[0]))
                ft = float(np.hypot(f6[1], f6[2]))
                if hand_g in self._robot_left_pad_geoms[c]:
                    self._left_pad_force_n[c] += fn
                    self._pad_shear_force_n[c] += ft
                elif hand_g in self._robot_right_pad_geoms[c]:
                    self._right_pad_force_n[c] += fn
                    self._pad_shear_force_n[c] += ft

        for c in (Color.WHITE, Color.BLACK):
            fnorm = float(np.linalg.norm(self._wrist_force_world[c]))
            if fnorm > self._peak_wrist_force_n[c]:
                self._peak_wrist_force_n[c] = fnorm

    def _apply_sensor_noise(self, img: np.ndarray, depth: bool = False) -> np.ndarray:
        """Apply realistic RGB-D camera exposure, white-balance, Gaussian noise, and depth dropouts."""
        rcfg = self.config.randomization
        if not rcfg.enabled:
            return img
        if depth:
            out = img.astype(np.float32, copy=True)
            if rcfg.depth_noise_std_m > 0.0:
                out += self._sensor_rng.normal(0.0, float(rcfg.depth_noise_std_m), size=out.shape).astype(np.float32)
            if rcfg.depth_dropout_prob > 0.0:
                drop = self._sensor_rng.random(size=out.shape) < float(rcfg.depth_dropout_prob)
                out[drop] = 0.0
            return out
        arr = img.astype(np.float32) * self._cam_rgb_gain[None, None, :]
        if rcfg.rgb_noise_std > 0.0:
            arr += self._sensor_rng.normal(0.0, float(rcfg.rgb_noise_std), size=arr.shape).astype(np.float32)
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)

    def get_player_obs(self, color: Color) -> Observation:
        """Build observation strictly restricted to `color`'s configured `ObservationConfig`."""
        obs_cfg: ObservationConfig = (
            self.config.white_obs if color == Color.WHITE else self.config.black_obs
        )
        clock_obs = ClockObs(
            white_time_sec=max(0.0, self.clocks[Color.WHITE]),
            black_time_sec=max(0.0, self.clocks[Color.BLACK]),
            active_color=self.chess_state.turn,
            white_button_travel=float(self.data.qpos[self._clock_qpos_adr[Color.WHITE]]),
            black_button_travel=float(self.data.qpos[self._clock_qpos_adr[Color.BLACK]]),
            white_illegal_presses=self._illegal_presses[Color.WHITE],
            black_illegal_presses=self._illegal_presses[Color.BLACK],
            white_off_turn_violations=self._off_turn_violations[Color.WHITE],
            black_off_turn_violations=self._off_turn_violations[Color.BLACK],
            last_rejection_reason=self._last_rejection_reason,
        )

        proprio = self._build_robot_obs(color)
        opp_proprio = self._build_robot_obs(color.opponent)

        privileged: Optional[PrivilegedBoardObs] = None
        if obs_cfg.mode in ("privileged", "state", "both"):
            if self.step_count > 0 and self._obs_cache_step == self.step_count and self._obs_cache_pieces is not None:
                p_states = self._obs_cache_pieces
                grid = self._obs_cache_grid
                displaced = self._obs_cache_displaced
            else:
                p_states = self.validator.extract_piece_states(self.data)
                grid, displaced, _ = self.validator.summarize_grid(p_states)
                self._obs_cache_step = self.step_count
                self._obs_cache_pieces = p_states
                self._obs_cache_grid = grid
                self._obs_cache_displaced = displaced
                self._board_obs_history.append((float(self.data.time), p_states, grid, displaced))

            # Apply realistic separated high-level observation/perception latency (`obs_delay_sec ± obs_delay_jitter_sec`)
            dcfg_o = self.config.dynamics
            if dcfg_o.enabled and float(dcfg_o.obs_delay_sec) > 0.0 and len(self._board_obs_history) > 1:
                jit_o = (
                    float(self._dyn_rng.uniform(-dcfg_o.obs_delay_jitter_sec, dcfg_o.obs_delay_jitter_sec))
                    if float(dcfg_o.obs_delay_jitter_sec) > 0.0
                    else 0.0
                )
                target_t = float(self.data.time) - max(0.0, float(dcfg_o.obs_delay_sec) + jit_o)
                chosen = self._board_obs_history[0]
                for snap in self._board_obs_history:
                    if snap[0] <= target_t + 1e-6:
                        chosen = snap
                    else:
                        break
                p_states, grid, displaced = chosen[1], chosen[2], chosen[3]

            c_key = (len(self.chess_state.move_history), self.turn_start_fen)
            if self._chess_cache_key != c_key:
                self._chess_cache_fen = self.chess_state.to_fen()
                self._chess_cache_legal = tuple(m.uci for m in self.chess_state.legal_moves())
                self._chess_cache_hist = tuple(m.uci for m in self.chess_state.move_history)
                self._chess_cache_key = c_key

            privileged = PrivilegedBoardObs(
                fen=self._chess_cache_fen,
                turn_start_fen=self.turn_start_fen,
                legal_moves_uci=self._chess_cache_legal,
                move_history_uci=self._chess_cache_hist,
                pieces=p_states,
                observed_grid=grid,
                displaced_pieces=displaced,
                board_top_z=self.scene.geometry.board_top_z,
                square_size=self.scene.geometry.square_size,
                my_clock_button_pos=self.scene.geometry.clock_button_xyz(color),
                my_next_capture_slot_pos=self.scene.geometry.capture_slot_xyz(
                    color, self._capture_counts[color]
                ),
            )

        images: Dict[str, np.ndarray] = {}
        depths: Dict[str, np.ndarray] = {}
        if obs_cfg.mode in ("pixels", "both"):
            img_loaders: Dict[str, Callable[[], np.ndarray]] = {}
            dep_loaders: Dict[str, Callable[[], np.ndarray]] = {}
            for cam in obs_cfg.cameras:
                resolved_cam = f"{color.value}_wrist" if cam == "wrist" else cam
                sz = obs_cfg.image_size
                img_loaders[cam] = (
                    lambda rc=resolved_cam, s=sz: self._apply_sensor_noise(
                        self.render_camera(rc, size=s, depth=False), depth=False
                    )
                )
                if obs_cfg.include_depth:
                    dep_loaders[cam] = (
                        lambda rc=resolved_cam, s=sz: self._apply_sensor_noise(
                            self.render_camera(rc, size=s, depth=True), depth=True
                        )
                    )
            images = _LazyCameraDict(img_loaders)
            if obs_cfg.include_depth:
                depths = _LazyCameraDict(dep_loaders)

        lang = (
            f"You are playing {color.value} in over-the-board bullet chess. "
            f"{'It is your turn: execute a legal chess move and press your chess clock button.' if self.chess_state.turn == color else 'It is your opponent turn: wait while thinking.'}"
        )

        return Observation(
            player_color=color,
            turn=self.chess_state.turn,
            is_my_turn=(self.chess_state.turn == color),
            sim_time=float(self.data.time),
            step_count=self.step_count,
            clock=clock_obs,
            proprio=proprio,
            opponent_proprio=opp_proprio,
            privileged=privileged,
            images=images,
            depths=depths,
            language_instruction=lang,
        )

    def get_obs(self) -> DualObservation:
        return DualObservation(
            white=self.get_player_obs(Color.WHITE),
            black=self.get_player_obs(Color.BLACK),
        )

    def _is_in_protected_board_airspace(self, color: Color, pos_w: np.ndarray) -> bool:
        """True if `pos_w` intrudes into the 8x8 board airspace or opponent half during opponent's turn."""
        margin = self.scene.geometry.outer_half_width + 0.012
        x, y, z = float(pos_w[0]), float(pos_w[1]), float(pos_w[2])
        if abs(x) < margin and abs(y) < margin and z < 0.42:
            return True
        if color == Color.WHITE and y > 0.03:
            return True
        if color == Color.BLACK and y < -0.03:
            return True
        return False

    def _record_off_turn_violation(self, offender: Color, reason: str) -> None:
        ply_idx = len(self.chess_state.move_history)
        if self._off_turn_penalized_turn[offender] != ply_idx:
            self._off_turn_violations[offender] += 1
            self._off_turn_penalized_turn[offender] = ply_idx
            self._last_rejection_reason = f"Off-turn violation ({offender.value}): {reason}"
            self.deduct_compute_time(offender, self.config.off_turn_penalty_sec)

    def _check_unrestricted_off_turn_contacts(self) -> None:
        if self.config.effective_off_turn_mode != "unrestricted" or self.done:
            return
        offender = self.chess_state.turn.opponent
        off_prefix = f"{offender.value}_"
        act_prefix = f"{self.chess_state.turn.value}_"
        outer_hw = self.scene.geometry.outer_half_width + 0.005
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            if n1.startswith(off_prefix):
                other, other_gid = n2, int(c.geom2)
            elif n2.startswith(off_prefix):
                other, other_gid = n1, int(c.geom1)
            else:
                continue
            if other.startswith("piece_"):
                # Ignore already-captured pieces resting off-board in capture trays/aprons
                p_bid = int(self.model.geom_bodyid[other_gid])
                px, py = float(self.data.xpos[p_bid, 0]), float(self.data.xpos[p_bid, 1])
                if abs(px) > outer_hw or abs(py) > outer_hw:
                    continue
                self._record_off_turn_violation(offender, f"physical contact with {other}")
                break
            if other.startswith(act_prefix):
                self._record_off_turn_violation(offender, f"physical contact with {other}")
                break

    def _apply_robot_action(self, color: Color, action: Optional[RobotAction]) -> None:
        rh = self.scene.robots.get(color)
        if rh is None:
            return

        is_active = self.chess_state.turn == color
        off_mode = self.config.effective_off_turn_mode
        if (not is_active and off_mode == "locked") or action is None:
            # Enforce turn safety: hold resting joint target & gripper state
            if not is_active and off_mode == "locked":
                self._set_arm_position_mode(color)
                self.data.ctrl[self._robot_arm_ctrl_idx[color]] = self._held_arm_target[color]
            elif self._held_arm_mode[color] == "position":
                self.data.ctrl[self._robot_arm_ctrl_idx[color]] = self._held_arm_target[color]
            g_ctrl = rh.ee_spec.action_to_ctrl(
                self._held_gripper_cmd[color], self._held_aux_gripper_cmd[color]
            )
            if g_ctrl:
                self.data.ctrl[self._robot_grip_ctrl_idx[color]] = g_ctrl
            return

        if action.gripper is not None:
            self._held_gripper_cmd[color] = float(np.clip(action.gripper, 0.0, 1.0))
        if action.aux_gripper is not None:
            self._held_aux_gripper_cmd[color] = float(np.clip(action.aux_gripper, 0.0, 1.0))

        q_curr = self.data.qpos[self._robot_qpos_idx[color]].copy()
        ik = self._robot_ik[color]

        if action.mode == ActionMode.HOLD:
            q_cmd = self._held_arm_target[color]

        elif action.mode == ActionMode.JOINT_POS:
            assert action.arm_target is not None
            q_cmd = np.asarray(action.arm_target, dtype=np.float64)

        elif action.mode == ActionMode.JOINT_DELTA:
            assert action.arm_target is not None
            q_cmd = q_curr + np.asarray(action.arm_target, dtype=np.float64)

        elif action.mode == ActionMode.JOINT_IMPEDANCE:
            assert action.arm_target is not None
            q_cmd = np.asarray(action.arm_target, dtype=np.float64)

        elif action.mode == ActionMode.JOINT_TORQUE:
            assert action.arm_torque_ff is not None
            q_cmd = q_curr.copy()

        elif action.mode == ActionMode.EE_POSE:
            assert action.ee_pos is not None
            if action.frame == "base":
                goal_pos_w = base_to_world_pos(
                    action.ee_pos, np.asarray(rh.base_pos), float(rh.base_yaw)
                )
                goal_quat_w = (
                    quat_mul(yaw_quat(float(rh.base_yaw)), action.ee_quat)
                    if action.ee_quat is not None
                    else ik.default_topdown_quat
                )
            else:
                goal_pos_w = action.ee_pos
                goal_quat_w = action.ee_quat if action.ee_quat is not None else ik.default_topdown_quat

            # Smoothly rate-limit large EE_POSE jumps to 1.0 m/s
            cur_ee_target = self._held_ee_pos_target[color]
            diff = goal_pos_w - cur_ee_target
            dist = float(np.linalg.norm(diff))
            max_step = 1.0 * self.config.control_dt
            next_pos_w = goal_pos_w if dist <= max_step else cur_ee_target + (diff / dist) * max_step
            self._held_ee_pos_target[color] = next_pos_w.copy()
            self._held_ee_quat_target[color] = goal_quat_w.copy()
            q_cmd = ik.solve_pose_exact(
                next_pos_w, goal_quat_w, seed_q=self._held_arm_target[color], max_iters=6
            )

        elif action.mode == ActionMode.EE_DELTA:
            assert action.ee_pos is not None
            drot = action.ee_rot_delta if action.ee_rot_delta is not None else np.zeros(3)

            if action.frame == "base":
                c, s = np.cos(rh.base_yaw), np.sin(rh.base_yaw)
                dp_b = action.ee_pos
                dp_w = np.array([c * dp_b[0] - s * dp_b[1], s * dp_b[0] + c * dp_b[1], dp_b[2]])
                dr_w = np.array([c * drot[0] - s * drot[1], s * drot[0] + c * drot[1], drot[2]])
            else:
                dp_w = action.ee_pos
                dr_w = drot

            # Clamp setpoint lead relative to actual EE pose (prevents windup on hard contact while keeping zero free-space lag)
            sid = self._robot_ee_site_id[color]
            actual_ee_w = self.data.site_xpos[sid]
            cand_pos_w = self._held_ee_pos_target[color] + dp_w
            lead = cand_pos_w - actual_ee_w
            lead_norm = float(np.linalg.norm(lead))
            if lead_norm > 0.030:
                cand_pos_w = actual_ee_w + (lead / lead_norm) * 0.030

            if float(np.linalg.norm(dr_w)) > 1e-8:
                cand_quat_w = quat_mul(small_rot_to_quat(dr_w), self._held_ee_quat_target[color])
                cand_quat_w /= np.linalg.norm(cand_quat_w)
            else:
                cand_quat_w = self._held_ee_quat_target[color]

            self._held_ee_pos_target[color] = cand_pos_w.copy()
            self._held_ee_quat_target[color] = cand_quat_w.copy()
            q_cmd = ik.solve_pose_exact(
                cand_pos_w, cand_quat_w, seed_q=self._held_arm_target[color], max_iters=6
            )
        else:
            q_cmd = self._held_arm_target[color]

        # In 'safe_zone' mode, prevent off-turn robot from entering protected 8x8 board airspace
        if not is_active and off_mode == "safe_zone":
            fk_pos, fk_quat = ik.forward_kinematics(q_cmd)
            if self._is_in_protected_board_airspace(color, fk_pos):
                sid = self._robot_ee_site_id[color]
                cur_pos = self.data.site_xpos[sid]
                # Allow retracting OUT of airspace if turn just ended inside airspace; block moving deeper in!
                cur_center_dist = max(abs(float(cur_pos[0])), abs(float(cur_pos[1])))
                new_center_dist = max(abs(float(fk_pos[0])), abs(float(fk_pos[1])))
                if not (self._is_in_protected_board_airspace(color, cur_pos) and new_center_dist >= cur_center_dist):
                    self._record_off_turn_violation(color, "attempted intrusion into 8x8 board airspace")
                    q_cmd = self._held_arm_target[color]
                    fk_pos, fk_quat = ik.forward_kinematics(q_cmd)
                    self._held_ee_pos_target[color] = fk_pos
                    self._held_ee_quat_target[color] = fk_quat
            # Never allow suction capture while off-turn
            if self.config.white_robot.ee_type == "suction" if color == Color.WHITE else self.config.black_robot.ee_type == "suction":
                self._held_gripper_cmd[color] = 0.0

        self._held_arm_target[color] = q_cmd.copy()
        if action.mode == ActionMode.JOINT_IMPEDANCE:
            self._held_arm_mode[color] = "impedance"
            self._held_arm_vel_target[color] = (
                np.asarray(action.arm_vel_target, dtype=np.float64).copy()
                if action.arm_vel_target is not None
                else np.zeros_like(q_cmd)
            )
            self._held_arm_torque_ff[color] = (
                np.asarray(action.arm_torque_ff, dtype=np.float64).copy()
                if action.arm_torque_ff is not None
                else np.zeros_like(q_cmd)
            )
            self._held_arm_kp[color] = (
                np.asarray(action.arm_kp, dtype=np.float64).copy() if action.arm_kp is not None else None
            )
            self._held_arm_kv[color] = (
                np.asarray(action.arm_kv, dtype=np.float64).copy() if action.arm_kv is not None else None
            )
            self._sync_mujoco_arm_actuator_gains(color)
            self.data.ctrl[self._robot_arm_ctrl_idx[color]] = q_cmd
        elif action.mode == ActionMode.JOINT_TORQUE:
            self._held_arm_mode[color] = "torque"
            self._held_arm_vel_target[color] = None
            self._held_arm_torque_ff[color] = np.asarray(action.arm_torque_ff, dtype=np.float64).copy()
            self._held_arm_kp[color] = None
            self._held_arm_kv[color] = None
            self._sync_mujoco_arm_actuator_gains(color)
            self.data.ctrl[self._robot_arm_ctrl_idx[color]] = q_cmd
        else:
            self._set_arm_position_mode(color)
            self.data.ctrl[self._robot_arm_ctrl_idx[color]] = q_cmd
        g_ctrl = rh.ee_spec.action_to_ctrl(
            self._held_gripper_cmd[color], self._held_aux_gripper_cmd[color]
        )
        if g_ctrl:
            self.data.ctrl[self._robot_grip_ctrl_idx[color]] = g_ctrl

    def _set_arm_position_mode(self, color: Color) -> None:
        if self._held_arm_mode.get(color) != "position":
            self._held_arm_mode[color] = "position"
            self._held_arm_vel_target[color] = None
            self._held_arm_torque_ff[color] = None
            self._held_arm_kp[color] = None
            self._held_arm_kv[color] = None
            self._sync_mujoco_arm_actuator_gains(color)
        if color in self._robot_qvel_idx:
            self.data.qfrc_applied[self._robot_qvel_idx[color]] = 0.0

    def _sync_mujoco_arm_actuator_gains(self, color: Color) -> None:
        """Configure MuJoCo arm position actuators for position / impedance / torque modes (preserving realism jitter)."""
        if color not in self._robot_arm_ctrl_idx:
            return
        a_ids = self._robot_arm_ctrl_idx[color]
        mode = self._held_arm_mode[color]
        if mode == "torque":
            for a_idx in a_ids:
                self.model.actuator_gainprm[a_idx, 0] = 0.0
                self.model.actuator_biasprm[a_idx, 1] = 0.0
                self.model.actuator_biasprm[a_idx, 2] = 0.0
                self.model.actuator_ctrllimited[a_idx] = 0
        elif mode == "impedance":
            # In impedance mode, disable `ctrllimited` (keeping `forcelimited=1` / `forcerange` intact!) so
            # MuJoCo's implicit 500 Hz affine servo realizes `clip(tau_ff + kp*(q_des - q) + kv*(qd_des - qd), flim)`
            # with exact single-clip torque limiting and unconditional implicit damping stability!
            kp_in = self._held_arm_kp[color]
            kv_in = self._held_arm_kv[color]
            kp_sc = self._arm_kp_scale.get(color, np.ones(len(a_ids)))
            kv_sc = self._arm_kv_scale.get(color, np.ones(len(a_ids)))
            for i, a_idx in enumerate(a_ids):
                kp_v = float(kp_in[i]) * float(kp_sc[i]) if kp_in is not None else float(self._active_actuator_gainprm[a_idx, 0])
                kv_v = float(kv_in[i]) * float(kv_sc[i]) if kv_in is not None else float(-self._active_actuator_biasprm[a_idx, 2])
                self.model.actuator_gainprm[a_idx, 0] = max(1e-3, kp_v)
                self.model.actuator_biasprm[a_idx, 1] = -max(1e-3, kp_v)
                self.model.actuator_biasprm[a_idx, 2] = -max(0.0, kv_v)
                self.model.actuator_ctrllimited[a_idx] = 0
        else:
            for a_idx in a_ids:
                self.model.actuator_gainprm[a_idx, 0] = self._active_actuator_gainprm[a_idx, 0]
                self.model.actuator_biasprm[a_idx, 1] = self._active_actuator_biasprm[a_idx, 1]
                self.model.actuator_biasprm[a_idx, 2] = self._active_actuator_biasprm[a_idx, 2]
                self.model.actuator_ctrllimited[a_idx] = self._nom_actuator_ctrllimited[a_idx]

    def _step_arm_impedance_and_torque(self) -> None:
        """Apply exact 500 Hz implicit impedance (with realistic cabinet setpoint smoother) or direct joint torques."""
        sim_dt = float(self.config.sim_dt)
        for color in (Color.WHITE, Color.BLACK):
            if color not in self._robot_qvel_idx:
                continue
            mode = self._held_arm_mode.get(color, "position")
            a_ids = self._robot_arm_ctrl_idx[color]
            d_ids = self._robot_qvel_idx[color]
            kp_sc = self._arm_kp_scale.get(color, np.ones(len(a_ids)))
            flim = self.model.actuator_forcerange[a_ids]
            tau_f = float(self._robot_servo_filter_tau.get(color, 0.0))
            alpha = (sim_dt / (tau_f + sim_dt)) if tau_f > 1e-6 else 1.0

            if mode == "position":
                if alpha < 1.0 and color in self._held_arm_target:
                    q_tgt = self._held_arm_target[color]
                    qf = self._filt_arm_target[color]
                    if qf is None or qf.shape != q_tgt.shape:
                        qf = self.data.qpos[self._robot_qpos_idx[color]].copy()
                    qf = qf + alpha * (q_tgt - qf)
                    self._filt_arm_target[color] = qf
                    self.data.ctrl[a_ids] = qf
                continue

            if mode == "torque":
                tau_raw = self._held_arm_torque_ff[color]
                assert tau_raw is not None
                tau_cmd = np.clip(tau_raw * kp_sc, flim[:, 0], flim[:, 1])
                self.data.qfrc_applied[d_ids] = tau_cmd
            else:
                # Exact 500 Hz implicit impedance via `u_imp = q_des + (kv_eff*qd_des + tau_ff*kp_sc) / kp_eff`:
                # MuJoCo evaluates `clip(kp_eff*(u_imp - q) - kv_eff*qd_next, flim)` implicitly!
                q_des_raw = self._held_arm_target[color]
                qd_des_raw = self._held_arm_vel_target[color]
                tau_ff_raw = self._held_arm_torque_ff[color]
                if alpha < 1.0:
                    qf = self._filt_arm_target[color]
                    if qf is None or qf.shape != q_des_raw.shape:
                        qf = self.data.qpos[self._robot_qpos_idx[color]].copy()
                    q_des = qf + alpha * (q_des_raw - qf)
                    self._filt_arm_target[color] = q_des
                    if qd_des_raw is not None:
                        qdf = self._filt_arm_vel_target[color]
                        if qdf is None or qdf.shape != qd_des_raw.shape:
                            qdf = qd_des_raw.copy()
                        qd_des = qdf + alpha * (qd_des_raw - qdf)
                        self._filt_arm_vel_target[color] = qd_des
                    else:
                        qd_des = None
                    if tau_ff_raw is not None:
                        tf = self._filt_arm_torque_ff[color]
                        if tf is None or tf.shape != tau_ff_raw.shape:
                            tf = tau_ff_raw.copy()
                        tau_ff = tf + alpha * (tau_ff_raw - tf)
                        self._filt_arm_torque_ff[color] = tau_ff
                    else:
                        tau_ff = None
                else:
                    q_des, qd_des, tau_ff = q_des_raw, qd_des_raw, tau_ff_raw
                kp_eff = np.maximum(self.model.actuator_gainprm[a_ids, 0], 1e-3)
                kv_eff = -self.model.actuator_biasprm[a_ids, 2]
                tau_pre = (tau_ff * kp_sc if tau_ff is not None else 0.0) + (
                    kv_eff * qd_des if qd_des is not None else 0.0
                )
                self.data.ctrl[a_ids] = q_des + tau_pre / kp_eff
                self.data.qfrc_applied[d_ids] = 0.0

    def _step_suction_forces(self) -> None:
        """Apply realistic compliant vacuum forces when `ee_type == 'suction'`."""
        if not self._has_suction:
            return
        # Clear external piece wrenches first
        for bid in self._piece_body_ids:
            self.data.xfrc_applied[bid] = 0.0

        for color in (Color.WHITE, Color.BLACK):
            rcfg = self.config.white_robot if color == Color.WHITE else self.config.black_robot
            if not rcfg.enabled or rcfg.ee_type != "suction":
                continue
            if self._held_gripper_cmd[color] <= 0.5:
                self._suction_attached_piece[color] = None
                continue

            sid = self._robot_ee_site_id[color]
            tip_pos = self.data.site_xpos[sid]

            attached_idx = self._suction_attached_piece[color]
            if attached_idx is None:
                # Check if suction cup is touching the top of an upright piece (or axis of a fallen piece!)
                best_idx = None
                best_dist = 0.018  # 1.8 cm capture proximity
                for idx, p in enumerate(self.scene.pieces):
                    bid = self._piece_body_ids[idx]
                    rmat = self.data.xmat[bid].reshape(3, 3)
                    axis_z = rmat[:, 2]
                    top_pos = self.data.xpos[bid] + axis_z * p.dimensions.height
                    dist = float(np.linalg.norm(top_pos - tip_pos))
                    if axis_z[2] < 0.85:
                        # Fallen piece: allow vacuum seal anywhere along barrel `[0.25..1.0] * H`
                        proj = float(np.clip(np.dot(tip_pos - self.data.xpos[bid], axis_z), 0.25 * p.dimensions.height, p.dimensions.height))
                        barrel_pt = self.data.xpos[bid] + axis_z * proj
                        dist = min(dist, float(np.linalg.norm(barrel_pt - tip_pos)))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
                self._suction_attached_piece[color] = best_idx
                attached_idx = best_idx

            if attached_idx is not None:
                p = self.scene.pieces[attached_idx]
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, p.body_name)
                dadr = self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)
                ]
                rmat = self.data.xmat[bid].reshape(3, 3)
                axis_z = rmat[:, 2]
                top_pos = self.data.xpos[bid] + axis_z * p.dimensions.height
                if axis_z[2] < 0.85:
                    proj = float(np.clip(np.dot(tip_pos - self.data.xpos[bid], axis_z), 0.25 * p.dimensions.height, p.dimensions.height))
                    attach_pos = self.data.xpos[bid] + axis_z * proj
                else:
                    attach_pos = top_pos
                err = tip_pos - attach_pos
                # Break vacuum seal if pulled > 4.0 cm away by hard collision
                if np.linalg.norm(err) > 0.040:
                    self._suction_attached_piece[color] = None
                    continue
                lin_vel = self.data.qvel[dadr : dadr + 3]
                ang_vel_body = self.data.qvel[dadr + 3 : dadr + 6]
                ang_vel_world = rmat @ ang_vel_body
                # Scaled for ~25-40g pieces (I ~ 3e-6 kg*m^2) so explicit dt=0.002s is well inside stability bounds.
                # 4.0 mm corrugated-bellows standoff prevents rigid-cup impacts on pointed Staunton v2 ears/crosses.
                target_pt = tip_pos - np.array([0.0, 0.0, 0.0040])
                err_target = target_pt - attach_pos
                force = 140.0 * err_target - 1.6 * lin_vel + np.array([0.0, 0.0, p.dimensions.mass * 9.81])
                force = np.clip(force, -12.0, 12.0)
                up_err = np.cross(axis_z, np.array([0.0, 0.0, 1.0]))
                torque = 0.028 * up_err - 0.0008 * ang_vel_world
                torque = np.clip(torque, -0.20, 0.20)
                self.data.xfrc_applied[bid, :3] = force
                self.data.xfrc_applied[bid, 3:] = torque

    def _execute_magic_move(self, color: Color, uci: str) -> Move:
        allowed = self.config.allow_magic_white if color == Color.WHITE else self.config.allow_magic_black
        if not allowed:
            raise PermissionError(f"Magic moves are disabled for {color.value} in GameConfig")
        mv = self.chess_state.resolve_uci(uci)
        p_states = self.validator.extract_piece_states(self.data)

        def find_piece_on_sq(sq: int) -> Optional[int]:
            for idx, ps in enumerate(p_states):
                if ps.square == sq and not ps.is_off_board:
                    return idx
            return None

        def teleport_piece(idx: int, target_xyz: np.ndarray) -> None:
            p = self.scene.pieces[idx]
            qadr = self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)
            ]
            dadr = self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)
            ]
            self.data.qpos[qadr : qadr + 3] = target_xyz
            self.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[dadr : dadr + 6] = 0.0

        # Remove captured piece if present
        cap_sq: Optional[int] = None
        if mv.is_en_passant:
            tf, tr = square_to_file_rank(mv.to_sq)
            cap_rank = tr - 1 if color == Color.WHITE else tr + 1
            cap_sq = file_rank_to_square(tf, cap_rank)
        elif self.chess_state.board[mv.to_sq] is not None:
            cap_sq = mv.to_sq

        if cap_sq is not None:
            cap_idx = find_piece_on_sq(cap_sq)
            if cap_idx is not None:
                slot = self.scene.geometry.capture_slot_xyz(color, self._capture_counts[color])
                self._capture_counts[color] += 1
                teleport_piece(cap_idx, slot + np.array([0.0, 0.0, 0.0003]))

        # Move main piece
        mover_idx = find_piece_on_sq(mv.from_sq)
        if mover_idx is None:
            raise RuntimeError(f"Physical piece missing on {mv.from_sq} for magic move {uci}")
        teleport_piece(mover_idx, self.scene.geometry.square_center_xyz(mv.to_sq, z_offset=0.0003))
        if mv.promotion is not None:
            self.scene.pieces[mover_idx].current_type = mv.promotion

        # Move rook if castling
        if mv.is_castling:
            rook_map = {6: (7, 5), 2: (0, 3), 62: (63, 61), 58: (56, 59)}
            r_from, r_to = rook_map[mv.to_sq]
            r_idx = find_piece_on_sq(r_from)
            if r_idx is not None:
                teleport_piece(r_idx, self.scene.geometry.square_center_xyz(r_to, z_offset=0.0003))

        self._action_delay_queues = {Color.WHITE: deque(), Color.BLACK: deque()}
        self._board_obs_history.clear()
        self._sim_substep_count = 0
        # Restore active actuator gains & clear held torque/impedance state without re-rolling game hardware params
        for c in (Color.WHITE, Color.BLACK):
            self._held_arm_mode[c] = "position"
            self._held_arm_vel_target[c] = None
            self._held_arm_torque_ff[c] = None
            self._held_arm_kp[c] = None
            self._held_arm_kv[c] = None
            self._filt_arm_target[c] = self._held_arm_target[c].copy() if c in self._held_arm_target else None
            self._filt_arm_vel_target[c] = None
            self._filt_arm_torque_ff[c] = None
            if c in self._robot_qvel_idx:
                self.data.qfrc_applied[self._robot_qvel_idx[c]] = 0.0
            self._sync_mujoco_arm_actuator_gains(c)
        mujoco.mj_forward(self.model, self.data)
        return mv

    def _commit_valid_move(self, mover: Color, mv: Move) -> None:
        # Update promoted physical piece's logical PieceType if needed
        if mv.promotion is not None:
            p_states = self.validator.extract_piece_states(self.data)
            for idx, ps in enumerate(p_states):
                if ps.square == mv.to_sq and ps.color == mover:
                    self.scene.pieces[idx].current_type = mv.promotion
                    break

        # Track capture slot counter if move was a capture
        if self.chess_state.board[mv.to_sq] is not None or mv.is_en_passant:
            # Ensure count reflects off-board opponent pieces
            p_states = self.validator.extract_piece_states(self.data)
            off_opp = sum(1 for ps in p_states if ps.color == mover.opponent and ps.is_off_board)
            self._capture_counts[mover] = max(self._capture_counts[mover], off_opp)

        self.chess_state.apply_move(mv)
        self.turn_start_fen = self.chess_state.to_fen()
        self.clocks[mover] += self.config.time_control.increment_sec
        self._last_rejection_reason = None
        self._update_clock_leds(rejected=False)

        # Check chess termination
        chess_out = self.chess_state.outcome()
        if chess_out is not None:
            self.done = True
            self.outcome = chess_out
        elif len(self.chess_state.move_history) >= self.config.max_half_moves:
            self.done = True
            self.outcome = ChessOutcome(winner=None, reason=TerminationReason.MAX_MOVES_REACHED)

    def deduct_compute_time(self, color: Color, extra_sec: float) -> None:
        """Deduct additional wall-clock compute penalty from `color`'s chess clock."""
        if extra_sec <= 0.0 or self.done:
            return
        self.clocks[color] -= extra_sec
        if self.clocks[color] <= 0.0:
            self.clocks[color] = 0.0
            self.done = True
            self.outcome = ChessOutcome(
                winner=color.opponent,
                reason=TerminationReason.TIME_FORFEIT,
            )

    def _enqueue_delayed_actions(
        self, a_white: Optional[RobotAction], a_black: Optional[RobotAction]
    ) -> bool:
        """Enqueue actions with per-robot realistic 500 Hz FIFO bus latency if enabled. Returns True if delayed."""
        dcfg = self.config.dynamics
        if not dcfg.enabled:
            return False
        any_del = any(
            (self._robot_servo_delay_sec[c] > 0.0 or self._robot_servo_jitter_sec[c] > 0.0)
            for c in (Color.WHITE, Color.BLACK)
        )
        if not any_del:
            return False
        sim_dt = max(1e-6, float(self.config.sim_dt))
        for c, act_in in ((Color.WHITE, a_white), (Color.BLACK, a_black)):
            q_buf = self._action_delay_queues[c]
            base_sub = int(round(self._robot_servo_delay_sec[c] / sim_dt))
            jit_sub = self._robot_servo_jitter_sec[c] / sim_dt
            jitter = int(round(float(self._dyn_rng.uniform(-jit_sub, jit_sub)))) if jit_sub > 0.0 else 0
            deliver_at = self._sim_substep_count + max(0, base_sub + jitter)
            # Preserve strict FIFO packet ordering (like EtherCAT / CAN / DDS)
            if q_buf and deliver_at < q_buf[-1][0]:
                deliver_at = q_buf[-1][0]
            q_buf.append((deliver_at, act_in))
        return True

    def _deliver_due_actions(self) -> bool:
        """Apply any queued robot action packets due at the current 500 Hz substep. Returns True if any delivered."""
        delivered = False
        for c in (Color.WHITE, Color.BLACK):
            q_buf = self._action_delay_queues[c]
            while q_buf and q_buf[0][0] <= self._sim_substep_count:
                _, act_exec = q_buf.popleft()
                self._apply_robot_action(c, act_exec)
                delivered = True
        return delivered

    def step(self, actions: Sequence[Optional[RobotAction]]) -> StepResult:
        """Advance one control step (`control_substeps` MuJoCo physics steps)."""
        if self.done:
            return StepResult(done=True, outcome=self.outcome)

        a_white, a_black = actions[0], actions[1]
        active = self.chess_state.turn
        active_action = a_white if active == Color.WHITE else a_black

        move_committed: Optional[Move] = None
        mover: Optional[Color] = None
        rejected_reason: Optional[str] = None

        # Handle reference MagicAgent instant move if requested on active turn
        if active_action is not None and active_action.mode == ActionMode.MAGIC_MOVE:
            assert active_action.magic_uci is not None
            think_s = max(0.0, float(getattr(active_action, "think_time_sec", 0.0)))
            if think_s > 0.0:
                self.data.time += think_s
                self.clocks[active] -= think_s
                if self.clocks[active] <= 0.0:
                    self.clocks[active] = 0.0
                    self.done = True
                    self.outcome = ChessOutcome(
                        winner=active.opponent,
                        reason=TerminationReason.TIME_FORFEIT,
                    )
                    self.step_count += 1
                    self._maybe_record_video_frame()
                    return StepResult(done=True, outcome=self.outcome)
            mv = self._execute_magic_move(active, active_action.magic_uci)
            mover = active
            move_committed = mv
            self._commit_valid_move(active, mv)
            self._update_piece_knockover_metrics(active)
            self.step_count += 1
            self._maybe_record_video_frame()
            return StepResult(
                done=self.done,
                outcome=self.outcome,
                move_committed=move_committed,
                mover=mover,
            )

        use_delay_queue = self._enqueue_delayed_actions(a_white, a_black)
        if not use_delay_queue:
            self._apply_robot_action(Color.WHITE, a_white)
            self._apply_robot_action(Color.BLACK, a_black)

        # Advance physics substeps and monitor physical chess clock button edge.
        # Snapshot pre-step state + MuJoCo instability warning counters so a rare over-constrained
        # contact pinch (`mjWARN_BADQACC` on a lightweight 3e-6 kg*m^2 piece) can NEVER silently
        # trigger MuJoCo's built-in `mj_resetData` (which would wipe all 32 pieces back to start!).
        w_qacc = int(mujoco.mjtWarning.mjWARN_BADQACC)
        w_qvel = int(mujoco.mjtWarning.mjWARN_BADQVEL)
        w_qpos = int(mujoco.mjtWarning.mjWARN_BADQPOS)
        qpos_safe = self.data.qpos.copy()
        qvel_safe = self.data.qvel.copy()
        time_safe = float(self.data.time)
        bad_before = (
            int(self.data.warning[w_qacc].number)
            + int(self.data.warning[w_qvel].number)
            + int(self.data.warning[w_qpos].number)
        )
        self._peak_wrist_force_n[Color.WHITE] = 0.0
        self._peak_wrist_force_n[Color.BLACK] = 0.0
        for _ in range(self.config.control_substeps):
            if use_delay_queue:
                self._deliver_due_actions()
            self._step_arm_impedance_and_torque()
            self._step_suction_forces()
            mujoco.mj_step(self.model, self.data)
            self._sample_contact_sensors_substep()
            bad_now = (
                int(self.data.warning[w_qacc].number)
                + int(self.data.warning[w_qvel].number)
                + int(self.data.warning[w_qpos].number)
            )
            if bad_now > bad_before or not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
                bad_before = bad_now
                self.data.qpos[:] = qpos_safe
                self.data.qvel[:] = qvel_safe * 0.25
                self.data.qfrc_applied[:] = 0.0
                self.data.xfrc_applied[:] = 0.0
                self.data.time = time_safe + float(self.config.sim_dt)
                mujoco.mj_forward(self.model, self.data)
            else:
                qpos_safe[:] = self.data.qpos
                qvel_safe[:] = self.data.qvel
                time_safe = float(self.data.time)
            self._sim_substep_count += 1
            self._check_unrestricted_off_turn_contacts()
            if self.done:
                break

            # Tick active player's chess clock
            cur_active = self.chess_state.turn
            self.clocks[cur_active] -= self.config.sim_dt
            if self.clocks[cur_active] <= 0.0:
                self.clocks[cur_active] = 0.0
                self.done = True
                self.outcome = ChessOutcome(
                    winner=cur_active.opponent,
                    reason=TerminationReason.TIME_FORFEIT,
                )
                break

            # Update button rearm state for both buttons
            for c in (Color.WHITE, Color.BLACK):
                travel = float(self.data.qpos[self._clock_qpos_adr[c]])
                if travel <= self.CLOCK_RELEASE_TRAVEL:
                    self._clock_armed[c] = True

            # Check active player's button press rising edge
            act_travel = float(self.data.qpos[self._clock_qpos_adr[cur_active]])
            if self._clock_armed[cur_active] and act_travel >= self.CLOCK_PRESS_TRAVEL:
                self._clock_armed[cur_active] = False
                # Verify gripper isn't holding a piece in mid-air / suctioned when hitting clock
                holding_err = (
                    "Cannot press clock while suction still attached to a piece"
                    if self._suction_attached_piece[cur_active] is not None
                    else None
                )
                val = self.validator.validate_turn_completion(
                    self.data, self.chess_state, robot_near_board_check=holding_err
                )
                if val.is_valid and val.matched_move is not None:
                    mover = cur_active
                    move_committed = val.matched_move
                    self._commit_valid_move(cur_active, val.matched_move)
                    if self.done:
                        break
                else:
                    self._illegal_presses[cur_active] += 1
                    rejected_reason = val.error_reason or "Invalid board state on clock press"
                    self._last_rejection_reason = rejected_reason
                    self._update_clock_leds(rejected=True)

        self._update_piece_knockover_metrics(active)
        self.step_count += 1
        if not self.done and self.data.time >= self.config.max_sim_duration_sec:
            self.done = True
            self.outcome = ChessOutcome(winner=None, reason=TerminationReason.SIM_TIMEOUT)

        self._maybe_record_video_frame()

        return StepResult(
            done=self.done,
            outcome=self.outcome,
            move_committed=move_committed,
            mover=mover,
            clock_rejected_reason=rejected_reason,
            info={
                "sim_time": float(self.data.time),
                "white_clock": self.clocks[Color.WHITE],
                "black_clock": self.clocks[Color.BLACK],
                "fen": self.chess_state.to_fen(),
            },
        )

    def _update_piece_knockover_metrics(self, active: Color) -> None:
        """Track upright-to-knocked-over or unintended off-board throws per active turn (fast O(32) scalar loop).

        Uses a true topple threshold (`up_z < 0.65`, tilt > ~49.5 deg) rather than the strict FIDE validation
        tilt (`23 deg`) so transient 23–25 deg release wobbles that self-right cleanly are not miscounted as
        knocked-over pieces, while any genuinely toppled or thrown-off-board piece is counted once until uprighted.
        """
        geom = self.scene.geometry
        half_out = 4.0 * geom.square_size + 0.025
        z_top = geom.board_top_z
        cos_upright = self._cos_max_tilt
        cos_toppled = 0.65  # ~49.5 deg: unambiguously knocked over (beyond self-righting wobble)
        xpos = self.data.xpos
        xmat = self.data.xmat
        pieces = self.scene.pieces
        prev_up = self._piece_was_upright_on_board
        for i, bid in enumerate(self._piece_body_ids):
            px = float(xpos[bid, 0])
            py = float(xpos[bid, 1])
            pz = float(xpos[bid, 2])
            is_off = (abs(px) > half_out) or (abs(py) > half_out)
            up_z = float(xmat[bid, 8])
            if prev_up[i]:
                if (not is_off) and (up_z < cos_toppled) and (pz <= z_top + 0.035):
                    # Genuinely tipped / knocked over on the playing surface!
                    self._pieces_knocked[active] += 1
                    prev_up[i] = False
                elif is_off:
                    # Only count off-board throw if it's our OWN piece (never intentionally discarded)
                    # OR if an opponent piece isn't in the capture tray zone (e.g. flung off the +X/±Y side!)
                    if pieces[i].color == active or (px > 0.0 and up_z < cos_toppled):
                        self._pieces_knocked[active] += 1
                    prev_up[i] = False
            else:
                if (not is_off) and (up_z >= cos_upright) and (pz <= z_top + 0.015):
                    prev_up[i] = True

    def close(self) -> None:
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers.clear()


def make_board(config: Optional[GameConfig] = None) -> ChessBenchEnv:
    """Convenience constructor matching `env = make_board(config)`.

    Dispatches to `SapienChessBenchEnv` (NVIDIA PhysX 5 via `sapien 3`) when
    `config.sim_backend == "sapien"`.
    """
    cfg = config or GameConfig()
    if cfg.sim_backend == "sapien":
        from .sapien_env import SapienChessBenchEnv

        return SapienChessBenchEnv(config=cfg)
    if cfg.sim_backend != "mujoco":
        raise ValueError(
            f"Unsupported sim_backend={cfg.sim_backend!r}. Available backends: 'mujoco', 'sapien'."
        )
    return ChessBenchEnv(config=cfg)
