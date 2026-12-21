"""Time-Optimal Pick-and-Place Agent combining TOPP, 3D obstacle-aware arches, and ID feedforward."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from chessbench.chess_core import (
    ChessEngine,
    ChessState,
    Move,
    file_rank_to_square,
    make_chess_engine,
    square_to_file_rank,
)
from chessbench.chess_core.rules import make_piece_char
from chessbench.config import Color
from chessbench.env.ik import MinkRobotIK
from chessbench.env.types import EnvInfo, Observation, PieceStateObs, PrivilegedBoardObs, RobotAction
from .base import ChessAgent, register_agent
from .ponder import AsyncChessPonderer
from .topp import ObstacleCylinder, TimeOptimalTrajectory, plan_blended_3d_transfer, plan_fastest_3d_arch


@dataclass
class _ActionPhase:
    """One phase of a time-optimal manipulation sequence."""

    kind: str  # 'traj' | 'dwell'
    gripper: float
    traj: Optional[TimeOptimalTrajectory] = None
    target_pos: Optional[np.ndarray] = None
    target_yaw: Optional[float] = None
    target_tilt: float = 0.0
    target_tilt_az: Optional[float] = None
    pos_tol_xy: float = 0.0040
    pos_tol_z: float = 0.0050
    require_low_vel: bool = False
    max_settle_steps: int = 8
    dwell_steps: int = 0
    unstraddle_z: float = 0.0
    aux_gripper: Optional[float] = None
    track_piece_name: Optional[str] = None
    track_target_xy: Optional[Tuple[float, float]] = None
    verify_grasp: bool = False
    end_gripper_override: Optional[float] = None
    end_gripper_ticks: int = 0
    release_min_opening_m: float = 0.0
    wrist_refine_piece: Optional[PieceStateObs] = None
    wrist_refined: bool = False
    post_pinch_ctx: Optional[Dict[str, Any]] = None


class TimeOptimalPickPlaceAgent(ChessAgent):
    """Aggressive time-optimal robotic chess agent (`'optimal'`).

    Key improvements over box-waypoint pick-and-place baselines:
    1. **Stop-Free 3D C^2 Arches with Vertical Entry/Exit Tangents**: Eliminates all upper-corner
       stops (`8 -> 3` stops per move!), lifting vertically out of crowded ranks and curving
       directly into vertical touchdowns.
    2. **Board-Aware Minimum Clearance & Lateral Obstacle Bypass**: Skims just ~1.2 cm above
       empty lanes, hops minimally over short pawns, and evaluates left/right Bezier detours
       around tall Kings/Queens to pick the strictly minimum-time TOPP trajectory.
    3. **Exact Phase-Plane TOPP + Multi-Body Inverse-Dynamics Feedforward**: Solves time-optimal
       `s_dot(s)` under joint velocity, joint acceleration, and carried-piece slip/tip acceleration
       bounds, tracked via `mj_inverse` computed-torque pre-compensation.
    4. **Tour-Optimal Capture Tray Routing & In-Flight Gripper Pre-Shaping**: Chooses the closest
       free capture-tray slot minimizing `dist(victim, slot) + dist(slot, attacker)` and closes the
       plunger in-flight on the way to punch the chess clock.
    5. **Off-Turn Async Pondering + Oscillation-Free Safe-Zone Pre-Positioning**: Computes replies
       during the opponent's turn and parks motionless (`0.00 rad/s`) outside the board perimeter
       aligned with the predicted next piece file.
    """

    def __init__(
        self,
        engine_spec: str = "builtin:depth=2",
        engine: Optional[ChessEngine] = None,
        vel_scale: float = 0.96,
        acc_scale: float = 0.85,
        carry_horiz_acc_mps2: float = 11.5,
        carry_vert_acc_mps2: float = 14.5,
        empty_horiz_acc_mps2: float = 24.0,
        empty_vert_acc_mps2: float = 26.0,
        clear_lane_lift_m: float = 0.016,
        grasp_dwell_steps: int = 4,
        release_dwell_steps: int = 3,
        open_gripper_cmd: float = 0.0,
        use_feedforward: bool = True,
        flexible_grasp: bool = False,
        max_grasp_tilt_rad: float = 0.42,
        clock_punch_tilt_rad: float = 0.12,
        seed: int = 0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name or ("AngledOptimalAgent" if flexible_grasp else "TimeOptimalAgent"))
        self.engine = engine or make_chess_engine(engine_spec, seed=seed)
        self._ponderer = AsyncChessPonderer(engine_spec=engine_spec, seed=seed)

        self.vel_scale = float(vel_scale)
        self.acc_scale = float(acc_scale)
        self.carry_horiz_acc_mps2 = float(carry_horiz_acc_mps2)
        self.carry_vert_acc_mps2 = float(carry_vert_acc_mps2)
        self.empty_horiz_acc_mps2 = float(empty_horiz_acc_mps2)
        self.empty_vert_acc_mps2 = float(empty_vert_acc_mps2)
        self.clear_lane_lift_m = float(clear_lane_lift_m)
        self.grasp_dwell_steps = int(grasp_dwell_steps)
        self.release_dwell_steps = int(release_dwell_steps)
        self.open_gripper_cmd = float(open_gripper_cmd)
        self.use_feedforward = bool(use_feedforward)
        self.flexible_grasp = bool(flexible_grasp)
        self.max_grasp_tilt_rad = float(max_grasp_tilt_rad)
        self.clock_punch_tilt_rad = float(clock_punch_tilt_rad)

        self._ik: Optional[MinkRobotIK] = None
        self._v_max: np.ndarray = np.ones(6) * 6.0
        self._a_max: np.ndarray = np.ones(6) * 35.0
        self._kp: np.ndarray = np.ones(6) * 800.0
        self._kv: np.ndarray = np.ones(6) * 40.0

        self._phases: Deque[_ActionPhase] = deque()
        self._active_phase: Optional[_ActionPhase] = None
        self._traj_idx: int = 0
        self._settle_idx: int = 0
        self._dwell_idx: int = 0

        self._current_turn_fen: Optional[str] = None
        self._planned_move: Optional[Move] = None
        self._recovery_attempts: int = 0
        self._pre_clock_aborts: int = 0
        self._in_recovery_mode: bool = False
        self._staged_needs_replan: bool = False
        self._staged_chain_count: int = 0
        self._recovery_settle_wait: int = 0
        self._recovery_drift_replans: int = 0
        self._recovery_yaw_flip: bool = False
        self._recovery_piece_tries: Dict[str, int] = {}
        self._recent_failed_from_sqs: Dict[int, int] = {}
        self._used_capture_slots: List[np.ndarray] = []
        self._latest_obs: Optional[Observation] = None

        # Off-turn safe-zone pre-positioning state
        self._off_turn_traj: Optional[TimeOptimalTrajectory] = None
        self._off_turn_idx: int = 0
        self._off_turn_parked_q: Optional[np.ndarray] = None
        self._off_turn_parked_x: Optional[float] = None
        self._off_turn_y_cleared: bool = False

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        super().setup(color, env_info)
        self._used_capture_slots.clear()
        self._ik = MinkRobotIK(
            robot_type=env_info.robot_type,
            ee_type=env_info.ee_type,
            base_pos=tuple(float(v) for v in env_info.base_pos),
            base_yaw=env_info.base_yaw,
        )
        if env_info.max_joint_vel is not None:
            self._v_max = env_info.max_joint_vel * self.vel_scale
        else:
            self._v_max = np.ones(env_info.arm_dof) * 4.0
        if env_info.max_joint_acc is not None:
            self._a_max = env_info.max_joint_acc * self.acc_scale
        else:
            self._a_max = self._v_max * 6.0
        if env_info.actuator_kp is not None:
            self._kp = env_info.actuator_kp.copy()
        if env_info.actuator_kv is not None:
            self._kv = env_info.actuator_kv.copy()

    def _square_xy(self, sq: int, priv: PrivilegedBoardObs) -> Tuple[float, float]:
        f, r = square_to_file_rank(sq)
        return ((f - 3.5) * priv.square_size, (r - 3.5) * priv.square_size)

    def _find_piece_on_square(self, sq: int, priv: PrivilegedBoardObs) -> Optional[PieceStateObs]:
        for ps in priv.pieces:
            if ps.square == sq and not ps.is_off_board:
                return ps
        sx, sy = self._square_xy(sq, priv)
        best: Optional[PieceStateObs] = None
        best_d = priv.square_size * 0.85
        for ps in priv.pieces:
            if ps.is_off_board:
                continue
            d = float(np.hypot(ps.pos[0] - sx, ps.pos[1] - sy))
            if d < best_d:
                best_d = d
                best = ps
        return best

    @staticmethod
    def _corridor_clearance_profile(
        p0_xy: Sequence[float],
        p1_xy: Sequence[float],
        obstacles: Sequence[ObstacleCylinder],
        swept_r: float = 0.032,
    ) -> Tuple[float, float, bool]:
        """Inspect obstacles along the XY travel corridor `p0_xy -> p1_xy`.

        Returns `(start_obs_z, end_obs_z, lane_clear)`:
          - `start_obs_z`: max obstacle top Z inside the first 6.5 cm departure cone (`0.0` if wide open)
          - `end_obs_z`: max obstacle top Z inside the final 6.5 cm arrival cone (`0.0` if wide open)
          - `lane_clear`: True iff no obstacle intersects the straight XY swept corridor at all
        """
        dx = float(p1_xy[0]) - float(p0_xy[0])
        dy = float(p1_xy[1]) - float(p0_xy[1])
        dist = float(np.hypot(dx, dy))
        if dist < 1e-4 or not obstacles:
            return 0.0, 0.0, True
        ux, uy = dx / dist, dy / dist
        start_z = 0.0
        end_z = 0.0
        lane_clear = True
        for o in obstacles:
            rx = float(o.x) - float(p0_xy[0])
            ry = float(o.y) - float(p0_xy[1])
            proj = rx * ux + ry * uy
            if proj < -0.014 or proj > dist + 0.014:
                continue
            lat = abs(-rx * uy + ry * ux)
            if lat < (swept_r + float(o.radius)):
                lane_clear = False
                if proj <= 0.065:
                    start_z = max(start_z, float(o.z_top))
                if proj >= dist - 0.065:
                    end_z = max(end_z, float(o.z_top))
        return start_z, end_z, lane_clear

    def _build_obstacles(
        self,
        priv: PrivilegedBoardObs,
        exclude_names: Sequence[str],
    ) -> List[ObstacleCylinder]:
        excl = set(exclude_names)
        obs_list: List[ObstacleCylinder] = []
        for ps in priv.pieces:
            if ps.body_name in excl:
                continue
            eff_h = float(ps.height) if ps.is_upright else max(0.018, 2.0 * float(ps.radius))
            obs_list.append(
                ObstacleCylinder(
                    x=float(ps.pos[0]),
                    y=float(ps.pos[1]),
                    radius=max(float(ps.radius), float(ps.crown_radius)),
                    z_top=float(ps.pos[2]) + eff_h,
                )
            )
        # Also model chess clock housing so empty/carrying paths don't clip the clock side
        clk = priv.my_clock_button_pos
        obs_list.append(ObstacleCylinder(x=float(clk[0]), y=0.0, radius=0.055, z_top=0.058))
        return obs_list

    def _select_best_capture_slot(
        self,
        victim_xy: Tuple[float, float],
        next_pick_xy: Tuple[float, float],
        priv: PrivilegedBoardObs,
    ) -> np.ndarray:
        """Choose unoccupied capture tray slot minimizing `dist(victim -> slot -> attacker)`."""
        assert self.env_info is not None
        offboard_positions = [
            ps.pos[:2] for ps in priv.pieces if ps.is_off_board
        ] + list(self._used_capture_slots)
        best_slot = priv.my_next_capture_slot_pos
        best_cost = float("inf")
        v_arr = np.array(victim_xy, dtype=np.float64)
        n_arr = np.array(next_pick_xy, dtype=np.float64)

        for slot in self.env_info.capture_slots:
            s_xy = slot[:2]
            occupied = any(float(np.linalg.norm(s_xy - op)) < 0.034 for op in offboard_positions)
            if occupied:
                continue
            cost = float(np.linalg.norm(v_arr - s_xy) + np.linalg.norm(s_xy - n_arr))
            if cost < best_cost:
                best_cost = cost
                best_slot = slot
        self._used_capture_slots.append(best_slot[:2].copy())
        if len(self._used_capture_slots) > 16:
            self._used_capture_slots = self._used_capture_slots[-12:]
        return best_slot.copy()

    @staticmethod
    def _choose_clearance_yaw(
        xy: Tuple[float, float],
        obstacles: Sequence[ObstacleCylinder],
        preferred_yaw: float,
    ) -> float:
        """Select axis-aligned yaw in `{0.0 (±X fingers), pi/2 (±Y fingers)}` maximizing finger clearance.

        Staying within `{0.0, pi/2}` guarantees square alignment with `box` piece flat faces while
        opening the parallel-jaw fingers into empty ranks/files rather than into adjacent pieces!
        """
        cx, cy = xy
        pen_x = 0.0  # penalty when fingers open along ±X (yaw = 0.0)
        pen_y = 0.0  # penalty when fingers open along ±Y (yaw = pi/2)
        for o in obstacles:
            dx = abs(o.x - cx)
            dy = abs(o.y - cy)
            if dx < 1e-3 and dy < 1e-3:
                continue
            if dx < 0.064 and dy < 0.026:
                pen_x += 0.064 - dx
            if dy < 0.064 and dx < 0.026:
                pen_y += 0.064 - dy
        if abs(pen_x - pen_y) < 0.004:
            return preferred_yaw
        return 0.0 if pen_x < pen_y else float(0.5 * np.pi)

    def _choose_openarm_sweep_start_yaw(
        self,
        start_yaw: float,
        end_yaw: float,
        p_start: np.ndarray,
        p_end: np.ndarray,
        seed_q: np.ndarray,
    ) -> float:
        """Keep shortest `<= 90 deg` jaw rotation unless `oa_j5` (`±90 deg`) clips (`fk_err >= 3 mm`), then flip pi-direction!"""
        if (
            self.env_info is None
            or self._ik is None
            or self.env_info.ee_type in ("dual_grip", "suction")
        ):
            return start_yaw
        # NEVER shift `start_yaw` by ±pi away from the robot's actual current wrist angle (that caused 180-deg
        # step-jumps on knot 0 & 360-deg joint-limit helicopter unwinds!). For non-OpenArm arms, leave `start_yaw`
        # intact and let `topp.py`'s `symmetric_yaw_180` choose the optimal ±pi branch for `end_yaw` instead!
        if self.env_info.robot_type != "openarm":
            return float(start_yaw)
        base_sy = float(end_yaw + np.arctan2(np.sin(start_yaw - end_yaw), np.cos(start_yaw - end_yaw)))
        if base_sy - end_yaw > 0.5 * np.pi:
            base_sy -= float(np.pi)
        elif base_sy - end_yaw < -0.5 * np.pi:
            base_sy += float(np.pi)
        if abs(end_yaw - base_sy) <= 0.25:
            return base_sy

        def _chain_max_err(sy_cand: float) -> float:
            q_c = seed_q
            m_err = 0.0
            for al in (0.25, 0.50, 0.75, 1.00):
                pt_c = (1.0 - al) * p_start + al * p_end
                yw_c = (1.0 - al) * sy_cand + al * end_yaw
                q_c = self._ik.solve_grasp_ik(pt_c, seed_q=q_c, desired_world_yaw=yw_c)
                fk_c, _ = self._ik.forward_kinematics(q_c)
                m_err = max(m_err, float(np.linalg.norm(fk_c - pt_c)))
            return m_err

        err_base = _chain_max_err(base_sy)
        if err_base < 0.0030:
            return base_sy

        alt_sy = base_sy - float(np.pi) if end_yaw < base_sy else base_sy + float(np.pi)
        if abs(end_yaw - alt_sy) <= float(0.85 * np.pi):
            if _chain_max_err(alt_sy) + 0.002 < err_base:
                return alt_sy
        return base_sy

    def _select_safe_grasp_pose(
        self,
        xy: Tuple[float, float],
        z_grasp: float,
        obstacles: Sequence[ObstacleCylinder],
        preferred_yaw: float,
    ) -> Tuple[float, float, float]:
        """Choose `(jaw_yaw, tilt_rad, tilt_azimuth)` respecting finger leveling, box faces, & neighbor shadow cones."""
        base_yaw = self._choose_clearance_yaw(xy, obstacles, preferred_yaw)
        if self.env_info is not None and self._ik is not None and self.env_info.robot_type == "openarm":
            t_oa, az_oa = self._ik.openarm_ergonomic_signed_tilt(
                np.array([float(xy[0]), float(xy[1]), float(z_grasp)], dtype=np.float64)
            )
            return base_yaw, t_oa, az_oa

        if (
            not self.flexible_grasp
            or self.env_info is None
            or self._ik is None
            or self.env_info.ee_type == "suction"
            or self.env_info.robot_type == "scara"
        ):
            return base_yaw, 0.0, 0.0

        cx, cy = xy
        # Use turret J1 axis (`base_pos`) for 6-DOF industrial arms so radial tilt keeps J4 == 0 (zero barrel roll!),
        # and shoulder origin for 7-DOF humanoid OpenArm.
        origin_xy = (
            self._ik._shoulder_pos_world[:2]
            if self.env_info.robot_type == "openarm"
            else self.env_info.base_pos[:2]
        )
        ray = np.array([cx - float(origin_xy[0]), cy - float(origin_xy[1])], dtype=np.float64)
        dist = float(np.linalg.norm(ray))
        ray_az = float(np.arctan2(ray[1], ray[0]))
        if dist <= 0.25:
            return base_yaw, 0.0, ray_az

        des_tilt = float(np.clip((dist - 0.25) * 1.85, 0.0, self.max_grasp_tilt_rad))

        # Key robotics insight: tilting IN THE TURRET PLANE (`tilt_az = ray_az`) with jaw fingers perpendicular
        # to `ray_az` (`radial_yaw = ray_az - base_yaw`) keeps BOTH fingertips level (`delta_z = 0`), sets
        # `J4 == 0` AND `J6 == 0` (zero out-of-plane wrist roll excursion!), and shortens J2/J3/J5 travel!
        radial_yaw = float(ray_az - self.env_info.base_yaw)

        # Check lateral finger-opening clearance at `radial_yaw` (fingers open along `[-cos(psi), -sin(psi)]`)
        f_dir = np.array([np.cos(radial_yaw), np.sin(radial_yaw)], dtype=np.float64)
        p_dir = np.array([-f_dir[1], f_dir[0]], dtype=np.float64)
        radial_clear = True
        if radial_clear:
            for o in obstacles:
                rel = np.array([o.x - cx, o.y - cy], dtype=np.float64)
                if np.hypot(rel[0], rel[1]) < 1e-3:
                    continue
                if abs(float(np.dot(rel, f_dir))) < 0.062 and abs(float(np.dot(rel, p_dir))) < 0.025:
                    radial_clear = False
                    break

        if radial_clear:
            chosen_yaw = radial_yaw
            tilt_az = ray_az
            safe_tilt = des_tilt
        else:
            # On `box` pieces or crowded orthogonal canyons, only tilt when `base_yaw` is nearly radial (`|radial_yaw| < 18 deg`)
            # so we never induce large out-of-plane J4 forearm roll!
            if abs(base_yaw) < 0.25 and abs(radial_yaw) < 0.32:
                chosen_yaw = base_yaw
                tilt_az = ray_az
                safe_tilt = des_tilt * float(np.cos(radial_yaw))
            else:
                return base_yaw, 0.0, ray_az

        # Neighbor-piece oblique shadow cone check: ensure coaxial tilted approach clears every front neighbor crown!
        back_dir = np.array([-np.cos(tilt_az), -np.sin(tilt_az)], dtype=np.float64)
        perp_dir = np.array([-back_dir[1], back_dir[0]], dtype=np.float64)
        for o in obstacles:
            rel = np.array([o.x - cx, o.y - cy], dtype=np.float64)
            d_front = float(np.dot(rel, back_dir))
            if d_front <= 0.010 or d_front > 0.180:
                continue
            d_lat = abs(float(np.dot(rel, perp_dir)))
            if d_lat >= 0.032 + o.radius:
                continue
            horiz_gap = max(0.0, d_front - (0.024 + o.radius))
            vert_rise = max(0.008, (o.z_top + 0.018) - z_grasp)
            obs_max_tilt = float(np.arctan(horiz_gap / vert_rise))
            if obs_max_tilt < safe_tilt:
                safe_tilt = obs_max_tilt
                if safe_tilt < 0.04:
                    return base_yaw, 0.0, tilt_az

        return chosen_yaw, float(safe_tilt), float(tilt_az)

    def _append_pick_and_place(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        piece: PieceStateObs,
        dest_xyz_base: np.ndarray,
        priv: PrivilegedBoardObs,
        already_excluded: List[str],
        virtual_placed_obs: List[ObstacleCylinder],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Plan time-optimal approach arch -> clamp -> carry arch -> release -> vertical un-straddle."""
        assert self._ik is not None and self.env_info is not None
        is_suction = self.env_info.ee_type == "suction"
        if (not is_suction) and (not piece.is_upright):
            return self._append_fallen_piece_recovery(
                phases, cur_pos, cur_q, piece, dest_xyz_base, priv, already_excluded, virtual_placed_obs
            )
        in_rec = bool(getattr(self, "_in_recovery_mode", False))
        g_open = 0.0 if (is_suction or in_rec) else self.open_gripper_cmd
        eff_v_max = self._v_max * (0.80 if in_rec else 1.0)
        eff_a_max = self._a_max * (0.72 if in_rec else 1.0)
        eff_carry_h = self.carry_horiz_acc_mps2 * (0.68 if in_rec else 1.0)
        eff_carry_v = self.carry_vert_acc_mps2 * (0.72 if in_rec else 1.0)
        eff_blend_app = 0.006 if in_rec else 0.020
        eff_grasp_dwell = self.grasp_dwell_steps + (2 if in_rec else 0)

        px, py = float(piece.pos[0]), float(piece.pos[1])
        if is_suction:
            grasp_offset_z = piece.height + 0.002
            hang_empty = 0.002
        else:
            grasp_offset_z = (
                float(piece.grasp_pos[2] - piece.pos[2])
                if piece.is_upright
                else max(0.015, piece.radius + 0.006)
            )
            hang_empty = 0.013

        is_large_arm = abs(float(self.env_info.base_pos[1])) > 0.40
        extra_c = 0.016 if is_large_arm else 0.0

        tx, ty, tz = float(dest_xyz_base[0]), float(dest_xyz_base[1]), float(dest_xyz_base[2])
        flight_yaw = 0.0 if abs(tx - px) >= abs(ty - py) else float(0.5 * np.pi)
        all_obs = self._build_obstacles(priv, exclude_names=[*already_excluded, piece.body_name]) + list(virtual_placed_obs)

        p_pick = np.array([px, py, float(piece.pos[2]) + grasp_offset_z], dtype=np.float64)
        p_place = np.array([tx, ty, tz + grasp_offset_z + 0.0012], dtype=np.float64)

        pick_yaw, pick_tilt, pick_az = self._select_safe_grasp_pose(
            (px, py), float(p_pick[2]), all_obs, flight_yaw
        )
        pick_tilt_az: Optional[float] = None
        if bool(getattr(self, "_recovery_yaw_flip", False)) and abs(pick_tilt) < 0.05:
            pick_yaw = float(np.arctan2(np.sin(pick_yaw + 0.5 * np.pi), np.cos(pick_yaw + 0.5 * np.pi)))
        # Inner-dead-zone / outer-rim reach guard: if vertical pick misses `p_pick` by > 6 mm (e.g. piece
        # dropped 10 cm from robot pedestal!), automatically search an exact < 4 mm angled reach!
        if (not is_suction) and self.env_info.robot_type not in ("scara",):
            q_vchk = self._ik.solve_grasp_ik(
                p_pick, seed_q=None, desired_world_yaw=pick_yaw, tilt_rad=pick_tilt, tilt_azimuth_world=None
            )
            fk_vchk, _ = self._ik.forward_kinematics(q_vchk)
            if float(np.linalg.norm(fk_vchk - p_pick)) > 0.006:
                orig_xy = (
                    self._ik._shoulder_pos_world[:2]
                    if self.env_info.robot_type == "openarm"
                    else self.env_info.base_pos[:2]
                )
                r_az_p = float(np.arctan2(py - float(orig_xy[1]), px - float(orig_xy[0])))
                best_ang: Optional[Tuple[float, float, float, float]] = None
                for t_c in (0.45, 0.65, 0.85):
                    for d_a in (np.pi, 0.5 * np.pi, -0.5 * np.pi, 0.0):
                        az_c = r_az_p + d_a
                        yaw_c = az_c + 0.5 * np.pi
                        q_ac = self._ik.solve_grasp_ik(
                            p_pick, seed_q=None, desired_world_yaw=yaw_c, tilt_rad=t_c, tilt_azimuth_world=az_c, max_iters=28
                        )
                        fk_ac, _ = self._ik.forward_kinematics(q_ac)
                        e_ac = float(np.linalg.norm(fk_ac - p_pick))
                        if e_ac < 0.0045 and (best_ang is None or e_ac < best_ang[0]):
                            best_ang = (e_ac, yaw_c, t_c, az_c)
                    if best_ang is not None and best_ang[0] < 0.0025:
                        break
                if best_ang is not None:
                    _, pick_yaw, pick_tilt, pick_az = best_ang
                    pick_tilt_az = pick_az
        raw_place_yaw, raw_place_tilt, place_az = self._select_safe_grasp_pose(
            (tx, ty), float(p_place[2]), all_obs, flight_yaw
        )
        # Allow a gentle <=12.5 deg radial pitch on far-rank placements (`dist > 0.34m`), which shortens
        # upper-arm extension by ~3.8 cm while releasing flat-base pieces cleanly within FIDE upright tolerance!
        place_dist = float(np.hypot(tx - float(self.env_info.base_pos[0]), ty - float(self.env_info.base_pos[1])))
        if self.flexible_grasp and place_dist > 0.34 and raw_place_tilt > 0.05:
            place_yaw = raw_place_yaw
            place_tilt = min(0.22, raw_place_tilt * 0.55)
        else:
            place_yaw = self._choose_clearance_yaw((tx, ty), all_obs, flight_yaw)
            place_tilt = 0.0

        # Coaxial approach/extract collar along `-tool_z` (`[0, 0, +1]` when `tilt == 0`)
        pick_up_dir = np.array(
            [-np.cos(pick_az) * np.sin(pick_tilt), -np.sin(pick_az) * np.sin(pick_tilt), np.cos(pick_tilt)],
            dtype=np.float64,
        )
        place_up_dir = np.array(
            [-np.cos(place_az) * np.sin(place_tilt), -np.sin(place_az) * np.sin(place_tilt), np.cos(place_tilt)],
            dtype=np.float64,
        )
        h_pre_pick = (float(piece.pos[2]) + piece.height + hang_empty + 0.020 + extra_c) - float(p_pick[2])
        # Direct low-altitude open-lane collar sizing: only climb high when obstacles actually block departure/arrival!
        start_obs_z, end_obs_z, carry_lane_clear = self._corridor_clearance_profile(
            (px, py), (tx, ty), all_obs, swept_r=max(0.026, float(piece.radius) + 0.014)
        )
        _, _, app_lane_clear = self._corridor_clearance_profile(
            (float(cur_pos[0]), float(cur_pos[1])), (px, py), all_obs, swept_r=0.030
        )
        h_pre_pick_full = (float(piece.pos[2]) + piece.height + hang_empty + (0.014 if in_rec else 0.008) + extra_c) - float(p_pick[2])
        if in_rec or start_obs_z > 0.0:
            req_z_start = max(start_obs_z + grasp_offset_z + 0.015, float(piece.pos[2]) + piece.height + 0.016 + extra_c) if in_rec else (start_obs_z + grasp_offset_z + 0.015)
            h_post_pick = max(0.022, req_z_start - float(p_pick[2]))
        else:
            # Open departure lane: skim just 1.6 cm above the board instead of lifting above the piece's full height!
            h_post_pick = 0.016 + extra_c
        if in_rec or end_obs_z > 0.0:
            req_z_end = max(end_obs_z + grasp_offset_z + 0.015, tz + piece.height + 0.016 + extra_c) if in_rec else (end_obs_z + grasp_offset_z + 0.015)
            h_pre_place = max(0.022, req_z_end - float(p_place[2]))
        else:
            h_pre_place = 0.016 + extra_c
        p_pre_pick = p_pick + max(0.020, h_pre_pick_full) * pick_up_dir
        p_post_pick = p_pick + h_post_pick * pick_up_dir
        p_pre_place = p_place + h_pre_place * place_up_dir

        # Optional un-straddle collar at start if `cur_pos` is currently down at a previously placed piece!
        start_collar: Optional[np.ndarray] = None
        prev_rel_yaw = getattr(self, "_last_release_yaw", 0.0)
        prev_rel_tilt = getattr(self, "_last_release_tilt", 0.0)
        if cur_pos[2] < 0.115:
            start_collar = np.array([cur_pos[0], cur_pos[1], min(0.118, max(float(cur_pos[2]) + 0.028, getattr(self, "_last_release_top_z", 0.108)))], dtype=np.float64)

        # 1. SINGLE STOP-FREE BLENDED TOPP TRAJECTORY: (start_collar) -> 3D Arch -> Pre-Pick Fillet -> Coaxial Plunge!
        traj_approach = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=start_collar,
            p_end_collar=p_pre_pick,
            p_end=p_pick,
            seed_q=cur_q,
            obstacles=all_obs,
            v_max=eff_v_max,
            a_max=eff_a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.032,
            bottom_hang_offset=hang_empty,
            min_arch_lift=0.014 if in_rec else (0.004 if app_lane_clear else 0.008),
            collar_blend_radius=eff_blend_app,
            max_cart_vel=3.2 if in_rec else 4.0,
            max_cart_horiz_acc=self.empty_horiz_acc_mps2 * (0.75 if in_rec else 1.0),
            max_cart_vert_acc=self.empty_vert_acc_mps2 * (0.75 if in_rec else 1.0),
            start_yaw=(
                self._ik.extract_world_yaw(cur_q)
                if (self.env_info.robot_type == "openarm" and start_collar is None)
                else (prev_rel_yaw if start_collar is not None else 0.0)
            ),
            end_yaw=pick_yaw,
            lock_yaw_until_collar=(start_collar is not None),
            lock_yaw_after_collar=True,
            try_lateral_bypasses=True,
            initial_q=cur_q if start_collar is None else None,
            start_tilt=prev_rel_tilt if start_collar is not None else 0.0,
            end_tilt=pick_tilt,
            start_tilt_az=None,
            end_tilt_az=pick_tilt_az,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_open,
                traj=traj_approach,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt,
                target_tilt_az=pick_tilt_az,
                pos_tol_xy=0.0032,
                pos_tol_z=0.0040,
                require_low_vel=True,
                max_settle_steps=6,
            )
        )

        # 2. Clamp piece firmly
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt,
                target_tilt_az=pick_tilt_az,
                dwell_steps=eff_grasp_dwell,
            )
        )

        # 3. SINGLE STOP-FREE BLENDED TOPP TRAJECTORY: Coaxial Extract -> Fillet -> 3D Carry Arch -> Fillet -> Vertical Touchdown!
        carry_start_yaw = self._choose_openarm_sweep_start_yaw(
            pick_yaw, place_yaw, p_post_pick, p_place, traj_approach.q[-1]
        )
        traj_carry = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_pick,
            p_start_collar=p_post_pick,
            p_end_collar=p_pre_place,
            p_end=p_place,
            seed_q=traj_approach.q[-1],
            obstacles=all_obs,
            v_max=eff_v_max,
            a_max=eff_a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.032,
            bottom_hang_offset=grasp_offset_z,
            min_arch_lift=0.005 if (carry_lane_clear and not in_rec) else (self.clear_lane_lift_m + (0.008 if in_rec else 0.0)),
            collar_blend_radius=0.022,
            max_cart_vel=2.4 if in_rec else 2.8,
            max_cart_horiz_acc=eff_carry_h,
            max_cart_vert_acc=eff_carry_v,
            start_yaw=carry_start_yaw,
            end_yaw=place_yaw,
            lock_yaw_until_collar=True,
            lock_yaw_after_collar=True,
            try_lateral_bypasses=True,
            start_tilt=pick_tilt,
            end_tilt=place_tilt,
            start_tilt_az=pick_tilt_az,
            end_tilt_az=pick_tilt_az if (pick_tilt_az is not None and place_tilt < 0.01) else None,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=1.0,
                traj=traj_carry,
                target_pos=p_place,
                target_yaw=place_yaw,
                target_tilt=place_tilt,
                pos_tol_xy=0.0030,
                pos_tol_z=0.0035,
                require_low_vel=True,
                max_settle_steps=6,
            )
        )

        # 4. Release piece cleanly
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=g_open,
                target_pos=p_place,
                target_yaw=place_yaw,
                target_tilt=place_tilt,
                dwell_steps=self.release_dwell_steps,
            )
        )

        # Track placed obstacle and return current pose (still at `p_place`; next phase un-straddles seamlessly without stopping!)
        already_excluded.append(piece.body_name)
        virtual_placed_obs.append(
            ObstacleCylinder(
                x=tx,
                y=ty,
                radius=float(piece.radius),
                z_top=tz + float(piece.height),
            )
        )
        # Stash last release yaw/tilt so next unstraddle locks pose while lifting clear
        self._last_release_yaw = place_yaw
        self._last_release_tilt = place_tilt
        self._last_release_tilt_az = None
        self._last_release_top_z = tz + float(piece.height) + hang_empty + 0.020
        return p_place, traj_carry.q[-1].copy()

    def _append_fallen_piece_recovery(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        piece: PieceStateObs,
        dest_xyz_base: np.ndarray,
        priv: PrivilegedBoardObs,
        already_excluded: List[str],
        virtual_placed_obs: List[ObstacleCylinder],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Verified SE(3) fallen-piece uprighting: pinch horizontal barrel, verify crown orientation via FK,
        search 8 azimuths for a steep upright placement (`>= 75 deg`, releasing within `15 deg` of vertical),
        and settle flush on `board_top_z` across all robots (FANUC, OpenArm, Agilus, UR5e, Yaskawa) and piece styles!
        """
        assert self._ik is not None and self.env_info is not None
        import mujoco

        rmat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rmat, np.asarray(piece.quat, dtype=np.float64))
        axis_w = rmat.reshape(3, 3)[:, 2]  # Local +Z axis (base -> crown) in world frame

        try_key = (
            f"est_{piece.color.value}_{piece.piece_type.value}"
            if piece.body_name.startswith("est_")
            else piece.body_name
        )
        rec_tries = int(self._recovery_piece_tries.get(try_key, 1))

        # Adaptive multi-candidate fallen grasp search: score `(grip_frac, yaw_off)` against neighbor
        # finger-footprint clearance, clock-housing clearance, and retry rotation so descending jaws
        # NEVER plow into adjacent upright pieces and retries actively adapt instead of repeating a failed grab!
        all_obs = self._build_obstacles(priv, exclude_names=[*already_excluded, piece.body_name]) + list(virtual_placed_obs)
        has_overhang = float(piece.crown_radius) > max(float(piece.waist_radius), 0.001) + 0.0012
        base_f = 0.34 if (piece.asymmetric_snout or has_overhang) else 0.48
        near_clock_rough = float(piece.pos[0]) >= 0.220 and abs(float(piece.pos[1])) <= 0.140
        # Keep grip fractions tightly on the solid cylindrical stem for tapered pieces (never conical
        # tips that wedge-shoot pieces!), while allowing uniform-radius barrels to slide freely along
        # their constant-radius body (`0.22..0.76`) to clear nearby upright pieces!
        is_uniform_geom = (
            abs(float(piece.crown_radius) - float(piece.waist_radius)) < 0.0012
            and not piece.asymmetric_snout
        )
        if near_clock_rough:
            frac_pool = [0.16, 0.26, base_f, 0.44]
        elif is_uniform_geom:
            frac_pool = [0.48, 0.36, 0.64, 0.28, 0.74]
        elif piece.asymmetric_snout or has_overhang:
            frac_pool = [0.34, 0.30, 0.38, 0.26]
        else:
            frac_pool = [0.46, 0.38, 0.52, 0.32]
        if rec_tries >= 2:
            shift = (rec_tries - 1) % len(frac_pool)
            frac_pool = frac_pool[shift:] + frac_pool[:shift]

        barrel_az = float(np.arctan2(axis_w[1], axis_w[0]))
        perp_yaw_w = float(np.arctan2(np.sin(barrel_az + 0.5 * np.pi), np.cos(barrel_az + 0.5 * np.pi)))
        # Strictly perpendicular barrel pinch (0 deg) on tapered/Staunton pieces to prevent axial wedge-shooting;
        # on uniform cylinders lying right outside the wooden table rim, allow oblique jaw angles so fingers clear the wall!
        off_board_table_rough = float(piece.pos[2]) < float(priv.board_top_z) - 0.004
        yaw_off_pool = (0.0, 0.42, -0.42, 0.78, -0.78) if (is_uniform_geom and off_board_table_rough) else (0.0,)
        v_xy = np.asarray(piece.lin_vel[:2], dtype=np.float64)
        spd_xy = float(np.linalg.norm(v_xy))
        lead_xy = np.clip(0.45 * v_xy, -0.035, 0.035) if (0.005 < spd_xy <= 0.16) else np.zeros(2, dtype=np.float64)

        best_cand: Optional[Tuple[float, float, np.ndarray, float]] = None
        for f_idx, f_cand in enumerate(frac_pool):
            w_cand = np.asarray(piece.pos, dtype=np.float64) + (f_cand * float(piece.height)) * axis_w
            w_cand[:2] = w_cand[:2] + lead_xy
            # Clock housing clearance penalty (`[0.278..0.425] x [-0.112..+0.112]`)
            clk_pen = 0.0
            if float(w_cand[0]) >= 0.248 and abs(float(w_cand[1])) <= 0.132 and float(w_cand[2]) < 0.040:
                dx_clk = max(0.0, 0.278 - float(w_cand[0]), float(w_cand[0]) - 0.425)
                dy_clk = max(0.0, abs(float(w_cand[1])) - 0.112)
                clr_clk = float(np.hypot(dx_clk, dy_clk))
                if clr_clk < 0.026:
                    clk_pen += 8.0 * (0.026 - clr_clk) * 100.0
            for y_off in yaw_off_pool:
                yw = float(np.arctan2(np.sin(perp_yaw_w + y_off), np.cos(perp_yaw_w + y_off)))
                # Exact FK tool-Y jaw opening axis in world XY: at `yw = 0`, jaws open along `±X`;
                # at `yw = pi/2`, jaws open along `±Y`! So `jaw_dir = [cos(yw), sin(yw)]`.
                jaw_dir = np.array([np.cos(yw), np.sin(yw)], dtype=np.float64)
                side_dir = np.array([-np.sin(yw), np.cos(yw)], dtype=np.float64)
                jaw_half_fp = 0.034 if self.env_info.ee_type == "robotiq" else 0.030
                nb_pen = 0.0
                for o in all_obs:
                    rel_o = np.array([o.x - float(w_cand[0]), o.y - float(w_cand[1])], dtype=np.float64)
                    d_j = abs(float(np.dot(rel_o, jaw_dir)))
                    d_s = abs(float(np.dot(rel_o, side_dir)))
                    if d_j < (jaw_half_fp + o.radius) and d_s < (0.016 + o.radius):
                        nb_pen += 25.0 + 300.0 * ((jaw_half_fp + o.radius - d_j) + (0.016 + o.radius - d_s))
                # Check wooden board-frame collision (`[-0.228..+0.228]^2`) including full outer finger-spine
                # extent (`±38 mm`) so pieces lying outside the rim rotate jaws clear of `board_frame_col`!
                rim_pen = 0.0
                if float(piece.pos[2]) < float(priv.board_top_z) - 0.004:
                    for s_j in (-0.038, -0.025, 0.025, 0.038):
                        fx_j = float(w_cand[0]) + s_j * float(jaw_dir[0])
                        fy_j = float(w_cand[1]) + s_j * float(jaw_dir[1])
                        if abs(fx_j) <= 0.232 and abs(fy_j) <= 0.232:
                            pen_d = min(0.232 - abs(fx_j), 0.232 - abs(fy_j))
                            rim_pen += 60.0 + 400.0 * pen_d
                # Mild preference for nominal grip_frac and perpendicular barrel pinch when obstacle-free
                pref_pen = 0.35 * f_idx + (0.0 if abs(y_off) < 0.05 else (0.8 if abs(y_off) < 0.5 else 4.5))
                tot_cost = nb_pen + clk_pen + rim_pen + pref_pen
                if best_cand is None or tot_cost < best_cand[0]:
                    best_cand = (tot_cost, f_cand, w_cand.copy(), yw)

        assert best_cand is not None
        _, grip_frac, waist, pick_yaw_w = best_cand

        clock_near = (float(waist[0]) >= 0.256 and abs(float(waist[1])) <= 0.128 and float(waist[2]) < 0.036)
        on_board_surf = (
            float(piece.pos[2]) >= float(priv.board_top_z) - 0.004
            and abs(float(waist[0])) <= 0.222
            and abs(float(waist[1])) <= 0.222
        )
        floor_z = priv.board_top_z if on_board_surf else 0.000
        # ParallelJawEE/Robotiq/FinRay pads extend 11.0 mm below TCP (`ee_site`): keep TCP >= `floor_z + 12.2 mm`
        # on the board, and `+14.5 mm` on the z=0 table so 2 mm tracking sag NEVER jams finger tips into the floor!
        if not on_board_surf:
            z_floor_pad = 0.0142 if rec_tries >= 2 else 0.0148
        else:
            z_floor_pad = 0.0114 if rec_tries >= 2 else 0.0124
        p_pick = np.array(
            [float(waist[0]), float(waist[1]), max(floor_z + z_floor_pad, float(waist[2]))],
            dtype=np.float64,
        )

        # If tucked directly against the chess clock's `-X` wall, orient jaw opening along `±Y` (`yaw = pi/2`)
        # so neither finger hangs up on the clock housing!
        if clock_near and float(p_pick[0]) >= 0.252:
            pick_yaw_w = 0.5 * np.pi
            p_pick[0] = min(float(p_pick[0]), 0.268)

        # If a fallen piece lies on the z=0 table outside the wooden board rim (`0.222..0.305`),
        # nudge slightly away from the rim wall and trim finger pre-opening so the board-side finger pad
        # never jams on `board_frame_col` (fixes off-board Rook/Queen rim slams)!
        near_board_rim_table = (
            (not on_board_surf)
            and (not clock_near)
            and (not near_clock_rough)
            and not (float(p_pick[0]) > 0.215 and abs(float(p_pick[1])) < 0.145)
            and float(piece.pos[2]) < float(priv.board_top_z) - 0.004
            and (0.222 < max(abs(float(p_pick[0])), abs(float(p_pick[1]))) < 0.305)
        )
        is_oa = self.env_info.robot_type == "openarm"
        base_off = 0.0 if is_oa else float(self.env_info.base_yaw - 0.5 * np.pi)
        pick_yaw = float(np.arctan2(np.sin(pick_yaw_w - base_off), np.cos(pick_yaw_w - base_off)))

        tx, ty, tz = float(dest_xyz_base[0]), float(dest_xyz_base[1]), float(dest_xyz_base[2])
        is_tray_dest = abs(tx) > 0.23 or abs(ty) > 0.23

        # On humanoid OpenArm reaching far Rank 7/8 (`auto_tilt > 0.10`), keep approach coaxial with ergonomic
        # outward pitch and lift TCP slightly so the pitched fingertips clear the board cleanly without dipping!
        pick_tilt_f = 0.0
        pick_tilt_az_f: Optional[float] = None
        pick_up_f = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if is_oa:
            oa_t, oa_az = self._ik.openarm_ergonomic_signed_tilt(p_pick)
            if abs(oa_t) > 0.10:
                pick_tilt_f = float(oa_t)
                pick_up_f = np.array(
                    [-np.cos(oa_az) * np.sin(oa_t), -np.sin(oa_az) * np.sin(oa_t), np.cos(oa_t)],
                    dtype=np.float64,
                )
                if is_tray_dest or bool(getattr(self, "_recovery_yaw_flip", False)):
                    pick_yaw = float(np.arctan2(np.sin(oa_az + 0.5 * np.pi), np.cos(oa_az + 0.5 * np.pi)))
                else:
                    p_pick[2] += 0.006 * abs(float(np.sin(oa_t)))
        elif self.env_info.robot_type != "scara":
            # Inner-dead-zone / pedestal-edge / outer-rim angled-pick reach guard:
            q_fchk = self._ik.solve_grasp_ik(
                p_pick, seed_q=None, desired_world_yaw=pick_yaw, tilt_rad=0.0, tilt_azimuth_world=None
            )
            fk_fchk, _ = self._ik.forward_kinematics(q_fchk)
            if float(np.linalg.norm(fk_fchk - p_pick)) > 0.0055:
                orig_f = self.env_info.base_pos[:2]
                r_az_f = float(np.arctan2(float(p_pick[1]) - float(orig_f[1]), float(p_pick[0]) - float(orig_f[0])))
                best_ang_f: Optional[Tuple[float, float, float, float]] = None
                for t_c in (0.38, 0.56, 0.74, 0.92):
                    for d_a in (np.pi, 0.5 * np.pi, -0.5 * np.pi, 0.0):
                        az_c = r_az_f + d_a
                        yaw_c = az_c + 0.5 * np.pi
                        q_ac = self._ik.solve_grasp_ik(
                            p_pick, seed_q=None, desired_world_yaw=yaw_c, tilt_rad=t_c, tilt_azimuth_world=az_c, max_iters=28
                        )
                        fk_ac, _ = self._ik.forward_kinematics(q_ac)
                        e_ac = float(np.linalg.norm(fk_ac - p_pick))
                        if e_ac < 0.0050 and (best_ang_f is None or e_ac < best_ang_f[0]):
                            best_ang_f = (e_ac, yaw_c, t_c, az_c)
                    if best_ang_f is not None and best_ang_f[0] < 0.0025:
                        break
                if best_ang_f is not None:
                    _, pick_yaw, pick_tilt_f, pick_tilt_az_f = best_ang_f
                    pick_up_f = np.array(
                        [
                            -np.cos(pick_tilt_az_f) * np.sin(pick_tilt_f),
                            -np.sin(pick_tilt_az_f) * np.sin(pick_tilt_f),
                            np.cos(pick_tilt_f),
                        ],
                        dtype=np.float64,
                    )

        if near_board_rim_table:
            # Account for FinRay/Robotiq outer spine thickness (~15 mm outside finger pad!): nudge TCP
            # away from the wooden board wall (`±0.228 m`) AND gently lean the wrist outward away from
            # the rim when picking very close (`< 0.275 m`) so the board-side finger back clears cleanly!
            out_y = abs(float(p_pick[1])) >= abs(float(p_pick[0]))
            nudge = 0.0085 if max(abs(float(p_pick[0])), abs(float(p_pick[1]))) < 0.272 else 0.0045
            if out_y:
                p_pick[1] += nudge * (1.0 if float(p_pick[1]) > 0.0 else -1.0)
            else:
                p_pick[0] += nudge * (1.0 if float(p_pick[0]) > 0.0 else -1.0)
            if (not is_oa) and self.env_info.robot_type != "scara" and pick_tilt_f < 0.05 and max(abs(float(p_pick[0])), abs(float(p_pick[1]))) < 0.272:
                # Lean wrist outward away from board wall (`az` points inward toward board -> `up_dir` leans outward!)
                if out_y:
                    rim_az = -0.5 * np.pi if float(p_pick[1]) > 0.0 else 0.5 * np.pi
                else:
                    rim_az = np.pi if float(p_pick[0]) > 0.0 else 0.0
                q_rim = self._ik.solve_grasp_ik(
                    p_pick, seed_q=None, desired_world_yaw=pick_yaw, tilt_rad=0.28, tilt_azimuth_world=rim_az, max_iters=24
                )
                fk_rim, _ = self._ik.forward_kinematics(q_rim)
                if float(np.linalg.norm(fk_rim - p_pick)) < 0.0045:
                    pick_tilt_f = 0.28
                    pick_tilt_az_f = rim_az
                    pick_up_f = np.array(
                        [-np.cos(rim_az) * np.sin(0.28), -np.sin(rim_az) * np.sin(0.28), np.cos(0.28)],
                        dtype=np.float64,
                    )

        # When picking a piece lying on the z=0 table outside the board rim, keep `p_pre_pick` and
        # `p_post_pick` strictly ABOVE tallest King crown + FinRay finger hang (`0.088 + 0.020 + 0.010 = 0.118 m`)
        # so `traj_app` flies cleanly OVER Rank-1 pieces before descending straight down outside the rim!
        if not on_board_surf and pick_tilt_f < 0.05:
            p_pre_pick = np.array(
                [float(p_pick[0]), float(p_pick[1]), max(float(p_pick[2]) + 0.075, float(priv.board_top_z) + 0.110)],
                dtype=np.float64,
            )
            p_post_pick = np.array(
                [float(p_pick[0]), float(p_pick[1]), max(float(p_pick[2]) + 0.095, float(priv.board_top_z) + 0.118)],
                dtype=np.float64,
            )
        else:
            p_pre_pick = p_pick + 0.050 * pick_up_f
            p_post_pick = p_pick + 0.075 * pick_up_f

        start_collar: Optional[np.ndarray] = None
        if cur_pos[2] < 0.115 and abs(float(cur_pos[0])) < 0.23 and abs(float(cur_pos[1])) < 0.23:
            start_collar = np.array([cur_pos[0], cur_pos[1], 0.128], dtype=np.float64)

        app_sy_raw = self._ik.extract_world_yaw(cur_q) if (is_oa and start_collar is None) else getattr(self, "_last_release_yaw", 0.0)
        app_sy = self._choose_openarm_sweep_start_yaw(app_sy_raw, pick_yaw, cur_pos, p_pick, cur_q)
        traj_app = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=start_collar,
            p_end_collar=p_pre_pick,
            p_end=p_pick,
            seed_q=cur_q,
            obstacles=all_obs,
            v_max=self._v_max * 0.82,
            a_max=self._a_max * 0.76,
            dt=self.env_info.control_dt,
            swept_radius=0.034,
            bottom_hang_offset=0.020,
            min_arch_lift=0.024,
            collar_blend_radius=0.004 if not on_board_surf else 0.008,
            max_cart_vel=3.0,
            max_cart_horiz_acc=15.0,
            max_cart_vert_acc=18.0,
            start_yaw=app_sy,
            end_yaw=pick_yaw,
            lock_yaw_until_collar=(start_collar is not None),
            lock_yaw_after_collar=True,
            try_lateral_bypasses=on_board_surf,
            initial_q=cur_q if start_collar is None else None,
            start_tilt=0.0,
            end_tilt=pick_tilt_f,
            start_tilt_az=None,
            end_tilt_az=pick_tilt_az_f,
        )
        # If an upright neighbor stands very close to a fallen symmetric barrel (< 42 mm), trim straddle opening
        # slightly so outer finger backs clear the neighbor; keep full open (`0.0`) on asymmetric Knights!
        eff_w_rad = float(piece.waist_radius) if piece.waist_radius > 0.0 else float(piece.radius)
        if near_board_rim_table:
            d_wall = max(0.012, max(abs(float(p_pick[0])), abs(float(p_pick[1]))) - 0.225)
            safe_half_open = min(eff_w_rad + 0.0040, max(eff_w_rad + 0.0022, d_wall - 0.014))
            g_fall_open = float(np.clip(1.0 - safe_half_open / 0.023, 0.28, 0.44))
        else:
            nb_r = 0.048 if self.env_info.ee_type == "robotiq" else (0.036 if rec_tries >= 2 else 0.042)
            near_nb = (not piece.asymmetric_snout) and any(
                float(np.hypot(o.x - p_pick[0], o.y - p_pick[1])) < nb_r for o in all_obs
            )
            pad_m = 0.0072 if (self.env_info.ee_type == "robotiq" and near_nb) else 0.0095
            g_fall_open = float(np.clip(1.0 - (eff_w_rad + pad_m) / 0.023, 0.0, 0.36)) if near_nb else 0.0
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_fall_open,
                traj=traj_app,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt_f,
                target_tilt_az=pick_tilt_az_f,
                pos_tol_xy=0.0038,
                pos_tol_z=0.0038,
                require_low_vel=True,
                max_settle_steps=6,
                track_piece_name=piece.body_name,
                track_target_xy=(float(piece.pos[0]), float(piece.pos[1])),
            )
        )
        if is_tray_dest:
            phases.append(
                _ActionPhase(
                    kind="dwell",
                    gripper=1.0,
                    target_pos=p_pick,
                    target_yaw=pick_yaw,
                    target_tilt=pick_tilt_f,
                    target_tilt_az=pick_tilt_az_f,
                    dwell_steps=(8 if is_oa else 6) + (2 if rec_tries >= 2 else 0),
                    track_piece_name=piece.body_name,
                    verify_grasp=False,
                )
            )
            # Off-board drop for un-cleared captured piece: zero uprighting needed!
            p_drop = np.array([tx, ty, tz + 0.058], dtype=np.float64)
            drop_end_yaw = self._ik.choose_low_twist_openarm_yaw(p_drop, traj_app.q[-1]) if is_oa else 0.0
            traj_drop = plan_blended_3d_transfer(
                ik=self._ik,
                p_start=p_pick,
                p_start_collar=p_post_pick,
                p_end_collar=None,
                p_end=p_drop,
                seed_q=traj_app.q[-1],
                obstacles=all_obs,
                v_max=self._v_max * 0.78,
                a_max=self._a_max * 0.70,
                dt=self.env_info.control_dt,
                min_arch_lift=0.025,
                max_cart_vel=2.4,
                max_cart_horiz_acc=11.0,
                max_cart_vert_acc=14.0,
                start_yaw=self._ik.extract_world_yaw(traj_app.q[-1]) if is_oa else pick_yaw,
                end_yaw=drop_end_yaw,
            )
            phases.append(_ActionPhase(kind="traj", gripper=1.0, traj=traj_drop, target_pos=p_drop, pos_tol_xy=0.02, pos_tol_z=0.02, max_settle_steps=1, verify_grasp=True))
            phases.append(_ActionPhase(kind="dwell", gripper=0.0, target_pos=p_drop, dwell_steps=2))
            already_excluded.append(piece.body_name)
            self._last_release_yaw = drop_end_yaw
            self._last_release_tilt = 0.0
            self._last_release_tilt_az = None
            self._last_release_top_z = float(p_drop[2])
            self._last_release_g = 0.0
            return p_drop, traj_drop.q[-1].copy()

        # Closed-loop 2-phase fallen recovery: stop right after pinching and attach `post_pinch_ctx`!
        # The moment the pinch dwell finishes, `_plan_post_pinch_upright()` verifies live tactile+pose
        # grasp (instant abort if missed/jammed — ZERO wasted scripted stand-up on empty air!) and
        # plans the vertical stand-up trajectory from the piece's EXACT LIVE in-hand orientation & grip height!
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt_f,
                target_tilt_az=pick_tilt_az_f,
                dwell_steps=(8 if is_oa else 6) + (2 if rec_tries >= 2 else 0),
                track_piece_name=piece.body_name,
                verify_grasp=False,
                post_pinch_ctx={
                    "piece_body": piece.body_name,
                    "piece_height": float(piece.height),
                    "piece_radius": float(piece.radius),
                    "is_uniform_geom": bool(is_uniform_geom),
                    "piece_tilt_init": float(piece.tilt_rad),
                    "axis_w_init": axis_w.copy(),
                    "grip_frac": float(grip_frac),
                    "rec_tries": int(rec_tries),
                    "dest_xyz_base": np.array([tx, ty, tz], dtype=np.float64),
                    "pick_tilt_f": float(pick_tilt_f),
                    "pick_tilt_az_f": pick_tilt_az_f,
                    "pick_up_f": pick_up_f.copy(),
                    "on_board_surf": bool(on_board_surf),
                    "already_excluded": list(already_excluded),
                    "virtual_placed_obs": list(virtual_placed_obs),
                },
            )
        )
        # Signal `_plan_recovery` not to pre-plan stale subsequent ops or a stale clock punch before
        # Phase 2 executes; `_plan_post_pinch_upright()` will queue Phase 2 + next step dynamically!
        self._staged_needs_replan = True
        return p_pick, traj_app.q[-1].copy()

    def _plan_post_pinch_upright(self, obs: Observation, ctx: Dict[str, Any]) -> None:
        """Phase 2 of closed-loop fallen recovery: verify live grasp right after pinch, then plan a
        strictly vertical, IK-verified stand-up from the piece's LIVE in-hand pose & grip distance!
        """
        assert self._ik is not None and self.env_info is not None and obs.proprio is not None
        import mujoco
        from chessbench.env.ik import make_grasp_rotmat

        priv = obs.privileged
        p_now = obs.proprio.ee_pos_world.copy()
        q_now = obs.proprio.qpos.copy()
        is_oa = self.env_info.robot_type == "openarm"
        piece_body = str(ctx["piece_body"])
        piece_h = float(ctx["piece_height"])
        piece_r = float(ctx["piece_radius"])
        grip_frac = float(ctx["grip_frac"])
        rec_tries = int(ctx["rec_tries"])

        def _abort_and_lift(increment_tries: bool = True) -> None:
            self._phases.clear()
            self._active_phase = None
            # Let `_plan_recovery` increment retry counter cleanly if we failed to grasp
            self._staged_needs_replan = not increment_tries
            p_lift = np.array([float(p_now[0]), float(p_now[1]), max(float(p_now[2]) + 0.055, 0.145)], dtype=np.float64)
            tr_ab = plan_fastest_3d_arch(
                ik=self._ik,
                p_start=p_now,
                p_end=p_lift,
                seed_q=q_now,
                obstacles=[],
                v_max=self._v_max * 0.85,
                a_max=self._a_max * 0.80,
                dt=self.env_info.control_dt,
                min_arch_lift=0.002,
                try_lateral_bypasses=False,
                n_grid=9,
            )
            self._phases.append(
                _ActionPhase(
                    kind="traj",
                    gripper=0.0,
                    traj=tr_ab,
                    target_pos=p_lift,
                    pos_tol_xy=0.015,
                    pos_tol_z=0.015,
                    max_settle_steps=1,
                )
            )

        # 1. LIVE GRASP VERIFICATION: never waste 2.5 s running an open-loop stand-up on empty air,
        #    a one-sided graze (`min(lp, rp) == 0`), or jaws jammed wide across a neighbor/rim!
        lp = float(obs.proprio.left_pad_force_n)
        rp = float(obs.proprio.right_pad_force_n)
        opening_m = float(obs.proprio.gripper_opening_m)
        max_valid_open = max(0.032, 2.0 * piece_r + 0.011)
        empty_air = (opening_m < 0.0032) or (lp < 0.16 and rp < 0.16)
        one_sided_miss = (min(lp, rp) < 0.12) and (opening_m > 2.0 * piece_r + 0.005 or max(lp, rp) > 18.0)
        jammed_wide = (opening_m > max_valid_open) or (max(lp, rp) > 30.0 and min(lp, rp) < 1.0)

        live_p: Optional[PieceStateObs] = None
        if priv is not None and not piece_body.startswith("est_"):
            live_p = next((p for p in priv.pieces if p.body_name == piece_body), None)

        pose_missed = False
        axis_w_live = np.asarray(ctx["axis_w_init"], dtype=np.float64)
        actual_grip_dist = grip_frac * piece_h
        piece_tilt_live = float(ctx["piece_tilt_init"])
        if live_p is not None:
            rm_p = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rm_p, np.asarray(live_p.quat, dtype=np.float64))
            axis_w_live = rm_p.reshape(3, 3)[:, 2].copy()
            piece_tilt_live = float(live_p.tilt_rad)
            # Closest point on piece barrel segment [pos, pos + h*axis_w] to live TCP `p_now`
            rel_tcp = p_now - np.asarray(live_p.pos, dtype=np.float64)
            proj_along = float(np.dot(rel_tcp, axis_w_live))
            proj_clamped = float(np.clip(proj_along, 0.0, piece_h))
            closest_pt = np.asarray(live_p.pos, dtype=np.float64) + proj_clamped * axis_w_live
            dist_to_barrel = float(np.linalg.norm(p_now - closest_pt))
            if dist_to_barrel > 0.028:
                pose_missed = True
            else:
                # Exact LIVE distance from piece base to TCP along the barrel — eliminates slamming/dropping!
                actual_grip_dist = float(np.clip(proj_along, 0.10 * piece_h, 0.88 * piece_h))

        if empty_air or one_sided_miss or jammed_wide or pose_missed:
            _abort_and_lift(increment_tries=True)
            return

        # 2. Measure EXACT live piece axis in tool frame (`axis_in_ee = R_ee^T @ axis_w_live`)!
        rm_ee = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rm_ee, np.asarray(obs.proprio.ee_quat_world, dtype=np.float64))
        R_ee_live = rm_ee.reshape(3, 3)
        axis_in_ee = R_ee_live.T @ axis_w_live
        # For depth-estimated RGB-D fallen pieces (`est_*`), flip orientation on even retries
        if piece_body.startswith("est_") and (rec_tries % 2 == 0):
            axis_in_ee = -axis_in_ee
        # Project onto tool XZ plane (perpendicular to finger closing axis Y) so pitch rotates it cleanly to +Z
        axis_in_ee[1] = 0.0
        ax_n = float(np.linalg.norm(axis_in_ee))
        if ax_n > 1e-6:
            axis_in_ee = axis_in_ee / ax_n
        else:
            axis_in_ee = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        actual_pick_yaw_w = self._ik.extract_world_yaw(q_now)
        dest_xyz = np.asarray(ctx["dest_xyz_base"], dtype=np.float64)
        tx, ty, tz = float(dest_xyz[0]), float(dest_xyz[1]), float(dest_xyz[2])
        board_top_z = float(priv.board_top_z) if priv is not None else tz
        all_obs = (
            self._build_obstacles(priv, exclude_names=[*ctx["already_excluded"], piece_body])
            + list(ctx["virtual_placed_obs"])
            if priv is not None
            else []
        )
        origin_xy = self._ik._shoulder_pos_world[:2] if is_oa else self.env_info.base_pos[:2]

        def _best_upright_pose_at(
            ux: float, uy: float, uz: float, require_zero_obs: bool = False, strict_vertical: bool = True
        ) -> Optional[Tuple[float, float, float, float, float, np.ndarray, np.ndarray]]:
            r_az = float(np.arctan2(uy - float(origin_xy[1]), ux - float(origin_xy[0])))
            min_nb = min((float(np.hypot(o.x - ux, o.y - uy)) for o in all_obs), default=1.0)
            if require_zero_obs and min_nb < 0.056:
                return None
            best_loc: Optional[Tuple[float, float, float, float, float, np.ndarray, np.ndarray]] = None
            # Search steep pitch candidates that rotate `axis_in_ee` straight to vertical `[0, 0, +1]`!
            needed_tilt = min(1.46, max(0.18, piece_tilt_live - 0.01))
            tilt_cands = tuple(
                dict.fromkeys(round(min(needed_tilt, t0), 3) for t0 in (1.46, 1.42, 1.36, 1.30, 1.24, 1.12, 0.92, 0.65))
            )
            is_cyl = bool(ctx.get("is_uniform_geom", False))
            if needed_tilt > 0.95:
                if strict_vertical:
                    min_up_z = (0.942 if is_oa else 0.958) if is_cyl else (0.915 if is_oa else 0.945)
                else:
                    min_up_z = 0.89
            else:
                min_up_z = max(0.75, float(np.cos(max(0.0, piece_tilt_live - needed_tilt))) - 0.12)
            for tilt_c in tilt_cands:
                c_t, s_t = float(np.cos(tilt_c)), float(np.sin(tilt_c))
                for d_az in (0.0, 0.25 * np.pi, -0.25 * np.pi, 0.5 * np.pi, -0.5 * np.pi, 0.75 * np.pi, -0.75 * np.pi):
                    az_c = r_az + d_az
                    w_dir = np.array([-np.cos(az_c), -np.sin(az_c)], dtype=np.float64)
                    wrist_xy = np.array([ux, uy], dtype=np.float64) + (0.185 * s_t) * w_dir
                    if float(np.hypot(wrist_xy[0] - float(origin_xy[0]), wrist_xy[1] - float(origin_xy[1]))) < 0.185:
                        continue
                    obs_pen = 0.0
                    z_est = uz + 0.0025 + actual_grip_dist * s_t
                    for o in all_obs:
                        rel = np.array([o.x - ux, o.y - uy], dtype=np.float64)
                        proj = float(np.dot(rel, w_dir))
                        lat = abs(float(rel[0] * (-w_dir[1]) + rel[1] * w_dir[0]))
                        if -0.025 < proj < 0.28 and lat < (0.044 + o.radius):
                            arm_z_at_proj = z_est + max(0.0, proj) * (c_t / max(s_t, 0.2))
                            if arm_z_at_proj < (o.z_top + 0.036):
                                obs_pen += 3.0 * ((o.z_top + 0.036) - arm_z_at_proj) + max(0.0, 0.28 - proj)
                    if require_zero_obs and obs_pen > 1e-6:
                        continue
                    # Try BOTH `±pi/2` jaw orientations and pick whichever actually stands `axis_in_ee` UP (`up_des[2] >= min_up_z`)!
                    for sgn in (1.0, -1.0):
                        psi_c = az_c + sgn * 0.5 * np.pi
                        psi_c = actual_pick_yaw_w + float(
                            np.arctan2(np.sin(psi_c - actual_pick_yaw_w), np.cos(psi_c - actual_pick_yaw_w))
                        )
                        R_des = make_grasp_rotmat(psi_c, tilt_c, az_c)
                        up_des = R_des @ axis_in_ee
                        if float(up_des[2]) < min_up_z:
                            continue
                        roll_comp = 0.007 * c_t * np.array([np.cos(az_c), np.sin(az_c), 0.0], dtype=np.float64)
                        p_pl = (
                            np.array([ux, uy, uz + 0.0018], dtype=np.float64)
                            - roll_comp
                            + actual_grip_dist * up_des
                        )
                        p_pl[2] = max(float(p_pl[2]), uz + 0.0155)
                        q_c = self._ik.solve_grasp_ik(
                            p_pl, seed_q=None, desired_world_yaw=psi_c, tilt_rad=tilt_c, tilt_azimuth_world=az_c, max_iters=26
                        )
                        if self.env_info.robot_type == "agilus" and abs(float(q_c[4])) > 0.85:
                            continue
                        fk_p, fk_q = self._ik.forward_kinematics(q_c)
                        err_m = float(np.linalg.norm(fk_p - p_pl))
                        if err_m > 0.0045:
                            continue
                        rm_c = np.zeros(9, dtype=np.float64)
                        mujoco.mju_quat2Mat(rm_c, fk_q)
                        up_act = rm_c.reshape(3, 3) @ axis_in_ee
                        if float(up_act[2]) < min_up_z:
                            continue
                        base_align = 0.65 * float(np.cos(d_az))
                        yaw_pen = 0.05 * abs(psi_c - actual_pick_yaw_w)
                        sc = 12.0 * float(up_act[2]) + base_align - 50.0 * err_m - 8.0 * obs_pen - yaw_pen
                        if best_loc is None or sc > best_loc[0]:
                            best_loc = (sc, obs_pen, tilt_c, az_c, psi_c, p_pl, up_act)
                if best_loc is not None and best_loc[1] <= 1e-6 and float(best_loc[6][2]) >= 0.975:
                    break
            return best_loc

        # Build prioritized candidate stand-up targets: (is_two_step, ux, uy, uz, require_zero_obs, strict_vertical)
        stand_targets: List[Tuple[bool, float, float, float, bool, bool]] = [(False, tx, ty, tz, True, True)]
        open_staging: List[Tuple[float, float]] = []
        if priv is not None:
            sq_candidates: List[Tuple[float, float, float]] = []
            for sq_i in range(64):
                f_i, r_i = square_to_file_rank(sq_i)
                sx_i, sy_i = self._square_xy(sq_i, priv)
                min_d = min((float(np.hypot(o.x - sx_i, o.y - sy_i)) for o in all_obs), default=1.0)
                if min_d < 0.058:
                    continue
                edge_pen = 0.65 if (f_i in (0, 7) or r_i in (0, 7)) else 0.0
                d_tour = float(np.hypot(sx_i - tx, sy_i - ty)) + 0.5 * float(np.hypot(sx_i - p_now[0], sy_i - p_now[1]))
                sq_candidates.append((d_tour + edge_pen - 0.8 * min(min_d, 0.14), sx_i, sy_i))
            sq_candidates.sort(key=lambda t: t[0])
            open_staging = [(sx_i, sy_i) for _, sx_i, sy_i in sq_candidates[:14]]
            for sx_i, sy_i in open_staging:
                stand_targets.append((True, sx_i, sy_i, board_top_z, True, True))
        # Relaxed vertical pass only if no strictly-vertical (`<= 15.8 deg`) square was reachable
        stand_targets.append((False, tx, ty, tz, True, False))
        for sx_i, sy_i in open_staging[:6]:
            stand_targets.append((True, sx_i, sy_i, board_top_z, True, False))
        stand_targets.append((False, tx, ty, tz, False, False))

        on_board_surf = bool(ctx["on_board_surf"])
        pick_tilt_f = float(ctx["pick_tilt_f"])
        pick_tilt_az_f = ctx["pick_tilt_az_f"]
        pick_up_f = np.asarray(ctx["pick_up_f"], dtype=np.float64)
        if not on_board_surf and pick_tilt_f < 0.05:
            p_post_pick = np.array(
                [float(p_now[0]), float(p_now[1]), max(float(p_now[2]) + 0.095, board_top_z + 0.118)],
                dtype=np.float64,
            )
        else:
            p_post_pick = p_now + 0.078 * pick_up_f

        # Plan & FK-verify `traj_upright` + `traj_retract` across candidates so NO robot (esp. 7-DOF OpenArm!)
        # ever executes a diverged trajectory that drops a piece from mid-air or sweeps retract into it!
        planned_bundle = None
        for is_two_step, ux, uy, uz, req_zero, strict_v in stand_targets:
            cand = _best_upright_pose_at(ux, uy, uz, require_zero_obs=req_zero, strict_vertical=strict_v)
            if cand is None:
                continue
            _, _, upright_tilt, best_az, place_yaw, p_place, _ = cand
            place_up_dir = np.array(
                [-np.cos(best_az) * np.sin(upright_tilt), -np.sin(best_az) * np.sin(upright_tilt), np.cos(upright_tilt)],
                dtype=np.float64,
            )
            # STRICTLY VERTICAL final descent collar (`p_pre_place` directly ABOVE `p_place`, >= 4.6 cm clear!)
            # with `lock_yaw_after_collar=True` -> ALL yaw & wrist pitch finishes up in open air, then the
            # piece descends straight vertically onto its flat base with ZERO sideways scraping or smashing!
            p_pre_place = np.array(
                [float(p_place[0]), float(p_place[1]), max(float(p_place[2]) + 0.046, board_top_z + 0.095)],
                dtype=np.float64,
            )
            traj_upright = plan_blended_3d_transfer(
                ik=self._ik,
                p_start=p_now,
                p_start_collar=p_post_pick,
                p_end_collar=p_pre_place,
                p_end=p_place,
                seed_q=q_now,
                obstacles=all_obs,
                v_max=self._v_max * (0.34 if is_oa else 0.68),
                a_max=self._a_max * (0.28 if is_oa else 0.56),
                dt=self.env_info.control_dt,
                swept_radius=0.036,
                bottom_hang_offset=0.028,
                min_arch_lift=0.048,
                collar_blend_radius=0.012,
                max_cart_vel=0.72 if is_oa else 1.25,
                max_cart_horiz_acc=3.2 if is_oa else 6.8,
                max_cart_vert_acc=3.8 if is_oa else 6.0,
                start_yaw=actual_pick_yaw_w,
                end_yaw=place_yaw,
                lock_yaw_until_collar=True,
                lock_yaw_after_collar=True,
                try_lateral_bypasses=True,
                start_tilt=pick_tilt_f if pick_tilt_az_f is not None else 0.0,
                end_tilt=upright_tilt,
                start_tilt_az=pick_tilt_az_f if pick_tilt_az_f is not None else best_az,
                end_tilt_az=best_az,
            )
            fk_u, _ = self._ik.forward_kinematics(traj_upright.q[-1])
            err_u = float(np.linalg.norm(fk_u - p_place))

            p_retract = p_place + 0.058 * place_up_dir + np.array([0.0, 0.0, 0.024], dtype=np.float64)
            traj_retract = plan_fastest_3d_arch(
                ik=self._ik,
                p_start=p_place,
                p_end=p_retract,
                seed_q=traj_upright.q[-1],
                obstacles=[],
                v_max=self._v_max * (0.52 if is_oa else 0.72),
                a_max=self._a_max * (0.45 if is_oa else 0.65),
                dt=self.env_info.control_dt,
                min_arch_lift=0.002,
                try_lateral_bypasses=False,
                start_yaw=place_yaw,
                end_yaw=place_yaw,
                start_tilt=upright_tilt,
                end_tilt=upright_tilt,
                start_tilt_az=best_az,
                end_tilt_az=best_az,
                n_grid=11 if is_oa else 9,
            )
            fk_r, _ = self._ik.forward_kinematics(traj_retract.q[-1])
            err_r = float(np.linalg.norm(fk_r - p_retract))

            if err_u < 0.010 and err_r < 0.020:
                planned_bundle = (is_two_step, upright_tilt, best_az, place_yaw, p_place, p_retract, traj_upright, traj_retract)
                break
            if planned_bundle is None and err_u < 0.015:
                planned_bundle = (is_two_step, upright_tilt, best_az, place_yaw, p_place, p_retract, traj_upright, traj_retract)

        if planned_bundle is None:
            # Upside-down or totally unreachable fallback: gently lay flat on center square & lift so next try picks cleanly
            p_flat = np.array([0.025, 0.025, board_top_z + 0.036], dtype=np.float64)
            tr_f = plan_blended_3d_transfer(
                ik=self._ik, p_start=p_now, p_start_collar=p_post_pick, p_end_collar=None, p_end=p_flat,
                seed_q=q_now, obstacles=all_obs, v_max=self._v_max * 0.6, a_max=self._a_max * 0.5,
                dt=self.env_info.control_dt, min_arch_lift=0.04, start_yaw=actual_pick_yaw_w, end_yaw=0.0,
            )
            self._phases.append(_ActionPhase(kind="traj", gripper=1.0, traj=tr_f, target_pos=p_flat, pos_tol_xy=0.015, pos_tol_z=0.015, verify_grasp=True))
            self._phases.append(_ActionPhase(kind="dwell", gripper=0.0, target_pos=p_flat, dwell_steps=6))
            self._staged_needs_replan = False
            return

        use_two_step, upright_tilt, best_az, place_yaw, p_place, p_retract, traj_upright, traj_retract = planned_bundle

        p_clear = np.array([float(p_retract[0]), float(p_retract[1]), max(0.175, float(p_retract[2]) + 0.075)], dtype=np.float64)
        clear_yaw = self._ik.choose_low_twist_openarm_yaw(p_clear, traj_retract.q[-1], tilt_rad=0.0) if is_oa else place_yaw
        traj_untilt = plan_fastest_3d_arch(
            ik=self._ik,
            p_start=p_retract,
            p_end=p_clear,
            seed_q=traj_retract.q[-1],
            obstacles=[],
            v_max=self._v_max * 0.78,
            a_max=self._a_max * 0.72,
            dt=self.env_info.control_dt,
            min_arch_lift=0.002,
            try_lateral_bypasses=False,
            start_yaw=place_yaw,
            end_yaw=clear_yaw,
            start_tilt=upright_tilt,
            end_tilt=0.0,
            start_tilt_az=best_az,
            end_tilt_az=best_az,
            n_grid=13,
        )

        self._phases.append(
            _ActionPhase(
                kind="traj",
                gripper=1.0,
                traj=traj_upright,
                target_pos=p_place,
                target_yaw=place_yaw,
                target_tilt=upright_tilt,
                target_tilt_az=best_az,
                pos_tol_xy=0.0045,
                pos_tol_z=0.0045,
                require_low_vel=True,
                max_settle_steps=8,
                verify_grasp=True,
            )
        )
        self._phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=0.0,
                target_pos=p_place,
                target_yaw=place_yaw,
                target_tilt=upright_tilt,
                target_tilt_az=best_az,
                dwell_steps=7 if is_oa else 5,
            )
        )
        self._phases.append(
            _ActionPhase(
                kind="traj",
                gripper=0.0,
                traj=traj_retract,
                target_pos=p_retract,
                target_yaw=place_yaw,
                target_tilt=upright_tilt,
                target_tilt_az=best_az,
                pos_tol_xy=0.012,
                pos_tol_z=0.012,
                max_settle_steps=2,
            )
        )
        self._phases.append(
            _ActionPhase(
                kind="traj",
                gripper=0.0,
                traj=traj_untilt,
                target_pos=p_clear,
                target_yaw=clear_yaw,
                target_tilt=0.0,
                pos_tol_xy=0.016,
                pos_tol_z=0.016,
                max_settle_steps=1,
            )
        )

        self._last_release_yaw = clear_yaw
        self._last_release_tilt = 0.0
        self._last_release_tilt_az = None
        self._last_release_top_z = float(p_clear[2])
        self._last_release_g = 0.0
        # Always trigger clean closed-loop board check after un-tilt (Stage 2 re-center if staged, or punch clock if clean!)
        self._staged_needs_replan = True
        return

    def _append_clock_punch(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        priv: PrivilegedBoardObs,
        placed_obstacles: Sequence[ObstacleCylinder],
        extra_depth_m: float = 0.0,
    ) -> None:
        """Single stop-free blended TOPP trajectory: Vertical Unstraddle -> Fillet -> Arch -> Clock Punch!"""
        assert self._ik is not None and self.env_info is not None
        is_suction = self.env_info.ee_type == "suction"
        base_press = 0.0150 if is_suction else 0.0095
        g_open = 0.0 if is_suction else self.open_gripper_cmd

        rel_yaw = getattr(self, "_last_release_yaw", 0.0)
        rel_tilt = getattr(self, "_last_release_tilt", 0.0)
        rel_tilt_az = getattr(self, "_last_release_tilt_az", None)
        if rel_tilt_az is not None and rel_tilt > 0.4:
            unstraddle_z = max(float(cur_pos[2]) + 0.068, 0.135)
        else:
            unstraddle_z = max(cur_pos[2] + 0.032, getattr(self, "_last_release_top_z", 0.115))
        p_start_collar = np.array([cur_pos[0], cur_pos[1], unstraddle_z], dtype=np.float64)

        clk = priv.my_clock_button_pos
        origin_xy = (
            self._ik._shoulder_pos_world[:2]
            if self.env_info.robot_type == "openarm"
            else self.env_info.base_pos[:2]
        )
        clk_az = float(np.arctan2(float(clk[1]) - float(origin_xy[1]), float(clk[0]) - float(origin_xy[0])))
        # Align closed plunger yaw radially with turret (`J6 == 0, J4 == 0`!)
        clk_yaw = float(clk_az - self.env_info.base_yaw)
        use_clk_tilt = (
            self.flexible_grasp
            and not is_suction
            and self.env_info.robot_type != "scara"
        )
        clk_tilt = (
            0.28
            if (self.env_info.robot_type == "openarm" and not is_suction)
            else (self.clock_punch_tilt_rad if use_clk_tilt else 0.0)
        )

        p_punch = np.array(
            [float(clk[0]), float(clk[1]), float(clk[2]) - base_press - extra_depth_m],
            dtype=np.float64,
        )
        clk_up_dir = np.array(
            [-np.cos(clk_az) * np.sin(clk_tilt), -np.sin(clk_az) * np.sin(clk_tilt), np.cos(clk_tilt)],
            dtype=np.float64,
        )
        p_clk_collar = p_punch + (0.016 + base_press + extra_depth_m) * clk_up_dir

        board_obs = [
            o for o in placed_obstacles
            if abs(o.x - float(clk[0])) > 0.04 and float(np.hypot(o.x - cur_pos[0], o.y - cur_pos[1])) > 0.015
        ]
        _, _, clk_lane_clear = self._corridor_clearance_profile(
            (float(cur_pos[0]), float(cur_pos[1])), (float(clk[0]), float(clk[1])), board_obs, swept_r=0.028
        )
        is_oa_clk = self.env_info.robot_type == "openarm"
        if is_oa_clk and self.env_info.ee_type != "dual_grip":
            clk_end_yaw = self._ik.choose_low_twist_openarm_yaw(p_punch, cur_q, tilt_rad=clk_tilt)
        else:
            clk_end_yaw = 0.0 if is_oa_clk else (clk_yaw if use_clk_tilt else 0.0)
        clk_start_yaw = self._choose_openarm_sweep_start_yaw(
            self._ik.extract_world_yaw(cur_q) if is_oa_clk else rel_yaw, clk_end_yaw, cur_pos, p_punch, cur_q
        )
        traj_clock = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=p_start_collar,
            p_end_collar=p_clk_collar,
            p_end=p_punch,
            seed_q=cur_q,
            obstacles=board_obs,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.036 if is_oa_clk else 0.027,
            bottom_hang_offset=0.018 if is_oa_clk else 0.012,
            min_arch_lift=(0.014 if is_oa_clk else 0.005) if clk_lane_clear else (0.024 if is_oa_clk else 0.012),
            collar_blend_radius=0.024,
            max_cart_vel=4.2,
            max_cart_horiz_acc=self.empty_horiz_acc_mps2,
            max_cart_vert_acc=self.empty_vert_acc_mps2,
            start_yaw=clk_start_yaw,
            end_yaw=clk_end_yaw,
            lock_yaw_until_collar=True,
            lock_yaw_after_collar=False,
            try_lateral_bypasses=True,
            start_tilt=rel_tilt,
            end_tilt=clk_tilt,
            start_tilt_az=rel_tilt_az,
            end_tilt_az=clk_az if rel_tilt_az is not None else None,
        )
        # Keep gripper open for first ~22% of clock flight (while un-straddling the placed piece!),
        # then close in mid-air to form compact plunger!
        phases.append(
            _ActionPhase(
                kind="traj_clock",
                gripper=1.0,
                traj=traj_clock,
                target_pos=p_punch,
                target_tilt=clk_tilt,
                target_tilt_az=clk_az,
                pos_tol_xy=0.008,
                pos_tol_z=0.004,
                max_settle_steps=6,
                unstraddle_z=float(unstraddle_z),
            )
        )

        # Quick rebound lift in case off_turn_mode == 'locked'
        p_rebound = np.array([float(clk[0]), float(clk[1]), float(clk[2]) + 0.065], dtype=np.float64)
        traj_rebound = plan_fastest_3d_arch(
            ik=self._ik,
            p_start=p_punch,
            p_end=p_rebound,
            seed_q=traj_clock.q[-1],
            obstacles=[],
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            min_arch_lift=0.002,
            try_lateral_bypasses=False,
            start_yaw=clk_end_yaw,
            end_yaw=clk_end_yaw,
            start_tilt=clk_tilt,
            end_tilt=clk_tilt if is_oa_clk else 0.0,
            start_tilt_az=None,
            end_tilt_az=None,
            n_grid=11,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_open,
                traj=traj_rebound,
                target_pos=p_rebound,
                pos_tol_xy=0.015,
                pos_tol_z=0.015,
                max_settle_steps=1,
            )
        )

    def _select_chess_move(self, state: ChessState, time_left_sec: float) -> Move:
        cached = self._ponderer.lookup_reply(state.to_fen())
        if cached is not None:
            return cached
        return self.engine.select_move(state, time_left_sec=time_left_sec)

    def _plan_turn(self, obs: Observation) -> None:
        assert obs.privileged is not None and obs.proprio is not None
        priv = obs.privileged
        state = ChessState.from_fen(priv.turn_start_fen)
        mv = self._select_chess_move(state, obs.clock.time_left(self.color))
        self._planned_move = mv
        self._current_turn_fen = priv.turn_start_fen
        self._recovery_attempts = 0
        self._pre_clock_aborts = 0
        self._staged_needs_replan = False
        self._staged_chain_count = 0
        self._recovery_settle_wait = 0
        self._recovery_drift_replans = 0
        self._recovery_piece_tries.clear()
        # Tick down temporary failed-square cooldowns from previous turns
        self._recent_failed_from_sqs = {sq: rem - 1 for sq, rem in self._recent_failed_from_sqs.items() if rem > 1}

        cur_pos = obs.proprio.ee_pos_world.copy()
        cur_q = obs.proprio.qpos.copy()
        phases: List[_ActionPhase] = []
        moved_names: List[str] = []
        extra_placed_obs: List[ObstacleCylinder] = []

        # 1. Capture (standard or en passant) -> tour-optimal capture tray slot!
        cap_sq: Optional[int] = None
        if mv.is_en_passant:
            tf, tr = square_to_file_rank(mv.to_sq)
            cap_rank = tr - 1 if self.color == Color.WHITE else tr + 1
            cap_sq = file_rank_to_square(tf, cap_rank)
        elif state.board[mv.to_sq] is not None:
            cap_sq = mv.to_sq

        attacker_xy = self._square_xy(mv.from_sq, priv)
        if cap_sq is not None:
            victim = self._find_piece_on_square(cap_sq, priv)
            if victim is not None:
                slot_xyz = self._select_best_capture_slot(
                    (float(victim.pos[0]), float(victim.pos[1])),
                    attacker_xy,
                    priv,
                )
                cur_pos, cur_q = self._append_pick_and_place(
                    phases, cur_pos, cur_q, victim, slot_xyz, priv, moved_names, extra_placed_obs
                )

        # 2. Main piece `from_sq -> to_sq`
        mover_piece = self._find_piece_on_square(mv.from_sq, priv)
        if mover_piece is not None:
            tx, ty = self._square_xy(mv.to_sq, priv)
            dest_xyz = np.array([tx, ty, priv.board_top_z], dtype=np.float64)
            cur_pos, cur_q = self._append_pick_and_place(
                phases, cur_pos, cur_q, mover_piece, dest_xyz, priv, moved_names, extra_placed_obs
            )

        # 3. Castling rook movement
        if mv.is_castling:
            rook_map = {6: (7, 5), 2: (0, 3), 62: (63, 61), 58: (56, 59)}
            r_from, r_to = rook_map[mv.to_sq]
            rook_piece = self._find_piece_on_square(r_from, priv)
            if rook_piece is not None:
                rx, ry = self._square_xy(r_to, priv)
                r_dest = np.array([rx, ry, priv.board_top_z], dtype=np.float64)
                cur_pos, cur_q = self._append_pick_and_place(
                    phases, cur_pos, cur_q, rook_piece, r_dest, priv, moved_names, extra_placed_obs
                )

        # 4. If board already had displaced/fallen pieces, defer clock punch so `_plan_recovery` runs immediately
        #    with fresh live coordinates (`0` stale poses, `0` rejected clock presses)!
        if priv.displaced_pieces:
            self._staged_needs_replan = True
        if not self._staged_needs_replan:
            remaining_obs = self._build_obstacles(priv, exclude_names=moved_names) + extra_placed_obs
            self._append_clock_punch(phases, cur_pos, cur_q, priv, remaining_obs)

        self._phases = deque(phases)
        self._active_phase = None

    def _plan_recovery(self, obs: Observation) -> None:
        """Self-healing FIDE board reconciliation if any piece slipped, fell over, landed wrong, or clock missed."""
        assert obs.privileged is not None and obs.proprio is not None and self._planned_move is not None
        priv = obs.privileged
        was_staged = bool(getattr(self, "_staged_needs_replan", False))
        self._staged_needs_replan = False
        if not was_staged:
            self._recovery_attempts += 1
            self._staged_chain_count = 0
        else:
            self._staged_chain_count += 1
            # Prevent infinite staged loops if a staged/dead-zone pick repeatedly fails
            if self._staged_chain_count >= 4:
                self._recovery_attempts += 1
                self._staged_chain_count = 0

        start_state = ChessState.from_fen(priv.turn_start_fen)

        # 1. If we already retried >= 2 times and the live upright board ALREADY cleanly matches SOME legal move
        #    (e.g. pawn landed cleanly on `e3` instead of `e4`), accept it and punch the clock instead of wasting time!
        if self._recovery_attempts >= 2 and not priv.displaced_pieces:
            live_grid = list(priv.observed_grid)
            for lm in start_state.legal_moves():
                cand_st = start_state.copy()
                cand_st._apply_unchecked(lm, record_history=False)
                if all(cand_st.board[sq] == live_grid[sq] for sq in range(64)):
                    self._planned_move = lm
                    break

        # 2. If we retried >= 2 times and the board STILL matches `turn_start_fen` (i.e. repeated pick failure on `from_sq`),
        #    switch to an alternate clean legal move AND cool down `from_sq` for 3 turns so we never loop endlessly!
        if self._recovery_attempts >= 2 and not priv.displaced_pieces:
            if all(start_state.board[sq] == priv.observed_grid[sq] for sq in range(64)):
                self._recent_failed_from_sqs[self._planned_move.from_sq] = 3
                alt_moves = [
                    m for m in start_state.legal_moves()
                    if m != self._planned_move
                    and m.from_sq != self._planned_move.from_sq
                    and m.from_sq not in self._recent_failed_from_sqs
                ]
                if not alt_moves:
                    alt_moves = [m for m in start_state.legal_moves() if m != self._planned_move]
                if alt_moves:
                    quiet_alts = [m for m in alt_moves if start_state.board[m.to_sq] is None and not m.is_castling]
                    self._planned_move = (quiet_alts or alt_moves)[(self._recovery_attempts - 2) % len(quiet_alts or alt_moves)]

        target_state = start_state.copy()
        target_state.apply_move(self._planned_move)

        assigned_names = set()
        missing_squares: List[Tuple[int, str]] = []
        for sq, expected_ch in enumerate(target_state.board):
            if expected_ch is None:
                continue
            found = False
            for ps in priv.pieces:
                if ps.is_off_board or ps.body_name in assigned_names:
                    continue
                ch = make_piece_char(ps.color, ps.piece_type)
                ch_ok = (ch == expected_ch) or (
                    self._planned_move.promotion is not None
                    and sq == self._planned_move.to_sq
                    and ps.color == self.color
                )
                if ps.square == sq and ps.is_upright and ch_ok:
                    assigned_names.add(ps.body_name)
                    found = True
                    break
            if not found:
                missing_squares.append((sq, expected_ch))

        strays = [ps for ps in priv.pieces if (not ps.is_off_board) and (ps.body_name not in assigned_names)]
        # Also include any of OUR OWN (or opponent's bumped) pieces accidentally knocked off-board if still reachable on table!
        offboard_needed = [
            ps for ps in priv.pieces
            if ps.is_off_board and float(ps.pos[2]) > -0.05 and float(np.hypot(float(ps.pos[0]), float(ps.pos[1]))) < 0.52
        ]
        candidate_pool = strays + offboard_needed

        # Optimal minimum-distance greedy matching so displaced pieces return to their NEAREST valid square!
        pairs: List[Tuple[float, PieceStateObs, int]] = []
        for sq, expected_ch in missing_squares:
            tx, ty = self._square_xy(sq, priv)
            for ps in candidate_pool:
                ch = make_piece_char(ps.color, ps.piece_type)
                ch_ok = (ch == expected_ch) or (
                    self._planned_move.promotion is not None
                    and sq == self._planned_move.to_sq
                    and ps.color == self.color
                )
                if not ch_ok:
                    continue
                dist = float(np.hypot(float(ps.pos[0]) - tx, float(ps.pos[1]) - ty))
                # Strongly prefer on-board strays over off-board captured pieces!
                cost = dist + (0.60 if ps.is_off_board else 0.0)
                pairs.append((cost, ps, sq))
        pairs.sort(key=lambda t: t[0])

        used_strays = set()
        filled_squares = set()
        fixes: List[Tuple[PieceStateObs, int]] = []
        for _, ps, sq in pairs:
            if ps.body_name in used_strays or sq in filled_squares:
                continue
            used_strays.add(ps.body_name)
            filled_squares.add(sq)
            fixes.append((ps, sq))

        # Safety fallback for visual/noisy estimators: if a missing square still has NO exact-type match
        # (e.g. a height estimate confused a Knight for a Rook), match any unused on-board stray of the
        # SAME color instead of throwing our own piece into the capture tray!
        unfilled = [(sq, ch) for sq, ch in missing_squares if sq not in filled_squares]
        if unfilled:
            fb_pairs: List[Tuple[float, PieceStateObs, int]] = []
            for sq, expected_ch in unfilled:
                exp_color = Color.WHITE if expected_ch.isupper() else Color.BLACK
                tx, ty = self._square_xy(sq, priv)
                for ps in strays:
                    if ps.body_name in used_strays or ps.color != exp_color:
                        continue
                    dist = float(np.hypot(float(ps.pos[0]) - tx, float(ps.pos[1]) - ty))
                    fb_pairs.append((dist, ps, sq))
            fb_pairs.sort(key=lambda t: t[0])
            for _, ps, sq in fb_pairs:
                if ps.body_name in used_strays or sq in filled_squares:
                    continue
                used_strays.add(ps.body_name)
                filled_squares.add(sq)
                fixes.append((ps, sq))

        # Gen 3 (`opt_tier >= 3`): Off-board reachable piece rescue! If a needed board piece was flung
        # outside the board boundary (still within robot reach `r_base < 0.62 m`), retrieve it back onto
        # its expected square instead of looping empty clock punches!
        if getattr(self, "opt_tier", 1) >= 3 and self.env_info is not None:
            still_unfilled = [(sq, ch) for sq, ch in missing_squares if sq not in filled_squares]
            if still_unfilled:
                bx, by = float(self.env_info.base_pos[0]), float(self.env_info.base_pos[1])
                for sq, expected_ch in still_unfilled:
                    exp_color = Color.WHITE if expected_ch.isupper() else Color.BLACK
                    exp_pt = expected_ch.upper()
                    cands_off = []
                    for ps in priv.pieces:
                        if (not ps.is_off_board) or ps.body_name in used_strays:
                            continue
                        if ps.color != exp_color or ps.piece_type.value != exp_pt:
                            continue
                        r_b = float(np.hypot(float(ps.pos[0]) - bx, float(ps.pos[1]) - by))
                        if 0.19 < r_b < 0.62 and float(ps.pos[2]) > 0.0:
                            cands_off.append((r_b, ps))
                    if cands_off:
                        cands_off.sort(key=lambda t: t[0])
                        best_off = cands_off[0][1]
                        used_strays.add(best_off.body_name)
                        filled_squares.add(sq)
                        fixes.append((best_off, sq))

        # Topologically order `fixes` so if piece B is currently sitting near piece A's destination `sq_A`,
        # we move piece B BEFORE placing piece A onto `sq_A`!
        ordered_fixes: List[Tuple[PieceStateObs, int]] = []
        pending = list(fixes)
        while pending:
            progressed = False
            for idx_f, (ps_f, sq_f) in enumerate(pending):
                tx_f, ty_f = self._square_xy(sq_f, priv)
                blocked_by_other = any(
                    other_ps.body_name != ps_f.body_name
                    and float(np.hypot(float(other_ps.pos[0]) - tx_f, float(other_ps.pos[1]) - ty_f)) < 0.038
                    for other_ps, _ in pending
                )
                if not blocked_by_other:
                    ordered_fixes.append(pending.pop(idx_f))
                    progressed = True
                    break
            if not progressed:
                # Cycle (e.g., two pieces sitting on each other's target squares): break cycle cleanly!
                ordered_fixes.append(pending.pop(0))

        # Settle-first gate: pause briefly (up to 0.28 s max) while any target piece OR any validator-displaced
        # piece (including an upright wobbling Staunton piece > 5.5 cm/s!) is actively moving, preventing
        # premature clock-press rejections (`Physical board disorder: still moving`)!
        extra_strays_chk = [ps for ps in strays if ps.body_name not in used_strays]
        disp_set = set(priv.displaced_pieces)
        moving_target = any(
            (not ps.is_upright) and float(np.hypot(ps.lin_vel[0], ps.lin_vel[1])) > 0.055
            for ps in ([p for p, _ in ordered_fixes] + extra_strays_chk)
        ) or any(
            ps.body_name in disp_set and float(np.linalg.norm(ps.lin_vel)) > 0.065
            for ps in priv.pieces
            if not ps.is_off_board
        )
        if moving_target and self._recovery_settle_wait < 14:
            self._recovery_settle_wait += 1
            self._staged_needs_replan = was_staged
            if not was_staged:
                self._recovery_attempts = max(0, self._recovery_attempts - 1)
            return
        self._recovery_settle_wait = 0

        # If `ordered_fixes` is empty yet validator still flags an on-board displaced piece (e.g. a piece
        # pushed onto a square boundary or slightly rocking/off-center), re-seat it back to dead center
        # instead of looping empty clock punches!
        if (not ordered_fixes) and disp_set:
            for ps in priv.pieces:
                if (not ps.is_off_board) and ps.body_name in disp_set and ps.square is not None and ps.body_name in assigned_names:
                    ordered_fixes.append((ps, int(ps.square)))
                    break
        # Sensor-noise safety net (e.g. RGB-D / NoisyGT): if clock rejected the board yet estimator saw
        # zero displaced pieces, re-center the most off-center upright piece (`> 12 mm`, or `to_sq`) instead
        # of punching the clock repeatedly without fixing the borderline piece!
        if (not ordered_fixes) and (not extra_strays_chk) and self._recovery_attempts >= 1:
            off_cands = [
                ps for ps in priv.pieces
                if (not ps.is_off_board) and ps.is_upright and ps.square is not None and float(ps.square_offset_m) > 0.012
            ]
            if off_cands:
                worst_ps = max(off_cands, key=lambda p: float(p.square_offset_m))
                ordered_fixes.append((worst_ps, int(worst_ps.square)))
            elif self._recovery_attempts == 1 and self._planned_move is not None:
                for ps in priv.pieces:
                    if (not ps.is_off_board) and ps.is_upright and ps.square == self._planned_move.to_sq:
                        ordered_fixes.append((ps, int(ps.square)))
                        break

        cur_pos = obs.proprio.ee_pos_world.copy()
        cur_q = obs.proprio.qpos.copy()
        phases: List[_ActionPhase] = []
        moved_names: List[str] = []
        rec_placed_obs: List[ObstacleCylinder] = []

        self._in_recovery_mode = True
        try:
            # Closed-loop 1-piece-at-a-time recovery whenever ANY piece is fallen/displaced so every
            # subsequent repair reads fresh settled coordinates instead of 1.5-second-old stale poses!
            # Protect own-color RGB-D `est_` split blobs from being thrown away, while ALLOWING real
            # ground-truth own-color captured pieces bumped back onto the board rim to be cleared cleanly
            # (fixes infinite 50-165 bad-press loops when a captured own piece rolls onto the board rim!).
            extra_strays = [
                ps for ps in strays
                if ps.body_name not in used_strays
                and ((not ps.body_name.startswith("est_")) or ps.color != self.color)
            ]
            has_fallen_op = any(not ps.is_upright for ps in extra_strays) or any(
                not ps.is_upright for ps, _ in ordered_fixes
            )
            ops_budget = 1 if has_fallen_op else 2
            total_ops = len(extra_strays) + len(ordered_fixes)
            if total_ops > ops_budget:
                self._staged_needs_replan = True

            # 1. Restore/upright missing or displaced board pieces FIRST (especially critical in RGB-D mode
            # so a split fallen blob is stood up onto its square before any unmatched fragment is discarded!)
            for ps, sq in ordered_fixes:
                if ops_budget <= 0:
                    break
                t_key = (
                    f"est_{ps.color.value}_{ps.piece_type.value}"
                    if ps.body_name.startswith("est_")
                    else ps.body_name
                )
                tries = self._recovery_piece_tries.get(t_key, 0) + 1
                self._recovery_piece_tries[t_key] = tries
                self._recovery_yaw_flip = (tries % 2 == 0)
                tx, ty = self._square_xy(sq, priv)
                dest = np.array([tx, ty, priv.board_top_z], dtype=np.float64)
                cur_pos, cur_q = self._append_pick_and_place(
                    phases, cur_pos, cur_q, ps, dest, priv, moved_names, rec_placed_obs
                )
                self._recovery_yaw_flip = False
                ops_budget -= 1
                if self._staged_needs_replan:
                    # Stop batch right after standing a fallen piece upright on an interior staging square so
                    # the next tick immediately re-plans Stage 2 using the piece's exact live upright coordinates!
                    break

            # 2. Remove any remaining un-needed opponent captured pieces sitting on the board (off-board drop!)
            for ps in extra_strays:
                if ops_budget <= 0:
                    break
                slot = self._select_best_capture_slot((float(ps.pos[0]), float(ps.pos[1])), (0.0, 0.0), priv)
                cur_pos, cur_q = self._append_pick_and_place(
                    phases, cur_pos, cur_q, ps, slot, priv, moved_names, rec_placed_obs
                )
                ops_budget -= 1

            if not self._staged_needs_replan:
                rem_obs = self._build_obstacles(priv, exclude_names=moved_names) + rec_placed_obs
                self._append_clock_punch(
                    phases, cur_pos, cur_q, priv, rem_obs, extra_depth_m=min(0.0035, 0.0012 * self._recovery_attempts)
                )
        finally:
            self._in_recovery_mode = False

        self._phases = deque(phases)
        self._active_phase = None

    def _plan_or_step_off_turn(self, obs: Observation) -> RobotAction:
        """Time-optimal perimeter retraction & stationary pre-positioning during opponent's turn."""
        if (
            self.env_info is None
            or self._ik is None
            or obs.proprio is None
            or self.env_info.off_turn_mode == "locked"
        ):
            return RobotAction.hold()

        # On humanoid OpenArm, hold `home_qpos` at game start (already in safe zone), and after punching the
        # `+X` clock retract straight back along `x = +0.305m` to `(+0.305, ±0.275, 0.175)` without crossing the board!
        if self.env_info.robot_type == "openarm":
            if self._off_turn_parked_q is not None:
                return RobotAction.joint_pos(self._off_turn_parked_q, gripper=0.0)
            q_now = obs.proprio.qpos
            if float(np.linalg.norm(q_now - self.env_info.home_qpos)) < 0.04:
                self._off_turn_parked_q = self.env_info.home_qpos.copy()
                return RobotAction.joint_pos(self._off_turn_parked_q, gripper=0.0)
            if self._off_turn_traj is None:
                p_now = obs.proprio.ee_pos_world.copy()
                y_perim = -0.275 if self.color == Color.WHITE else 0.275
                x_park = max(0.295, float(p_now[0])) if p_now[0] >= 0.0 else min(-0.265, float(p_now[0]))
                p_lift = np.array([p_now[0], p_now[1], max(0.165, float(p_now[2]))], dtype=np.float64)
                p_park = np.array([x_park, y_perim, 0.175], dtype=np.float64)
                yaw_now_oa = self._ik.extract_world_yaw(q_now)
                yaw_park_oa = self._ik.choose_low_twist_openarm_yaw(p_park, q_now, tilt_rad=0.0)
                q_lift = self._ik.solve_grasp_ik(p_lift, seed_q=q_now, desired_world_yaw=yaw_now_oa, max_iters=14)
                q_park = self._ik.solve_grasp_ik(p_park, seed_q=q_lift, desired_world_yaw=yaw_park_oa, max_iters=20)
                q_knots = np.vstack([
                    [(1.0 - a) * q_now + a * q_lift for a in np.linspace(0.0, 1.0, 6)[:-1]],
                    [(1.0 - a) * q_lift + a * q_park for a in np.linspace(0.0, 1.0, 12)],
                ])
                c_knots = np.array([self._ik.forward_kinematics(qk)[0] for qk in q_knots])
                from .topp import solve_topp

                self._off_turn_traj = solve_topp(
                    q_path=q_knots,
                    cart_path=c_knots,
                    v_max=self._v_max * 0.75,
                    a_max=self._a_max * 0.60,
                    dt=self.env_info.control_dt,
                )
                self._off_turn_idx = 0
            tr_oa = self._off_turn_traj
            idx_oa = min(self._off_turn_idx, len(tr_oa.q) - 1)
            self._off_turn_idx += 1
            if self._off_turn_idx >= len(tr_oa.q):
                self._off_turn_parked_q = tr_oa.q[-1].copy()
                self._off_turn_traj = None
                return RobotAction.joint_pos(self._off_turn_parked_q, gripper=0.0)
            return RobotAction.joint_pos(tr_oa.q[idx_oa], gripper=0.0)

        pred_mv = self._ponderer.predicted_own_move()
        if pred_mv is not None:
            f_idx, _ = square_to_file_rank(pred_mv.from_sq)
            pred_x = float((f_idx - 3.5) * self.env_info.square_size)
        else:
            pred_x = 0.0

        # On 4-DOF SCARA, keep off-turn pre-positioning on the clock side (`x >= +0.22m`) so its
        # gripper clears its central z-pedestal (r=5.5cm) AND its 31cm horizontal elbow folds behind |y| >= 0.50m!
        if self.env_info.robot_type == "scara":
            pred_x = max(0.22, pred_x)
        elif self.env_info.robot_type == "openarm":
            # Keep OpenArm parked on its open right/clock side (`+0.20m` for White, `-0.20m` for Black)
            pred_x = max(0.20, pred_x) if self.color == Color.WHITE else min(-0.20, pred_x)

        # Once parked at `pred_x`, hold exact fixed `q` (`0.00 rad/s`!)
        if (
            self._off_turn_parked_q is not None
            and self._off_turn_parked_x is not None
            and abs(pred_x - self._off_turn_parked_x) < 1e-3
        ):
            return RobotAction.joint_pos(self._off_turn_parked_q, gripper=0.0)

        is_large_arm = abs(float(self.env_info.base_pos[1])) > 0.39 or self.env_info.robot_type == "fanuc"
        min_m = 0.305 if is_large_arm else (0.295 if self.env_info.robot_type == "scara" else 0.285)
        safe_margin = max(min_m, self.env_info.safe_zone_xy_margin + 0.040)
        y_home = -safe_margin if self.color == Color.WHITE else safe_margin
        z_ready = 0.115 if self.env_info.robot_type == "openarm" else (0.285 if is_large_arm else 0.195)

        # Plan smooth 2-stage L-perimeter TOPP trajectory if none active or target file changed
        if self._off_turn_traj is None or (
            self._off_turn_parked_x is not None and abs(pred_x - self._off_turn_parked_x) >= 1e-3
        ):
            self._off_turn_parked_q = None
            self._off_turn_parked_x = pred_x
            p_now = obs.proprio.ee_pos_world.copy()
            q_now = obs.proprio.qpos.copy()

            # Build safe L-corner path around board perimeter
            need_corner = (p_now[1] > y_home + 0.020) if self.color == Color.WHITE else (p_now[1] < y_home - 0.020)
            pts: List[np.ndarray] = []
            if need_corner:
                cx = max(safe_margin, float(p_now[0])) if p_now[0] >= 0 else min(-safe_margin, float(p_now[0]))
                p_corner = np.array([cx, y_home, z_ready], dtype=np.float64)
                for a in np.linspace(0.0, 1.0, 14):
                    pts.append((1.0 - a) * p_now + a * p_corner)
                p_mid = p_corner
            else:
                p_mid = p_now

            p_goal = np.array([pred_x, y_home, z_ready], dtype=np.float64)
            for a in np.linspace(0.0, 1.0, 16)[1 if pts else 0 :]:
                pts.append((1.0 - a) * p_mid + a * p_goal)

            cart_arr = np.stack(pts, axis=0)
            q_list: List[np.ndarray] = []
            q_s = q_now.copy()
            for pt in cart_arr:
                q_s = self._ik.solve_topdown_ik(pt, seed_q=q_s)
                q_list.append(q_s)
            from .topp import solve_topp

            self._off_turn_traj = solve_topp(
                q_path=np.stack(q_list, axis=0),
                cart_path=cart_arr,
                v_max=self._v_max * 0.85,
                a_max=self._a_max * 0.70,
                dt=self.env_info.control_dt,
            )
            self._off_turn_idx = 0

        tr = self._off_turn_traj
        idx = min(self._off_turn_idx, len(tr.q) - 1)
        self._off_turn_idx += 1
        if self._off_turn_idx >= len(tr.q):
            self._off_turn_parked_q = tr.q[-1].copy()
            self._off_turn_traj = None
            return RobotAction.joint_pos(self._off_turn_parked_q, gripper=0.0)

        # No aggressive ID lead needed during relaxed off-turn perimeter glide (prevents boundary overshoot)
        return RobotAction.joint_pos(tr.q[idx], gripper=0.0)

    def on_obs(self, obs: Observation) -> None:
        self._latest_obs = obs
        if not obs.is_my_turn:
            if obs.privileged is not None:
                self._ponderer.update_opponent_turn(
                    obs.privileged.turn_start_fen,
                    self.color,
                    obs.clock.time_left(self.color),
                )
            self._phases.clear()
            self._active_phase = None
            self._current_turn_fen = None
            self._planned_move = None
            return

        # Reset off-turn state & pause stale background pondering upon entering our turn
        self._ponderer.pause_for_own_turn()
        self._off_turn_traj = None
        self._off_turn_parked_q = None
        self._off_turn_parked_x = None

        if obs.privileged is not None:
            if self._current_turn_fen != obs.privileged.turn_start_fen:
                self._plan_turn(obs)
            elif self._active_phase is None and not self._phases:
                self._plan_recovery(obs)

    def _is_board_ready_for_clock(self, priv: PrivilegedBoardObs) -> bool:
        """Fast pre-clock live check to catch fallen pieces, missed picks, or dropped movers BEFORE flying to the clock."""
        if getattr(self, "_disable_pre_clock_gate", False):
            return True
        if self._planned_move is None:
            return True
        # 1. Any knocked-over piece on the playing board must be stood up before hitting the clock
        for ps in priv.pieces:
            if (not ps.is_off_board) and (not ps.is_upright):
                return False
        # 2. Check if our intended move's target square is actually occupied by our color (or board untouched)
        start_st = ChessState.from_fen(priv.turn_start_fen)
        if all(start_st.board[sq] == priv.observed_grid[sq] for sq in range(64)):
            return False
        to_ch = priv.observed_grid[self._planned_move.to_sq]
        if to_ch is None:
            return False
        if (self.color == Color.WHITE and not to_ch.isupper()) or (self.color == Color.BLACK and to_ch.isupper()):
            return False
        return True

    def get_action(self) -> RobotAction:
        obs = self._latest_obs
        if obs is None or self._ik is None or self.env_info is None or obs.proprio is None:
            return RobotAction.hold()

        if not obs.is_my_turn:
            return self._plan_or_step_off_turn(obs)

        if self._active_phase is None:
            if not self._phases:
                return RobotAction.hold()
            self._active_phase = self._phases.popleft()
            self._traj_idx = 0
            self._settle_idx = 0
            self._dwell_idx = 0

        ph = self._active_phase
        # Pre-clock live verification gate: wait until the gripper has vertically unstraddled clear of the
        # just-placed piece (`ee_z >= unstraddle_z - 0.010`) BEFORE checking live board validity, so aborting
        # never sweeps sideways through a freshly placed piece AND still saves ~1.6s vs flying to the clock!
        if (
            ph.kind == "traj_clock"
            and obs.privileged is not None
            and self._pre_clock_aborts < 3
            and self._traj_idx >= 4
            and float(obs.proprio.ee_pos_world[2]) >= max(0.095, ph.unstraddle_z - 0.010)
            and not self._is_board_ready_for_clock(obs.privileged)
        ):
            self._pre_clock_aborts += 1
            self._active_phase = None
            self._phases.clear()
            self._plan_recovery(obs)
            if not self._phases:
                return RobotAction.hold()
            self._active_phase = self._phases.popleft()
            self._traj_idx = 0
            self._settle_idx = 0
            self._dwell_idx = 0
            ph = self._active_phase
        if ph.kind == "dwell":
            assert ph.target_pos is not None
            q_hold = self._ik.solve_grasp_ik(
                ph.target_pos,
                seed_q=obs.proprio.qpos,
                desired_world_yaw=ph.target_yaw,
                tilt_rad=ph.target_tilt,
                tilt_azimuth_world=ph.target_tilt_az,
            )
            self._dwell_idx += 1
            if self._dwell_idx >= ph.dwell_steps:
                self._active_phase = None
                if ph.post_pinch_ctx is not None:
                    self._plan_post_pinch_upright(obs, ph.post_pinch_ctx)
            return RobotAction.joint_pos(q_hold, gripper=ph.gripper)

        # Trajectory phase with computed-torque feedforward + closed-loop terminal alignment gate!
        assert ph.traj is not None
        tr = ph.traj
        # On 'traj_clock', keep fingers open until physically above `unstraddle_z - 0.008`!
        still_unstraddling = (
            ph.kind == "traj_clock"
            and self._traj_idx < int(0.65 * len(tr.q))
            and float(obs.proprio.ee_pos_world[2]) < ph.unstraddle_z - 0.008
        )
        if still_unstraddling:
            g_cmd = 0.0 if self.env_info.ee_type == "suction" else self.open_gripper_cmd
        else:
            g_cmd = ph.gripper

        if self._traj_idx < len(tr.q):
            k = self._traj_idx
            self._traj_idx += 1
            if self.use_feedforward:
                u_cmd = self._ik.compute_feedforward_ctrl(
                    tr.q[k], tr.qd[k], tr.qdd[k], self._kp, self._kv
                )
            else:
                u_cmd = tr.q[k]
            return RobotAction.joint_pos(u_cmd, gripper=g_cmd)

        # Terminal closed-loop precision gate before advancing to grasp/release/clock!
        q_end = tr.q[-1]
        if ph.target_pos is not None:
            err = obs.proprio.ee_pos_world - ph.target_pos
            err_xy = float(np.hypot(err[0], err[1]))
            err_z = abs(float(err[2]))
            vel_ok = (not ph.require_low_vel) or (float(np.linalg.norm(obs.proprio.qvel)) < 0.45)
            if (err_xy <= ph.pos_tol_xy and err_z <= ph.pos_tol_z and vel_ok) or self._settle_idx >= ph.max_settle_steps:
                self._active_phase = None
            else:
                self._settle_idx += 1
        else:
            self._active_phase = None

        return RobotAction.joint_pos(q_end, gripper=ph.gripper)

    def close(self) -> None:
        self._ponderer.close()
        self.engine.close()
