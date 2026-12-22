"""Flagship High-ELO Robotic Bullet Chess Agent (`'apex'`).

Combines:
1. **StrongChessEngine + Shared Zobrist Transposition Table Pondering**:
   - Zero-copy `push_fast`/`pop_fast` PVS+LMR search, opening book (0.02 ms), exact move-history 3-fold
     repetition tracking with dynamic winning contempt, and endgame king-cornering checkmate mop-up.
   - Background `AsyncChessPonderer` warms the shared 131k-entry Zobrist TT at depth 4 during the
     opponent's physical movement so on-turn move selection typically finishes inside the 20 ms control
     tick (`0.000s` excess compute-time deduction!).
2. **Piece-Radius Pre-Shaped Narrow Gripper & Rapid 2-Tick Clamp / 1-Tick Release**:
   - Pre-closes parallel-jaw fingers during approach to `piece.radius + 5.8 mm`, halving finger travel
     and shrinking outer jaw footprint by ~11 mm to avoid bumping adjacent pieces.
3. **Walled-Tray Fly-Over Capture Disposal**:
   - Releases captured opponent pieces on-the-fly (`z = 0.058 m`, `s_dot_end = 0.22`) over the inner
     quadrant of the walled capture tray without plunging inside or stopping to zero velocity, cutting
     capture overhead by ~0.8 seconds per capture.
4. **Through-Button Clock Strike & Low-Altitude Boundary-Hugging Off-Turn Pre-Placement**:
   - Strikes through the 3.2 mm clock switch threshold at non-zero terminal speed (`s_dot_end = 0.50`),
     then immediately glides to a low-altitude perimeter crouch (`|y| = 0.258 m, z = 0.110 m`) aligned
     with the predicted next piece's file, wrist yaw, and pre-shaped jaw width.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Sequence, Tuple

import numpy as np

from chessbench.chess_core import (
    ChessEngine,
    ChessState,
    Move,
    NativeChessEngine,
    SharedTranspositionTable,
    StrongChessEngine,
    UCIChessEngine,
    file_rank_to_square,
    make_chess_engine,
    native_engine_available,
    square_to_file_rank,
)
from chessbench.chess_core.rules import STARTING_FEN, make_piece_char
from chessbench.config import Color, PieceType
from chessbench.env.types import Observation, PieceStateObs, PrivilegedBoardObs, RobotAction
from .base import register_agent
from .controllers import PathTrackingController, ResidualPathTrackingController, ResidualTrackingPolicy
from .ponder import AsyncChessPonderer
from .time_optimal_agent import TimeOptimalPickPlaceAgent, _ActionPhase
from .topp import ObstacleCylinder, plan_blended_3d_transfer, plan_fastest_3d_arch, solve_topp


class ApexBulletAgent(TimeOptimalPickPlaceAgent):
    """High-ELO embodied robotic bullet-chess agent (`'apex'`)."""

    def __init__(
        self,
        max_depth: Optional[int] = None,
        calm_time_sec: float = 22.0,
        scramble_time_sec: float = 3.5,
        time_penalty_max_cp_per_sec: float = 190.0,
        engine_spec: str = "native",
        seed: int = 0,
        name: Optional[str] = None,
        opt_tier: int = 4,
        edge_sweep: bool = False,
        strict_clearance: bool = True,
        use_path_controller: bool = True,
        tracker: str = "auto",
        tracker_weights: Optional[str] = None,
        tactile_control: bool = True,
        rl_recover: bool = False,
        rl_recover_weights: Optional[str] = None,
    ) -> None:
        self.opt_tier = int(opt_tier)
        self.edge_sweep = bool(edge_sweep)
        self.strict_clearance = bool(strict_clearance)
        self.use_path_controller = bool(use_path_controller)
        self.tracker_mode = str(tracker or "classical").strip().lower()
        self.tracker_weights = tracker_weights
        self.tactile_control = bool(tactile_control and self.opt_tier >= 4)
        self.rl_recover = bool(rl_recover and self.opt_tier >= 4)
        self.rl_recover_weights = rl_recover_weights
        self._rl_recover_policy = None
        self._rl_rec_state: Optional[dict] = None
        self._path_ctrl: Optional[PathTrackingController] = None
        self._path_done: bool = False
        self._dwell_recentered: bool = False
        self._carry_zero_pad_ticks: int = 0
        self._tactile_aborts: int = 0
        self._last_gripped_opening_m: float = 0.0
        self._shared_tt = SharedTranspositionTable(size_pow2=17)
        self._engine_spec = str(engine_spec or "native").strip()
        use_native = self._engine_spec.startswith("native") and native_engine_available()
        if max_depth is not None:
            resolved_depth = int(max_depth)
        elif use_native:
            resolved_depth = 14 if self.opt_tier >= 3 else (12 if self.opt_tier >= 2 else 10)
        else:
            resolved_depth = 4

        if self._engine_spec == "native":
            if use_native:
                self.strong_engine: ChessEngine = NativeChessEngine(
                    max_depth=resolved_depth,
                    max_time_sec=0.090 if self.opt_tier >= 3 else (0.085 if self.opt_tier >= 2 else 0.055),
                    use_book=True,
                    book_variety=True,
                    noise_cp=0,
                    endgame_mode=1 if self.opt_tier >= 3 else 0,
                    seed=seed,
                )
            else:
                self.strong_engine = StrongChessEngine(
                    max_depth=resolved_depth,
                    max_time_sec=0.045,
                    noise_cp=3,
                    use_book=True,
                    shared_tt=self._shared_tt,
                    seed=seed,
                )
        else:
            self.strong_engine = make_chess_engine(
                self._engine_spec,
                seed=seed,
                shared_tt=self._shared_tt,
            )
        self._is_native_engine = isinstance(self.strong_engine, NativeChessEngine)
        self._is_uci_engine = isinstance(self.strong_engine, UCIChessEngine)

        super().__init__(
            engine=self.strong_engine,
            vel_scale=0.99,
            acc_scale=0.96,
            carry_horiz_acc_mps2=14.5,
            carry_vert_acc_mps2=18.0,
            empty_horiz_acc_mps2=29.0,
            empty_vert_acc_mps2=32.0,
            clear_lane_lift_m=0.015,
            grasp_dwell_steps=2,
            release_dwell_steps=2,
            open_gripper_cmd=0.0,
            use_feedforward=True,
            flexible_grasp=False,
            max_grasp_tilt_rad=0.26,
            clock_punch_tilt_rad=0.08,
            seed=seed,
            name=name or "ApexBulletAgent",
        )
        # Replace default ponderer with native zero-GIL C ponderer (or shared-TT strong fallback)
        self._ponderer.close()
        if self._is_native_engine:
            eg_suffix = ",endgame=1" if self.opt_tier >= 3 else ""
            ponder_spec = f"native:depth={max(10, resolved_depth)},time={0.090 if self.opt_tier >= 3 else 0.080}{eg_suffix}"
        elif self._engine_spec.startswith(("uci:", "strong", "builtin")):
            ponder_spec = self._engine_spec
        else:
            ponder_spec = f"strong:depth={max(5, resolved_depth)},time=0.068"
        self._ponderer = AsyncChessPonderer(
            engine_spec=ponder_spec,
            max_candidates=6,
            seed=seed,
            shared_tt=self._shared_tt,
        )

        self.max_depth = int(resolved_depth)
        self.calm_time_sec = float(calm_time_sec)
        self.scramble_time_sec = float(scramble_time_sec)
        self.time_penalty_max_cp_per_sec = float(time_penalty_max_cp_per_sec)

        self._initial_game_fen: str = STARTING_FEN
        self._last_hist_len: int = -1
        self._off_turn_parked_goal: Optional[Tuple[float, float, float]] = None
        self._off_turn_parked_yaw: float = 0.0
        self._off_turn_parked_grip: float = 0.22
        self._opp_track_fen: str = ""
        self._opp_touched_from_sq: Optional[int] = None
        self._opp_touched_to_sq: Optional[int] = None
        self.current_urgency: float = 0.0
        self.approach_blend_radius: float = 0.020
        self.pre_pick_extra_z: float = 0.0
        self._holding_piece_for_offturn_drop: bool = False
        self._used_apron_drops: List[Tuple[float, float]] = []

    def setup(self, color: Color, env_info) -> None:
        super().setup(color, env_info)
        assert self._ik is not None
        is_fanuc = env_info.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id")
        is_agilus = env_info.robot_type in ("agilus", "kuka_agilus")
        # Auto-select learned RL-v4b tracker on FANUC+FinRay (+101 ELO pooled), while keeping Agilus
        # on its 2667-ELO classical tracker by default (`apex:tracker=learned` loads agilus_residual_tracker.npz!)
        use_learned_tracker = (
            self.tracker_mode in ("learned", "residual", "rl")
            or (
                self.tracker_mode == "auto"
                and self.opt_tier >= 4
                and (not self.edge_sweep)
                and is_fanuc
                and env_info.ee_type == "finray"
            )
        )
        if not self.use_path_controller:
            self._path_ctrl = None
        elif use_learned_tracker and self._ik.dof == 6:
            import os

            default_w = "agilus_residual_tracker.npz" if is_agilus else "fanuc_residual_tracker.npz"
            w_path = self.tracker_weights or os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "assets",
                "weights",
                default_w,
            )
            if os.path.exists(w_path):
                policy = ResidualTrackingPolicy.load(w_path)
                self._path_ctrl = ResidualPathTrackingController(
                    ik=self._ik,
                    dt=env_info.control_dt,
                    kp_nom=self._kp,
                    kv_nom=self._kv,
                    policy=policy,
                )
            else:
                self._path_ctrl = PathTrackingController(
                    ik=self._ik,
                    dt=env_info.control_dt,
                    kp_nom=self._kp,
                    kv_nom=self._kv,
                )
        else:
            self._path_ctrl = PathTrackingController(
                ik=self._ik,
                dt=env_info.control_dt,
                kp_nom=self._kp,
                kv_nom=self._kv,
            )
        self._path_done = False
        self._rl_rec_state = None
        self._rl_recover_policy = None
        if (
            self.rl_recover
            and (is_fanuc or is_agilus)
            and env_info.ee_type in ("finray", "robotiq")
        ):
            import os
            from chessbench.rl.contact_recovery_env import ContactRecoveryPolicy

            # Use multi-embodiment/robot-specific weights if present, else zero-shot transfer Cartesian policy!
            w_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "weights")
            if self.rl_recover_weights:
                rw_path = self.rl_recover_weights
            elif is_agilus and os.path.exists(os.path.join(w_dir, "agilus_contact_recovery.npz")):
                rw_path = os.path.join(w_dir, "agilus_contact_recovery.npz")
            elif is_fanuc and os.path.exists(os.path.join(w_dir, "fanuc_contact_recovery.npz")):
                rw_path = os.path.join(w_dir, "fanuc_contact_recovery.npz")
            elif os.path.exists(os.path.join(w_dir, "multi_contact_recovery.npz")):
                rw_path = os.path.join(w_dir, "multi_contact_recovery.npz")
            else:
                rw_path = os.path.join(w_dir, "fanuc_contact_recovery.npz")
            if os.path.exists(rw_path):
                self._rl_recover_policy = ContactRecoveryPolicy.load(rw_path)

    def close(self) -> None:
        super().close()
        try:
            self.strong_engine.close()
        except Exception:
            pass

    def _reconstruct_game_state(self, priv: PrivilegedBoardObs) -> ChessState:
        """Reconstruct `ChessState` with exact game repetition history (`position_counts`)."""
        hlen = len(priv.move_history_uci)
        if hlen == 0 or hlen < self._last_hist_len:
            self._initial_game_fen = priv.turn_start_fen
            self._shared_tt.clear()
            if hasattr(self.strong_engine, "clear_tt"):
                self.strong_engine.clear_tt()  # type: ignore[attr-defined]
        self._last_hist_len = hlen
        return ChessState.reconstruct_with_history(
            self._initial_game_fen,
            priv.move_history_uci,
            fallback_fen=priv.turn_start_fen,
        )

    def _pre_grasp_cmd(self, piece: Optional[PieceStateObs], margin_m: float = 0.0058) -> float:
        """Compute piece-tailored partial gripper opening (`[0.0, 0.50]`) clearing crowns & overhanging snouts."""
        if self.env_info is None or self.env_info.ee_type == "suction":
            return 0.0
        if piece is None or not piece.is_upright:
            return 0.04
        max_open = 0.0230 if self.env_info.ee_type == "finray" else 0.0235
        if piece.asymmetric_snout:
            # When aligned across the 3D Knight's flat cheeks (`waist_radius ~ 6.6 mm`), no snout overhang
            # lies along the finger-opening axis, so a sleek 14.5 mm opening slips easily between neighbors!
            eff_r = float(piece.waist_radius) if piece.waist_radius > 0.0 else float(piece.radius)
            desired_half = eff_r + margin_m + 0.0018
            return float(np.clip(1.0 - desired_half / max_open, 0.04, 0.44))

        # Must clear ANY overhanging upper crown/coronet/battlement (`crown_radius >= waist_radius`) on descent & liftoff!
        crown_r = max(float(piece.radius), float(piece.crown_radius))
        desired_half = crown_r + margin_m
        return float(np.clip(1.0 - desired_half / max_open, 0.0, 0.48))

    def _extract_grasp_yaw(self, q: np.ndarray) -> float:
        """Return `desired_world_yaw` convention matching `solve_grasp_ik` for BOTH White and Black robots!"""
        assert self._ik is not None and self.env_info is not None
        raw = self._ik.extract_world_yaw(q)
        if self.env_info.robot_type == "openarm":
            return raw
        base_off = float(self.env_info.base_yaw - 0.5 * np.pi)
        return float(np.arctan2(np.sin(raw - base_off), np.cos(raw - base_off)))

    def _has_crown_overhang(self, piece: PieceStateObs) -> bool:
        """True if upper crown/coronet overhangs the pinch waist by > 3.2 mm (e.g. Staunton King, Queen, Rook, Bishop)."""
        if piece.asymmetric_snout or piece.waist_radius <= 0.0 or piece.crown_radius <= 0.0:
            return False
        return (float(piece.crown_radius) - float(piece.waist_radius)) > 0.0032

    def _knight_cheek_grasp_frame(
        self,
        piece: PieceStateObs,
        obstacles: Sequence[ObstacleCylinder],
    ) -> Tuple[float, np.ndarray, bool]:
        """Extract 3D Knight cheek-aligned jaw yaw & `-1.8 mm` neck XY offset from `piece.quat`.

        Returns `(jaw_yaw_world, xy_neck_offset_world_2d, cheek_lane_clear)`.
        """
        import mujoco

        rm = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rm, np.asarray(piece.quat, dtype=np.float64))
        rmat = rm.reshape(3, 3)
        snout_xy = rmat[:2, 0].copy()
        s_norm = float(np.linalg.norm(snout_xy))
        if s_norm < 1e-6:
            snout_xy = np.array([0.0, 1.0], dtype=np.float64)
        else:
            snout_xy /= s_norm
        cheek_xy = np.array([-snout_xy[1], snout_xy[0]], dtype=np.float64)

        cheek_yaw = float(np.arctan2(cheek_xy[1], cheek_xy[0]))
        # Use 180-deg parallel-jaw symmetry to keep wrist yaw in `[-pi/2, +pi/2]`
        if cheek_yaw > 0.5 * np.pi:
            cheek_yaw -= float(np.pi)
        elif cheek_yaw < -0.5 * np.pi:
            cheek_yaw += float(np.pi)

        px, py = float(piece.pos[0]), float(piece.pos[1])
        neck_off = -0.0018 * snout_xy
        gx, gy = px + float(neck_off[0]), py + float(neck_off[1])

        # Verify neither cheek finger corridor (`±cheek_xy` out to 24 mm) collides with an adjacent piece
        lane_clear = True
        for o in obstacles:
            rel = np.array([o.x - gx, o.y - gy], dtype=np.float64)
            along_f = abs(float(np.dot(rel, cheek_xy)))
            perp_f = abs(float(np.dot(rel, snout_xy)))
            if along_f < (0.021 + o.radius) and perp_f < (0.010 + o.radius):
                lane_clear = False
                break
        return cheek_yaw, neck_off, lane_clear

    def _embodiment_speed_factor(self) -> float:
        """Relative physical move duration multiplier (`1.0` for compact FANUC/Agilus/SCARA, `1.45` for OpenArm/UR5e)."""
        if self.env_info is None:
            return 1.0
        if self.env_info.robot_type in ("openarm", "ur5e", "franka"):
            return 1.45
        if self.env_info.robot_type == "yaskawa":
            return 1.20
        return 1.0

    def compute_urgency(self, my_time_sec: float, opp_time_sec: float, increment_sec: float) -> float:
        t_eff = max(0.0, float(my_time_sec)) + 2.5 * max(0.0, float(increment_sec))
        deficit = max(0.0, float(opp_time_sec) - float(my_time_sec))
        # Gen 4 (`opt_tier >= 4`): When facing a much faster opponent (e.g. 0s Stockfish or faster robot),
        # start ramping speed-awareness earlier (`calm_eff = 26.5s`) so we don't wait until 15s left to speed up!
        calm_eff = (
            self.calm_time_sec + min(5.5, max(0.0, deficit - 12.0) * 0.25)
            if self.opt_tier >= 4
            else self.calm_time_sec
        )
        span = max(1.0, calm_eff - self.scramble_time_sec)
        u_clock = float(np.clip((calm_eff - t_eff) / span, 0.0, 1.0))
        u_def_cap = 0.36 if self.opt_tier >= 4 else 0.25
        u_def = float(np.clip((deficit - 2.5) / 12.0, 0.0, u_def_cap))
        return float(np.clip(max(u_clock, 0.8 * u_clock + u_def), 0.0, 1.0))

    def _apply_urgency_profile(self, u: float) -> None:
        """Keep crisp high baseline speed (`1.00` vel, `0.98..1.00` acc) even when calm, pushing carry accel further in scrambles."""
        self.current_urgency = u
        self.vel_scale = 1.00
        self.acc_scale = 0.980 + 0.020 * u
        if self.env_info is not None:
            if self.env_info.max_joint_vel is not None:
                self._v_max = self.env_info.max_joint_vel * self.vel_scale
            if self.env_info.max_joint_acc is not None:
                self._a_max = self.env_info.max_joint_acc * self.acc_scale
        if self.opt_tier >= 2:
            # Keep rock-solid carry & approach accelerations (zero overshoot / zero dropped Queens!)
            self.carry_horiz_acc_mps2 = 16.0 + 3.5 * u
            self.carry_vert_acc_mps2 = 21.0 + 4.0 * u
            self.empty_horiz_acc_mps2 = 38.0 + 6.0 * u
            self.empty_vert_acc_mps2 = 40.0 + 6.0 * u
            self.clear_lane_lift_m = 0.013 - 0.002 * u
        else:
            self.carry_horiz_acc_mps2 = 15.8 + 3.5 * u
            self.carry_vert_acc_mps2 = 20.5 + 4.0 * u
            self.empty_horiz_acc_mps2 = 38.0 + 6.0 * u
            self.empty_vert_acc_mps2 = 40.0 + 6.0 * u
            self.clear_lane_lift_m = 0.014 - 0.003 * u

    def estimate_move_exec_sec(
        self,
        state: ChessState,
        mv: Move,
        cur_ee_xy: Tuple[float, float],
        priv: PrivilegedBoardObs,
    ) -> float:
        """Fast physical execution time estimate incorporating fly-over or single-hand dual-grip capture speed."""
        sq_s = priv.square_size
        ff, fr = square_to_file_rank(mv.from_sq)
        tf, tr = square_to_file_rank(mv.to_sq)
        fx, fy = (ff - 3.5) * sq_s, (fr - 3.5) * sq_s
        tx, ty = (tf - 3.5) * sq_s, (tr - 3.5) * sq_s
        clk_x, clk_y = float(priv.my_clock_button_pos[0]), float(priv.my_clock_button_pos[1])
        is_dual = self.env_info is not None and self.env_info.ee_type == "dual_grip"
        is_oa = self.env_info is not None and self.env_info.robot_type == "openarm"
        sf = self._embodiment_speed_factor()

        mean_v = (1.05 + 0.12 * self.current_urgency) / sf
        stop_cost = 0.13 * sf
        is_cap = mv.is_en_passant or (state.board[mv.to_sq] is not None)
        cx, cy = cur_ee_xy
        dist = 0.0
        stops = 3

        if is_cap:
            if is_dual:
                # Single-pass human capture: cur -> victim(tx,ty) -> attacker(fx,fy) -> dest(tx,ty) -> +X apron -> clock!
                dist += float(np.hypot(tx - cx, ty - cy))
                dist += float(np.hypot(fx - tx, fy - ty))
                cx, cy = fx, fy
                stops += 1
            elif self.opt_tier >= 4 and not is_oa:
                # Gen 4 nearest-edge off-board apron disposal (`-X` tray, `+X` apron, or `±Y` front apron!)
                y_s = -1.0 if self.color == Color.WHITE else 1.0
                cand_drops = (
                    (-0.315, y_s * 0.125),
                    (0.305, y_s * 0.195),
                    (0.195 if tx >= 0.0 else -0.195, y_s * 0.275),
                )
                best_d = min(
                    float(np.hypot(dx - tx, dy - ty)) + float(np.hypot(fx - dx, fy - dy))
                    for dx, dy in cand_drops
                )
                dist += float(np.hypot(tx - cx, ty - cy)) + best_d
                cx, cy = fx, fy
                stops += 1
            else:
                drop_x = -0.315
                drop_y = -0.125 if self.color == Color.WHITE else 0.125
                dist += float(np.hypot(tx - cx, ty - cy))
                dist += float(np.hypot(drop_x - tx, drop_y - ty))
                dist += float(np.hypot(fx - drop_x, fy - drop_y))
                cx, cy = fx, fy
                stops += 1

        dist += float(np.hypot(fx - cx, fy - cy))
        dist += float(np.hypot(tx - fx, ty - fy))
        if mv.is_castling:
            dist += 0.36
            stops += 2
        dist += float(np.hypot(clk_x - tx, clk_y - ty))
        cross_pen = 0.0
        if is_oa:
            # Right-handed humanoid reaches ipsilaterally ~1.1s faster than crossing across the chest,
            # and avoids cramped close-in picks directly underneath its own shoulder joint (`r < 0.24 m`).
            cross_x = (-fx if self.color == Color.WHITE else fx)
            cross_pen = 1.6 * max(0.0, cross_x)
            if self._ik is not None:
                r_sh = float(np.hypot(fx - float(self._ik._shoulder_pos_world[0]), fy - float(self._ik._shoulder_pos_world[1])))
                if r_sh < 0.24:
                    cross_pen += 0.55 * (0.24 - r_sh) / 0.06
            # Asymmetric overhanging Knights on a crowded back rank require cheek alignment + high hop
            mover_ch = state.board[mv.from_sq]
            if (
                mover_ch is not None
                and mover_ch.upper() == "N"
                and fr in (0, 7)
                and any(p.asymmetric_snout for p in priv.pieces if not p.is_off_board)
            ):
                cross_pen += 0.45
        return stops * stop_cost + dist / mean_v + cross_pen

    def _select_apex_move(self, state: ChessState, obs: Observation) -> Move:
        """Select move combining StrongChessEngine tactical evaluation with physical execution speed."""
        assert obs.privileged is not None and obs.proprio is not None
        my_t = float(obs.clock.time_left(self.color))
        opp_t = float(obs.clock.time_left(self.color.opponent))
        inc_t = float(self.env_info.time_control_increment_sec) if self.env_info is not None else 0.0
        u = self.compute_urgency(my_t, opp_t, inc_t)
        self._apply_urgency_profile(u)

        legal = state.legal_moves()
        if len(legal) == 1:
            return legal[0]

        cur_xy = (float(obs.proprio.ee_pos_world[0]), float(obs.proprio.ee_pos_world[1]))

        # 1. Instant 0.02 ms opening book hit (when comfortable on clock).
        # On right-handed OpenArm, prefer ipsilateral GM book moves over slow cross-chest sweeps!
        if my_t >= 5.5 and hasattr(self.strong_engine, "lookup_opening_book"):
            if (
                self.env_info is not None
                and self.env_info.robot_type == "openarm"
                and hasattr(self.strong_engine, "lookup_opening_book_candidates")
            ):
                bk_cands = self.strong_engine.lookup_opening_book_candidates(state)  # type: ignore[attr-defined]
                if bk_cands:
                    disp_set = set(obs.privileged.displaced_pieces)
                    # Filter out book moves whose origin piece is currently knocked over
                    upright_sqs = {p.square for p in obs.privileged.pieces if p.is_upright and p.body_name not in disp_set and p.square is not None}
                    clean_cands = [m for m in bk_cands if m.from_sq in upright_sqs] or bk_cands
                    return min(clean_cands, key=lambda m: self.estimate_move_exec_sec(state, m, cur_xy, obs.privileged))
            book_mv = self.strong_engine.lookup_opening_book(state)  # type: ignore[attr-defined]
            if book_mv is not None:
                return book_mv

        # 2. Instant 0.02 ms pondered reply hit when calm (`u < 0.25`); once clock dips below `calm_time_sec`
        #    let `rank_root_moves` trade centipawns vs physical execution seconds!
        cached = self._ponderer.lookup_reply(state.to_fen())
        if cached is not None and u < 0.25:
            est_s = self.estimate_move_exec_sec(state, cached, cur_xy, obs.privileged)
            if est_s < 0.80 * my_t:
                return cached

        # External UCI engines without multi-move root ranking: delegate directly
        if not hasattr(self.strong_engine, "rank_root_moves"):
            return self.strong_engine.select_move(state, time_left_sec=my_t)

        hist_kwargs = (
            {
                "initial_fen": self._initial_game_fen,
                "move_history_uci": obs.privileged.move_history_uci,
            }
            if (self._is_native_engine or self._is_uci_engine)
            else {}
        )

        # 3. When comfortable on the clock (`u < 0.25`, `T_eff >= 12.8s`), play deep tactical chess
        # (depth 10-12 on native C engine!) with tight centipawn tie-break (`<= 36 cp` normally;
        # `<= 140 cp` anti-greed speed preference when already crushing `>= +500 cp`).
        t_eff = my_t + 2.5 * inc_t
        n_board_pieces = sum(1 for c in state.board if c is not None)
        is_endgame = n_board_pieces <= 14
        if u < 0.25:
            depth_calm = self.max_depth
            if self._is_native_engine:
                if self.opt_tier >= 3 and is_endgame and my_t >= 20.0:
                    # Low-branching endgame: 50–95 ms reaches depth 14–16 to find forced promotions & mates!
                    depth_calm = max(self.max_depth, 16)
                    budget_calm = min(0.095, max(0.048, my_t * 0.0024))
                elif self.opt_tier >= 2:
                    budget_calm = min(0.080, max(0.036, my_t * 0.0020))
                else:
                    budget_calm = min(0.028, max(0.016, my_t * 0.0008))
            elif self._is_uci_engine:
                assert isinstance(self.strong_engine, UCIChessEngine)
                budget_calm = min(0.080, self.strong_engine.movetime_ms / 1000.0)
            else:
                budget_calm = min(0.055, max(0.022, my_t * 0.0016))
            ranked_calm = self.strong_engine.rank_root_moves(  # type: ignore[attr-defined]
                state,
                time_left_sec=my_t,
                max_depth_override=depth_calm,
                budget_override_sec=budget_calm,
                eval_margin_cp=36 if (self.opt_tier >= 3 and is_endgame and my_t >= 20.0) else 45,
                **hist_kwargs,
            )
            top_mv, top_cp = ranked_calm[0]
            if top_cp >= 18000:
                if self.estimate_move_exec_sec(state, top_mv, cur_xy, obs.privileged) < 0.92 * my_t:
                    return top_mv
            crushing = top_cp >= 500
            if self.opt_tier >= 3 and my_t >= 16.0 and top_cp >= 350:
                # Gen 3 Winning Conversion: when clearly ahead (+3.5 pawns+) WITH comfortable clock
                # (>= 16s on 60+1), NEVER sacrifice 100+ cp of conversion progress to save 0.5s of travel!
                cap_margin = 22
                lam_calm = 18.0
            elif self.opt_tier >= 3 and is_endgame and my_t >= 20.0:
                # Equal endgame with healthy clock: slight speed tie-break without blundering tempos
                cap_margin = 28
                lam_calm = 26.0
            else:
                cap_margin = 140 if crushing else 36
                lam_calm = 95.0 if crushing else 28.0
            best_calm_mv = top_mv
            best_calm_u = -1e12
            for mv_c, cp_c in ranked_calm:
                if top_cp - cp_c > cap_margin:
                    continue
                tau_c = self.estimate_move_exec_sec(state, mv_c, cur_xy, obs.privileged)
                if tau_c >= 0.88 * my_t:
                    continue
                u_c = float(cp_c) - lam_calm * tau_c
                if u_c > best_calm_u:
                    best_calm_u = u_c
                    best_calm_mv = mv_c
            return best_calm_mv

        # 4. Under genuine clock pressure (`u >= 0.25`): use exact branch-and-bound `eval_margin_cp`
        # so time-utility tie-breaking only considers moves verified not to blunder material or mate!
        if t_eff >= 7.5:
            depth = min(8 if self._is_native_engine else 3, self.max_depth)
            budget = 0.024 if self._is_uci_engine else (0.015 if self._is_native_engine else 0.018)
        else:
            depth = min(6 if self._is_native_engine else 2, self.max_depth)
            budget = 0.012 if self._is_uci_engine else (0.009 if self._is_native_engine else 0.009)

        lam_cp = self.time_penalty_max_cp_per_sec * (u * u)
        margin_cp = min(320, int(lam_cp * 1.55) + 15)
        ranked = self.strong_engine.rank_root_moves(  # type: ignore[attr-defined]
            state,
            time_left_sec=my_t,
            max_depth_override=depth,
            budget_override_sec=budget,
            eval_margin_cp=margin_cp,
            **hist_kwargs,
        )

        best_mv, top_chess_cp = ranked[0]
        if top_chess_cp >= 19000:
            if self.estimate_move_exec_sec(state, best_mv, cur_xy, obs.privileged) < 0.94 * my_t:
                return best_mv

        best_util = -1e12
        exec_map = {m.uci: self.estimate_move_exec_sec(state, m, cur_xy, obs.privileged) for m, _ in ranked}
        for mv, chess_cp in ranked:
            tau = exec_map[mv.uci]
            flag_pen = 0.0
            if tau > 0.90 * my_t:
                flag_pen = 5000.0 + 2500.0 * (tau - 0.90 * my_t)
            # Gen 4 fast endgame conversion under clock pressure: give slight nudge to promotions when winning
            promo_bon = 35.0 if (self.opt_tier >= 4 and mv.promotion is not None and top_chess_cp >= 200) else 0.0
            util = float(chess_cp) + promo_bon - lam_cp * tau - flag_pen
            if util > best_util:
                best_util = util
                best_mv = mv

        return best_mv

    def _select_nearest_offboard_capture_drop(
        self,
        victim_xy: Tuple[float, float],
        attacker_xy: Tuple[float, float],
        priv: PrivilegedBoardObs,
        grasp_offset_z: float,
    ) -> Tuple[np.ndarray, bool]:
        """Gen 4 (`opt_tier >= 4`) Tour-Optimal Nearest-Edge Off-Board Capture Disposal!

        Instead of always carrying kingside/front-rank captures 55 cm across the board to the `-X` tray,
        evaluates spaced unoccupied off-board drop points across:
          1) `-X` walled capture tray (optimal for queenside captures a/b/c/d),
          2) `+X` flat apron (`x in [0.292, 0.378], |y| in [0.184, 0.272]`, >= 5 cm clear of clock housing!),
          3) `±Y` front apron (`|x| in [0.175, 0.238], |y| = 0.278` on FANUC; full width on Agilus/Yaskawa).
        Returns `(p_drop_xyz, is_walled_tray)` minimizing `dist(victim -> drop) + dist(drop -> attacker)`.
        """
        assert self._ik is not None and self.env_info is not None
        vx, vy = float(victim_xy[0]), float(victim_xy[1])
        ax, ay = float(attacker_xy[0]), float(attacker_xy[1])
        y_s = -1.0 if self.color == Color.WHITE else 1.0

        # Gather occupied off-board coordinates so we NEVER stack or bounce pieces back onto the board!
        occ_xy: List[Tuple[float, float]] = list(self._used_apron_drops[-24:])
        for ps in priv.pieces:
            if ps.is_off_board:
                occ_xy.append((float(ps.pos[0]), float(ps.pos[1])))

        # 1) Always include the proven `-X` walled tray candidate
        raw_slot = self._select_best_capture_slot((vx, vy), (ax, ay), priv)
        tray_x = float(np.clip(raw_slot[0], -0.365, -0.295))
        tray_y = float(np.clip(raw_slot[1], -0.188, -0.056) if self.color == Color.WHITE else np.clip(raw_slot[1], 0.056, 0.188))
        tray_z = float(raw_slot[2]) + grasp_offset_z + 0.030
        best_p = np.array([tray_x, tray_y, tray_z], dtype=np.float64)
        best_walled = True
        best_cost = float(np.hypot(tray_x - vx, tray_y - vy)) + float(np.hypot(ax - tray_x, ay - tray_y))

        # 2) Build flat `+X` apron & `±Y` front apron candidates (strictly clear of clock housing & board border!)
        flat_z = 0.004 + grasp_offset_z + 0.015
        apron_cands: List[Tuple[float, float]] = []
        for dx in (0.295, 0.340, 0.382):
            for dy_mag in (0.184, 0.230, 0.275):
                apron_cands.append((dx, y_s * dy_mag))
        if self.env_info.robot_type in ("agilus", "yaskawa"):
            fx_list = (-0.235, -0.175, -0.115, -0.045, 0.045, 0.115, 0.175, 0.235)
        else:
            fx_list = (-0.235, -0.182, 0.182, 0.235)
        for fx_c in fx_list:
            apron_cands.append((fx_c, y_s * 0.278))

        # Only consider flat aprons that meaningfully shorten the capture tour (`>= 5 cm` shorter than `-X` tray!)
        scored_cands: List[Tuple[float, float, float]] = []
        for cx, cy in apron_cands:
            c_dist = float(np.hypot(cx - vx, cy - vy)) + float(np.hypot(ax - cx, ay - cy))
            if c_dist + 0.050 >= best_cost:
                continue
            if any(float(np.hypot(cx - ox, cy - oy)) < 0.046 for ox, oy in occ_xy):
                continue
            scored_cands.append((c_dist, cx, cy))
        scored_cands.sort(key=lambda t: t[0])

        for c_dist, cx, cy in scored_cands[:6]:
            p_c = np.array([cx, cy, flat_z], dtype=np.float64)
            q_c = self._ik.solve_grasp_ik(p_c, seed_q=None, desired_world_yaw=0.0, tilt_rad=0.0)
            fk_c, _ = self._ik.forward_kinematics(q_c)
            if float(np.linalg.norm(fk_c - p_c)) < 0.0035:
                best_p = p_c
                best_walled = False
                best_cost = c_dist
                break

        if not best_walled:
            self._used_apron_drops.append((float(best_p[0]), float(best_p[1])))
        return best_p, best_walled

    def _append_capture_flyover_drop(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        victim: PieceStateObs,
        attacker_xy: Tuple[float, float],
        priv: PrivilegedBoardObs,
        already_excluded: List[str],
        virtual_placed_obs: List[ObstacleCylinder],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Pick captured opponent piece and release on-the-fly over the inner walled capture tray!"""
        assert self._ik is not None and self.env_info is not None
        is_suction = self.env_info.ee_type == "suction"
        if is_suction:
            # Suction works cleanest with standard tray placement
            slot_xyz = self._select_best_capture_slot((float(victim.pos[0]), float(victim.pos[1])), attacker_xy, priv)
            return self._append_pick_and_place(
                phases, cur_pos, cur_q, victim, slot_xyz, priv, already_excluded, virtual_placed_obs
            )

        overhang_vic = victim.is_upright and self._has_crown_overhang(victim)
        is_articulated_jaw = self.env_info.ee_type in ("robotiq", "finray")
        eff_grasp_dwell = max(self.grasp_dwell_steps, 3) if (overhang_vic or is_articulated_jaw) else self.grasp_dwell_steps
        g_pre = self._pre_grasp_cmd(victim, margin_m=0.0078)
        px, py = float(victim.pos[0]), float(victim.pos[1])
        grasp_offset_z = (
            float(victim.grasp_pos[2] - victim.pos[2])
            if victim.is_upright
            else max(0.015, victim.radius + 0.006)
        )
        hang_empty = 0.015 if self.env_info.ee_type in ("robotiq", "parallel_jaw") else 0.012
        extra_c = 0.014 if (abs(float(self.env_info.base_pos[1])) > 0.52 or self.env_info.robot_type == "openarm") else 0.0
        if overhang_vic:
            extra_c += 0.005

        # Choose tour-optimal off-board capture drop (`opt_tier >= 4` uses nearest clear `-X`/`+X`/`±Y` apron!)
        use_fast_cap = self.opt_tier >= 2 and self.env_info.robot_type != "openarm" and not is_suction
        drop_is_walled = True
        if self.opt_tier >= 4 and use_fast_cap and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa"):
            p_drop, drop_is_walled = self._select_nearest_offboard_capture_drop(
                (px, py), attacker_xy, priv, grasp_offset_z
            )
            drop_x, drop_y, drop_z = float(p_drop[0]), float(p_drop[1]), float(p_drop[2])
        elif use_fast_cap:
            # Ballistic inner-tray release: release at `x = -0.295..-0.365` with `s_dot_end = 0.26` so
            # momentum carries the victim cleanly inside the walled `-X` tray (zero bounces!) while saving 5–14 cm!
            raw_slot = self._select_best_capture_slot((px, py), attacker_xy, priv)
            drop_x = float(np.clip(raw_slot[0], -0.365, -0.295))
            drop_y = float(np.clip(raw_slot[1], -0.188, -0.056) if self.color == Color.WHITE else np.clip(raw_slot[1], 0.056, 0.188))
            drop_z = float(raw_slot[2]) + grasp_offset_z + 0.030
            p_drop = np.array([drop_x, drop_y, drop_z], dtype=np.float64)
        else:
            raw_slot = self._select_best_capture_slot((px, py), attacker_xy, priv)
            drop_x = float(np.clip(raw_slot[0], -0.435, -0.312))
            drop_y = float(np.clip(raw_slot[1], -0.192, -0.056) if self.color == Color.WHITE else np.clip(raw_slot[1], 0.056, 0.192))
            drop_z = float(raw_slot[2]) + grasp_offset_z + 0.026  # Safely above 20 mm tray wall (zero plunge!)
            p_drop = np.array([drop_x, drop_y, drop_z], dtype=np.float64)

        flight_yaw = 0.0 if abs(drop_x - px) >= abs(drop_y - py) else float(0.5 * np.pi)
        all_obs = self._build_obstacles(priv, exclude_names=[*already_excluded, victim.body_name]) + list(virtual_placed_obs)

        vic_xy_off = np.zeros(2, dtype=np.float64)
        is_vic_knight = False
        if victim.is_upright and victim.asymmetric_snout:
            k_yaw, k_off, k_clear = self._knight_cheek_grasp_frame(victim, all_obs)
            if k_clear:
                is_vic_knight = True
                vic_xy_off = k_off
            else:
                grasp_offset_z = 0.0085
                g_pre = float(np.clip(1.0 - (float(victim.radius) + 0.0065) / 0.023, 0.02, 0.35))
                eff_grasp_dwell = max(eff_grasp_dwell, 3)

        p_pick = np.array([px + float(vic_xy_off[0]), py + float(vic_xy_off[1]), float(victim.pos[2]) + grasp_offset_z], dtype=np.float64)
        if is_vic_knight:
            if self.env_info.robot_type == "openarm":
                _, pick_tilt, pick_az = self._select_safe_grasp_pose((px, py), float(p_pick[2]), all_obs, k_yaw)
                # Keep fingertips level on pitched far-rank OpenArm reaches: only keep cheek yaw if nearly orthogonal to tilt ray
                orth_err = abs(float(np.cos(k_yaw - pick_az)))
                if abs(pick_tilt) > 0.06 and orth_err > 0.38:
                    p_pick[0], p_pick[1], p_pick[2] = px, py, float(victim.pos[2]) + 0.0085
                    pick_yaw, pick_tilt, pick_az = self._select_safe_grasp_pose((px, py), float(p_pick[2]), all_obs, flight_yaw)
                else:
                    pick_yaw = k_yaw
            else:
                pick_yaw, pick_tilt, pick_az = k_yaw, 0.0, 0.0
        elif overhang_vic and self.env_info.robot_type != "openarm":
            pick_yaw = self._choose_clearance_yaw((px, py), all_obs, flight_yaw)
            pick_tilt, pick_az = 0.0, 0.0
        else:
            pick_yaw, pick_tilt, pick_az = self._select_safe_grasp_pose((px, py), float(p_pick[2]), all_obs, flight_yaw)
        pick_up_dir = np.array(
            [-np.cos(pick_az) * np.sin(pick_tilt), -np.sin(pick_az) * np.sin(pick_tilt), np.cos(pick_tilt)],
            dtype=np.float64,
        )
        crown_pad_vic = 0.016 if (overhang_vic or is_vic_knight) else 0.011
        h_pre_pick = (float(victim.pos[2]) + victim.height + hang_empty + crown_pad_vic + extra_c + self.pre_pick_extra_z) - float(p_pick[2])
        h_post_pick = (float(victim.pos[2]) + victim.height + 0.014 + extra_c + self.pre_pick_extra_z) - float(p_pick[2])
        p_pre_pick = p_pick + max(0.018, h_pre_pick) * pick_up_dir
        p_post_pick = p_pick + max(0.020, h_post_pick) * pick_up_dir

        start_collar: Optional[np.ndarray] = None
        prev_rel_yaw = getattr(self, "_last_release_yaw", 0.0)
        prev_rel_tilt = getattr(self, "_last_release_tilt", 0.0)
        on_board_start = (
            abs(float(cur_pos[0])) < 0.23 and abs(float(cur_pos[1])) < 0.23
            if self.opt_tier >= 4
            else (cur_pos[0] > -0.24)
        )
        clk_c = priv.my_clock_button_pos
        on_clock_start = (
            float(np.hypot(float(cur_pos[0]) - float(clk_c[0]), float(cur_pos[1]) - float(clk_c[1]))) < 0.055
            and float(cur_pos[2]) < float(clk_c[2]) + 0.024
        )
        if cur_pos[2] < 0.098 and on_board_start:
            start_collar = np.array([cur_pos[0], cur_pos[1], 0.108], dtype=np.float64)
        elif self.strict_clearance and (not on_board_start) and cur_pos[2] < 0.105:
            # Launching low from off-board (+X clock/flank): if a tall piece sits near the board edge along
            # the departure ray (e.g. h-file Queen/King), lift cleanly above its crown before crossing!
            v_dep = np.array([px - float(cur_pos[0]), py - float(cur_pos[1])], dtype=np.float64)
            v_len = float(np.linalg.norm(v_dep))
            if v_len > 0.06:
                v_u = v_dep / v_len
                req_z = 0.0
                for o in all_obs:
                    rel = np.array([o.x - float(cur_pos[0]), o.y - float(cur_pos[1])], dtype=np.float64)
                    proj = float(np.dot(rel, v_u))
                    if 0.03 < proj < min(0.24, 0.55 * v_len):
                        perp = float(np.linalg.norm(rel - proj * v_u))
                        if perp < (0.042 + o.radius) and (o.z_top + 0.024) > float(cur_pos[2]):
                            req_z = max(req_z, o.z_top + 0.026)
                if req_z > float(cur_pos[2]) + 0.008:
                    start_collar = np.array([cur_pos[0], cur_pos[1], min(0.135, req_z)], dtype=np.float64)

        is_oa_f = self.env_info.robot_type == "openarm"
        sym_180_f = (
            self.opt_tier >= 2
            and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa")
            and self.env_info.ee_type in ("finray", "robotiq", "parallel_jaw")
        )
        raw_app_sy = (
            self._extract_grasp_yaw(cur_q)
            if ((sym_180_f and start_collar is None) or on_clock_start)
            else (prev_rel_yaw if start_collar is not None else self._off_turn_parked_yaw)
        )
        clk_launch_tilt_f = (
            self.clock_punch_tilt_rad
            if (on_clock_start and self.flexible_grasp and (not is_suction) and self.env_info.robot_type not in ("scara", "openarm"))
            else (0.28 if (on_clock_start and is_oa_f and not is_suction) else 0.0)
        )
        clk_launch_az_f: Optional[float] = None
        if on_clock_start and clk_launch_tilt_f > 0.01:
            orig_f = self._ik._shoulder_pos_world[:2] if is_oa_f else self.env_info.base_pos[:2]
            clk_launch_az_f = float(np.arctan2(float(clk_c[1]) - float(orig_f[1]), float(clk_c[0]) - float(orig_f[0])))
        app_sy_f = self._choose_openarm_sweep_start_yaw(raw_app_sy, pick_yaw, cur_pos, p_pick, cur_q)
        need_king_lift_f = is_oa_f and abs(float(cur_pos[0])) > 0.23 and max(abs(float(cur_pos[1])), abs(float(p_pick[1]))) > 0.13
        eff_vic_blend = 0.008
        traj_approach = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=start_collar,
            p_end_collar=p_pre_pick,
            p_end=p_pick,
            seed_q=cur_q,
            obstacles=all_obs,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.038 if ((self.opt_tier >= 5 or self.strict_clearance) and self.env_info.ee_type in ("finray", "robotiq")) else 0.032,
            bottom_hang_offset=0.022 if need_king_lift_f else hang_empty,
            min_arch_lift=0.026 if (need_king_lift_f or on_clock_start) else 0.010,
            collar_blend_radius=eff_vic_blend,
            max_cart_vel=5.4,
            max_cart_horiz_acc=self.empty_horiz_acc_mps2,
            max_cart_vert_acc=self.empty_vert_acc_mps2,
            start_yaw=app_sy_f,
            end_yaw=pick_yaw,
            lock_yaw_until_collar=(start_collar is not None and not on_clock_start),
            lock_yaw_after_collar=True,
            try_lateral_bypasses=True,
            initial_q=cur_q if start_collar is None else None,
            start_tilt=clk_launch_tilt_f if on_clock_start else (prev_rel_tilt if start_collar is not None else 0.0),
            end_tilt=pick_tilt,
            start_tilt_az=clk_launch_az_f,
            end_tilt_az=None,
            symmetric_yaw_180=sym_180_f,
            strict_acc_bounds=(self.opt_tier >= 4),
        )
        if sym_180_f:
            pick_yaw = self._extract_grasp_yaw(traj_approach.q[-1])
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_pre,
                traj=traj_approach,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt,
                target_tilt_az=None,
                pos_tol_xy=0.0036,
                pos_tol_z=0.0045,
                require_low_vel=True,
                max_settle_steps=3,
                wrist_refine_piece=victim if (not is_suction and victim.is_upright) else None,
            )
        )
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt,
                target_tilt_az=None,
                dwell_steps=eff_grasp_dwell,
            )
        )

        # Fly-over arch straight to `p_drop` with NO plunge collar (`p_end_collar=None`) and gentle non-zero end speed!
        is_complex_vic = overhang_vic or victim.asymmetric_snout or (float(victim.height) >= 0.043)
        fly_end_yaw = 0.0 if is_oa_f else pick_yaw
        fly_start_yaw = self._choose_openarm_sweep_start_yaw(
            pick_yaw, fly_end_yaw, p_post_pick, p_drop, traj_approach.q[-1]
        )
        traj_fly_drop = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_pick,
            p_start_collar=p_post_pick,
            p_end_collar=None,
            p_end=p_drop,
            seed_q=traj_approach.q[-1],
            obstacles=all_obs,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.034,
            bottom_hang_offset=grasp_offset_z + (0.004 if is_complex_vic else 0.0),
            min_arch_lift=self.clear_lane_lift_m + (0.008 if is_complex_vic else 0.0),
            collar_blend_radius=0.022,
            max_cart_vel=3.5 if (use_fast_cap and not is_complex_vic) else (3.1 if is_complex_vic else 3.6),
            max_cart_horiz_acc=self.carry_horiz_acc_mps2 * (0.86 if is_complex_vic else 0.96),
            max_cart_vert_acc=self.carry_vert_acc_mps2 * (0.90 if is_complex_vic else 1.0),
            start_yaw=fly_start_yaw,
            end_yaw=fly_end_yaw,
            lock_yaw_until_collar=True,
            lock_yaw_after_collar=False,
            try_lateral_bypasses=False,
            start_tilt=pick_tilt,
            end_tilt=0.0,
            start_tilt_az=None,
            end_tilt_az=None,
            s_dot_end=(0.26 if drop_is_walled else 0.14) if use_fast_cap else 0.12,
            strict_acc_bounds=(self.opt_tier >= 4),
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=1.0,
                traj=traj_fly_drop,
                target_pos=p_drop,
                target_yaw=fly_end_yaw,
                target_tilt=0.0,
                pos_tol_xy=0.024 if drop_is_walled else 0.014,
                pos_tol_z=0.022 if drop_is_walled else 0.014,
                require_low_vel=False,
                max_settle_steps=2 if self.env_info.robot_type == "openarm" else 0,
                verify_grasp=(self.opt_tier >= 2 and (not is_suction)),
                end_gripper_override=0.0 if use_fast_cap else None,
                end_gripper_ticks=(2 if drop_is_walled else 1) if use_fast_cap else 0,
            )
        )
        # Always keep a crisp 1-tick full-open release pop over the walled tray (2 ticks on OpenArm) so
        # compliant FinRay fingers NEVER drag a captured piece back onto the board during reversal!
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=0.0 if use_fast_cap else (0.04 if self.env_info.robot_type == "openarm" else 0.12),
                target_pos=p_drop,
                target_yaw=0.0,
                target_tilt=0.0,
                dwell_steps=2 if self.env_info.robot_type == "openarm" else 1,
            )
        )

        already_excluded.append(victim.body_name)
        self._last_release_yaw = 0.0
        self._last_release_tilt = 0.0
        self._last_release_tilt_az: Optional[float] = None
        self._last_release_top_z = float(p_drop[2])
        return p_drop, traj_fly_drop.q[-1].copy()

    def _orient_dual_grip_pocket_away(
        self,
        xy: Tuple[float, float],
        z_ee: float,
        base_yaw: float,
        obstacles: Sequence[ObstacleCylinder],
    ) -> float:
        """For `ee_type == 'dual_grip'`, choose between `{base_yaw, base_yaw + pi}` so the `-42 mm`
        tucked rear palm pocket points into empty space instead of descending onto a tall neighbor (e.g. King/Queen)!
        """
        if self.env_info is None or self.env_info.ee_type != "dual_grip":
            return base_yaw
        best_y = base_yaw
        best_pen = float("inf")
        # Try {base_yaw, base_yaw+pi} first; if BOTH are blocked (e.g. f1 between tall e1 King and g1 Knight),
        # also allow orthogonal ±pi/2 so the -42 mm rear palm pocket points cleanly into empty space / off-board!
        cands = (
            (base_yaw, 0.0),
            (float(np.arctan2(np.sin(base_yaw + np.pi), np.cos(base_yaw + np.pi))), 0.0),
            (float(np.arctan2(np.sin(base_yaw + 0.5 * np.pi), np.cos(base_yaw + 0.5 * np.pi))), 1.5),
            (float(np.arctan2(np.sin(base_yaw - 0.5 * np.pi), np.cos(base_yaw - 0.5 * np.pi))), 1.5),
        )
        for cand_y, ortho_bias in cands:
            poff, f_dir, _ = self._pocket_axes_at_yaw(xy, cand_y)
            px_p = xy[0] + float(poff[0])
            py_p = xy[1] + float(poff[1])
            # `poff[2]` is POSITIVE (+28 mm in world +Z above TCP); pocket pad extends 12 mm below pocket_site.
            pz_bot = z_ee + float(poff[2]) - 0.014
            pen = ortho_bias + 0.05 * abs(float(np.arctan2(np.sin(cand_y - base_yaw), np.cos(cand_y - base_yaw))))
            for o in obstacles:
                d = float(np.hypot(o.x - px_p, o.y - py_p))
                if d < (0.026 + o.radius) and o.z_top > pz_bot:
                    pen += 12.0 + (0.034 + o.radius - d) * 100.0
                # Also penalize front fingers if rotating ±pi/2 would press a jaw into a neighbor along f_dir
                if ortho_bias > 0.0:
                    rel = np.array([o.x - xy[0], o.y - xy[1]], dtype=np.float64)
                    p_dir = np.array([-f_dir[1], f_dir[0]], dtype=np.float64)
                    if abs(float(np.dot(rel, f_dir))) < (0.025 + o.radius) and abs(float(np.dot(rel, p_dir))) < (0.014 + o.radius):
                        pen += 8.0
            if pen < best_pen:
                best_pen = pen
                best_y = cand_y
        return best_y

    def _pocket_axes_at_yaw(self, xy: Tuple[float, float], yaw: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(pocket_offset_world_3d, finger_open_dir_xy, x_hand_dir_xy)` at `yaw` via exact FK."""
        assert self._ik is not None
        import mujoco
        from chessbench.scene.end_effectors import DualGripHumanEE

        q_ref = self._ik.solve_topdown_ik(
            np.array([xy[0], xy[1], 0.080], dtype=np.float64),
            desired_world_yaw=yaw,
        )
        _, quat_w = self._ik.forward_kinematics(q_ref)
        rm = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rm, quat_w)
        rmat = rm.reshape(3, 3)
        pocket_local = np.array([DualGripHumanEE.POCKET_OFFSET_X, 0.0, DualGripHumanEE.POCKET_OFFSET_Z], dtype=np.float64)
        pocket_off_w = rmat @ pocket_local
        return pocket_off_w, rmat[:2, 1].copy(), rmat[:2, 0].copy()

    def _try_append_dual_grip_capture(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        victim: PieceStateObs,
        attacker: PieceStateObs,
        dest_xyz_base: np.ndarray,
        priv: PrivilegedBoardObs,
        already_excluded: List[str],
        virtual_placed_obs: List[ObstacleCylinder],
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Human-like single-hand two-piece capture (`ee_type == 'dual_grip'`):

        1. Pluck `victim` into the recessed rear palm pocket (`aux_gripper = 1.0`).
        2. Hop directly to `attacker` (skipping the -X capture tray trip!) and pinch `attacker` with
           front thumb-index fingers (`gripper = 1.0`) while `victim` stays clutched in the palm!
        3. Carry both pieces together to `dest_xyz_base`, releasing only `attacker` (`gripper = g_rel`).
        4. Pop `aux_gripper = 0.0` over the +X off-board apron right on the straight line to punch the clock!
        Returns `(end_pos, end_q)` if collision-free pocket clearance exists, else `None` (fallback to 2-trip).
        """
        assert self._ik is not None and self.env_info is not None
        if not victim.is_upright or not attacker.is_upright:
            return None
        # Rear pocket uses cardinal pinch jaws without snout-cheek rotation; reserve single-hand
        # 2-piece capture for compact symmetric victims (pawns/rooks/bishops) and non-tilted wrists.
        if self.env_info.robot_type == "openarm":
            return None
        if getattr(victim, "asymmetric_snout", False) or victim.piece_type in (PieceType.KNIGHT, PieceType.QUEEN, PieceType.KING):
            return None

        vx, vy = float(victim.pos[0]), float(victim.pos[1])
        ax, ay = float(attacker.pos[0]), float(attacker.pos[1])
        tx, ty, tz = float(dest_xyz_base[0]), float(dest_xyz_base[1]), float(dest_xyz_base[2])

        obs_no_va = self._build_obstacles(
            priv, exclude_names=[*already_excluded, victim.body_name, attacker.body_name]
        ) + list(virtual_placed_obs)
        obs_for_vic = obs_no_va + [
            ObstacleCylinder(x=ax, y=ay, radius=float(attacker.radius), z_top=float(attacker.pos[2] + attacker.height))
        ]

        # Grasp victim securely near its upper waist (never too high on narrow Staunton finials)
        v_default_off = float(victim.grasp_pos[2] - victim.pos[2])
        v_grasp_off = min(float(victim.height) - 0.012, v_default_off + 0.002)
        p_vic_pocket = np.array([vx, vy, float(victim.pos[2]) + v_grasp_off], dtype=np.float64)

        a_grasp_off = float(attacker.grasp_pos[2] - attacker.pos[2])
        p_att_pick = np.array([ax, ay, float(attacker.pos[2]) + a_grasp_off], dtype=np.float64)
        p_att_place = np.array([tx, ty, tz + a_grasp_off + 0.0010], dtype=np.float64)

        cardinal_yaws = (0.0, float(0.5 * np.pi), float(np.pi), float(-0.5 * np.pi))

        # 1. Select best yaw at Victim (pocket at `victim`, closed front pinch at `victim - pocket_off`)
        best_vic_yaw: Optional[float] = None
        best_vic_pen = 1e9
        best_vic_poff = np.zeros(3)
        for y_c in cardinal_yaws:
            poff, f_dir, _ = self._pocket_axes_at_yaw((vx, vy), y_c)
            p_front_xy = np.array([vx - poff[0], vy - poff[1]], dtype=np.float64)
            p_dir = np.array([-f_dir[1], f_dir[0]], dtype=np.float64)
            pen = 0.0
            blocked = False
            for o in obs_for_vic:
                rel_v = np.array([o.x - vx, o.y - vy], dtype=np.float64)
                if abs(float(np.dot(rel_v, f_dir))) < 0.058 and abs(float(np.dot(rel_v, p_dir))) < 0.022:
                    pen += 0.060 - abs(float(np.dot(rel_v, f_dir)))
                # Closed front pinch hangs down to `p_ee_z - 0.011`; verify it clears any piece at `p_front_xy`!
                d_front = float(np.hypot(o.x - p_front_xy[0], o.y - p_front_xy[1]))
                if d_front < (0.015 + o.radius) and o.z_top > (float(p_vic_pocket[2] - poff[2]) - 0.014):
                    blocked = True
                    break
            if not blocked and pen < best_vic_pen:
                best_vic_pen = pen
                best_vic_yaw = y_c
                best_vic_poff = poff

        if best_vic_yaw is None:
            return None

        # 2. Select best yaw at Attacker (front pinch at `attacker`, held victim at `attacker + pocket_off`)
        best_att_yaw: Optional[float] = None
        best_att_pen = 1e9
        best_att_poff = np.zeros(3)
        from chessbench.scene.end_effectors import DualGripHumanEE

        vic_bottom_at_att = float(p_att_pick[2]) - float(DualGripHumanEE.POCKET_OFFSET_Z) - v_grasp_off
        for y_c in cardinal_yaws:
            poff, f_dir, _ = self._pocket_axes_at_yaw((ax, ay), y_c)
            v_held_xy = np.array([ax + poff[0], ay + poff[1]], dtype=np.float64)
            p_dir = np.array([-f_dir[1], f_dir[0]], dtype=np.float64)
            pen = 0.15 * abs(float(np.arctan2(np.sin(y_c - best_vic_yaw), np.cos(y_c - best_vic_yaw))))
            blocked = False
            for o in obs_no_va:
                rel_a = np.array([o.x - ax, o.y - ay], dtype=np.float64)
                if abs(float(np.dot(rel_a, f_dir))) < 0.058 and abs(float(np.dot(rel_a, p_dir))) < 0.022:
                    pen += 0.060 - abs(float(np.dot(rel_a, f_dir)))
                # Held victim cylinder (`radius = victim.radius + 10mm` pocket) hangs down to `vic_bottom_at_att`!
                vic_max_r = max(float(victim.radius), float(victim.crown_radius))
                d_held = float(np.hypot(o.x - v_held_xy[0], o.y - v_held_xy[1]))
                if d_held < (vic_max_r + o.radius + 0.020) and o.z_top > (vic_bottom_at_att - 0.010):
                    blocked = True
                    break
            if not blocked and pen < best_att_pen:
                best_att_pen = pen
                best_att_yaw = y_c
                best_att_poff = poff

        if best_att_yaw is None:
            return None

        # 3. Select best yaw at Destination `(tx, ty)` while victim is still held in pocket
        best_plc_yaw: Optional[float] = None
        best_plc_pen = 1e9
        vic_bottom_at_plc = float(p_att_place[2]) - float(DualGripHumanEE.POCKET_OFFSET_Z) - v_grasp_off
        for y_c in cardinal_yaws:
            poff, f_dir, _ = self._pocket_axes_at_yaw((tx, ty), y_c)
            v_held_xy = np.array([tx + poff[0], ty + poff[1]], dtype=np.float64)
            p_dir = np.array([-f_dir[1], f_dir[0]], dtype=np.float64)
            pen = 0.20 * abs(float(np.arctan2(np.sin(y_c - best_att_yaw), np.cos(y_c - best_att_yaw))))
            blocked = False
            for o in obs_no_va:
                rel_t = np.array([o.x - tx, o.y - ty], dtype=np.float64)
                if abs(float(np.dot(rel_t, f_dir))) < 0.058 and abs(float(np.dot(rel_t, p_dir))) < 0.022:
                    pen += 0.060 - abs(float(np.dot(rel_t, f_dir)))
                vic_max_r = max(float(victim.radius), float(victim.crown_radius))
                d_held = float(np.hypot(o.x - v_held_xy[0], o.y - v_held_xy[1]))
                if d_held < (vic_max_r + o.radius + 0.020) and o.z_top > (vic_bottom_at_plc - 0.010):
                    blocked = True
                    break
            if not blocked and pen < best_plc_pen:
                best_plc_pen = pen
                best_plc_yaw = y_c

        if best_plc_yaw is None:
            return None

        # Unwrap yaws sequentially so J6 takes shortest smooth rotation
        att_yaw_u = best_vic_yaw + float(np.arctan2(np.sin(best_att_yaw - best_vic_yaw), np.cos(best_att_yaw - best_vic_yaw)))
        plc_yaw_u = att_yaw_u + float(np.arctan2(np.sin(best_plc_yaw - att_yaw_u), np.cos(best_plc_yaw - att_yaw_u)))

        g_pre_vic = self._pre_grasp_cmd(victim, margin_m=0.0065)
        g_pre_att = self._pre_grasp_cmd(attacker, margin_m=0.0065)
        g_rel_att = self._pre_grasp_cmd(attacker, margin_m=0.0085)

        p_ee_vic = p_vic_pocket - best_vic_poff
        p_pre_vic = p_ee_vic + np.array([0.0, 0.0, 0.028], dtype=np.float64)
        p_post_vic = p_ee_vic + np.array([0.0, 0.0, 0.036], dtype=np.float64)

        # Phase A: Approach Victim with front pinch tucked closed (1.0) & rear pocket pre-opened (`g_pre_vic`)
        traj_to_vic = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=None,
            p_end_collar=p_pre_vic,
            p_end=p_ee_vic,
            seed_q=cur_q,
            obstacles=obs_for_vic,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.038,
            bottom_hang_offset=0.012,
            min_arch_lift=0.014,
            max_cart_vel=4.2,
            max_cart_horiz_acc=self.empty_horiz_acc_mps2,
            max_cart_vert_acc=self.empty_vert_acc_mps2,
            start_yaw=self._off_turn_parked_yaw,
            end_yaw=best_vic_yaw,
            lock_yaw_after_collar=True,
            initial_q=cur_q,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=1.0,
                aux_gripper=g_pre_vic,
                traj=traj_to_vic,
                target_pos=p_ee_vic,
                target_yaw=best_vic_yaw,
                pos_tol_xy=0.0036,
                pos_tol_z=0.0042,
                require_low_vel=True,
                max_settle_steps=4,
            )
        )
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                aux_gripper=1.0,
                target_pos=p_ee_vic,
                target_yaw=best_vic_yaw,
                dwell_steps=self.grasp_dwell_steps,
            )
        )

        # Phase B: Direct short hop `Victim -> Attacker` while retaining Victim in rear pocket (`aux_gripper = 1.0`)!
        p_pre_att = p_att_pick + np.array([0.0, 0.0, 0.038], dtype=np.float64)
        p_post_att = p_att_pick + np.array([0.0, 0.0, 0.040], dtype=np.float64)
        traj_vic_to_att = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_ee_vic,
            p_start_collar=p_post_vic,
            p_end_collar=p_pre_att,
            p_end=p_att_pick,
            seed_q=traj_to_vic.q[-1],
            obstacles=obs_no_va,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.046,
            bottom_hang_offset=max(0.015, v_grasp_off - 0.002),
            min_arch_lift=0.019,
            max_cart_vel=3.1,
            max_cart_horiz_acc=self.carry_horiz_acc_mps2,
            max_cart_vert_acc=self.carry_vert_acc_mps2,
            start_yaw=best_vic_yaw,
            end_yaw=att_yaw_u,
            lock_yaw_until_collar=True,
            lock_yaw_after_collar=True,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_pre_att,
                aux_gripper=1.0,
                traj=traj_vic_to_att,
                target_pos=p_att_pick,
                target_yaw=att_yaw_u,
                pos_tol_xy=0.0035,
                pos_tol_z=0.0042,
                require_low_vel=True,
                max_settle_steps=4,
            )
        )
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                aux_gripper=1.0,
                target_pos=p_att_pick,
                target_yaw=att_yaw_u,
                dwell_steps=self.grasp_dwell_steps,
            )
        )

        # Phase C: Carry BOTH pieces in one hand to `to_sq` and release ONLY Attacker!
        p_pre_plc = p_att_place + np.array([0.0, 0.0, 0.038], dtype=np.float64)
        traj_both_to_dest = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_att_pick,
            p_start_collar=p_post_att,
            p_end_collar=p_pre_plc,
            p_end=p_att_place,
            seed_q=traj_vic_to_att.q[-1],
            obstacles=obs_no_va,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.046,
            bottom_hang_offset=max(a_grasp_off, v_grasp_off - 0.002),
            min_arch_lift=0.019,
            max_cart_vel=3.0,
            max_cart_horiz_acc=self.carry_horiz_acc_mps2,
            max_cart_vert_acc=self.carry_vert_acc_mps2,
            start_yaw=att_yaw_u,
            end_yaw=plc_yaw_u,
            lock_yaw_until_collar=True,
            lock_yaw_after_collar=True,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=1.0,
                aux_gripper=1.0,
                traj=traj_both_to_dest,
                target_pos=p_att_place,
                target_yaw=plc_yaw_u,
                pos_tol_xy=0.0033,
                pos_tol_z=0.0038,
                require_low_vel=True,
                max_settle_steps=4,
            )
        )
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=g_rel_att,
                aux_gripper=1.0,
                target_pos=p_att_place,
                target_yaw=plc_yaw_u,
                dwell_steps=self.release_dwell_steps,
            )
        )

        # Phase D: Glide toward +X clock apron, pop `aux_gripper = 0.0` to drop Victim off-board right beside clock!
        n_off = sum(1 for ps in priv.pieces if ps.is_off_board and ps.color != self.color)
        apron_x = 0.272 + 0.036 * (n_off % 3)
        y_sgn = -1.0 if self.color == Color.WHITE else 1.0
        apron_y = y_sgn * (0.180 + 0.034 * ((n_off // 3) % 3))
        poff_zero, _, _ = self._pocket_axes_at_yaw((apron_x, apron_y), 0.0)
        p_apron_pocket = np.array([apron_x, apron_y, 0.046], dtype=np.float64)
        p_ee_apron = p_apron_pocket - poff_zero
        p_unstraddle = np.array([tx, ty, tz + float(attacker.height) + 0.026], dtype=np.float64)

        obs_with_placed = obs_no_va + [
            ObstacleCylinder(x=tx, y=ty, radius=float(attacker.radius), z_top=tz + float(attacker.height))
        ]
        traj_to_apron = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_att_place,
            p_start_collar=p_unstraddle,
            p_end_collar=None,
            p_end=p_ee_apron,
            seed_q=traj_both_to_dest.q[-1],
            obstacles=[o for o in obs_with_placed if float(np.hypot(o.x - tx, o.y - ty)) > 0.015],
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.038,
            bottom_hang_offset=max(0.012, v_grasp_off - 0.004),
            min_arch_lift=0.016,
            max_cart_vel=3.6,
            max_cart_horiz_acc=self.carry_horiz_acc_mps2,
            max_cart_vert_acc=self.carry_vert_acc_mps2,
            start_yaw=plc_yaw_u,
            end_yaw=0.0,
            lock_yaw_until_collar=True,
            s_dot_end=0.16,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_rel_att,
                aux_gripper=1.0,
                traj=traj_to_apron,
                target_pos=p_ee_apron,
                pos_tol_xy=0.022,
                pos_tol_z=0.020,
                require_low_vel=False,
                max_settle_steps=0,
            )
        )
        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                aux_gripper=0.0,
                target_pos=p_ee_apron,
                target_yaw=0.0,
                dwell_steps=2,
            )
        )

        already_excluded.extend([victim.body_name, attacker.body_name])
        virtual_placed_obs.append(
            ObstacleCylinder(x=tx, y=ty, radius=float(attacker.radius), z_top=tz + float(attacker.height))
        )
        self._last_release_yaw = 0.0
        self._last_release_tilt = 0.0
        self._last_release_tilt_az = None
        self._last_release_top_z = float(p_ee_apron[2]) + 0.015
        self._last_release_g = 1.0
        return p_ee_apron, traj_to_apron.q[-1].copy()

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
        next_target_xy: Optional[Tuple[float, float]] = None,
        skip_start_collar: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """High-speed pick-and-place with piece-radius pre-shaped gripper & trimmed coaxial collars."""
        assert self._ik is not None and self.env_info is not None
        if not piece.is_upright and self.env_info.ee_type != "suction" and self.env_info.robot_type != "scara":
            if self._can_use_rl_contact_recover(piece, dest_xyz_base, priv):
                return self._append_rl_contact_recovery(phases, cur_pos, cur_q, piece, dest_xyz_base, priv)
            return self._append_fallen_piece_recovery(
                phases, cur_pos, cur_q, piece, dest_xyz_base, priv, already_excluded, virtual_placed_obs
            )
        is_suction = self.env_info.ee_type == "suction"
        in_rec = bool(getattr(self, "_in_recovery_mode", False))
        overhang_piece = (not is_suction) and piece.is_upright and self._has_crown_overhang(piece)
        complex_piece = overhang_piece or ((not is_suction) and piece.is_upright and piece.asymmetric_snout)
        g_pre = (
            0.0
            if (in_rec and not is_suction)
            else self._pre_grasp_cmd(piece, margin_m=0.0078)
        )
        g_rel = self._pre_grasp_cmd(piece, margin_m=0.0135 if (complex_piece or in_rec) else 0.0088)
        if complex_piece and not is_suction:
            # Ensure wide, fast jaw opening past real 3D overhanging crowns & Knight snouts on liftoff
            g_rel = min(g_rel, 0.04)
        is_articulated_jaw = self.env_info is not None and self.env_info.ee_type in ("robotiq", "finray")
        base_grasp_dwell = (
            4
            if (self.opt_tier >= 3 and overhang_piece and is_articulated_jaw)
            else (max(self.grasp_dwell_steps, 3) if (complex_piece or is_articulated_jaw) else self.grasp_dwell_steps)
        )
        eff_grasp_dwell = base_grasp_dwell + (2 if in_rec else 0)
        # Crown-Hook Prevention: FinRay/Robotiq fingers need 4 ticks (80 ms) to physically widen past
        # flared crowns before vertical liftoff (while tactile pad sensors confirm contact break!).
        base_rel_dwell = 4 if (self.opt_tier >= 3 and overhang_piece and is_articulated_jaw) else self.release_dwell_steps
        eff_release_dwell = base_rel_dwell + (1 if in_rec else 0)

        px, py = float(piece.pos[0]), float(piece.pos[1])
        if is_suction:
            grasp_offset_z = piece.height + 0.0045
            hang_empty = 0.004
        else:
            grasp_offset_z = (
                float(piece.grasp_pos[2] - piece.pos[2])
                if piece.is_upright
                else max(0.015, piece.radius + 0.006)
            )
            hang_empty = 0.015 if self.env_info.ee_type in ("robotiq", "parallel_jaw") else (0.014 if self.env_info.ee_type == "finray" else 0.012)

        # Only add extra Z collar padding on giant 850mm+ arms or far 7th/8th-rank pitched OpenArm reaches (`dist > 0.39m`)!
        is_oa = self.env_info.robot_type == "openarm"
        oa_far = is_oa and (
            float(np.hypot(px - float(self._ik._shoulder_pos_world[0]), py - float(self._ik._shoulder_pos_world[1]))) > 0.39
            or float(np.hypot(dest_xyz_base[0] - float(self._ik._shoulder_pos_world[0]), dest_xyz_base[1] - float(self._ik._shoulder_pos_world[1]))) > 0.39
        )
        extra_c = 0.014 if abs(float(self.env_info.base_pos[1])) > 0.52 else (0.010 if oa_far else 0.0)
        if overhang_piece:
            extra_c += 0.004

        tx, ty, tz = float(dest_xyz_base[0]), float(dest_xyz_base[1]), float(dest_xyz_base[2])
        flight_yaw = 0.0 if abs(tx - px) >= abs(ty - py) else float(0.5 * np.pi)
        # If we know our next destination after placing this piece (e.g. castling rook or chess clock),
        # prefer placing with jaws perpendicular to the exit ray (`exit_az + pi/2`, snapped to {0, pi/2})
        # so the open fingers glide straight sideways off the piece WITHOUT lifting over its crown!
        exit_pref_yaw = flight_yaw
        if next_target_xy is not None and (not is_suction) and (not is_oa):
            ex_dx = float(next_target_xy[0]) - tx
            ex_dy = float(next_target_xy[1]) - ty
            if abs(ex_dx) + abs(ex_dy) > 0.02:
                exit_pref_yaw = float(0.5 * np.pi) if abs(ex_dx) >= abs(ex_dy) else 0.0
        all_obs = self._build_obstacles(priv, exclude_names=[*already_excluded, piece.body_name]) + list(virtual_placed_obs)

        # Real-world 6-DOF asymmetric Staunton Knight grasping: align fingers across flat horse cheeks (`±Y_piece`)
        # and shift TCP `-1.8 mm` away from the overhanging `+X_piece` snout (falling back to low pedestal collar if blocked)!
        pick_xy_off = np.zeros(2, dtype=np.float64)
        place_xy_off = np.zeros(2, dtype=np.float64)
        is_knight_cheek = False
        if (not is_suction) and piece.is_upright and piece.asymmetric_snout:
            k_yaw, k_off, k_clear = self._knight_cheek_grasp_frame(piece, all_obs)
            if k_clear:
                is_knight_cheek = True
                pick_xy_off = k_off
            else:
                # Crowded cheek fallback: grasp low on the circular pedestal base (`z = +7.5 mm`) below the snout!
                grasp_offset_z = 0.0085
                g_pre = float(np.clip(1.0 - (float(piece.radius) + 0.0065) / 0.023, 0.02, 0.35))
                g_rel = float(np.clip(1.0 - (max(float(piece.radius), float(piece.crown_radius)) + 0.0080) / 0.023, 0.0, 0.30))
                eff_grasp_dwell = max(eff_grasp_dwell, 3)

        p_pick = np.array([px + float(pick_xy_off[0]), py + float(pick_xy_off[1]), float(piece.pos[2]) + grasp_offset_z], dtype=np.float64)
        if is_suction and self.env_info.piece_style == "staunton" and piece.piece_type.value == "R":
            # Staunton Rook has a hollow crenellated center turret -> land suction cup on battlement rim (+10 mm)
            p_pick[0] += 0.0095

        # Prefer keeping wrist aligned with current J6 orientation at `p_pick` (snapped to {0, pi/2})
        # so the gripper doesn't spin unnecessarily between moves — only using `exit_pref_yaw` when it
        # unlocks a direct side-exit toward the clock or next piece!
        coming_from_cap_tray = float(cur_pos[0]) < -0.22
        q_pick_ref0 = self._ik.solve_grasp_ik(p_pick, seed_q=cur_q, desired_world_yaw=0.0, tilt_rad=0.0) if (not is_suction and not is_oa) else None
        if q_pick_ref0 is not None:
            q_zero_pk = q_pick_ref0.copy()
            q_zero_pk[-1] = float(cur_q[-1])
            nat_yaw = self._extract_grasp_yaw(q_zero_pk)
            d0 = abs(float(np.arctan2(np.sin(0.0 - nat_yaw), np.cos(0.0 - nat_yaw))))
            d0 = min(d0, abs(float(np.pi) - d0))
            d90 = abs(float(np.arctan2(np.sin(0.5 * np.pi - nat_yaw), np.cos(0.5 * np.pi - nat_yaw))))
            d90 = min(d90, abs(float(np.pi) - d90))
            natural_axis_yaw = 0.0 if d0 <= d90 else float(0.5 * np.pi)
        else:
            natural_axis_yaw = flight_yaw
        pick_pref_yaw = natural_axis_yaw if (not is_oa and not is_suction) else (flight_yaw if coming_from_cap_tray else exit_pref_yaw)
        if is_knight_cheek:
            if self.env_info.robot_type == "openarm":
                _, pick_tilt, pick_az = self._select_safe_grasp_pose((px, py), float(p_pick[2]), all_obs, k_yaw)
                orth_err = abs(float(np.cos(k_yaw - pick_az)))
                if abs(pick_tilt) > 0.06 and orth_err > 0.38:
                    is_knight_cheek = False
                    pick_xy_off[:] = 0.0
                    grasp_offset_z = 0.0085
                    p_pick[:] = [px, py, float(piece.pos[2]) + grasp_offset_z]
                    g_pre = float(np.clip(1.0 - (float(piece.radius) + 0.0065) / 0.023, 0.02, 0.35))
                    g_rel = float(np.clip(1.0 - (max(float(piece.radius), float(piece.crown_radius)) + 0.0080) / 0.023, 0.0, 0.30))
                    pick_yaw, pick_tilt, pick_az = self._select_safe_grasp_pose((px, py), float(p_pick[2]), all_obs, flight_yaw)
                else:
                    pick_yaw = k_yaw
            else:
                # 717mm+ arms reach the entire board at 0-deg vertical top-down, keeping diagonal cheek fingertips 100% level!
                pick_yaw, pick_tilt, pick_az = k_yaw, 0.0, 0.0
        elif overhang_piece and self.env_info.robot_type != "openarm":
            # Pure vertical descent avoids clipping wide overhanging Royal/Rook crowns on upper finger shanks!
            pick_yaw = self._choose_clearance_yaw((px, py), all_obs, pick_pref_yaw)
            pick_tilt, pick_az = 0.0, 0.0
        else:
            pick_yaw, pick_tilt, pick_az = self._select_safe_grasp_pose((px, py), float(p_pick[2]), all_obs, pick_pref_yaw)
        pick_yaw = self._orient_dual_grip_pocket_away((px, py), float(p_pick[2]), pick_yaw, all_obs)
        pick_tilt_az: Optional[float] = None
        if bool(getattr(self, "_recovery_yaw_flip", False)) and abs(pick_tilt) < 0.05 and not is_knight_cheek:
            pick_yaw = float(np.arctan2(np.sin(pick_yaw + 0.5 * np.pi), np.cos(pick_yaw + 0.5 * np.pi)))
        # Inner-dead-zone / outer-rim reach guard (e.g. piece dropped 10 cm from robot pedestal!)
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

        pick_up_dir = np.array(
            [-np.cos(pick_az) * np.sin(pick_tilt), -np.sin(pick_az) * np.sin(pick_tilt), np.cos(pick_tilt)],
            dtype=np.float64,
        )
        if is_knight_cheek:
            # Keep `place_yaw = pick_yaw` (`dyaw = 0`, zero mid-air snout swing!) whenever the cheek corridor
            # at `(tx, ty)` is clear of adjacent obstacles!
            cheek_xy_p = np.array([np.cos(pick_yaw), np.sin(pick_yaw)], dtype=np.float64)
            snout_xy_p = np.array([-cheek_xy_p[1], cheek_xy_p[0]], dtype=np.float64)
            dest_cheek_ok = True
            for o in all_obs:
                rel_d = np.array([o.x - tx, o.y - ty], dtype=np.float64)
                if abs(float(np.dot(rel_d, cheek_xy_p))) < (0.021 + o.radius) and abs(float(np.dot(rel_d, snout_xy_p))) < (0.010 + o.radius):
                    dest_cheek_ok = False
                    break
            pref_place_yaw = pick_yaw
        else:
            dest_cheek_ok = False
            pref_place_yaw = exit_pref_yaw

        if self.env_info.robot_type == "openarm":
            place_yaw, place_tilt, place_az = self._select_safe_grasp_pose((tx, ty), tz + grasp_offset_z + 0.001, all_obs, pref_place_yaw)
            if is_knight_cheek and dest_cheek_ok:
                place_yaw = pick_yaw
            place_up_dir = np.array(
                [-np.cos(place_az) * np.sin(place_tilt), -np.sin(place_az) * np.sin(place_tilt), np.cos(place_tilt)],
                dtype=np.float64,
            )
        else:
            # Always place pieces vertically (`place_tilt = 0.0`) on long-reach arms so flat piece bases land flush!
            # Prefer keeping `pick_yaw` through carry (zero mid-air wrist spin!) unless destination neighbors block it.
            place_yaw = pick_yaw if (is_knight_cheek and dest_cheek_ok) else self._choose_clearance_yaw((tx, ty), all_obs, pick_yaw)
            place_tilt = 0.0
            place_az = 0.0
            place_up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        place_yaw = self._orient_dual_grip_pocket_away((tx, ty), tz + grasp_offset_z + 0.001, place_yaw, all_obs)

        if is_knight_cheek:
            # Rotate the `-1.8 mm` neck offset by `Δyaw = place_yaw - pick_yaw` so the pedestal base lands dead-center on `(tx, ty)`!
            dyaw = place_yaw - pick_yaw
            cd, sd = float(np.cos(dyaw)), float(np.sin(dyaw))
            place_xy_off = np.array(
                [cd * float(pick_xy_off[0]) - sd * float(pick_xy_off[1]), sd * float(pick_xy_off[0]) + cd * float(pick_xy_off[1])],
                dtype=np.float64,
            )
        p_place = np.array([tx + float(place_xy_off[0]), ty + float(place_xy_off[1]), tz + grasp_offset_z + 0.0010], dtype=np.float64)

        # Direct low-altitude open-lane collar sizing: keep full 26 mm swept clearance (FinRay jaw half-width +
        # piece radius) so diagonal pawn captures like d4xc5 next to c4 ALWAYS lift cleanly over adjacent pieces!
        carry_swept_r = max(0.026, max(float(piece.radius), float(piece.crown_radius)) + 0.013)
        start_obs_z, end_obs_z, carry_lane_clear = self._corridor_clearance_profile(
            (px, py), (tx, ty), all_obs, swept_r=carry_swept_r
        )
        _, _, app_lane_clear = self._corridor_clearance_profile(
            (float(cur_pos[0]), float(cur_pos[1])), (px, py), all_obs, swept_r=0.029
        )
        crown_pad_app = 0.016 if (in_rec or overhang_piece or is_knight_cheek) else 0.012
        h_pre_pick = (float(piece.pos[2]) + piece.height + hang_empty + crown_pad_app + extra_c + self.pre_pick_extra_z) - float(p_pick[2])
        is_complex_carry = overhang_piece or piece.asymmetric_snout or (float(piece.height) >= 0.043)
        if in_rec or start_obs_z > 0.0:
            req_z_start = max(start_obs_z + grasp_offset_z + 0.014, float(piece.pos[2]) + piece.height + 0.014 + extra_c) if in_rec else (start_obs_z + grasp_offset_z + 0.014)
            h_post_pick = max(0.020, req_z_start - float(p_pick[2]) + self.pre_pick_extra_z)
        else:
            # Open departure lane (e.g. d2->d4, e2->e4, open file/diagonal): skim low instead of lifting full height!
            h_post_pick = (0.020 if is_complex_carry else 0.015) + extra_c + self.pre_pick_extra_z
        if in_rec or end_obs_z > 0.0:
            req_z_end = max(end_obs_z + grasp_offset_z + 0.014, tz + piece.height + 0.014 + extra_c) if in_rec else (end_obs_z + grasp_offset_z + 0.014)
            h_pre_place = max(0.020, req_z_end - float(p_place[2]))
        else:
            h_pre_place = (0.020 if is_complex_carry else 0.015) + extra_c
        p_pre_pick = p_pick + max(0.018, h_pre_pick) * pick_up_dir
        p_post_pick_val: Optional[np.ndarray] = p_pick + h_post_pick * pick_up_dir
        p_pre_place_val: Optional[np.ndarray] = p_place + h_pre_place * place_up_dir
        # On clean open-lane short Pawn carries, use compact 12 mm vertical liftoff/touchdown collars;
        # keep full safe collars on tall overhanging Queens/Kings/Bishops/Knights!
        carry_hdist = float(np.hypot(tx - px, ty - py))
        use_direct_low_carry = (
            carry_lane_clear
            and (not in_rec)
            and (not is_complex_carry)
            and (not is_oa)
            and (not is_suction)
            and (0.035 <= carry_hdist <= 0.165)
            and abs(pick_tilt) < 0.05
            and abs(place_tilt) < 0.05
        )
        if use_direct_low_carry:
            h_compact = 0.012 + self.pre_pick_extra_z
            p_post_pick_val = p_pick + h_compact * pick_up_dir
            p_pre_place_val = p_place + 0.012 * place_up_dir

        # Skip vertical unstraddle collar if starting from off-board capture tray, ready crouch, or direct lateral handoff (e.g. castling)!
        start_collar: Optional[np.ndarray] = None
        if is_oa and start_collar is None:
            prev_rel_yaw = self._ik.extract_world_yaw(cur_q)
        else:
            prev_rel_yaw = getattr(self, "_last_release_yaw", self._off_turn_parked_yaw)
        prev_rel_tilt = getattr(self, "_last_release_tilt", 0.0)
        clk_p = priv.my_clock_button_pos
        on_clock_start_p = (
            (not skip_start_collar)
            and float(np.hypot(float(cur_pos[0]) - float(clk_p[0]), float(cur_pos[1]) - float(clk_p[1]))) < 0.055
            and float(cur_pos[2]) < float(clk_p[2]) + 0.024
        )
        if (not skip_start_collar) and cur_pos[2] < 0.098 and abs(float(cur_pos[0])) < 0.23 and abs(float(cur_pos[1])) < 0.23:
            start_collar = np.array([cur_pos[0], cur_pos[1], min(0.106, max(float(cur_pos[2]) + 0.022, getattr(self, "_last_release_top_z", 0.100)))], dtype=np.float64)
            prev_rel_yaw = getattr(self, "_last_release_yaw", prev_rel_yaw)
        elif self.strict_clearance and (not skip_start_collar) and cur_pos[2] < 0.105 and (abs(float(cur_pos[0])) >= 0.23 or abs(float(cur_pos[1])) >= 0.23):
            # Guard low off-board clock/flank launches against clipping tall h-file / edge pieces!
            v_dep = np.array([px - float(cur_pos[0]), py - float(cur_pos[1])], dtype=np.float64)
            v_len = float(np.linalg.norm(v_dep))
            if v_len > 0.06:
                v_u = v_dep / v_len
                req_z = 0.0
                for o in all_obs:
                    rel = np.array([o.x - float(cur_pos[0]), o.y - float(cur_pos[1])], dtype=np.float64)
                    proj = float(np.dot(rel, v_u))
                    if 0.03 < proj < min(0.24, 0.55 * v_len):
                        perp = float(np.linalg.norm(rel - proj * v_u))
                        if perp < (0.042 + o.radius) and (o.z_top + 0.024) > float(cur_pos[2]):
                            req_z = max(req_z, o.z_top + 0.026)
                if req_z > float(cur_pos[2]) + 0.008:
                    start_collar = np.array([cur_pos[0], cur_pos[1], min(0.135, req_z)], dtype=np.float64)

        # Use crisp vertical final plunge (8 mm blend; 4 mm + gentler plunge accel near 6-DOF inner elbow knee
        # `r_base < 0.216 m` on Gen 4 — strictly c1..f1 / c8..f8 on FANUC, NOT b1/g1 at r=0.231 m!)
        r_pick_base = float(np.hypot(px - float(self.env_info.base_pos[0]), py - float(self.env_info.base_pos[1])))
        knee_r_lim = 0.216 if self.opt_tier >= 4 else 0.240
        near_inner_knee = (
            self.opt_tier >= 3
            and (not is_oa)
            and (not in_rec)
            and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa")
            and r_pick_base < knee_r_lim
        )
        far_reach_tall = (
            self.strict_clearance
            and (not is_oa)
            and (not in_rec)
            and overhang_piece
            and float(piece.height) >= 0.056
            and r_pick_base > 0.54
        )
        eff_blend = 0.004 if near_inner_knee else (0.005 if far_reach_tall else (0.006 if in_rec else 0.008))
        app_h_acc = min(self.empty_horiz_acc_mps2, 23.0) if near_inner_knee else (min(self.empty_horiz_acc_mps2, 28.0) if far_reach_tall else self.empty_horiz_acc_mps2 * (0.75 if in_rec else 1.0))
        app_v_acc = min(self.empty_vert_acc_mps2, 21.0) if near_inner_knee else (min(self.empty_vert_acc_mps2, 26.0) if far_reach_tall else self.empty_vert_acc_mps2 * (0.75 if in_rec else 1.0))
        sym_180_p = (
            self.opt_tier >= 2
            and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa")
            and not in_rec
            and self.env_info.ee_type in ("finray", "robotiq", "parallel_jaw")
        )
        if start_collar is None or on_clock_start_p:
            prev_rel_yaw = self._extract_grasp_yaw(cur_q)
        clk_launch_tilt_p = (
            self.clock_punch_tilt_rad
            if (on_clock_start_p and self.flexible_grasp and (not is_suction) and self.env_info.robot_type not in ("scara", "openarm"))
            else (0.28 if (on_clock_start_p and is_oa and not is_suction) else 0.0)
        )
        clk_launch_az_p: Optional[float] = None
        if on_clock_start_p and clk_launch_tilt_p > 0.01:
            orig_p = self._ik._shoulder_pos_world[:2] if is_oa else self.env_info.base_pos[:2]
            clk_launch_az_p = float(np.arctan2(float(clk_p[1]) - float(orig_p[1]), float(clk_p[0]) - float(orig_p[0])))
        app_start_yaw = self._choose_openarm_sweep_start_yaw(
            prev_rel_yaw, pick_yaw, cur_pos, p_pick, cur_q
        )
        need_king_lift = is_oa and abs(float(cur_pos[0])) > 0.23 and max(abs(float(cur_pos[1])), abs(float(p_pick[1]))) > 0.13
        # When sliding directly sideways off a just-placed piece (e.g. King on g1 -> Rook on h1 during castling!),
        # our open ±Y fingers straddle cleanly around that piece — exclude ONLY that starting piece from
        # `traj_approach` obstacles (keeping it in `all_obs` for `traj_carry` so the Rook still hops cleanly over it!).
        app_obs = (
            [o for o in all_obs if float(np.hypot(o.x - float(cur_pos[0]), o.y - float(cur_pos[1]))) > 0.025]
            if skip_start_collar
            else all_obs
        )
        eff_p_pre_pick = p_pre_pick
        if skip_start_collar and abs(pick_tilt) < 0.05:
            # Glide just above the target Rook's crown (accounting for physical finger hang!) without stopping over the King!
            eff_p_pre_pick = np.array(
                [p_pick[0], p_pick[1], float(piece.pos[2]) + piece.height + hang_empty + 0.008],
                dtype=np.float64,
            )
        traj_approach = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=start_collar,
            p_end_collar=eff_p_pre_pick,
            p_end=p_pick,
            seed_q=cur_q,
            obstacles=app_obs,
            v_max=self._v_max * (0.80 if in_rec else (0.72 if near_inner_knee else 1.0)),
            a_max=self._a_max * (0.72 if in_rec else (0.58 if near_inner_knee else 1.0)),
            dt=self.env_info.control_dt,
            swept_radius=0.033 if need_king_lift else (0.038 if ((self.opt_tier >= 5 or self.strict_clearance) and self.env_info.ee_type in ("finray", "robotiq")) else 0.032),
            bottom_hang_offset=0.024 if need_king_lift else hang_empty,
            min_arch_lift=0.032 if need_king_lift else (0.026 if on_clock_start_p else (0.009 if skip_start_collar else (0.014 if in_rec else 0.008))),
            collar_blend_radius=eff_blend,
            max_cart_vel=3.2 if in_rec else 5.4,
            max_cart_horiz_acc=app_h_acc,
            max_cart_vert_acc=app_v_acc,
            start_yaw=app_start_yaw,
            end_yaw=pick_yaw,
            lock_yaw_until_collar=(start_collar is not None and not on_clock_start_p),
            lock_yaw_after_collar=True,
            try_lateral_bypasses=True,
            initial_q=cur_q if start_collar is None else None,
            start_tilt=clk_launch_tilt_p if on_clock_start_p else (prev_rel_tilt if start_collar is not None else 0.0),
            end_tilt=pick_tilt,
            start_tilt_az=clk_launch_az_p,
            end_tilt_az=pick_tilt_az,
            symmetric_yaw_180=sym_180_p,
            strict_acc_bounds=(self.opt_tier >= 4),
        )
        if sym_180_p:
            # Keep `pick_yaw` (and `place_yaw` if cheek-aligned!) aligned with the actual 180-deg equivalent wrist angle
            # reached at `traj_approach.q[-1]` so neither `dwell` nor `traj_carry` ever snaps 180 deg!
            eff_py = self._extract_grasp_yaw(traj_approach.q[-1])
            if is_knight_cheek and dest_cheek_ok:
                place_yaw = eff_py
            pick_yaw = eff_py
        fast_finray_pick = (
            self.opt_tier >= 2
            and (not in_rec)
            and (not is_oa)
            and self.env_info.ee_type == "finray"
            and (not is_complex_carry)
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_pre,
                traj=traj_approach,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt,
                target_tilt_az=pick_tilt_az,
                pos_tol_xy=0.0040,
                pos_tol_z=0.0048,
                require_low_vel=True,
                max_settle_steps=3,
                wrist_refine_piece=piece if ((not is_suction) and (not in_rec) and piece.is_upright) else None,
            )
        )

        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=1.0,
                target_pos=p_pick,
                target_yaw=pick_yaw,
                target_tilt=pick_tilt,
                target_tilt_az=pick_tilt_az,
                dwell_steps=2 if fast_finray_pick else eff_grasp_dwell,
            )
        )

        carry_start_yaw = self._choose_openarm_sweep_start_yaw(
            pick_yaw, place_yaw, p_post_pick_val if p_post_pick_val is not None else p_pick, p_place, traj_approach.q[-1]
        )

        carry_dist_xy = float(np.hypot(tx - px, ty - py))
        if in_rec:
            c_h_scale, c_v_scale = 0.68, 0.72
        elif far_reach_tall:
            c_h_scale, c_v_scale = 0.72, 0.82
        elif is_complex_carry and self.opt_tier >= 3 and carry_dist_xy > 0.14:
            # Long Queen/Rook/Bishop/Knight flights (> 3 squares): trim lateral g-load to 12.2 m/s^2 (+25 ms)
            # so heavy tall Staunton pieces never slip out of compliant FinRay pads mid-air!
            c_h_scale, c_v_scale = 0.76, 0.86
        elif is_complex_carry:
            c_h_scale, c_v_scale = 0.90, 0.94
        else:
            c_h_scale, c_v_scale = 1.0, 1.0
        traj_carry = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_pick,
            p_start_collar=p_post_pick_val,
            p_end_collar=p_pre_place_val,
            p_end=p_place,
            seed_q=traj_approach.q[-1],
            obstacles=all_obs,
            v_max=self._v_max * (0.78 if in_rec else 1.0),
            a_max=self._a_max * (0.70 if in_rec else 1.0),
            dt=self.env_info.control_dt,
            swept_radius=0.032,
            bottom_hang_offset=grasp_offset_z + (0.004 if is_complex_carry else 0.0),
            min_arch_lift=(0.008 + self.pre_pick_extra_z) if use_direct_low_carry else (0.005 if (carry_lane_clear and not in_rec and not (is_complex_carry and is_oa)) else (self.clear_lane_lift_m + (0.012 if (is_complex_carry and is_oa) else (0.006 if (is_complex_carry or in_rec) else 0.0)))),
            collar_blend_radius=0.024 if use_direct_low_carry else 0.021,
            max_cart_vel=2.4 if in_rec else (3.3 if is_complex_carry else 3.8),
            max_cart_horiz_acc=self.carry_horiz_acc_mps2 * c_h_scale,
            max_cart_vert_acc=self.carry_vert_acc_mps2 * c_v_scale,
            start_yaw=carry_start_yaw,
            end_yaw=place_yaw,
            lock_yaw_until_collar=(p_post_pick_val is not None),
            lock_yaw_after_collar=(p_pre_place_val is not None),
            try_lateral_bypasses=True,
            start_tilt=pick_tilt,
            end_tilt=place_tilt,
            start_tilt_az=pick_tilt_az,
            end_tilt_az=pick_tilt_az if (pick_tilt_az is not None and place_tilt < 0.01) else None,
            symmetric_yaw_180=(sym_180_p and not is_knight_cheek),
            strict_acc_bounds=(self.opt_tier >= 4),
        )
        if sym_180_p and not is_knight_cheek:
            place_yaw = self._extract_grasp_yaw(traj_carry.q[-1])
        # On `opt_tier >= 2`, if our jaw slot aligns with the lateral exit to `next_target_xy` (e.g. clock!),
        # open jaws fully (`g_rel = 0.0`, 46 mm gap -> 9–12 mm clearance/side past even King crowns!) so
        # `_append_clock_punch` can glide straight sideways off ANY upright piece without climbing over its crown!
        side_exit_ready = False
        if (
            self.opt_tier >= 2
            and next_target_xy is not None
            and (not is_suction)
            and (not is_oa)
            and (not in_rec)
            and self.env_info.robot_type in ("fanuc", "agilus")
            and self.env_info.ee_type == "finray"
            and abs(place_tilt) < 0.05
        ):
            ex_az = float(np.arctan2(float(next_target_xy[1]) - ty, float(next_target_xy[0]) - tx))
            if abs(float(np.cos(place_yaw - ex_az))) <= 0.20:
                # Only widen to 0.0 if no adjacent piece sits directly behind our fully open finger pads!
                jaw_v = np.array([np.cos(place_yaw), np.sin(place_yaw)], dtype=np.float64)
                side_v = np.array([-np.sin(place_yaw), np.cos(place_yaw)], dtype=np.float64)
                open_safe = not any(
                    abs(float(np.dot([o.x - tx, o.y - ty], jaw_v))) < (0.034 + o.radius)
                    and abs(float(np.dot([o.x - tx, o.y - ty], side_v))) < (0.014 + o.radius)
                    for o in all_obs
                )
                if open_safe:
                    g_rel = 0.0
                    side_exit_ready = True

        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=1.0,
                traj=traj_carry,
                target_pos=p_place,
                target_yaw=place_yaw,
                target_tilt=place_tilt,
                pos_tol_xy=0.0035,
                pos_tol_z=0.0040,
                require_low_vel=True,
                max_settle_steps=3,
                verify_grasp=(self.opt_tier >= 2 and (not is_suction)),
            )
        )

        phases.append(
            _ActionPhase(
                kind="dwell",
                gripper=g_rel,
                target_pos=p_place,
                target_yaw=place_yaw,
                target_tilt=place_tilt,
                dwell_steps=1 if (self.opt_tier < 4 and side_exit_ready and self.env_info.ee_type == "finray" and not is_complex_carry) else eff_release_dwell,
                release_min_opening_m=min(0.040, 2.0 * max(float(piece.radius), float(piece.crown_radius)) + 0.006),
            )
        )

        already_excluded.append(piece.body_name)
        virtual_placed_obs.append(
            ObstacleCylinder(
                x=tx,
                y=ty,
                radius=max(float(piece.radius), float(piece.crown_radius)),
                z_top=tz + float(piece.height),
            )
        )
        self._last_release_yaw = place_yaw
        self._last_release_tilt = place_tilt
        self._last_release_tilt_az = None
        self._last_release_top_z = tz + float(piece.height) + hang_empty + (0.022 if is_complex_carry else 0.012)
        self._last_release_g = g_rel
        self._last_release_complex = bool(is_complex_carry)
        return p_place, traj_carry.q[-1].copy()

    def _append_clock_punch(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        priv: PrivilegedBoardObs,
        placed_obstacles: Sequence[ObstacleCylinder],
        extra_depth_m: float = 0.0,
    ) -> None:
        """Through-button high-speed clock strike (`s_dot_end = 0.50`) so switch triggers without terminal braking lag!"""
        assert self._ik is not None and self.env_info is not None
        is_suction = self.env_info.ee_type == "suction"
        base_press = 0.0155 if is_suction else 0.0115
        g_open = 0.0 if is_suction else getattr(self, "_last_release_g", 0.18)

        rel_yaw = getattr(self, "_last_release_yaw", 0.0)
        rel_tilt = getattr(self, "_last_release_tilt", 0.0)
        rel_tilt_az = getattr(self, "_last_release_tilt_az", None)
        clk = priv.my_clock_button_pos
        board_obs = [
            o for o in placed_obstacles
            if abs(o.x - float(clk[0])) > 0.04 and float(np.hypot(o.x - cur_pos[0], o.y - cur_pos[1])) > 0.015
        ]
        clk_start_obs_z, _, clk_lane_clear = self._corridor_clearance_profile(
            (float(cur_pos[0]), float(cur_pos[1])), (float(clk[0]), float(clk[1])), board_obs, swept_r=0.027
        )
        is_oa_clk = self.env_info.robot_type == "openarm"

        if abs(float(cur_pos[0])) > 0.245:
            # Already off-board over the clock-side apron (e.g. after dual-grip pocket release) -> hop straight to button!
            unstraddle_z = float(cur_pos[2])
            p_start_collar: Optional[np.ndarray] = None
        elif rel_tilt_az is not None and rel_tilt > 0.4:
            unstraddle_z = max(float(cur_pos[2]) + 0.065, 0.132)
            p_start_collar = np.array([float(cur_pos[0]), float(cur_pos[1]), unstraddle_z], dtype=np.float64)
        else:
            # If open jaw fingers straddle tightly perpendicular to the exit direction toward the clock
            # (`|cos(rel_yaw - exit_az)| <= 0.20`, i.e. within ±11.5 deg of the open jaw slot!) on a
            # non-overhanging piece (Pawns!) AND the immediate exit cone is clear, glide DIRECTLY sideways
            # off the piece (`p_start_collar=None`) in ONE fluid motion! Keep vertical unstraddle on wide
            # overhanging crowns (King/Queen/Rook/Bishop/Knight) so finger shanks NEVER knock them over!
            exit_az = float(np.arctan2(float(clk[1]) - float(cur_pos[1]), float(clk[0]) - float(cur_pos[0])))
            last_was_complex = bool(getattr(self, "_last_release_complex", True))
            if self.opt_tier >= 2 and self.env_info.robot_type in ("fanuc", "agilus") and self.env_info.ee_type == "finray":
                # Keep direct lateral side-exit strictly for non-overhanging Pawns (`not last_was_complex`)
                # within tight ±11.5 deg alignment on compact FinRay arms!
                jaws_clear_side_exit = (
                    (not is_suction)
                    and (not is_oa_clk)
                    and (self.env_info.ee_type != "dual_grip")
                    and (not last_was_complex)
                    and abs(rel_tilt) < 0.05
                    and clk_start_obs_z == 0.0
                    and g_open <= 0.16
                    and abs(float(np.cos(rel_yaw - exit_az))) <= 0.20
                )
            else:
                jaws_clear_side_exit = (
                    (not is_suction)
                    and (not is_oa_clk)
                    and (self.env_info.ee_type != "dual_grip")
                    and (not last_was_complex)
                    and abs(rel_tilt) < 0.05
                    and clk_start_obs_z == 0.0
                    and g_open <= 0.16
                    and abs(float(np.cos(rel_yaw - exit_az))) <= 0.20
                )
            if jaws_clear_side_exit:
                unstraddle_z = float(cur_pos[2]) + 0.016
                p_start_collar = None
            else:
                unstraddle_z = max(cur_pos[2] + 0.020, getattr(self, "_last_release_top_z", 0.098))
                p_start_collar = np.array([cur_pos[0], cur_pos[1], unstraddle_z], dtype=np.float64)

        origin_xy = (
            self._ik._shoulder_pos_world[:2]
            if self.env_info.robot_type == "openarm"
            else self.env_info.base_pos[:2]
        )
        clk_az = float(np.arctan2(float(clk[1]) - float(origin_xy[1]), float(clk[0]) - float(origin_xy[0])))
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
        # Keep a compact top-entry collar (`+10 mm` above the `z=0.056` button top!) so the closed gripper
        # ALWAYS enters cleanly over the cylindrical button's top rim on the very first strike (zero side-rim clips!),
        # while `p_start_collar=None` on direct side-exits eliminates the upward stop-and-turn over the placed piece!
        p_clk_collar: Optional[np.ndarray] = (
            p_punch + (0.014 + base_press + extra_depth_m) * clk_up_dir
            if (is_oa_clk or is_suction)
            else np.array([float(clk[0]), float(clk[1]), float(clk[2]) + 0.010], dtype=np.float64)
        )

        if is_oa_clk and self.env_info.ee_type != "dual_grip":
            clk_end_yaw = self._ik.choose_low_twist_openarm_yaw(p_punch, cur_q, tilt_rad=clk_tilt)
        elif (
            self.opt_tier >= 2
            and (not is_oa_clk)
            and (not use_clk_tilt)
            and (p_start_collar is not None or self.opt_tier < 4)
            and self.env_info.robot_type in ("fanuc", "agilus")
            and self.env_info.ee_type == "finray"
        ):
            # Round clock button is yaw-invariant on slim FinRay jaws! Counter base-joint swing `dq0` so J6 stays frozen!
            # (On Gen 4 direct lateral side-exits `p_start_collar is None`, keep `clk_end_yaw = rel_yaw` so jaws
            # NEVER twist into the just-placed pawn on short h-file exits like `h2h3`!)
            bp = self.env_info.base_pos
            az0_c = float(np.arctan2(float(cur_pos[1]) - float(bp[1]), float(cur_pos[0]) - float(bp[0])))
            az1_c = float(np.arctan2(float(p_punch[1]) - float(bp[1]), float(p_punch[0]) - float(bp[0])))
            dq0_c = float(np.arctan2(np.sin(az1_c - az0_c), np.cos(az1_c - az0_c)))
            clk_end_yaw = float(rel_yaw - dq0_c)
        else:
            # Keep `rel_yaw` on direct side-exits so the wrist doesn't needlessly twist 90 deg before hitting a round clock button!
            if is_oa_clk:
                clk_end_yaw = 0.0
            elif use_clk_tilt:
                clk_end_yaw = clk_yaw
            elif p_start_collar is None:
                # Direct side-exit off the placed piece: keep exact jaw angle until clear!
                clk_end_yaw = rel_yaw
            elif self.env_info.robot_type in ("fanuc", "agilus", "yaskawa") and not is_suction:
                # Round chess-clock button needs zero wrist spin: let gripper ride naturally with J1 (`Δj6 ≈ 0`)!
                q_clk_ref = self._ik.solve_grasp_ik(p_punch, seed_q=cur_q, desired_world_yaw=rel_yaw, tilt_rad=0.0)
                q_zero_spin = q_clk_ref.copy()
                q_zero_spin[-1] = float(cur_q[-1])
                clk_end_yaw = self._extract_grasp_yaw(q_zero_spin)
            else:
                clk_end_yaw = rel_yaw
        clk_start_yaw = self._choose_openarm_sweep_start_yaw(
            self._ik.extract_world_yaw(cur_q) if is_oa_clk else rel_yaw, clk_end_yaw, cur_pos, p_punch, cur_q
        )
        direct_clk_lift = 0.014 if p_start_collar is None else (0.004 if clk_lane_clear else 0.010)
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
            swept_radius=0.032 if is_oa_clk else (0.032 if self.env_info.ee_type in ("finray", "robotiq") else 0.026),
            bottom_hang_offset=0.018 if is_oa_clk else (0.013 if self.env_info.ee_type in ("finray", "robotiq") else 0.011),
            min_arch_lift=(0.012 if clk_lane_clear else 0.022) if is_oa_clk else direct_clk_lift,
            collar_blend_radius=0.022,
            max_cart_vel=5.4,
            max_cart_horiz_acc=self.empty_horiz_acc_mps2,
            max_cart_vert_acc=self.empty_vert_acc_mps2,
            start_yaw=clk_start_yaw,
            end_yaw=clk_end_yaw,
            lock_yaw_until_collar=(p_start_collar is not None),
            lock_yaw_after_collar=False,
            try_lateral_bypasses=True,
            start_tilt=rel_tilt,
            end_tilt=clk_tilt,
            start_tilt_az=rel_tilt_az,
            end_tilt_az=clk_az if rel_tilt_az is not None else None,
            s_dot_end=0.72,
            symmetric_yaw_180=(
                self.opt_tier >= 2
                and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa")
                and self.env_info.ee_type in ("finray", "robotiq", "parallel_jaw")
            ),
            strict_acc_bounds=(self.opt_tier >= 4),
        )
        phases.append(
            _ActionPhase(
                kind="traj_clock",
                gripper=1.0,
                traj=traj_clock,
                target_pos=p_punch,
                target_tilt=clk_tilt,
                target_tilt_az=clk_az,
                pos_tol_xy=0.010,
                pos_tol_z=0.005,
                max_settle_steps=4,
                unstraddle_z=float(unstraddle_z),
            )
        )

        # Compact rebound in case off_turn_mode == 'locked' or button needed extra settle
        p_rebound = np.array([float(clk[0]), float(clk[1]), float(clk[2]) + 0.048], dtype=np.float64)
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
            n_grid=9,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=g_open,
                traj=traj_rebound,
                target_pos=p_rebound,
                pos_tol_xy=0.016,
                pos_tol_z=0.016,
                max_settle_steps=1,
            )
        )

    def _try_append_edge_sweep_capture(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        attacker: PieceStateObs,
        victim: PieceStateObs,
        to_sq: int,
        dest_xyz: np.ndarray,
        priv: PrivilegedBoardObs,
        already_excluded: List[str],
        virtual_placed_obs: List[ObstacleCylinder],
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Gen 5 (`opt_tier >= 5`) Swapped-Order Pawn Edge-Sweep Capture!

        When an upright Pawn captures on the outer `a`-file or `h`-file (`h`-file clear of clock housing)
        with an unobstructed entry square behind `to_sq`, picks the attacking Pawn FIRST, glides in
        base-to-base to sweep the victim cleanly off the board edge in ONE continuous stroke, pulls back
        29 mm onto exact `to_sq`, releases, and strikes the clock — saving ~1.0–1.4 s per edge capture!
        """
        assert self._ik is not None and self.env_info is not None
        if (
            (not self.edge_sweep)
            or getattr(self, "adaptive_grasp", False)
            or attacker.piece_type != PieceType.PAWN
            or (not attacker.is_upright)
            or (not victim.is_upright)
            or priv.displaced_pieces
            or self.env_info.robot_type not in ("fanuc", "agilus", "yaskawa")
            or self.env_info.ee_type != "finray"
        ):
            return None

        tf, _tr = square_to_file_rank(to_sq)
        tx, ty, tz = float(dest_xyz[0]), float(dest_xyz[1]), float(dest_xyz[2])
        if tf == 0:
            u_out = np.array([-1.0, 0.0], dtype=np.float64)
        elif tf == 7 and abs(ty) > 0.11:
            u_out = np.array([1.0, 0.0], dtype=np.float64)
        else:
            return None

        all_obs = self._build_obstacles(priv, exclude_names=[*already_excluded, attacker.body_name, victim.body_name]) + list(virtual_placed_obs)
        gz = float(attacker.grasp_pos[2] - attacker.pos[2])
        p_entry = np.array([tx - 0.038 * float(u_out[0]), ty - 0.038 * float(u_out[1]), tz + gz + 0.004], dtype=np.float64)
        p_push_end = np.array([tx + 0.040 * float(u_out[0]), ty + 0.040 * float(u_out[1]), tz + gz + 0.004], dtype=np.float64)
        p_place = np.array([tx, ty, tz + gz + 0.001], dtype=np.float64)

        # Strict neighbor-free guard around entry, square, and outward sweep zone (zero collateral knocks!)
        for o in all_obs:
            for pt in (p_entry, p_place, p_push_end):
                if float(np.hypot(o.x - float(pt[0]), o.y - float(pt[1]))) < (0.034 + o.radius):
                    return None

        # Orient jaws perpendicular to `u_out` so finger shanks straddle cleanly away from the victim!
        push_yaw = float(np.arctan2(float(u_out[1]), float(u_out[0])) + 0.5 * np.pi)
        ax, ay = float(attacker.pos[0]), float(attacker.pos[1])
        jv = np.array([np.cos(push_yaw), np.sin(push_yaw)], dtype=np.float64)
        sv = np.array([-jv[1], jv[0]], dtype=np.float64)
        if any(
            abs(float(np.dot([o.x - ax, o.y - ay], jv))) < (0.033 + o.radius)
            and abs(float(np.dot([o.x - ax, o.y - ay], sv))) < (0.014 + o.radius)
            for o in all_obs
        ):
            return None

        # Verify IK reachability at push endpoints before committing
        for pt in (p_entry, p_push_end, p_place):
            q_chk = self._ik.solve_grasp_ik(pt, seed_q=cur_q, desired_world_yaw=push_yaw, tilt_rad=0.0)
            fk_chk, _ = self._ik.forward_kinematics(q_chk)
            if float(np.linalg.norm(fk_chk - pt)) > 0.0035:
                return None

        p_pick = np.array([ax, ay, float(attacker.pos[2]) + gz], dtype=np.float64)
        p_pre_pick = p_pick + np.array([0.0, 0.0, float(attacker.height) + 0.024], dtype=np.float64)
        p_post_pick = p_pick + np.array([0.0, 0.0, float(attacker.height) + 0.020], dtype=np.float64)
        p_pre_entry = p_entry + np.array([0.0, 0.0, 0.036], dtype=np.float64)

        start_collar: Optional[np.ndarray] = None
        if cur_pos[2] < 0.098 and abs(float(cur_pos[0])) < 0.23 and abs(float(cur_pos[1])) < 0.23:
            start_collar = np.array([cur_pos[0], cur_pos[1], 0.106], dtype=np.float64)

        t1 = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=cur_pos,
            p_start_collar=start_collar,
            p_end_collar=p_pre_pick,
            p_end=p_pick,
            seed_q=cur_q,
            obstacles=all_obs,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.038,
            bottom_hang_offset=0.012,
            min_arch_lift=0.010,
            collar_blend_radius=0.008,
            max_cart_vel=5.4,
            max_cart_horiz_acc=self.empty_horiz_acc_mps2,
            max_cart_vert_acc=self.empty_vert_acc_mps2,
            start_yaw=self._extract_grasp_yaw(cur_q),
            end_yaw=push_yaw,
            lock_yaw_until_collar=(start_collar is not None),
            lock_yaw_after_collar=True,
            symmetric_yaw_180=True,
            strict_acc_bounds=True,
        )
        eff_yaw = self._extract_grasp_yaw(t1.q[-1])
        t2 = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_pick,
            p_start_collar=p_post_pick,
            p_end_collar=p_pre_entry,
            p_end=p_entry,
            seed_q=t1.q[-1],
            obstacles=all_obs,
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            swept_radius=0.032,
            bottom_hang_offset=gz,
            min_arch_lift=0.008,
            collar_blend_radius=0.018,
            max_cart_vel=3.4,
            max_cart_horiz_acc=16.0,
            max_cart_vert_acc=20.0,
            start_yaw=eff_yaw,
            end_yaw=eff_yaw,
            lock_yaw_until_collar=True,
            lock_yaw_after_collar=True,
            strict_acc_bounds=True,
        )
        t3 = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_entry,
            p_start_collar=None,
            p_end_collar=None,
            p_end=p_push_end,
            seed_q=t2.q[-1],
            obstacles=[],
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            min_arch_lift=0.0,
            max_cart_vel=1.08,
            max_cart_horiz_acc=11.0,
            max_cart_vert_acc=16.0,
            start_yaw=eff_yaw,
            end_yaw=eff_yaw,
            try_lateral_bypasses=False,
            strict_acc_bounds=True,
        )
        t4 = plan_blended_3d_transfer(
            ik=self._ik,
            p_start=p_push_end,
            p_start_collar=None,
            p_end_collar=None,
            p_end=p_place,
            seed_q=t3.q[-1],
            obstacles=[],
            v_max=self._v_max,
            a_max=self._a_max,
            dt=self.env_info.control_dt,
            min_arch_lift=0.0,
            max_cart_vel=1.6,
            max_cart_horiz_acc=11.0,
            max_cart_vert_acc=16.0,
            start_yaw=eff_yaw,
            end_yaw=eff_yaw,
            try_lateral_bypasses=False,
            strict_acc_bounds=True,
        )

        g_pre = self._pre_grasp_cmd(attacker, margin_m=0.0074)
        phases.append(_ActionPhase(kind="traj", gripper=g_pre, traj=t1, target_pos=p_pick, target_yaw=eff_yaw, pos_tol_xy=0.0036, pos_tol_z=0.0045, require_low_vel=True, max_settle_steps=3))
        phases.append(_ActionPhase(kind="dwell", gripper=1.0, target_pos=p_pick, target_yaw=eff_yaw, dwell_steps=3))
        phases.append(_ActionPhase(kind="traj", gripper=1.0, traj=t2, target_pos=p_entry, target_yaw=eff_yaw, pos_tol_xy=0.006, pos_tol_z=0.006, require_low_vel=False, max_settle_steps=1, verify_grasp=True))
        phases.append(_ActionPhase(kind="traj", gripper=1.0, traj=t3, target_pos=p_push_end, target_yaw=eff_yaw, pos_tol_xy=0.008, pos_tol_z=0.008, require_low_vel=False, max_settle_steps=0))
        phases.append(_ActionPhase(kind="traj", gripper=1.0, traj=t4, target_pos=p_place, target_yaw=eff_yaw, pos_tol_xy=0.004, pos_tol_z=0.005, require_low_vel=True, max_settle_steps=2))
        phases.append(_ActionPhase(kind="dwell", gripper=0.0, target_pos=p_place, target_yaw=eff_yaw, dwell_steps=2))

        already_excluded.extend([attacker.body_name, victim.body_name])
        virtual_placed_obs.append(
            ObstacleCylinder(
                x=tx,
                y=ty,
                radius=max(float(attacker.radius), float(attacker.crown_radius)),
                z_top=tz + float(attacker.height),
            )
        )
        self._last_release_yaw = eff_yaw
        self._last_release_tilt = 0.0
        self._last_release_tilt_az = None
        self._last_release_top_z = tz + float(attacker.height) + 0.024
        self._last_release_g = 0.0
        self._last_release_complex = False
        return p_place, t4.q[-1].copy()

    def _plan_turn(self, obs: Observation) -> None:
        assert obs.privileged is not None and obs.proprio is not None
        priv = obs.privileged
        state = self._reconstruct_game_state(priv)
        forced_mv: Optional[Move] = getattr(self, "_forced_external_move", None)
        if forced_mv is not None:
            self._forced_external_move = None
            mv = forced_mv
        else:
            mv = self._select_apex_move(state, obs)
        self._planned_move = mv
        self._current_turn_fen = priv.turn_start_fen
        self._recovery_attempts = 0
        self._pre_clock_aborts = 0
        self._staged_needs_replan = False
        self._staged_chain_count = 0
        self._recovery_settle_wait = 0
        self._recovery_drift_replans = 0
        self._recovery_piece_tries.clear()
        self._recent_failed_from_sqs = {sq: rem - 1 for sq, rem in self._recent_failed_from_sqs.items() if rem > 1}
        if len(priv.move_history_uci) <= 1:
            self._used_apron_drops.clear()
            self._holding_piece_for_offturn_drop = False

        cur_pos = obs.proprio.ee_pos_world.copy()
        cur_q = obs.proprio.qpos.copy()
        phases: List[_ActionPhase] = []
        moved_names: List[str] = []
        extra_placed_obs: List[ObstacleCylinder] = []

        # If we pressed the clock holding an en-passant victim and the opponent teleported instantaneously
        # (`0.0s` magic agent) before we could drop it off-turn, drop it cleanly onto the `+X` apron first!
        if self._holding_piece_for_offturn_drop:
            self._holding_piece_for_offturn_drop = False
            y_s_h = -1.0 if self.color == Color.WHITE else 1.0
            p_drop_h = np.array([0.305, y_s_h * 0.195, 0.048], dtype=np.float64)
            tr_dh = plan_fastest_3d_arch(
                ik=self._ik,
                p_start=cur_pos,
                p_end=p_drop_h,
                seed_q=cur_q,
                obstacles=[],
                v_max=self._v_max,
                a_max=self._a_max,
                dt=self.env_info.control_dt,
                min_arch_lift=0.015,
                try_lateral_bypasses=False,
                n_grid=11,
            )
            phases.append(_ActionPhase(kind="traj", gripper=1.0, traj=tr_dh, target_pos=p_drop_h, pos_tol_xy=0.016, pos_tol_z=0.016, max_settle_steps=0, end_gripper_override=0.0, end_gripper_ticks=1))
            phases.append(_ActionPhase(kind="dwell", gripper=0.0, target_pos=p_drop_h, dwell_steps=1))
            cur_pos = p_drop_h
            cur_q = tr_dh.q[-1].copy()

        cap_sq: Optional[int] = None
        if mv.is_en_passant:
            tf, tr = square_to_file_rank(mv.to_sq)
            cap_rank = tr - 1 if self.color == Color.WHITE else tr + 1
            cap_sq = file_rank_to_square(tf, cap_rank)
        elif state.board[mv.to_sq] is not None:
            cap_sq = mv.to_sq

        attacker_xy = self._square_xy(mv.from_sq, priv)
        mover_piece = self._find_piece_on_square(mv.from_sq, priv)
        tx, ty = self._square_xy(mv.to_sq, priv)
        dest_xyz = np.array([tx, ty, priv.board_top_z], dtype=np.float64)

        dual_done = False
        if (
            cap_sq is not None
            and self.env_info is not None
            and self.env_info.ee_type == "dual_grip"
            and mover_piece is not None
        ):
            victim = self._find_piece_on_square(cap_sq, priv)
            if victim is not None:
                dual_res = self._try_append_dual_grip_capture(
                    phases, cur_pos, cur_q, victim, mover_piece, dest_xyz, priv, moved_names, extra_placed_obs
                )
                if dual_res is not None:
                    cur_pos, cur_q = dual_res
                    dual_done = True

        clk_xy = (float(priv.my_clock_button_pos[0]), float(priv.my_clock_button_pos[1]))
        rook_map = {6: (7, 5), 2: (0, 3), 62: (63, 61), 58: (56, 59)}
        king_next_xy = clk_xy
        if mv.is_castling and mv.to_sq in rook_map:
            king_next_xy = self._square_xy(rook_map[mv.to_sq][0], priv)

        held_clock_grasp_off: Optional[float] = None
        if not dual_done:
            # Gen 4 (`opt_tier >= 4`): En-passant hold-in-hand clock strike! Since `cap_sq != to_sq`,
            # move `attacker` onto `to_sq` FIRST, pluck `victim`, keep `victim` clamped in hand while
            # pressing the clock button (`victim` is at x=+0.335 -> 100% off-board!), and drop it on the
            # `+X` apron during the opponent's turn (`0.00 s` on our clock)!
            ep_hold_clock = (
                self.opt_tier >= 4
                and mv.is_en_passant
                and cap_sq is not None
                and mover_piece is not None
                and self.env_info is not None
                and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa")
                and self.env_info.ee_type in ("finray", "robotiq", "parallel_jaw")
                and not priv.displaced_pieces
            )
            if ep_hold_clock:
                assert cap_sq is not None
                victim = self._find_piece_on_square(cap_sq, priv)
                if victim is not None and victim.is_upright:
                    vic_xy = (float(victim.pos[0]), float(victim.pos[1]))
                    cur_pos, cur_q = self._append_pick_and_place(
                        phases,
                        cur_pos,
                        cur_q,
                        mover_piece,
                        dest_xyz,
                        priv,
                        moved_names,
                        extra_placed_obs,
                        next_target_xy=vic_xy,
                    )
                    # Pluck en-passant victim and keep it clamped (`gripper=1.0`) straight into clock press!
                    v_grasp_off = float(victim.grasp_pos[2] - victim.pos[2])
                    p_vpick = np.array([vic_xy[0], vic_xy[1], float(victim.pos[2]) + v_grasp_off], dtype=np.float64)
                    p_vpre = np.array([vic_xy[0], vic_xy[1], float(victim.pos[2]) + victim.height + 0.026], dtype=np.float64)
                    obs_ep = self._build_obstacles(priv, exclude_names=[*moved_names, victim.body_name]) + extra_placed_obs
                    v_yaw = self._choose_clearance_yaw(vic_xy, obs_ep, 0.0)
                    sc_ep = np.array([cur_pos[0], cur_pos[1], max(float(cur_pos[2]) + 0.022, 0.098)], dtype=np.float64)
                    tr_ep = plan_blended_3d_transfer(
                        ik=self._ik,
                        p_start=cur_pos,
                        p_start_collar=sc_ep,
                        p_end_collar=p_vpre,
                        p_end=p_vpick,
                        seed_q=cur_q,
                        obstacles=obs_ep,
                        v_max=self._v_max,
                        a_max=self._a_max,
                        dt=self.env_info.control_dt,
                        swept_radius=0.030,
                        bottom_hang_offset=0.014,
                        min_arch_lift=0.010,
                        collar_blend_radius=0.008,
                        max_cart_vel=5.4,
                        max_cart_horiz_acc=self.empty_horiz_acc_mps2,
                        max_cart_vert_acc=self.empty_vert_acc_mps2,
                        start_yaw=getattr(self, "_last_release_yaw", 0.0),
                        end_yaw=v_yaw,
                        lock_yaw_until_collar=True,
                        lock_yaw_after_collar=True,
                    )
                    phases.append(_ActionPhase(kind="traj", gripper=self._pre_grasp_cmd(victim, margin_m=0.0074), traj=tr_ep, target_pos=p_vpick, target_yaw=v_yaw, pos_tol_xy=0.0038, pos_tol_z=0.0045, require_low_vel=True, max_settle_steps=3))
                    phases.append(_ActionPhase(kind="dwell", gripper=1.0, target_pos=p_vpick, target_yaw=v_yaw, dwell_steps=3))
                    moved_names.append(victim.body_name)
                    cur_pos = p_vpick
                    cur_q = tr_ep.q[-1].copy()
                    self._last_release_yaw = v_yaw
                    self._last_release_tilt = 0.0
                    self._last_release_tilt_az = None
                    self._last_release_top_z = float(victim.pos[2]) + victim.height + 0.030
                    self._last_release_g = 1.0
                    self._last_release_complex = True
                    held_clock_grasp_off = v_grasp_off
                    self._holding_piece_for_offturn_drop = True
                else:
                    ep_hold_clock = False

            if not ep_hold_clock:
                edge_sweep_done = False
                if cap_sq is not None and (not mv.is_en_passant) and mover_piece is not None:
                    victim = self._find_piece_on_square(cap_sq, priv)
                    if victim is not None:
                        sw_res = self._try_append_edge_sweep_capture(
                            phases, cur_pos, cur_q, mover_piece, victim, mv.to_sq, dest_xyz, priv, moved_names, extra_placed_obs
                        )
                        if sw_res is not None:
                            cur_pos, cur_q = sw_res
                            edge_sweep_done = True
                if not edge_sweep_done:
                    if cap_sq is not None:
                        victim = self._find_piece_on_square(cap_sq, priv)
                        if victim is not None:
                            cur_pos, cur_q = self._append_capture_flyover_drop(
                                phases, cur_pos, cur_q, victim, attacker_xy, priv, moved_names, extra_placed_obs
                            )

                    if mover_piece is not None:
                        cur_pos, cur_q = self._append_pick_and_place(
                            phases,
                            cur_pos,
                            cur_q,
                            mover_piece,
                            dest_xyz,
                            priv,
                            moved_names,
                            extra_placed_obs,
                            next_target_xy=king_next_xy,
                        )

        if mv.is_castling:
            r_from, r_to = rook_map[mv.to_sq]
            rook_piece = self._find_piece_on_square(r_from, priv)
            if rook_piece is not None:
                rx, ry = self._square_xy(r_to, priv)
                r_dest = np.array([rx, ry, priv.board_top_z], dtype=np.float64)
                # If King was released with jaws straddling perpendicular to `King_dest -> Rook_from` (`±Y`),
                # slide DIRECTLY sideways onto the Rook (`skip_start_collar=True`) without lifting over the King!
                cast_exit_az = float(np.arctan2(float(rook_piece.pos[1]) - float(cur_pos[1]), float(rook_piece.pos[0]) - float(cur_pos[0])))
                king_rel_yaw = getattr(self, "_last_release_yaw", 0.0)
                # Piece-agnostic castling corridor check: only allow low lateral slide directly onto the
                # castling Rook when the adjacent-rank corridor (`g7/h7` or `g2/h2`) is clear of standing
                # neighbors; otherwise lift cleanly over the King crown!
                mid_x_c = 0.5 * (float(cur_pos[0]) + float(rook_piece.pos[0]))
                corridor_clear_c = all(
                    float(np.hypot(float(p.pos[0]) - mid_x_c, float(p.pos[1]) - float(cur_pos[1]))) > 0.068
                    for p in priv.pieces
                    if (not p.is_off_board) and p.body_name not in moved_names and p.body_name != rook_piece.body_name
                )
                can_slide_to_rook = (
                    self.env_info is not None
                    and corridor_clear_c
                    and self.env_info.robot_type != "openarm"
                    and self.env_info.ee_type not in ("suction", "dual_grip")
                    and not getattr(self, "adaptive_grasp", False)
                    and (not self.strict_clearance or getattr(self, "_last_release_g", 1.0) <= 0.05)
                    and abs(float(np.cos(king_rel_yaw - cast_exit_az))) <= 0.30
                )
                cur_pos, cur_q = self._append_pick_and_place(
                    phases,
                    cur_pos,
                    cur_q,
                    rook_piece,
                    r_dest,
                    priv,
                    moved_names,
                    extra_placed_obs,
                    next_target_xy=clk_xy,
                    skip_start_collar=can_slide_to_rook,
                )

        # Proactive pre-clock closed-loop check: if any board piece was already fallen/displaced at turn start,
        # skip the clock punch and let `_plan_recovery` run IMMEDIATELY after our move finishes using FRESH live
        # coordinates (except in pure RGB-D mode, where punching the clock first moves the arm off-board for a
        # 100% unoccluded recovery scan!).
        if priv.displaced_pieces and getattr(self, "estimator_mode", None) != "rgbd":
            self._staged_needs_replan = True

        if not self._staged_needs_replan:
            remaining_obs = self._build_obstacles(priv, exclude_names=moved_names) + extra_placed_obs
            if held_clock_grasp_off is not None:
                # Press the chess clock button directly using the bottom of the held captured piece!
                clk = priv.my_clock_button_pos
                p_clk_lift = np.array([float(cur_pos[0]), float(cur_pos[1]), float(cur_pos[2]) + 0.055], dtype=np.float64)
                p_clk_over = np.array([float(clk[0]), float(clk[1]), float(clk[2]) + held_clock_grasp_off + 0.020], dtype=np.float64)
                p_clk_press = np.array([float(clk[0]), float(clk[1]), float(clk[2]) + held_clock_grasp_off - 0.013], dtype=np.float64)
                tr_clk_h = plan_blended_3d_transfer(
                    ik=self._ik,
                    p_start=cur_pos,
                    p_start_collar=p_clk_lift,
                    p_end_collar=p_clk_over,
                    p_end=p_clk_press,
                    seed_q=cur_q,
                    obstacles=remaining_obs,
                    v_max=self._v_max,
                    a_max=self._a_max,
                    dt=self.env_info.control_dt,
                    swept_radius=0.038 if ((self.opt_tier >= 5 or self.strict_clearance) and self.env_info.ee_type in ("finray", "robotiq")) else 0.032,
                    bottom_hang_offset=held_clock_grasp_off + 0.005,
                    min_arch_lift=0.016,
                    collar_blend_radius=0.020,
                    max_cart_vel=3.6,
                    max_cart_horiz_acc=self.carry_horiz_acc_mps2,
                    max_cart_vert_acc=self.carry_vert_acc_mps2,
                    start_yaw=getattr(self, "_last_release_yaw", 0.0),
                    end_yaw=0.0,
                    s_dot_end=0.45,
                )
                phases.append(_ActionPhase(kind="traj_clock", gripper=1.0, traj=tr_clk_h, target_pos=p_clk_press, pos_tol_xy=0.012, pos_tol_z=0.006, max_settle_steps=4, unstraddle_z=float(p_clk_lift[2])))
            else:
                self._append_clock_punch(phases, cur_pos, cur_q, priv, remaining_obs)

        self._phases = deque(phases)
        self._active_phase = None

    def _is_safe_off_turn_pos(self, pos_w: np.ndarray) -> bool:
        """Exact referee safe-zone check with 12 mm extra safety buffer (`|x| >= 0.249` or `|y| >= 0.249`)."""
        x, y = float(pos_w[0]), float(pos_w[1])
        if self.color == Color.WHITE and y > 0.018:
            return False
        if self.color == Color.BLACK and y < -0.018:
            return False
        if abs(x) < 0.249 and abs(y) < 0.249:
            return False
        return True

    def _plan_or_step_off_turn(self, obs: Observation) -> RobotAction:
        """Low-altitude flank safe-zone crouch (`|x|=0.258, z=0.118`) + wrist/gripper pre-shaping!

        Key kinematic insight: compact 6-DOF arms (`fanuc` base at `y=±0.37m`, `agilus` at `y=±0.38m`)
        cannot fold back to `(x=0, |y|=0.26, z=0.11)` due to inner elbow singularity (`r=11cm`),
        but achieve `0.00 mm` exact IK reach along the `+X` (clock/kingside) and `-X` (queenside)
        board flanks (`|x| = 0.258 m, |y| in [0.065, 0.250], z = 0.118 m`) — hovering right next to
        both the chess clock and the predicted piece's rank with ZERO off-turn violations!
        """
        if (
            self.env_info is None
            or self._ik is None
            or obs.proprio is None
            or self.env_info.off_turn_mode == "locked"
        ):
            return RobotAction.hold()

        if self.env_info.robot_type == "scara":
            return super()._plan_or_step_off_turn(obs)

        # Gen 4 (`opt_tier >= 4`): If we pressed the clock holding an en-passant victim, glide 11 cm onto
        # the `+X` safe apron on the OPPONENT'S time (`0.00 s` on our clock!) and release it cleanly!
        if self._holding_piece_for_offturn_drop:
            y_s_d = -1.0 if self.color == Color.WHITE else 1.0
            p_now_d = obs.proprio.ee_pos_world.copy()
            p_apron_d = np.array([0.305, y_s_d * 0.195, 0.052], dtype=np.float64)
            if float(np.hypot(p_now_d[0] - p_apron_d[0], p_now_d[1] - p_apron_d[1])) < 0.025:
                self._holding_piece_for_offturn_drop = False
                self._off_turn_traj = None
                self._off_turn_parked_q = None
                q_rel_d = self._ik.solve_grasp_ik(p_apron_d, seed_q=obs.proprio.qpos, desired_world_yaw=0.0, tilt_rad=0.0)
                return RobotAction.joint_pos(q_rel_d, gripper=0.0)
            q_go_d = self._ik.solve_grasp_ik(p_apron_d, seed_q=obs.proprio.qpos, desired_world_yaw=0.0, tilt_rad=0.0)
            return RobotAction.joint_pos(q_go_d, gripper=1.0)

        turn_fen_key = obs.privileged.turn_start_fen if obs.privileged is not None else ""
        if turn_fen_key != self._opp_track_fen:
            self._opp_track_fen = turn_fen_key
            self._opp_touched_from_sq = None
            self._opp_touched_to_sq = None
            self._off_turn_replans_this_turn = 0

        # Live opponent-hand tracking (100% legal, like watching a human opponent's hand in OTB blitz!):
        # As soon as the opponent's EE descends to pick/place on a board square (~0.5-1.1s before they hit
        # their clock!), narrow our pondered candidates to moves matching their touched square!
        if obs.opponent_proprio is not None:
            o_ee = obs.opponent_proprio.ee_pos_world
            sq_s = float(self.env_info.square_size)
            half_b = 4.0 * sq_s
            if (
                float(o_ee[2]) < float(self.env_info.board_top_z) + 0.068
                and abs(float(o_ee[0])) < half_b
                and abs(float(o_ee[1])) < half_b
            ):
                of = int(np.clip(np.floor(float(o_ee[0]) / sq_s + 4.0), 0, 7))
                or_ = int(np.clip(np.floor(float(o_ee[1]) / sq_s + 4.0), 0, 7))
                opp_sq = or_ * 8 + of
                if self._opp_touched_from_sq is None:
                    self._opp_touched_from_sq = opp_sq
                elif opp_sq != self._opp_touched_from_sq:
                    self._opp_touched_to_sq = opp_sq

        pondered_pairs = self._ponderer.pondered_candidates()
        active_pairs = pondered_pairs
        opp_lock_tag = "all"
        if pondered_pairs and self._opp_touched_from_sq is not None:
            if self._opp_touched_to_sq is not None:
                exact_m = [
                    p for p in pondered_pairs
                    if p[0].from_sq == self._opp_touched_from_sq and p[0].to_sq == self._opp_touched_to_sq
                ]
                if exact_m:
                    active_pairs = exact_m
                    opp_lock_tag = f"exact:{self._opp_touched_from_sq}->{self._opp_touched_to_sq}"
            if opp_lock_tag == "all":
                from_m = [p for p in pondered_pairs if p[0].from_sq == self._opp_touched_from_sq]
                if from_m:
                    active_pairs = from_m
                    opp_lock_tag = f"from:{self._opp_touched_from_sq}"

        pred_mv = active_pairs[0][1] if active_pairs else self._ponderer.predicted_own_move()
        if pred_mv is None and obs.privileged is not None:
            # Instant 0.01 ms opening-book pre-prediction — cached ONCE per `turn_fen_key` so random book
            # selection NEVER flips `pred_mv` across ticks while background pondering is warming up!
            if getattr(self, "_off_turn_book_fen", None) == turn_fen_key:
                pred_mv = getattr(self, "_off_turn_book_mv", None)
            else:
                try:
                    if hasattr(self.strong_engine, "lookup_opening_book"):
                        opp_st = ChessState.from_fen(turn_fen_key)
                        opp_bk = self.strong_engine.lookup_opening_book(opp_st)  # type: ignore[attr-defined]
                        if opp_bk is not None:
                            opp_st._apply_unchecked(opp_bk, record_history=False)
                            pred_mv = self.strong_engine.lookup_opening_book(opp_st)  # type: ignore[attr-defined]
                except Exception:
                    pred_mv = None
                self._off_turn_book_fen = turn_fen_key
                self._off_turn_book_mv = pred_mv
        cur_yaw_now_init = self._extract_grasp_yaw(obs.proprio.qpos) if obs.proprio is not None else 0.0
        pred_yaw = cur_yaw_now_init
        pred_grip = 0.0 if self.env_info.ee_type == "suction" else 0.22
        y_sign = -1.0 if self.color == Color.WHITE else 1.0

        is_oa_flank = self.env_info.robot_type == "openarm"
        oa_right_flank_x = 0.262 if self.color == Color.WHITE else -0.262
        n_act_bucket = len(active_pairs) if len(active_pairs) <= 2 else 3
        pred_key = (turn_fen_key, opp_lock_tag, n_act_bucket, pred_mv.uci if pred_mv is not None else None)

        # Cache off-turn target pose per `(turn_fen, hand_lock, active_candidates, top_reply)` so noisy
        # observations (50 Hz) NEVER flip `_choose_clearance_yaw` or jitter in free space!
        cached_key = getattr(self, "_off_turn_pred_key", None)
        if cached_key == pred_key and self._off_turn_parked_goal is not None:
            goal_tuple = self._off_turn_parked_goal
            flank_x, flank_y, z_flank = goal_tuple
            pred_yaw = self._off_turn_parked_yaw
            pred_grip = self._off_turn_parked_grip
        else:
            if active_pairs:
                # Multi-candidate softmax-weighted expected first-pick `(E[x], E[y])` across likely replies!
                sq_s = float(self.env_info.square_size)
                w_sum = 0.0
                ex_x = 0.0
                ex_y = 0.0
                for _opp_m, rep_m, w_c in active_pairs:
                    # First pick square is `rep_m.from_sq` (or victim `rep_m.to_sq` if capturing)
                    pick_sq = rep_m.from_sq
                    if obs.privileged is not None and obs.privileged.observed_grid[rep_m.to_sq] is not None:
                        pick_sq = rep_m.to_sq
                    pf, pr = square_to_file_rank(pick_sq)
                    ex_x += w_c * float((pf - 3.5) * sq_s)
                    ex_y += w_c * float((pr - 3.5) * sq_s)
                    w_sum += w_c
                piece_x = ex_x / max(w_sum, 1e-9)
                piece_y = ex_y / max(w_sum, 1e-9)
                top_rep = active_pairs[0][1]
                ff, fr = square_to_file_rank(top_rep.from_sq)
                tf, tr = square_to_file_rank(top_rep.to_sq)
                pred_yaw = 0.0 if abs(tf - ff) >= abs(tr - fr) else float(0.5 * np.pi)
                if obs.privileged is not None:
                    pred_piece = self._find_piece_on_square(top_rep.from_sq, obs.privileged)
                    if pred_piece is not None:
                        pred_grip = self._pre_grasp_cmd(pred_piece)
                        obs_near = self._build_obstacles(obs.privileged, exclude_names=[pred_piece.body_name])
                        pred_yaw = self._choose_clearance_yaw((piece_x, piece_y), obs_near, pred_yaw)
                # Prefer staying on the +X clock flank unless weighted probability mass strongly favors queenside (-X)
                x_switch = -0.035 if opp_lock_tag != "all" else -0.060
                flank_x = oa_right_flank_x if is_oa_flank else (-0.254 if piece_x < x_switch else 0.254)
                y_inner_lim = 0.006 if (self.opt_tier >= 2 and not is_oa_flank) else 0.068
                if self.color == Color.WHITE:
                    flank_y = float(np.clip(piece_y, -0.242, -y_inner_lim))
                else:
                    flank_y = float(np.clip(piece_y, y_inner_lim, 0.242))
            elif pred_mv is not None:
                ff, fr = square_to_file_rank(pred_mv.from_sq)
                tf, tr = square_to_file_rank(pred_mv.to_sq)
                piece_x = float((ff - 3.5) * self.env_info.square_size)
                piece_y = float((fr - 3.5) * self.env_info.square_size)
                pred_yaw = 0.0 if abs(tf - ff) >= abs(tr - fr) else float(0.5 * np.pi)
                if obs.privileged is not None:
                    pred_piece = self._find_piece_on_square(pred_mv.from_sq, obs.privileged)
                    if pred_piece is not None:
                        pred_grip = self._pre_grasp_cmd(pred_piece)
                        obs_near = self._build_obstacles(obs.privileged, exclude_names=[pred_piece.body_name])
                        pred_yaw = self._choose_clearance_yaw((piece_x, piece_y), obs_near, pred_yaw)
                flank_x = oa_right_flank_x if is_oa_flank else (-0.254 if piece_x < -0.055 else 0.254)
                y_inner_lim = 0.006 if (self.opt_tier >= 2 and not is_oa_flank) else 0.068
                if self.color == Color.WHITE:
                    flank_y = float(np.clip(piece_y, -0.242, -y_inner_lim))
                else:
                    flank_y = float(np.clip(piece_y, y_inner_lim, 0.242))
            else:
                flank_x = oa_right_flank_x if is_oa_flank else 0.254
                flank_y = y_sign * 0.155

            z_flank = 0.145 if is_oa_flank else (0.098 if self.opt_tier >= 5 else (0.090 if self.opt_tier >= 2 else 0.098))
            # Gen 3 (`opt_tier >= 3`): Front-edge (`±Y`) safe-zone pre-positioning!
            # When the expected next pick is on Ranks 1–3 (e.g. a1–h3 / a6–h8), parking right in front
            # of the board at `(front_x, y_sign * 0.252, 0.092)` is 4–18 cm closer than the `±X` side flanks!
            # On FANUC, respect its `|x| >= 0.155 m` elbow reach ring; on Agilus/Yaskawa, use the full front edge.
            if (
                self.opt_tier >= 3
                and not is_oa_flank
                and self.env_info.robot_type in ("fanuc", "agilus", "yaskawa")
                and (active_pairs or pred_mv is not None)
            ):
                front_y = y_sign * 0.252
                front_z = 0.098 if self.opt_tier >= 5 else 0.092
                if self.env_info.robot_type == "fanuc":
                    # Check both reachable front-edge wings `[0.158, 0.242]` and `[-0.242, -0.158]`
                    fx_pos = float(np.clip(piece_x, 0.158, 0.242))
                    fx_neg = float(np.clip(piece_x, -0.242, -0.158))
                    d_pos = float(np.hypot(piece_x - fx_pos, piece_y - front_y))
                    d_neg = float(np.hypot(piece_x - fx_neg, piece_y - front_y))
                    # Mild 2.2 cm bias toward `+X` (clock side) when un-locked to avoid needless bridge crossings
                    x_bias = 0.0 if opp_lock_tag != "all" else 0.022
                    front_x = fx_neg if (d_neg + x_bias < d_pos) else fx_pos
                else:
                    front_x = float(np.clip(piece_x, -0.235, 0.235))
                d_front = float(np.hypot(piece_x - front_x, piece_y - front_y))
                d_side = float(np.hypot(piece_x - flank_x, piece_y - flank_y))
                if d_front + 0.015 < d_side:
                    p_front_chk = np.array([front_x, front_y, front_z], dtype=np.float64)
                    q_front_chk = self._ik.solve_grasp_ik(
                        p_front_chk, seed_q=obs.proprio.qpos, desired_world_yaw=pred_yaw, tilt_rad=0.0
                    )
                    fk_front_chk, _ = self._ik.forward_kinematics(q_front_chk)
                    if (
                        float(np.linalg.norm(fk_front_chk - p_front_chk)) < 0.0035
                        and self._is_safe_off_turn_pos(fk_front_chk)
                    ):
                        flank_x = round(round(front_x / 0.020) * 0.020, 3)
                        if self.env_info.robot_type == "fanuc" and abs(flank_x) < 0.158:
                            flank_x = 0.160 if front_x >= 0.0 else -0.160
                        flank_y = front_y
                        z_flank = front_z

            goal_tuple = (
                round(flank_x, 3),
                round(flank_y, 3) if abs(flank_x) < 0.250 else round(round(flank_y / 0.025) * 0.025, 3),
                z_flank,
            )

            # Hysteresis & replan cap: during the SAME opponent turn, ignore minor (< 4.5 cm) centroid
            # drift as background candidates arrive and cap updates to <= 2 per turn (initial + hand-lock)
            # so off-turn motion stays silky-smooth with zero free-space jitter!
            prev_goal = self._off_turn_parked_goal
            same_turn_prev = (
                prev_goal is not None
                and cached_key is not None
                and cached_key[0] == turn_fen_key
            )
            if same_turn_prev and prev_goal is not None:
                dx_g = abs(goal_tuple[0] - prev_goal[0])
                dy_g = abs(goal_tuple[1] - prev_goal[1])
                replans_so_far = int(getattr(self, "_off_turn_replans_this_turn", 0))
                if replans_so_far >= 2 or (dx_g < 0.05 and dy_g < 0.045):
                    goal_tuple = prev_goal
                    flank_x, flank_y, z_flank = prev_goal
                    pred_yaw = self._off_turn_parked_yaw
                    pred_grip = self._off_turn_parked_grip
                    self._off_turn_pred_key = pred_key
                    cached_key = pred_key

        if (
            self._off_turn_parked_q is not None
            and cached_key == pred_key
            and self._off_turn_parked_goal == goal_tuple
        ):
            return RobotAction.joint_pos(self._off_turn_parked_q, gripper=self._off_turn_parked_grip)

        if self._off_turn_traj is None or cached_key != pred_key:
            self._off_turn_replans_this_turn = int(getattr(self, "_off_turn_replans_this_turn", 0)) + 1
            self._off_turn_parked_q = None
            self._off_turn_pred_key = pred_key
            self._off_turn_parked_goal = goal_tuple
            self._off_turn_parked_grip = pred_grip

            p_now = obs.proprio.ee_pos_world.copy()
            q_now = obs.proprio.qpos.copy()
            p_goal = np.array([flank_x, flank_y, z_flank], dtype=np.float64)

            cur_yaw_now = self._ik.extract_world_yaw(q_now) if is_oa_flank else self._extract_grasp_yaw(q_now)
            if is_oa_flank:
                # Choose 180-deg equivalent of `pred_yaw` closest to `cur_yaw_now`, and verify healthy wrist margins at `p_goal`
                # so OpenArm NEVER parks pegged against `j5 = ±90 deg` or twists 180 deg off-turn!
                d_y = float(np.arctan2(np.sin(pred_yaw - cur_yaw_now), np.cos(pred_yaw - cur_yaw_now)))
                if abs(d_y) > 0.5 * np.pi:
                    d_y = d_y - np.pi if d_y > 0.0 else d_y + np.pi
                cand_yaw = cur_yaw_now + d_y
                q_chk_pk = self._ik.solve_openarm_ik(p_goal, seed_q=q_now, desired_world_yaw=cand_yaw, tilt_rad=0.0)
                if abs(float(q_chk_pk[4])) > 1.22 or abs(float(q_chk_pk[5])) > 1.05:
                    cand_yaw = self._ik.choose_low_twist_openarm_yaw(p_goal, q_now, tilt_rad=0.0)
                pred_yaw = cand_yaw
            self._off_turn_parked_yaw = pred_yaw

            waypoints: List[np.ndarray] = [p_now]
            # For Black OpenArm finishing a `+X` clock press, park cleanly on the `+X` safe corner
            # (`(+0.268, +0.255, 0.215)`) instead of dragging its elbow across `f8`/`e8` behind Rank 8!
            if is_oa_flank and float(p_now[0]) >= 0.252 and flank_x < 0.0:
                p_goal = np.array([0.268, y_sign * 0.255, 0.215], dtype=np.float64)
                flank_x = 0.268
                flank_y = float(p_goal[1])
                z_flank = 0.215
                pred_yaw = self._ik.choose_low_twist_openarm_yaw(p_goal, q_now, tilt_rad=0.0)
                self._off_turn_parked_goal = (0.268, round(flank_y, 3), 0.215)
                self._off_turn_parked_yaw = pred_yaw
            goal_is_front = abs(flank_x) < 0.250 and abs(flank_y) >= 0.250
            now_is_front = abs(float(p_now[0])) < 0.250 and abs(float(p_now[1])) >= 0.250
            same_flank = (
                (not goal_is_front)
                and (
                    (flank_x > 0 and float(p_now[0]) >= 0.252)
                    or (flank_x < 0 and float(p_now[0]) <= -0.252)
                )
            )
            same_front_direct = (
                goal_is_front
                and now_is_front
                and (
                    self.env_info.robot_type != "fanuc"
                    or (flank_x * float(p_now[0]) > 0.0)
                )
            )
            side_to_same_front = (
                goal_is_front
                and (
                    (flank_x >= 0.0 and float(p_now[0]) >= 0.252)
                    or (flank_x <= 0.0 and float(p_now[0]) <= -0.252)
                )
            )
            front_to_same_side = (
                now_is_front
                and (not goal_is_front)
                and (
                    (flank_x > 0.0 and float(p_now[0]) >= 0.0)
                    or (flank_x < 0.0 and float(p_now[0]) <= 0.0)
                )
            )
            if same_flank:
                # Direct 10 cm glide along the same safe-zone flank (e.g. right from +X clock to +X flank crouch!)
                if float(p_now[2]) < 0.090:
                    waypoints.append(np.array([max(0.262, float(p_now[0])) if flank_x > 0 else min(-0.262, float(p_now[0])), float(p_now[1]), 0.118], dtype=np.float64))
                waypoints.append(p_goal)
            elif same_front_direct:
                # Direct slide along the safe `±Y` front edge (`|y| >= 0.252`)!
                waypoints.append(p_goal)
            elif side_to_same_front:
                # Route cleanly around the safe outer corner `(±0.268, y_sign*0.256)` — never cutting across h1/h2!
                cx_safe = max(0.268, float(p_now[0])) if float(p_now[0]) > 0.0 else min(-0.268, float(p_now[0]))
                if float(p_now[2]) < 0.090:
                    waypoints.append(np.array([cx_safe, float(p_now[1]), 0.108], dtype=np.float64))
                waypoints.append(np.array([0.268 if float(p_now[0]) > 0.0 else -0.268, y_sign * 0.256, 0.096], dtype=np.float64))
                waypoints.append(p_goal)
            elif front_to_same_side:
                # Route cleanly around the safe outer corner from front edge back onto same-side flank!
                waypoints.append(np.array([0.268 if flank_x > 0.0 else -0.268, y_sign * 0.256, 0.096], dtype=np.float64))
                waypoints.append(p_goal)
            else:
                # Safe outer-perimeter bridge outside board (`y_bridge = ±0.295, z_bridge = 0.242` clears FANUC's
                # inner elbow singularity with 0 mm FK drift so crossing to `-X` never aborts to the `+X` fallback!)
                y_bridge = y_sign * 0.295
                z_bridge = 0.242 if (self.opt_tier >= 2 and not is_oa_flank) else 0.255
                if abs(float(p_now[0])) >= 0.252:
                    sx = max(0.285, float(p_now[0])) if float(p_now[0]) > 0 else min(-0.285, float(p_now[0]))
                    waypoints.append(np.array([sx, y_bridge, z_bridge], dtype=np.float64))
                elif abs(float(p_now[1])) < 0.255:
                    waypoints.append(np.array([float(p_now[0]), y_bridge, z_bridge], dtype=np.float64))
                else:
                    waypoints.append(np.array([float(p_now[0]), y_bridge, z_bridge], dtype=np.float64))
                gx_corner = flank_x if goal_is_front else (0.268 if flank_x > 0 else -0.268)
                waypoints.append(np.array([gx_corner, y_bridge, z_bridge], dtype=np.float64))
                waypoints.append(p_goal)

            pts: List[np.ndarray] = []
            for seg_i in range(len(waypoints) - 1):
                w0, w1 = waypoints[seg_i], waypoints[seg_i + 1]
                n_seg = max(6, int(np.ceil(float(np.linalg.norm(w1 - w0)) / 0.025)) + 1)
                alphas = np.linspace(0.0, 1.0, n_seg)
                for a in (alphas[1:] if pts else alphas):
                    pts.append((1.0 - a) * w0 + a * w1)

            cart_arr = np.stack(pts, axis=0)
            q_list: List[np.ndarray] = []
            q_s = q_now.copy()
            n_k = len(cart_arr)
            all_safe = True
            ramp_start = max(1, (n_k * 2) // 5)
            # For non-OpenArm arms, keep wrist relaxed (`Δj6 = 0`) while gliding to the off-turn crouch
            # so the gripper NEVER twirls pointlessly while waiting for the opponent!
            for idx_k, pt in enumerate(cart_arr):
                if is_oa_flank and not same_flank:
                    # Smoothly let OpenArm's wrist track low-twist azimuth around the Rank-8 outer perimeter bridge
                    yaw_k = self._ik.choose_low_twist_openarm_yaw(pt, q_s, tilt_rad=0.0)
                    q_cand = self._ik.solve_grasp_ik(pt, seed_q=q_s, desired_world_yaw=yaw_k, tilt_rad=0.0)
                elif is_oa_flank:
                    if idx_k <= ramp_start:
                        yaw_k = cur_yaw_now
                    else:
                        a_y = float(idx_k - ramp_start) / float(max(1, n_k - 1 - ramp_start))
                        yaw_k = (1.0 - a_y) * cur_yaw_now + a_y * pred_yaw
                    q_cand = self._ik.solve_grasp_ik(pt, seed_q=q_s, desired_world_yaw=yaw_k, tilt_rad=0.0)
                else:
                    q_cand = self._ik.solve_grasp_ik(pt, seed_q=q_s, desired_world_yaw=cur_yaw_now, tilt_rad=0.0)
                    if self.env_info.robot_type in ("fanuc", "agilus", "yaskawa") and self.env_info.ee_type in ("finray", "robotiq", "parallel_jaw"):
                        # Hold J6 steady at `q_now[-1]` (zero off-turn gripper spin!)
                        q_cand[-1] = float(q_now[-1])
                fk_cand, _ = self._ik.forward_kinematics(q_cand)
                # Verify every knot strictly respects the safe-zone perimeter (except initial retraction out if started inside)
                if idx_k >= 2 and not self._is_safe_off_turn_pos(fk_cand):
                    all_safe = False
                    break
                q_s = q_cand
                q_list.append(q_s)

            if not all_safe or len(q_list) < 3:
                # Ultra-safe fallback directly to `+X` flank corner `(0.268, y_sign*0.245, 0.160)` — never sweeps over pieces!
                p_fb = np.array([0.268, y_sign * 0.245, 0.160], dtype=np.float64)
                fb_yaw = self._ik.choose_low_twist_openarm_yaw(p_fb, q_now) if is_oa_flank else cur_yaw_now
                q_fb = self._ik.solve_grasp_ik(p_fb, seed_q=q_now, desired_world_yaw=fb_yaw, tilt_rad=0.0)
                fk_fb, _ = self._ik.forward_kinematics(q_fb)
                if not self._is_safe_off_turn_pos(fk_fb):
                    q_fb = q_now.copy()
                self._off_turn_parked_q = q_fb
                self._off_turn_traj = None
                return RobotAction.joint_pos(q_fb, gripper=self._off_turn_parked_grip)
            else:
                if not is_oa_flank and q_list:
                    self._off_turn_parked_yaw = self._extract_grasp_yaw(q_list[-1])
                self._off_turn_traj = solve_topp(
                    q_path=np.stack(q_list, axis=0),
                    cart_path=cart_arr,
                    v_max=self._v_max * (1.00 if (self.opt_tier >= 2 and not is_oa_flank) else 0.95),
                    a_max=self._a_max * (0.98 if (self.opt_tier >= 2 and not is_oa_flank) else 0.88),
                    dt=self.env_info.control_dt,
                )
                self._off_turn_idx = 1 if len(self._off_turn_traj.q) > 1 else 0

        tr = self._off_turn_traj
        idx = min(self._off_turn_idx, len(tr.q) - 1)
        self._off_turn_idx += 1

        # Double-check interpolated spline sample FK so cubic joint-space overshoot can NEVER trigger an off-turn penalty!
        q_step = tr.q[idx]
        fk_step, _ = self._ik.forward_kinematics(q_step)
        if not self._is_safe_off_turn_pos(fk_step):
            cur_ee = obs.proprio.ee_pos_world
            # Only allow if moving strictly outward away from board center
            if max(abs(float(fk_step[0])), abs(float(fk_step[1]))) <= max(abs(float(cur_ee[0])), abs(float(cur_ee[1]))):
                return RobotAction.hold(gripper=self._off_turn_parked_grip)

        if self._off_turn_idx >= len(tr.q):
            self._off_turn_parked_q = tr.q[-1].copy()
            self._off_turn_traj = None
            if self._path_ctrl is not None:
                return self._path_ctrl.hold_pose(
                    self._off_turn_parked_q, obs.proprio.qpos, obs.proprio.qvel, gripper=self._off_turn_parked_grip
                )
            return RobotAction.joint_pos(self._off_turn_parked_q, gripper=self._off_turn_parked_grip)

        if self._path_ctrl is not None:
            tau_ff = self._ik.compute_inverse_dynamics(obs.proprio.qpos, obs.proprio.qvel, tr.qdd[idx] * 0.85)
            return RobotAction.joint_impedance(
                q_des=q_step,
                qd_des=tr.qd[idx],
                tau_ff=tau_ff,
                kp=self._path_ctrl.kp_nom * self._path_ctrl.base_kp_scale,
                kv=self._path_ctrl.kv_nom * self._path_ctrl.base_kv_scale,
                gripper=self._off_turn_parked_grip,
            )
        return RobotAction.joint_pos(q_step, gripper=self._off_turn_parked_grip)

    def on_obs(self, obs: Observation) -> None:
        self._latest_obs = obs
        if obs.privileged is not None:
            hlen = len(obs.privileged.move_history_uci)
            if hlen == 0 or hlen < self._last_hist_len:
                self._initial_game_fen = obs.privileged.turn_start_fen
                self._last_hist_len = hlen

        if not obs.is_my_turn:
            if obs.privileged is not None:
                self._ponderer.update_opponent_turn(
                    obs.privileged.turn_start_fen,
                    self.color,
                    obs.clock.time_left(self.color),
                    initial_fen=self._initial_game_fen,
                    move_history_uci=obs.privileged.move_history_uci,
                )
            self._phases.clear()
            self._active_phase = None
            self._current_turn_fen = None
            self._planned_move = None
            return

        self._ponderer.pause_for_own_turn()
        self._off_turn_traj = None
        self._off_turn_parked_q = None
        self._off_turn_parked_goal = None
        self._off_turn_pred_key = None

        if obs.privileged is not None:
            if self._current_turn_fen != obs.privileged.turn_start_fen:
                self._tactile_aborts = 0
                self._last_gripped_opening_m = 0.0
                self._plan_turn(obs)
            elif self._active_phase is None and not self._phases:
                self._plan_recovery(obs)

    def _can_use_rl_contact_recover(
        self,
        piece: PieceStateObs,
        dest_xyz_base: np.ndarray,
        priv: PrivilegedBoardObs,
    ) -> bool:
        """Check if our 10 Hz env-aware contact RL policy applies to this fallen board piece."""
        if self._rl_recover_policy is None or self.env_info is None:
            return False
        if piece.body_name.startswith("est_"):
            return False
        if abs(float(piece.pos[0])) > 0.215 or abs(float(piece.pos[1])) > 0.215:
            return False
        if float(piece.pos[2]) < float(priv.board_top_z) - 0.005:
            return False
        if abs(float(dest_xyz_base[0])) > 0.215 or abs(float(dest_xyz_base[1])) > 0.215:
            return False
        # Retry 1 uses closed-loop env-aware contact RL; if a rare edge case still needs retry 2, fall back cleanly!
        tries = int(self._recovery_piece_tries.get(piece.body_name, 1))
        return tries <= 1

    def _append_rl_contact_recovery(
        self,
        phases: List[_ActionPhase],
        cur_pos: np.ndarray,
        cur_q: np.ndarray,
        piece: PieceStateObs,
        dest_xyz_base: np.ndarray,
        priv: PrivilegedBoardObs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Queue a clean high-arc hover over the fallen piece followed by closed-loop 10 Hz contact RL."""
        assert self._ik is not None and self.env_info is not None
        import mujoco

        rm = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rm, np.asarray(piece.quat, dtype=np.float64))
        up_w = rm.reshape(3, 3)[:, 2]
        mid = np.asarray(piece.pos, dtype=np.float64) + (0.44 * float(piece.height)) * up_w
        p_hover = np.array(
            [
                float(np.clip(mid[0], -0.21, 0.21)),
                float(np.clip(mid[1], -0.21, 0.21)),
                float(priv.board_top_z) + 0.118,
            ],
            dtype=np.float64,
        )
        all_obs = self._build_obstacles(priv, exclude_names=[piece.body_name])
        cur_yaw = self._extract_grasp_yaw(cur_q)
        # Pre-align hover yaw perpendicular to the fallen piece's barrel (saves ~600 ms of mid-air spin!)
        ax_xy = up_w[:2]
        if float(np.linalg.norm(ax_xy)) > 0.15:
            ax_y = float(np.arctan2(ax_xy[1], ax_xy[0]))
            align_w_yaw = float(np.arctan2(np.sin(ax_y + 0.5 * np.pi), np.cos(ax_y + 0.5 * np.pi)))
            base_off = float(self.env_info.base_yaw - 0.5 * np.pi)
            hov_end_yaw = float(np.arctan2(np.sin(align_w_yaw - base_off), np.cos(align_w_yaw - base_off)))
        else:
            hov_end_yaw = 0.0
        tr_hov = plan_fastest_3d_arch(
            ik=self._ik,
            p_start=cur_pos,
            p_end=p_hover,
            seed_q=cur_q,
            obstacles=all_obs,
            v_max=self._v_max * 0.90,
            a_max=self._a_max * 0.85,
            dt=self.env_info.control_dt,
            start_yaw=cur_yaw,
            end_yaw=hov_end_yaw,
            min_arch_lift=0.015,
            try_lateral_bypasses=False,
            n_grid=13,
        )
        phases.append(
            _ActionPhase(
                kind="traj",
                gripper=0.0,
                traj=tr_hov,
                target_pos=p_hover,
                target_yaw=hov_end_yaw,
                pos_tol_xy=0.012,
                pos_tol_z=0.012,
                max_settle_steps=2,
            )
        )
        from chessbench.rl.contact_recovery_env import choose_rl_stand_target

        # Build live neighbor list to route tightly walled-in Rank-1/2 destinations to an open interior staging square!
        nbrs_hov = []
        for p_n in priv.pieces:
            if p_n.is_off_board or p_n.body_name == piece.body_name:
                continue
            rm_n = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rm_n, np.asarray(p_n.quat, dtype=np.float64))
            nt_n = float(np.arccos(np.clip(rm_n.reshape(3, 3)[2, 2], -1.0, 1.0)))
            nbrs_hov.append((np.asarray(p_n.pos, dtype=np.float64), float(p_n.height), max(float(p_n.radius), float(p_n.crown_radius)), nt_n))
        active_dest_xy, _is_staged_rl = choose_rl_stand_target(
            (float(dest_xyz_base[0]), float(dest_xyz_base[1])),
            (float(piece.pos[0]), float(piece.pos[1])),
            nbrs_hov,
            float(self.env_info.base_yaw),
        )
        rl_dest_xyz = np.array([active_dest_xy[0], active_dest_xy[1], float(dest_xyz_base[2])], dtype=np.float64)
        phases.append(
            _ActionPhase(
                kind="rl_contact_recover",
                gripper=0.0,
                target_pos=rl_dest_xyz,
                track_piece_name=piece.body_name,
            )
        )
        # Re-scan live board immediately after RL finishes so we punch the clock or fix any remaining piece!
        self._staged_needs_replan = True
        return p_hover, tr_hov.q[-1].copy()

    def _step_rl_contact_recover(self, ph: _ActionPhase, obs: Observation) -> Optional[RobotAction]:
        """Run one 50 Hz tick of our 10 Hz env-aware contact RL policy (returns None when phase finishes)."""
        assert self._ik is not None and self.env_info is not None and obs.proprio is not None
        if obs.privileged is None or self._rl_recover_policy is None or ph.track_piece_name is None or ph.target_pos is None:
            return None
        priv = obs.privileged
        tgt = next((p for p in priv.pieces if p.body_name == ph.track_piece_name), None)
        if tgt is None or tgt.is_off_board:
            return None

        import mujoco
        from chessbench.rl.contact_recovery_env import (
            ContactRecoveryPolicy,
            base_vec_to_world,
            build_contact_recovery_obs,
            compute_recovery_reference_action,
            world_vec_to_base,
        )

        st = self._rl_rec_state
        if st is None:
            ee0 = obs.proprio.ee_pos_world.copy()
            yaw0 = float(self._ik.extract_world_yaw(obs.proprio.qpos))
            st = {
                "ee_ref_pos": ee0.copy(),
                "ee_ref_yaw": yaw0,
                "ee_ref_tilt": 0.0,
                "ee_tgt_yaw": yaw0,
                "ee_tgt_tilt": 0.0,
                "prev_ee_pos": ee0.copy(),
                "prev_tgt_quat": np.asarray(tgt.quat, dtype=np.float64).copy(),
                "q_cmd_prev": obs.proprio.qpos.copy(),
                "res_raw": np.zeros(ContactRecoveryPolicy.ACT_DIM, dtype=np.float64),
                "res_filt": np.zeros(ContactRecoveryPolicy.ACT_DIM, dtype=np.float64),
                "grip_cmd": 0.0,
                "release_latch": 0,
                "settled_streak": 0,
                "step_i": 0,
            }
            self._rl_rec_state = st

        prop = obs.proprio
        dt = float(self.env_info.control_dt)
        base_yaw = float(self.env_info.base_yaw)
        board_top_z = float(priv.board_top_z)
        dest_xy = (float(ph.target_pos[0]), float(ph.target_pos[1]))

        rm = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rm, np.asarray(tgt.quat, dtype=np.float64))
        t_up = rm.reshape(3, 3)[:, 2]
        t_tilt = float(np.arccos(np.clip(t_up[2], -1.0, 1.0)))
        t_pos = np.asarray(tgt.pos, dtype=np.float64)
        t_lv = np.asarray(tgt.lin_vel, dtype=np.float64)
        q_cur = np.asarray(tgt.quat, dtype=np.float64)
        q_prv = st["prev_tgt_quat"]
        q_conj = np.array([q_prv[0], -q_prv[1], -q_prv[2], -q_prv[3]], dtype=np.float64)
        dq = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(dq, q_cur, q_conj)
        if dq[0] < 0.0:
            dq = -dq
        t_av = np.clip((2.0 / max(dt, 1e-4)) * dq[1:], -15.0, 15.0)
        st["prev_tgt_quat"] = q_cur.copy()
        t_com = t_pos + 0.48 * float(tgt.height) * t_up
        dist_dest = float(np.hypot(t_pos[0] - dest_xy[0], t_pos[1] - dest_xy[1]))
        z_abv = max(0.0, float(t_pos[2]) - board_top_z)
        ee_now = prop.ee_pos_world.copy()
        ee_vel = (ee_now - st["prev_ee_pos"]) / max(dt, 1e-4)
        lp = float(prop.left_pad_force_n)
        rp = float(prop.right_pad_force_n)

        # Clean termination: require 3 consecutive settled upright ticks (never exit mid-tip!), or 150 ticks max
        ee_clear = (float(ee_now[2]) > board_top_z + float(tgt.height) + 0.015) or (
            float(np.linalg.norm(ee_now - t_com)) > 0.058
        )
        ok_now = (
            t_tilt < 0.25
            and dist_dest < 0.018
            and z_abv < 0.008
            and float(np.linalg.norm(t_lv)) < 0.11
            and lp < 0.20
            and rp < 0.20
            and ee_clear
        )
        st["settled_streak"] = (st["settled_streak"] + 1) if ok_now else 0
        # Clean termination: require 3 consecutive settled upright ticks (never exit mid-tip!), or 165 ticks max.
        # Safe timeout handoff: if we hit 165 ticks while still holding the piece aloft, gently set it down first!
        if st["step_i"] >= 165 and (lp + rp) > 0.45 and float(ee_now[2]) > board_top_z + 0.055 and st["step_i"] < 190:
            p_set = np.array([float(ee_now[0]), float(ee_now[1]), max(board_top_z + 0.032, float(ee_now[2]) - 0.008)], dtype=np.float64)
            q_s = self._ik.solve_grasp_ik(p_set, seed_q=st["q_cmd_prev"], desired_world_yaw=st["ee_tgt_yaw"], tilt_rad=abs(st["ee_tgt_tilt"]), tilt_azimuth_world=st["ee_tgt_yaw"] - 0.5 * np.pi)
            st["q_cmd_prev"] = q_s.copy()
            st["step_i"] += 1
            return RobotAction.joint_pos(q_s, gripper=1.0 if float(ee_now[2]) > board_top_z + 0.042 else 0.0)
        if st["step_i"] >= 165 or st["settled_streak"] >= 3:
            self._rl_rec_state = None
            return None

        # Gather live neighbor obstacles in shared training format `(pos_xyz, height, crown_radius, tilt_rad)`
        nbrs = []
        for p in priv.pieces:
            if p.is_off_board or p.body_name == tgt.body_name:
                continue
            rm_n = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(rm_n, np.asarray(p.quat, dtype=np.float64))
            ntilt = float(np.arccos(np.clip(rm_n.reshape(3, 3)[2, 2], -1.0, 1.0)))
            nr = max(float(p.radius), float(p.crown_radius))
            nbrs.append((np.asarray(p.pos, dtype=np.float64), float(p.height), nr, ntilt))

        # Query 10 Hz env-aware contact RL policy every `RL_SUBSTEPS = 5` ticks (~15 us pure NumPy)
        if st["step_i"] % ContactRecoveryPolicy.RL_SUBSTEPS == 0:
            obs_72 = build_contact_recovery_obs(
                ee_pos_world=ee_now,
                ee_vel_world=ee_vel,
                ee_yaw_world=st["ee_tgt_yaw"],
                ee_tilt_rad=st["ee_tgt_tilt"],
                gripper_opening_m=float(prop.gripper_opening_m),
                gripper_cmd=st["grip_cmd"],
                wrist_force_world=prop.wrist_force_world,
                wrist_torque_world=prop.wrist_torque_world,
                peak_wrist_force_n=float(prop.peak_wrist_force_n),
                left_pad_force_n=lp,
                right_pad_force_n=rp,
                pad_shear_force_n=float(prop.pad_shear_force_n),
                tgt_base_pos_world=t_pos,
                tgt_quat_world=np.asarray(tgt.quat, dtype=np.float64),
                tgt_lin_vel_world=t_lv,
                tgt_ang_vel_world=t_av,
                tgt_radius=float(tgt.radius),
                tgt_height=float(tgt.height),
                tgt_asymmetric_snout=bool(tgt.asymmetric_snout),
                dest_xy_world=dest_xy,
                board_top_z=board_top_z,
                neighbors=nbrs,
                prev_act=st["res_filt"],
                step_frac=st["step_i"] / 165.0,
                base_yaw=base_yaw,
            )
            st["res_raw"] = np.clip(self._rl_recover_policy.act(obs_72), -1.0, 1.0)

        alpha_r = ContactRecoveryPolicy.RES_ALPHA
        st["res_filt"] = (1.0 - alpha_r) * st["res_filt"] + alpha_r * st["res_raw"]
        st["prev_ee_pos"] = ee_now.copy()

        # Zero-drag latched release countdown matching FastContactRecoveryEnv bit-for-bit
        z_rel_thr = 0.0065 if abs(st["ee_tgt_tilt"]) > 0.30 else 0.0085
        touchdown_ft = (z_abv < 0.011 and float(prop.wrist_force_world[2]) > 2.5)
        if (
            st["release_latch"] == 0
            and t_tilt < 0.30
            and dist_dest < 0.022
            and (z_abv < z_rel_thr or touchdown_ft)
            and float(np.linalg.norm(t_lv)) < 0.24
        ):
            st["release_latch"] = 24
        elif st["release_latch"] > 0:
            st["release_latch"] -= 1

        max_ref_tilt = 1.44 if self.env_info.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id") else 1.48
        avoid_inner = self.env_info.robot_type in ("agilus", "kuka_agilus")
        u_ref = compute_recovery_reference_action(
            ee_pos_world=ee_now,
            ee_yaw_world=st["ee_tgt_yaw"],
            ee_tilt_rad=st["ee_tgt_tilt"],
            left_pad_force_n=0.0 if st["release_latch"] > 0 else lp,
            right_pad_force_n=0.0 if st["release_latch"] > 0 else rp,
            tgt_base_pos_world=t_pos,
            tgt_quat_world=np.asarray(tgt.quat, dtype=np.float64),
            tgt_lin_vel_world=t_lv,
            tgt_height=float(tgt.height),
            tgt_radius=float(tgt.radius),
            dest_xy_world=dest_xy,
            board_top_z=board_top_z,
            base_yaw=base_yaw,
            neighbors=nbrs,
            max_ref_tilt=max_ref_tilt,
            avoid_inner_back=avoid_inner,
        )
        if st["release_latch"] > 0:
            if st["release_latch"] > 20:
                v_rel_b = np.zeros(3, dtype=np.float64)
            elif abs(st["ee_tgt_tilt"]) > 0.30:
                if st["release_latch"] > 10:
                    az_t = st["ee_tgt_yaw"] - 0.5 * np.pi if st["ee_tgt_tilt"] >= 0 else st["ee_tgt_yaw"] + 0.5 * np.pi
                    tz_xy = np.array([np.cos(az_t), np.sin(az_t), 0.0], dtype=np.float64)
                    v_rel_b = world_vec_to_base(-0.38 * tz_xy + np.array([0.0, 0.0, 0.03]), base_yaw)
                else:
                    v_rel_b = np.array([0.0, 0.0, 0.38], dtype=np.float64)
            else:
                v_rel_b = np.array([0.0, 0.0, 0.40], dtype=np.float64)
            u_ref = np.array(
                [
                    np.clip(v_rel_b[0] / ContactRecoveryPolicy.VEL_XY_MAX, -1.0, 1.0),
                    np.clip(v_rel_b[1] / ContactRecoveryPolicy.VEL_XY_MAX, -1.0, 1.0),
                    np.clip(v_rel_b[2] / ContactRecoveryPolicy.VEL_Z_MAX, -1.0, 1.0),
                    0.0,
                    0.0,
                    -1.0,
                ],
                dtype=np.float64,
            )

        u_cmd = np.clip(u_ref + ContactRecoveryPolicy.RES_SCALE * st["res_filt"], -1.0, 1.0)
        if st["release_latch"] > 20:
            u_cmd[5] = min(u_cmd[5], -0.5)
        v_cmd_b = np.array(
            [
                ContactRecoveryPolicy.VEL_XY_MAX * u_cmd[0],
                ContactRecoveryPolicy.VEL_XY_MAX * u_cmd[1],
                ContactRecoveryPolicy.VEL_Z_MAX * u_cmd[2],
            ],
            dtype=np.float64,
        )
        cand_pos = st["ee_ref_pos"] + base_vec_to_world(v_cmd_b, base_yaw) * dt
        cand_pos[0] = float(np.clip(cand_pos[0], -0.26, 0.26))
        cand_pos[1] = float(np.clip(cand_pos[1], -0.26, 0.26))
        z_min_c = (board_top_z + 0.008) if (abs(cand_pos[0]) <= 0.222 and abs(cand_pos[1]) <= 0.222) else 0.012
        cand_pos[2] = float(np.clip(cand_pos[2], z_min_c, board_top_z + 0.195))
        lead = cand_pos - ee_now
        ln = float(np.linalg.norm(lead))
        if ln > 0.032:
            cand_pos = ee_now + lead * (0.032 / ln)
        cmd_yaw = float(
            np.arctan2(
                np.sin(st["ee_tgt_yaw"] + ContactRecoveryPolicy.WYAW_MAX * u_cmd[3] * dt),
                np.cos(st["ee_tgt_yaw"] + ContactRecoveryPolicy.WYAW_MAX * u_cmd[3] * dt),
            )
        )
        cmd_tilt = float(
            np.clip(
                st["ee_tgt_tilt"] + ContactRecoveryPolicy.WPITCH_MAX * u_cmd[4] * dt,
                -ContactRecoveryPolicy.TILT_MAX,
                ContactRecoveryPolicy.TILT_MAX,
            )
        )
        grip_cmd = float(np.clip(0.5 * (u_cmd[5] + 1.0), 0.0, 1.0))
        st["ee_ref_pos"] = cand_pos.copy()
        st["ee_ref_yaw"] = cmd_yaw
        st["ee_ref_tilt"] = cmd_tilt
        st["ee_tgt_yaw"] = cmd_yaw
        st["ee_tgt_tilt"] = cmd_tilt
        st["grip_cmd"] = grip_cmd

        # Always pass `eff_az` (never None) so White (+pi/2) and Black (-pi/2) share identical SE(3) frames!
        tilt_az = cmd_yaw - 0.5 * np.pi
        eff_az = tilt_az if cmd_tilt >= 0 else tilt_az + np.pi
        if self.env_info.robot_type in ("agilus", "kuka_agilus"):
            q_des = self._ik.solve_analytical_agilus(
                cand_pos,
                seed_q=st["q_cmd_prev"],
                desired_world_yaw=cmd_yaw,
                tilt_rad=abs(cmd_tilt),
                tilt_azimuth_world=eff_az,
            )
        else:
            q_des = self._ik.solve_analytical_fanuc(
                cand_pos,
                seed_q=st["q_cmd_prev"],
                desired_world_yaw=cmd_yaw,
                tilt_rad=abs(cmd_tilt),
                tilt_azimuth_world=eff_az,
            )
        dq_step = np.clip(q_des - st["q_cmd_prev"], -0.12, 0.12)
        q_des = st["q_cmd_prev"] + dq_step
        qd_des = dq_step / max(dt, 1e-4)
        st["q_cmd_prev"] = q_des.copy()
        st["step_i"] += 1
        return RobotAction.joint_impedance(
            q_des,
            qd_des,
            kp=self._kp,
            kv=self._kv * 1.15,
            gripper=grip_cmd,
            aux_gripper=1.0,
        )

    def _maybe_refine_pick_from_wrist(self, obs: Observation, ph: _ActionPhase) -> None:
        """Optional subclass hook for eye-in-hand wrist-camera visual fine-tuning during vertical approach."""
        return

    def get_action(self) -> RobotAction:
        obs = self._latest_obs
        if obs is None or self._ik is None or self.env_info is None or obs.proprio is None:
            return RobotAction.hold()

        if not obs.is_my_turn:
            if self._path_ctrl is not None:
                self._path_ctrl.reset()
            return self._plan_or_step_off_turn(obs)

        # Zero-idle phase chaining: immediately advance into the next phase when a normal trajectory
        # finishes cleanly settled (and skip redundant `t=0` knot `k=0` on upright moves when already at
        # `tr.q[0]`), while preserving full conservative settling on steep SE(3) fallen-piece uprighting!
        is_recovery_active = bool(self._recovery_attempts > 0 or self._staged_needs_replan or self._in_recovery_mode)
        for _ in range(4):
            if self._active_phase is None:
                if not self._phases:
                    return RobotAction.hold()
                self._active_phase = self._phases.popleft()
                self._settle_idx = 0
                self._dwell_idx = 0
                self._dwell_recentered = False
                self._carry_zero_pad_ticks = 0
                can_skip_k0 = (
                    (not is_recovery_active)
                    and self.env_info.robot_type != "openarm"
                    and self._active_phase.kind != "dwell"
                    and abs(float(self._active_phase.target_tilt)) < 0.20
                    and self._active_phase.traj is not None
                    and len(self._active_phase.traj.q) > 1
                    and float(np.max(np.abs(self._active_phase.traj.q[0] - obs.proprio.qpos))) < 0.05
                )
                self._traj_idx = 1 if can_skip_k0 else 0
                self._path_done = False
                self._rl_rec_state = None
                if self._path_ctrl is not None and self._active_phase.traj is not None:
                    self._path_ctrl.start_trajectory(self._active_phase.traj, obs.proprio.qpos, skip_t0=can_skip_k0)

            ph = self._active_phase
            if ph.kind == "rl_contact_recover":
                rl_act = self._step_rl_contact_recover(ph, obs)
                if rl_act is not None:
                    return rl_act
                self._active_phase = None
                self._rl_rec_state = None
                continue
            # Pre-clock live verification gate: wait until the gripper has vertically unstraddled clear of the
            # just-placed piece (`ee_z >= unstraddle_z - 0.010`) before aborting for live recovery!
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
                continue

            # Closed-loop in-flight target-drift re-aiming during recovery approach:
            # While the arm is still above the board (`ee_z > board_top_z + 0.048`), if the target fallen
            # piece rolled/shifted > 1.5 cm from the pose we planned for, abort the stale approach immediately
            # and re-plan cleanly to its live coordinates instead of grabbing empty air!
            if (
                ph.kind == "traj"
                and ph.track_piece_name is not None
                and ph.track_target_xy is not None
                and (not ph.track_piece_name.startswith("est_"))
                and obs.privileged is not None
                and self._recovery_drift_replans < 1
                and self._traj_idx >= 3
                and float(obs.proprio.ee_pos_world[2]) > float(obs.privileged.board_top_z) + 0.055
            ):
                live_p = next((p for p in obs.privileged.pieces if p.body_name == ph.track_piece_name), None)
                if live_p is not None:
                    drift = float(
                        np.hypot(
                            float(live_p.pos[0]) - ph.track_target_xy[0],
                            float(live_p.pos[1]) - ph.track_target_xy[1],
                        )
                    )
                    if drift > 0.024:
                        self._recovery_drift_replans += 1
                        self._active_phase = None
                        self._phases.clear()
                        self._staged_needs_replan = True
                        self._plan_recovery(obs)
                        if not self._phases:
                            return RobotAction.hold()
                        continue

            # Proprioceptive in-flight grasp verification during recovery liftoff/upright carry
            # (works identically for GT, Noisy, AND zero-GT RGB-D!): once fingers have finished closing
            # (`_traj_idx >= 6`), if physical jaw aperture collapsed onto empty air (`< 2.8 mm`) while still
            # far from touchdown (`> 25 mm`), immediately abort the empty sequence and re-plan!
            if (
                ph.kind == "traj"
                and ph.verify_grasp
                and self.env_info.ee_type != "suction"
                and self._traj_idx >= 6
                and (
                    ph.target_pos is None
                    or float(np.linalg.norm(obs.proprio.ee_pos_world - ph.target_pos)) > 0.025
                )
                and (
                    float(obs.proprio.gripper_opening_m) < 0.0028
                    or (
                        is_recovery_active
                        and self._traj_idx >= 8
                        and float(obs.proprio.gripper_opening_m) < 0.0045
                        and float(obs.proprio.left_pad_force_n) < 0.14
                        and float(obs.proprio.right_pad_force_n) < 0.14
                    )
                )
            ):
                self._active_phase = None
                self._phases.clear()
                self._staged_needs_replan = False
                p_now = obs.proprio.ee_pos_world.copy()
                p_lift = np.array([p_now[0], p_now[1], max(float(p_now[2]) + 0.045, 0.120)], dtype=np.float64)
                tr_ab = plan_fastest_3d_arch(
                    ik=self._ik,
                    p_start=p_now,
                    p_end=p_lift,
                    seed_q=obs.proprio.qpos,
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
                continue

            aux_cmd = 1.0 if ph.aux_gripper is None else ph.aux_gripper
            use_tactile = bool(self.tactile_control and self.env_info.ee_type not in ("suction", "dual_grip"))

            # Event-driven F/T & tactile reflexes during active trajectories:
            #   1. In-carry slip/drop detection (strictly on `ph.verify_grasp` piece-carry phases!): if BOTH pads
            #      drop to ~0 N mid-carry for 3+ ticks AND jaws collapsed (or 4 ticks zero force), abort & lift!
            #   2. Empty-approach crown-graze / hard-obstacle reflex: if peak wrist F/T spikes unexpectedly
            #      (> 4.2 N normal, > 14 N during recovery) while far from target, immediately lift vertically
            #      preserving current gripper width (never snapping wider into a neighbor while lifting!).
            if use_tactile and ph.kind == "traj" and ph.traj is not None:
                lp = float(obs.proprio.left_pad_force_n)
                rp = float(obs.proprio.right_pad_force_n)
                opening_m = float(obs.proprio.gripper_opening_m)
                is_carrying = (
                    ph.verify_grasp
                    and ph.gripper >= 0.85
                    and not (
                        ph.end_gripper_override is not None
                        and ph.end_gripper_ticks > 0
                        and self._traj_idx >= len(ph.traj.q) - ph.end_gripper_ticks - 1
                    )
                )
                if is_carrying and self._traj_idx >= 5 and self._tactile_aborts < 2:
                    if lp >= 0.45 and rp >= 0.45 and opening_m >= 0.005:
                        self._last_gripped_opening_m = opening_m
                    if lp < 0.18 and rp < 0.18 and opening_m < 0.005:
                        self._carry_zero_pad_ticks += 1
                    else:
                        self._carry_zero_pad_ticks = 0
                    if self._carry_zero_pad_ticks >= 4 and opening_m < 0.005:
                        self._tactile_aborts += 1
                        self._active_phase = None
                        self._phases.clear()
                        self._staged_needs_replan = False
                        p_now = obs.proprio.ee_pos_world.copy()
                        p_lift = np.array([p_now[0], p_now[1], max(float(p_now[2]) + 0.042, 0.125)], dtype=np.float64)
                        tr_ab = plan_fastest_3d_arch(
                            ik=self._ik,
                            p_start=p_now,
                            p_end=p_lift,
                            seed_q=obs.proprio.qpos,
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
                        continue
                elif (
                    ph.gripper <= 0.50
                    and ph.target_pos is not None
                    and self._traj_idx >= 3
                    and self._tactile_aborts < 2
                ):
                    f_thresh = 14.0 if is_recovery_active else 4.2
                    d_thresh = 0.025 if is_recovery_active else 0.018
                    z_floor = (float(obs.privileged.board_top_z) + (0.040 if is_recovery_active else 0.024)) if obs.privileged is not None else 0.044
                    if (
                        float(obs.proprio.peak_wrist_force_n) > f_thresh
                        and float(obs.proprio.ee_pos_world[2]) > z_floor
                        and float(np.linalg.norm(obs.proprio.ee_pos_world - ph.target_pos)) > d_thresh
                    ):
                        self._tactile_aborts += 1
                        self._active_phase = None
                        self._phases.clear()
                        self._staged_needs_replan = False
                        p_now = obs.proprio.ee_pos_world.copy()
                        p_lift = np.array([p_now[0], p_now[1], max(float(p_now[2]) + 0.038, 0.140)], dtype=np.float64)
                        tr_ab = plan_fastest_3d_arch(
                            ik=self._ik,
                            p_start=p_now,
                            p_end=p_lift,
                            seed_q=obs.proprio.qpos,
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
                                gripper=ph.gripper,
                                traj=tr_ab,
                                target_pos=p_lift,
                                pos_tol_xy=0.015,
                                pos_tol_z=0.015,
                                max_settle_steps=1,
                            )
                        )
                        continue

            if ph.kind == "dwell":
                assert ph.target_pos is not None
                # Check if dwell already completed on previous tick(s) so we can chain IMMEDIATELY into
                # the next trajectory with ZERO wasted NONE/IDLE ticks (saving 40–60 ms/move!).
                dwell_done_before = self._dwell_idx >= ph.dwell_steps
                if use_tactile and self._dwell_idx >= 1:
                    lp = float(obs.proprio.left_pad_force_n)
                    rp = float(obs.proprio.right_pad_force_n)
                    opening_m = float(obs.proprio.gripper_opening_m)
                    if ph.gripper >= 0.85:
                        sym_grip_firm = (lp >= 1.50 and rp >= 1.50 and opening_m >= 0.006)
                        sym_grip_ok = (lp >= 0.75 and rp >= 0.75 and opening_m >= 0.004)
                        if sym_grip_ok:
                            self._last_gripped_opening_m = opening_m
                        one_sided = (
                            not self._dwell_recentered
                            and self._dwell_idx >= 2
                            and ((lp >= 0.90 and rp < 0.25) or (rp >= 0.90 and lp < 0.25))
                        )
                        if one_sided:
                            import mujoco

                            rm = np.zeros(9, dtype=np.float64)
                            mujoco.mju_quat2Mat(rm, np.asarray(obs.proprio.ee_quat_world, dtype=np.float64))
                            y_axis_xy = rm.reshape(3, 3)[:2, 1]
                            yn = float(np.linalg.norm(y_axis_xy))
                            if yn > 1e-5:
                                dir_xy = (y_axis_xy / yn) * (1.0 if lp > rp else -1.0)
                                ph.target_pos = ph.target_pos.copy()
                                ph.target_pos[:2] += 0.0030 * dir_xy
                                self._dwell_recentered = True
                                dwell_done_before = False
                        elif (not is_recovery_active) and sym_grip_firm and self._dwell_idx >= 2:
                            # Piece-agnostic tactile-confirmed grasp: firm symmetric pad pinch on real object width!
                            dwell_done_before = True
                        elif sym_grip_ok and self._dwell_idx >= ph.dwell_steps:
                            dwell_done_before = True
                        elif not sym_grip_ok and self._dwell_idx < ph.dwell_steps + 4:
                            dwell_done_before = False
                        elif (
                            self._dwell_idx >= ph.dwell_steps + 2
                            and lp < 0.22
                            and rp < 0.22
                            and opening_m < 0.0035
                            and self._tactile_aborts < 2
                        ):
                            # Confirmed pinch on empty air — abort immediately & recover instead of carrying air!
                            self._tactile_aborts += 1
                            self._active_phase = None
                            self._phases.clear()
                            p_now = obs.proprio.ee_pos_world.copy()
                            p_lift = np.array([p_now[0], p_now[1], max(float(p_now[2]) + 0.040, 0.125)], dtype=np.float64)
                            tr_ab = plan_fastest_3d_arch(
                                ik=self._ik,
                                p_start=p_now,
                                p_end=p_lift,
                                seed_q=obs.proprio.qpos,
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
                            continue
                    elif ph.gripper <= 0.45:
                        pads_clear = (lp < 0.15 and rp < 0.15)
                        qd_norm = float(np.linalg.norm(obs.proprio.qvel))
                        req_open_m = min(
                            0.044,
                            max(0.024, self._last_gripped_opening_m + 0.008, float(ph.release_min_opening_m) - 0.002),
                        )
                        if (
                            (not is_recovery_active)
                            and pads_clear
                            and opening_m >= req_open_m
                            and qd_norm < 0.65
                            and self._dwell_idx >= 1
                        ):
                            # Piece-agnostic tactile release: zero pad contact and jaw opening
                            # physically wider than the measured grasped piece!
                            dwell_done_before = True
                        elif pads_clear and opening_m >= (req_open_m - 0.002) and self._dwell_idx >= ph.dwell_steps:
                            dwell_done_before = True
                        elif (not pads_clear or opening_m < (req_open_m - 0.002)) and self._dwell_idx < ph.dwell_steps + 4:
                            dwell_done_before = False

                if dwell_done_before:
                    self._active_phase = None
                    if ph.post_pinch_ctx is not None:
                        self._plan_post_pinch_upright(obs, ph.post_pinch_ctx)
                    if self._phases:
                        continue

                self._dwell_idx += 1
                q_hold = self._ik.solve_grasp_ik(
                    ph.target_pos,
                    seed_q=obs.proprio.qpos,
                    desired_world_yaw=ph.target_yaw,
                    tilt_rad=ph.target_tilt,
                    tilt_azimuth_world=ph.target_tilt_az,
                )
                if not use_tactile and self._dwell_idx >= ph.dwell_steps:
                    self._active_phase = None
                    if ph.post_pinch_ctx is not None:
                        self._plan_post_pinch_upright(obs, ph.post_pinch_ctx)
                if self._path_ctrl is not None:
                    return self._path_ctrl.hold_pose(
                        q_hold, obs.proprio.qpos, obs.proprio.qvel, gripper=ph.gripper, aux_gripper=aux_cmd
                    )
                return RobotAction.joint_pos(q_hold, gripper=ph.gripper, aux_gripper=aux_cmd)

            assert ph.traj is not None
            # Optional zero-dwell eye-in-hand wrist-camera visual fine-tuning during final approach descent!
            if (
                ph.kind == "traj"
                and ph.wrist_refine_piece is not None
                and (not ph.wrist_refined)
                and ph.target_pos is not None
                and self._traj_idx >= 2
            ):
                self._maybe_refine_pick_from_wrist(obs, ph)
            tr = ph.traj
            # Keep fingers open on `traj_clock` until physically clear of the just-placed piece (either vertically
            # above its crown, OR horizontally >= 4.4 cm clear past it on a low lateral side-exit!)
            if ph.kind == "traj_clock" and self._traj_idx < int(0.60 * len(tr.q)):
                ee_now = obs.proprio.ee_pos_world
                low_z = float(ee_now[2]) < ph.unstraddle_z - 0.008
                side_exit_near = (
                    ph.unstraddle_z < 0.092
                    and float(np.hypot(float(ee_now[0]) - float(tr.cart_pos[0, 0]), float(ee_now[1]) - float(tr.cart_pos[0, 1]))) < 0.046
                )
                still_unstraddling = low_z or side_exit_near
            else:
                still_unstraddling = False
            # Keep fingers closed while lifting vertically off our own newly re-armed clock button so
            # widening jaws never re-press the button rim (`No move made yet` false press)!
            launching_from_clock = False
            if (
                ph.kind != "traj_clock"
                and self.env_info.ee_type != "suction"
                and obs.privileged is not None
                and self._traj_idx < 8
            ):
                clk_now = obs.privileged.my_clock_button_pos
                ee_now = obs.proprio.ee_pos_world
                if (
                    float(np.hypot(float(ee_now[0]) - float(clk_now[0]), float(ee_now[1]) - float(clk_now[1]))) < 0.048
                    and float(ee_now[2]) < float(clk_now[2]) + 0.016
                ):
                    launching_from_clock = True
            if launching_from_clock:
                g_cmd = 1.0
            elif still_unstraddling:
                g_cmd = 0.0 if self.env_info.ee_type == "suction" else getattr(self, "_last_release_g", 0.18)
            elif (
                ph.end_gripper_override is not None
                and ph.end_gripper_ticks > 0
                and self._traj_idx >= len(tr.q) - ph.end_gripper_ticks
            ):
                g_cmd = float(ph.end_gripper_override)
            else:
                g_cmd = ph.gripper

            if self._path_ctrl is not None:
                if not self._path_done:
                    act, self._path_done = self._path_ctrl.step_trajectory(
                        obs.proprio.qpos,
                        obs.proprio.qvel,
                        gripper=g_cmd,
                        aux_gripper=aux_cmd,
                    )
                    self._traj_idx = int(round(self._path_ctrl.path_time / self.env_info.control_dt))
                    return act
            elif self._traj_idx < len(tr.q):
                k = self._traj_idx
                self._traj_idx += 1
                if self.use_feedforward:
                    u_cmd = self._ik.compute_feedforward_ctrl(
                        tr.q[k], tr.qd[k], tr.qdd[k], self._kp, self._kv
                    )
                else:
                    u_cmd = tr.q[k]
                return RobotAction.joint_pos(u_cmd, gripper=g_cmd, aux_gripper=aux_cmd)

            q_end = tr.q[-1]
            settled = True
            if ph.target_pos is not None:
                err = obs.proprio.ee_pos_world - ph.target_pos
                err_xy = float(np.hypot(err[0], err[1]))
                err_z = abs(float(err[2]))
                vel_lim = 0.45 if (is_recovery_active or abs(float(ph.target_tilt)) > 0.20 or self.env_info.robot_type == "openarm") else 0.58
                vel_ok = (not ph.require_low_vel) or (float(np.linalg.norm(obs.proprio.qvel)) < vel_lim)
                eff_max_settle = (
                    ph.max_settle_steps + 3
                    if (self.strict_clearance and ph.require_low_vel and (err_xy > 0.006 or err_z > 0.008))
                    else ph.max_settle_steps
                )
                touchdown_ok = (
                    use_tactile
                    and ph.verify_grasp
                    and ph.gripper >= 0.85
                    and float(obs.proprio.wrist_force_world[2]) > 1.8
                    and err_xy <= max(ph.pos_tol_xy, 0.0050)
                    and err_z <= max(ph.pos_tol_z, 0.0070)
                    and float(np.linalg.norm(obs.proprio.qvel)) < 0.85
                )
                settled = (
                    touchdown_ok
                    or (err_xy <= ph.pos_tol_xy and err_z <= ph.pos_tol_z and vel_ok)
                    or (self._settle_idx >= eff_max_settle)
                )
            if settled:
                # Guard: if a recovery approach `traj` stopped far off-target (`> 20 mm`, e.g. OpenArm
                # singularity or rim jam), NEVER run the pinch dwell in mid-air — lift & re-plan immediately!
                if (
                    ph.track_piece_name is not None
                    and ph.target_pos is not None
                    and self._phases
                    and self._phases[0].post_pinch_ctx is not None
                    and float(np.linalg.norm(obs.proprio.ee_pos_world - ph.target_pos)) > 0.020
                ):
                    self._active_phase = None
                    self._phases.clear()
                    self._staged_needs_replan = False
                    p_now = obs.proprio.ee_pos_world.copy()
                    p_lift = np.array([float(p_now[0]), float(p_now[1]), max(float(p_now[2]) + 0.055, 0.145)], dtype=np.float64)
                    tr_ab = plan_fastest_3d_arch(
                        ik=self._ik,
                        p_start=p_now,
                        p_end=p_lift,
                        seed_q=obs.proprio.qpos,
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
                    continue
                self._active_phase = None
                if self._phases and not is_recovery_active and abs(float(ph.target_tilt)) < 0.20:
                    continue
                if self._path_ctrl is not None:
                    return self._path_ctrl.hold_pose(
                        q_end, obs.proprio.qpos, obs.proprio.qvel, gripper=ph.gripper, aux_gripper=aux_cmd
                    )
                return RobotAction.joint_pos(q_end, gripper=ph.gripper, aux_gripper=aux_cmd)
            self._settle_idx += 1
            if self._path_ctrl is not None:
                return self._path_ctrl.hold_pose(
                    q_end, obs.proprio.qpos, obs.proprio.qvel, gripper=ph.gripper, aux_gripper=aux_cmd
                )
            return RobotAction.joint_pos(q_end, gripper=ph.gripper, aux_gripper=aux_cmd)

        return RobotAction.hold()


def _make_apex_agent(
    seed: int = 0,
    obs: str = "gt",
    engine: str = "native",
    depth: Optional[str] = None,
    noise_mm: str = "4.5",
    adaptive: str = "true",
    opt_tier: str = "4",
    edge_sweep: str = "false",
    tracker: str = "auto",
    tracker_weights: Optional[str] = None,
    tactile: str = "true",
    rl_recover: str = "false",
    rl_recover_weights: Optional[str] = None,
    **kw: object,
) -> ApexBulletAgent:
    obs_norm = str(obs).strip().lower()
    d_val = int(depth) if depth is not None and str(depth).strip() != "" else None
    tier_val = int(opt_tier)
    sw_val = str(edge_sweep).strip().lower() in ("1", "true", "yes", "on")
    tac_val = str(tactile).strip().lower() not in ("0", "false", "no", "off")
    rlr_val = str(rl_recover).strip().lower() in ("1", "true", "yes", "on")
    if obs_norm in ("noisy", "noisy_gt", "rgbd", "auto"):
        from .estimated_agent import EstimatedStateAgent, _parse_bool_flag

        mode = "noisy_gt" if obs_norm in ("noisy", "noisy_gt") else ("rgbd" if obs_norm == "rgbd" else "auto")
        ag = EstimatedStateAgent(
            estimator_mode=mode,
            pos_noise_mm=float(noise_mm) if mode == "noisy_gt" else 0.0,
            adaptive_grasp=_parse_bool_flag(adaptive),
            max_depth=d_val,
            engine_spec=str(engine),
            seed=int(seed),
        )
        ag.opt_tier = tier_val
        ag.edge_sweep = sw_val
        ag.tracker_mode = str(tracker or "auto").strip().lower()
        ag.tracker_weights = tracker_weights
        ag.tactile_control = bool(tac_val and tier_val >= 4)
        ag.rl_recover = bool(rlr_val and tier_val >= 4)
        ag.rl_recover_weights = rl_recover_weights
        return ag
    return ApexBulletAgent(
        max_depth=d_val,
        engine_spec=str(engine),
        seed=int(seed),
        opt_tier=tier_val,
        edge_sweep=sw_val,
        tracker=str(tracker or "auto"),
        tracker_weights=tracker_weights,
        tactile_control=tac_val,
        rl_recover=rlr_val,
        rl_recover_weights=rl_recover_weights,
    )


def _make_apex_v1_frozen(
    seed: int = 0,
    engine: str = "native",
    depth: Optional[str] = None,
    **kw: object,
) -> ApexBulletAgent:
    d_val = int(depth) if depth is not None and str(depth).strip() != "" else None
    return ApexBulletAgent(
        max_depth=d_val,
        engine_spec=str(engine),
        seed=int(seed),
        name="ApexV1Frozen",
        opt_tier=1,
        strict_clearance=False,
        use_path_controller=False,
    )


def _make_apex_v2_frozen(
    seed: int = 0,
    engine: str = "native",
    depth: Optional[str] = None,
    **kw: object,
) -> ApexBulletAgent:
    d_val = int(depth) if depth is not None and str(depth).strip() != "" else None
    return ApexBulletAgent(
        max_depth=d_val,
        engine_spec=str(engine),
        seed=int(seed),
        name="ApexV2Frozen",
        opt_tier=2,
        strict_clearance=False,
        use_path_controller=False,
    )


def _make_apex_v3_frozen(
    seed: int = 0,
    engine: str = "native",
    depth: Optional[str] = None,
    **kw: object,
) -> ApexBulletAgent:
    d_val = int(depth) if depth is not None and str(depth).strip() != "" else None
    return ApexBulletAgent(
        max_depth=d_val,
        engine_spec=str(engine),
        seed=int(seed),
        name="ApexV3Frozen",
        opt_tier=3,
        strict_clearance=False,
        use_path_controller=False,
    )


def _make_apex_v4_frozen(
    seed: int = 0,
    engine: str = "native",
    depth: Optional[str] = None,
    **kw: object,
) -> ApexBulletAgent:
    d_val = int(depth) if depth is not None and str(depth).strip() != "" else None
    return ApexBulletAgent(
        max_depth=d_val,
        engine_spec=str(engine),
        seed=int(seed),
        name="ApexV4Frozen",
        opt_tier=4,
        strict_clearance=False,
        use_path_controller=False,
        tactile_control=False,
    )


register_agent("apex", _make_apex_agent)
register_agent("apex_v1", _make_apex_v1_frozen)
register_agent("apex_v2", _make_apex_v2_frozen)
register_agent("apex_v3", _make_apex_v3_frozen)
register_agent("apex_v4", _make_apex_v4_frozen)
