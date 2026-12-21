"""State-Estimated No-Ground-Truth & Noisy-Pose Adaptive Grasping Agents (`'estimated'`, `'rgbd'`, `'noisy_gt'`).

Implements the pre-stage between privileged-state motion planning and end-to-end `image -> action` policies:
1. Ground-truth piece poses are either completely withheld (`obs.privileged is None`, reconstructed live from
   overhead RGB-D point clouds via `RGBDBoardStateEstimator`) or corrupted by configurable 3D sensor noise
   (`NoisyGTStateEstimator`, `'noisy_gt'`).
2. Grasping, finger pre-shaping, clamp funneling dwell, and 3D TOPP obstacle cylinders dynamically adapt to
   the estimator's reported pose uncertainty (`pos_uncertainty_xy_m`, `pos_uncertainty_z_m`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Literal, Optional, Sequence, Union

import numpy as np

from chessbench.config import Color
from chessbench.env.types import EnvInfo, Observation, PieceStateObs, PrivilegedBoardObs
from chessbench.perception import (
    EstimatedBoardState,
    NoisyGTStateEstimator,
    RGBDBoardStateEstimator,
    WristCamRefiner,
)
from .apex_agent import ApexBulletAgent
from .base import register_agent
from .topp import ObstacleCylinder


EstimatorMode = Literal["auto", "rgbd", "noisy_gt"]
WristMode = Literal["auto", "true", "false"]


class EstimatedStateAgent(ApexBulletAgent):
    """Embodied bullet-chess agent operating with an in-loop 3D state estimator, optional eye-in-hand
    wrist-camera visual fine-tuning, and uncertainty-adaptive grasping.
    """

    def __init__(
        self,
        estimator_mode: EstimatorMode = "auto",
        pos_noise_mm: float = 4.0,
        adaptive_grasp: bool = True,
        use_wrist: WristMode = "auto",
        max_depth: Optional[int] = None,
        engine_spec: str = "native",
        seed: int = 0,
        name: Optional[str] = None,
    ) -> None:
        w_tag = "" if estimator_mode == "noisy_gt" else f",wrist={use_wrist}"
        default_name = (
            f"ApexNoisyGT({pos_noise_mm:.1f}mm,{'adaptive' if adaptive_grasp else 'narrow'})"
            if estimator_mode == "noisy_gt"
            else f"ApexRGBD({estimator_mode},{'adaptive' if adaptive_grasp else 'narrow'}{w_tag})"
        )
        super().__init__(max_depth=max_depth, engine_spec=engine_spec, seed=seed, name=name or default_name)
        self.estimator_mode: EstimatorMode = estimator_mode
        self.pos_noise_mm = float(max(0.0, pos_noise_mm))
        self.adaptive_grasp = bool(adaptive_grasp)
        self.use_wrist: WristMode = use_wrist
        self._seed = int(seed)

        self._estimator: Optional[Union[RGBDBoardStateEstimator, NoisyGTStateEstimator]] = None
        self._wrist_refiner: Optional[WristCamRefiner] = None
        self._current_sigma_xy: float = self.pos_noise_mm / 1000.0
        self._current_sigma_z: float = 0.0020
        self._est_was_my_turn: Optional[bool] = None
        self._last_my_planned_move = None
        self._rgbd_sync_wait_ticks: int = 0
        self._noisy_integrate_ticks: int = 0
        self._pre_clock_rgbd_checked: bool = False
        self._last_seen_illegal_presses: int = 0
        self._turn_rej_count: int = 0
        self._clear_attempts_this_rescan: int = 0
        # Telemetry counters for benchmarking wrist-camera fine-tuning
        self.wrist_refinements: int = 0
        self.wrist_knight_yaw_fixes: int = 0

    @property
    def last_estimate(self) -> Optional[EstimatedBoardState]:
        return self._estimator.last_estimate if self._estimator is not None else None

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        super().setup(color, env_info)
        self._est_was_my_turn = None
        self._last_my_planned_move = None
        self._rgbd_sync_wait_ticks = 0
        self._noisy_integrate_ticks = 0
        self._pre_clock_rgbd_checked = False
        self._last_seen_illegal_presses = 0
        self._turn_rej_count = 0
        self._clear_attempts_this_rescan = 0
        self.wrist_refinements = 0
        self.wrist_knight_yaw_fixes = 0
        self._wrist_refiner = (
            WristCamRefiner(env_info=env_info)
            if (self.estimator_mode != "noisy_gt" and self.use_wrist != "false" and env_info.wrist_cam_rel_pos is not None)
            else None
        )
        noise_m = self.pos_noise_mm / 1000.0
        if self.estimator_mode == "noisy_gt":
            self._estimator = NoisyGTStateEstimator(
                env_info=env_info,
                player_color=color,
                pos_noise_xy_m=max(0.0005, noise_m),
                pos_noise_z_m=max(0.0005, 0.35 * noise_m),
                seed=self._seed,
            )
        else:
            # 'rgbd' or 'auto': uses RGB-D overhead point cloud when pixels+depth are present,
            # and falls back to NoisyGTStateEstimator if run in headless state-only mode.
            self._estimator = RGBDBoardStateEstimator(
                env_info=env_info,
                player_color=color,
                initial_fen=env_info.starting_fen,
                extra_xy_noise_std_m=noise_m if self.estimator_mode == "noisy_gt" else 0.0,
                seed=self._seed,
            )

    def _sync_uncertainty_adaptation(self) -> None:
        """Adapt gripper clamp dwell & lane clearance lift dynamically to posterior pose uncertainty."""
        est = self.last_estimate
        if est is not None:
            self._current_sigma_xy = float(est.pos_uncertainty_xy_m)
            self._current_sigma_z = float(est.pos_uncertainty_z_m)

        if self.adaptive_grasp:
            # With live tactile pad-force confirmation + 3 mm auto-recenter, per-square Kalman smoothing
            # (~0.9-1.4 mm), and optional wrist-cam sub-mm visual servoing, avoid throttling clean moves!
            if self._current_sigma_xy <= 0.0020:
                self.grasp_dwell_steps = 2
                self.release_dwell_steps = 2
                self.pre_pick_extra_z = min(0.0035, 1.2 * max(0.0, self._current_sigma_xy - 0.0009))
                self.approach_blend_radius = 0.016
            else:
                extra_ticks = int(np.clip(np.ceil((self._current_sigma_xy - 0.0018) / 0.0026), 1, 2))
                self.grasp_dwell_steps = 2 + extra_ticks
                self.release_dwell_steps = 2 if self._current_sigma_xy < 0.0034 else 3
                self.pre_pick_extra_z = min(0.009, 1.5 * self._current_sigma_xy)
                self.approach_blend_radius = 0.011
        else:
            self.grasp_dwell_steps = 2
            self.release_dwell_steps = 2
            self.approach_blend_radius = 0.020
            self.pre_pick_extra_z = 0.0

    def _apply_urgency_profile(self, u: float) -> None:
        super()._apply_urgency_profile(u)
        if self.adaptive_grasp:
            self.clear_lane_lift_m += min(0.0035, 0.85 * max(0.0, self._current_sigma_xy - 0.0008))
            # Only trim carry acceleration noticeably when posterior uncertainty is genuinely high
            c_scale = 0.98 if self._current_sigma_xy <= 0.0018 else (0.92 if self._current_sigma_xy < 0.0028 else 0.85)
            self.carry_horiz_acc_mps2 *= c_scale
            self.carry_vert_acc_mps2 *= min(0.99, c_scale + 0.02)

    def _pre_grasp_cmd(self, piece: Optional[PieceStateObs], margin_m: float = 0.0058) -> float:
        """Widen pre-grasp finger opening under pose uncertainty so jaws funnel off-center pieces cleanly."""
        if not self.adaptive_grasp:
            return super()._pre_grasp_cmd(piece, margin_m=margin_m)
        # Scale opening pad smoothly from per-square Kalman uncertainty (when available)
        eff_sig = self._current_sigma_xy
        est = self.last_estimate
        if piece is not None and piece.square is not None and est is not None and est.per_sq_sigma_xy:
            eff_sig = float(est.per_sq_sigma_xy.get(piece.square, eff_sig))
        adaptive_margin = margin_m + 1.85 * eff_sig
        if piece is not None and piece.is_upright and piece.asymmetric_snout:
            # Open wide enough to clear the overhanging snout unless wrist-cam refiner aligns cheeks mid-descent
            adaptive_margin = max(adaptive_margin, float(piece.radius - piece.waist_radius) + 0.0055)
        raw_cmd = super()._pre_grasp_cmd(piece, margin_m=adaptive_margin)
        return float(max(0.0 if eff_sig >= 0.0024 else 0.02, raw_cmd))

    def _build_obstacles(
        self,
        priv: PrivilegedBoardObs,
        exclude_names: Sequence[str],
    ) -> List[ObstacleCylinder]:
        """Inflate 3D neighbor obstacle cylinders only by excess posterior pose uncertainty."""
        base_obs = super()._build_obstacles(priv, exclude_names=exclude_names)
        if not self.adaptive_grasp or self._current_sigma_xy <= 0.0008:
            return base_obs
        r_pad = min(0.0040, 1.15 * max(0.0, self._current_sigma_xy - 0.0007))
        z_pad = min(0.0030, 0.90 * max(0.0, self._current_sigma_z - 0.0008))
        return [
            ObstacleCylinder(
                x=o.x,
                y=o.y,
                radius=o.radius + r_pad,
                z_top=o.z_top + z_pad,
            )
            for o in base_obs
        ]

    def _maybe_refine_pick_from_wrist(self, obs: Observation, ph) -> None:
        """Zero-dwell eye-in-hand wrist-camera visual fine-tuning during vertical approach descent."""
        if self._wrist_refiner is None or self._ik is None or self.env_info is None or ph.traj is None:
            return
        if "wrist" not in obs.depths or ph.target_pos is None:
            return
        tr = ph.traj
        n_q = len(tr.q)
        if self._traj_idx >= n_q - 2:
            return

        res = self._wrist_refiner.refine_target(obs, ph.target_pos, piece=ph.wrist_refine_piece)
        if res is None:
            return
        ph.wrist_refined = True
        self.wrist_refinements += 1

        new_pos = ph.target_pos.copy()
        new_pos[0] += res.dx_m
        new_pos[1] += res.dy_m

        new_yaw = ph.target_yaw
        piece = ph.wrist_refine_piece
        yaw_changed = False
        if (
            piece is not None
            and piece.asymmetric_snout
            and res.snout_az is not None
            and ph.target_yaw is not None
            and abs(float(ph.target_tilt)) < 0.05
        ):
            # Align gripper jaws across the Knight's flat ±Y cheeks (`snout_az + pi/2`, mod pi)
            raw_cheek = float(res.snout_az) + 0.5 * np.pi
            # Pick branch (raw_cheek or raw_cheek + pi) closest to current planned pick_yaw
            cands = [raw_cheek, raw_cheek + np.pi]
            best_yaw = min(
                cands,
                key=lambda y: abs(float(np.arctan2(np.sin(y - float(ph.target_yaw)), np.cos(y - float(ph.target_yaw))))),
            )
            dyaw = float(np.arctan2(np.sin(best_yaw - float(ph.target_yaw)), np.cos(best_yaw - float(ph.target_yaw))))
            if abs(dyaw) > np.deg2rad(8.0) and abs(dyaw) <= np.deg2rad(42.0):
                new_yaw = float(ph.target_yaw) + dyaw
                yaw_changed = True
                self.wrist_knight_yaw_fixes += 1

        shift_norm = float(np.hypot(res.dx_m, res.dy_m))
        if shift_norm < 0.0005 and not yaw_changed:
            return

        # Solve refined final pick joint configuration seeded from the planned end knot (< 0.15 ms analytical IK)
        q_end_old = tr.q[-1].copy()
        q_end_new = self._ik.solve_grasp_ik(
            new_pos,
            seed_q=q_end_old,
            desired_world_yaw=new_yaw,
            tilt_rad=ph.target_tilt,
            tilt_azimuth_world=ph.target_tilt_az,
        )
        dq = q_end_new - q_end_old
        if float(np.max(np.abs(dq))) > 0.40:
            # Reject IK branch jumps cleanly
            return

        # Smoothly blend `dq` onto the remaining descent knots (`start_k .. n_q - 1`) with half-cosine ramp!
        start_k = min(n_q - 2, max(self._traj_idx + 1, 1))
        m_rem = n_q - start_k
        if m_rem >= 2:
            dt = float(self.env_info.control_dt)
            frac = np.linspace(0.0, 1.0, m_rem, dtype=np.float64)
            w_ramp = 0.5 * (1.0 - np.cos(np.pi * frac))
            tr.q[start_k:] = tr.q[start_k:] + w_ramp[:, None] * dq[None, :]
            # Update Cartesian metadata + smooth velocity/acceleration profiles in-place (works with PathTrackedController!)
            if tr.cart_pos is not None and len(tr.cart_pos) == n_q:
                tr.cart_pos[start_k:, 0] += w_ramp * res.dx_m
                tr.cart_pos[start_k:, 1] += w_ramp * res.dy_m
            k0 = max(0, start_k - 1)
            q_seg = tr.q[k0:]
            qd_seg = np.gradient(q_seg, dt, axis=0)
            qd_seg[-1] = 0.0
            qdd_seg = np.gradient(qd_seg, dt, axis=0)
            qdd_seg[-1] = 0.0
            tr.qd[start_k:] = qd_seg[start_k - k0 :]
            tr.qdd[start_k:] = qdd_seg[start_k - k0 :]

        ph.target_pos = new_pos
        ph.target_yaw = new_yaw
        # Keep the immediately following clamp `dwell` and `traj_carry` liftoff seamlessly aligned!
        if self._phases:
            nxt0 = self._phases[0]
            if nxt0.kind == "dwell" and nxt0.gripper >= 0.85 and nxt0.target_pos is not None:
                nxt0.target_pos = new_pos.copy()
                nxt0.target_yaw = new_yaw
            if len(self._phases) >= 2:
                nxt1 = self._phases[1]
                if nxt1.kind == "traj" and nxt1.traj is not None and len(nxt1.traj.q) >= 4:
                    tc = nxt1.traj
                    n_blend = min(5, len(tc.q) // 2)
                    if n_blend >= 2:
                        dt = float(self.env_info.control_dt)
                        w_dec = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_blend, dtype=np.float64)))
                        tc.q[:n_blend] = tc.q[:n_blend] + w_dec[:, None] * dq[None, :]
                        if tc.cart_pos is not None and len(tc.cart_pos) == len(tc.q):
                            tc.cart_pos[:n_blend, 0] += w_dec * res.dx_m
                            tc.cart_pos[:n_blend, 1] += w_dec * res.dy_m
                        k_end = min(len(tc.q), n_blend + 2)
                        qd_c = np.gradient(tc.q[:k_end], dt, axis=0)
                        qd_c[0] = 0.0
                        qdd_c = np.gradient(qd_c, dt, axis=0)
                        tc.qd[:n_blend] = qd_c[:n_blend]
                        tc.qdd[:n_blend] = qdd_c[:n_blend]

    def _is_board_ready_for_clock(self, priv: PrivilegedBoardObs) -> bool:
        """In pure RGB-D mode, wait until the arm has cleared off the board edge (`ee_x >= 0.215 m`) so the
        overhead camera has an unoccluded view of the entire board — then validate BEFORE touching the clock!
        """
        if self.estimator_mode == "rgbd":
            if not self._pre_clock_rgbd_checked:
                return True
            return super()._is_board_ready_for_clock(priv)
        return super()._is_board_ready_for_clock(priv)

    def on_obs(self, obs: Observation) -> None:
        assert self._estimator is not None

        my_rej_now = (
            int(obs.clock.white_illegal_presses)
            if self.color == Color.WHITE
            else int(obs.clock.black_illegal_presses)
        )
        new_clock_rejection = my_rej_now > self._last_seen_illegal_presses
        self._last_seen_illegal_presses = my_rej_now
        if new_clock_rejection and obs.is_my_turn:
            self._turn_rej_count += 1
            if self.estimator_mode == "rgbd":
                # Immediately drop any stale clock dwell/traj so an unoccluded force_rescan runs on THIS tick!
                self._active_phase = None
                self._phases.clear()

        # When our own turn just completed (`True -> False`), sync RGB-D logical state directly with our move!
        turn_switched = self._est_was_my_turn is not None and self._est_was_my_turn != obs.is_my_turn
        if turn_switched and self._est_was_my_turn and (not obs.is_my_turn):
            if isinstance(self._estimator, RGBDBoardStateEstimator) and self._last_my_planned_move is not None:
                self._estimator.notify_committed_own_move(self._last_my_planned_move)
            self._last_my_planned_move = None
            self._rgbd_sync_wait_ticks = 0
            self._pre_clock_rgbd_checked = False
            self._turn_rej_count = 0
            self._clear_attempts_this_rescan = 0
        elif turn_switched and obs.is_my_turn:
            self._rgbd_sync_wait_ticks = 0
            self._noisy_integrate_ticks = 0
            self._pre_clock_rgbd_checked = False
            self._turn_rej_count = 0
            self._clear_attempts_this_rescan = 0
        self._est_was_my_turn = obs.is_my_turn

        # Reset pre-clock check flag whenever we aren't on `traj_clock`
        if self._active_phase is None or self._active_phase.kind != "traj_clock":
            self._pre_clock_rgbd_checked = False

        # Feed engine pre-move opponent guesses + opponent-hand hints into RGB-D transition memory!
        if isinstance(self._estimator, RGBDBoardStateEstimator):
            cand_ucis = [p[0].uci for p in self._ponderer.pondered_candidates()]
            hand_hint = (
                getattr(self, "_opp_touched_from_sq", None),
                getattr(self, "_opp_touched_to_sq", None),
            )
            self._estimator.set_expected_opponent_moves(cand_ucis, hand_hint=hand_hint)

        need_fresh_rescan = (
            obs.is_my_turn
            and self._current_turn_fen is not None
            and self._active_phase is None
            and not self._phases
        )
        tracked_mismatch = (
            obs.is_my_turn
            and isinstance(self._estimator, RGBDBoardStateEstimator)
            and self._estimator.tracked_state.turn != self.color
        )
        # In-flight pre-clock unoccluded RGB-D check: once arm clears off-board (`ee_x >= 0.235 m`, and
        # >= 7.5 cm clear of `to_sq` even on h-file!) heading to the clock (`x = 0.335 m`), run ONE fast
        # unoccluded board scan to catch drops/knocks BEFORE touching the button!
        to_sq_clear = True
        if self._planned_move is not None and obs.proprio is not None and self.env_info is not None:
            from chessbench.chess_core import square_to_file_rank

            tf_c, tr_c = square_to_file_rank(self._planned_move.to_sq)
            tx_c = (tf_c - 3.5) * float(self.env_info.square_size)
            ty_c = (tr_c - 3.5) * float(self.env_info.square_size)
            to_sq_clear = float(
                np.hypot(float(obs.proprio.ee_pos_world[0]) - tx_c, float(obs.proprio.ee_pos_world[1]) - ty_c)
            ) >= 0.080
        need_pre_clock_rgbd = (
            obs.is_my_turn
            and self.estimator_mode == "rgbd"
            and isinstance(self._estimator, RGBDBoardStateEstimator)
            and self._active_phase is not None
            and self._active_phase.kind == "traj_clock"
            and (not self._pre_clock_rgbd_checked)
            and obs.proprio is not None
            and float(obs.proprio.ee_pos_world[0]) >= 0.235
            and to_sq_clear
        )

        # Smart scan cadence:
        # - For cheap `NoisyGTStateEstimator` (<0.25 ms/tick), update every 2nd off-turn tick and
        #   every tick while integrating or planning/recovering so stationary Kalman means stay razor-tight.
        # - For `RGBDBoardStateEstimator`, update on turn switches, planning/recovery, pre-clock check,
        #   and every 8th off-turn tick (giving rich temporal occupancy-diff memory!).
        is_rgbd_est = isinstance(self._estimator, RGBDBoardStateEstimator)
        off_turn_stride = 8 if is_rgbd_est else 2
        need_update = (
            self.last_estimate is None
            or obs.step_count <= 2
            or turn_switched
            or need_fresh_rescan
            or tracked_mismatch
            or need_pre_clock_rgbd
            or (
                obs.is_my_turn
                and (
                    self._active_phase is None
                    or self._current_turn_fen is None
                    or (self._active_phase.kind == "traj_clock" and self.estimator_mode != "rgbd")
                    or (not is_rgbd_est and self._noisy_integrate_ticks > 0)
                )
            )
            or ((not obs.is_my_turn) and (obs.step_count % off_turn_stride == 0))
            or ((not is_rgbd_est) and obs.is_my_turn and (obs.step_count % 2 == 0))
        )

        # In pure RGB-D mode, NEVER run a recovery rescan (or get stuck waiting for a sync) while our own
        # arm hovers over the board OR while its forearm shadows corner squares like g1/h1/h2 from the clock!
        # Retract cleanly to `home_qpos` (guaranteed 100% reachable & 64/64 unoccluded on every robot!)!
        sync_occluded_clear = (
            tracked_mismatch
            and self._rgbd_sync_wait_ticks >= 3
            and self._active_phase is None
            and not self._phases
        )
        arm_over_board = (
            obs.proprio is not None
            and abs(float(obs.proprio.ee_pos_world[0])) < 0.245
            and abs(float(obs.proprio.ee_pos_world[1])) < 0.245
        )
        # Also retract if we are at the clock/flank during a recovery rescan so our forearm NEVER shadows
        # corner squares (e.g. FANUC forearm over g1/h1/h2 when pressed against the +X clock!).
        forearm_occluding = (
            need_fresh_rescan
            and isinstance(self._estimator, RGBDBoardStateEstimator)
            and obs.proprio is not None
            and float(np.linalg.norm(obs.proprio.qpos - self.env_info.home_qpos)) > 0.28
        )
        if (
            (need_fresh_rescan or sync_occluded_clear)
            and (arm_over_board or forearm_occluding)
            and self._clear_attempts_this_rescan < 1
            and isinstance(self._estimator, RGBDBoardStateEstimator)
            and obs.proprio is not None
            and self._ik is not None
            and self.env_info is not None
        ):
            from .time_optimal_agent import _ActionPhase
            from .topp import plan_blended_3d_transfer, solve_topp

            p_now = obs.proprio.ee_pos_world.copy()
            q_now = obs.proprio.qpos.copy()
            q_home = self.env_info.home_qpos.copy()
            p_home, _ = self._ik.forward_kinematics(q_home)
            self._clear_attempts_this_rescan += 1
            # If arm is low over the board, lift straight up vertically BEFORE retracting to `home_qpos`
            # so clearing the camera view NEVER knocks over a piece we just stood up!
            if arm_over_board and float(p_now[2]) < 0.125:
                p_lift_col = np.array([p_now[0], p_now[1], max(float(p_now[2]) + 0.062, 0.138)], dtype=np.float64)
                rel_yaw_clr = float(getattr(self, "_last_release_yaw", 0.0))
                tr_clr = plan_blended_3d_transfer(
                    ik=self._ik,
                    p_start=p_now,
                    p_start_collar=p_lift_col,
                    p_end_collar=None,
                    p_end=p_home,
                    seed_q=q_now,
                    obstacles=[],
                    v_max=self._v_max,
                    a_max=self._a_max,
                    dt=self.env_info.control_dt,
                    min_arch_lift=0.025,
                    start_yaw=rel_yaw_clr,
                    end_yaw=rel_yaw_clr,
                    lock_yaw_until_collar=True,
                    try_lateral_bypasses=False,
                )
            else:
                # Direct minimum-time joint-space retract to `home_qpos` (0 occluded squares, ~0.32 s!)
                n_h = 12
                q_path = np.linspace(q_now, q_home, n_h)
                cart_h = np.stack([self._ik.forward_kinematics(q_path[k])[0] for k in range(n_h)], axis=0)
                tr_clr = solve_topp(
                    q_path=q_path,
                    cart_path=cart_h,
                    v_max=self._v_max,
                    a_max=self._a_max,
                    dt=self.env_info.control_dt,
                )
            self._phases.append(
                _ActionPhase(
                    kind="traj",
                    gripper=0.0,
                    traj=tr_clr,
                    target_pos=p_home,
                    pos_tol_xy=0.022,
                    pos_tol_z=0.022,
                    max_settle_steps=1,
                )
            )
            self._active_phase = None
            assert self.last_estimate is not None
            self._latest_obs = replace(obs, privileged=self.last_estimate.pseudo_privileged)
            return

        if need_update:
            if isinstance(self._estimator, RGBDBoardStateEstimator) and obs.is_my_turn:
                self._estimator.set_pending_own_move(self._planned_move)
            est_priv = self._estimator.update(obs, force_rescan=need_fresh_rescan)
            if need_pre_clock_rgbd:
                self._pre_clock_rgbd_checked = True
            self._sync_uncertainty_adaptation()
            # Anti-clock-mash guard for pure RGB-D: if the clock already rejected our move on this turn
            # yet the unoccluded RGB-D rescan thinks the board looks clean (e.g. a borderline 22.5 mm off-center
            # or mildly tilted piece!), cycle through our destination & highest-offset pieces to physically
            # re-center them instead of blindly mashing the clock button repeatedly!
            if (
                need_fresh_rescan
                and self.estimator_mode == "rgbd"
                and self._turn_rej_count >= 1
                and not est_priv.displaced_pieces
                and self._planned_move is not None
                and super()._is_board_ready_for_clock(est_priv)
            ):
                to_sq = self._planned_move.to_sq
                cand_p = None
                if self._turn_rej_count == 1:
                    cand_p = next((p for p in est_priv.pieces if p.square == to_sq), None)
                if cand_p is None:
                    h_map = getattr(self._estimator, "_last_h_by_sq", {})
                    def _suspicion(p: PieceStateObs) -> float:
                        off_s = float(p.square_offset_m)
                        hm = h_map.get(p.square) if p.square is not None else None
                        h_def = max(0.0, 0.955 * float(p.height) - float(hm)) if hm is not None else 0.0
                        return off_s + 2.2 * h_def
                    on_board = sorted(
                        (p for p in est_priv.pieces if p.square is not None and not p.is_off_board),
                        key=_suspicion,
                        reverse=True,
                    )
                    if on_board:
                        cand_p = on_board[(self._turn_rej_count - 1) % min(len(on_board), 5)]
                if cand_p is not None and cand_p.square is not None:
                    new_pieces = tuple(
                        replace(p, square=None) if p.body_name == cand_p.body_name else p
                        for p in est_priv.pieces
                    )
                    new_grid = list(est_priv.observed_grid)
                    new_grid[cand_p.square] = None
                    est_priv = replace(
                        est_priv,
                        pieces=new_pieces,
                        observed_grid=tuple(new_grid),
                        displaced_pieces=(cand_p.body_name,),
                    )
        else:
            assert self.last_estimate is not None
            est_priv = self.last_estimate.pseudo_privileged

        # Active multi-frame integration for high-noise sensors (`NoisyGTStateEstimator`):
        # Only pause briefly (up to 3 ticks = 60 ms) when board-wide posterior uncertainty is still > 2.8 mm
        # (typically ply 0 or immediately after a force_rescan; normal stationary turns skip this cleanly!).
        if (
            obs.is_my_turn
            and isinstance(self._estimator, NoisyGTStateEstimator)
            and self._current_turn_fen != est_priv.turn_start_fen
            and self._current_sigma_xy > 0.0028
            and self._noisy_integrate_ticks < 3
            and float(obs.clock.time_left(self.color)) > 8.0
        ):
            self._noisy_integrate_ticks += 1
            self._latest_obs = replace(obs, privileged=est_priv)
            return
        self._noisy_integrate_ticks = 0

        # If opponent's arm briefly occluded their moved square on tick 0 of our turn in RGB-D mode,
        # wait up to 5 ticks (100 ms) for an unoccluded transition sync instead of planning from stale FEN!
        if (
            obs.is_my_turn
            and isinstance(self._estimator, RGBDBoardStateEstimator)
            and self._estimator.tracked_state.turn != self.color
            and self._rgbd_sync_wait_ticks < 5
        ):
            self._rgbd_sync_wait_ticks += 1
            self._latest_obs = replace(obs, privileged=est_priv)
            return

        obs_with_est = replace(obs, privileged=est_priv)
        super().on_obs(obs_with_est)
        if self._active_phase is not None or self._phases:
            self._clear_attempts_this_rescan = 0
        if obs.is_my_turn and self._planned_move is not None:
            self._last_my_planned_move = self._planned_move
            if isinstance(self._estimator, RGBDBoardStateEstimator):
                self._estimator.set_pending_own_move(self._planned_move)


def _parse_bool_flag(val: Union[str, bool]) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() not in ("0", "false", "no", "off", "narrow")


def _parse_wrist_mode(val: Union[str, bool]) -> WristMode:
    if isinstance(val, bool):
        return "true" if val else "false"
    s = str(val).strip().lower()
    if s in ("0", "false", "no", "off", "none"):
        return "false"
    if s in ("1", "true", "yes", "on"):
        return "true"
    return "auto"


register_agent(
    "apex_rgbd",
    lambda seed=0, adaptive="true", wrist="auto", engine="native", depth=None, **kw: EstimatedStateAgent(
        estimator_mode="rgbd",
        pos_noise_mm=0.0,
        adaptive_grasp=_parse_bool_flag(adaptive),
        use_wrist=_parse_wrist_mode(wrist),
        max_depth=int(depth) if depth is not None else None,
        engine_spec=str(engine),
        seed=int(seed),
    ),
)
register_agent(
    "apex_rgbd_wrist",
    lambda seed=0, adaptive="true", engine="native", depth=None, **kw: EstimatedStateAgent(
        estimator_mode="rgbd",
        pos_noise_mm=0.0,
        adaptive_grasp=_parse_bool_flag(adaptive),
        use_wrist="true",
        max_depth=int(depth) if depth is not None else None,
        engine_spec=str(engine),
        seed=int(seed),
    ),
)
register_agent(
    "apex_rgbd_overhead",
    lambda seed=0, adaptive="true", engine="native", depth=None, **kw: EstimatedStateAgent(
        estimator_mode="rgbd",
        pos_noise_mm=0.0,
        adaptive_grasp=_parse_bool_flag(adaptive),
        use_wrist="false",
        max_depth=int(depth) if depth is not None else None,
        engine_spec=str(engine),
        seed=int(seed),
    ),
)
register_agent(
    "apex_noisy",
    lambda seed=0, noise_mm="4.5", adaptive="true", engine="native", depth=None, **kw: EstimatedStateAgent(
        estimator_mode="noisy_gt",
        pos_noise_mm=float(noise_mm),
        adaptive_grasp=_parse_bool_flag(adaptive),
        use_wrist="false",
        max_depth=int(depth) if depth is not None else None,
        engine_spec=str(engine),
        seed=int(seed),
    ),
)
