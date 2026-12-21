"""Naive classical IK pick-and-place baseline (`SimplePickPlaceAgent`, `'simple'`)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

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


@dataclass
class _CartesianWaypoint:
    pos_world: np.ndarray
    gripper: float         # 0.0 = open, 1.0 = closed
    speed_mps: float       # Max Cartesian interpolation speed toward this waypoint
    pos_tol_m: float       # Distance threshold to consider waypoint reached
    dwell_steps: int = 0   # Number of control steps to hold once reached
    max_steps: int = 120   # Safety timeout per waypoint


class SimplePickPlaceAgent(ChessAgent):
    """First-principles privileged pick-and-place baseline using Mink IK and straight-line waypoints.

    Behavior on each turn:
    1. Queries its chess engine (`BuiltinChessEngine` by default) to choose a legal move.
    2. If capturing (or en passant), first picks the captured opponent piece and deposits it
       neatly into the next slot of its off-board capture tray.
    3. Picks its own piece, carries it at a safe cruising height above all standing pieces,
       and places it gently onto the target square.
    4. If castling, also picks and places the corresponding rook.
    5. Closes gripper and physically presses its side of the chess clock, then retreats clear of the board.
    6. If a piece ever slips or the clock press is rejected (FIDE displacement penalty), inspects
       the physical board and restores misplaced pieces on its own time before pressing the clock again.
    """

    def __init__(
        self,
        engine_spec: str = "builtin:depth=2",
        engine: Optional[ChessEngine] = None,
        cruise_speed_mps: float = 0.36,
        vertical_speed_mps: float = 0.22,
        cruise_clearance_m: float = 0.155,
        grasp_dwell_steps: int = 7,
        release_dwell_steps: int = 6,
        flyby_tol_m: float = 0.014,
        seed: int = 0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name or "SimplePickPlaceAgent")
        self.engine = engine or make_chess_engine(engine_spec, seed=seed)
        self.cruise_speed_mps = float(cruise_speed_mps)
        self.vertical_speed_mps = float(vertical_speed_mps)
        self.cruise_clearance_m = float(cruise_clearance_m)
        self.grasp_dwell_steps = int(grasp_dwell_steps)
        self.release_dwell_steps = int(release_dwell_steps)
        self.flyby_tol_m = float(flyby_tol_m)

        self._ik: Optional[MinkRobotIK] = None
        self._waypoints: Deque[_CartesianWaypoint] = deque()
        self._active_wp: Optional[_CartesianWaypoint] = None
        self._wp_dwell_counter: int = 0
        self._wp_step_counter: int = 0
        self._interp_pos: Optional[np.ndarray] = None
        self._cmd_q: Optional[np.ndarray] = None
        self._cmd_gripper: float = 0.0

        self._current_turn_fen: Optional[str] = None
        self._planned_move: Optional[Move] = None
        self._recovery_attempts: int = 0
        self._latest_obs: Optional[Observation] = None

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        super().setup(color, env_info)
        self._ik = MinkRobotIK(
            robot_type=env_info.robot_type,
            ee_type=env_info.ee_type,
            base_pos=tuple(float(v) for v in env_info.base_pos),
            base_yaw=env_info.base_yaw,
        )
        self._cmd_q = env_info.home_qpos.copy()
        self._interp_pos, _ = self._ik.forward_kinematics(self._cmd_q)

    def _square_xy(self, sq: int, priv: PrivilegedBoardObs) -> Tuple[float, float]:
        f, r = square_to_file_rank(sq)
        return ((f - 3.5) * priv.square_size, (r - 3.5) * priv.square_size)

    def _find_piece_on_square(
        self, sq: int, priv: PrivilegedBoardObs
    ) -> Optional[PieceStateObs]:
        for ps in priv.pieces:
            if ps.square == sq and not ps.is_off_board:
                return ps
        # Fallback: closest non-offboard piece within 0.8 * square_size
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

    def _pick_and_place_waypoints(
        self,
        piece: PieceStateObs,
        dest_xyz_base: np.ndarray,
        z_cruise: float,
    ) -> List[_CartesianWaypoint]:
        assert self.env_info is not None
        is_suction = self.env_info.ee_type == "suction"

        px, py = float(piece.pos[0]), float(piece.pos[1])
        if is_suction:
            grasp_offset_z = piece.height + 0.002
        else:
            # If upright, grasp at nominal waist; if tipped, pinch slightly above piece center radius
            if piece.is_upright:
                grasp_offset_z = float(piece.grasp_pos[2] - piece.pos[2])
            else:
                grasp_offset_z = max(0.015, piece.radius + 0.006)

        z_pick = float(piece.pos[2]) + grasp_offset_z
        z_place = float(dest_xyz_base[2]) + grasp_offset_z + 0.0025
        tx, ty = float(dest_xyz_base[0]), float(dest_xyz_base[1])

        return [
            # 1. Move horizontally at safe cruise altitude above piece with open gripper
            _CartesianWaypoint(
                pos_world=np.array([px, py, z_cruise]),
                gripper=0.0,
                speed_mps=self.cruise_speed_mps,
                pos_tol_m=self.flyby_tol_m,
                dwell_steps=0,
            ),
            # 2. Descend straight down onto piece
            _CartesianWaypoint(
                pos_world=np.array([px, py, z_pick]),
                gripper=0.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=0.0035,
                dwell_steps=1,
            ),
            # 3. Close gripper / engage suction and dwell briefly to clamp firmly
            _CartesianWaypoint(
                pos_world=np.array([px, py, z_pick]),
                gripper=1.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=0.0045,
                dwell_steps=self.grasp_dwell_steps,
            ),
            # 4. Lift straight up to cruise altitude
            _CartesianWaypoint(
                pos_world=np.array([px, py, z_cruise]),
                gripper=1.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=self.flyby_tol_m,
                dwell_steps=0,
            ),
            # 5. Translate horizontally to above destination
            _CartesianWaypoint(
                pos_world=np.array([tx, ty, z_cruise]),
                gripper=1.0,
                speed_mps=self.cruise_speed_mps,
                pos_tol_m=self.flyby_tol_m,
                dwell_steps=0,
            ),
            # 6. Descend straight down to gentle placement height
            _CartesianWaypoint(
                pos_world=np.array([tx, ty, z_place]),
                gripper=1.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=0.0035,
                dwell_steps=2,
            ),
            # 7. Open gripper / release suction and dwell so fingers clear piece completely
            _CartesianWaypoint(
                pos_world=np.array([tx, ty, z_place]),
                gripper=0.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=0.0050,
                dwell_steps=self.release_dwell_steps,
            ),
            # 8. Ascend straight up to cruise altitude before moving laterally
            _CartesianWaypoint(
                pos_world=np.array([tx, ty, z_cruise]),
                gripper=0.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=self.flyby_tol_m,
                dwell_steps=0,
            ),
        ]

    def _clock_press_waypoints(
        self,
        priv: PrivilegedBoardObs,
        z_cruise: float,
        extra_depth_m: float = 0.0,
    ) -> List[_CartesianWaypoint]:
        clk = priv.my_clock_button_pos
        cx, cy, cz = float(clk[0]), float(clk[1]), float(clk[2])
        y_park = -0.245 if self.color == Color.WHITE else 0.245
        # Parallel-jaw fingertips extend 11mm past ee_site, while suction tip is flush with ee_site
        base_press = 0.0145 if (self.env_info is not None and self.env_info.ee_type == "suction") else 0.0085
        return [
            # Approach above clock button with closed compact fingers
            _CartesianWaypoint(
                pos_world=np.array([cx, cy, max(z_cruise, cz + 0.075)]),
                gripper=1.0,
                speed_mps=self.cruise_speed_mps,
                pos_tol_m=self.flyby_tol_m,
                dwell_steps=0,
            ),
            # Press straight down on spring button
            _CartesianWaypoint(
                pos_world=np.array([cx, cy, cz - base_press - extra_depth_m]),
                gripper=1.0,
                speed_mps=self.vertical_speed_mps,
                pos_tol_m=0.0035,
                dwell_steps=3,
                max_steps=60,
            ),
            # Lift off button cleanly so button rearms and robot clears board
            _CartesianWaypoint(
                pos_world=np.array([cx, cy, max(z_cruise, cz + 0.085)]),
                gripper=0.0,
                speed_mps=self.cruise_speed_mps,
                pos_tol_m=0.015,
                dwell_steps=0,
            ),
            # Park safely behind own back rank
            _CartesianWaypoint(
                pos_world=np.array([0.0, y_park, z_cruise + 0.08]),
                gripper=0.0,
                speed_mps=self.cruise_speed_mps,
                pos_tol_m=0.025,
                dwell_steps=0,
            ),
        ]

    def _select_chess_move(self, state: ChessState, time_left_sec: float) -> Move:
        return self.engine.select_move(state, time_left_sec=time_left_sec)

    def _plan_turn(self, obs: Observation) -> None:
        if obs.privileged is None:
            raise ValueError(f"{self.name} requires privileged/state observation mode")
        priv = obs.privileged
        state = ChessState.from_fen(priv.turn_start_fen)
        mv = self._select_chess_move(state, obs.clock.time_left(self.color))
        self._planned_move = mv
        self._current_turn_fen = priv.turn_start_fen
        self._recovery_attempts = 0

        z_cruise = priv.board_top_z + self.cruise_clearance_m
        wps: List[_CartesianWaypoint] = []

        # 1. Handle capture (standard or en passant)
        cap_sq: Optional[int] = None
        if mv.is_en_passant:
            tf, tr = square_to_file_rank(mv.to_sq)
            cap_rank = tr - 1 if self.color == Color.WHITE else tr + 1
            cap_sq = file_rank_to_square(tf, cap_rank)
        elif state.board[mv.to_sq] is not None:
            cap_sq = mv.to_sq

        if cap_sq is not None:
            victim = self._find_piece_on_square(cap_sq, priv)
            if victim is not None:
                wps.extend(
                    self._pick_and_place_waypoints(
                        victim, priv.my_next_capture_slot_pos, z_cruise
                    )
                )

        # 2. Move our main piece `from_sq -> to_sq`
        mover_piece = self._find_piece_on_square(mv.from_sq, priv)
        if mover_piece is not None:
            tx, ty = self._square_xy(mv.to_sq, priv)
            dest_xyz = np.array([tx, ty, priv.board_top_z], dtype=np.float64)
            wps.extend(self._pick_and_place_waypoints(mover_piece, dest_xyz, z_cruise))

        # 3. Move Rook as well if castling
        if mv.is_castling:
            rook_map = {6: (7, 5), 2: (0, 3), 62: (63, 61), 58: (56, 59)}
            r_from, r_to = rook_map[mv.to_sq]
            rook_piece = self._find_piece_on_square(r_from, priv)
            if rook_piece is not None:
                rx, ry = self._square_xy(r_to, priv)
                r_dest = np.array([rx, ry, priv.board_top_z], dtype=np.float64)
                wps.extend(self._pick_and_place_waypoints(rook_piece, r_dest, z_cruise))

        # 4. Press the physical chess clock!
        wps.extend(self._clock_press_waypoints(priv, z_cruise))

        self._waypoints = deque(wps)
        self._active_wp = None

    def _plan_recovery(self, obs: Observation) -> None:
        """Restore any displaced/misaligned pieces on our own clock time and re-press clock!"""
        assert obs.privileged is not None and self._planned_move is not None
        priv = obs.privileged
        self._recovery_attempts += 1
        z_cruise = priv.board_top_z + self.cruise_clearance_m

        target_state = ChessState.from_fen(priv.turn_start_fen)
        target_state.apply_move(self._planned_move)
        wps: List[_CartesianWaypoint] = []

        # Match physical on-board pieces to expected squares
        assigned_piece_names = set()
        missing_squares: List[Tuple[int, str]] = []

        for sq, expected_ch in enumerate(target_state.board):
            if expected_ch is None:
                continue
            found_exact = False
            for ps in priv.pieces:
                if ps.is_off_board or ps.body_name in assigned_piece_names:
                    continue
                ch = make_piece_char(ps.color, ps.piece_type)
                # Handle auto-queen pawn promotion match
                ch_match = (ch == expected_ch) or (
                    self._planned_move.promotion is not None
                    and sq == self._planned_move.to_sq
                    and ps.color == self.color
                    and ps.piece_type.value == "P"
                )
                if ps.square == sq and ps.is_upright and ch_match:
                    assigned_piece_names.add(ps.body_name)
                    found_exact = True
                    break
            if not found_exact:
                missing_squares.append((sq, expected_ch))

        # Find stray / displaced pieces on or near the board that aren't validly assigned
        stray_pieces = [
            ps for ps in priv.pieces
            if (not ps.is_off_board) and (ps.body_name not in assigned_piece_names)
        ]

        # Match each missing square with a stray piece of the right color & type, else evacuate stray to tray
        used_strays = set()
        fix_pairs: List[Tuple[PieceStateObs, int]] = []
        for sq, expected_ch in missing_squares:
            for ps in stray_pieces:
                if ps.body_name in used_strays:
                    continue
                ch = make_piece_char(ps.color, ps.piece_type)
                if ch == expected_ch or (
                    self._planned_move.promotion is not None
                    and sq == self._planned_move.to_sq
                    and ps.color == self.color
                ):
                    used_strays.add(ps.body_name)
                    fix_pairs.append((ps, sq))
                    break

        # Remove extra stray pieces (e.g. unremoved captured piece) to capture tray first
        for ps in stray_pieces:
            if ps.body_name not in used_strays:
                wps.extend(
                    self._pick_and_place_waypoints(ps, priv.my_next_capture_slot_pos, z_cruise)
                )

        # Restore displaced pieces onto their required target squares
        for ps, sq in fix_pairs:
            tx, ty = self._square_xy(sq, priv)
            dest = np.array([tx, ty, priv.board_top_z], dtype=np.float64)
            wps.extend(self._pick_and_place_waypoints(ps, dest, z_cruise))

        # Press clock button again
        wps.extend(
            self._clock_press_waypoints(
                priv, z_cruise, extra_depth_m=min(0.003, 0.001 * self._recovery_attempts)
            )
        )
        self._waypoints = deque(wps)
        self._active_wp = None

    def on_obs(self, obs: Observation) -> None:
        self._latest_obs = obs
        if obs.proprio is not None and self._cmd_q is None:
            self._cmd_q = obs.proprio.qpos.copy()

        if not obs.is_my_turn:
            self._waypoints.clear()
            self._active_wp = None
            self._current_turn_fen = None
            self._planned_move = None
            return

        if obs.privileged is not None:
            if self._current_turn_fen != obs.privileged.turn_start_fen:
                # Sync interpolator to actual current EE pose at turn start
                if obs.proprio is not None:
                    self._interp_pos = obs.proprio.ee_pos_world.copy()
                    self._cmd_q = obs.proprio.qpos.copy()
                self._plan_turn(obs)
            elif self._active_wp is None and not self._waypoints:
                # Waypoints finished, yet turn did NOT switch -> physical error recovery!
                if obs.proprio is not None:
                    self._interp_pos = obs.proprio.ee_pos_world.copy()
                self._plan_recovery(obs)

    def get_action(self) -> RobotAction:
        obs = self._latest_obs
        if (
            obs is None
            or not obs.is_my_turn
            or self._ik is None
            or self.env_info is None
            or obs.proprio is None
        ):
            return RobotAction.hold()

        if self._active_wp is None:
            if not self._waypoints:
                return RobotAction.hold()
            self._active_wp = self._waypoints.popleft()
            self._wp_dwell_counter = 0
            self._wp_step_counter = 0

        wp = self._active_wp
        self._wp_step_counter += 1
        self._cmd_gripper = wp.gripper

        if self._interp_pos is None:
            self._interp_pos = obs.proprio.ee_pos_world.copy()

        # Advance Cartesian straight-line interpolator toward `wp.pos_world`
        max_step = wp.speed_mps * self.env_info.control_dt
        delta_interp = wp.pos_world - self._interp_pos
        dist_interp = float(np.linalg.norm(delta_interp))
        if dist_interp <= max_step:
            self._interp_pos = wp.pos_world.copy()
        else:
            self._interp_pos = self._interp_pos + (delta_interp / dist_interp) * max_step

        # Solve warm-started Mink IK to `self._interp_pos`
        seed = self._cmd_q if self._cmd_q is not None else obs.proprio.qpos
        self._cmd_q = self._ik.solve_pose_exact(
            self._interp_pos,
            seed_q=seed,
            max_iters=6,
            pos_tol=3e-4,
        )

        # Check actual physical EE distance to waypoint
        actual_dist = float(np.linalg.norm(obs.proprio.ee_pos_world - wp.pos_world))
        if actual_dist <= wp.pos_tol_m or self._wp_step_counter >= wp.max_steps:
            self._wp_dwell_counter += 1
            if self._wp_dwell_counter > wp.dwell_steps:
                self._active_wp = None

        return RobotAction.joint_pos(self._cmd_q, gripper=self._cmd_gripper)

    def close(self) -> None:
        self.engine.close()


register_agent(
    "simple",
    lambda seed=0, depth="2", speed="0.36", **kw: SimplePickPlaceAgent(
        engine_spec=f"builtin:depth={depth}",
        cruise_speed_mps=float(speed),
        seed=int(seed),
    ),
)
