"""Ultra-Dumb 'Never Time Out' Physical Baseline Agent (`'never_timeout'` / `'survival'`).

A completely chess-blind baseline (`~0.01 ms` decision time, zero search tree) whose sole objective is
to execute legal physical moves as fast as humanly/robotically possible so it never flags on the clock:
  - Always hovers off-turn right beside the `+X` kingside flank and chess clock (`x = +0.260 m`).
  - On-turn, picks whichever legal move minimizes physical round-trip travel time
    `EE -> FromSquare -> ToSquare -> ClockButton`, heavily penalizing multi-piece operations
    (captures and castling) unless legally forced.
  - Runs TOPP trajectories at 100% joint velocity/acceleration limits.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from chessbench.chess_core import ChessState, Move, square_to_file_rank
from chessbench.config import Color
from chessbench.env.types import Observation, PrivilegedBoardObs
from .apex_agent import ApexBulletAgent
from .base import register_agent


class NeverTimeoutAgent(ApexBulletAgent):
    """Chess-blind physical clock-survival baseline (`'never_timeout'`)."""

    def __init__(
        self,
        jitter_m: float = 0.004,
        seed: int = 0,
        name: str = "NeverTimeoutAgent",
    ) -> None:
        super().__init__(max_depth=1, engine_spec="builtin:depth=1", seed=seed, name=name, opt_tier=1)
        # Shut down background chess ponderer completely — zero CPU spent on chess thinking!
        self._ponderer.close()
        self.jitter_m = float(max(0.0, jitter_m))
        self._rng = np.random.default_rng(seed)

    def _select_apex_move(self, state: ChessState, obs: Observation) -> Move:
        """Pick the legal move with minimum physical execution cycle time (zero chess evaluation)."""
        assert obs.privileged is not None and obs.proprio is not None
        # Always run full-speed scramble kinematics (`u = 1.0`) to maximize physical survival!
        self._apply_urgency_profile(1.0)

        legal = state.legal_moves()
        if len(legal) == 1:
            return legal[0]

        priv: PrivilegedBoardObs = obs.privileged
        sq_s = float(priv.square_size)
        ee_x, ee_y = float(obs.proprio.ee_pos_world[0]), float(obs.proprio.ee_pos_world[1])
        clk_x, clk_y = float(priv.my_clock_button_pos[0]), float(priv.my_clock_button_pos[1])

        best_mv = legal[0]
        best_cost = float("inf")

        for mv in legal:
            ff, fr = square_to_file_rank(mv.from_sq)
            tf, tr = square_to_file_rank(mv.to_sq)
            fx, fy = (ff - 3.5) * sq_s, (fr - 3.5) * sq_s
            tx, ty = (tf - 3.5) * sq_s, (tr - 3.5) * sq_s

            d_pick = float(np.hypot(fx - ee_x, fy - ee_y))
            d_carry = float(np.hypot(tx - fx, ty - fy))
            d_clock = float(np.hypot(clk_x - tx, clk_y - ty))

            is_cap = mv.is_en_passant or (state.board[mv.to_sq] is not None)
            extra_pen = 0.0
            if is_cap:
                # Captures require handling two pieces (extra stop + tray/apron disposal)
                extra_pen += 1.65
            if mv.is_castling:
                # Castling requires moving both King and Rook
                extra_pen += 2.15
            if mv.promotion is not None and mv.promotion != "q":
                # Avoid redundant underpromotion duplicates
                extra_pen += 0.50

            # Penalize moves jumping over occupied neighbors (higher 3D arch takes slightly more Z time)
            if max(abs(tf - ff), abs(tr - fr)) > 1:
                extra_pen += 0.06

            # Avoid re-selecting a square that recently failed to pick cleanly
            if mv.from_sq in getattr(self, "_recent_failed_from_sqs", {}):
                extra_pen += 1.80

            noise = float(self._rng.uniform(0.0, self.jitter_m)) if self.jitter_m > 0.0 else 0.0
            cost = d_pick + 1.10 * d_carry + d_clock + extra_pen + noise
            if cost < best_cost:
                best_cost = cost
                best_mv = mv

        return best_mv

    def on_obs(self, obs: Observation) -> None:
        """Skip background chess pondering off-turn; keep low-altitude +X clock-flank crouch active."""
        self._latest_obs = obs
        if not obs.is_my_turn:
            self._phases.clear()
            self._active_phase = None
            self._current_turn_fen = None
            self._planned_move = None
            return

        self._off_turn_traj = None
        self._off_turn_parked_q = None
        self._off_turn_parked_goal = None

        if obs.privileged is not None:
            if self._current_turn_fen != obs.privileged.turn_start_fen:
                self._plan_turn(obs)
            elif self._active_phase is None and not self._phases:
                self._plan_recovery(obs)


register_agent(
    "never_timeout",
    lambda seed=0, **kw: NeverTimeoutAgent(seed=int(seed)),
)
