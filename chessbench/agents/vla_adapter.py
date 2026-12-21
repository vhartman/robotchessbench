"""Plug-and-play adapter for Vision-Language-Action (VLA), RL, Diffusion, or LLM policies."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Deque, Dict, Literal, Optional, Sequence

import numpy as np

from chessbench.chess_core import ChessEngine, ChessState, make_chess_engine, square_name
from chessbench.env.types import EnvInfo, Observation, ReferenceFrame, RobotAction
from .base import ChessAgent


VLACallable = Callable[[Dict[str, Any]], Sequence[float] | np.ndarray]


class VLAPolicyAgent(ChessAgent):
    """Wraps any VLA / RL / Diffusion / PyTorch / JAX callable into a `ChessAgent`.

    Features designed specifically for modern embodied policies (OpenVLA, pi0, ACT, Octo, LeRobot):
    1. **Standardized VLA observation dict**: passes `images` (`HxWx3` uint8 RGB per camera),
       `proprio` (`qpos`, `ee_pos_base`, `ee_quat_base`, `gripper`, `state_ee_base`),
       `language_instruction`, and clock remaining times.
    2. **Multiple action spaces**: `'ee_delta'` (7D `[dx,dy,dz,drx,dry,drz,grip]`), `'ee_pose'` (8D/4D),
       `'joint_pos'`, or `'joint_delta'`, in either robot `'base'` or `'world'` frame!
    3. **Action chunking**: if `policy_fn(vla_dict)` returns a 2D chunk `(H, action_dim)`,
       executes the first `replan_every` actions (`1 <= replan_every <= H`) before re-querying!
    4. **Optional Chess-Engine Subgoal Hint (`use_chess_engine_hint=True`)**:
       Lets researchers benchmark a *pure manipulation VLA* without training it to play grandmaster
       chess first: at the start of each turn, queries a chess engine and sets
       `vla_dict["language_instruction"]` to concrete manipulation instructions such as
       `"Move your white piece from e2 to e4, then press the white chess clock button."`
       (or capture/castling subgoal instructions!). Set `use_chess_engine_hint=False` for full
       end-to-end chess + manipulation evaluation.
    """

    def __init__(
        self,
        policy_fn: VLACallable,
        action_type: Literal["ee_delta", "ee_pose", "joint_pos", "joint_delta"] = "ee_delta",
        frame: ReferenceFrame = "base",
        replan_every: int = 1,
        pos_scale: float = 1.0,
        rot_scale: float = 1.0,
        use_chess_engine_hint: bool = False,
        chess_engine: Optional[ChessEngine] = None,
        name: str = "VLAPolicyAgent",
    ) -> None:
        super().__init__(name=name)
        self.policy_fn = policy_fn
        self.action_type = action_type
        self.frame = frame
        self.replan_every = max(1, int(replan_every))
        self.pos_scale = float(pos_scale)
        self.rot_scale = float(rot_scale)
        self.use_chess_engine_hint = use_chess_engine_hint
        self.chess_engine = chess_engine or (make_chess_engine("builtin:depth=2") if use_chess_engine_hint else None)

        self._chunk_queue: Deque[np.ndarray] = deque()
        self._latest_obs: Optional[Observation] = None
        self._cached_turn_fen: Optional[str] = None
        self._cached_hint_text: Optional[str] = None
        self._cached_hint_uci: Optional[str] = None

    def _build_engine_hint(self, obs: Observation) -> None:
        if not self.use_chess_engine_hint or self.chess_engine is None or obs.privileged is None:
            return
        if self._cached_turn_fen == obs.privileged.turn_start_fen and self._cached_hint_text is not None:
            return
        state = ChessState.from_fen(obs.privileged.fen)
        legal = state.legal_moves()
        if not legal:
            return
        mv = self.chess_engine.select_move(state, time_left_sec=obs.clock.time_left(self.color))
        src = square_name(mv.from_sq)
        dst = square_name(mv.to_sq)
        is_cap = (state.board[mv.to_sq] is not None) or mv.is_en_passant
        if is_cap:
            hint = (
                f"Capture opponent piece on {dst} by moving it to your capture tray on the left, "
                f"then move your {self.color.value} piece from {src} to {dst}, "
                f"and press the {self.color.value} chess clock button on the right."
            )
        elif mv.is_castling:
            hint = (
                f"Castle by moving your king from {src} to {dst} and moving the corresponding rook, "
                f"then press the {self.color.value} chess clock button."
            )
        else:
            hint = (
                f"Pick up your {self.color.value} piece at {src}, place it at {dst}, "
                f"and press the {self.color.value} chess clock button."
            )
        self._cached_turn_fen = obs.privileged.turn_start_fen
        self._cached_hint_text = hint
        self._cached_hint_uci = mv.uci

    def on_obs(self, obs: Observation) -> None:
        self._latest_obs = obs
        if not obs.is_my_turn:
            self._chunk_queue.clear()
            self._cached_turn_fen = None
            self._cached_hint_text = None
            self._cached_hint_uci = None

    def get_action(self) -> RobotAction:
        obs = self._latest_obs
        if obs is None or not obs.is_my_turn:
            return RobotAction.hold()

        if not self._chunk_queue:
            vla_dict = obs.to_vla_dict()
            if self.use_chess_engine_hint:
                self._build_engine_hint(obs)
                if self._cached_hint_text is not None:
                    vla_dict["language_instruction"] = self._cached_hint_text
                    vla_dict["target_move_uci"] = self._cached_hint_uci

            raw_out = np.asarray(self.policy_fn(vla_dict), dtype=np.float64)
            if raw_out.ndim == 1:
                self._chunk_queue.append(raw_out)
            elif raw_out.ndim == 2:
                limit = min(self.replan_every, raw_out.shape[0])
                for i in range(limit):
                    self._chunk_queue.append(raw_out[i])
            else:
                raise ValueError(f"Expected 1D or 2D array from VLA policy_fn, got shape {raw_out.shape}")

        vec = self._chunk_queue.popleft().copy()
        if self.action_type == "ee_delta":
            vec[:3] *= self.pos_scale
            if vec.shape[0] == 7:
                vec[3:6] *= self.rot_scale
        return RobotAction.from_vla_vector(vec, action_type=self.action_type, frame=self.frame)

    def close(self) -> None:
        if self.chess_engine is not None:
            self.chess_engine.close()
