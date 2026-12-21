"""MagicAgent, HumanMagicAgent, and SafeRandomAgent baselines."""

from __future__ import annotations

import threading
from typing import Optional
import numpy as np

from chessbench.chess_core import ChessEngine, ChessState, make_chess_engine
from chessbench.env.types import EnvInfo, Observation, RobotAction
from .base import ChessAgent, register_agent


class HumanMagicAgent(ChessAgent):
    """Interactive human player agent controlled from the Web UI (executes queued UCI moves magically).

    While waiting for the human to click/drag a piece in the Web UI, the human's bullet clock ticks
    down normally (`RobotAction.hold()`). Supports both on-turn moves and off-turn pre-moves!
    """

    def __init__(self, name: str = "HumanPlayer") -> None:
        super().__init__(name=name)
        self._lock = threading.Lock()
        self._queued_uci: Optional[str] = None
        self._ready_uci: Optional[str] = None
        self._last_obs: Optional[Observation] = None

    def submit_move(self, uci: Optional[str]) -> None:
        """Queue a UCI move (or `None` to cancel a queued pre-move) from the Web UI thread."""
        cleaned = uci.strip().lower() if uci else None
        with self._lock:
            self._queued_uci = cleaned or None

    def cancel_move(self) -> None:
        """Cancel any pending queued move or off-turn pre-move."""
        self.submit_move(None)

    def pending_move(self) -> Optional[str]:
        with self._lock:
            return self._queued_uci

    def on_obs(self, obs: Observation) -> None:
        self._last_obs = obs
        self._ready_uci = None
        if not obs.is_my_turn:
            return

        with self._lock:
            cand = self._queued_uci
        if not cand:
            return

        # Validate against legal moves if privileged state is present (auto-queening 4-char promotions if needed)
        if obs.privileged is not None:
            legal = set(obs.privileged.legal_moves_uci)
            if cand in legal:
                resolved = cand
            elif len(cand) == 4 and (cand + "q") in legal:
                resolved = cand + "q"
            else:
                # Illegal move or invalidated pre-move -> clear safely and wait for human input
                with self._lock:
                    if self._queued_uci == cand:
                        self._queued_uci = None
                return
        else:
            resolved = cand

        with self._lock:
            if self._queued_uci == cand:
                self._queued_uci = None
        self._ready_uci = resolved

    def get_action(self) -> RobotAction:
        obs = self._last_obs
        if obs is None or not obs.is_my_turn or self._ready_uci is None:
            return RobotAction.hold()
        uci = self._ready_uci
        self._ready_uci = None
        return RobotAction.magic_move(uci)


class MagicAgent(ChessAgent):
    """Calibrated reference opponent that waits `move_delay_sec` on its clock, then executes a chess move.

    Useful for:
    1. Fast single-robot debugging without simulating a second physical arm.
    2. Anchoring ELO leaderboards (e.g., `MagicAgent(move_delay_sec=3.0, engine_spec='builtin:depth=2')`
       represents an opponent that never drops a piece and completes every move in 3.0 seconds).
    """

    def __init__(
        self,
        move_delay_sec: float = 1.5,
        engine_spec: str = "builtin:depth=2",
        engine: Optional[ChessEngine] = None,
        seed: int = 0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name or f"MagicAgent(delay={move_delay_sec}s)")
        self.move_delay_sec = float(move_delay_sec)
        self.engine = engine or make_chess_engine(engine_spec, seed=seed)
        self._turn_enter_sim_time: Optional[float] = None
        self._planned_uci: Optional[str] = None
        self._last_obs: Optional[Observation] = None
        self._initial_game_fen: Optional[str] = None
        self._last_hist_len: int = -1

    def on_obs(self, obs: Observation) -> None:
        self._last_obs = obs
        if obs.privileged is not None:
            hlen = len(obs.privileged.move_history_uci)
            if hlen == 0 or hlen < self._last_hist_len or self._initial_game_fen is None:
                self._initial_game_fen = obs.privileged.turn_start_fen if hlen == 0 else None
            self._last_hist_len = hlen
        if not obs.is_my_turn:
            self._turn_enter_sim_time = None
            self._planned_uci = None
            return

        if self._turn_enter_sim_time is None:
            self._turn_enter_sim_time = obs.sim_time
            if obs.privileged is None:
                raise ValueError("MagicAgent requires state/privileged observation mode to read FEN")
            state = ChessState.from_fen(obs.privileged.fen)
            if self._initial_game_fen and obs.privileged.move_history_uci:
                try:
                    mv = self.engine.select_move(
                        state,
                        time_left_sec=obs.clock.time_left(self.color),
                        initial_fen=self._initial_game_fen,
                        move_history_uci=obs.privileged.move_history_uci,
                    )
                except TypeError:
                    mv = self.engine.select_move(state, time_left_sec=obs.clock.time_left(self.color))
            else:
                mv = self.engine.select_move(state, time_left_sec=obs.clock.time_left(self.color))
            self._planned_uci = mv.uci

    def get_action(self) -> RobotAction:
        obs = self._last_obs
        if obs is None or not obs.is_my_turn or self._planned_uci is None or self._turn_enter_sim_time is None:
            return RobotAction.hold()

        if (obs.sim_time - self._turn_enter_sim_time) >= self.move_delay_sec:
            uci = self._planned_uci
            self._planned_uci = None
            self._turn_enter_sim_time = None
            return RobotAction.magic_move(uci)
        return RobotAction.hold()

    def close(self) -> None:
        self.engine.close()


class SafeRandomAgent(ChessAgent):
    """Random Cartesian delta action baseline (useful for testing VLA action space plumbing)."""

    def __init__(self, delta_scale: float = 0.008, seed: int = 0) -> None:
        super().__init__(name="SafeRandomAgent")
        self.delta_scale = float(delta_scale)
        self._rng = np.random.default_rng(seed)
        self._is_my_turn = False

    def on_obs(self, obs: Observation) -> None:
        self._is_my_turn = obs.is_my_turn

    def get_action(self) -> RobotAction:
        if not self._is_my_turn:
            return RobotAction.hold()
        vec7 = np.zeros(7, dtype=np.float64)
        vec7[:3] = self._rng.uniform(-self.delta_scale, self.delta_scale, size=3)
        vec7[6] = float(self._rng.uniform(0.0, 1.0) > 0.5)
        return RobotAction.from_vla_vector(vec7, action_type="ee_delta", frame="base")


register_agent(
    "human",
    lambda name="HumanPlayer", **kw: HumanMagicAgent(name=str(name)),
)
register_agent(
    "magic",
    lambda seed=0, delay="1.5", depth=None, engine=None, **kw: MagicAgent(
        move_delay_sec=float(delay),
        engine_spec=(
            str(engine)
            if engine is not None
            else (f"builtin:depth={depth}" if depth is not None else "native")
        ),
        seed=int(seed),
    ),
)
register_agent(
    "magic_1000",
    lambda seed=0, delay="0.0", elo="1000", **kw: MagicAgent(
        move_delay_sec=float(delay),
        engine_spec=f"calibrated:elo={elo}",
        seed=int(seed),
        name=f"Magic{int(float(elo))}Anchor",
    ),
)
register_agent(
    "magic_1500",
    lambda seed=0, delay="0.0", elo="1500", **kw: MagicAgent(
        move_delay_sec=float(delay),
        engine_spec=f"calibrated:elo={elo}",
        seed=int(seed),
        name=f"Magic{int(float(elo))}Anchor",
    ),
)
register_agent(
    "magic_apex",
    lambda seed=0, delay="0.0", depth="14", time="0.085", **kw: MagicAgent(
        move_delay_sec=float(delay),
        engine_spec=f"native:depth={int(float(depth))},time={float(time)},endgame=1",
        seed=int(seed),
        name="MagicApexBrain",
    ),
)


def _make_magic_stockfish(
    seed: int = 0,
    delay: str = "0.0",
    elo: Optional[str] = "1500",
    skill: Optional[str] = None,
    movetime: str = "45",
    **kw: object,
) -> MagicAgent:
    parts = [f"movetime={int(float(movetime))}"]
    if skill is not None and str(skill).strip() != "":
        parts.append(f"skill={int(float(skill))}")
        label = f"MagicSFSkill{int(float(skill))}"
    elif elo is not None and str(elo).strip() != "":
        e_int = int(float(elo))
        parts.append(f"elo={e_int}")
        label = f"MagicSF{e_int}"
    else:
        label = "MagicSFFull"
    return MagicAgent(
        move_delay_sec=float(delay),
        engine_spec="stockfish:" + ",".join(parts),
        seed=int(seed),
        name=label,
    )


register_agent("magic_sf", _make_magic_stockfish)
for _sf_elo in (1320, 1500, 1800, 2000, 2200, 2500):
    register_agent(
        f"magic_sf{_sf_elo}",
        lambda seed=0, delay="0.0", movetime="45", _e=_sf_elo, **kw: _make_magic_stockfish(
            seed=int(seed),
            delay=str(delay),
            elo=str(_e),
            movetime=str(movetime),
        ),
    )
register_agent(
    "random",
    lambda seed=0, scale="0.008", **kw: SafeRandomAgent(
        delta_scale=float(scale),
        seed=int(seed),
    ),
)
