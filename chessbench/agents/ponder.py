"""Asynchronous background chess pondering thread pool for off-turn thinking & pre-positioning."""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

from chessbench.chess_core import (
    ChessEngine,
    ChessState,
    Move,
    SharedTranspositionTable,
    make_chess_engine,
)
from chessbench.config import Color


class AsyncChessPonderer:
    """Persistent background worker that ponders replies during the opponent's turn.

    Provides:
      - `lookup_reply(fen)`: O(1) non-blocking lookup of precomputed best move if `fen` was pondered.
      - `predicted_own_move()`: Best guess of our *next* move (reply to opponent's #1 top candidate move),
        allowing the robot to physically pre-position outside the board airspace during the opponent's turn!
      - Optional `shared_tt`: shares Zobrist Transposition Table directly with the on-turn engine so even
        un-cached opponent replies hit pre-searched subtrees in <1 ms!
    """

    def __init__(
        self,
        engine_spec: str = "builtin:depth=2",
        max_candidates: int = 8,
        seed: int = 0,
        shared_tt: Optional[SharedTranspositionTable] = None,
    ) -> None:
        self._ponder_engine: ChessEngine = make_chess_engine(
            engine_spec, seed=seed + 101, shared_tt=shared_tt
        )
        self.max_candidates = max_candidates

        self._lock = threading.Lock()
        self._target_opp_fen: Optional[str] = None
        self._initial_fen: Optional[str] = None
        self._move_history_uci: Tuple[str, ...] = ()
        self._my_color: Color = Color.WHITE
        self._time_left: float = 30.0

        self._reply_cache: Dict[str, Move] = {}
        self._predicted_move: Optional[Move] = None
        self._predicted_opp_fen: Optional[str] = None
        self._pondered_pairs: List[Tuple[Move, Move, float]] = []
        self._active_computing_fen: Optional[str] = None

        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pause_abort = threading.Event()
        # Cooperatively yield the CPython GIL every 4 ms during background pondering so the
        # simulation, MuJoCo renderer, and Web UI MJPEG stream never experience 300-500 ms freezes!
        if hasattr(self._ponder_engine, "_ponder_yield_every_sec"):
            self._ponder_engine._ponder_yield_every_sec = 0.004  # type: ignore[attr-defined]
            self._ponder_engine._ponder_sleep_sec = 0.010        # type: ignore[attr-defined]
            self._ponder_engine._abort_event = self._pause_abort # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def pause_for_own_turn(self) -> None:
        """Immediately abort any stale background search as soon as our own turn starts."""
        self._pause_abort.set()
        if hasattr(self._ponder_engine, "request_abort"):
            self._ponder_engine.request_abort()  # type: ignore[attr-defined]

    def update_opponent_turn(
        self,
        opp_turn_fen: str,
        my_color: Color,
        time_left_sec: float,
        initial_fen: Optional[str] = None,
        move_history_uci: Optional[Sequence[str]] = None,
    ) -> None:
        """Notify background worker of the current board FEN & move history during the opponent's turn."""
        with self._lock:
            if self._target_opp_fen == opp_turn_fen:
                return
            self._target_opp_fen = opp_turn_fen
            if initial_fen is not None:
                self._initial_fen = initial_fen
            if move_history_uci is not None:
                self._move_history_uci = tuple(move_history_uci)
            self._my_color = my_color
            self._time_left = time_left_sec
            self._predicted_move = None
            self._predicted_opp_fen = None
            self._pondered_pairs = []
        self._pause_abort.clear()
        if hasattr(self._ponder_engine, "clear_abort"):
            self._ponder_engine.clear_abort()  # type: ignore[attr-defined]
        self._wake.set()

    def lookup_reply(self, my_turn_fen: str) -> Optional[Move]:
        with self._lock:
            return self._reply_cache.get(my_turn_fen)

    def predicted_own_move(self) -> Optional[Move]:
        with self._lock:
            return self._predicted_move

    def predicted_board_fen(self) -> Optional[str]:
        with self._lock:
            return self._predicted_opp_fen

    def pondered_candidates(self) -> List[Tuple[Move, Move, float]]:
        """Return list of `(opp_move, our_reply, prob_weight)` pondered for the current opponent turn."""
        with self._lock:
            return list(self._pondered_pairs)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=0.05)
            self._wake.clear()
            if self._stop.is_set():
                break

            with self._lock:
                opp_fen = self._target_opp_fen
                init_fen = self._initial_fen
                hist_uci = self._move_history_uci
                t_left = self._time_left

            if opp_fen is None or opp_fen == self._active_computing_fen or self._pause_abort.is_set():
                continue

            # Instant ~4 ms depth-4 seed pass for zero-GIL NativeChessEngine so `pondered_candidates()`
            # populates on tick 1 (~10 ms) of the opponent's turn — letting off-turn pre-positioning sprint
            # immediately to the predicted flank/front-edge instead of waiting for the 65 ms sleep + deep search!
            if hasattr(self._ponder_engine, "request_abort") and hasattr(self._ponder_engine, "rank_root_moves"):
                try:
                    import math as _math

                    seed_st = (
                        ChessState.reconstruct_with_history(init_fen, list(hist_uci), fallback_fen=opp_fen)
                        if (init_fen is not None and hist_uci)
                        else ChessState.from_fen(opp_fen)
                    )
                    if seed_st.legal_moves() and not self._pause_abort.is_set():
                        q_opp = self._ponder_engine.rank_root_moves(  # type: ignore[attr-defined]
                            seed_st,
                            max_depth_override=4,
                            budget_override_sec=0.004,
                            eval_margin_cp=180,
                            initial_fen=init_fen,
                            move_history_uci=hist_uci,
                        )
                        if q_opp and not self._pause_abort.is_set():
                            top_q_cp = float(q_opp[0][1])
                            seed_pairs: List[Tuple[Move, Move, float]] = []
                            for o_m, o_cp in q_opp[:3]:
                                if self._pause_abort.is_set():
                                    break
                                nxt_q = seed_st.copy()
                                nxt_q.apply_move(o_m)
                                if nxt_q.outcome() is not None:
                                    continue
                                r_q = self._ponder_engine.rank_root_moves(  # type: ignore[attr-defined]
                                    nxt_q,
                                    max_depth_override=4,
                                    budget_override_sec=0.003,
                                    eval_margin_cp=0,
                                    initial_fen=init_fen,
                                    move_history_uci=[*hist_uci, o_m.uci],
                                )
                                if r_q:
                                    w_q = _math.exp(max(-450.0, float(o_cp) - top_q_cp) / 90.0)
                                    seed_pairs.append((o_m, r_q[0][0], w_q))
                            if seed_pairs and not self._pause_abort.is_set():
                                with self._lock:
                                    if self._target_opp_fen == opp_fen and not self._pondered_pairs:
                                        self._pondered_pairs = seed_pairs
                                        self._predicted_move = seed_pairs[0][1]
                except Exception:
                    pass

            # Brief 65 ms head-start after a turn switch so the clock-press render, opponent's
            # `_plan_turn`, and our off-turn retraction finish with zero CPython GIL contention!
            if self._stop.wait(timeout=0.065):
                break
            if self._pause_abort.is_set():
                continue
            with self._lock:
                if self._target_opp_fen != opp_fen:
                    continue

            self._active_computing_fen = opp_fen
            try:
                if init_fen is not None and hist_uci:
                    opp_state = ChessState.reconstruct_with_history(init_fen, list(hist_uci), fallback_fen=opp_fen)
                else:
                    opp_state = ChessState.from_fen(opp_fen)
                legal_opp = opp_state.legal_moves()
                if not legal_opp:
                    continue

                # Rank opponent's most likely strong moves (not raw square-order a7a6/a7a5!) so top-6 replies hit ~85%+ of turns!
                opp_scores_cp: Dict[str, float] = {}
                if hasattr(self._ponder_engine, "rank_root_moves"):
                    rank_kw = {"time_left_sec": min(1.5, t_left), "eval_margin_cp": 220}
                    if init_fen is not None and hasattr(self._ponder_engine, "request_abort"):
                        rank_kw["initial_fen"] = init_fen
                        rank_kw["move_history_uci"] = hist_uci
                    ranked_opp = self._ponder_engine.rank_root_moves(  # type: ignore[attr-defined]
                        opp_state,
                        **rank_kw,
                    )
                    ranked_mvs = [m for m, _ in ranked_opp]
                    for m_r, cp_r in ranked_opp:
                        opp_scores_cp[m_r.uci] = float(cp_r)
                    seen = {m.uci for m in ranked_mvs}
                    ordered = ranked_mvs + [m for m in legal_opp if m.uci not in seen]
                else:
                    pv_opp = self._ponder_engine.select_move(opp_state, time_left_sec=min(1.5, t_left))
                    opp_scores_cp[pv_opp.uci] = 0.0
                    ordered = [pv_opp] + [m for m in legal_opp if m != pv_opp]

                top_cp = opp_scores_cp.get(ordered[0].uci, 0.0)
                import math

                for idx, opp_mv in enumerate(ordered[: self.max_candidates]):
                    # Abort early if game moved on to a different FEN or became our own turn
                    with self._lock:
                        if self._target_opp_fen != opp_fen or self._stop.is_set() or self._pause_abort.is_set():
                            break
                    nxt = opp_state.copy()
                    nxt.apply_move(opp_mv)
                    if nxt.outcome() is not None:
                        continue
                    nxt_fen = nxt.to_fen()
                    if init_fen is not None and hasattr(self._ponder_engine, "request_abort"):
                        reply_ranked = self._ponder_engine.rank_root_moves(  # type: ignore[attr-defined]
                            nxt,
                            time_left_sec=t_left,
                            initial_fen=init_fen,
                            move_history_uci=[*hist_uci, opp_mv.uci],
                        )
                        reply = reply_ranked[0][0]
                    else:
                        reply = self._ponder_engine.select_move(nxt, time_left_sec=t_left)
                    if self._pause_abort.is_set() or self._stop.is_set():
                        break
                    # Softmax probability weight over opponent candidate strength (temperature = 90 cp)
                    d_cp = max(-450.0, opp_scores_cp.get(opp_mv.uci, top_cp - 180.0) - top_cp)
                    w_cand = math.exp(d_cp / 90.0)
                    with self._lock:
                        self._reply_cache[nxt_fen] = reply
                        if idx == 0:
                            self._pondered_pairs = [(opp_mv, reply, w_cand)]
                            self._predicted_move = reply
                            self._predicted_opp_fen = nxt_fen
                        else:
                            self._pondered_pairs.append((opp_mv, reply, w_cand))
                    time.sleep(0.010)
            except Exception:
                pass

    def close(self) -> None:
        self._stop.set()
        self._pause_abort.set()
        if hasattr(self._ponder_engine, "request_abort"):
            self._ponder_engine.request_abort()  # type: ignore[attr-defined]
        self._wake.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._ponder_engine.close()
