"""Chess engines for ChessBench: fast built-in alpha-beta engine, random, and UCI (Stockfish)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import random
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

from chessbench.config import Color, PieceType
from .rules import ChessState, Move, square_to_file_rank


class ChessEngine(ABC):
    """Interface for any chess move selector."""

    @abstractmethod
    def select_move(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
    ) -> Move:
        """Choose a legal move for `state.turn`."""

    def close(self) -> None:
        pass


class RandomChessEngine(ChessEngine):
    """Uniform random legal move engine (useful as sanity baseline)."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_move(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
    ) -> Move:
        moves = state.legal_moves()
        if not moves:
            raise ValueError("No legal moves available")
        return self._rng.choice(moves)


# Piece material values (centipawns)
_PIECE_VALUES: Dict[str, int] = {
    "P": 100,
    "N": 320,
    "B": 330,
    "R": 500,
    "Q": 900,
    "K": 20000,
}

# Piece-square tables from White's perspective (rank 8 at row 0 down to rank 1 at row 7)
_PST_RAW: Dict[str, Tuple[int, ...]] = {
    "P": (
         0,  0,  0,  0,  0,  0,  0,  0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
         5,  5, 10, 25, 25, 10,  5,  5,
         0,  0,  0, 20, 20,  0,  0,  0,
         5, -5,-10,  0,  0,-10, -5,  5,
         5, 10, 10,-20,-20, 10, 10,  5,
         0,  0,  0,  0,  0,  0,  0,  0,
    ),
    "N": (
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50,
    ),
    "B": (
        -20,-10,-10,-10,-10,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5, 10, 10,  5,  0,-10,
        -10,  5,  5, 10, 10,  5,  5,-10,
        -10,  0, 10, 10, 10, 10,  0,-10,
        -10, 10, 10, 10, 10, 10, 10,-10,
        -10,  5,  0,  0,  0,  0,  5,-10,
        -20,-10,-10,-10,-10,-10,-10,-20,
    ),
    "R": (
          0,  0,  0,  0,  0,  0,  0,  0,
          5, 10, 10, 10, 10, 10, 10,  5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
         -5,  0,  0,  0,  0,  0,  0, -5,
          0,  0,  0,  5,  5,  0,  0,  0,
    ),
    "Q": (
        -20,-10,-10, -5, -5,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5,  5,  5,  5,  0,-10,
         -5,  0,  5,  5,  5,  5,  0, -5,
          0,  0,  5,  5,  5,  5,  0, -5,
        -10,  5,  5,  5,  5,  5,  0,-10,
        -10,  0,  5,  0,  0,  0,  0,-10,
        -20,-10,-10, -5, -5,-10,-10,-20,
    ),
    "K": (
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -20,-30,-30,-40,-40,-30,-30,-20,
        -10,-20,-20,-20,-20,-20,-20,-10,
         20, 20,  0,  0,  0,  0, 20, 20,
         20, 30, 10,  0,  0, 10, 30, 20,
    ),
}

# Precompute tables indexed directly by 0..63 (sq = rank*8 + file)
_WHITE_TABLE: Dict[str, List[int]] = {}
_BLACK_TABLE: Dict[str, List[int]] = {}
for _pt, _tbl in _PST_RAW.items():
    w_arr = [0] * 64
    b_arr = [0] * 64
    for _sq in range(64):
        _f, _r = square_to_file_rank(_sq)
        w_idx = (7 - _r) * 8 + _f
        b_idx = _r * 8 + _f
        w_arr[_sq] = _PIECE_VALUES[_pt] + _tbl[w_idx]
        b_arr[_sq] = _PIECE_VALUES[_pt] + _tbl[b_idx]
    _WHITE_TABLE[_pt] = w_arr
    _BLACK_TABLE[_pt.lower()] = b_arr


def evaluate_state(state: ChessState) -> int:
    """Static evaluation in centipawns from `state.turn`'s perspective."""
    score_white = 0
    for sq, ch in enumerate(state.board):
        if ch is None:
            continue
        if ch.isupper():
            score_white += _WHITE_TABLE[ch][sq]
        else:
            score_white -= _BLACK_TABLE[ch][sq]
    return score_white if state.turn == Color.WHITE else -score_white


class BuiltinChessEngine(ChessEngine):
    """Fast pure-Python alpha-beta + quiescence engine designed for low-latency bullet chess."""

    def __init__(
        self,
        max_depth: int = 2,
        max_time_sec: float = 0.15,
        noise_cp: int = 8,
        seed: int = 0,
    ) -> None:
        self.max_depth = max_depth
        self.max_time_sec = max_time_sec
        self.noise_cp = noise_cp
        self._rng = random.Random(seed)
        self._deadline: float = float("inf")
        self._ponder_yield_every_sec: float = 0.0
        self._ponder_sleep_sec: float = 0.0
        self._next_yield_wall: float = float("inf")
        self._abort_event: Optional[Any] = None

    def _should_stop_or_yield(self) -> bool:
        now = time.perf_counter()
        if self._abort_event is not None and self._abort_event.is_set():
            return True
        if self._ponder_yield_every_sec > 0.0 and now >= self._next_yield_wall:
            t0 = now
            time.sleep(self._ponder_sleep_sec)
            dt = time.perf_counter() - t0
            self._deadline += dt
            self._next_yield_wall = time.perf_counter() + self._ponder_yield_every_sec
            if self._abort_event is not None and self._abort_event.is_set():
                return True
            return time.perf_counter() >= self._deadline
        return now >= self._deadline

    def _move_order_score(self, state: ChessState, mv: Move) -> int:
        score = 0
        victim = state.board[mv.to_sq]
        attacker = state.board[mv.from_sq]
        if victim is not None and attacker is not None:
            score += 10 * _PIECE_VALUES[victim.upper()] - _PIECE_VALUES[attacker.upper()]
        if mv.promotion is not None:
            score += _PIECE_VALUES[mv.promotion.value]
        if mv.is_castling:
            score += 60
        if mv.is_en_passant:
            score += 900
        return score

    def _quiescence(self, state: ChessState, alpha: int, beta: int, qdepth: int = 2) -> int:
        stand_pat = evaluate_state(state)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if qdepth <= 0 or self._should_stop_or_yield():
            return stand_pat

        # Consider tactical captures / promotions
        mover = state.turn
        tactical: List[Move] = []
        for mv in state.pseudo_legal_moves():
            if state.board[mv.to_sq] is not None or mv.promotion is not None or mv.is_en_passant:
                tactical.append(mv)
        tactical.sort(key=lambda m: self._move_order_score(state, m), reverse=True)

        for mv in tactical:
            nxt = state.copy()
            nxt._apply_unchecked(mv, record_history=False)
            if nxt.in_check(mover):
                continue
            score = -self._quiescence(nxt, -beta, -alpha, qdepth - 1)
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _negamax(self, state: ChessState, depth: int, alpha: int, beta: int, ply: int) -> int:
        if ply > 0 and state.position_counts.get(state.repetition_key(), 0) >= 3:
            return 0
        if state.halfmove_clock >= 100:
            return 0

        if depth <= 0 or self._should_stop_or_yield():
            return self._quiescence(state, alpha, beta, qdepth=2)

        legal = state.legal_moves()
        if not legal:
            if state.in_check(state.turn):
                return -19000 + ply
            return 0

        legal.sort(key=lambda m: self._move_order_score(state, m), reverse=True)
        best = -30000
        for mv in legal:
            nxt = state.copy()
            nxt._apply_unchecked(mv, record_history=True)
            val = -self._negamax(nxt, depth - 1, -beta, -alpha, ply + 1)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta or self._should_stop_or_yield():
                break
        return best

    def select_move(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
    ) -> Move:
        legal = state.legal_moves()
        if not legal:
            raise ValueError("No legal moves available")
        if len(legal) == 1:
            return legal[0]

        budget = self.max_time_sec
        if time_left_sec is not None:
            budget = min(budget, max(0.01, time_left_sec * 0.04))
        self._deadline = time.perf_counter() + budget
        self._next_yield_wall = (
            time.perf_counter() + self._ponder_yield_every_sec
            if self._ponder_yield_every_sec > 0.0
            else float("inf")
        )

        if self.noise_cp > 0:
            self._rng.shuffle(legal)
        legal.sort(key=lambda m: self._move_order_score(state, m), reverse=True)
        best_move = legal[0]

        for depth in range(1, self.max_depth + 1):
            if time.perf_counter() >= self._deadline and depth > 1:
                break
            cur_best = best_move
            cur_best_score = -30000
            alpha = -30000
            beta = 30000
            for mv in legal:
                nxt = state.copy()
                nxt._apply_unchecked(mv, record_history=True)
                score = -self._negamax(nxt, depth - 1, -beta, -alpha, ply=1)
                if score > cur_best_score:
                    cur_best_score = score
                    cur_best = mv
                if score > alpha:
                    alpha = score
                if time.perf_counter() >= self._deadline and depth > 1:
                    break
            best_move = cur_best
            # Put PV move first for next iteration
            legal.remove(best_move)
            legal.insert(0, best_move)

        return best_move


def find_stockfish_binary(binary_path: str = "stockfish") -> str:
    """Resolve a UCI binary path, auto-discovering ChessBench's bundled Stockfish binary."""
    import os
    from pathlib import Path
    import shutil

    raw = (binary_path or "stockfish").strip()
    if raw and os.path.isfile(raw) and os.access(raw, os.X_OK):
        return raw
    if raw in ("", "stockfish"):
        bundled = Path(__file__).resolve().parent / "bin" / "stockfish"
        if bundled.is_file() and os.access(str(bundled), os.X_OK):
            return str(bundled)
    found = shutil.which(raw or "stockfish")
    if found:
        return found
    raise FileNotFoundError(
        f"UCI chess engine binary {raw!r} not found (checked bundled chessbench/chess_core/bin/stockfish and PATH)"
    )


def stockfish_available() -> bool:
    try:
        find_stockfish_binary("stockfish")
        return True
    except FileNotFoundError:
        return False


class UCIChessEngine(ChessEngine):
    """External UCI engine adapter (e.g. Stockfish 17 with calibrated `UCI_LimitStrength` / `UCI_Elo`)."""

    def __init__(
        self,
        binary_path: str = "stockfish",
        movetime_ms: int = 45,
        uci_elo: Optional[int] = None,
        skill_level: Optional[int] = None,
        threads: int = 1,
        hash_mb: int = 16,
    ) -> None:
        self.binary_path = find_stockfish_binary(binary_path)
        self.movetime_ms = int(max(5, movetime_ms))
        self.requested_elo = int(uci_elo) if uci_elo is not None else None
        self.skill_level = int(skill_level) if skill_level is not None else None
        self.threads = int(max(1, threads))
        self.hash_mb = int(max(1, hash_mb))
        self.uci_elo_min = 1320
        self.uci_elo_max = 3190
        self.effective_elo: Optional[int] = None
        self._lock = threading.Lock()
        self._last_fullmove = -1
        self._cur_multipv = 1

        self._proc = subprocess.Popen(
            [self.binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        uci_lines = self._wait_for_lines("uciok")
        for ln in uci_lines:
            if "name UCI_Elo" in ln and "min " in ln and "max " in ln:
                parts = ln.split()
                try:
                    self.uci_elo_min = int(parts[parts.index("min") + 1])
                    self.uci_elo_max = int(parts[parts.index("max") + 1])
                except (ValueError, IndexError):
                    pass

        self._send(f"setoption name Threads value {self.threads}")
        self._send(f"setoption name Hash value {self.hash_mb}")
        if self.requested_elo is not None:
            clamped = int(max(self.uci_elo_min, min(self.uci_elo_max, self.requested_elo)))
            self.effective_elo = clamped
            self._send("setoption name UCI_LimitStrength value true")
            self._send(f"setoption name UCI_Elo value {clamped}")
        elif self.skill_level is not None:
            sk = int(max(0, min(20, self.skill_level)))
            self._send("setoption name UCI_LimitStrength value false")
            self._send(f"setoption name Skill Level value {sk}")
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def _wait_for_lines(self, token: str) -> List[str]:
        assert self._proc.stdout is not None
        lines: List[str] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(f"UCI engine {self.binary_path} exited unexpectedly")
            line = line.strip()
            lines.append(line)
            if line.startswith(token):
                return lines

    def _wait_for(self, token: str) -> str:
        return self._wait_for_lines(token)[-1]

    def select_move(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
        initial_fen: Optional[str] = None,
        move_history_uci: Optional[Sequence[str]] = None,
    ) -> Move:
        mt = self.movetime_ms
        if time_left_sec is not None:
            mt = min(mt, max(10, int(time_left_sec * 30)))
        with self._lock:
            if state.fullmove_number <= 1 and self._last_fullmove > 1:
                self._send("ucinewgame")
                self._send("isready")
                self._wait_for("readyok")
            if self._cur_multipv != 1:
                self._send("setoption name MultiPV value 1")
                self._cur_multipv = 1
            self._last_fullmove = state.fullmove_number
            if initial_fen and move_history_uci:
                hist_s = " ".join(move_history_uci)
                self._send(f"position fen {initial_fen} moves {hist_s}")
            else:
                self._send(f"position fen {state.to_fen()}")
            self._send(f"go movetime {mt}")
            best_line = self._wait_for("bestmove")
        uci_str = best_line.split()[1]
        return state.resolve_uci(uci_str)

    def rank_root_moves(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
        max_depth_override: Optional[int] = None,
        budget_override_sec: Optional[float] = None,
        eval_margin_cp: Optional[int] = None,
        initial_fen: Optional[str] = None,
        move_history_uci: Optional[Sequence[str]] = None,
        multipv: int = 4,
    ) -> List[Tuple[Move, int]]:
        """Rank top root candidate moves via UCI MultiPV so embodied agents can trade centipawns vs travel time."""
        del max_depth_override, eval_margin_cp
        legal = state.legal_moves()
        if not legal:
            return []
        if len(legal) == 1:
            return [(legal[0], 0)]

        mt = self.movetime_ms
        if budget_override_sec is not None:
            mt = min(mt, max(8, int(round(float(budget_override_sec) * 1000.0))))
        if time_left_sec is not None:
            mt = min(mt, max(8, int(float(time_left_sec) * 30.0)))
        k_pv = max(1, min(int(multipv), len(legal)))

        with self._lock:
            if state.fullmove_number <= 1 and self._last_fullmove > 1:
                self._send("ucinewgame")
                self._send("isready")
                self._wait_for("readyok")
            if self._cur_multipv != k_pv:
                self._send(f"setoption name MultiPV value {k_pv}")
                self._cur_multipv = k_pv
            self._last_fullmove = state.fullmove_number
            if initial_fen and move_history_uci:
                hist_s = " ".join(move_history_uci)
                self._send(f"position fen {initial_fen} moves {hist_s}")
            else:
                self._send(f"position fen {state.to_fen()}")
            self._send(f"go movetime {mt}")
            lines = self._wait_for_lines("bestmove")

        best_uci: Optional[str] = None
        by_depth: Dict[int, Dict[int, Tuple[str, int]]] = {}
        for ln in lines:
            if ln.startswith("bestmove"):
                parts = ln.split()
                if len(parts) >= 2:
                    best_uci = parts[1]
                continue
            if not ln.startswith("info ") or " pv " not in ln or " score " not in ln:
                continue
            parts = ln.split()
            try:
                d_idx = parts.index("depth")
                depth = int(parts[d_idx + 1])
                mpv = int(parts[parts.index("multipv") + 1]) if "multipv" in parts else 1
                s_idx = parts.index("score")
                s_kind = parts[s_idx + 1]
                s_val = int(parts[s_idx + 2])
                if s_kind == "mate":
                    score_cp = (20000 - s_val) if s_val > 0 else (-20000 - s_val)
                else:
                    score_cp = s_val
                pv_idx = parts.index("pv")
                mv_uci = parts[pv_idx + 1]
            except (ValueError, IndexError):
                continue
            by_depth.setdefault(depth, {})[mpv] = (mv_uci, score_cp)

        chosen: List[Tuple[str, int]] = []
        if by_depth:
            # Prefer deepest iteration that evaluated at least min(2, k_pv) PVs, else deepest overall
            depths_desc = sorted(by_depth.keys(), reverse=True)
            pick_d = depths_desc[0]
            for d in depths_desc:
                if len(by_depth[d]) >= min(2, k_pv):
                    pick_d = d
                    break
            chosen = [by_depth[pick_d][k] for k in sorted(by_depth[pick_d].keys())]

        ranked: List[Tuple[Move, int]] = []
        seen_uci = set()
        for mv_u, cp in chosen:
            if mv_u in seen_uci:
                continue
            try:
                mv_obj = state.resolve_uci(mv_u)
                ranked.append((mv_obj, int(cp)))
                seen_uci.add(mv_u)
            except Exception:
                continue
        if not ranked and best_uci:
            ranked.append((state.resolve_uci(best_uci), 0))
        elif not ranked:
            ranked.append((legal[0], 0))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    def close(self) -> None:
        with self._lock:
            if self._proc.poll() is None:
                try:
                    self._send("quit")
                    self._proc.wait(timeout=1.0)
                except Exception:
                    self._proc.kill()


# ==============================================================================
# High-Speed Tactical & Endgame Engine (Zobrist TT + PVS/LMR + Mop-Up + Book)
# ==============================================================================

_KING_EG_RAW: Tuple[int, ...] = (
    -50, -35, -25, -20, -20, -25, -35, -50,
    -35, -15,   0,   5,   5,   0, -15, -35,
    -25,   0,  20,  28,  28,  20,   0, -25,
    -20,   5,  28,  38,  38,  28,   5, -20,
    -20,   5,  28,  38,  38,  28,   5, -20,
    -25,   0,  20,  28,  28,  20,   0, -25,
    -35, -15,   0,   5,   5,   0, -15, -35,
    -50, -35, -25, -20, -20, -25, -35, -50,
)
_WHITE_KING_EG = [0] * 64
_BLACK_KING_EG = [0] * 64
_CENTER_MANHATTAN = [0] * 64
_SQ_FILE = [0] * 64
_SQ_RANK = [0] * 64
for _sq_i in range(64):
    _fi, _ri = square_to_file_rank(_sq_i)
    _SQ_FILE[_sq_i] = _fi
    _SQ_RANK[_sq_i] = _ri
    _WHITE_KING_EG[_sq_i] = _PIECE_VALUES["K"] + _KING_EG_RAW[(7 - _ri) * 8 + _fi]
    _BLACK_KING_EG[_sq_i] = _PIECE_VALUES["K"] + _KING_EG_RAW[_ri * 8 + _fi]
    _CENTER_MANHATTAN[_sq_i] = abs(2 * _fi - 7) + abs(2 * _ri - 7)  # 2 (center) .. 14 (corner)

_PASSED_PAWN_BONUS = (0, 12, 24, 48, 88, 150, 235, 0)
_PHASE_WEIGHTS: Dict[str, int] = {"N": 1, "B": 1, "R": 2, "Q": 4, "n": 1, "b": 1, "r": 2, "q": 4}

# Deterministic 64-bit Zobrist keys
_ZOBRIST_RNG = random.Random(0xC4E55BE4C42026)
_ZOBRIST_PIECE: Dict[str, Tuple[int, ...]] = {
    ch: tuple(_ZOBRIST_RNG.getrandbits(64) for _ in range(64))
    for ch in "PNBRQKpnbrqk"
}
_ZOBRIST_BLACK_TURN: int = _ZOBRIST_RNG.getrandbits(64)
_ZOBRIST_CASTLE: Dict[str, int] = {ch: _ZOBRIST_RNG.getrandbits(64) for ch in "KQkq"}
_ZOBRIST_EP: Tuple[int, ...] = tuple(_ZOBRIST_RNG.getrandbits(64) for _ in range(64))

# TT bound flags
_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2

# Compact bullet-optimized opening book keyed by `<board> <turn> <castling>`
# Prioritizes rapid central control, single-piece minor development, king safety, and sharp tactical pressure.
_OPENING_BOOK: Dict[str, Tuple[str, ...]] = {
    # White Move 1
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq": ("e2e4", "d2d4"),
    # Black vs 1.e4
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq": ("e7e5", "c7c5"),
    # Black vs 1.d4
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq": ("d7d5", "g8f6"),
    # Black vs 1.Nf3 / 1.c4
    "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq": ("d7d5", "g8f6"),
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq": ("e7e5", "g8f6"),
    # Open Game 1.e4 e5
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": ("g1f3",),
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq": ("b8c6",),
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq": ("f1c4", "d2d4"),
    # Italian / Two Knights
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq": ("g8f6", "f8c5"),
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq": ("d2d3", "b1c3", "f3g5"),
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq": ("c2c3", "b1c3", "e1g1"),
    # Scotch Game
    "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq": ("e5d4",),
    "r1bqkbnr/pppp1ppp/2n5/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq": ("f3d4",),
    # Petroff Defense
    "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq": ("f3e5", "b1c3"),
    # Sicilian Defense 1.e4 c5
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": ("g1f3",),
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq": ("d7d6", "b8c6"),
    "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq": ("d2d4",),
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq": ("d2d4", "f1b5"),
    "rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq": ("f3d4",),
    # French & Caro-Kann
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": ("d2d4",),
    "rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq": ("d7d5",),
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": ("d2d4",),
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq": ("b1c3", "e4d5"),
    # Scandinavian 1.e4 d5
    "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq": ("e4d5",),
    # Queen's Gambit & Indian
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq": ("c2c4", "g1f3"),
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq": ("e7e6", "c7c6"),
    "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq": ("b1c3", "g1f3"),
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq": ("c2c4", "g1f3"),
    "rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq": ("e7e6", "g7g6"),
    # Scholar's Mate Defense (1.e4 e5 2.Qh5 / 2.Bc4 Nc6 3.Qh5)
    "rnbqkbnr/pppp1ppp/8/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq": ("b8c6",),
    "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq": ("g7g6", "d8e7"),
}


def compute_zobrist_hash(state: ChessState) -> int:
    """Compute 64-bit Zobrist hash of `state`."""
    h = 0
    z_p = _ZOBRIST_PIECE
    for sq, ch in enumerate(state.board):
        if ch is not None:
            h ^= z_p[ch][sq]
    if state.turn == Color.BLACK:
        h ^= _ZOBRIST_BLACK_TURN
    for c_ch in state.castling_rights:
        h ^= _ZOBRIST_CASTLE[c_ch]
    if state.ep_square is not None:
        h ^= _ZOBRIST_EP[state.ep_square]
    return h


def evaluate_advanced(state: ChessState) -> int:
    """Tapered middlegame/endgame evaluation with passed pawns, bishop pair, king shield, & checkmate mop-up."""
    board = state.board
    mg_white = 0
    eg_white = 0
    phase = 0
    w_bishops = 0
    b_bishops = 0
    w_king_sq = 4
    b_king_sq = 60
    w_pawns: List[int] = []
    b_pawns: List[int] = []
    w_heavies: List[Tuple[int, int]] = []
    b_heavies: List[Tuple[int, int]] = []
    w_non_king_mat = 0
    b_non_king_mat = 0

    w_tbl = _WHITE_TABLE
    b_tbl = _BLACK_TABLE
    pw = _PHASE_WEIGHTS

    for sq, ch in enumerate(board):
        if ch is None:
            continue
        if ch.isupper():
            val_mg = w_tbl[ch][sq]
            mg_white += val_mg
            if ch == "K":
                w_king_sq = sq
                eg_white += _WHITE_KING_EG[sq]
            else:
                eg_white += val_mg
                w_non_king_mat += _PIECE_VALUES[ch]
                if ch == "P":
                    w_pawns.append(sq)
                else:
                    phase += pw[ch]
                    if ch == "B":
                        w_bishops += 1
                    elif ch == "Q":
                        w_heavies.append((sq, 4))
                    elif ch == "R":
                        w_heavies.append((sq, 2))
        else:
            val_mg = b_tbl[ch][sq]
            mg_white -= val_mg
            if ch == "k":
                b_king_sq = sq
                eg_white -= _BLACK_KING_EG[sq]
            else:
                eg_white -= val_mg
                b_non_king_mat += _PIECE_VALUES[ch.upper()]
                if ch == "p":
                    b_pawns.append(sq)
                else:
                    phase += pw[ch]
                    if ch == "b":
                        b_bishops += 1
                    elif ch == "q":
                        b_heavies.append((sq, 4))
                    elif ch == "r":
                        b_heavies.append((sq, 2))

    if phase > 24:
        phase = 24
    eg_weight = 24 - phase

    # Bishop pair bonus
    bonus = 0
    if w_bishops >= 2:
        bonus += 28
    if b_bishops >= 2:
        bonus -= 28

    # Passed pawn evaluation (stronger as endgame approaches)
    if w_pawns or b_pawns:
        b_pawn_files = [0] * 8  # min rank of black pawn? For White passed pawn on (wf, wr), need NO black pawn on wf-1..wf+1 with br > wr!
        b_max_rank = [-1] * 8
        for bsq in b_pawns:
            bf = _SQ_FILE[bsq]
            br = _SQ_RANK[bsq]
            if br > b_max_rank[bf]:
                b_max_rank[bf] = br
        w_min_rank = [8] * 8
        for wsq in w_pawns:
            wf = _SQ_FILE[wsq]
            wr = _SQ_RANK[wsq]
            if wr < w_min_rank[wf]:
                w_min_rank[wf] = wr

        for wsq in w_pawns:
            wf = _SQ_FILE[wsq]
            wr = _SQ_RANK[wsq]
            blocked = b_max_rank[wf] > wr
            if not blocked and wf > 0 and b_max_rank[wf - 1] > wr:
                blocked = True
            if not blocked and wf < 7 and b_max_rank[wf + 1] > wr:
                blocked = True
            if not blocked:
                bonus += (_PASSED_PAWN_BONUS[wr] * (8 + eg_weight)) // 32

        for bsq in b_pawns:
            bf = _SQ_FILE[bsq]
            br = _SQ_RANK[bsq]
            blocked = w_min_rank[bf] < br
            if not blocked and bf > 0 and w_min_rank[bf - 1] < br:
                blocked = True
            if not blocked and bf < 7 and w_min_rank[bf + 1] < br:
                blocked = True
            if not blocked:
                bonus -= (_PASSED_PAWN_BONUS[7 - br] * (8 + eg_weight)) // 32

    # Middlegame castled-king pawn shield bonus
    if phase >= 10:
        wkf, wkr = _SQ_FILE[w_king_sq], _SQ_RANK[w_king_sq]
        if wkr == 0 and (wkf >= 5 or wkf <= 2):
            for df in (-1, 0, 1):
                sf = wkf + df
                if 0 <= sf < 8 and board[8 + sf] == "P":
                    mg_white += 12
        bkf, bkr = _SQ_FILE[b_king_sq], _SQ_RANK[b_king_sq]
        if bkr == 7 and (bkf >= 5 or bkf <= 2):
            for df in (-1, 0, 1):
                sf = bkf + df
                if 0 <= sf < 8 and board[48 + sf] == "p":
                    mg_white -= 12

    score_white = (mg_white * phase + eg_white * eg_weight) // 24 + bonus

    # Attacking King-Hunt & Endgame Checkmate Mop-Up: drive weaker King to edge and swarm with heavy pieces!
    mat_diff = w_non_king_mat - b_non_king_mat + 100 * (len(w_pawns) - len(b_pawns))
    if mat_diff >= 200:
        bkf, bkr = _SQ_FILE[b_king_sq], _SQ_RANK[b_king_sq]
        for hsq, hw in w_heavies:
            dist_h = abs(_SQ_FILE[hsq] - bkf) + abs(_SQ_RANK[hsq] - bkr)
            score_white += hw * (14 - dist_h)
        if mat_diff >= 280:
            # Simplification incentive when materially ahead -> faster forced checkmates
            score_white += min(55, (mat_diff // 120) * (24 - phase) // 2)
        if b_non_king_mat <= 1150:
            king_dist = abs(_SQ_FILE[w_king_sq] - bkf) + abs(_SQ_RANK[w_king_sq] - bkr)
            mop = 18 * _CENTER_MANHATTAN[b_king_sq] + 9 * (14 - king_dist)
            score_white += mop
    elif mat_diff <= -200:
        wkf, wkr = _SQ_FILE[w_king_sq], _SQ_RANK[w_king_sq]
        for hsq, hw in b_heavies:
            dist_h = abs(_SQ_FILE[hsq] - wkf) + abs(_SQ_RANK[hsq] - wkr)
            score_white -= hw * (14 - dist_h)
        if mat_diff <= -280:
            score_white -= min(55, ((-mat_diff) // 120) * (24 - phase) // 2)
        if w_non_king_mat <= 1150:
            king_dist = abs(wkf - _SQ_FILE[b_king_sq]) + abs(wkr - _SQ_RANK[b_king_sq])
            mop = 18 * _CENTER_MANHATTAN[w_king_sq] + 9 * (14 - king_dist)
            score_white -= mop

    return score_white if state.turn == Color.WHITE else -score_white


class SharedTranspositionTable:
    """Lock-free / GIL-atomic fixed-size Zobrist Transposition Table shareable between Ponderer & Engine."""

    def __init__(self, size_pow2: int = 17) -> None:
        self.size = 1 << size_pow2  # 131,072 entries
        self.mask = self.size - 1
        # Tuple entry: (zobrist_key, depth, score, flag, best_move)
        self._table: List[Optional[Tuple[int, int, int, int, Optional[Move]]]] = [None] * self.size

    def probe(self, zkey: int) -> Optional[Tuple[int, int, int, int, Optional[Move]]]:
        entry = self._table[zkey & self.mask]
        if entry is not None and entry[0] == zkey:
            return entry
        return None

    def store(
        self,
        zkey: int,
        depth: int,
        score: int,
        flag: int,
        best_move: Optional[Move],
    ) -> None:
        idx = zkey & self.mask
        cur = self._table[idx]
        # Depth-preferred replacement with same-position overwrite
        if cur is None or cur[0] == zkey or depth >= cur[1] - 1:
            self._table[idx] = (zkey, depth, score, flag, best_move)

    def clear(self) -> None:
        self._table = [None] * self.size


class StrongChessEngine(ChessEngine):
    """High-ELO pure-Python chess engine with Zobrist TT, PVS/LMR, killer/history ordering, opening book, & mop-up."""

    def __init__(
        self,
        max_depth: int = 4,
        max_time_sec: float = 0.045,
        noise_cp: int = 0,
        use_book: bool = True,
        shared_tt: Optional[SharedTranspositionTable] = None,
        seed: int = 0,
    ) -> None:
        self.max_depth = max_depth
        self.max_time_sec = max_time_sec
        self.noise_cp = noise_cp
        self.use_book = use_book
        self.tt = shared_tt if shared_tt is not None else SharedTranspositionTable()
        self._rng = random.Random(seed)
        self._deadline: float = float("inf")
        self._allow_abort: bool = True
        self._aborted: bool = False
        self._nodes: int = 0
        self._killers: List[List[Optional[Move]]] = [[None, None] for _ in range(32)]
        self._history: List[List[int]] = [[0] * 4096 for _ in range(2)]
        self._root_eval_cp: int = 0
        self._ponder_yield_every_sec: float = 0.0
        self._ponder_sleep_sec: float = 0.0
        self._next_yield_wall: float = float("inf")
        self._abort_event: Optional[Any] = None

    def _check_budget_and_yield(self) -> bool:
        """Return True if search must abort; cooperatively release GIL in background ponder threads."""
        if self._abort_event is not None and self._abort_event.is_set():
            self._aborted = True
            return True
        now = time.perf_counter()
        if self._ponder_yield_every_sec > 0.0 and now >= self._next_yield_wall:
            t0 = now
            time.sleep(self._ponder_sleep_sec)
            dt = time.perf_counter() - t0
            self._deadline += dt
            now = time.perf_counter()
            self._next_yield_wall = now + self._ponder_yield_every_sec
            if self._abort_event is not None and self._abort_event.is_set():
                self._aborted = True
                return True
        if self._allow_abort and now >= self._deadline:
            self._aborted = True
            return True
        return False

    def lookup_opening_book(self, state: ChessState) -> Optional[Move]:
        if not self.use_book or state.fullmove_number > 10:
            return None
        fen_parts = state.to_fen().split()
        key = " ".join(fen_parts[:3])
        cands = _OPENING_BOOK.get(key)
        if not cands:
            return None
        legal_map = {m.uci: m for m in state.legal_moves()}
        valid = [legal_map[u] for u in cands if u in legal_map]
        if not valid:
            return None
        return self._rng.choice(valid) if len(valid) > 1 and self.noise_cp > 0 else valid[0]

    def _draw_score(self, ply: int) -> int:
        """Dynamic contempt so winning positions avoid 3-fold draws while losing positions seek perpetuals!"""
        # At root ply=0 it's root mover's perspective; odd plies are opponent's perspective!
        persp_eval = self._root_eval_cp if (ply & 1) == 0 else -self._root_eval_cp
        if persp_eval > 90:
            return -65
        if persp_eval < -130:
            return 35
        return 0

    def _score_move(
        self,
        state: ChessState,
        mv: Move,
        tt_move: Optional[Move],
        ply: int,
    ) -> int:
        if tt_move is not None and mv == tt_move:
            return 2_000_000
        board = state.board
        victim = board[mv.to_sq]
        attacker = board[mv.from_sq]
        if victim is not None and attacker is not None:
            return 1_000_000 + 16 * _PIECE_VALUES[victim.upper()] - _PIECE_VALUES[attacker.upper()]
        if mv.promotion is not None:
            return 950_000 + _PIECE_VALUES[mv.promotion.value]
        if mv.is_en_passant:
            return 1_000_900
        if ply < 32:
            k0, k1 = self._killers[ply]
            if mv == k0:
                return 800_000
            if mv == k1:
                return 790_000
        side_idx = 0 if state.turn == Color.WHITE else 1
        hist = self._history[side_idx][(mv.from_sq << 6) | mv.to_sq]
        if mv.is_castling:
            hist += 4000
        return hist

    def _quiescence(self, state: ChessState, alpha: int, beta: int, qdepth: int) -> int:
        self._nodes += 1
        if (self._nodes & 255) == 0 and self._check_budget_and_yield():
            return evaluate_advanced(state)

        stand_pat = evaluate_advanced(state)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if qdepth <= 0:
            return stand_pat

        board = state.board
        mover = state.turn
        tactical: List[Tuple[int, Move]] = []
        for mv in state.pseudo_legal_tactical_moves():
            vic = board[mv.to_sq]
            gain = (
                _PIECE_VALUES[vic.upper()] if vic is not None else 100
            ) + (_PIECE_VALUES[mv.promotion.value] if mv.promotion is not None else 0)
            if stand_pat + gain + 180 < alpha and mv.promotion is None:
                continue
            att = board[mv.from_sq]
            ord_s = 16 * gain - (_PIECE_VALUES[att.upper()] if att is not None else 100)
            tactical.append((ord_s, mv))

        if not tactical:
            return stand_pat
        tactical.sort(key=lambda pair: pair[0], reverse=True)

        for _, mv in tactical:
            tok = state.push_fast(mv)
            if state.in_check(mover):
                state.pop_fast(mv, tok)
                continue
            score = -self._quiescence(state, -beta, -alpha, qdepth - 1)
            state.pop_fast(mv, tok)
            if self._aborted:
                return alpha
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def _negamax(
        self,
        state: ChessState,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        path_hashes: Dict[int, int],
        base_rep_hashes: Dict[int, int],
    ) -> int:
        self._nodes += 1
        if (self._nodes & 255) == 0 and self._check_budget_and_yield():
            return evaluate_advanced(state)

        zkey = compute_zobrist_hash(state)
        if ply > 0:
            if state.halfmove_clock >= 100:
                return self._draw_score(ply)
            # `path_hashes` counts strictly prior occurrences on `[0 .. ply-1]`, and `base_rep_hashes` counts
            # occurrences strictly before `ply = 0`. Thus `p_cnt + b_cnt >= 2` is an exact 3-fold repetition,
            # and `p_cnt >= 1` is an in-tree cycle (2-fold repetition loop).
            p_cnt = path_hashes.get(zkey, 0)
            b_cnt = base_rep_hashes.get(zkey, 0)
            if p_cnt >= 1 or (p_cnt + b_cnt) >= 2:
                return self._draw_score(ply)
            repeat_nudge = 45 if (ply == 1 and b_cnt >= 1 and self._root_eval_cp > 150) else 0

        alpha_orig = alpha
        tt_move: Optional[Move] = None
        tt_entry = self.tt.probe(zkey)
        if tt_entry is not None:
            _, tt_depth, tt_score, tt_flag, tt_move = tt_entry
            # Never take a stale TT value cutoff on a position already visited in game history (`b_cnt > 0`)
            # or at `ply <= 1`, since a child of that position may now trigger a 3-fold repetition!
            if tt_depth >= depth and ply > 1 and b_cnt == 0:
                # Adjust mate distance relative to ply
                adj_score = tt_score
                if adj_score > 18000:
                    adj_score -= ply
                elif adj_score < -18000:
                    adj_score += ply
                if tt_flag == _TT_EXACT:
                    return adj_score
                if tt_flag == _TT_LOWER and adj_score > alpha:
                    alpha = adj_score
                elif tt_flag == _TT_UPPER and adj_score < beta:
                    beta = adj_score
                if alpha >= beta:
                    return adj_score

        if depth <= 0:
            return self._quiescence(state, alpha, beta, qdepth=3)

        mover = state.turn
        in_chk = state.in_check(mover)
        # Check extension at shallow plies prevents tactical horizon blindness & finds forced mates!
        ext_depth = depth + 1 if (in_chk and ply <= 4) else depth

        pseudo = state.pseudo_legal_moves()
        pseudo.sort(key=lambda m: self._score_move(state, m, tt_move, ply), reverse=True)

        path_hashes[zkey] = path_hashes.get(zkey, 0) + 1
        best_val = -30000
        best_mv: Optional[Move] = None
        legal_count = 0
        side_idx = 0 if mover == Color.WHITE else 1

        try:
            for mv in pseudo:
                is_cap = (state.board[mv.to_sq] is not None) or mv.is_en_passant or (mv.promotion is not None)
                tok = state.push_fast(mv)
                if state.in_check(mover):
                    state.pop_fast(mv, tok)
                    continue

                legal_count += 1
                if legal_count == 1:
                    val = -self._negamax(
                        state, ext_depth - 1, -beta, -alpha, ply + 1, path_hashes, base_rep_hashes
                    )
                else:
                    # Late Move Reduction (LMR) on quiet non-checking moves
                    reduce = 0
                    if ext_depth >= 3 and legal_count >= 5 and (not is_cap) and (not in_chk):
                        if not state.in_check(state.turn):
                            reduce = 1
                    # Principal Variation Search (zero-window scout)
                    val = -self._negamax(
                        state, ext_depth - 1 - reduce, -alpha - 1, -alpha, ply + 1, path_hashes, base_rep_hashes
                    )
                    if (not self._aborted) and val > alpha and (reduce > 0 or (beta - alpha > 1)):
                        val = -self._negamax(
                            state, ext_depth - 1, -beta, -alpha, ply + 1, path_hashes, base_rep_hashes
                        )

                state.pop_fast(mv, tok)
                if self._aborted:
                    return best_val + (repeat_nudge if ply == 1 else 0) if legal_count > 1 else evaluate_advanced(state)

                if val > best_val:
                    best_val = val
                    best_mv = mv
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    if not is_cap and ply < 32:
                        k0 = self._killers[ply][0]
                        if mv != k0:
                            self._killers[ply][1] = k0
                            self._killers[ply][0] = mv
                        idx_h = (mv.from_sq << 6) | mv.to_sq
                        self._history[side_idx][idx_h] = min(700_000, self._history[side_idx][idx_h] + ext_depth * ext_depth * 32)
                    break
        finally:
            rem = path_hashes[zkey] - 1
            if rem <= 0:
                del path_hashes[zkey]
            else:
                path_hashes[zkey] = rem

        if legal_count == 0:
            if in_chk:
                return -19500 + ply
            return self._draw_score(ply)

        if not self._aborted:
            if best_val <= alpha_orig:
                flag = _TT_UPPER
            elif best_val >= beta:
                flag = _TT_LOWER
            else:
                flag = _TT_EXACT
            store_score = best_val
            if store_score > 18000:
                store_score += ply
            elif store_score < -18000:
                store_score -= ply
            self.tt.store(zkey, ext_depth, store_score, flag, best_mv)

        return best_val + (repeat_nudge if ply == 1 else 0)

    def rank_root_moves(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
        max_depth_override: Optional[int] = None,
        budget_override_sec: Optional[float] = None,
        eval_margin_cp: int = 0,
    ) -> List[Tuple[Move, int]]:
        """Iterative-deepening root search returning legal moves sorted by `(move, centipawn_score)`.

        When `eval_margin_cp > 0`, any move scoring strictly above `best_score - eval_margin_cp` is
        searched with an open lower bound `best_score - eval_margin_cp` so its returned score is 100%
        exact (never an optimistic alpha fail-low bound hiding a tactical blunder!), while moves below
        `best_score - eval_margin_cp` are pruned and penalized so time-utility tie-breaking never blunders.
        """
        legal = state.legal_moves()
        if not legal:
            raise ValueError("No legal moves available")
        if len(legal) == 1:
            return [(legal[0], 0)]

        book_mv = self.lookup_opening_book(state)
        if book_mv is not None:
            others = [(m, -500) for m in legal if m != book_mv]
            return [(book_mv, 35)] + others

        target_depth = max_depth_override if max_depth_override is not None else self.max_depth
        budget = budget_override_sec if budget_override_sec is not None else self.max_time_sec
        if budget_override_sec is None and time_left_sec is not None:
            budget = min(budget, max(0.004, time_left_sec * 0.025))

        self._deadline = time.perf_counter() + budget
        self._next_yield_wall = (
            time.perf_counter() + self._ponder_yield_every_sec
            if self._ponder_yield_every_sec > 0.0
            else float("inf")
        )
        self._aborted = False
        self._nodes = 0
        self._root_eval_cp = evaluate_advanced(state)

        # Build Zobrist map of positions already visited in the game so we detect 3-fold draws accurately!
        base_rep_hashes: Dict[int, int] = {}
        if state.position_counts:
            for rep_key, cnt in state.position_counts.items():
                if cnt >= 1:
                    parts = rep_key.split(" ")
                    if len(parts) == 4:
                        b_str, t_s, c_s, e_s = parts
                        hz = 0
                        zp = _ZOBRIST_PIECE
                        for sq_i, ch_i in enumerate(b_str):
                            if ch_i != ".":
                                hz ^= zp[ch_i][sq_i]
                        if t_s == "b":
                            hz ^= _ZOBRIST_BLACK_TURN
                        if c_s and c_s != "-":
                            for cc in c_s:
                                if cc in _ZOBRIST_CASTLE:
                                    hz ^= _ZOBRIST_CASTLE[cc]
                        if e_s and e_s != "-":
                            from .rules import parse_square
                            hz ^= _ZOBRIST_EP[parse_square(e_s)]
                        base_rep_hashes[hz] = cnt

        root_zkey = compute_zobrist_hash(state)
        if root_zkey in base_rep_hashes:
            if base_rep_hashes[root_zkey] <= 1:
                del base_rep_hashes[root_zkey]
            else:
                base_rep_hashes[root_zkey] -= 1
        tt_root = self.tt.probe(root_zkey)
        tt_mv = tt_root[4] if tt_root is not None else None
        if self.noise_cp > 0:
            self._rng.shuffle(legal)
        legal.sort(key=lambda m: self._score_move(state, m, tt_mv, 0), reverse=True)

        ordered_moves: List[Move] = list(legal)
        move_heur: Dict[Move, int] = {m: self._score_move(state, m, tt_mv, 0) for m in ordered_moves}
        ordering_scores: Dict[Move, int] = {m: 0 for m in ordered_moves}
        exact_root_scores: Dict[Move, int] = {m: -25000 for m in ordered_moves}
        best_move: Move = ordered_moves[0]
        best_score: int = 0
        path_hashes: Dict[int, int] = {root_zkey: 1}

        for d in range(1, target_depth + 1):
            if d > 2 and time.perf_counter() >= self._deadline:
                break
            self._allow_abort = d > 2
            self._aborted = False
            alpha = -30000
            beta = 30000
            d_best_mv = ordered_moves[0]
            d_best_sc = -30000
            d_exact: Dict[Move, int] = {}
            completed_count = 0

            for idx, mv in enumerate(ordered_moves):
                tok = state.push_fast(mv)
                if idx == 0 or d == 1:
                    # At d==1, evaluate every legal move with full window (<0.5ms total) to seed exact tactical ordering!
                    win_hi = -alpha if d > 1 else 30000
                    sc = -self._negamax(state, d - 1, -beta, win_hi, 1, path_hashes, base_rep_hashes)
                    is_exact = True
                else:
                    floor_sc = max(-30000, alpha - max(0, int(eval_margin_cp)))
                    sc = -self._negamax(state, d - 1, -floor_sc - 1, -floor_sc, 1, path_hashes, base_rep_hashes)
                    if (not self._aborted) and sc > floor_sc:
                        sc = -self._negamax(state, d - 1, -beta, -floor_sc, 1, path_hashes, base_rep_hashes)
                        is_exact = True
                    else:
                        is_exact = False
                state.pop_fast(mv, tok)

                if self._aborted and d > 1:
                    break

                completed_count += 1
                if is_exact:
                    d_exact[mv] = sc
                if is_exact and sc > d_best_sc:
                    d_best_sc = sc
                    d_best_mv = mv
                if is_exact and sc > alpha:
                    alpha = sc
                if is_exact and sc >= 19490:
                    break

            if completed_count == len(ordered_moves) or d == 1 or d_best_sc >= 19490:
                best_move = d_best_mv
                best_score = d_best_sc
                for mv_k, sc_k in d_exact.items():
                    ordering_scores[mv_k] = sc_k
                fail_low_val = best_score - max(0, int(eval_margin_cp)) - 4000
                for mv_all in ordered_moves:
                    exact_root_scores[mv_all] = d_exact.get(mv_all, fail_low_val)
                ordered_moves.sort(
                    key=lambda m: (
                        1 if m == best_move else 0,
                        1 if m in d_exact else 0,
                        ordering_scores[m],
                        move_heur[m],
                    ),
                    reverse=True,
                )
                self.tt.store(root_zkey, d, best_score, _TT_EXACT, best_move)
            elif completed_count >= 1 and ordered_moves[0] in d_exact:
                pv_d_sc = d_exact[ordered_moves[0]]
                if d_best_mv in d_exact and d_best_sc > pv_d_sc:
                    best_move = d_best_mv
                    best_score = d_best_sc
                else:
                    best_score = pv_d_sc
                exact_root_scores[best_move] = best_score
                ordering_scores[best_move] = best_score

            if self._aborted or best_score >= 19490:
                break

        result = [(m, exact_root_scores.get(m, -25000)) for m in ordered_moves]
        result.sort(key=lambda pair: (1 if pair[0] == best_move else 0, pair[1], move_heur[pair[0]]), reverse=True)
        return result

    def select_move(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
    ) -> Move:
        ranked = self.rank_root_moves(state, time_left_sec=time_left_sec)
        return ranked[0][0]


class CalibratedEloEngine(ChessEngine):
    """Calibrated club-level chess engine (default ~1000 ELO) for anchoring ChessBench ratings.

    Uses fast depth-2 alpha-beta root move scoring (`StrongChessEngine`, ~0.5 ms/move) combined with
    a calibrated Gaussian evaluation-noise & occasional tactical-slip mixture matching empirical
    ~1000-ELO human ACPL (~65-75 cp/move): sees mate-in-1 (~88%) and simple captures while still
    making natural club-beginner inaccuracies and occasional 2-ply tactical oversights.
    """

    def __init__(
        self,
        target_elo: int = 1000,
        seed: int = 0,
    ) -> None:
        self.target_elo = int(max(400, min(1800, target_elo)))
        self._rng = random.Random(seed)
        depth = 3 if self.target_elo >= 1450 else 2
        self._scorer = StrongChessEngine(
            max_depth=depth,
            max_time_sec=0.015 if depth == 2 else 0.030,
            use_book=False,
            noise_cp=0,
            seed=seed,
        )
        # Smoothly scale noise & blunder frequency with distance below ~1600 ELO (`1000 -> delta = 1.0`)
        delta = max(0.0, (1600.0 - float(self.target_elo)) / 600.0)
        self.sigma_cp = 115.0 * delta
        self.p_blunder = min(0.50, 0.10 * delta)
        self.blunder_sigma_cp = max(40.0, 260.0 * delta)
        self.p_see_mate1 = min(0.99, max(0.30, (float(self.target_elo) - 350.0) / 740.0))

    def select_move(
        self,
        state: ChessState,
        time_left_sec: Optional[float] = None,
    ) -> Move:
        ranked = self._scorer.rank_root_moves(state, time_left_sec=None, eval_margin_cp=4000)
        if not ranked:
            raise ValueError("No legal moves available")
        if len(ranked) == 1:
            return ranked[0][0]

        best_mv, best_sc = ranked[0]
        # Almost always play forced mate-in-1 at 1000+ ELO
        if best_sc >= 19400 and self._rng.random() < self.p_see_mate1:
            return best_mv

        eff_sigma = self.blunder_sigma_cp if (self._rng.random() < self.p_blunder) else self.sigma_cp
        if eff_sigma <= 1e-6:
            return best_mv

        chosen_mv = best_mv
        chosen_noisy = -1e12
        for mv, sc in ranked:
            # Clamp mate scores softly so non-mate blunders don't get dwarfed infinitely when slipping
            eff_sc = max(-1200.0, min(1200.0, float(sc)))
            noisy = eff_sc + self._rng.gauss(0.0, eff_sigma)
            if noisy > chosen_noisy:
                chosen_noisy = noisy
                chosen_mv = mv
        return chosen_mv


def make_chess_engine(
    spec: str = "builtin",
    seed: int = 0,
    shared_tt: Optional[SharedTranspositionTable] = None,
) -> ChessEngine:
    """Factory for chess engines: 'builtin', 'builtin:depth=3', 'strong', 'elo1000', 'calibrated:elo=1000', 'random', 'uci:...'."""
    spec = spec.strip()
    if spec == "random":
        return RandomChessEngine(seed=seed)
    if spec in ("elo1000", "1000"):
        return CalibratedEloEngine(target_elo=1000, seed=seed)
    if spec.startswith("calibrated"):
        elo_val = 1000
        if ":" in spec:
            for part in spec.split(":", 1)[1].split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    if k.strip() == "elo":
                        elo_val = int(float(v))
        return CalibratedEloEngine(target_elo=elo_val, seed=seed)
    if spec.startswith("stockfish") or spec.startswith("uci:"):
        raw = spec.split(":", 1)[1] if ":" in spec else ""
        binary = "stockfish"
        movetime_ms = 45
        uci_elo: Optional[int] = None
        skill_level: Optional[int] = None
        threads = 1
        hash_mb = 16
        if raw:
            for idx_p, part in enumerate(raw.split(",")):
                part = part.strip()
                if not part:
                    continue
                if "=" in part:
                    k, v = part.split("=", 1)
                    k = k.strip().lower()
                    v = v.strip()
                    if k in ("elo", "uci_elo"):
                        uci_elo = int(float(v))
                    elif k in ("skill", "skill_level"):
                        skill_level = int(float(v))
                    elif k in ("movetime", "movetime_ms", "ms"):
                        movetime_ms = int(float(v))
                    elif k == "threads":
                        threads = int(float(v))
                    elif k == "hash":
                        hash_mb = int(float(v))
                    elif k in ("bin", "binary", "path"):
                        binary = v
                elif idx_p == 0 and spec.startswith("uci:"):
                    binary = part
        return UCIChessEngine(
            binary_path=binary,
            movetime_ms=movetime_ms,
            uci_elo=uci_elo,
            skill_level=skill_level,
            threads=threads,
            hash_mb=hash_mb,
        )
    if spec.startswith("native"):
        depth = 10
        max_time = 0.055
        use_book = True
        book_variety = True
        endgame_mode = 0
        if ":" in spec:
            opts = spec.split(":", 1)[1]
            for part in opts.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    k = k.strip()
                    if k == "depth":
                        depth = int(v)
                    elif k == "time":
                        max_time = float(v)
                    elif k == "book":
                        use_book = v.strip().lower() not in ("0", "false", "no")
                    elif k == "variety":
                        book_variety = v.strip().lower() not in ("0", "false", "no")
                    elif k == "endgame":
                        endgame_mode = int(v)
        from .native_engine import NativeChessEngine, native_engine_available

        if native_engine_available():
            return NativeChessEngine(
                max_depth=depth,
                max_time_sec=max_time,
                use_book=use_book,
                book_variety=book_variety,
                endgame_mode=endgame_mode,
                seed=seed,
            )
        return StrongChessEngine(
            max_depth=min(depth, 5),
            max_time_sec=max_time,
            use_book=use_book,
            shared_tt=shared_tt,
            seed=seed,
        )
    if spec.startswith("strong"):
        depth = 4
        max_time = 0.045
        use_book = True
        if ":" in spec:
            opts = spec.split(":", 1)[1]
            for part in opts.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    k = k.strip()
                    if k == "depth":
                        depth = int(v)
                    elif k == "time":
                        max_time = float(v)
                    elif k == "book":
                        use_book = v.strip().lower() not in ("0", "false", "no")
        return StrongChessEngine(
            max_depth=depth,
            max_time_sec=max_time,
            use_book=use_book,
            shared_tt=shared_tt,
            seed=seed,
        )
    if spec.startswith("builtin"):
        depth = 2
        max_time = 0.15
        strong = False
        if ":" in spec:
            opts = spec.split(":", 1)[1]
            for part in opts.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    if k.strip() == "depth":
                        depth = int(v)
                    elif k.strip() == "time":
                        max_time = float(v)
                    elif k.strip() == "strong":
                        strong = v.strip().lower() in ("1", "true", "yes")
        if strong:
            return StrongChessEngine(max_depth=depth, max_time_sec=max_time, shared_tt=shared_tt, seed=seed)
        return BuiltinChessEngine(max_depth=depth, max_time_sec=max_time, seed=seed)
    raise ValueError(f"Unknown chess engine spec: {spec!r}")
