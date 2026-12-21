"""Complete FIDE chess rules, FEN/UCI support, and board transition matching."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from chessbench.config import Color, PieceType

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

FILES = "abcdefgh"
RANKS = "12345678"


def file_rank_to_square(file_idx: int, rank_idx: int) -> int:
    return rank_idx * 8 + file_idx


def square_to_file_rank(sq: int) -> Tuple[int, int]:
    return sq % 8, sq // 8


def square_name(sq: int) -> str:
    f, r = square_to_file_rank(sq)
    return f"{FILES[f]}{RANKS[r]}"


def parse_square(name: str) -> int:
    if len(name) != 2 or name[0] not in FILES or name[1] not in RANKS:
        raise ValueError(f"Invalid square name: {name!r}")
    return FILES.index(name[0]) + 8 * RANKS.index(name[1])


def piece_char_info(ch: str) -> Tuple[Color, PieceType]:
    color = Color.WHITE if ch.isupper() else Color.BLACK
    ptype = PieceType(ch.upper())
    return color, ptype


def make_piece_char(color: Color, ptype: PieceType) -> str:
    return ptype.value if color == Color.WHITE else ptype.value.lower()


@dataclass(frozen=True)
class Move:
    """Chess move in 0..63 square coordinates with UCI serialization."""

    from_sq: int
    to_sq: int
    promotion: Optional[PieceType] = None
    is_castling: bool = False
    is_en_passant: bool = False

    @property
    def uci(self) -> str:
        s = f"{square_name(self.from_sq)}{square_name(self.to_sq)}"
        if self.promotion is not None:
            s += self.promotion.value.lower()
        return s

    @classmethod
    def from_uci(cls, uci: str) -> "Move":
        uci = uci.strip()
        if len(uci) not in (4, 5):
            raise ValueError(f"Invalid UCI move: {uci!r}")
        f_sq = parse_square(uci[0:2])
        t_sq = parse_square(uci[2:4])
        promo = PieceType(uci[4].upper()) if len(uci) == 5 else None
        return cls(from_sq=f_sq, to_sq=t_sq, promotion=promo)


class TerminationReason(str, Enum):
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    FIFTY_MOVE_RULE = "fifty_move_rule"
    THREEFOLD_REPETITION = "threefold_repetition"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    TIME_FORFEIT = "time_forfeit"
    ILLEGAL_ACTION_FORFEIT = "illegal_action_forfeit"
    MAX_MOVES_REACHED = "max_moves_reached"
    SIM_TIMEOUT = "sim_timeout"


@dataclass
class ChessOutcome:
    winner: Optional[Color]  # None means draw
    reason: TerminationReason

    @property
    def result_str(self) -> str:
        if self.winner == Color.WHITE:
            return "1-0"
        if self.winner == Color.BLACK:
            return "0-1"
        return "1/2-1/2"


_KNIGHT_DELTAS = (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1),
)
_KING_DELTAS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
_BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN_DIRS = _BISHOP_DIRS + _ROOK_DIRS

# Squares constants
A1, E1, F1, G1, H1, C1, D1 = 0, 4, 5, 6, 7, 2, 3
A8, E8, F8, G8, H8, C8, D8 = 56, 60, 61, 62, 63, 58, 59


@dataclass
class ChessState:
    """Mutable or clonable FIDE chess board state."""

    board: List[Optional[str]] = field(default_factory=lambda: [None] * 64)
    turn: Color = Color.WHITE
    castling_rights: str = "KQkq"
    ep_square: Optional[int] = None
    halfmove_clock: int = 0
    fullmove_number: int = 1
    move_history: List[Move] = field(default_factory=list)
    position_counts: Dict[str, int] = field(default_factory=dict)

    def copy(self) -> "ChessState":
        return ChessState(
            board=self.board.copy(),
            turn=self.turn,
            castling_rights=self.castling_rights,
            ep_square=self.ep_square,
            halfmove_clock=self.halfmove_clock,
            fullmove_number=self.fullmove_number,
            move_history=self.move_history.copy(),
            position_counts=self.position_counts.copy(),
        )

    @classmethod
    def from_fen(cls, fen: str = STARTING_FEN) -> "ChessState":
        parts = fen.strip().split()
        if len(parts) < 4:
            raise ValueError(f"Invalid FEN string: {fen!r}")
        placement, turn_s, castling_s, ep_s = parts[:4]
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1

        board: List[Optional[str]] = [None] * 64
        ranks = placement.split("/")
        if len(ranks) != 8:
            raise ValueError(f"Invalid FEN placement: {placement!r}")
        for r_inv, rank_str in enumerate(ranks):
            rank_idx = 7 - r_inv
            file_idx = 0
            for ch in rank_str:
                if ch.isdigit():
                    file_idx += int(ch)
                else:
                    board[file_rank_to_square(file_idx, rank_idx)] = ch
                    file_idx += 1
            if file_idx != 8:
                raise ValueError(f"Invalid FEN rank width in {rank_str!r}")

        turn = Color.WHITE if turn_s == "w" else Color.BLACK
        castling = "" if castling_s == "-" else castling_s
        ep_sq = None if ep_s == "-" else parse_square(ep_s)

        state = cls(
            board=board,
            turn=turn,
            castling_rights=castling,
            ep_square=ep_sq,
            halfmove_clock=halfmove,
            fullmove_number=fullmove,
        )
        key = state.repetition_key()
        state.position_counts[key] = 1
        return state

    def to_fen(self) -> str:
        rows = []
        for rank_idx in range(7, -1, -1):
            empty = 0
            row_chars = []
            for file_idx in range(8):
                ch = self.board[file_rank_to_square(file_idx, rank_idx)]
                if ch is None:
                    empty += 1
                else:
                    if empty > 0:
                        row_chars.append(str(empty))
                        empty = 0
                    row_chars.append(ch)
            if empty > 0:
                row_chars.append(str(empty))
            rows.append("".join(row_chars))
        placement = "/".join(rows)
        turn_s = "w" if self.turn == Color.WHITE else "b"
        castling_s = self.castling_rights if self.castling_rights else "-"
        ep_s = square_name(self.ep_square) if self.ep_square is not None else "-"
        return f"{placement} {turn_s} {castling_s} {ep_s} {self.halfmove_clock} {self.fullmove_number}"

    def repetition_key(self) -> str:
        board_s = "".join(ch if ch is not None else "." for ch in self.board)
        turn_s = "w" if self.turn == Color.WHITE else "b"
        ep_s = square_name(self.ep_square) if self.ep_square is not None else "-"
        return f"{board_s} {turn_s} {self.castling_rights} {ep_s}"

    def piece_at(self, sq: int) -> Optional[str]:
        return self.board[sq]

    def king_square(self, color: Color) -> int:
        target = "K" if color == Color.WHITE else "k"
        try:
            return self.board.index(target)
        except ValueError as exc:
            raise RuntimeError(f"King for {color} missing on board: {self.to_fen()}") from exc

    def is_square_attacked(self, sq: int, by_color: Color) -> bool:
        f, r = square_to_file_rank(sq)
        is_white = by_color == Color.WHITE

        # Pawn attacks
        pawn_ch = "P" if is_white else "p"
        pawn_src_rank = r - 1 if is_white else r + 1
        if 0 <= pawn_src_rank < 8:
            for df in (-1, 1):
                pf = f + df
                if 0 <= pf < 8:
                    if self.board[file_rank_to_square(pf, pawn_src_rank)] == pawn_ch:
                        return True

        # Knight attacks
        knight_ch = "N" if is_white else "n"
        for df, dr in _KNIGHT_DELTAS:
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                if self.board[file_rank_to_square(nf, nr)] == knight_ch:
                    return True

        # King attacks
        king_ch = "K" if is_white else "k"
        for df, dr in _KING_DELTAS:
            kf, kr = f + df, r + dr
            if 0 <= kf < 8 and 0 <= kr < 8:
                if self.board[file_rank_to_square(kf, kr)] == king_ch:
                    return True

        # Diagonal sliders (Bishop / Queen)
        bishop_chars = ("B", "Q") if is_white else ("b", "q")
        for df, dr in _BISHOP_DIRS:
            cf, cr = f + df, r + dr
            while 0 <= cf < 8 and 0 <= cr < 8:
                ch = self.board[file_rank_to_square(cf, cr)]
                if ch is not None:
                    if ch in bishop_chars:
                        return True
                    break
                cf += df
                cr += dr

        # Orthogonal sliders (Rook / Queen)
        rook_chars = ("R", "Q") if is_white else ("r", "q")
        for df, dr in _ROOK_DIRS:
            cf, cr = f + df, r + dr
            while 0 <= cf < 8 and 0 <= cr < 8:
                ch = self.board[file_rank_to_square(cf, cr)]
                if ch is not None:
                    if ch in rook_chars:
                        return True
                    break
                cf += df
                cr += dr

        return False

    def in_check(self, color: Optional[Color] = None) -> bool:
        c = self.turn if color is None else color
        ksq = self.king_square(c)
        return self.is_square_attacked(ksq, c.opponent)

    def _is_own(self, ch: Optional[str], color: Color) -> bool:
        if ch is None:
            return False
        return ch.isupper() if color == Color.WHITE else ch.islower()

    def _is_enemy(self, ch: Optional[str], color: Color) -> bool:
        if ch is None:
            return False
        return ch.islower() if color == Color.WHITE else ch.isupper()

    def pseudo_legal_moves(self) -> List[Move]:
        moves: List[Move] = []
        color = self.turn
        is_white = color == Color.WHITE

        for sq, ch in enumerate(self.board):
            if ch is None or not self._is_own(ch, color):
                continue
            f, r = square_to_file_rank(sq)
            upper = ch.upper()

            if upper == "P":
                step = 1 if is_white else -1
                start_rank = 1 if is_white else 6
                promo_rank = 7 if is_white else 0
                nr = r + step
                if 0 <= nr < 8:
                    # Single push
                    fwd_sq = file_rank_to_square(f, nr)
                    if self.board[fwd_sq] is None:
                        if nr == promo_rank:
                            for p in (PieceType.QUEEN, PieceType.ROOK, PieceType.BISHOP, PieceType.KNIGHT):
                                moves.append(Move(sq, fwd_sq, promotion=p))
                        else:
                            moves.append(Move(sq, fwd_sq))
                            # Double push
                            if r == start_rank:
                                fwd2_sq = file_rank_to_square(f, r + 2 * step)
                                if self.board[fwd2_sq] is None:
                                    moves.append(Move(sq, fwd2_sq))

                    # Captures & En Passant
                    for df in (-1, 1):
                        nf = f + df
                        if 0 <= nf < 8:
                            cap_sq = file_rank_to_square(nf, nr)
                            target = self.board[cap_sq]
                            if self._is_enemy(target, color):
                                if nr == promo_rank:
                                    for p in (PieceType.QUEEN, PieceType.ROOK, PieceType.BISHOP, PieceType.KNIGHT):
                                        moves.append(Move(sq, cap_sq, promotion=p))
                                else:
                                    moves.append(Move(sq, cap_sq))
                            elif self.ep_square is not None and cap_sq == self.ep_square:
                                moves.append(Move(sq, cap_sq, is_en_passant=True))

            elif upper == "N":
                for df, dr in _KNIGHT_DELTAS:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        tsq = file_rank_to_square(nf, nr)
                        if not self._is_own(self.board[tsq], color):
                            moves.append(Move(sq, tsq))

            elif upper in ("B", "R", "Q"):
                dirs = (
                    _BISHOP_DIRS if upper == "B"
                    else (_ROOK_DIRS if upper == "R" else _QUEEN_DIRS)
                )
                for df, dr in dirs:
                    cf, cr = f + df, r + dr
                    while 0 <= cf < 8 and 0 <= cr < 8:
                        tsq = file_rank_to_square(cf, cr)
                        tch = self.board[tsq]
                        if tch is None:
                            moves.append(Move(sq, tsq))
                        else:
                            if self._is_enemy(tch, color):
                                moves.append(Move(sq, tsq))
                            break
                        cf += df
                        cr += dr

            elif upper == "K":
                for df, dr in _KING_DELTAS:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        tsq = file_rank_to_square(nf, nr)
                        if not self._is_own(self.board[tsq], color):
                            moves.append(Move(sq, tsq))

                # Castling
                opp = color.opponent
                if is_white and sq == E1:
                    if "K" in self.castling_rights:
                        if (
                            self.board[F1] is None
                            and self.board[G1] is None
                            and self.board[H1] == "R"
                            and not self.is_square_attacked(E1, opp)
                            and not self.is_square_attacked(F1, opp)
                            and not self.is_square_attacked(G1, opp)
                        ):
                            moves.append(Move(E1, G1, is_castling=True))
                    if "Q" in self.castling_rights:
                        if (
                            self.board[D1] is None
                            and self.board[C1] is None
                            and self.board[1] is None
                            and self.board[A1] == "R"
                            and not self.is_square_attacked(E1, opp)
                            and not self.is_square_attacked(D1, opp)
                            and not self.is_square_attacked(C1, opp)
                        ):
                            moves.append(Move(E1, C1, is_castling=True))
                elif (not is_white) and sq == E8:
                    if "k" in self.castling_rights:
                        if (
                            self.board[F8] is None
                            and self.board[G8] is None
                            and self.board[H8] == "r"
                            and not self.is_square_attacked(E8, opp)
                            and not self.is_square_attacked(F8, opp)
                            and not self.is_square_attacked(G8, opp)
                        ):
                            moves.append(Move(E8, G8, is_castling=True))
                    if "q" in self.castling_rights:
                        if (
                            self.board[D8] is None
                            and self.board[C8] is None
                            and self.board[57] is None
                            and self.board[A8] == "r"
                            and not self.is_square_attacked(E8, opp)
                            and not self.is_square_attacked(D8, opp)
                            and not self.is_square_attacked(C8, opp)
                        ):
                            moves.append(Move(E8, C8, is_castling=True))

        return moves

    def pseudo_legal_tactical_moves(self) -> List[Move]:
        """Fast generator yielding ONLY captures, en-passant, and pawn promotions for quiescence search."""
        moves: List[Move] = []
        board = self.board
        color = self.turn
        is_white = color == Color.WHITE

        for sq, ch in enumerate(board):
            if ch is None or (ch.isupper() != is_white):
                continue
            f, r = sq & 7, sq >> 3
            upper = ch.upper()

            if upper == "P":
                step = 1 if is_white else -1
                promo_rank = 7 if is_white else 0
                nr = r + step
                if 0 <= nr < 8:
                    if nr == promo_rank:
                        fwd_sq = (nr << 3) | f
                        if board[fwd_sq] is None:
                            moves.append(Move(sq, fwd_sq, promotion=PieceType.QUEEN))
                    for df in (-1, 1):
                        nf = f + df
                        if 0 <= nf < 8:
                            cap_sq = (nr << 3) | nf
                            target = board[cap_sq]
                            if target is not None and (target.isupper() != is_white):
                                if nr == promo_rank:
                                    moves.append(Move(sq, cap_sq, promotion=PieceType.QUEEN))
                                    moves.append(Move(sq, cap_sq, promotion=PieceType.KNIGHT))
                                else:
                                    moves.append(Move(sq, cap_sq))
                            elif self.ep_square is not None and cap_sq == self.ep_square:
                                moves.append(Move(sq, cap_sq, is_en_passant=True))

            elif upper == "N":
                for df, dr in _KNIGHT_DELTAS:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        tsq = (nr << 3) | nf
                        tch = board[tsq]
                        if tch is not None and (tch.isupper() != is_white):
                            moves.append(Move(sq, tsq))

            elif upper in ("B", "R", "Q"):
                dirs = (
                    _BISHOP_DIRS if upper == "B"
                    else (_ROOK_DIRS if upper == "R" else _QUEEN_DIRS)
                )
                for df, dr in dirs:
                    cf, cr = f + df, r + dr
                    while 0 <= cf < 8 and 0 <= cr < 8:
                        tsq = (cr << 3) | cf
                        tch = board[tsq]
                        if tch is not None:
                            if tch.isupper() != is_white:
                                moves.append(Move(sq, tsq))
                            break
                        cf += df
                        cr += dr

            elif upper == "K":
                for df, dr in _KING_DELTAS:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        tsq = (nr << 3) | nf
                        tch = board[tsq]
                        if tch is not None and (tch.isupper() != is_white):
                            moves.append(Move(sq, tsq))

        return moves

    def legal_moves(self) -> List[Move]:
        legal: List[Move] = []
        mover = self.turn
        for mv in self.pseudo_legal_moves():
            tok = self.push_fast(mv)
            chk = self.in_check(mover)
            self.pop_fast(mv, tok)
            if not chk:
                legal.append(mv)
        return legal

    @classmethod
    def reconstruct_with_history(
        cls,
        initial_fen: str,
        move_history_uci: Tuple[str, ...] | List[str],
        fallback_fen: Optional[str] = None,
    ) -> "ChessState":
        """Reconstruct `ChessState` by replaying `move_history_uci` from `initial_fen` so 3-fold `position_counts` are exact."""
        if not move_history_uci:
            return cls.from_fen(fallback_fen or initial_fen)
        try:
            st = cls.from_fen(initial_fen)
            for uci in move_history_uci:
                mv = st.resolve_uci(uci)
                st._apply_unchecked(mv, record_history=True)
            if fallback_fen is not None:
                # Verify placement + turn matches fallback_fen
                if st.to_fen().split()[:4] != fallback_fen.split()[:4]:
                    return cls.from_fen(fallback_fen)
            return st
        except Exception:
            return cls.from_fen(fallback_fen or initial_fen)

    def resolve_uci(self, uci: str) -> Move:
        """Resolve a UCI string (e.g. 'e1g1', 'e2e4', 'e7e8q') against legal moves."""
        uci = uci.strip().lower()
        for mv in self.legal_moves():
            if mv.uci == uci:
                return mv
        raise ValueError(f"Illegal move {uci!r} in position {self.to_fen()}")

    def apply_move(self, move: Move) -> None:
        """Apply a verified legal move in place."""
        # Normalize flags in case Move was constructed purely from squares
        resolved: Optional[Move] = None
        for lm in self.legal_moves():
            if lm.from_sq == move.from_sq and lm.to_sq == move.to_sq and lm.promotion == move.promotion:
                resolved = lm
                break
        if resolved is None:
            raise ValueError(f"Illegal move {move.uci} in position {self.to_fen()}")
        self._apply_unchecked(resolved, record_history=True)

    def push_fast(self, move: Move) -> Tuple[Optional[str], Optional[int], Optional[str], str, Optional[int], int, int]:
        """Fast in-place pseudo-legal move application returning an `undo_token` for `pop_fast` (zero allocations!)."""
        board = self.board
        from_sq = move.from_sq
        to_sq = move.to_sq
        piece = board[from_sq]
        assert piece is not None
        captured = board[to_sq]
        old_castling = self.castling_rights
        old_ep = self.ep_square
        old_halfmove = self.halfmove_clock
        old_fullmove = self.fullmove_number
        is_white = self.turn == Color.WHITE

        ep_cap_sq: Optional[int] = None
        ep_cap_piece: Optional[str] = None
        if move.is_en_passant:
            ep_cap_sq = to_sq - 8 if is_white else to_sq + 8
            ep_cap_piece = board[ep_cap_sq]
            board[ep_cap_sq] = None

        board[from_sq] = None
        if move.promotion is not None:
            board[to_sq] = move.promotion.value if is_white else move.promotion.value.lower()
        else:
            board[to_sq] = piece

        if move.is_castling:
            if to_sq == G1:
                board[H1] = None
                board[F1] = "R"
            elif to_sq == C1:
                board[A1] = None
                board[D1] = "R"
            elif to_sq == G8:
                board[H8] = None
                board[F8] = "r"
            elif to_sq == C8:
                board[A8] = None
                board[D8] = "r"

        rights = old_castling
        if rights:
            if piece == "K":
                rights = rights.replace("K", "").replace("Q", "")
            elif piece == "k":
                rights = rights.replace("k", "").replace("q", "")
            if from_sq == A1 or to_sq == A1:
                rights = rights.replace("Q", "")
            if from_sq == H1 or to_sq == H1:
                rights = rights.replace("K", "")
            if from_sq == A8 or to_sq == A8:
                rights = rights.replace("q", "")
            if from_sq == H8 or to_sq == H8:
                rights = rights.replace("k", "")
            self.castling_rights = rights

        if (piece == "P" or piece == "p") and abs(to_sq - from_sq) == 16:
            self.ep_square = (from_sq + to_sq) >> 1
        else:
            self.ep_square = None

        if piece == "P" or piece == "p" or captured is not None or move.is_en_passant:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock = old_halfmove + 1

        if not is_white:
            self.fullmove_number = old_fullmove + 1
        self.turn = Color.BLACK if is_white else Color.WHITE

        return (piece, ep_cap_sq, ep_cap_piece, old_castling, old_ep, old_halfmove, old_fullmove if captured is None else (old_fullmove | (ord(captured) << 16)))

    def pop_fast(
        self,
        move: Move,
        token: Tuple[Optional[str], Optional[int], Optional[str], str, Optional[int], int, int],
    ) -> None:
        """Undo a `push_fast` call in place in O(1)."""
        piece, ep_cap_sq, ep_cap_piece, old_castling, old_ep, old_halfmove, packed_full = token
        board = self.board
        cap_ord = packed_full >> 16
        captured = chr(cap_ord) if cap_ord else None
        self.fullmove_number = packed_full & 0xFFFF
        self.halfmove_clock = old_halfmove
        self.ep_square = old_ep
        self.castling_rights = old_castling
        self.turn = Color.WHITE if self.turn == Color.BLACK else Color.BLACK

        to_sq = move.to_sq
        board[move.from_sq] = piece
        board[to_sq] = captured
        if ep_cap_sq is not None:
            board[ep_cap_sq] = ep_cap_piece

        if move.is_castling:
            if to_sq == G1:
                board[F1] = None
                board[H1] = "R"
            elif to_sq == C1:
                board[D1] = None
                board[A1] = "R"
            elif to_sq == G8:
                board[F8] = None
                board[H8] = "r"
            elif to_sq == C8:
                board[D8] = None
                board[A8] = "r"

    def _apply_unchecked(self, move: Move, record_history: bool = True) -> None:
        piece = self.board[move.from_sq]
        assert piece is not None
        target = self.board[move.to_sq]
        is_white = self.turn == Color.WHITE
        upper = piece.upper()

        is_capture = (target is not None) or move.is_en_passant

        # Move main piece
        self.board[move.from_sq] = None
        if move.promotion is not None:
            placed = make_piece_char(self.turn, move.promotion)
        else:
            placed = piece
        self.board[move.to_sq] = placed

        # En passant capture removal
        if move.is_en_passant:
            tf, tr = square_to_file_rank(move.to_sq)
            cap_rank = tr - 1 if is_white else tr + 1
            self.board[file_rank_to_square(tf, cap_rank)] = None

        # Castling rook movement
        if move.is_castling:
            if move.to_sq == G1:
                self.board[H1] = None
                self.board[F1] = "R"
            elif move.to_sq == C1:
                self.board[A1] = None
                self.board[D1] = "R"
            elif move.to_sq == G8:
                self.board[H8] = None
                self.board[F8] = "r"
            elif move.to_sq == C8:
                self.board[A8] = None
                self.board[D8] = "r"

        # Update castling rights
        rights = self.castling_rights
        if piece == "K":
            rights = rights.replace("K", "").replace("Q", "")
        elif piece == "k":
            rights = rights.replace("k", "").replace("q", "")
        if move.from_sq == A1 or move.to_sq == A1:
            rights = rights.replace("Q", "")
        if move.from_sq == H1 or move.to_sq == H1:
            rights = rights.replace("K", "")
        if move.from_sq == A8 or move.to_sq == A8:
            rights = rights.replace("q", "")
        if move.from_sq == H8 or move.to_sq == H8:
            rights = rights.replace("k", "")
        self.castling_rights = rights

        # Update en passant target square
        self.ep_square = None
        if upper == "P" and abs(move.to_sq - move.from_sq) == 16:
            self.ep_square = (move.from_sq + move.to_sq) // 2

        # Clocks & turn
        if upper == "P" or is_capture:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        if not is_white:
            self.fullmove_number += 1
        self.turn = self.turn.opponent

        if record_history:
            self.move_history.append(move)
            key = self.repetition_key()
            self.position_counts[key] = self.position_counts.get(key, 0) + 1

    def has_insufficient_material(self) -> bool:
        minor_squares: List[Tuple[str, int]] = []
        for sq, ch in enumerate(self.board):
            if ch is None or ch in ("K", "k"):
                continue
            if ch in ("P", "p", "R", "r", "Q", "q"):
                return False
            minor_squares.append((ch, sq))
        if len(minor_squares) <= 1:
            return True
        if len(minor_squares) == 2:
            (c1, sq1), (c2, sq2) = minor_squares
            # K+B vs K+B on same color squares
            if c1.upper() == "B" and c2.upper() == "B" and (c1.isupper() != c2.isupper()):
                f1, r1 = square_to_file_rank(sq1)
                f2, r2 = square_to_file_rank(sq2)
                if (f1 + r1) % 2 == (f2 + r2) % 2:
                    return True
        return False

    def outcome(self) -> Optional[ChessOutcome]:
        legal = self.legal_moves()
        if not legal:
            if self.in_check(self.turn):
                return ChessOutcome(winner=self.turn.opponent, reason=TerminationReason.CHECKMATE)
            return ChessOutcome(winner=None, reason=TerminationReason.STALEMATE)

        if self.halfmove_clock >= 100:
            return ChessOutcome(winner=None, reason=TerminationReason.FIFTY_MOVE_RULE)

        if self.position_counts.get(self.repetition_key(), 0) >= 3:
            return ChessOutcome(winner=None, reason=TerminationReason.THREEFOLD_REPETITION)

        if self.has_insufficient_material():
            return ChessOutcome(winner=None, reason=TerminationReason.INSUFFICIENT_MATERIAL)

        return None

    def match_observed_grid(self, observed_grid: List[Optional[str]]) -> Optional[Move]:
        """Match a physically observed 64-square grid against all legal transitions.

        Handles physical pawn promotion seamlessly: if a physical Pawn ('P' or 'p')
        is placed on the promotion rank, it matches Queen promotion ('Q' or 'q').
        """
        if len(observed_grid) != 64:
            raise ValueError("observed_grid must have length 64")

        for mv in self.legal_moves():
            cand = self.copy()
            cand._apply_unchecked(mv, record_history=False)
            if cand.board == observed_grid:
                return mv
            # Physical pawn placed on back rank without physical queen swap -> auto-queen
            if mv.promotion == PieceType.QUEEN:
                alt_grid = observed_grid.copy()
                pawn_ch = "P" if self.turn == Color.WHITE else "p"
                queen_ch = "Q" if self.turn == Color.WHITE else "q"
                if alt_grid[mv.to_sq] == pawn_ch:
                    alt_grid[mv.to_sq] = queen_ch
                    if cand.board == alt_grid:
                        return mv
        return None

    def ascii_board(self) -> str:
        lines = []
        for rank_idx in range(7, -1, -1):
            row = [self.board[file_rank_to_square(f, rank_idx)] or "." for f in range(8)]
            lines.append(f"{rank_idx + 1}  " + " ".join(row))
        lines.append("   a b c d e f g h")
        return "\n".join(lines)
