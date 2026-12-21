"""Unit tests for FIDE chess rules (perft, special moves, transition matching) and built-in engine."""

from chessbench.chess_core import (
    STARTING_FEN,
    BuiltinChessEngine,
    ChessState,
    Move,
    TerminationReason,
    parse_square,
)
from chessbench.config import Color, PieceType


def perft(state: ChessState, depth: int) -> int:
    if depth == 0:
        return 1
    moves = state.legal_moves()
    if depth == 1:
        return len(moves)
    total = 0
    for mv in moves:
        nxt = state.copy()
        nxt._apply_unchecked(mv, record_history=False)
        total += perft(nxt, depth - 1)
    return total


def test_starting_position_perft():
    s = ChessState.from_fen(STARTING_FEN)
    assert perft(s, 1) == 20
    assert perft(s, 2) == 400
    assert perft(s, 3) == 8902


def test_kiwipete_perft_and_special_moves():
    # Famous "Kiwipete" position covering castling, EP, captures, promotions, checks
    kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    s = ChessState.from_fen(kiwipete)
    assert perft(s, 1) == 48
    assert perft(s, 2) == 2039


def test_en_passant_horizontal_pin_perft():
    # Position 3 from Chess Programming Wiki perft suite (tests pinned EP edge case!)
    pos3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
    s = ChessState.from_fen(pos3)
    assert perft(s, 1) == 14
    assert perft(s, 2) == 191
    assert perft(s, 3) == 2812


def test_scholars_mate_and_transition_matching():
    s = ChessState.from_fen(STARTING_FEN)
    for uci in ("e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6"):
        s.apply_move(s.resolve_uci(uci))

    # Simulate physical observation of Qxf7#
    expected_after = s.copy()
    expected_after.apply_move(expected_after.resolve_uci("h5f7"))

    matched = s.match_observed_grid(expected_after.board)
    assert matched is not None
    assert matched.uci == "h5f7"

    s.apply_move(matched)
    outcome = s.outcome()
    assert outcome is not None
    assert outcome.winner == Color.WHITE
    assert outcome.reason == TerminationReason.CHECKMATE


def test_physical_pawn_auto_queen_matching():
    s = ChessState.from_fen("8/4P3/8/8/8/8/7k/4K3 w - - 0 1")
    # Physical robot moves physical pawn 'P' from e7 to e8 without swapping body mesh
    grid = s.board.copy()
    grid[parse_square("e7")] = None
    grid[parse_square("e8")] = "P"
    matched = s.match_observed_grid(grid)
    assert matched is not None
    assert matched.uci == "e7e8q"
    assert matched.promotion == PieceType.QUEEN


def test_builtin_engine_finds_mate_in_one():
    # White to move: Qxf7#
    s = ChessState.from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    engine = BuiltinChessEngine(max_depth=2, noise_cp=0)
    mv = engine.select_move(s)
    assert mv.uci == "h5f7"
