"""Tests for the Native C99 Bitboard Chess Engine (perft, tactics, speed) and consolidated agent roster."""

from __future__ import annotations

import time

from chessbench import ApexBulletAgent, EstimatedStateAgent, make_agent
from chessbench.agents import AGENT_REGISTRY
from chessbench.chess_core import (
    STARTING_FEN,
    ChessState,
    NativeChessEngine,
    native_engine_available,
    native_perft,
)


def test_native_bitboard_perft_exact_legality() -> None:
    assert native_engine_available(), "Expected compiled C99 bitboard engine (_fast_engine.so)"
    assert native_perft(STARTING_FEN, 1) == 20
    assert native_perft(STARTING_FEN, 2) == 400
    assert native_perft(STARTING_FEN, 3) == 8902
    assert native_perft(STARTING_FEN, 4) == 197281
    # Kiwipete: castling, promotions, en passant, discovered checks
    kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    assert native_perft(kiwipete, 1) == 48
    assert native_perft(kiwipete, 2) == 2039
    assert native_perft(kiwipete, 3) == 97862
    # En-passant horizontal pin trap
    ep_pin = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
    assert native_perft(ep_pin, 4) == 43238


def test_native_engine_tactics_depth_and_speed() -> None:
    eng = NativeChessEngine(max_depth=12, max_time_sec=0.050, use_book=False)
    try:
        # Morphy Opera Game forced queen sacrifice mate-in-2 (Qb8+! Nxb8 Rd8#)
        opera = ChessState.from_fen("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16")
        ranked_opera = eng.rank_root_moves(opera, budget_override_sec=0.050)
        assert ranked_opera[0][0].uci == "b3b8"
        assert ranked_opera[0][1] > 28000

        # Middlegame speed: must reach >= depth 7 in 50 ms!
        mid = ChessState.from_fen("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
        t0 = time.perf_counter()
        ranked_mid = eng.rank_root_moves(mid, budget_override_sec=0.050)
        dt = time.perf_counter() - t0
        assert len(ranked_mid) > 20
        assert eng.last_depth_reached >= 7, f"Expected depth >= 7 in 50 ms, got {eng.last_depth_reached}"
        assert dt < 0.25
    finally:
        eng.close()


def test_consolidated_agent_registry_and_apex_obs_variants() -> None:
    expected_core = {"apex", "apex_noisy", "apex_rgbd", "simple", "never_timeout", "vlm_move", "vlm_ee", "magic_1000", "magic", "human"}
    assert expected_core.issubset(set(AGENT_REGISTRY.keys()))
    # Removed redundant intermediate stepping-stone agents
    for legacy in ("fast", "turbo", "optimal", "optimal_angled", "time_aware", "estimated", "rgbd", "noisy_gt", "survival"):
        assert legacy not in AGENT_REGISTRY

    a_gt = make_agent("apex", seed=0)
    a_noisy = make_agent("apex:obs=noisy_gt,noise_mm=5.0", seed=0)
    a_rgbd = make_agent("apex:obs=rgbd", seed=0)
    try:
        assert type(a_gt) is ApexBulletAgent
        assert isinstance(a_gt.strong_engine, NativeChessEngine)
        assert isinstance(a_noisy, EstimatedStateAgent) and a_noisy.estimator_mode == "noisy_gt"
        assert isinstance(a_rgbd, EstimatedStateAgent) and a_rgbd.estimator_mode == "rgbd"
        assert isinstance(a_rgbd.strong_engine, NativeChessEngine)
    finally:
        a_gt.close()
        a_noisy.close()
        a_rgbd.close()
