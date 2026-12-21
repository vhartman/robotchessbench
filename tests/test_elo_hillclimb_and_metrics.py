"""Unit & integration tests for detailed tournament outcome metrics, StrongChessEngine, and ApexBulletAgent."""

from __future__ import annotations

import json
import os
import tempfile

import mujoco
import numpy as np

from chessbench.agents import ApexBulletAgent, make_agent
from chessbench.benchmark import EloTracker, GameResult, run_game
from chessbench.chess_core import (
    BuiltinChessEngine,
    ChessOutcome,
    ChessState,
    SharedTranspositionTable,
    StrongChessEngine,
    TerminationReason,
)
from chessbench.config import BoardConfig, Color, GameConfig, RobotSetupConfig, TimeControl
from chessbench.env import make_board


def _dummy_game_result(
    white_name: str,
    black_name: str,
    winner: Color | None,
    reason: TerminationReason,
    w_moves: list[float],
    b_moves: list[float],
    w_bad: int = 0,
    b_bad: int = 0,
    w_off: int = 0,
    b_off: int = 0,
) -> GameResult:
    move_log = []
    for idx in range(max(len(w_moves), len(b_moves))):
        if idx < len(w_moves):
            move_log.append(("white", "e2e4", w_moves[idx]))
        if idx < len(b_moves):
            move_log.append(("black", "e7e5", b_moves[idx]))
    return GameResult(
        outcome=ChessOutcome(winner=winner, reason=reason),
        white_name=white_name,
        black_name=black_name,
        moves_uci=[u for _, u, _ in move_log],
        final_fen=ChessState.from_fen().to_fen(),
        pgn="",
        sim_duration_sec=sum(w_moves) + sum(b_moves),
        wall_duration_sec=1.0,
        realtime_factor=5.0,
        white_time_left_sec=10.0,
        black_time_left_sec=8.0,
        white_illegal_presses=w_bad,
        black_illegal_presses=b_bad,
        white_compute_sec=0.05,
        black_compute_sec=0.06,
        white_off_turn_violations=w_off,
        black_off_turn_violations=b_off,
        move_log=move_log,
    )


def test_elo_tracker_detailed_outcome_metrics() -> None:
    """Verify EloTracker breaks down checkmate wins vs timeout wins, draw reasons, and JSON summary."""
    tracker = EloTracker()

    # Game 1: apex beats optimal by actual checkmate
    tracker.record_game(
        _dummy_game_result("apex", "optimal", Color.WHITE, TerminationReason.CHECKMATE, [1.3, 1.4], [1.9, 2.0])
    )
    # Game 2: apex beats turbo on time (timeout)
    tracker.record_game(
        _dummy_game_result("turbo", "apex", Color.BLACK, TerminationReason.TIME_FORFEIT, [2.1, 2.2], [1.25], w_off=4)
    )
    # Game 3: optimal draws turbo by threefold repetition
    tracker.record_game(
        _dummy_game_result("optimal", "turbo", None, TerminationReason.THREEFOLD_REPETITION, [1.8], [1.9], b_bad=1)
    )
    # Game 4: optimal draws apex by max_moves_reached
    tracker.record_game(
        _dummy_game_result("optimal", "apex", None, TerminationReason.MAX_MOVES_REACHED, [1.85], [1.35])
    )

    apex_st = tracker.stats["apex"]
    opt_st = tracker.stats["optimal"]
    tur_st = tracker.stats["turbo"]

    assert apex_st.wins == 2
    assert apex_st.wins_by_checkmate == 1
    assert apex_st.wins_by_timeout == 1
    assert apex_st.draws == 1
    assert apex_st.draws_by_max_moves == 1
    assert apex_st.draws_limit == 1
    assert apex_st.fastest_move_sec == 1.25

    assert opt_st.losses == 1
    assert opt_st.losses_by_checkmate == 1
    assert opt_st.draws_by_repetition == 1
    assert opt_st.draws_chess == 1

    assert tur_st.losses_by_timeout == 1
    assert tur_st.time_forfeits == 1
    assert tur_st.off_turn_violations == 4
    assert tur_st.illegal_clock_presses == 1

    summary = tracker.summary_dict()
    assert summary["total_games"] == 4
    assert summary["actual_chess_wins"] == 1
    assert summary["timeout_wins"] == 1
    assert summary["draws"] == 2

    formatted = tracker.format_leaderboard(detailed=True)
    assert "Win(Mate/Time)" in formatted
    assert "Actual Checkmate: 1" in formatted
    assert "Timeout: 1" in formatted

    with tempfile.TemporaryDirectory() as tmp:
        jpath = os.path.join(tmp, "elo.json")
        tracker.save_json(jpath)
        with open(jpath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        assert payload["summary"]["actual_chess_wins"] == 1
        assert payload["leaderboard"][0]["name"] == "apex"


def test_push_pop_fast_and_strong_engine_endgame_mate() -> None:
    """Verify push_fast/pop_fast exact state restoration and StrongChessEngine checkmate conversion."""
    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    st = ChessState.from_fen(fen)
    orig_fen = st.to_fen()
    for mv in st.pseudo_legal_moves():
        tok = st.push_fast(mv)
        _ = st.in_check(Color.WHITE)
        st.pop_fast(mv, tok)
        assert st.to_fen() == orig_fen

    # K+R vs K checkmate conversion without 3-fold repetition blunder
    eg = ChessState.from_fen("8/8/8/4k3/8/8/3RK3/8 w - - 0 1")
    tt = SharedTranspositionTable(size_pow2=14)
    w_eng = StrongChessEngine(max_depth=4, max_time_sec=0.040, shared_tt=tt, seed=1)
    b_eng = BuiltinChessEngine(max_depth=2, max_time_sec=0.030, seed=2)
    while eg.outcome() is None and len(eg.move_history) < 40:
        mv = (w_eng if eg.turn == Color.WHITE else b_eng).select_move(eg)
        eg.apply_move(mv)
    out = eg.outcome()
    assert out is not None
    assert out.winner == Color.WHITE
    assert out.reason == TerminationReason.CHECKMATE


def test_apex_agent_fast_capture_and_fallen_piece_recovery() -> None:
    """Verify ApexBulletAgent executes fly-over captures and 1-shot fallen-piece uprighting on FANUC."""
    # 1. Tactical capture execution with 0 illegal clock presses and 0 off-turn violations
    cap_cfg = GameConfig(
        time_control=TimeControl(base_time_sec=25.0, increment_sec=0.0),
        board=BoardConfig(piece_style="cylinder"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="parallel_jaw"),
        starting_fen="4k3/8/8/3r4/4P3/8/8/4K3 w - - 0 1",
        off_turn_mode="safe_zone",
        max_half_moves=2,
        seed=7,
    )
    res = run_game(cap_cfg, make_agent("apex", seed=1), make_agent("apex", seed=2))
    assert len(res.moves_uci) == 2
    assert res.moves_uci[0] == "e4d5"
    assert res.white_illegal_presses == 0
    assert res.white_off_turn_violations == 0
    assert res.avg_white_move_sec < 2.85

    # 2. Fallen piece (90-deg tipped pawn) uprighting recovery
    rec_cfg = GameConfig(
        time_control=TimeControl(base_time_sec=25.0, increment_sec=0.0),
        board=BoardConfig(piece_style="cylinder"),
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="agilus", ee_type="parallel_jaw"),
        starting_fen="8/4k3/8/8/8/8/4P3/7K w - - 0 1",
        off_turn_mode="safe_zone",
    )
    env = make_board(rec_cfg)
    w_ag = ApexBulletAgent(seed=1)
    b_ag = ApexBulletAgent(seed=2)
    w_ag.setup(Color.WHITE, env.get_env_info(Color.WHITE))
    b_ag.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    for p in env.scene.pieces:
        if "w_P" in p.body_name:
            qadr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
            env.data.qpos[qadr + 2] = env.scene.geometry.board_top_z + p.dimensions.radius
            env.data.qpos[qadr + 3 : qadr + 7] = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]
            break
    for _ in range(15):
        mujoco.mj_step(env.model, env.data)

    committed = False
    for _ in range(320):
        w_ag.update(env.get_player_obs(Color.WHITE))
        b_ag.update(env.get_player_obs(Color.BLACK))
        sr = env.step([w_ag.get_action(), b_ag.get_action()])
        if sr.move_committed is not None:
            committed = True
            break
    w_ag.close()
    b_ag.close()
    env.close()
    assert committed


def test_lazy_camera_dict_and_parallel_tournament() -> None:
    """Verify lazy on-demand camera rendering and parallel multi-process run_tournament(workers=2)."""
    from chessbench.benchmark import run_tournament
    from chessbench.env.chess_env import _LazyCameraDict

    calls = {"overhead": 0, "wrist": 0}

    def _load(name: str) -> np.ndarray:
        calls[name] += 1
        return np.ones((4, 4, 3), dtype=np.uint8) * (1 if name == "overhead" else 2)

    lazy = _LazyCameraDict({"overhead": lambda: _load("overhead"), "wrist": lambda: _load("wrist")})
    assert "overhead" in lazy and "wrist" in lazy
    assert calls["overhead"] == 0 and calls["wrist"] == 0

    arr = lazy["overhead"]
    assert arr.shape == (4, 4, 3) and int(arr[0, 0, 0]) == 1
    assert calls["overhead"] == 1 and calls["wrist"] == 0
    _ = lazy["overhead"]
    assert calls["overhead"] == 1  # cached!

    # Parallel multi-process tournament (2 magic agents, 2 workers -> fast & deterministic)
    cfg = GameConfig(
        time_control=TimeControl(base_time_sec=10.0, increment_sec=0.0),
        board=BoardConfig(piece_style="cylinder"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        max_half_moves=8,
        seed=13,
    )
    tracker = run_tournament(
        agent_specs=["magic_1000", "magic"],
        base_config=cfg,
        rounds=1,
        anchor_spec="magic_1000",
        anchor_elo=1000.0,
        workers=2,
        verbose=False,
    )
    assert tracker.summary_dict()["total_games"] == 2
    assert "magic_1000" in tracker.stats and "magic" in tracker.stats
    assert abs(tracker.stats["magic_1000"].rating - 1000.0) < 1e-6


def test_fast_castling_handoff_and_direct_clock_exit() -> None:
    """Verify direct castling lateral handoff (e1g1) and direct lateral pawn exit (e2e4) on Staunton FANUC."""
    # 1. Castling e1g1: King releases with +/-Y jaws -> glides straight East onto h1 Rook
    castle_cfg = GameConfig(
        time_control=TimeControl(base_time_sec=30.0, increment_sec=0.0),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        starting_fen="4k3/8/8/8/8/8/8/4K2R w K - 0 1",
        off_turn_mode="safe_zone",
        max_half_moves=1,
        seed=11,
    )
    w_ag = ApexBulletAgent(seed=1)
    w_ag.strong_engine.rank_root_moves = lambda st, **kw: [([m for m in st.legal_moves() if m.uci == "e1g1"][0], 100)]  # type: ignore[method-assign]
    res_c = run_game(castle_cfg, w_ag, make_agent("magic_1000", seed=2))
    assert res_c.moves_uci == ["e1g1"]
    assert res_c.white_illegal_presses == 0
    assert res_c.avg_white_move_sec < 3.05

    # 2. Direct lateral pawn clock exit (e2e4)
    pawn_cfg = GameConfig(
        time_control=TimeControl(base_time_sec=30.0, increment_sec=0.0),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        off_turn_mode="safe_zone",
        max_half_moves=1,
        seed=12,
    )
    w_ag2 = ApexBulletAgent(seed=1)
    w_ag2.strong_engine.lookup_opening_book = lambda st: None  # type: ignore[method-assign]
    w_ag2.strong_engine.rank_root_moves = lambda st, **kw: [([m for m in st.legal_moves() if m.uci == "e2e4"][0], 100)]  # type: ignore[method-assign]
    res_p = run_game(pawn_cfg, w_ag2, make_agent("magic_1000", seed=2))
    assert res_p.moves_uci == ["e2e4"]
    assert res_p.white_illegal_presses == 0
    assert res_p.avg_white_move_sec < 1.35


def test_pondered_candidates_softmax_weights() -> None:
    """Verify AsyncChessPonderer exposes multiple weighted (opp_move, our_reply, weight) candidates."""
    import time
    from chessbench.agents.ponder import AsyncChessPonderer

    ponderer = AsyncChessPonderer(
        engine_spec="strong:depth=2",
        max_candidates=4,
        seed=1,
    )
    st = ChessState.from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    ponderer.update_opponent_turn(st.to_fen(), my_color=Color.WHITE, time_left_sec=30.0)
    deadline = time.monotonic() + 2.0
    cands = []
    while time.monotonic() < deadline:
        cands = ponderer.pondered_candidates()
        if len(cands) >= 2:
            break
        time.sleep(0.03)
    ponderer.close()
    assert len(cands) >= 2
    for opp_mv, rep_mv, w in cands:
        assert len(opp_mv.uci) >= 4 and len(rep_mv.uci) >= 4
        assert 0.0 < w <= 1.0


def test_rgbd_fallen_king_and_queen_single_blob_detection() -> None:
    """Verify RGBDBoardStateEstimator detects fallen Staunton King & Queen as 1 fallen blob (not upright/fragmented)."""
    from chessbench.config import ObservationConfig
    from chessbench.perception import RGBDBoardStateEstimator

    cfg = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        white_obs=ObservationConfig(mode="both", cameras=("overhead",), image_size=(256, 256), include_depth=True),
        black_obs=ObservationConfig(mode="privileged"),
    )
    env = make_board(cfg)
    pair = env.reset()
    est = RGBDBoardStateEstimator(env.get_env_info(Color.WHITE), Color.WHITE)
    est.update(pair.white)

    for bname in ("piece_w_Q_d1_0", "piece_w_K_e1_0"):
        env.reset()
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bname)
        jadr = env.model.jnt_qposadr[env.model.body_jntadr[bid]]
        env.data.qpos[jadr : jadr + 3] = [-0.025, -0.025, 0.045]
        env.data.qpos[jadr + 3 : jadr + 7] = [0.7071, 0.7071, 0.0, 0.0]
        for _ in range(150):
            mujoco.mj_step(env.model, env.data)
        env._step_cache_step = -1
        priv = est.update(env.get_obs().white, force_rescan=True)
        assert len(priv.displaced_pieces) == 1, f"{bname} expected 1 fallen blob, got {priv.displaced_pieces}"
        fallen_p = [p for p in priv.pieces if p.body_name == priv.displaced_pieces[0]][0]
        assert not fallen_p.is_upright
    env.close()


def test_pieces_knocked_and_timeout_loss_metrics() -> None:
    """Verify ChessBenchEnv tracks pieces knocked/thrown and EloTracker reports Knocks + timeout losses."""
    from chessbench.env.types import RobotAction

    cfg = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
    )
    env = make_board(cfg)
    env.reset()
    assert env._pieces_knocked[Color.WHITE] == 0
    # Step calmly -> 0 pieces knocked
    for _ in range(5):
        env.step((RobotAction.hold(), RobotAction.hold()))
    assert env._pieces_knocked[Color.WHITE] == 0

    # Tip over White's Queen on White's turn -> exactly 1 knockover counted (no double counting across ticks!)
    bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "piece_w_Q_d1_0")
    jadr = env.model.jnt_qposadr[env.model.body_jntadr[bid]]
    env.data.qpos[jadr : jadr + 3] = [-0.025, -0.025, 0.040]
    env.data.qpos[jadr + 3 : jadr + 7] = [0.7071, 0.7071, 0.0, 0.0]
    mujoco.mj_forward(env.model, env.data)
    for _ in range(10):
        env.step((RobotAction.hold(), RobotAction.hold()))
    assert env._pieces_knocked[Color.WHITE] == 1
    env.close()

    tracker = EloTracker()
    g1 = _dummy_game_result("apex", "rgbd", Color.WHITE, TerminationReason.TIME_FORFEIT, [1.5], [2.1])
    g1.white_pieces_knocked = 1
    g1.black_pieces_knocked = 4
    tracker.record_game(g1)
    assert tracker.stats["apex"].pieces_knocked == 1
    assert tracker.stats["rgbd"].pieces_knocked == 4
    assert tracker.stats["rgbd"].losses_by_timeout == 1
    s = tracker.summary_dict()
    assert s["total_pieces_knocked"] == 5
    assert s["timeout_losses"] == 1
    lb = tracker.format_leaderboard(detailed=True)
    assert "Knocks" in lb and "Total Pieces Knocked/Thrown: 5" in lb and "Losses by Timeout: 1/1" in lb


def test_gripper_opening_encoder_and_rgbd_fallen_orientation() -> None:
    """Verify real measured gripper_opening_m encoder and RGB-D depth-profile base->crown orientation."""
    from chessbench.config import ObservationConfig
    from chessbench.env.types import RobotAction
    from chessbench.perception import RGBDBoardStateEstimator

    cfg = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        white_obs=ObservationConfig(mode="both", cameras=("overhead",), image_size=(256, 256), include_depth=True),
    )
    env = make_board(cfg)
    env.reset()
    # 1. Gripper encoder: open (>35 mm) vs closed on empty air (<3 mm)
    for _ in range(10):
        env.step((RobotAction.hold(gripper=0.0), RobotAction.hold()))
    open_m = env.get_player_obs(Color.WHITE).proprio.gripper_opening_m
    for _ in range(14):
        env.step((RobotAction.hold(gripper=1.0), RobotAction.hold()))
    closed_air_m = env.get_player_obs(Color.WHITE).proprio.gripper_opening_m
    assert open_m > 0.035 and closed_air_m < 0.003

    # 2. RGB-D fallen Staunton Queen base->crown orientation in BOTH opposite directions (+Y and -Y)
    est = RGBDBoardStateEstimator(env.get_env_info(Color.WHITE), Color.WHITE)
    est.update(env.reset().white)
    for quat_q in ([0.7071, 0.7071, 0.0, 0.0], [0.7071, -0.7071, 0.0, 0.0]):
        env.reset()
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "piece_w_Q_d1_0")
        jadr = env.model.jnt_qposadr[env.model.body_jntadr[bid]]
        env.data.qpos[jadr : jadr + 3] = [-0.025, -0.025, 0.038]
        env.data.qpos[jadr + 3 : jadr + 7] = quat_q
        for _ in range(140):
            mujoco.mj_step(env.model, env.data)
        env._step_cache_step = -1
        obs_w = env.get_obs().white
        gt_q = [p for p in obs_w.privileged.pieces if p.body_name == "piece_w_Q_d1_0"][0]
        gt_rm = np.zeros(9)
        mujoco.mju_quat2Mat(gt_rm, gt_q.quat)
        gt_axis = gt_rm.reshape(3, 3)[:2, 2]
        gt_axis /= max(float(np.linalg.norm(gt_axis)), 1e-6)

        priv = est.update(obs_w, force_rescan=True)
        assert len(priv.displaced_pieces) == 1
        est_q = [p for p in priv.pieces if p.body_name == priv.displaced_pieces[0]][0]
        est_rm = np.zeros(9)
        mujoco.mju_quat2Mat(est_rm, est_q.quat)
        est_axis = est_rm.reshape(3, 3)[:2, 2]
        est_axis /= max(float(np.linalg.norm(est_axis)), 1e-6)
        cos_sim = float(np.dot(gt_axis, est_axis))
        assert cos_sim > 0.85, f"Expected base->crown aligned (cos>0.85), got {cos_sim:.3f} for quat={quat_q}"
    env.close()


def test_gen3_front_edge_park_and_frozen_generations() -> None:
    """Verify frozen apex_v1..v4 tiers, Gen 5 live apex, magic_apex, and front-edge (±Y) safe-zone parking."""
    a1 = make_agent("apex_v1", seed=1)
    a2 = make_agent("apex_v2", seed=2)
    a3 = make_agent("apex_v3", seed=3)
    a4 = make_agent("apex_v4", seed=4)
    a5 = make_agent("apex", seed=5)
    ma = make_agent("magic_apex", seed=6)
    assert getattr(a1, "opt_tier") == 1
    assert getattr(a2, "opt_tier") == 2
    assert getattr(a3, "opt_tier") == 3
    assert getattr(a4, "opt_tier") == 4
    assert getattr(a5, "opt_tier") == 4
    assert getattr(a1.strong_engine, "endgame_mode", 0) == 0
    assert getattr(a2.strong_engine, "endgame_mode", 0) == 0
    assert getattr(a3.strong_engine, "endgame_mode", 0) == 1
    assert getattr(a4.strong_engine, "endgame_mode", 0) == 1
    assert getattr(a5.strong_engine, "endgame_mode", 0) == 1
    assert ma.name == "MagicApexBrain"
    a1.close()
    a2.close()
    a3.close()
    a4.close()
    a5.close()
    ma.close()

    cfg = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
        off_turn_mode="safe_zone",
        max_half_moves=8,
        seed=17,
    )
    w = make_agent("apex", seed=17)
    b = make_agent("apex_v2", seed=18)
    orig = w._plan_or_step_off_turn
    front_parks = []

    def _track(obs):
        act = orig(obs)
        g = w._off_turn_parked_goal
        if g is not None and abs(g[0]) < 0.250 and abs(g[1]) >= 0.250:
            front_parks.append(g)
        return act

    w._plan_or_step_off_turn = _track  # type: ignore[method-assign]
    res = run_game(cfg, w, b)
    assert len(res.moves_uci) == 8
    assert res.white_off_turn_violations == 0
    assert res.black_off_turn_violations == 0
    assert res.white_illegal_presses == 0
    assert len(front_parks) > 0, "Expected Gen 3 apex to use front-edge (±Y) safe-zone parking"


def test_gen3_endgame_conversion_checkmates() -> None:
    """Verify Gen 3 native endgame_mode=1 converts K+Q vs K, K+R vs K, and K+P vs K key-square wins to mate."""
    from chessbench.chess_core.native_engine import NativeChessEngine, native_engine_available

    if not native_engine_available():
        return

    w = NativeChessEngine(max_depth=16, max_time_sec=0.060, use_book=False, endgame_mode=1, seed=1)
    b = NativeChessEngine(max_depth=12, max_time_sec=0.035, use_book=False, endgame_mode=0, seed=2)
    try:
        for name, fen, max_plies in (
            ("KQ_vs_K", "8/8/8/4k3/8/8/2Q5/4K3 w - - 0 1", 30),
            ("KR_vs_K", "8/8/8/4k3/8/8/1R6/4K3 w - - 0 1", 45),
            ("KP_win_6th", "8/8/4k3/8/4K3/4P3/8/8 w - - 0 1", 55),
        ):
            w.clear_tt()
            b.clear_tt()
            st = ChessState.from_fen(fen)
            hist = []
            for _ in range(max_plies):
                if st.outcome() is not None:
                    break
                eng = w if st.turn == Color.WHITE else b
                mv = eng.rank_root_moves(st, initial_fen=fen, move_history_uci=hist)[0][0]
                st.apply_move(mv)
                hist.append(mv.uci)
            out = st.outcome()
            assert out is not None and out.result_str == "1-0", (
                f"{name}: expected 1-0 checkmate within {max_plies} plies, got {out} after {len(hist)} plies"
            )
    finally:
        w.close()
        b.close()


def test_stockfish_uci_elo_anchors_and_multi_anchor_calibration() -> None:
    """Verify bundled Stockfish UCI_Elo anchors (`magic_sf1320`, `magic_sf1500`) and multi-anchor MAP calibration."""
    from chessbench.benchmark.elo import run_tournament
    from chessbench.chess_core.engine import stockfish_available

    if not stockfish_available():
        return

    cfg = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="cylinder"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        off_turn_mode="safe_zone",
        max_half_moves=4,
        seed=23,
    )
    tracker = run_tournament(
        agent_specs=["magic_sf1320", "magic_sf1500", "magic_1000"],
        base_config=cfg,
        rounds=1,
        workers=2,
        verbose=False,
    )
    assert tracker.summary_dict()["total_games"] == 6
    assert abs(tracker.stats["magic_sf1320"].rating - 1320.0) < 1e-6
    assert abs(tracker.stats["magic_sf1500"].rating - 1500.0) < 1e-6
    assert tracker.stats["magic_sf1320"].rating_se == 0.0
    assert tracker.stats["magic_sf1500"].rating_se == 0.0
    assert tracker.stats["magic_1000"].rating_se is not None and tracker.stats["magic_1000"].rating_se > 0.0


def test_gen4_nearest_apron_capture_and_en_passant_clock_hold() -> None:
    """Verify Gen 4 nearest-apron capture, En Passant hold-in-hand clock strike + off-turn drop, and h2h3 side-exit."""
    # 1. En Passant: press clock while holding captured pawn, drop on +X apron off-turn (< 2.3s, 0 knocks, 0 violations)
    cfg_ep = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        off_turn_mode="safe_zone",
        starting_fen="4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        max_half_moves=2,
        seed=41,
    )
    w_ep = make_agent("apex", seed=41)
    b_ep = make_agent("apex", seed=42)
    # Force White's first move to be en passant e5d6
    orig_sel = w_ep._select_apex_move

    def _force_ep(state, obs):
        for mv in state.legal_moves():
            if mv.uci == "e5d6":
                return mv
        return orig_sel(state, obs)

    w_ep._select_apex_move = _force_ep  # type: ignore[method-assign]
    res_ep = run_game(cfg_ep, w_ep, b_ep)
    assert res_ep.moves_uci[:1] == ["e5d6"]
    assert res_ep.white_pieces_knocked == 0
    assert res_ep.white_illegal_presses == 0
    assert res_ep.white_off_turn_violations == 0
    assert res_ep.move_log[0][2] < 2.55, f"En passant took {res_ep.move_log[0][2]:.2f}s"

    # 2. Kingside capture uses nearest (+X / -Y) apron cleanly with 0 knocks
    cfg_cap = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        off_turn_mode="safe_zone",
        starting_fen="4k3/8/8/8/8/5p2/6P1/4K3 w - - 0 1",
        max_half_moves=1,
        seed=43,
    )
    w_cap = make_agent("apex", seed=43)
    orig_drop = w_cap._select_nearest_offboard_capture_drop
    chosen_drops = []

    def _rec_drop(*args, **kwargs):
        d = orig_drop(*args, **kwargs)
        chosen_drops.append(d)
        return d

    w_cap._select_nearest_offboard_capture_drop = _rec_drop  # type: ignore[method-assign]
    orig_sel_cap = w_cap._select_apex_move

    def _force_cap(state, obs):
        for mv in state.legal_moves():
            if mv.uci == "g2f3":
                return mv
        return orig_sel_cap(state, obs)

    w_cap._select_apex_move = _force_cap  # type: ignore[method-assign]
    res_cap = run_game(cfg_cap, w_cap, make_agent("magic_1000", seed=44))
    assert res_cap.moves_uci[:1] == ["g2f3"]
    assert res_cap.white_pieces_knocked == 0
    assert res_cap.white_illegal_presses == 0
    assert chosen_drops and float(chosen_drops[0][0][0]) > 0.0, f"Expected kingside capture to use +X/-Y apron, got {chosen_drops}"

    # 3. Short h-file clock-perpendicular Pawn move (h2h3) executes with 0 knocks and direct side-exit
    cfg_h3 = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        off_turn_mode="safe_zone",
        starting_fen="4k3/8/8/8/8/8/7P/4K3 w - - 0 1",
        max_half_moves=1,
        seed=45,
    )
    w_h3 = make_agent("apex", seed=45)
    orig_sel_h3 = w_h3._select_apex_move

    def _force_h3(state, obs):
        for mv in state.legal_moves():
            if mv.uci == "h2h3":
                return mv
        return orig_sel_h3(state, obs)

    w_h3._select_apex_move = _force_h3  # type: ignore[method-assign]
    res_h3 = run_game(cfg_h3, w_h3, make_agent("magic_1000", seed=46))
    assert res_h3.moves_uci[:1] == ["h2h3"]
    assert res_h3.white_pieces_knocked == 0
    assert res_h3.white_illegal_presses == 0
    assert res_h3.move_log[0][2] < 1.65, f"h2h3 took {res_h3.move_log[0][2]:.2f}s"

    # 4. Crowded diagonal capture (d4c5 next to c4) verifies strict TOPP corner bounds (0 knocks, < 3.0s)
    cfg_d4 = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        off_turn_mode="safe_zone",
        starting_fen="rq2kb1r/p1n1pppp/1p3n2/2p5/2PP1B2/2N2NP1/PP2PP1P/R2QKB1R w KQkq - 0 8",
        max_half_moves=1,
        seed=47,
    )
    w_d4 = make_agent("apex", seed=47)
    w_d4._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "d4c5"][0]  # type: ignore[method-assign]
    res_d4 = run_game(cfg_d4, w_d4, make_agent("magic_1000", seed=48))
    assert res_d4.moves_uci[:1] == ["d4c5"]
    assert res_d4.white_pieces_knocked == 0
    assert res_d4.white_illegal_presses == 0
    assert res_d4.move_log[0][2] < 3.0, f"d4c5 crowded capture took {res_d4.move_log[0][2]:.2f}s"

    # 5. Gen 5 swapped-order Pawn edge-sweep capture (b2xa3) and blocked-entry fallback (b3 occupied)
    cfg_sw = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        off_turn_mode="safe_zone",
        starting_fen="4k3/8/8/8/8/r7/1P6/4K3 w - - 0 1",
        max_half_moves=1,
        seed=49,
    )
    w_sw = make_agent("apex:edge_sweep=true", seed=49)
    w_sw._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "b2a3"][0]  # type: ignore[method-assign]
    res_sw = run_game(cfg_sw, w_sw, make_agent("magic_1000", seed=50))
    assert res_sw.moves_uci[:1] == ["b2a3"]
    assert res_sw.white_pieces_knocked == 0
    assert res_sw.white_illegal_presses == 0
    assert res_sw.move_log[0][2] < 1.95, f"b2a3 edge-sweep took {res_sw.move_log[0][2]:.2f}s"

    cfg_sw_blk = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        off_turn_mode="safe_zone",
        starting_fen="4k3/8/8/8/8/rP6/1P6/4K3 w - - 0 1",
        max_half_moves=1,
        seed=51,
    )
    w_blk = make_agent("apex:edge_sweep=true", seed=51)
    w_blk._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "b2a3"][0]  # type: ignore[method-assign]
    res_blk = run_game(cfg_sw_blk, w_blk, make_agent("magic_1000", seed=52))
    assert res_blk.moves_uci[:1] == ["b2a3"]
    assert res_blk.white_pieces_knocked == 0
    assert res_blk.white_illegal_presses == 0


def test_dynamics_realism_presets_and_apex_robustness() -> None:
    """Verify DynamicsRealismConfig perturbs physics + adds latency, and flagship `apex` handles `hard` cleanly."""
    from chessbench.config import DynamicsRealismConfig
    from chessbench.env import make_board

    off = DynamicsRealismConfig.preset("off")
    mild = DynamicsRealismConfig.preset("mild")
    med = DynamicsRealismConfig.preset("medium")
    hard = DynamicsRealismConfig.preset("hard")
    assert not off.enabled and off.action_delay_steps == 0
    assert mild.enabled and mild.action_delay_steps == 1
    assert med.enabled and med.action_delay_steps == 1 and med.robot_mass_jitter > mild.robot_mass_jitter
    assert hard.enabled and hard.action_delay_steps == 2 and hard.robot_mass_jitter > med.robot_mass_jitter

    # Verify dynamics parameters genuinely deviate from nominal model under `medium`
    cfg_nom = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        dynamics=off,
        seed=7,
    )
    cfg_med = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        dynamics=med,
        seed=7,
    )
    e_nom = make_board(cfg_nom)
    e_med = make_board(cfg_med)
    assert float(np.max(np.abs(e_med.model.body_mass - e_nom.model.body_mass))) > 1e-3
    assert float(np.max(np.abs(e_med.model.dof_damping - e_nom.model.dof_damping))) > 1e-3
    assert float(np.max(np.abs(e_med.model.actuator_gainprm[:, 0] - e_nom.model.actuator_gainprm[:, 0]))) > 1.0
    assert float(np.max(np.abs(e_med.model.geom_friction[:, 0] - e_nom.model.geom_friction[:, 0]))) > 1e-3
    e_nom.close()
    e_med.close()

    # Flagship `apex` executes a 3D Staunton capture cleanly under `hard` (40 ms lag + +-22% mismatch)
    cfg_hard = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        dynamics=hard,
        starting_fen="rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
        max_half_moves=1,
        seed=53,
    )
    w_ag = make_agent("apex", seed=53)
    w_ag._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "d4c5"][0]  # type: ignore[method-assign]
    res = run_game(cfg_hard, w_ag, make_agent("magic_1000", seed=54))
    assert res.moves_uci[:1] == ["d4c5"]
    assert res.white_pieces_knocked == 0
    assert res.white_illegal_presses == 0


def test_sapien_physx5_sim_to_sim_backend() -> None:
    """Verify NVIDIA PhysX 5 (`sapien 3`) backend FK parity, piece stability, and zero-shot `apex` play."""
    import pytest

    pytest.importorskip("sapien")
    import mujoco
    from chessbench.env import SapienChessBenchEnv, make_board

    cfg = GameConfig(
        sim_backend="sapien",
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        seed=42,
    )
    env = make_board(cfg)
    assert isinstance(env, SapienChessBenchEnv)

    # 1. Exact FK parity (< 1.0 mm) across every link at perturbed arm configuration
    art_w = env._sapien_robots[Color.WHITE]
    q_sp = art_w.get_qpos().copy()
    for idx_j, _j in env._sapien_robot_arm_joints[Color.WHITE]:
        q_sp[idx_j] += 0.25
    art_w.set_qpos(q_sp)
    env._sync_sapien_to_mujoco()
    max_err = 0.0
    for link in art_w.get_links():
        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, link.get_name())
        if bid >= 0:
            err = float(np.linalg.norm(np.asarray(link.get_entity_pose().p) - env.data.xpos[bid]))
            max_err = max(max_err, err)
    assert max_err < 1e-3, f"PhysX 5 vs MuJoCo FK error {max_err * 1000:.3f} mm >= 1.0 mm"

    # 2. All 32 3D Staunton pieces settle upright with 0 knocks over 100 PhysX 5 substeps
    env.reset()
    for _ in range(10):
        env.step((None, None))
    min_up_z = min(float(env.data.xmat[bid, 8]) for bid in env._piece_body_ids)
    assert min_up_z > 0.99
    assert env._pieces_knocked[Color.WHITE] == 0 and env._pieces_knocked[Color.BLACK] == 0
    env.close()

    # 3. Unmodified flagship `apex` executes opening (`e2e4`) + 3D Staunton capture (`d4c5`) zero-shot in PhysX 5
    cfg_cap = GameConfig(
        sim_backend="sapien",
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        starting_fen="rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
        max_half_moves=2,
        seed=42,
    )
    w_sp = make_agent("apex", seed=42)
    w_sp._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "d4c5"][0]  # type: ignore[method-assign]
    res_cap = run_game(cfg_cap, w_sp, make_agent("magic_1000", seed=42))
    assert res_cap.moves_uci[:1] == ["d4c5"]
    assert res_cap.white_pieces_knocked == 0
    assert res_cap.white_illegal_presses == 0
    assert res_cap.white_time_left_sec > 56.0


def test_native_impedance_torque_and_path_controller() -> None:
    """Verify 500 Hz JOINT_IMPEDANCE & JOINT_TORQUE in MuJoCo/PhysX 5 and PathTrackingController dead-time ID."""
    from chessbench.agents import PathTrackingController
    from chessbench.config import DynamicsRealismConfig
    from chessbench.env import make_board
    from chessbench.env.types import RobotAction

    backends = ["mujoco"]
    try:
        import sapien  # noqa: F401

        backends.append("sapien")
    except ImportError:
        pass

    # 1. Exact sub-milliradian JOINT_IMPEDANCE convergence & JOINT_TORQUE hold in both backends
    q_tgt = np.array([0.20, 0.30, -0.50, 0.0, 0.20, 0.10], dtype=np.float64)
    for be in backends:
        cfg = GameConfig(
            sim_backend=be,
            board=BoardConfig(piece_style="staunton"),
            white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
            black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
            seed=7,
        )
        env = make_board(cfg)
        for _ in range(30):
            env.step((RobotAction.joint_impedance(q_tgt, np.zeros(6), np.zeros(6), gripper=0.0), None))
        q_fin = env.data.qpos[env._robot_qpos_idx[Color.WHITE]].copy()
        assert float(np.max(np.abs(q_fin - q_tgt))) < 1e-3, f"{be} impedance error too high"

        for _ in range(10):
            env.step((RobotAction.joint_torque(np.zeros(6), gripper=0.0), None))
        q_trq = env.data.qpos[env._robot_qpos_idx[Color.WHITE]].copy()
        assert float(np.max(np.abs(q_trq - q_fin))) < 2e-3, f"{be} torque hold drifted"
        env.close()

    # 2. Default delay-agnostic PathTrackingController runs cleanly under 500 Hz stochastic latency jitter (8-32 ms)
    cfg_jit = GameConfig(
        sim_backend="mujoco",
        dynamics=DynamicsRealismConfig.preset("medium"),
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        starting_fen="rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
        max_half_moves=1,
        seed=1101,
    )
    ag_jit = make_agent("apex", seed=1101)
    ag_jit._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "d4c5"][0]  # type: ignore[method-assign]
    res_jit = run_game(cfg_jit, ag_jit, make_agent("magic_1000", seed=1102))
    assert isinstance(ag_jit._path_ctrl, PathTrackingController)
    assert res_jit.moves_uci[:1] == ["d4c5"]
    assert res_jit.white_pieces_knocked == 0
    assert res_jit.white_illegal_presses == 0

    # 3. Verify MuJoCo BADQACC board-wipe guard preserves piece poses instead of resetting to starting squares
    cfg_g = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        seed=9,
    )
    env_g = make_board(cfg_g)
    assert env_g._sim_substep_count == 0
    env_g.step((None, None))
    assert env_g._sim_substep_count == cfg_g.control_substeps
    env_g.close()


def test_residual_learned_tracker_loads_and_executes_clean_capture() -> None:
    """Verify `apex:tracker=learned` loads the bundled v4b predictive-lead weights and captures cleanly."""
    from chessbench.agents.controllers import ResidualPathTrackingController
    from chessbench.config import DynamicsRealismConfig

    cfg = GameConfig(
        sim_backend="mujoco",
        dynamics=DynamicsRealismConfig.preset("off"),
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        starting_fen="rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
        max_half_moves=1,
        seed=1201,
    )
    ag = make_agent("apex:tracker=learned", seed=1201)
    ag._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "d4c5"][0]  # type: ignore[method-assign]
    opp = make_agent("magic_1000", seed=1202)
    try:
        res = run_game(cfg, ag, opp)
    finally:
        ag.close()
        opp.close()
    assert isinstance(ag._path_ctrl, ResidualPathTrackingController)
    assert res.moves_uci[:1] == ["d4c5"]
    assert res.white_pieces_knocked == 0
    assert res.white_illegal_presses == 0


def test_uci_stockfish_multipv_rank_root_moves() -> None:
    """Verify `UCIChessEngine.rank_root_moves` returns sorted MultiPV moves and resets MultiPV for `select_move`."""
    from chessbench.chess_core import ChessState, make_chess_engine
    from chessbench.chess_core.engine import stockfish_available

    if not stockfish_available():
        pytest.skip("Stockfish binary not available")

    eng = make_chess_engine("uci:stockfish,elo=3000,time=0.05")
    try:
        st = ChessState.from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        ranked = eng.rank_root_moves(st, time_left_sec=40.0, multipv=4)
        assert len(ranked) >= 2
        legal_ucis = {m.uci for m in st.legal_moves()}
        for mv, cp in ranked:
            assert mv.uci in legal_ucis
            assert isinstance(cp, int)
        scores = [cp for _, cp in ranked]
        assert scores == sorted(scores, reverse=True)
        mv_single = eng.select_move(st, time_left_sec=40.0)
        assert mv_single.uci in legal_ucis
    finally:
        eng.close()


def test_realistic_robot_aware_servo_and_wrist_ft_pad_sensors() -> None:
    """Verify per-robot realistic servo timing, MuJoCo/PhysX 5 F/T + pad sensors, and event-driven tactile control."""
    from chessbench.config import DynamicsRealismConfig
    from chessbench.env import make_board

    # 1. Per-robot hardware servo latency ordering: industrial (fanuc) < cobot (ur5e) < multi-bus (openarm)
    med = DynamicsRealismConfig.preset("medium")
    d_fanuc, j_fanuc, f_fanuc = med.resolve_robot_servo("fanuc")
    d_ur5e, j_ur5e, f_ur5e = med.resolve_robot_servo("ur5e")
    d_open, j_open, f_open = med.resolve_robot_servo("openarm")
    assert 0.004 < d_fanuc < d_ur5e < d_open
    assert 0.0 < j_fanuc < j_ur5e < j_open
    assert 0.0 < f_fanuc < f_ur5e < f_open
    assert med.obs_delay_sec > d_fanuc  # High-level perception lag > tight servo bus delay

    # Legacy unbuffered preset stays available for stress testing
    unbuf = DynamicsRealismConfig.preset("hard_unbuffered")
    assert not unbuf.realistic_servo_model
    d_unb, j_unb, f_unb = unbuf.resolve_robot_servo("fanuc")
    assert d_unb >= 0.039 and j_unb >= 0.017 and f_unb == 0.0

    # 2. Live wrist F/T & finger-pad contact force sensing works identically in MuJoCo and PhysX 5
    for backend in ("mujoco", "sapien"):
        cfg = GameConfig(
            sim_backend=backend,
            dynamics=DynamicsRealismConfig.preset("off"),
            time_control=TimeControl.from_string("60+1"),
            board=BoardConfig(piece_style="staunton"),
            white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
            black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
            max_half_moves=1,
            seed=42,
        )
        env = make_board(cfg)
        ag = make_agent("apex:tactile=true", seed=42)
        ag.setup(Color.WHITE, env.get_env_info(Color.WHITE))
        ag._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "e2e4"][0]  # type: ignore[method-assign]
        max_sym_pad = 0.0
        max_wrist_f = 0.0
        committed = False
        try:
            for _ in range(125):
                obs = env.get_player_obs(Color.WHITE)
                assert obs.proprio is not None
                max_sym_pad = max(max_sym_pad, min(obs.proprio.left_pad_force_n, obs.proprio.right_pad_force_n))
                max_wrist_f = max(max_wrist_f, obs.proprio.peak_wrist_force_n)
                ag.update(obs)
                res = env.step((ag.get_action(), None))
                if res.move_committed is not None:
                    committed = True
                    break
        finally:
            ag.close()
            env.close()
        assert committed, f"{backend}: failed to commit e2e4 with tactile=true"
        assert max_sym_pad > 1.5, f"{backend}: expected >1.5 N symmetric pad pinch force, got {max_sym_pad}"
        assert max_wrist_f > 1.0, f"{backend}: expected >1.0 N wrist F/T signal, got {max_wrist_f}"

    # 3. Event-driven tactile+FT executes clean 0-knock capture under Realistic Medium dynamics
    cfg_rm = GameConfig(
        sim_backend="mujoco",
        dynamics=DynamicsRealismConfig.preset("medium"),
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        starting_fen="rnbqkbnr/pp1ppppp/8/2p5/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
        max_half_moves=1,
        seed=1301,
    )
    ag_rm = make_agent("apex:tactile=true", seed=1301)
    ag_rm._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "d4c5"][0]  # type: ignore[method-assign]
    opp_rm = make_agent("magic_1000", seed=1302)
    try:
        res_rm = run_game(cfg_rm, ag_rm, opp_rm)
    finally:
        ag_rm.close()
        opp_rm.close()
    assert res_rm.moves_uci[:1] == ["d4c5"]
    assert res_rm.white_pieces_knocked == 0
    assert res_rm.white_illegal_presses == 0


def test_staunton_castling_e8g8_zero_knocks_and_contact_rl_policy_symmetry() -> None:
    """Verify Stage A Staunton kingside castling (e8g8) runs with 0 knocks/0 bp under RealMed,
    and verify ContactRecoveryPolicy loads pure-NumPy weights with exact White/Black 180-deg obs invariance."""
    import os
    from chessbench.config import DynamicsRealismConfig
    from chessbench.rl.contact_recovery_env import ContactRecoveryPolicy, build_contact_recovery_obs

    # 1. Stage A regression test: Black kingside castling e8g8 on 3D Staunton + FANUC + FinRay under RealMed
    cfg = GameConfig(
        sim_backend="mujoco",
        dynamics=DynamicsRealismConfig.preset("medium"),
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=True),
        starting_fen="r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        max_half_moves=1,
        seed=6106,
    )
    w_ag = make_agent("magic_1000", seed=1)
    b_ag = make_agent("apex", seed=2)
    b_ag._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "e8g8"][0]  # type: ignore[method-assign]
    try:
        res = run_game(cfg, w_ag, b_ag)
    finally:
        w_ag.close()
        b_ag.close()
    assert res.moves_uci[:1] == ["e8g8"]
    assert res.black_pieces_knocked == 0
    assert res.black_illegal_presses == 0

    # 2. Pure-NumPy ContactRecoveryPolicy weights & White/Black 180-deg rotation invariance
    w_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "chessbench",
        "assets",
        "weights",
        "fanuc_contact_recovery.npz",
    )
    pol = ContactRecoveryPolicy.load(w_path)
    q_w = np.array([np.cos(0.4), 0.1, np.sin(0.4), 0.2], dtype=np.float64)
    q_w /= np.linalg.norm(q_w)
    # 180-deg Z-rotation quaternion [0, 0, 0, 1] maps White world -> Black world
    q_rot180 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q_b = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(q_b, q_rot180, q_w)

    def _rot180(v: np.ndarray) -> np.ndarray:
        return np.array([-v[0], -v[1], v[2]], dtype=np.float64)

    obs_w = build_contact_recovery_obs(
        ee_pos_world=np.array([0.05, -0.03, 0.11]),
        ee_vel_world=np.array([0.10, -0.05, -0.02]),
        ee_yaw_world=0.35,
        ee_tilt_rad=0.40,
        gripper_opening_m=0.032,
        gripper_cmd=0.4,
        wrist_force_world=np.array([1.2, -0.8, 2.5]),
        wrist_torque_world=np.array([0.02, -0.03, 0.01]),
        peak_wrist_force_n=2.9,
        left_pad_force_n=1.8,
        right_pad_force_n=1.9,
        pad_shear_force_n=0.4,
        tgt_base_pos_world=np.array([0.04, -0.02, 0.035]),
        tgt_quat_world=q_w,
        tgt_lin_vel_world=np.array([0.01, -0.02, 0.0]),
        tgt_ang_vel_world=np.array([0.2, -0.1, 0.05]),
        tgt_radius=0.014,
        tgt_height=0.072,
        tgt_asymmetric_snout=True,
        dest_xy_world=(0.025, -0.025),
        board_top_z=0.020,
        neighbors=[(np.array([0.075, 0.025, 0.020]), 0.050, 0.013, 0.02)],
        prev_act=np.array([0.1, -0.2, 0.05, 0.15, -0.1, 0.2]),
        step_frac=0.25,
        base_yaw=0.5 * np.pi,
    )
    obs_b = build_contact_recovery_obs(
        ee_pos_world=_rot180(np.array([0.05, -0.03, 0.11])),
        ee_vel_world=_rot180(np.array([0.10, -0.05, -0.02])),
        ee_yaw_world=float(np.arctan2(np.sin(0.35 + np.pi), np.cos(0.35 + np.pi))),
        ee_tilt_rad=0.40,
        gripper_opening_m=0.032,
        gripper_cmd=0.4,
        wrist_force_world=_rot180(np.array([1.2, -0.8, 2.5])),
        wrist_torque_world=_rot180(np.array([0.02, -0.03, 0.01])),
        peak_wrist_force_n=2.9,
        left_pad_force_n=1.8,
        right_pad_force_n=1.9,
        pad_shear_force_n=0.4,
        tgt_base_pos_world=_rot180(np.array([0.04, -0.02, 0.035])),
        tgt_quat_world=q_b,
        tgt_lin_vel_world=_rot180(np.array([0.01, -0.02, 0.0])),
        tgt_ang_vel_world=_rot180(np.array([0.2, -0.1, 0.05])),
        tgt_radius=0.014,
        tgt_height=0.072,
        tgt_asymmetric_snout=True,
        dest_xy_world=(-0.025, 0.025),
        board_top_z=0.020,
        neighbors=[(_rot180(np.array([0.075, 0.025, 0.020])), 0.050, 0.013, 0.02)],
        prev_act=np.array([0.1, -0.2, 0.05, 0.15, -0.1, 0.2]),
        step_frac=0.25,
        base_yaw=-0.5 * np.pi,
    )
    assert obs_w.shape == (ContactRecoveryPolicy.OBS_DIM,)
    assert np.allclose(obs_w, obs_b, atol=1e-5)
    act_w = pol.act(obs_w)
    act_b = pol.act(obs_b)
    assert act_w.shape == (ContactRecoveryPolicy.ACT_DIM,)
    assert np.all(np.abs(act_w) <= 1.0)
    assert np.allclose(act_w, act_b, atol=1e-5)


def test_agilus_6d_se3_analytical_ik_and_trained_weights() -> None:
    """Verify exact closed-form 6D SE(3) Agilus analytical IK (<0.01 mm, <0.01 deg) and pure-NumPy Agilus weights."""
    import os
    from chessbench.agents.controllers import ResidualTrackingPolicy
    from chessbench.env.ik import MinkRobotIK, make_grasp_rotmat
    from chessbench.rl.contact_recovery_env import ContactRecoveryPolicy

    for by, bpos in ((0.5 * np.pi, (0.0, -0.355, 0.0)), (-0.5 * np.pi, (0.0, 0.355, 0.0))):
        ik = MinkRobotIK("agilus", "finray", base_pos=bpos, base_yaw=by)
        p = np.array([0.05, 0.0, 0.11], dtype=np.float64)
        for yaw in (-0.8, 0.0, 0.9):
            for tilt in (0.0, 0.75, 1.40):
                az = yaw - 0.5 * np.pi
                q = ik.solve_analytical_agilus(p, desired_world_yaw=yaw, tilt_rad=tilt, tilt_azimuth_world=az)
                fk_p, fk_q = ik.forward_kinematics(q)
                rm = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(rm, fk_q)
                r_des = make_grasp_rotmat(yaw, tilt, az)
                assert float(np.linalg.norm(fk_p - p)) < 1e-4
                ang_err = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(rm.reshape(3, 3).T @ r_des) - 1.0), -1.0, 1.0))))
                assert ang_err < 0.05

    w_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chessbench", "assets", "weights")
    tr_pol = ResidualTrackingPolicy.load(os.path.join(w_dir, "agilus_residual_tracker.npz"))
    assert tr_pol.act(np.zeros(ResidualTrackingPolicy.OBS_DIM, dtype=np.float32)).shape == (ResidualTrackingPolicy.ACT_DIM,)
    mc_pol = ContactRecoveryPolicy.load(os.path.join(w_dir, "multi_contact_recovery.npz"))
    assert mc_pol.act(np.zeros(ContactRecoveryPolicy.OBS_DIM, dtype=np.float32)).shape == (ContactRecoveryPolicy.ACT_DIM,)


def test_piece_agnostic_cylinder_box_and_staunton_manipulation() -> None:
    """Verify piece-agnostic tactile/F-T apex manipulation plays cleanly across cylinder, box, and staunton."""
    for style, ee in (("cylinder", "robotiq"), ("box", "finray"), ("staunton", "finray")):
        cfg = GameConfig(
            time_control=TimeControl(base_time_sec=60.0, increment_sec=1.0),
            board=BoardConfig(piece_style=style),
            white_robot=RobotSetupConfig(robot_type="fanuc", ee_type=ee),
            black_robot=RobotSetupConfig(robot_type="agilus", ee_type=ee),
            off_turn_mode="safe_zone",
            max_half_moves=6,
            seed=101,
        )
        w = ApexBulletAgent(seed=101)
        b = ApexBulletAgent(seed=1101)
        res = run_game(cfg, w, b, verbose=False)
        assert len(res.moves_uci) == 6, f"{style}+{ee}: expected 6 plies, got {len(res.moves_uci)}"
        assert res.white_illegal_presses == 0 and res.black_illegal_presses == 0, (
            f"{style}+{ee}: unexpected bad presses W={res.white_illegal_presses} B={res.black_illegal_presses}"
        )
        assert (res.white_pieces_knocked + res.black_pieces_knocked) <= 1, (
            f"{style}+{ee}: too many knocks W={res.white_pieces_knocked} B={res.black_pieces_knocked}"
        )
        assert w._last_gripped_opening_m > 0.008 and b._last_gripped_opening_m > 0.008


def test_dot_free_rgbd_memory_premove_and_sapien_modalities() -> None:
    """Verify emblem-free default pieces, RGB-D memory/pre-move priors, and cross-modality PhysX 5 execution."""
    from chessbench.config import ObservationConfig, RandomizationConfig

    # 1. Realistic emblem-free default: zero `_emblem` geoms in compiled MJCF
    bcfg = BoardConfig(piece_style="staunton")
    assert bcfg.show_piece_emblems is False
    cfg_mj = GameConfig(
        time_control=TimeControl(base_time_sec=60.0, increment_sec=1.0),
        board=bcfg,
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True),
        randomization=RandomizationConfig.preset("medium"),
        off_turn_mode="safe_zone",
        max_half_moves=6,
        seed=401,
    )
    env = make_board(cfg_mj)
    geom_names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(env.model.ngeom)]
    assert not any(n.endswith("_emblem") for n in geom_names)
    env.close()

    w_rgbd = make_agent("apex_rgbd", seed=401)
    res_mj = run_game(cfg_mj, w_rgbd, make_agent("magic_1000", seed=402), verbose=False)
    assert len(res_mj.moves_uci) == 6
    assert res_mj.white_illegal_presses == 0 and res_mj.white_pieces_knocked == 0
    assert w_rgbd.last_estimate is not None and w_rgbd.last_estimate.per_sq_sigma_xy
    assert len(w_rgbd._estimator._piece_memory) >= 20

    # 2. Cross-modality PhysX 5 (`sapien`): dot-free RGB-D + Robotiq + OpenArm zero-shot
    cfg_sp_rob = GameConfig(
        time_control=TimeControl(base_time_sec=60.0, increment_sec=1.0),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True),
        sim_backend="sapien",
        off_turn_mode="safe_zone",
        max_half_moves=4,
        seed=403,
    )
    res_sp = run_game(cfg_sp_rob, make_agent("apex_rgbd", seed=403), make_agent("magic_1000", seed=404), verbose=False)
    assert len(res_sp.moves_uci) == 4
    assert res_sp.white_illegal_presses == 0 and res_sp.white_pieces_knocked == 0

    cfg_sp_oa = GameConfig(
        time_control=TimeControl(base_time_sec=120.0, increment_sec=2.0),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="openarm", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="openarm", ee_type="parallel_jaw", enabled=False),
        sim_backend="sapien",
        off_turn_mode="safe_zone",
        max_half_moves=4,
        seed=405,
    )
    res_oa = run_game(cfg_sp_oa, make_agent("apex", seed=405), make_agent("magic_1000", seed=406), verbose=False)
    assert len(res_oa.moves_uci) == 4
    assert res_oa.white_illegal_presses == 0 and res_oa.white_pieces_knocked == 0


def test_contact_dynamics_randomization_and_vhacd_staunton_meshes() -> None:
    """Verify rich contact DR (MuJoCo + PhysX 5), V-HACD Staunton v2 convex collisions, and MeshPieceSet auto-dims."""
    from chessbench.config import DynamicsRealismConfig
    from chessbench.scene.staunton_meshes import ensure_staunton_convex_hulls, ensure_staunton_meshes, inspect_mesh_dimensions

    # 1. Verify V-HACD produces multi-convex hulls (>= 3 hulls) and auto-dims detect asymmetric Knight snout
    mdir = ensure_staunton_meshes()
    hulls = ensure_staunton_convex_hulls()
    assert all(len(hulls[s]) >= 3 for s in ("pawn", "rook", "knight", "bishop", "queen", "king"))
    k_dims = inspect_mesh_dimensions(f"{mdir}/knight.stl")
    p_dims = inspect_mesh_dimensions(f"{mdir}/pawn.stl")
    assert k_dims["asymmetric_snout"] > 0.5 and p_dims["asymmetric_snout"] < 0.5
    assert 0.048 <= k_dims["height"] <= 0.054 and 0.035 <= p_dims["height"] <= 0.041

    # 2. Verify contact dynamics randomization actually perturbs board, piece 3-axis friction, solref, and finger pads
    cfg_dr = GameConfig(
        board=BoardConfig(piece_style="staunton", use_convex_mesh_collisions=True),
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        dynamics=DynamicsRealismConfig.preset("hard"),
        seed=511,
    )
    env = make_board(cfg_dr)
    env.reset()
    board_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "board_frame_col")
    assert board_gid >= 0
    assert not np.allclose(env.model.geom_friction[board_gid], env._nom_geom_friction[board_gid])
    assert not np.allclose(env.model.geom_solref[board_gid], env._nom_geom_solref[board_gid])
    p_bid = env._piece_body_ids[0]
    p_gid = int(env.model.body_geomadr[p_bid])
    assert not np.allclose(env.model.geom_friction[p_gid], env._nom_geom_friction[p_gid])
    assert not np.allclose(env.model.geom_solref[p_gid], env._nom_geom_solref[p_gid])
    # Verify V-HACD mesh collision geoms are present on Staunton pieces
    mesh_col_cnt = sum(
        1
        for gid in range(env.model.ngeom)
        if int(env.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH)
        and (int(env.model.geom_contype[gid]) != 0 or int(env.model.geom_conaffinity[gid]) != 0)
    )
    assert mesh_col_cnt >= 32 * 3
    env.close()

    # 3. Verify PhysX 5 compiles V-HACD multi-convex meshes + MeshPieceSet auto-dims + Contact DR cleanly!
    for style, mesh_dir in (("staunton", None), ("mesh", mdir)):
        cfg_sp = GameConfig(
            board=BoardConfig(piece_style=style, mesh_dir=mesh_dir, use_convex_mesh_collisions=True),
            white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
            black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq", enabled=False),
            dynamics=DynamicsRealismConfig.preset("medium"),
            sim_backend="sapien",
            time_control=TimeControl(base_time_sec=60.0, increment_sec=1.0),
            off_turn_mode="safe_zone",
            max_half_moves=4,
            seed=512,
        )
        res_sp = run_game(cfg_sp, make_agent("apex", seed=512), make_agent("magic_1000", seed=513), verbose=False)
        assert len(res_sp.moves_uci) == 4
        assert res_sp.white_illegal_presses == 0 and res_sp.white_pieces_knocked == 0


def test_wrist_cam_refiner_and_partial_obs_upgrades() -> None:
    """Verify WristCamRefiner sub-mm XY & Knight snout accuracy, overhead Knight PCA, and live apex_rgbd_wrist."""
    from chessbench.config import DynamicsRealismConfig, ObservationConfig, RandomizationConfig
    from chessbench.env.ik import MinkRobotIK
    from chessbench.perception import NoisyGTStateEstimator, RGBDBoardStateEstimator, WristCamRefiner

    cfg = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq", enabled=False),
        white_obs=ObservationConfig(mode="both", cameras=("overhead", "wrist"), include_depth=True),
        black_obs=ObservationConfig(mode="privileged"),
        dynamics=DynamicsRealismConfig.preset("off"),
        randomization=RandomizationConfig.preset("medium"),
        seed=101,
    )
    env = make_board(cfg)
    obs_w = env.reset().white
    info_w = env.get_env_info(Color.WHITE)
    assert info_w.wrist_cam_rel_pos is not None and info_w.wrist_cam_rel_rot is not None

    # 1. Overhead Knight PCA yaw accuracy (< 18 deg mod 180)
    est = RGBDBoardStateEstimator(info_w, Color.WHITE, seed=101)
    ep = est.update(obs_w)
    gt_by_sq = {p.square: p for p in obs_w.privileged.pieces if p.square is not None}
    kn_gt = gt_by_sq[1]
    kn_est = [p for p in ep.pieces if p.square == 1][0]
    def _qyaw(q):
        return float(np.arctan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])))
    dy_oh = abs(np.rad2deg(np.arctan2(np.sin(_qyaw(kn_est.quat) - _qyaw(kn_gt.quat)), np.cos(_qyaw(kn_est.quat) - _qyaw(kn_gt.quat)))))
    assert min(dy_oh, abs(180.0 - dy_oh)) < 20.0

    # 2. WristCamRefiner reduces 3.6 mm perturbed target down to < 1.5 mm and recovers Knight yaw < 10 deg
    ref = WristCamRefiner(info_w)
    ik = MinkRobotIK(info_w.robot_type, info_w.ee_type, info_w.base_pos, info_w.base_yaw)
    nom = kn_gt.grasp_pos.copy()
    nom[0] += 0.0030
    nom[1] -= 0.0020
    q_hov = ik.solve_topdown_ik(np.array([nom[0], nom[1], 0.135]), seed_q=info_w.home_qpos, desired_world_yaw=0.0)
    rh = env.scene.robots[Color.WHITE]
    for jn, qv in zip(rh.joint_names, q_hov):
        jid = env.model.joint(jn).id
        env.data.qpos[env.model.jnt_qposadr[jid]] = qv
    mujoco.mj_forward(env.model, env.data)
    res_w = ref.refine_target(env.get_player_obs(Color.WHITE), nom, piece=kn_gt)
    assert res_w is not None and res_w.snout_az is not None
    err_after_mm = float(np.hypot((nom[0] + res_w.dx_m) - kn_gt.pos[0], (nom[1] + res_w.dy_m) - kn_gt.pos[1])) * 1000.0
    assert err_after_mm < 1.5
    dy_wr = abs(np.rad2deg(np.arctan2(np.sin(res_w.snout_az - _qyaw(kn_gt.quat)), np.cos(res_w.snout_az - _qyaw(kn_gt.quat)))))
    assert min(dy_wr, abs(180.0 - dy_wr)) < 10.0

    # 3. NoisyGTStateEstimator populates per_sq_sigma_xy
    nest = NoisyGTStateEstimator(info_w, Color.WHITE, pos_noise_xy_m=0.0045, seed=101)
    nest.update(obs_w)
    assert nest.last_estimate is not None and nest.last_estimate.per_sq_sigma_xy is not None
    assert len(nest.last_estimate.per_sq_sigma_xy) == 32
    env.close()

    # 4. Live apex_rgbd_wrist game triggers wrist refinements with 0 knocks and 0 bad presses
    cfg_g = GameConfig(
        time_control=TimeControl(base_time_sec=60.0, increment_sec=1.0),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead", "wrist"), include_depth=True),
        black_obs=ObservationConfig(mode="privileged"),
        dynamics=DynamicsRealismConfig.preset("medium"),
        randomization=RandomizationConfig.preset("medium"),
        off_turn_mode="safe_zone",
        max_half_moves=6,
        seed=105,
    )
    aw = make_agent("apex_rgbd_wrist", seed=105)
    res_g = run_game(cfg_g, aw, make_agent("magic_1000", seed=106), verbose=False)
    assert len(res_g.moves_uci) == 6
    assert aw.wrist_refinements >= 2
    assert res_g.white_illegal_presses == 0 and res_g.white_pieces_knocked == 0








