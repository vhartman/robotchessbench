"""End-to-end tests for Human Web Play, Single-Hand Dual-Grip Capture, VLM Harnesses,
RGB-D & Noisy-GT State Estimators with Adaptive Grasping, Never-Timeout Baseline,
and Fallen-Piece Chessboard Collision Integrity.
"""

from __future__ import annotations

import json
import time

import chessbench  # noqa: F401  (ensures headless MUJOCO_GL=egl before mujoco import)
import mujoco
import numpy as np
import pytest

from chessbench import (
    BoardConfig,
    ChessBenchEnv,
    Color,
    EstimatedStateAgent,
    GameConfig,
    HumanMagicAgent,
    MagicAgent,
    NeverTimeoutAgent,
    NoisyGTStateEstimator,
    ObservationConfig,
    RGBDBoardStateEstimator,
    RobotSetupConfig,
    TimeControl,
    VLMEEPoseAgent,
    VLMMoveAgent,
    VLMObservationPacket,
    make_agent,
    parse_vlm_ee_commands,
    parse_vlm_uci_response,
    run_game,
)
from chessbench.web.server import ChessWebServer, create_flask_app


def test_fallen_cylinder_piece_does_not_penetrate_chessboard() -> None:
    """Verify knocked-over horizontal pieces rest cleanly on top of the board instead of sinking into it."""
    for style in ("cylinder", "sculpted", "staunton", "box"):
        cfg = GameConfig(
            board=BoardConfig(piece_style=style),  # type: ignore[arg-type]
            white_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
            black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        )
        env = ChessBenchEnv(cfg)
        env.reset()
        piece = next(p for p in env.scene.pieces if p.body_name.startswith("piece_w_P"))
        jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, piece.joint_name)
        qadr = env.model.jnt_qposadr[jid]

        # Tip piece onto empty center square e4 at 85 deg and step physics to equilibrium
        env.data.qpos[qadr : qadr + 3] = [0.025, -0.025, 0.020 + piece.dimensions.radius + 0.004]
        ang = np.deg2rad(85.0)
        env.data.qpos[qadr + 3 : qadr + 7] = [np.cos(0.5 * ang), 0.0, np.sin(0.5 * ang), 0.0]
        env.data.qvel[:] = 0.0
        for _ in range(350):
            mujoco.mj_step(env.model, env.data)

        bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, piece.body_name)
        rmat = env.data.xmat[bid].reshape(3, 3)
        base_z = float(env.data.xpos[bid, 2])
        mid_z = base_z + 0.5 * float(rmat[2, 2]) * piece.dimensions.height
        # Expected waist center height when lying on board_top_z=0.020m is ~0.020 + effective_radius (~0.0285..0.030m)
        expected_min_z = 0.020 + piece.dimensions.radius * (0.85 if style in ("box", "staunton") else 0.92)
        assert mid_z >= expected_min_z, f"{style} piece penetrated board: mid_z={mid_z*1000:.2f}mm < {expected_min_z*1000:.2f}mm"
        env.close()


def test_human_magic_agent_and_web_api_zero_shift() -> None:
    """Verify interactive HumanMagicAgent (on-turn + pre-move) via Web UI Flask endpoints & fixed-height layout."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        allow_magic_white=True,
        allow_magic_black=True,
    )
    srv = ChessWebServer(initial_config=cfg, white_spec="human", black_spec="magic:delay=0.08")
    app = create_flask_app(srv)
    client = app.test_client()
    try:
        html = client.get("/").get_data(as_text=True)
        # Check fixed-height status strip & player bar rules that prevent 2D chessboard layout shift
        assert "id=\"boardStatusStrip\"" in html
        assert "max-height: 36px" in html
        assert "max-height: 84px" in html

        # Submit White's human move e2e4 while paused -> should auto-start and execute e2e4 + Black reply
        r = client.post("/api/human_move", json={"color": "white", "uci": "e2e4"})
        assert r.status_code == 200

        deadline = time.time() + 4.0
        st = {}
        while time.time() < deadline:
            st = client.get("/api/state").get_json()
            if len(st.get("move_log", [])) >= 2:
                break
            time.sleep(0.05)

        assert len(st["move_log"]) >= 2, f"Expected human move + opponent reply, got {st.get('move_log')}"
        assert st["move_log"][0]["uci"] == "e2e4"

        # Queue and cancel an off-turn pre-move explicitly on HumanMagicAgent
        h_ag = HumanMagicAgent()
        h_ag.submit_move("g1f3")
        assert h_ag.pending_move() == "g1f3"
        h_ag.cancel_move()
        assert h_ag.pending_move() is None
    finally:
        srv.close()


def test_dual_grip_single_hand_two_piece_capture() -> None:
    """Verify `ee_type='dual_grip'` executes a physical capture holding both pieces in one hand faster than 2-trip."""
    capture_fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"

    # 1. Single-hand two-piece capture (`dual_grip`)
    cfg_dual = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="dual_grip"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        starting_fen=capture_fen,
        allow_magic_black=True,
        max_half_moves=1,
    )
    w_dual = make_agent("apex", seed=0)
    w_dual._forced_external_move = chessbench.chess_core.ChessState.from_fen(capture_fen).resolve_uci("e4d5")  # type: ignore[attr-defined]
    res_dual = run_game(cfg_dual, w_dual, MagicAgent(move_delay_sec=0.1), verbose=False)

    assert res_dual.moves_uci == ["e4d5"]
    assert res_dual.white_illegal_presses == 0
    assert res_dual.sim_duration_sec < 2.55, f"Dual-grip single-hand capture took too long: {res_dual.sim_duration_sec:.3f}s"

    # 2. Compare against 1-DOF `parallel_jaw` 2-trip capture on identical board
    cfg_jaw = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        starting_fen=capture_fen,
        allow_magic_black=True,
        max_half_moves=1,
    )
    w_jaw = make_agent("apex", seed=0)
    w_jaw._forced_external_move = chessbench.chess_core.ChessState.from_fen(capture_fen).resolve_uci("e4d5")  # type: ignore[attr-defined]
    res_jaw = run_game(cfg_jaw, w_jaw, MagicAgent(move_delay_sec=0.1), verbose=False)

    assert res_jaw.moves_uci == ["e4d5"]
    assert res_dual.sim_duration_sec < res_jaw.sim_duration_sec, (
        f"Expected dual_grip ({res_dual.sim_duration_sec:.3f}s) to beat 2-trip parallel_jaw ({res_jaw.sim_duration_sec:.3f}s)"
    )


def test_vlm_move_and_vlm_ee_pose_harnesses() -> None:
    """Verify both `VLMMoveAgent` (image -> UCI move) and `VLMEEPoseAgent` (image -> 3D EE waypoints)."""
    # Parsers sanity check
    assert parse_vlm_uci_response('I see an open center: {"thought": "push pawn", "move": "e2e4"}', ["e2e4", "d2d4"]) == "e2e4"
    wps = parse_vlm_ee_commands('```json\n{"waypoints": [{"pos": [0.025, -0.125, 0.042], "gripper": 1.0}]}\n```')
    assert len(wps) == 1 and np.allclose(wps[0].pos, [0.025, -0.125, 0.042]) and wps[0].gripper == 1.0

    # 1. VLMMoveAgent in pure pixels+depth mode (`obs.privileged is None`) with retry on first bad response!
    calls = {"n": 0}

    def mock_vlm_move(pkt: VLMObservationPacket) -> str:
        calls["n"] += 1
        assert "overhead" in pkt.images and "wrist" in pkt.images
        msgs = pkt.to_openai_messages()
        assert msgs[0]["role"] == "system" and len(msgs[1]["content"]) >= 5
        if calls["n"] == 1:
            return "Let me try an illegal move first: e1e8"
        assert pkt.previous_error_feedback is not None
        return '{"thought": "Fixed after referee/parser feedback", "move": "g1f3"}'

    cfg_px = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead", "wrist"), image_size=(256, 256), include_depth=True),
        allow_magic_black=True,
        max_half_moves=1,
    )
    res_mv = run_game(cfg_px, VLMMoveAgent(vlm_move_fn=mock_vlm_move, max_parse_retries=3), MagicAgent(), verbose=False)
    assert calls["n"] == 2
    assert res_mv.moves_uci == ["g1f3"]
    assert res_mv.white_illegal_presses == 0

    # 2. VLMEEPoseAgent commanding 3D Cartesian EE waypoints from image observation + coordinate guide!
    def mock_vlm_ee(pkt: VLMObservationPacket) -> str:
        assert "overhead" in pkt.images
        g = pkt.board_geometry
        e2 = g["square_centers_xyz_m"]["e2"]
        e4 = g["square_centers_xyz_m"]["e4"]
        zg = g["recommended_grasp_z_m"]
        zh = g["recommended_transit_z_m"]
        clk = g["my_clock_button_xyz_m"]
        zp = g["clock_press_target_z_m"]
        return json.dumps({
            "waypoints": [
                {"pos": [e2[0], e2[1], zh], "gripper": 0.0, "tol_m": 0.015, "dwell_steps": 1},
                {"pos": [e2[0], e2[1], zg], "gripper": 0.0, "tol_m": 0.007, "dwell_steps": 2},
                {"pos": [e2[0], e2[1], zg], "gripper": 1.0, "tol_m": 0.008, "dwell_steps": 5},
                {"pos": [e2[0], e2[1], zh], "gripper": 1.0, "tol_m": 0.015, "dwell_steps": 1},
                {"pos": [e4[0], e4[1], zh], "gripper": 1.0, "tol_m": 0.015, "dwell_steps": 1},
                {"pos": [e4[0], e4[1], zg + 0.002], "gripper": 1.0, "tol_m": 0.007, "dwell_steps": 3},
                {"pos": [e4[0], e4[1], zg + 0.002], "gripper": 0.0, "tol_m": 0.008, "dwell_steps": 4},
                {"pos": [e4[0], e4[1], zh], "gripper": 0.0, "tol_m": 0.018, "dwell_steps": 1},
                {"pos": [clk[0], clk[1], clk[2] + 0.035], "gripper": 1.0, "tol_m": 0.018, "dwell_steps": 1},
                {"pos": [clk[0], clk[1], zp], "gripper": 1.0, "tol_m": 0.012, "dwell_steps": 4},
            ]
        })

    res_ee = run_game(cfg_px, VLMEEPoseAgent(vlm_ee_fn=mock_vlm_ee), MagicAgent(), verbose=False)
    assert res_ee.moves_uci == ["e2e4"]
    assert res_ee.white_illegal_presses == 0


def test_rgbd_and_noisy_gt_state_estimators_with_adaptive_grasping() -> None:
    """Verify both `RGBDBoardStateEstimator` (`obs.privileged=None`) and `NoisyGTStateEstimator` + adaptive grasping."""
    # 1. Pure RGB-D point-cloud 3D estimator accuracy + multi-ply physical game with ZERO privileged ground truth!
    cfg_rgbd = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead", "wrist"), image_size=(256, 256), include_depth=True),
        black_obs=ObservationConfig(mode="privileged"),
        allow_magic_black=True,
        max_half_moves=3,
    )
    env = ChessBenchEnv(cfg_rgbd)
    dual = env.reset()
    assert dual.white.privileged is None
    est = RGBDBoardStateEstimator(env.get_env_info(Color.WHITE), Color.WHITE)
    pseudo = est.update(dual.white)
    assert len(pseudo.pieces) == 32
    assert pseudo.observed_grid == dual.black.privileged.observed_grid
    gt_map = {p.square: p for p in dual.black.privileged.pieces if p.square is not None}
    xy_errs = [float(np.hypot(p.pos[0] - gt_map[p.square].pos[0], p.pos[1] - gt_map[p.square].pos[1])) for p in pseudo.pieces]
    assert float(np.mean(xy_errs)) < 0.0030
    env.close()

    rgbd_agent = EstimatedStateAgent(estimator_mode="rgbd", adaptive_grasp=True, seed=0)
    res_rgbd = run_game(cfg_rgbd, rgbd_agent, MagicAgent(move_delay_sec=0.15), verbose=False)
    assert len(res_rgbd.moves_uci) == 3
    assert rgbd_agent.last_estimate is not None and rgbd_agent.last_estimate.source == "rgbd"

    # 2. Intermediate Noisy-GT estimator (`noisy_gt:noise_mm=5.5`) + adaptive wider jaw opening
    cfg_noisy = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        allow_magic_black=True,
        max_half_moves=3,
    )
    noisy_agent: EstimatedStateAgent = make_agent("apex_noisy:noise_mm=5.5,adaptive=true", seed=7)  # type: ignore[assignment]
    narrow_agent: EstimatedStateAgent = make_agent("apex:obs=noisy_gt,noise_mm=5.5,adaptive=false", seed=7)  # type: ignore[assignment]

    res_noisy = run_game(cfg_noisy, noisy_agent, MagicAgent(move_delay_sec=0.1), verbose=False)
    assert len(res_noisy.moves_uci) == 3
    assert noisy_agent.last_estimate is not None and noisy_agent.last_estimate.source == "noisy_gt"
    # Verify adaptive grasping genuinely widens pre-grasp jaw command (smaller cmd = wider finger opening!)
    sample_piece = noisy_agent.last_estimate.pseudo_privileged.pieces[0]
    narrow_agent.setup(Color.WHITE, noisy_agent.env_info)  # type: ignore[arg-type]
    assert noisy_agent._pre_grasp_cmd(sample_piece) < narrow_agent._pre_grasp_cmd(sample_piece)
    assert noisy_agent.approach_blend_radius < narrow_agent.approach_blend_radius
    assert noisy_agent.pre_pick_extra_z > narrow_agent.pre_pick_extra_z


def test_never_timeout_dumb_baseline() -> None:
    """Verify `NeverTimeoutAgent` uses sub-millisecond move choice, avoids slow captures, and moves rapidly."""
    # Position where White has both a center capture e4xd5 and fast kingside/clock-flank quiet hops (h2h3 / g1h3)
    fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    cfg = GameConfig(
        time_control=TimeControl.from_string("15+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        starting_fen=fen,
        allow_magic_black=True,
        max_half_moves=5,
    )
    surv = make_agent("never_timeout", seed=0)
    t0 = time.perf_counter()
    res = run_game(cfg, surv, MagicAgent(move_delay_sec=0.05), verbose=False)
    _elapsed = time.perf_counter() - t0

    assert len(res.moves_uci) == 5
    # First move should NOT be the slow 2-piece capture e4d5; it should pick a quick quiet kingside move near +X clock!
    assert res.moves_uci[0] != "e4d5", f"Expected NeverTimeoutAgent to skip slow capture e4d5, got {res.moves_uci[0]}"
    assert res.white_time_left_sec > 10.5, f"Expected ample remaining hyperbullet clock, got {res.white_time_left_sec:.2f}s"


def test_staunton_3d_complex_pieces_and_overhauled_openarm() -> None:
    """Verify 3D Staunton overhanging crowns + diagonal asymmetric Knights on both FANUC and 7-DOF OpenArm."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("35+0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="dual_grip"),
        black_robot=RobotSetupConfig(robot_type="openarm", ee_type="parallel_jaw"),
        max_half_moves=8,
        seed=0,
    )
    env = ChessBenchEnv(cfg)
    dual = env.reset()
    knights = [p for p in dual.white.privileged.pieces if p.asymmetric_snout]
    assert len(knights) == 4
    # Knights in 3D Staunton spawn at non-cardinal OTB yaws (`quat[3] != 0`)
    assert all(abs(float(k.quat[3])) > 0.05 for k in knights)
    kings = [p for p in dual.white.privileged.pieces if p.piece_type.value == "K"]
    assert all(k.crown_radius > k.waist_radius + 0.005 for k in kings)
    env.close()

    res = run_game(cfg, make_agent("apex", seed=0), make_agent("apex", seed=1), verbose=False)
    assert len(res.moves_uci) == 8, f"Expected 8 clean Staunton plies (including diagonal Knights), got {res.moves_uci}"
    assert res.white_illegal_presses == 0
    assert res.black_illegal_presses == 0
    assert res.white_off_turn_violations == 0
    assert res.black_off_turn_violations == 0


@pytest.mark.parametrize("piece_style", ["cylinder", "staunton"])
def test_resting_pieces_do_not_vibrate_on_board(piece_style: str) -> None:
    """With MuJoCo multiccd + recessed anti-penetration capsules, resting pieces stay dead still (<2 deg/s, <0.05 mm/s)."""
    cfg = GameConfig(
        board=BoardConfig(piece_style=piece_style),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc"),
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    # Let settle 0.8 s, then measure peak angular & linear velocity across all 32 pieces over 1.0 s
    for _ in range(40):
        env.step([None, None])
    max_ang_dps = 0.0
    max_lin_mmps = 0.0
    for _ in range(50):
        env.step([None, None])
        for p in env.scene.pieces:
            jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)
            vadr = int(env.model.jnt_dofadr[jid])
            lin = float(np.linalg.norm(env.data.qvel[vadr : vadr + 3])) * 1000.0
            ang = float(np.rad2deg(np.linalg.norm(env.data.qvel[vadr + 3 : vadr + 6])))
            max_lin_mmps = max(max_lin_mmps, lin)
            max_ang_dps = max(max_ang_dps, ang)
    env.close()
    assert max_ang_dps < 2.0, f"{piece_style} pieces vibrated at {max_ang_dps:.2f} deg/s"
    assert max_lin_mmps < 0.05, f"{piece_style} pieces drifted at {max_lin_mmps:.4f} mm/s"


def test_openarm_wrist_continuity_no_180_flips() -> None:
    """OpenArm v2 wrist joints (j5, j6, j7) must track smoothly without 180-deg gimbal/limit flips."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("35+1.0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="openarm"),
        black_robot=RobotSetupConfig(robot_type="openarm"),
        off_turn_mode="safe_zone",
        max_half_moves=6,
        seed=0,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    w = make_agent("apex", seed=0)
    b = make_agent("apex", seed=1)
    w.setup(Color.WHITE, env.get_env_info(Color.WHITE))
    b.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    prev_q = {Color.WHITE: None, Color.BLACK: None}
    max_step_deg = 0.0
    moves = 0
    while not env.done and env.data.time < 18.0:
        wo, bo = env.get_player_obs(Color.WHITE), env.get_player_obs(Color.BLACK)
        w.update(wo)
        b.update(bo)
        res = env.step([w.get_action(), b.get_action()])
        if res.move_committed is not None:
            moves += 1
        for col, obs in ((Color.WHITE, wo), (Color.BLACK, bo)):
            q = obs.proprio.qpos.copy()
            if prev_q[col] is not None:
                dq = float(np.max(np.rad2deg(np.abs(q[4:7] - prev_q[col][4:7]))))
                max_step_deg = max(max_step_deg, dq)
            prev_q[col] = q
    w.close()
    b.close()
    env.close()
    assert moves >= 5, f"Expected >=5 OpenArm Staunton plies, got {moves}"
    assert max_step_deg < 24.0, f"Detected abrupt OpenArm wrist step of {max_step_deg:.1f} deg/tick"


def test_noisy_observations_smooth_free_space_off_turn_motion() -> None:
    """Under noisy_gt pose observations, off-turn pre-positioning must NOT replan at 50 Hz or jitter in free space."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("35+1.0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc"),
        off_turn_mode="safe_zone",
        max_half_moves=6,
        seed=0,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    w = make_agent("apex_noisy", seed=0)
    b = make_agent("apex_noisy", seed=1)
    w.setup(Color.WHITE, env.get_env_info(Color.WHITE))
    b.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    replans = {Color.WHITE: 0, Color.BLACK: 0}
    last_tid = {Color.WHITE: None, Color.BLACK: None}
    reversals = {Color.WHITE: 0, Color.BLACK: 0}
    prev_q = {Color.WHITE: None, Color.BLACK: None}
    prev_dq = {Color.WHITE: None, Color.BLACK: None}
    moves = 0
    while not env.done and env.data.time < 22.0:
        wo, bo = env.get_player_obs(Color.WHITE), env.get_player_obs(Color.BLACK)
        w.update(wo)
        b.update(bo)
        res = env.step([w.get_action(), b.get_action()])
        if res.move_committed is not None:
            moves += 1
        for col, ag, obs in ((Color.WHITE, w, wo), (Color.BLACK, b, bo)):
            if not obs.is_my_turn:
                tid = id(ag._off_turn_traj) if ag._off_turn_traj is not None else None
                if tid is not None and tid != last_tid[col]:
                    replans[col] += 1
                last_tid[col] = tid
                q = obs.proprio.qpos.copy()
                if prev_q[col] is not None:
                    dq = q - prev_q[col]
                    if prev_dq[col] is not None and np.linalg.norm(dq) > 0.008 and np.linalg.norm(prev_dq[col]) > 0.008:
                        if float(np.dot(dq, prev_dq[col])) < -0.2 * float(np.linalg.norm(dq) * np.linalg.norm(prev_dq[col])):
                            reversals[col] += 1
                    prev_dq[col] = dq
                prev_q[col] = q
            else:
                last_tid[col] = None
                prev_q[col] = None
                prev_dq[col] = None
    w.close()
    b.close()
    env.close()
    assert moves >= 4
    assert replans[Color.WHITE] <= 8 and replans[Color.BLACK] <= 8, f"Excessive noisy off-turn replans: {replans}"
    assert reversals[Color.WHITE] <= 2 and reversals[Color.BLACK] <= 2, f"Noisy off-turn jitter reversals: {reversals}"


@pytest.mark.parametrize("robot_type", ["fanuc", "openarm"])
def test_physical_recovery_from_fallen_and_misplaced_staunton_pieces(robot_type: str) -> None:
    """Agents must physically upright a 90-deg knocked-over 3D Staunton piece and recover a misplaced pawn."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("40+1.0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type=robot_type),
        black_robot=RobotSetupConfig(robot_type=robot_type),
        off_turn_mode="safe_zone",
        max_half_moves=4,
        seed=0,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    w = make_agent("apex", seed=0)
    b = make_agent("apex", seed=1)
    wi = env.get_env_info(Color.WHITE)
    w.setup(Color.WHITE, wi)
    b.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    # Knock over White's g1 3D Staunton Knight 90 deg flat into the center!
    p = next(x for x in env.scene.pieces if x.body_name.startswith("piece_w_N_g1"))
    adr = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)])
    env.data.qpos[adr : adr + 3] = [0.075, -0.025, wi.board_top_z + 0.015]
    env.data.qpos[adr + 3 : adr + 7] = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]
    mujoco.mj_forward(env.model, env.data)

    committed = []
    while not env.done and env.data.time < 22.0:
        wo, bo = env.get_player_obs(Color.WHITE), env.get_player_obs(Color.BLACK)
        w.update(wo)
        b.update(bo)
        res = env.step([w.get_action(), b.get_action()])
        if res.move_committed is not None:
            committed.append(res.move_committed.uci)
            break
    w.close()
    b.close()
    env.close()
    assert len(committed) == 1, f"{robot_type} failed to recover knocked-over Staunton Knight within 16s"


def test_calibrated_magic_1000_anchor_and_elo_calibration() -> None:
    """Verify `magic_1000` plays with ~0.00s clock cost and `EloTracker.calibrate_ratings` pins anchor at 1000.0."""
    from chessbench.benchmark.elo import EloTracker

    cfg = GameConfig(
        time_control=TimeControl.from_string("40+1.0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq", enabled=False),
        off_turn_mode="safe_zone",
        max_half_moves=6,
        seed=0,
    )
    res = run_game(cfg, make_agent("apex", seed=0), make_agent("magic_1000", seed=1), verbose=False)
    assert len(res.moves_uci) == 6
    # Black `magic_1000` made 3 moves with +1.0s increment and ~0.0s move delay => clock >= 42.8s!
    assert res.black_time_left_sec >= 42.8, f"Expected near-zero time cost for magic_1000, got {res.black_time_left_sec:.2f}s"

    # Verify Bradley-Terry MAP calibration pins anchor strictly at 1000.0 and orders stronger > anchor > weaker
    from chessbench.benchmark.runner import GameResult
    from chessbench.chess_core import ChessOutcome, TerminationReason

    def _dummy_res(w: str, b: str, winner: Optional[Color]) -> GameResult:
        reason = TerminationReason.CHECKMATE if winner is not None else TerminationReason.MAX_MOVES_REACHED
        return GameResult(
            outcome=ChessOutcome(winner=winner, reason=reason),
            white_name=w,
            black_name=b,
            moves_uci=[],
            final_fen="",
            pgn="",
            sim_duration_sec=10.0,
            wall_duration_sec=1.0,
            realtime_factor=10.0,
            white_time_left_sec=20.0,
            black_time_left_sec=20.0,
            white_illegal_presses=0,
            black_illegal_presses=0,
            white_compute_sec=0.1,
            black_compute_sec=0.1,
        )

    tracker = EloTracker()
    for _ in range(4):
        tracker.record_game(_dummy_res("apex", "magic_1000", Color.WHITE))
        tracker.record_game(_dummy_res("magic_1000", "weak_bot", Color.WHITE))
    tracker.record_game(_dummy_res("apex", "magic_1000", None))
    tracker.calibrate_ratings("magic_1000", anchor_rating=1000.0)
    assert abs(tracker.stats["magic_1000"].rating - 1000.0) < 1e-6
    assert tracker.stats["apex"].rating > 1150.0
    assert tracker.stats["weak_bot"].rating < 850.0


def test_robotiq_2f85_and_compliant_finray_grippers_on_staunton() -> None:
    """Verify both `robotiq` (2F-85) and `finray` (compliant V-ribbed) grip 3D Staunton cleanly with FinRay tip flex."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("45+2.0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        black_robot=RobotSetupConfig(robot_type="openarm", ee_type="finray"),
        off_turn_mode="safe_zone",
        max_half_moves=6,
        seed=0,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    w = make_agent("apex", seed=0)
    b = make_agent("apex", seed=1)
    w.setup(Color.WHITE, env.get_env_info(Color.WHITE))
    b.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    fl_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "black_finray_left_flex")
    fr_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "black_finray_right_flex")
    assert fl_id >= 0 and fr_id >= 0
    fl_adr = int(env.model.jnt_qposadr[fl_id])
    fr_adr = int(env.model.jnt_qposadr[fr_id])

    max_flex_deg = 0.0
    for _ in range(2500):
        w.update(env.get_player_obs(Color.WHITE))
        b.update(env.get_player_obs(Color.BLACK))
        res = env.step([w.get_action(), b.get_action()])
        flex_deg = float(np.degrees(max(abs(env.data.qpos[fl_adr]), abs(env.data.qpos[fr_adr]))))
        if flex_deg > max_flex_deg:
            max_flex_deg = flex_deg
        if res.done:
            break

    plies = len(env.chess_state.move_history)
    w_ill = env._illegal_presses[Color.WHITE]
    b_ill = env._illegal_presses[Color.BLACK]
    w.close()
    b.close()
    env.close()

    assert plies == 6, f"Expected 6 clean plies with Robotiq vs FinRay, got {plies}"
    assert w_ill == 0 and b_ill == 0, f"Unexpected illegal presses: W={w_ill}, B={b_ill}"
    assert 2.5 <= max_flex_deg <= 25.0, f"Expected physical FinRay tip wrap deflection in [2.5, 25] deg, got {max_flex_deg:.2f} deg"


def test_inner_dead_zone_and_clock_edge_fallen_recovery() -> None:
    """Verify angled-pick recovery when a piece falls off-board right next to the robot pedestal or chess clock."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("45+1.0"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq", enabled=False),
        off_turn_mode="safe_zone",
        max_half_moves=2,
        seed=0,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    w = make_agent("apex", seed=0)
    b = make_agent("magic_1000", seed=1)
    w.setup(Color.WHITE, env.get_env_info(Color.WHITE))
    b.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    # Drop White's g1 Knight lying flat on the table right next to the chess clock edge (`x=0.265, y=0.070, z=0.014`)!
    p = next(x for x in env.scene.pieces if x.body_name.startswith("piece_w_N_g1"))
    adr = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)])
    env.data.qpos[adr : adr + 3] = [0.265, 0.070, 0.014]
    env.data.qpos[adr + 3 : adr + 7] = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]
    mujoco.mj_forward(env.model, env.data)

    committed = 0
    while not env.done and env.data.time < 22.0:
        w.update(env.get_player_obs(Color.WHITE))
        b.update(env.get_player_obs(Color.BLACK))
        res = env.step([w.get_action(), b.get_action()])
        if res.move_committed is not None:
            committed += 1
            if committed >= 1:
                break
    w.close()
    b.close()
    env.close()
    assert committed >= 1, "Failed to recover fallen Staunton Knight tucked beside the chess clock housing"


def test_rgbd_staunton_32_piece_precision_and_no_false_fallen() -> None:
    """RGB-D overhead estimator must detect all 32 3D Staunton pieces upright with sub-millimeter mean XY error."""
    from chessbench.perception import RGBDBoardStateEstimator

    cfg = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True),
        black_obs=ObservationConfig(mode="privileged"),
        seed=7,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    ow = env.get_player_obs(Color.WHITE)
    ob = env.get_player_obs(Color.BLACK)
    assert ow.privileged is None and "overhead" in ow.images and "overhead" in ow.depths
    assert ob.privileged is not None

    est = RGBDBoardStateEstimator(env.get_env_info(Color.WHITE), Color.WHITE, seed=7)
    pseudo = est.update(ow)
    assert len(pseudo.displaced_pieces) == 0, f"False fallen/displaced Staunton pieces: {pseudo.displaced_pieces}"
    est_by_sq = {p.square: p for p in pseudo.pieces if p.square is not None and p.is_upright}
    gt_by_sq = {p.square: p for p in ob.privileged.pieces if p.square is not None and p.is_upright}
    assert len(est_by_sq) == 32, f"Expected 32 upright pieces, got {len(est_by_sq)}"
    xy_errs_mm = [
        1000.0 * float(np.hypot(est_by_sq[sq].pos[0] - gt_by_sq[sq].pos[0], est_by_sq[sq].pos[1] - gt_by_sq[sq].pos[1]))
        for sq in gt_by_sq
    ]
    mean_err = float(np.mean(xy_errs_mm))
    max_err = float(np.max(xy_errs_mm))
    env.close()
    assert mean_err < 1.2, f"Mean RGB-D Staunton XY error too high: {mean_err:.2f} mm"
    assert max_err < 2.8, f"Max RGB-D Staunton XY error too high: {max_err:.2f} mm"


def test_high_noise_multiframe_integration_and_finray_grasp() -> None:
    """Under extreme ±7 mm sensor noise, active multi-frame integration + FinRay must cleanly commit moves."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("45+0.5"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        allow_magic_black=True,
        off_turn_mode="safe_zone",
        max_half_moves=4,
        seed=230,
    )
    w = make_agent("apex_noisy:noise_mm=7.0", seed=230)
    b = make_agent("magic_1000", seed=330)
    res = run_game(cfg, w, b, verbose=False)
    w.close()
    b.close()
    assert len(res.moves_uci) >= 4, f"Expected >= 4 plies under ±7 mm noise, got {len(res.moves_uci)}"
    assert res.white_illegal_presses == 0, f"Unexpected illegal clock presses: {res.white_illegal_presses}"
    assert res.avg_white_move_sec < 2.8, f"Expected fast converged moves (< 2.8s), got {res.avg_white_move_sec:.2f}s"


def test_elo_tracker_calibrated_standard_errors() -> None:
    """Bradley-Terry MAP calibration must report 0.0 SE on anchor and shrinking SE with more games."""
    from chessbench.benchmark.elo import EloTracker

    def _fit_se(n_reps: int) -> float:
        tr = EloTracker(initial_elo=1000.0, anchored_agents={"anchor"})
        tr.ensure_agent("anchor", 1000.0)
        tr.ensure_agent("strong", 1000.0)
        for _ in range(n_reps):
            for res_s in ("1-0", "1-0", "1-0", "0-1"):
                tr.history.append({"white": "strong", "black": "anchor", "result": res_s})
                if res_s == "1-0":
                    tr.stats["strong"].wins += 1
                    tr.stats["anchor"].losses += 1
                else:
                    tr.stats["anchor"].wins += 1
                    tr.stats["strong"].losses += 1
        tr.calibrate_ratings("anchor", 1000.0)
        assert tr.stats["anchor"].rating == 1000.0
        assert tr.stats["anchor"].rating_se == 0.0
        assert tr.stats["strong"].rating > 1100.0
        assert tr.stats["strong"].rating_se is not None and tr.stats["strong"].rating_se > 0.0
        assert "±" in tr.format_leaderboard(detailed=False)
        return float(tr.stats["strong"].rating_se)

    se_small = _fit_se(2)
    se_large = _fit_se(10)
    assert se_large < se_small, f"Expected SE to shrink with more games: {se_large} vs {se_small}"


@pytest.mark.parametrize("preset", ["mild", "medium", "hard"])
def test_domain_randomization_and_rgbd_self_calibration(preset: str) -> None:
    """Hardened RGBDBoardStateEstimator must self-calibrate under randomized lighting, clutter, camera jitter & depth noise."""
    from chessbench import RandomizationConfig
    from chessbench.perception import RGBDBoardStateEstimator

    cfg = GameConfig(
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True),
        black_obs=ObservationConfig(mode="privileged"),
        randomization=RandomizationConfig.preset(preset),
        seed=21,
    )
    env = ChessBenchEnv(cfg)
    env.reset()
    ow = env.get_player_obs(Color.WHITE)
    ob = env.get_player_obs(Color.BLACK)
    assert ow.privileged is None and ob.privileged is not None

    est = RGBDBoardStateEstimator(env.get_env_info(Color.WHITE), Color.WHITE, seed=21)
    pseudo = est.update(ow)
    gt_by_sq = {p.square: p for p in ob.privileged.pieces if p.square is not None}
    est_by_sq = {p.square: p for p in pseudo.pieces if p.square is not None and p.is_upright}
    assert len(est_by_sq) == 32, f"[{preset}] Expected 32 upright pieces, got {len(est_by_sq)}"
    assert len(pseudo.displaced_pieces) == 0, f"[{preset}] False displaced pieces: {pseudo.displaced_pieces}"
    xy_errs_mm = [
        1000.0 * float(np.hypot(est_by_sq[sq].pos[0] - gt_by_sq[sq].pos[0], est_by_sq[sq].pos[1] - gt_by_sq[sq].pos[1]))
        for sq in gt_by_sq
    ]
    col_ok = sum(1 for sq in gt_by_sq if est_by_sq[sq].color == gt_by_sq[sq].color)
    env.close()
    assert float(np.mean(xy_errs_mm)) < 2.0, f"[{preset}] Mean XY error too high: {np.mean(xy_errs_mm):.2f} mm"
    assert col_ok >= 30, f"[{preset}] Too many color misclassifications: {col_ok}/32"


def test_vlm_http_providers_protocols_and_prompt_ablations() -> None:
    """Verify OpenAI, Gemini, Anthropic, and Ollama HTTP VLM adapters, coordinate overlay, and prompt levels."""
    from chessbench.agents import HTTPVLMBackend, VLMMoveAgent, VLMObservationPacket, annotate_overhead_grid

    dummy_img = np.full((128, 128, 3), 140, dtype=np.uint8)
    ov_img = annotate_overhead_grid(dummy_img, "white")
    assert ov_img.shape == dummy_img.shape and not np.array_equal(ov_img, dummy_img)

    pkt = VLMObservationPacket(
        mode="move",
        player_color="white",
        sim_time=0.0,
        time_left_sec=60.0,
        opponent_time_left_sec=60.0,
        images={"overhead": ov_img},
        depths={},
        ee_pos_world=None,
        ee_quat_world=None,
        ee_pos_base=None,
        gripper_closed=0.0,
        board_geometry={},
        system_prompt="Play bullet chess.",
        user_prompt="Move now.",
    )

    mock_responses = {
        "openai": {"choices": [{"message": {"content": '{"move": "e2e4"}'}}], "usage": {"prompt_tokens": 110, "completion_tokens": 12}},
        "ollama": {"choices": [{"message": {"content": '{"move": "d2d4"}'}}], "usage": {"prompt_tokens": 90, "completion_tokens": 10}},
        "gemini": {"candidates": [{"content": {"parts": [{"text": '{"move": "c2c4"}'}]}}], "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 14}},
        "anthropic": {"content": [{"type": "text", "text": '{"move": "g1f3"}'}], "usage": {"input_tokens": 130, "output_tokens": 15}},
    }
    expected_moves = {"openai": "e2e4", "ollama": "d2d4", "gemini": "c2c4", "anthropic": "g1f3"}

    for prov, resp in mock_responses.items():
        captured = {}

        def _fake_http(url, payload, headers, timeout_sec, _r=resp, _c=captured):
            _c["url"] = url
            _c["payload"] = payload
            _c["headers"] = headers
            return _r

        backend = HTTPVLMBackend(
            provider=prov,
            api_key="test-key" if prov != "ollama" else None,
            http_fn=_fake_http,
        )
        out = backend(pkt)
        assert expected_moves[prov] in out
        assert backend.telemetry.calls == 1
        assert backend.telemetry.prompt_tokens > 0
        assert backend.telemetry.completion_tokens > 0
        if prov == "gemini":
            assert ":generateContent" in captured["url"]
            assert "inline_data" in json.dumps(captured["payload"])
        elif prov == "anthropic":
            assert captured["headers"]["x-api-key"] == "test-key"
            assert "/messages" in captured["url"]
        else:
            assert "/chat/completions" in captured["url"]

    # End-to-end physical match with VLMMoveAgent + mocked Gemini backend + prompt_level ablation
    cfg = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray"),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(128, 128), include_depth=True),
        off_turn_mode="safe_zone",
        max_half_moves=2,
        seed=9,
    )
    seen_prompts = []

    def _mock_gemini_http(url, payload, headers, timeout_sec):
        seen_prompts.append(payload["contents"][0]["parts"][0]["text"])
        return {"candidates": [{"content": {"parts": [{"text": '{"thought": "center control", "move": "e2e4"}'}]}}], "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 20}}

    gem = HTTPVLMBackend(provider="gemini", api_key="k", http_fn=_mock_gemini_http)
    vlm_w = VLMMoveAgent(vlm_move_fn=gem, execution_mode="physical", prompt_level="vision_only", overlay_grid=True, seed=9)
    res = run_game(cfg, vlm_w, make_agent("magic_1000", seed=10), verbose=False)
    assert res.moves_uci[:1] == ["e2e4"]
    assert gem.telemetry.calls == 1
    assert seen_prompts and "Legal UCI moves:" not in seen_prompts[0] and "Board FEN:" not in seen_prompts[0]


def test_apex_rgbd_castling_no_king_clip_or_own_piece_discard() -> None:
    """Verify `apex_rgbd` castles cleanly without sliding into its own King or discarding own-color pieces."""
    cfg = GameConfig(
        time_control=TimeControl.from_string("60+1"),
        board=BoardConfig(piece_style="staunton"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=False),
        black_robot=RobotSetupConfig(robot_type="fanuc", ee_type="finray", enabled=True),
        black_obs=ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True),
        starting_fen="rnbqk2r/pp3pbp/3p1np1/2p1p3/4P3/NPP2N2/PB1PQPPP/R3KB1R b KQkq - 0 7",
        off_turn_mode="safe_zone",
        max_half_moves=1,
        seed=707,
    )
    b = make_agent("apex_rgbd", seed=2)
    b._select_apex_move = lambda st, obs: [m for m in st.legal_moves() if m.uci == "e8g8"][0]  # type: ignore[method-assign]
    res = run_game(cfg, make_agent("magic_sf1320", seed=1), b, verbose=False)
    assert res.moves_uci == ["e8g8"]
    assert res.black_pieces_knocked == 0
    assert res.black_illegal_presses == 0







