"""Tests for FANUC LR Mate 200iD, humanoid OpenArm v2, angled SE(3) grasping, TimeAwareOptimalAgent, and Web UI CSS."""

import numpy as np

from chessbench import (
    ApexBulletAgent,
    BoardConfig,
    Color,
    GameConfig,
    RobotSetupConfig,
    TimeControl,
    TimeOptimalPickPlaceAgent,
    make_agent,
    make_board,
    run_game,
)
from chessbench.chess_core import ChessState
from chessbench.env.ik import MinkRobotIK
from chessbench.scene.robots import make_robot_spec
from chessbench.web.server import _HTML_PAGE as HTML_PAGE


def test_fanuc_lrmate_official_specs_and_analytical_ik():
    spec = make_robot_spec("fanuc")
    assert spec.dof == 6
    # Official FANUC LR Mate 200iD velocity limits: [450, 380, 520, 550, 545, 1000] deg/s
    expected_v = np.radians([450.0, 380.0, 520.0, 550.0, 545.0, 1000.0])
    np.testing.assert_allclose(spec.max_joint_velocities, expected_v, atol=1e-3)

    ik = MinkRobotIK("fanuc", "parallel_jaw", base_pos=(0.0, -0.370, 0.0), base_yaw=float(0.5 * np.pi))
    targets = [
        np.array([-0.175, -0.175, 0.055]),  # a1
        np.array([0.175, -0.175, 0.055]),   # h1
        np.array([-0.175, 0.175, 0.055]),   # a8
        np.array([0.175, 0.175, 0.055]),    # h8
        np.array([0.335, -0.075, 0.048]),   # White clock button
        np.array([-0.344, -0.146, 0.045]),  # Capture tray
    ]
    for tgt in targets:
        for tilt in (0.0, 0.35):
            q = ik.solve_grasp_ik(tgt, desired_world_yaw=0.0, tilt_rad=tilt, tilt_azimuth_world=None)
            fk_pos, _ = ik.forward_kinematics(q)
            err = float(np.linalg.norm(fk_pos - tgt))
            assert err < 2e-4, f"FANUC analytical IK error {err:.6f}m at {tgt} (tilt={tilt})"
            # Radial turret-plane tilt keeps forearm roll J4 strictly 0 (zero barrel-roll singularity!)
            assert abs(float(q[3])) < 1e-9


def test_openarm_torso_reach_without_carrier():
    cfg = GameConfig(
        white_robot=RobotSetupConfig(robot_type="openarm", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="openarm", ee_type="parallel_jaw"),
    )
    env = make_board(cfg)
    for color in (Color.WHITE, Color.BLACK):
        info = env.get_env_info(color)
        assert info.arm_dof == 7
        ik = MinkRobotIK("openarm", "parallel_jaw", tuple(float(v) for v in info.base_pos), info.base_yaw)
        # Verify all 4 board corners (a1, h1, a8, h8), center e4/d5, and clock button are sub-millimeter reachable!
        for sq in (0, 4, 7, 28, 35, 56, 60, 63):
            tgt = env.scene.geometry.square_center_xyz(sq, z_offset=0.032)
            q = ik.solve_grasp_ik(tgt, max_iters=35)
            p_fk, _ = ik.forward_kinematics(q)
            err = float(np.linalg.norm(p_fk - tgt))
            assert err < 1.2e-3, f"{color.value} OpenArm IK error {err*1000:.2f}mm on square {sq}"
        clk = env.scene.geometry.clock_button_xyz(color)
        q_c = ik.solve_grasp_ik(clk, max_iters=35)
        err_c = float(np.linalg.norm(ik.forward_kinematics(q_c)[0] - clk))
        assert err_c < 1.2e-3, f"{color.value} OpenArm clock IK error {err_c*1000:.2f}mm"
    env.close()


def test_fanuc_vs_openarm_physical_match_and_angled_grasping():
    cfg = GameConfig(
        board=BoardConfig(piece_style="cylinder"),
        white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="openarm", ee_type="parallel_jaw"),
        off_turn_mode="safe_zone",
        time_control=TimeControl(30.0, 0.0),
        max_half_moves=4,
        seed=2,
    )
    res = run_game(
        cfg,
        TimeOptimalPickPlaceAgent(flexible_grasp=True, seed=2),
        TimeOptimalPickPlaceAgent(flexible_grasp=True, seed=3),
        verbose=False,
    )
    assert len(res.moves_uci) == 4
    assert res.white_illegal_presses == 0
    assert res.black_illegal_presses == 0
    assert res.white_off_turn_violations == 0
    assert res.black_off_turn_violations == 0


def test_apex_adapts_urgency_and_avoids_scramble_flag():
    agent = make_agent("apex", seed=1)
    assert isinstance(agent, ApexBulletAgent)
    assert agent.compute_urgency(30.0, 30.0, 0.0) == 0.0
    assert agent.compute_urgency(2.5, 25.0, 0.0) == 1.0
    agent.close()

    # Verify flag-avoidance move utility skips a slow 2-piece pawn trade (`e4d5` ~2.9s) when only 1.9s remain!
    scramble_fen = "4k3/8/8/3p4/4P3/5N2/8/4K3 w - - 0 1"
    cfg_s = GameConfig(
        starting_fen=scramble_fen,
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc"),
        time_control=TimeControl(1.9, 0.0),
    )
    env_s = make_board(cfg_s)
    ax = ApexBulletAgent(seed=0)
    ax.setup(Color.WHITE, env_s.get_env_info(Color.WHITE))
    obs_s = env_s.get_player_obs(Color.WHITE)
    chosen = ax._select_apex_move(ChessState.from_fen(scramble_fen), obs_s)
    # Must avoid slow capture e4d5 (~2.8s > 1.9s clock) and pick a fast single-piece move instead!
    assert chosen.uci != "e4d5", f"Expected apex with 1.9s left to skip slow pawn trade e4d5, got {chosen.uci}"
    env_s.close()
    ax.close()


def test_web_ui_no_right_overflow_and_new_options():
    assert "overflow-x: hidden" in HTML_PAGE
    assert "minmax(0, 1fr) minmax(0, 1fr)" in HTML_PAGE
    assert "text-overflow: ellipsis" in HTML_PAGE
    assert 'value="fanuc" selected' in HTML_PAGE
    assert 'value="openarm" selected' in HTML_PAGE
    assert 'value="apex" selected' in HTML_PAGE
    assert 'value="apex_noisy"' in HTML_PAGE
    assert 'value="apex_rgbd"' in HTML_PAGE
    # Ensure SCARA is kept as an option, not the default embodiment
    assert 'value="scara" selected' not in HTML_PAGE
