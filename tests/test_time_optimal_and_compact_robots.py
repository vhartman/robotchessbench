"""Tests for compact Agilus/SCARA robots, analytical IK, TOPP solver, and TimeOptimalPickPlaceAgent."""

import numpy as np

from chessbench import (
    ApexBulletAgent,
    BoardConfig,
    Color,
    GameConfig,
    RobotAction,
    RobotSetupConfig,
    TimeControl,
    TimeOptimalPickPlaceAgent,
    make_board,
    run_game,
    run_tournament,
)
from chessbench.agents.topp import (
    ObstacleCylinder,
    generate_arch_cartesian_path,
    plan_blended_3d_transfer,
    solve_topp,
)
from chessbench.env.ik import MinkRobotIK


def test_analytical_ik_accuracy_agilus_scara_yaskawa():
    for rtype in ("agilus", "scara", "yaskawa"):
        base_y = -0.345 if rtype in ("agilus", "scara") else -0.450
        ik = MinkRobotIK(
            robot_type=rtype,
            ee_type="parallel_jaw",
            base_pos=(0.0, base_y, 0.0),
            base_yaw=float(0.5 * np.pi),
        )
        # Check corners of 8x8 board, chess clock button, and capture tray slot
        targets = [
            np.array([-0.175, -0.175, 0.055]),  # a1
            np.array([0.175, -0.175, 0.055]),   # h1
            np.array([-0.175, 0.175, 0.055]),   # a8
            np.array([0.175, 0.175, 0.055]),    # h8
            np.array([0.295, -0.055, 0.045]),   # White clock button
            np.array([-0.295, -0.150, 0.055]),  # Capture tray
        ]
        for tgt in targets:
            for yaw in (0.0, float(0.5 * np.pi)):
                q = ik.solve_topdown_ik(tgt, desired_world_yaw=yaw)
                fk_pos, _ = ik.forward_kinematics(q)
                err = float(np.linalg.norm(fk_pos - tgt))
                assert err < 5e-4, f"{rtype} analytical IK error {err:.6f}m at {tgt}"
                if rtype == "yaskawa":
                    # Forearm roll R locked at 0.0 -> eliminates Z-Y-Z wrist gimbal lock!
                    assert abs(float(q[3])) < 1e-9


def test_topp_velocity_bounds_and_3d_obstacle_clearance():
    ik = MinkRobotIK("agilus", "parallel_jaw", base_pos=(0.0, -0.345, 0.0), base_yaw=float(0.5 * np.pi))
    p0 = np.array([-0.125, -0.125, 0.048])
    c0 = np.array([-0.125, -0.125, 0.095])
    c1 = np.array([0.125, 0.125, 0.095])
    p1 = np.array([0.125, 0.125, 0.048])

    # Place a tall King obstacle directly on the diagonal midpoint (0.0, 0.0)
    king_obs = [ObstacleCylinder(x=0.0, y=0.0, radius=0.018, z_top=0.098)]
    arch_direct = generate_arch_cartesian_path(
        c0, c1, obstacles=king_obs, swept_radius=0.034, bottom_hang_offset=0.015, min_arch_lift=0.012
    )
    mid_z = float(arch_direct[len(arch_direct) // 2, 2])
    assert mid_z >= 0.098 + 0.015 + 0.010

    v_max = np.array([8.5, 8.5, 9.5, 11.0, 11.0, 13.0])
    a_max = np.array([55.0, 55.0, 65.0, 85.0, 85.0, 110.0])
    q0 = ik.solve_topdown_ik(p0)
    traj = plan_blended_3d_transfer(
        ik=ik,
        p_start=p0,
        p_start_collar=c0,
        p_end_collar=c1,
        p_end=p1,
        seed_q=q0,
        obstacles=king_obs,
        v_max=v_max,
        a_max=a_max,
        dt=0.020,
    )
    assert traj.duration < 0.75
    assert np.all(np.max(np.abs(traj.qd), axis=0) <= v_max * 1.05 + 1e-3)


def test_agilus_vs_scara_time_optimal_cylinder_and_box_with_capture():
    # Tactical FEN with immediate capture e4xd5 followed by reply
    fen = "4k3/4p3/8/3r4/4P3/8/8/4K3 w - - 0 1"
    for pstyle in ("cylinder", "box"):
        cfg = GameConfig(
            starting_fen=fen,
            board=BoardConfig(piece_style=pstyle),
            white_robot=RobotSetupConfig(robot_type="scara", ee_type="parallel_jaw"),
            black_robot=RobotSetupConfig(robot_type="agilus", ee_type="parallel_jaw"),
            off_turn_mode="safe_zone",
            time_control=TimeControl(30.0, 0.0),
            max_half_moves=4,
        )
        res = run_game(
            cfg,
            TimeOptimalPickPlaceAgent(seed=1),
            TimeOptimalPickPlaceAgent(seed=2),
            verbose=False,
        )
        assert len(res.moves_uci) == 4
        assert res.moves_uci[0] == "e4d5"
        assert res.white_illegal_presses == 0
        assert res.black_illegal_presses == 0
        assert res.white_off_turn_violations == 0
        assert res.black_off_turn_violations == 0
        assert res.avg_black_move_sec < 2.2


def test_off_turn_yaskawa_parks_stationary_without_wrist_rotation():
    cfg = GameConfig(
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="yaskawa", ee_type="parallel_jaw"),
        off_turn_mode="safe_zone",
        time_control=TimeControl(30.0, 0.0),
    )
    env = make_board(cfg)
    b_agent = ApexBulletAgent(seed=0)
    b_agent.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    # Step 150 ticks (~3.0s) while White holds so Black finishes off-turn pondering & pre-positioning
    for _ in range(150):
        b_agent.update(env.get_player_obs(Color.BLACK))
        env.step([RobotAction.hold(), b_agent.get_action()])

    b_obs = env.get_player_obs(Color.BLACK)
    assert b_obs.clock.black_off_turn_violations == 0
    # Confirm Yaskawa is completely stationary (no gimbal-lock wrist rotation or limit-cycle hunting!)
    qvel_norm = float(np.linalg.norm(b_obs.proprio.qvel))
    assert qvel_norm < 5e-3, f"Expected stationary parked Yaskawa, got ||qvel||={qvel_norm:.4f}"
    env.close()
    b_agent.close()


def test_apex_outperforms_simple_in_hyperbullet():
    # Under a tight 8.0-second hyperbullet clock, ApexBulletAgent (~1.6s/move) beats SimplePickPlaceAgent (~5.5s/move)
    cfg = GameConfig(
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="agilus", ee_type="parallel_jaw"),
        off_turn_mode="safe_zone",
        time_control=TimeControl(8.0, 0.0),
        max_half_moves=40,
    )
    tracker = run_tournament(
        agent_specs=["apex", "simple"],
        base_config=cfg,
        rounds=1,
        verbose=False,
    )
    board = tracker.leaderboard()
    assert board[0].name == "apex"
    assert board[0].wins == 2
