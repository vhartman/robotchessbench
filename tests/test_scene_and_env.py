"""Tests for MuJoCo scene generation, 3D mesh piece loading, FIDE board validation, and modalities."""

import os
import mujoco
import numpy as np

from chessbench.config import (
    BoardConfig,
    Color,
    GameConfig,
    ObservationConfig,
    RobotSetupConfig,
    TimeControl,
)
from chessbench.env import ChessBenchEnv, RobotAction


def _write_box_obj(path: str, half_w: float = 0.010, height: float = 0.040) -> None:
    """Write a minimal valid watertight cube/prism Wavefront OBJ file for testing MeshPieceSet."""
    verts = [
        (-half_w, -half_w, 0.0),
        ( half_w, -half_w, 0.0),
        ( half_w,  half_w, 0.0),
        (-half_w,  half_w, 0.0),
        (-half_w, -half_w, height),
        ( half_w, -half_w, height),
        ( half_w,  half_w, height),
        (-half_w,  half_w, height),
    ]
    faces = [
        (1, 3, 2), (1, 4, 3),
        (5, 6, 7), (5, 7, 8),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 4, 8), (3, 8, 7),
        (4, 1, 5), (4, 5, 8),
    ]
    with open(path, "w", encoding="utf-8") as f:
        for vx, vy, vz in verts:
            f.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")


def test_piece_sets_robots_and_ees_compile(tmp_path):
    # Prepare mesh folder to verify MeshPieceSet alongside cylinder, box, sculpted
    for stem in ("pawn", "knight", "bishop", "rook", "queen", "king"):
        _write_box_obj(os.path.join(tmp_path, f"{stem}.obj"))

    combos = [
        ("cylinder", "franka", "parallel_jaw", None),
        ("box", "ur5e", "parallel_jaw", None),
        ("sculpted", "franka", "suction", None),
        ("mesh", "ur5e", "suction", str(tmp_path)),
    ]
    for pstyle, rtype, ee, mdir in combos:
        cfg = GameConfig(
            board=BoardConfig(piece_style=pstyle, mesh_dir=mdir),
            white_robot=RobotSetupConfig(robot_type=rtype, ee_type=ee),
            black_robot=RobotSetupConfig(robot_type=rtype, ee_type=ee),
        )
        env = ChessBenchEnv(cfg)
        assert len(env.scene.pieces) == 32
        res = env.step([RobotAction.hold(), RobotAction.hold()])
        assert not res.done
        env.close()


def test_heterogeneous_observations_no_privileged_leakage():
    cfg = GameConfig(
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead", "wrist"), image_size=(96, 96)),
        black_obs=ObservationConfig(mode="privileged"),
    )
    env = ChessBenchEnv(cfg)
    w_obs = env.get_player_obs(Color.WHITE)
    b_obs = env.get_player_obs(Color.BLACK)

    assert w_obs.privileged is None
    assert set(w_obs.images.keys()) == {"overhead", "wrist"}
    assert w_obs.images["overhead"].shape == (96, 96, 3)

    assert b_obs.privileged is not None
    assert b_obs.images == {}
    assert len(b_obs.privileged.legal_moves_uci) == 20
    env.close()


def test_premature_and_knocked_over_clock_press_rejected():
    cfg = GameConfig(time_control=TimeControl(30.0, 1.0))
    env = ChessBenchEnv(cfg)
    w_clk_adr = env._clock_qpos_adr[Color.WHITE]

    # 1. Premature press without making a chess move -> rejected!
    env.data.qpos[w_clk_adr] = 0.006
    res = env.step([RobotAction.hold(), RobotAction.hold()])
    assert res.move_committed is None
    assert res.clock_rejected_reason is not None
    assert "No move made" in res.clock_rejected_reason
    assert env.chess_state.turn == Color.WHITE

    # Release button to rearm
    env.data.qpos[w_clk_adr] = 0.0
    env.step([RobotAction.hold(), RobotAction.hold()])

    # 2. Move e2 -> e4 validly, BUT knock over the h2 pawn (90 deg tilt) -> FIDE rejection!
    for p in env.scene.pieces:
        qadr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
        if p.initial_square == 12:  # e2
            sx, sy = env.scene.geometry.square_to_xy(28)  # e4
            env.data.qpos[qadr : qadr + 3] = [sx, sy, env.scene.geometry.board_top_z + 0.0002]
        elif p.initial_square == 15:  # h2 knocked on its side!
            hx, hy = env.scene.geometry.square_to_xy(15)
            env.data.qpos[qadr : qadr + 3] = [hx, hy, env.scene.geometry.board_top_z + 0.010]
            env.data.qpos[qadr + 3 : qadr + 7] = [0.7071068, 0.7071068, 0.0, 0.0]
    mujoco.mj_forward(env.model, env.data)

    env.data.qpos[w_clk_adr] = 0.006
    res2 = env.step([RobotAction.hold(), RobotAction.hold()])
    assert res2.move_committed is None
    assert res2.clock_rejected_reason is not None
    assert "knocked over" in res2.clock_rejected_reason
    assert env.chess_state.turn == Color.WHITE

    # 3. Restore knocked-over h2 pawn upright and press clock again -> move e2e4 committed + 1.0s increment!
    env.data.qpos[w_clk_adr] = 0.0
    env.step([RobotAction.hold(), RobotAction.hold()])
    for p in env.scene.pieces:
        if p.initial_square == 15:
            qadr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
            hx, hy = env.scene.geometry.square_to_xy(15)
            env.data.qpos[qadr : qadr + 3] = [hx, hy, env.scene.geometry.board_top_z + 0.0002]
            env.data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            dadr = env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
            env.data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(env.model, env.data)

    t_before = env.clocks[Color.WHITE]
    env.data.qpos[w_clk_adr] = 0.006
    res3 = env.step([RobotAction.hold(), RobotAction.hold()])
    assert res3.move_committed is not None
    assert res3.move_committed.uci == "e2e4"
    assert env.chess_state.turn == Color.BLACK
    assert env.clocks[Color.WHITE] > t_before  # Received +1.0s increment
    env.close()


def test_off_turn_robot_locking():
    cfg = GameConfig(allow_off_turn_movement=False)
    env = ChessBenchEnv(cfg)
    b_q_init = env.get_player_obs(Color.BLACK).proprio.qpos.copy()

    # It is White's turn: Black commands a big joint delta, which must be blocked!
    big_delta = np.ones_like(b_q_init) * 0.5
    for _ in range(15):
        env.step([RobotAction.hold(), RobotAction.joint_delta(big_delta)])

    b_q_after = env.get_player_obs(Color.BLACK).proprio.qpos.copy()
    assert np.allclose(b_q_init, b_q_after, atol=1e-3)
    env.close()
