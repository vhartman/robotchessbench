"""End-to-end physical manipulation, capture, VLA chunking, and ELO tournament tests."""

from chessbench import (
    ApexBulletAgent,
    BoardConfig,
    Color,
    GameConfig,
    MagicAgent,
    ObservationConfig,
    RobotSetupConfig,
    SimplePickPlaceAgent,
    TimeControl,
    run_game,
    run_tournament,
)
from examples.custom_vla_example import DemoChunkedVLAAgent


def test_physical_capture_into_tray_and_clock_press():
    # White pawn on e4 can capture undefeated Black rook on d5 (obvious best tactical move!)
    fen = "4k3/8/8/3r4/4P3/8/8/4K3 w - - 0 1"
    cfg = GameConfig(
        starting_fen=fen,
        time_control=TimeControl(30.0, 0.0),
        max_half_moves=2,
    )
    res = run_game(
        cfg,
        SimplePickPlaceAgent(engine_spec="builtin:depth=2"),
        MagicAgent(move_delay_sec=0.2),
        verbose=False,
    )
    assert len(res.moves_uci) == 2
    assert res.moves_uci[0] == "e4d5"
    assert res.white_illegal_presses == 0


def test_box_pieces_with_ur5e_and_suction():
    cfg = GameConfig(
        board=BoardConfig(piece_style="box"),
        white_robot=RobotSetupConfig(robot_type="ur5e", ee_type="suction"),
        black_robot=RobotSetupConfig(robot_type="ur5e", ee_type="parallel_jaw"),
        time_control=TimeControl(30.0, 0.0),
        max_half_moves=2,
    )
    res = run_game(
        cfg,
        ApexBulletAgent(seed=0),
        SimplePickPlaceAgent(),
        verbose=False,
    )
    assert len(res.moves_uci) == 2
    assert res.white_illegal_presses == 0
    assert res.black_illegal_presses == 0


def test_vla_chunked_policy_adapter_plays_turn():
    cfg = GameConfig(
        white_obs=ObservationConfig(mode="both", cameras=("overhead", "wrist"), image_size=(64, 64)),
        time_control=TimeControl(30.0, 0.0),
        max_half_moves=2,
    )
    vla_agent = DemoChunkedVLAAgent()
    res = run_game(cfg, vla_agent, MagicAgent(move_delay_sec=0.1), verbose=False)
    assert len(res.moves_uci) == 2


def test_bullet_speed_advantage_and_elo_tournament():
    # Under tight 9-second hyperbullet clock, ApexBulletAgent (~1.8s/move) beats SimplePickPlaceAgent (~5.5s/move)!
    cfg = GameConfig(
        time_control=TimeControl(9.0, 0.0),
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
    assert board[0].rating > board[1].rating
    assert board[0].wins >= 1


class _FixedMoveEngine:
    def __init__(self, uci: str) -> None:
        self.uci = uci

    def select_move(self, state, time_left_sec=None):
        return state.resolve_uci(self.uci)

    def close(self) -> None:
        pass


def test_physical_castling_king_and_rook():
    fen = "4k3/8/8/8/8/8/8/4K2R w K - 0 1"
    cfg = GameConfig(
        starting_fen=fen,
        time_control=TimeControl(30.0, 0.0),
        max_half_moves=1,
    )
    caster = SimplePickPlaceAgent(engine=_FixedMoveEngine("e1g1"))
    res = run_game(cfg, caster, MagicAgent(move_delay_sec=0.1), verbose=False)
    assert res.moves_uci == ["e1g1"]
    assert res.white_illegal_presses == 0


def test_fide_displaced_piece_physical_self_recovery():
    import mujoco
    from chessbench import make_board

    cfg = GameConfig(
        starting_fen="4k3/8/8/8/8/8/P3P3/4K3 w - - 0 1",
        time_control=TimeControl(40.0, 0.0),
    )
    env = make_board(cfg)
    agent = SimplePickPlaceAgent(engine=_FixedMoveEngine("e2e4"))
    agent.setup(Color.WHITE, env.get_env_info(Color.WHITE))

    # Plan turn normally first, then bump bystander a2 pawn right onto the a2/b2 square border!
    agent.update(env.get_player_obs(Color.WHITE))
    for p in env.scene.pieces:
        if p.initial_square == 8:  # a2
            qadr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
            ax, ay = env.scene.geometry.square_to_xy(8)
            # Shift +2.5cm to exact border between a2 and b2 (exceeds square_tolerance_ratio!)
            env.data.qpos[qadr : qadr + 2] = [ax + 0.025, ay]
    mujoco.mj_forward(env.model, env.data)

    committed = None
    for _ in range(900):
        agent.update(env.get_player_obs(Color.WHITE))
        res = env.step([agent.get_action(), None])
        if res.move_committed is not None:
            committed = res.move_committed.uci
            break

    # First clock press was rejected due to displaced a2 pawn, then agent physically restored a2 and won turn!
    assert env._illegal_presses[Color.WHITE] >= 1
    assert committed == "e2e4"
    env.close()

