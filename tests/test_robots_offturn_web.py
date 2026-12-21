"""Tests for Yaskawa GP7 & realistic UR5e robots, off-turn safe-zone movement/pondering, and Web UI."""

import time

from chessbench import (
    ApexBulletAgent,
    Color,
    GameConfig,
    RobotAction,
    RobotSetupConfig,
    TimeControl,
    make_board,
    run_game,
)
from chessbench.web import ChessWebServer, create_flask_app


def test_yaskawa_turbo_vs_ur5e_fast_with_off_turn_prepositioning():
    cfg = GameConfig(
        white_robot=RobotSetupConfig(robot_type="yaskawa", ee_type="parallel_jaw"),
        black_robot=RobotSetupConfig(robot_type="ur5e", ee_type="parallel_jaw"),
        off_turn_mode="safe_zone",
        time_control=TimeControl(30.0, 0.0),
        max_half_moves=4,
    )
    res = run_game(cfg, ApexBulletAgent(seed=3), ApexBulletAgent(seed=4), verbose=False)
    assert len(res.moves_uci) == 4
    assert res.white_illegal_presses == 0
    assert res.black_illegal_presses == 0
    assert res.white_off_turn_violations == 0
    assert res.black_off_turn_violations == 0
    # Yaskawa GP7 Turbo completes physical moves in < 3.0s each!
    assert res.avg_white_move_sec < 3.0


def test_off_turn_safe_zone_allows_perimeter_and_penalizes_board_intrusion():
    cfg = GameConfig(
        off_turn_mode="safe_zone",
        off_turn_penalty_sec=2.5,
        time_control=TimeControl(30.0, 0.0),
    )
    env = make_board(cfg)

    # It is White's turn. Black is off-turn!
    # 1. Black moves safely outside the board perimeter (y = +0.29m, x = +0.12m) -> allowed, 0 violations!
    b_pos_before = env.get_player_obs(Color.BLACK).proprio.ee_pos_world.copy()
    for _ in range(15):
        env.step([
            RobotAction.hold(),
            RobotAction.ee_pose([0.12, 0.29, 0.35], gripper=0.0, frame="world"),
        ])
    b_obs_1 = env.get_player_obs(Color.BLACK)
    assert b_obs_1.clock.black_off_turn_violations == 0
    assert b_obs_1.clock.black_time_sec == 30.0
    assert abs(b_obs_1.proprio.ee_pos_world[0] - b_pos_before[0]) > 0.01

    # 2. Now Black attempts to plunge directly into the center of the 8x8 board (0.0, 0.0, 0.08)!
    for _ in range(40):
        env.step([
            RobotAction.hold(),
            RobotAction.ee_pose([0.0, 0.0, 0.08], gripper=0.0, frame="world"),
        ])
    b_obs_2 = env.get_player_obs(Color.BLACK)
    assert b_obs_2.clock.black_off_turn_violations >= 1
    assert b_obs_2.clock.black_time_sec <= 27.5 + 1e-4
    # Confirm Black's EE was clamped safely outside the protected 8x8 playing grid!
    assert abs(b_obs_2.proprio.ee_pos_world[1]) >= 0.22
    env.close()


def test_web_ui_endpoints_and_live_match_stepping():
    server = ChessWebServer(white_spec="apex", black_spec="magic:delay=0.2")
    app = create_flask_app(server)
    client = app.test_client()

    try:
        # 1. HTML index page loads
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert b"ChessBench" in r_html.data

        # 2. Initial state JSON & JPEG camera frame
        r_st = client.get("/api/state")
        assert r_st.status_code == 200
        st = r_st.get_json()
        assert st["turn"] == "white"
        assert len(st["board"]) == 64

        r_jpg = client.get("/api/frame.jpg")
        assert r_jpg.status_code == 200
        assert r_jpg.data[:2] == b"\xff\xd8"  # Valid JPEG SOI header

        # 3. Switch camera to overhead & knock a piece physically via /api/knock
        r_cam = client.post("/api/control", json={"cmd": "camera", "value": "overhead"})
        assert r_cam.get_json()["camera"] == "overhead"

        r_knock = client.post("/api/knock", json={"square": "e2"})
        assert r_knock.status_code == 200
        st_knock = r_knock.get_json()
        assert st_knock["knock_seq"] >= 1
        assert "e2" in st_knock["last_knock"]

        # Step simulation briefly so the knocked pawn physically topples in MuJoCo
        client.post("/api/control", json={"cmd": "speed", "value": 0.0})
        client.post("/api/control", json={"cmd": "resume"})
        time.sleep(0.35)
        st_fallen = client.get("/api/state").get_json()
        assert st_fallen["displaced_count"] >= 1

        # 4. Launch a fast match and verify moves progress
        r_start = client.post("/api/start", json={
            "white_agent": "magic:delay=0.05",
            "black_agent": "magic:delay=0.05",
            "white_robot": "yaskawa",
            "black_robot": "ur5e",
            "time_control": "30+0",
            "off_turn_mode": "safe_zone",
            "speed_mult": 0.0,
            "auto_start": True,
        })
        assert r_start.status_code == 200
        time.sleep(0.35)
        st_after = client.get("/api/state").get_json()
        assert len(st_after["move_log"]) >= 2
    finally:
        server.close()
