"""Command-line interface for running ChessBench games and ELO tournaments."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .agents import make_agent
from .benchmark import run_game, run_tournament
from .config import (
    BoardConfig,
    DynamicsRealismConfig,
    GameConfig,
    ObservationConfig,
    RandomizationConfig,
    RobotSetupConfig,
    TimeControl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chessbench",
        description="ChessBench: Over-the-board robotic bullet chess benchmark in MuJoCo",
    )
    parser.add_argument(
        "--mode",
        choices=["match", "tournament", "web"],
        default="match",
        help="Run a 1v1 match, an ELO tournament, or the live Web UI (default: match)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the live Lichess-style + MuJoCo camera Web Interface (alias for --mode web)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web UI bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Web UI port (default: 8080)")
    parser.add_argument(
        "--white",
        default="apex",
        help="White agent spec: 'apex' (or 'apex_v1..v4', 'apex_noisy', 'apex_rgbd'), 'simple', 'never_timeout', 'vlm_move[:provider=gemini|openai|anthropic|ollama,model=...]', 'vlm_ee[:provider=...]', 'magic_apex', 'magic_sf1320..2500', 'magic_1000', 'human', or 'path/to/file.py:ClassName'",
    )
    parser.add_argument(
        "--black",
        default="apex",
        help="Black agent spec: 'apex' (or 'apex_v1..v4', 'apex_noisy', 'apex_rgbd'), 'simple', 'never_timeout', 'vlm_move[:provider=gemini|openai|anthropic|ollama,model=...]', 'vlm_ee[:provider=...]', 'magic_apex', 'magic_sf1320..2500', 'magic_1000', 'human', or 'path/to/file.py:ClassName'",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["apex", "apex_noisy", "apex_rgbd", "never_timeout", "simple", "magic_1000"],
        help="List of agent specs when --mode=tournament",
    )
    parser.add_argument(
        "--anchor",
        default=None,
        help="Optional ELO calibration anchor spec (e.g. 'magic_1000' pinned at --anchor-elo 1000.0; auto-enabled if 'magic_1000' is in --agents)",
    )
    parser.add_argument(
        "--anchor-elo",
        type=float,
        default=1000.0,
        help="Pinned ELO rating for --anchor (default: 1000.0)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of double round-robin rounds in tournament mode",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for --mode=tournament (default: 1; use 4-8 for multi-core speedup)",
    )
    parser.add_argument(
        "--time-control",
        default="30+0",
        help="Time control preset or 'base+inc' in seconds (e.g. '30+0', '60+1', 'bullet', 'blitz')",
    )
    parser.add_argument(
        "--pieces",
        choices=["cylinder", "box", "sculpted", "staunton", "mesh"],
        default="cylinder",
        help="Physical piece geometry set (default: cylinder; use 'staunton' for realistic 3D crowns & asymmetric Knights)",
    )
    parser.add_argument(
        "--mesh-dir",
        default=None,
        help="Directory containing piece STL/OBJ files when --pieces=mesh",
    )
    parser.add_argument(
        "--robot-white",
        choices=["fanuc", "openarm", "agilus", "scara", "yaskawa", "ur5e", "franka"],
        default="fanuc",
        help="Robot manipulator for White (default: fanuc LR Mate 200iD)",
    )
    parser.add_argument(
        "--robot-black",
        choices=["fanuc", "openarm", "agilus", "scara", "yaskawa", "ur5e", "franka"],
        default="agilus",
        help="Robot manipulator for Black (default: agilus R600)",
    )
    parser.add_argument(
        "--ee-white",
        choices=["robotiq", "finray", "dual_grip", "suction", "parallel_jaw"],
        default="robotiq",
        help="End-effector for White (default: robotiq 2F-85; 'finray' for compliant V-ribbed adaptive fingers; 'dual_grip' for 2-piece capture)",
    )
    parser.add_argument(
        "--ee-black",
        choices=["robotiq", "finray", "dual_grip", "suction", "parallel_jaw"],
        default="robotiq",
        help="End-effector for Black (default: robotiq 2F-85; 'finray' for compliant V-ribbed adaptive fingers; 'dual_grip' for 2-piece capture)",
    )
    parser.add_argument(
        "--obs-white",
        choices=["privileged", "state", "pixels", "both"],
        default="privileged",
        help="Observation modality for White",
    )
    parser.add_argument(
        "--obs-black",
        choices=["privileged", "state", "pixels", "both"],
        default="privileged",
        help="Observation modality for Black",
    )
    parser.add_argument(
        "--include-depth",
        action="store_true",
        help="Include metric depth buffers in pixel observations (auto-enabled for 'estimated'/'rgbd'/'vlm_*' agents)",
    )
    parser.add_argument(
        "--off-turn-mode",
        choices=["locked", "safe_zone", "unrestricted"],
        default="safe_zone",
        help="Off-turn robot movement policy (default: safe_zone)",
    )
    parser.add_argument(
        "--compute-mode",
        choices=["sim_only", "charged_sync", "realtime_async"],
        default="sim_only",
        help="How agent thinking wall-clock time interacts with the bullet clock",
    )
    parser.add_argument(
        "--max-plies",
        type=int,
        default=80,
        help="Maximum half-moves per game (default: 80)",
    )
    parser.add_argument(
        "--fen",
        default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        help="Starting chess FEN string",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional output path (.gif or .mp4) to record match video",
    )
    parser.add_argument(
        "--video-camera",
        choices=["broadcast", "overhead", "white_view", "black_view", "white_wrist", "black_wrist"],
        default="broadcast",
        help="Camera angle for recorded video",
    )
    parser.add_argument(
        "--pgn-out",
        default=None,
        help="Optional path to save match PGN file",
    )
    parser.add_argument(
        "--elo-out",
        default=None,
        help="Optional JSON path to save tournament ELO results",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive 3D MuJoCo passive viewer during match playback",
    )
    parser.add_argument(
        "--randomize",
        choices=["off", "mild", "medium", "hard"],
        default="off",
        help="Visual, surroundings, lighting, clutter, camera & RGB-D sensor domain randomization preset (default: off)",
    )
    parser.add_argument(
        "--dynamics-realism",
        choices=["off", "mild", "medium", "hard"],
        default="off",
        help="Real-world robot dynamics mismatch, 20-40ms control latency, stochastic friction, and encoder noise preset (default: off)",
    )
    parser.add_argument(
        "--sim-backend",
        choices=["mujoco", "sapien"],
        default="mujoco",
        help="Physics simulator backend for sim-to-sim transfer validation ('mujoco' or 'sapien' NVIDIA PhysX 5; default: mujoco)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-move logs")
    return parser


def _needs_rgbd_pixels(agent_spec: str) -> bool:
    low = agent_spec.strip().lower()
    head = low.split(":", 1)[0]
    if head in ("apex_rgbd", "vlm_move", "vlm_ee"):
        return True
    if head == "apex" and "obs=rgbd" in low:
        return True
    return False


def config_from_args(args: argparse.Namespace) -> GameConfig:
    w_mode = args.obs_white
    b_mode = args.obs_black
    if w_mode == "privileged" and _needs_rgbd_pixels(args.white):
        w_mode = "pixels"
    if b_mode == "privileged" and _needs_rgbd_pixels(args.black):
        b_mode = "pixels"
    w_depth = bool(args.include_depth or w_mode in ("pixels", "both"))
    b_depth = bool(args.include_depth or b_mode in ("pixels", "both"))
    w_low = args.white.strip().lower()
    b_low = args.black.strip().lower()
    w_head = w_low.split(":", 1)[0]
    b_head = b_low.split(":", 1)[0]
    w_is_magic = w_head == "human" or w_head.startswith("magic") or (w_head == "vlm_move" and "mode=magic" in w_low)
    b_is_magic = b_head == "human" or b_head.startswith("magic") or (b_head == "vlm_move" and "mode=magic" in b_low)
    return GameConfig(
        time_control=TimeControl.from_string(args.time_control),
        board=BoardConfig(
            piece_style=args.pieces,
            mesh_dir=args.mesh_dir,
        ),
        white_robot=RobotSetupConfig(robot_type=args.robot_white, ee_type=args.ee_white, enabled=not w_is_magic),
        black_robot=RobotSetupConfig(robot_type=args.robot_black, ee_type=args.ee_black, enabled=not b_is_magic),
        white_obs=ObservationConfig(mode=w_mode, include_depth=w_depth),
        black_obs=ObservationConfig(mode=b_mode, include_depth=b_depth),
        randomization=RandomizationConfig.preset(getattr(args, "randomize", "off")),
        dynamics=DynamicsRealismConfig.preset(getattr(args, "dynamics_realism", "off")),
        sim_backend=getattr(args, "sim_backend", "mujoco"),
        starting_fen=args.fen,
        off_turn_mode=args.off_turn_mode,
        compute_time_mode=args.compute_mode,
        max_half_moves=args.max_plies,
        record_video=args.video is not None,
        video_camera=args.video_camera,
        seed=args.seed,
    )


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    if args.web or args.mode == "web":
        from .web import launch_web_ui

        launch_web_ui(
            config=cfg,
            white_spec=args.white,
            black_spec=args.black,
            host=args.host,
            port=args.port,
            auto_start=True,
        )
        return

    if args.mode == "tournament":
        tracker = run_tournament(
            agent_specs=args.agents,
            base_config=cfg,
            rounds=args.rounds,
            verbose=not args.quiet,
            save_json_path=args.elo_out,
            anchor_spec=args.anchor,
            anchor_elo=args.anchor_elo,
            workers=args.workers,
        )
        print("\n" + tracker.format_leaderboard())
        return

    w_agent = make_agent(args.white, seed=args.seed)
    b_agent = make_agent(args.black, seed=args.seed + 1)
    result = run_game(
        cfg,
        w_agent,
        b_agent,
        video_path=args.video,
        live_viewer=args.viewer,
        verbose=not args.quiet,
    )
    print("\n" + result.summary_str())
    if args.pgn_out:
        with open(args.pgn_out, "w", encoding="utf-8") as f:
            f.write(result.pgn)
        print(f"Saved PGN to {args.pgn_out}")


if __name__ == "__main__":
    main()
