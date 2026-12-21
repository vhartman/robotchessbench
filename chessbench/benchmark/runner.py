"""Match runner with compute-time accounting, PGN generation, and video export."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import imageio
import numpy as np

from chessbench.agents.base import AsyncAgentExecutor, ChessAgent
from chessbench.chess_core import ChessOutcome
from chessbench.config import Color, GameConfig
from chessbench.env import ChessBenchEnv, make_board


@dataclass
class GameResult:
    """Comprehensive benchmark metrics from a single ChessBench game."""

    outcome: ChessOutcome
    white_name: str
    black_name: str
    moves_uci: List[str]
    final_fen: str
    pgn: str
    sim_duration_sec: float
    wall_duration_sec: float
    realtime_factor: float
    white_time_left_sec: float
    black_time_left_sec: float
    white_illegal_presses: int
    black_illegal_presses: int
    white_compute_sec: float
    black_compute_sec: float
    white_off_turn_violations: int = 0
    black_off_turn_violations: int = 0
    white_pieces_knocked: int = 0
    black_pieces_knocked: int = 0
    move_log: List[Tuple[str, str, float]] = field(default_factory=list)  # (color, uci, move_sim_dur)
    video_path: Optional[str] = None

    @property
    def avg_white_move_sec(self) -> float:
        w = [d for c, _, d in self.move_log if c == Color.WHITE.value]
        return float(np.mean(w)) if w else 0.0

    @property
    def avg_black_move_sec(self) -> float:
        b = [d for c, _, d in self.move_log if c == Color.BLACK.value]
        return float(np.mean(b)) if b else 0.0

    def summary_str(self) -> str:
        lines = [
            f"=== ChessBench Match Result: {self.outcome.result_str} ({self.outcome.reason.value}) ===",
            f"  White: {self.white_name:28s} | Clock left: {self.white_time_left_sec:6.2f}s | Avg move: {self.avg_white_move_sec:5.2f}s | Compute: {self.white_compute_sec:5.2f}s | Bad presses: {self.white_illegal_presses} | Knocks: {self.white_pieces_knocked}",
            f"  Black: {self.black_name:28s} | Clock left: {self.black_time_left_sec:6.2f}s | Avg move: {self.avg_black_move_sec:5.2f}s | Compute: {self.black_compute_sec:5.2f}s | Bad presses: {self.black_illegal_presses} | Knocks: {self.black_pieces_knocked}",
            f"  Plies: {len(self.moves_uci)} | Sim time: {self.sim_duration_sec:.2f}s | Wall time: {self.wall_duration_sec:.2f}s ({self.realtime_factor:.1f}x RT)",
        ]
        if self.moves_uci:
            preview = " ".join(self.moves_uci[:20]) + (" ..." if len(self.moves_uci) > 20 else "")
            lines.append(f"  Moves: {preview}")
        if self.video_path:
            lines.append(f"  Video: {self.video_path}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["result_str"] = self.outcome.result_str
        d["winner"] = self.outcome.winner.value if self.outcome.winner else None
        d["reason"] = self.outcome.reason.value
        return d


def format_pgn(
    white_name: str,
    black_name: str,
    config: GameConfig,
    moves_uci: List[str],
    outcome: ChessOutcome,
) -> str:
    headers = [
        '[Event "ChessBench Robotic Bullet Match"]',
        f'[White "{white_name}"]',
        f'[Black "{black_name}"]',
        f'[TimeControl "{int(config.time_control.base_time_sec)}+{int(config.time_control.increment_sec)}"]',
        f'[Result "{outcome.result_str}"]',
        f'[Termination "{outcome.reason.value}"]',
        f'[PieceStyle "{config.board.piece_style}"]',
        f'[WhiteRobot "{config.white_robot.robot_type}/{config.white_robot.ee_type}"]',
        f'[BlackRobot "{config.black_robot.robot_type}/{config.black_robot.ee_type}"]',
    ]
    if config.starting_fen != "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1":
        headers.append('[SetUp "1"]')
        headers.append(f'[FEN "{config.starting_fen}"]')

    tokens: List[str] = []
    for idx, uci in enumerate(moves_uci):
        if idx % 2 == 0:
            tokens.append(f"{idx // 2 + 1}. {uci}")
        else:
            tokens.append(uci)
    tokens.append(outcome.result_str)
    return "\n".join(headers) + "\n\n" + " ".join(tokens) + "\n"


def save_video_frames(frames: List[np.ndarray], path: str, fps: int = 25) -> str:
    abspath = os.path.abspath(path)
    os.makedirs(os.path.dirname(abspath) or ".", exist_ok=True)
    if abspath.lower().endswith(".gif"):
        imageio.mimsave(abspath, frames, duration=1.0 / max(1, fps), loop=0)
    else:
        try:
            imageio.mimsave(abspath, frames, fps=fps)
        except Exception:
            # Fallback to GIF if system ffmpeg plugin is not installed
            gif_path = os.path.splitext(abspath)[0] + ".gif"
            imageio.mimsave(gif_path, frames, duration=1.0 / max(1, fps), loop=0)
            return gif_path
    return abspath


def run_game(
    config: GameConfig,
    agent_1: ChessAgent,
    agent_2: ChessAgent,
    video_path: Optional[str] = None,
    live_viewer: bool = False,
    verbose: bool = False,
) -> GameResult:
    """Run a full ChessBench game between `agent_1` (White) and `agent_2` (Black)."""
    if video_path is not None:
        config.record_video = True

    env: ChessBenchEnv = make_board(config)
    viewer_ctx = None
    if live_viewer:
        import mujoco.viewer
        viewer_ctx = mujoco.viewer.launch_passive(env.model, env.data)

    w_runner: ChessAgent = agent_1
    b_runner: ChessAgent = agent_2
    if config.compute_time_mode == "realtime_async":
        if not isinstance(w_runner, AsyncAgentExecutor):
            w_runner = AsyncAgentExecutor(agent_1)
        if not isinstance(b_runner, AsyncAgentExecutor):
            b_runner = AsyncAgentExecutor(agent_2)

    w_runner.setup(Color.WHITE, env.get_env_info(Color.WHITE))
    b_runner.setup(Color.BLACK, env.get_env_info(Color.BLACK))

    white_compute_sec = 0.0
    black_compute_sec = 0.0
    move_log: List[Tuple[str, str, float]] = []
    last_turn_switch_sim = 0.0
    wall_start = time.perf_counter()

    try:
        while not env.done:
            step_wall_start = time.perf_counter()
            active = env.chess_state.turn

            # Deliver strictly per-agent observations (supports heterogeneous modalities!)
            w_obs = env.get_player_obs(Color.WHITE)
            b_obs = env.get_player_obs(Color.BLACK)

            t0 = time.perf_counter()
            w_runner.update(w_obs)
            a1 = w_runner.get_action()
            dt_w = time.perf_counter() - t0
            white_compute_sec += dt_w

            t1 = time.perf_counter()
            b_runner.update(b_obs)
            a2 = b_runner.get_action()
            dt_b = time.perf_counter() - t1
            black_compute_sec += dt_b

            # Charge excess synchronous wall-clock thinking time to active player's bullet clock
            if config.compute_time_mode == "charged_sync":
                active_dt = dt_w if active == Color.WHITE else dt_b
                excess = max(0.0, active_dt - config.control_dt)
                if excess > 0.0:
                    env.deduct_compute_time(active, excess)
                    if env.done:
                        break

            res = env.step([a1, a2])

            if res.clock_rejected_reason and verbose:
                print(
                    f"  [sim={env.data.time:6.2f}s] Clock hit REJECTED ({active.value}): {res.clock_rejected_reason}"
                )

            if res.move_committed is not None and res.mover is not None:
                move_dur = max(0.0, float(env.data.time) - last_turn_switch_sim)
                last_turn_switch_sim = float(env.data.time)
                move_log.append((res.mover.value, res.move_committed.uci, move_dur))
                if verbose:
                    print(
                        f"  [ply {len(move_log):3d} | sim={env.data.time:6.2f}s] "
                        f"{res.mover.value:5s} -> {res.move_committed.uci:5s} "
                        f"({move_dur:4.2f}s) | clocks W={env.clocks[Color.WHITE]:5.1f}s B={env.clocks[Color.BLACK]:5.1f}s"
                    )

            if viewer_ctx is not None:
                if not viewer_ctx.is_running():
                    break
                viewer_ctx.sync()

            if config.compute_time_mode == "realtime_async" or viewer_ctx is not None:
                elapsed_step = time.perf_counter() - step_wall_start
                rem = config.control_dt - elapsed_step
                if rem > 0:
                    time.sleep(rem)

        wall_dur = time.perf_counter() - wall_start
        sim_dur = float(env.data.time)
        if env.outcome is None:
            from chessbench.chess_core import TerminationReason
            env.outcome = ChessOutcome(winner=None, reason=TerminationReason.SIM_TIMEOUT)
        moves_uci = [m.uci for m in env.chess_state.move_history]
        pgn = format_pgn(agent_1.name, agent_2.name, config, moves_uci, env.outcome)

        saved_video: Optional[str] = None
        if video_path is not None and env.recorded_frames:
            saved_video = save_video_frames(env.recorded_frames, video_path, fps=config.video_fps)

        return GameResult(
            outcome=env.outcome,
            white_name=agent_1.name,
            black_name=agent_2.name,
            moves_uci=moves_uci,
            final_fen=env.chess_state.to_fen(),
            pgn=pgn,
            sim_duration_sec=sim_dur,
            wall_duration_sec=wall_dur,
            realtime_factor=sim_dur / max(wall_dur, 1e-6),
            white_time_left_sec=max(0.0, env.clocks[Color.WHITE]),
            black_time_left_sec=max(0.0, env.clocks[Color.BLACK]),
            white_illegal_presses=env._illegal_presses[Color.WHITE],
            black_illegal_presses=env._illegal_presses[Color.BLACK],
            white_compute_sec=white_compute_sec,
            black_compute_sec=black_compute_sec,
            white_off_turn_violations=env._off_turn_violations[Color.WHITE],
            black_off_turn_violations=env._off_turn_violations[Color.BLACK],
            white_pieces_knocked=env._pieces_knocked[Color.WHITE],
            black_pieces_knocked=env._pieces_knocked[Color.BLACK],
            move_log=move_log,
            video_path=saved_video,
        )
    finally:
        if viewer_ctx is not None:
            try:
                viewer_ctx.close()
            except Exception:
                pass
        w_runner.close()
        b_runner.close()
        env.close()
