"""Live Lichess/Chess.com-style Web Interface + Multi-Camera MuJoCo Stream for ChessBench."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
from flask import Flask, Response, jsonify, request
import mujoco
import numpy as np

from chessbench.agents import ChessAgent, HumanMagicAgent, make_agent
from chessbench.benchmark.runner import format_pgn
from chessbench.chess_core import ChessOutcome, TerminationReason, parse_square, square_name
from chessbench.config import (
    BoardConfig,
    Color,
    GameConfig,
    ObservationConfig,
    RobotSetupConfig,
    TimeControl,
)
from chessbench.env import ChessBenchEnv, make_board


_PIECE_VAL = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}
_INITIAL_COUNTS = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1}


def _compute_captured_and_material(board_64: List[Optional[str]]) -> Dict[str, Any]:
    w_present = {k: 0 for k in _INITIAL_COUNTS}
    b_present = {k: 0 for k in _INITIAL_COUNTS}
    w_mat = 0
    b_mat = 0
    for ch in board_64:
        if ch is None:
            continue
        up = ch.upper()
        if ch.isupper():
            w_present[up] = w_present.get(up, 0) + 1
            w_mat += _PIECE_VAL[up]
        else:
            b_present[up] = b_present.get(up, 0) + 1
            b_mat += _PIECE_VAL[up]

    # Pieces captured BY White = missing Black pieces (ordered Q, R, B, N, P)
    cap_by_white: List[str] = []
    cap_by_black: List[str] = []
    for p in ("Q", "R", "B", "N", "P"):
        missing_b = max(0, _INITIAL_COUNTS[p] - b_present.get(p, 0))
        cap_by_white.extend([p.lower()] * missing_b)
        missing_w = max(0, _INITIAL_COUNTS[p] - w_present.get(p, 0))
        cap_by_black.extend([p] * missing_w)

    return {
        "captured_by_white": cap_by_white,
        "captured_by_black": cap_by_black,
        "material_diff_white": w_mat - b_mat,
    }


class ChessWebServer:
    """Thread-safe live MuJoCo match controller and frame/state streamer."""

    CAMERAS = ("broadcast", "overhead", "white_wrist", "black_wrist", "white_view", "black_view")

    def __init__(self, initial_config: Optional[GameConfig] = None, white_spec: str = "apex", black_spec: str = "apex") -> None:
        self._lock = threading.Lock()
        self.config = initial_config or GameConfig(
            time_control=TimeControl(30.0, 0.0),
            white_robot=RobotSetupConfig(robot_type="fanuc", ee_type="robotiq"),
            black_robot=RobotSetupConfig(robot_type="openarm", ee_type="finray"),
            off_turn_mode="safe_zone",
            max_half_moves=120,
        )
        self.white_spec = white_spec
        self.black_spec = black_spec
        self.active_camera = "broadcast"
        self.speed_mult: float = 1.0  # 0.25, 0.5, 1.0, 2.0, or 0.0 for uncapped max speed
        self.status: str = "paused"   # 'running' | 'paused' | 'finished'

        self._env: Optional[ChessBenchEnv] = None
        self._w_agent: Optional[ChessAgent] = None
        self._b_agent: Optional[ChessAgent] = None
        self._move_log: List[Dict[str, Any]] = []
        self._last_turn_sim: float = 0.0
        self._rtf_ema: float = 1.0
        self._latest_jpeg: bytes = b""
        self._latest_state: Dict[str, Any] = {}
        self._frame_seq: int = 0
        self._pub_lock = threading.Lock()
        self._frame_cond = threading.Condition(self._pub_lock)
        self._cached_legal_fen: str = ""
        self._cached_legal_uci: List[str] = []
        self._last_render_wall: float = 0.0
        self._step_once: bool = False
        self._needs_reset: bool = True
        self._reset_auto_start: bool = False
        self._needs_render: bool = False
        self._pending_knock: Optional[Tuple[bool, Optional[int]]] = None  # (active, target_sq_or_None)
        self._last_knock_msg: str = ""
        self._knock_seq: int = 0
        self._rng = np.random.default_rng()
        self._sync_cond = threading.Condition(self._lock)

        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()
        # Wait for worker thread (owner of OpenGL/EGL context!) to finish initial scene setup
        with self._sync_cond:
            self._sync_cond.wait_for(lambda: not self._needs_reset, timeout=10.0)

    def _publish(self, jpeg: Optional[bytes] = None, state: Optional[Dict[str, Any]] = None) -> None:
        """Atomically publish rendered JPEG & state snapshot and wake MJPEG stream listeners (< 5 us)."""
        with self._frame_cond:
            if jpeg is not None:
                self._latest_jpeg = jpeg
                self._frame_seq += 1
            if state is not None:
                self._latest_state = state
            if jpeg is not None:
                self._frame_cond.notify_all()

    def _encode_camera_worker(self, cam_name: str) -> bytes:
        assert self._env is not None
        rgb = self._env.render_camera(cam_name, size=(480, 640))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes() if ok else b""

    def _build_state_snapshot_worker(self, pieces_override: Optional[Any] = None) -> Dict[str, Any]:
        assert self._env is not None
        env = self._env
        cs = env.chess_state
        board_list = list(cs.board)
        cap_info = _compute_captured_and_material(board_list)

        last_mv = None
        if cs.move_history:
            lm = cs.move_history[-1]
            last_mv = {"from": lm.from_sq, "to": lm.to_sq, "uci": lm.uci}

        in_chk = False
        chk_sq = None
        try:
            in_chk = cs.in_check(cs.turn)
            if in_chk:
                chk_sq = cs.king_square(cs.turn)
        except Exception:
            pass

        # Reuse piece states already extracted during the step (avoids redundant 3rd MuJoCo scan!)
        p_states = pieces_override if pieces_override is not None else env.validator.extract_piece_states(env.data)
        phys_dots = []
        displaced_names = []
        half_grid = env.scene.geometry.playing_half_width
        for ps in p_states:
            if ps.is_off_board:
                continue
            # Normalized [0..1] across 8x8 board (x: a..h -> 0..1, y: rank 1..8 -> 0..1)
            nx = (float(ps.pos[0]) + half_grid) / (2.0 * half_grid)
            ny = (float(ps.pos[1]) + half_grid) / (2.0 * half_grid)
            ok_piece = ps.is_upright and (ps.square is not None)
            if not ok_piece:
                displaced_names.append(ps.body_name)
            phys_dots.append({
                "name": ps.body_name,
                "color": ps.color.value,
                "type": ps.piece_type.value,
                "nx": round(nx, 4),
                "ny": round(ny, 4),
                "ok": ok_piece,
                "tilt_deg": round(float(np.degrees(ps.tilt_rad)), 1),
            })

        outcome_dict = None
        if env.done and env.outcome is not None:
            outcome_dict = {
                "result": env.outcome.result_str,
                "winner": env.outcome.winner.value if env.outcome.winner else None,
                "reason": env.outcome.reason.value,
            }

        moves_uci = [m.uci for m in cs.move_history]
        pgn_outcome = env.outcome or ChessOutcome(winner=None, reason=TerminationReason.MAX_MOVES_REACHED)
        w_name = self._w_agent.name if self._w_agent else self.white_spec
        b_name = self._b_agent.name if self._b_agent else self.black_spec
        pgn = format_pgn(w_name, b_name, self.config, moves_uci, pgn_outcome) if moves_uci else ""

        w_is_human = isinstance(self._w_agent, HumanMagicAgent)
        b_is_human = isinstance(self._b_agent, HumanMagicAgent)
        w_pending = self._w_agent.pending_move() if isinstance(self._w_agent, HumanMagicAgent) else None
        b_pending = self._b_agent.pending_move() if isinstance(self._b_agent, HumanMagicAgent) else None
        fen_now = cs.to_fen()
        if env.done:
            legal_uci: List[str] = []
        elif fen_now == self._cached_legal_fen:
            legal_uci = self._cached_legal_uci
        else:
            legal_uci = [m.uci for m in cs.legal_moves()]
            self._cached_legal_fen = fen_now
            self._cached_legal_uci = legal_uci

        return {
            "status": "finished" if env.done else self.status,
            "sim_time": round(float(env.data.time), 2),
            "rtf": round(self._rtf_ema, 2),
            "speed_mult": self.speed_mult,
            "camera": self.active_camera,
            "fen": fen_now,
            "board": board_list,
            "legal_moves_uci": legal_uci,
            "turn": cs.turn.value,
            "in_check": in_chk,
            "check_square": chk_sq,
            "last_move": last_mv,
            "white_clock": round(max(0.0, env.clocks[Color.WHITE]), 2),
            "black_clock": round(max(0.0, env.clocks[Color.BLACK]), 2),
            "white_spec": self.white_spec,
            "black_spec": self.black_spec,
            "white_name": w_name,
            "black_name": b_name,
            "human_white": w_is_human,
            "human_black": b_is_human,
            "pending_white": w_pending,
            "pending_black": b_pending,
            "white_robot": (
                "human / magic_move"
                if not self.config.white_robot.enabled
                else f"{self.config.white_robot.robot_type} / {self.config.white_robot.ee_type}"
            ),
            "black_robot": (
                "human / magic_move"
                if not self.config.black_robot.enabled
                else f"{self.config.black_robot.robot_type} / {self.config.black_robot.ee_type}"
            ),
            "pieces_style": self.config.board.piece_style,
            "off_turn_mode": self.config.effective_off_turn_mode,
            "time_control": f"{int(self.config.time_control.base_time_sec)}+{int(self.config.time_control.increment_sec)}",
            "white_illegal_presses": env._illegal_presses[Color.WHITE],
            "black_illegal_presses": env._illegal_presses[Color.BLACK],
            "white_off_turn_violations": env._off_turn_violations[Color.WHITE],
            "black_off_turn_violations": env._off_turn_violations[Color.BLACK],
            "last_rejection": env._last_rejection_reason,
            "last_knock": self._last_knock_msg,
            "knock_seq": self._knock_seq,
            "move_log": list(self._move_log),
            "physical_pieces": phys_dots,
            "displaced_count": len(displaced_names),
            "outcome": outcome_dict,
            "pgn": pgn,
            **cap_info,
        }

    def _close_current_locked(self) -> None:
        if self._w_agent is not None:
            try:
                self._w_agent.close()
            except Exception:
                pass
            self._w_agent = None
        if self._b_agent is not None:
            try:
                self._b_agent.close()
            except Exception:
                pass
            self._b_agent = None
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

    def _reset_session_locked(self, auto_start: bool = False) -> None:
        self._close_current_locked()
        w_low = self.white_spec.strip().lower()
        b_low = self.black_spec.strip().lower()
        w_no_arm = w_low.startswith("human") or w_low.startswith("magic")
        b_no_arm = b_low.startswith("human") or b_low.startswith("magic")
        self.config.white_robot.enabled = not w_no_arm
        self.config.black_robot.enabled = not b_no_arm
        self.config.allow_magic_white = True
        self.config.allow_magic_black = True
        w_needs_px = w_low.split(":", 1)[0] in ("apex_rgbd", "vlm_move", "vlm_ee") or (w_low.startswith("apex:") and "obs=rgbd" in w_low)
        b_needs_px = b_low.split(":", 1)[0] in ("apex_rgbd", "vlm_move", "vlm_ee") or (b_low.startswith("apex:") and "obs=rgbd" in b_low)
        if w_needs_px:
            self.config.white_obs = ObservationConfig(
                mode="pixels", cameras=("overhead", "wrist"), image_size=(256, 256), include_depth=True
            )
        else:
            self.config.white_obs = ObservationConfig(mode="privileged")
        if b_needs_px:
            self.config.black_obs = ObservationConfig(
                mode="pixels", cameras=("overhead", "wrist"), image_size=(256, 256), include_depth=True
            )
        else:
            self.config.black_obs = ObservationConfig(mode="privileged")
        self._env = make_board(self.config)
        self._w_agent = make_agent(self.white_spec, seed=self.config.seed)
        self._b_agent = make_agent(self.black_spec, seed=self.config.seed + 1)
        self._w_agent.setup(Color.WHITE, self._env.get_env_info(Color.WHITE))
        self._b_agent.setup(Color.BLACK, self._env.get_env_info(Color.BLACK))
        self._move_log.clear()
        self._cached_legal_fen = ""
        self._cached_legal_uci = []
        self._last_turn_sim = 0.0
        self._last_knock_msg = ""
        self._pending_knock = None
        self.status = "running" if auto_start else "paused"
        jpg = self._encode_camera_worker(self.active_camera)
        st = self._build_state_snapshot_worker()
        self._publish(jpeg=jpg, state=st)

    def configure_and_start(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self.white_spec = str(params.get("white_agent", self.white_spec))
            self.black_spec = str(params.get("black_agent", self.black_spec))
            tc_str = str(params.get("time_control", "30+0"))
            pstyle = str(params.get("pieces", self.config.board.piece_style))
            rw = str(params.get("white_robot", self.config.white_robot.robot_type))
            rb = str(params.get("black_robot", self.config.black_robot.robot_type))
            ew = str(params.get("white_ee", self.config.white_robot.ee_type))
            eb = str(params.get("black_ee", self.config.black_robot.ee_type))
            off_mode = str(params.get("off_turn_mode", self.config.effective_off_turn_mode))
            if "speed_mult" in params:
                self.speed_mult = float(params["speed_mult"])

            self.config = GameConfig(
                time_control=TimeControl.from_string(tc_str),
                board=BoardConfig(piece_style=pstyle),  # type: ignore[arg-type]
                white_robot=RobotSetupConfig(robot_type=rw, ee_type=ew),  # type: ignore[arg-type]
                black_robot=RobotSetupConfig(robot_type=rb, ee_type=eb),  # type: ignore[arg-type]
                white_obs=ObservationConfig(mode="privileged"),
                black_obs=ObservationConfig(mode="privileged"),
                off_turn_mode=off_mode,  # type: ignore[arg-type]
                max_half_moves=int(params.get("max_plies", 120)),
                seed=int(params.get("seed", 0)),
            )
            auto_run = bool(params.get("auto_start", True))
            self._needs_reset = True
            self._reset_auto_start = auto_run
            self._sync_cond.notify_all()
            self._sync_cond.wait_for(lambda: not self._needs_reset, timeout=10.0)
            return self.get_state()

    def submit_human_move(self, color_str: str, uci: Optional[str]) -> Dict[str, Any]:
        """Queue or cancel an interactive human move from the Web UI."""
        with self._sync_cond:
            c = color_str.strip().lower()
            ag = self._w_agent if c == "white" else (self._b_agent if c == "black" else None)
            if isinstance(ag, HumanMagicAgent):
                ag.submit_move(uci)
                if uci and self.status == "paused" and self._env is not None and not self._env.done:
                    self.status = "running"
            self._needs_render = True
            self._sync_cond.notify_all()
        return self.get_state()

    def knock_piece(self, square: Optional[Any] = None) -> Dict[str, Any]:
        """Apply a realistic physical knockover impulse to an active standing piece in MuJoCo."""
        target_sq: Optional[int] = None
        if isinstance(square, int) and 0 <= square < 64:
            target_sq = square
        elif isinstance(square, str) and len(square.strip()) == 2:
            try:
                target_sq = parse_square(square.strip().lower())
            except Exception:
                target_sq = None
        with self._sync_cond:
            self._pending_knock = (True, target_sq)
            self._needs_render = True
            self._sync_cond.notify_all()
            self._sync_cond.wait_for(lambda: self._pending_knock is None, timeout=2.0)
        return self.get_state()

    def _apply_knock_worker(self, target_sq: Optional[int]) -> None:
        assert self._env is not None
        env = self._env
        p_states = env.validator.extract_piece_states(env.data)
        by_body = {p.body_name: p for p in env.scene.pieces}
        candidates = [
            ps for ps in p_states
            if not ps.is_off_board and ps.square is not None and np.degrees(ps.tilt_rad) < 22.0
        ]
        if not candidates:
            self._last_knock_msg = "No upright piece available to knock over."
            self._knock_seq += 1
            return

        chosen = None
        if target_sq is not None:
            for ps in candidates:
                if ps.square == target_sq:
                    chosen = ps
                    break
        if chosen is None:
            # Prefer active pieces near the center with light randomness (matching web_demo)
            candidates.sort(
                key=lambda ps: (
                    abs((ps.square % 8) - 3.5)
                    + abs((ps.square // 8) - 3.5)
                    + float(self._rng.uniform(-1.5, 1.5))
                )
            )
            chosen = candidates[0]

        inst = by_body.get(chosen.body_name)
        if inst is None:
            return
        jnt_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, inst.joint_name)
        if jnt_id < 0:
            return
        qpos_adr = int(env.model.jnt_qposadr[jnt_id])
        dof = int(env.model.jnt_dofadr[jnt_id])
        angle = float(self._rng.uniform(0.0, 2.0 * np.pi))
        tilt_ax_x = -float(np.sin(angle))
        tilt_ax_y = float(np.cos(angle))
        half_tilt = float(np.radians(34.0) * 0.5)
        tw = float(np.cos(half_tilt))
        tx = tilt_ax_x * float(np.sin(half_tilt))
        ty = tilt_ax_y * float(np.sin(half_tilt))

        qw, qx, qy, qz = [float(env.data.qpos[qpos_adr + i]) for i in range(3, 7)]
        nw = tw * qw - tx * qx - ty * qy
        nx = tw * qx + tx * qw + ty * qz
        ny = tw * qy - tx * qz + ty * qw
        nz = tw * qz + tx * qy - ty * qx
        nrm = float(np.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)) or 1.0
        env.data.qpos[qpos_adr + 2] += 0.008
        env.data.qpos[qpos_adr + 3] = nw / nrm
        env.data.qpos[qpos_adr + 4] = nx / nrm
        env.data.qpos[qpos_adr + 5] = ny / nrm
        env.data.qpos[qpos_adr + 6] = nz / nrm

        v_lin = 0.28
        v_ang = 26.0
        env.data.qvel[dof + 0] = np.cos(angle) * v_lin
        env.data.qvel[dof + 1] = np.sin(angle) * v_lin
        env.data.qvel[dof + 2] = 0.12
        env.data.qvel[dof + 3] = tilt_ax_x * v_ang
        env.data.qvel[dof + 4] = tilt_ax_y * v_ang
        env.data.qvel[dof + 5] = float(self._rng.uniform(-1.5, 1.5))
        mujoco.mj_forward(env.model, env.data)
        sq_str = square_name(chosen.square) if chosen.square is not None else "?"
        self._last_knock_msg = f"Knocked {chosen.color.value.capitalize()} {chosen.piece_type.value} on {sq_str}!"
        self._knock_seq += 1

    def control(self, cmd: str, value: Optional[Any] = None) -> Dict[str, Any]:
        with self._sync_cond:
            if cmd == "pause":
                if self.status == "running":
                    self.status = "paused"
            elif cmd == "resume":
                if self._env is not None and not self._env.done:
                    self.status = "running"
            elif cmd == "step":
                self.status = "paused"
                self._step_once = True
            elif cmd == "reset":
                self._needs_reset = True
                self._reset_auto_start = False
                self._sync_cond.notify_all()
                self._sync_cond.wait_for(lambda: not self._needs_reset, timeout=10.0)
                return self.get_state()
            elif cmd == "speed" and value is not None:
                self.speed_mult = float(value)
            elif cmd == "camera" and value in self.CAMERAS:
                self.active_camera = str(value)
                self._needs_render = True
                self._sync_cond.notify_all()
                self._sync_cond.wait_for(lambda: not self._needs_render, timeout=2.0)
                return self.get_state()
            cur_status = self.status
            cur_speed = self.speed_mult
            cur_cam = self.active_camera
            self._sync_cond.notify_all()
        with self._pub_lock:
            if self._latest_state:
                updated = dict(self._latest_state)
                if updated.get("status") != "finished":
                    updated["status"] = cur_status
                updated["speed_mult"] = cur_speed
                updated["camera"] = cur_cam
                self._latest_state = updated
            return self._latest_state

    def get_state(self) -> Dict[str, Any]:
        with self._pub_lock:
            return self._latest_state

    def get_jpeg(self) -> bytes:
        with self._pub_lock:
            return self._latest_jpeg

    def wait_next_jpeg(self, last_seq: int, timeout: float = 0.35) -> Tuple[int, bytes]:
        """Event-driven wait for the next newly rendered JPEG frame (zero polling jitter)."""
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def _loop(self) -> None:
        render_interval = 1.0 / 30.0  # Smooth 30 FPS event-driven web stream
        next_tick_wall = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                t_wall_0 = time.perf_counter()
                did_step = False
                do_render = False
                active_cam = "broadcast"

                with self._sync_cond:
                    if self._needs_reset:
                        self._reset_session_locked(auto_start=self._reset_auto_start)
                        self._needs_reset = False
                        self._needs_render = False
                        self._sync_cond.notify_all()
                        next_tick_wall = time.perf_counter()

                    do_render = self._needs_render
                    pending_knock = self._pending_knock
                    active_cam = self.active_camera
                    env = self._env
                    w_ag = self._w_agent
                    b_ag = self._b_agent
                    should_run = (
                        env is not None
                        and w_ag is not None
                        and b_ag is not None
                        and not env.done
                        and (self.status == "running" or self._step_once)
                    )
                    self._step_once = False
                    cur_speed = self.speed_mult
                    ctrl_dt = self.config.control_dt

                if pending_knock is not None and env is not None:
                    self._apply_knock_worker(pending_knock[1])
                    do_render = True

                if do_render and env is not None:
                    jpg = self._encode_camera_worker(active_cam)
                    st = self._build_state_snapshot_worker()
                    self._publish(jpeg=jpg, state=st)
                    self._last_render_wall = time.perf_counter()
                    with self._sync_cond:
                        self._needs_render = False
                        if pending_knock is not None:
                            self._pending_knock = None
                        self._sync_cond.notify_all()

                if should_run and env is not None and w_ag is not None and b_ag is not None:
                    did_step = True
                    w_obs = env.get_player_obs(Color.WHITE)
                    b_obs = env.get_player_obs(Color.BLACK)
                    w_ag.update(w_obs)
                    b_ag.update(b_obs)
                    res = env.step([w_ag.get_action(), b_ag.get_action()])

                    flush_now = env.done or (res.move_committed is not None) or (res.clock_rejected_reason is not None)
                    if res.move_committed is not None and res.mover is not None:
                        dur = float(env.data.time) - self._last_turn_sim
                        self._last_turn_sim = float(env.data.time)
                        self._move_log.append({
                            "ply": len(self._move_log) + 1,
                            "color": res.mover.value,
                            "uci": res.move_committed.uci,
                            "dur": round(dur, 2),
                        })

                    if env.done:
                        with self._sync_cond:
                            self.status = "finished"

                    now_w = time.perf_counter()
                    if flush_now or (now_w - self._last_render_wall) >= render_interval:
                        self._last_render_wall = now_w
                        with self._sync_cond:
                            active_cam = self.active_camera
                        jpg = self._encode_camera_worker(active_cam)
                        # After a committed move/rejection, extract fresh post-step states; otherwise reuse w_obs!
                        reuse_pieces = (
                            None
                            if flush_now
                            else (w_obs.privileged.pieces if w_obs.privileged is not None else None)
                        )
                        st = self._build_state_snapshot_worker(pieces_override=reuse_pieces)
                        self._publish(jpeg=jpg, state=st)

                if not did_step:
                    time.sleep(0.012)
                    next_tick_wall = time.perf_counter()
                    continue

                now_end = time.perf_counter()
                elapsed = now_end - t_wall_0
                if cur_speed > 0.0:
                    target_wall = ctrl_dt / cur_speed
                    next_tick_wall += target_wall
                    # Clamp pacing debt so a heavy turn-planning tick never causes a stutter-burst afterward
                    if next_tick_wall < now_end - target_wall:
                        next_tick_wall = now_end
                    sleep_s = next_tick_wall - now_end
                    if sleep_s > 0.001:
                        time.sleep(sleep_s)
                        elapsed = time.perf_counter() - t_wall_0
                inst_rtf = ctrl_dt / max(elapsed, 1e-5)
                self._rtf_ema = 0.9 * self._rtf_ema + 0.1 * inst_rtf
        finally:
            with self._sync_cond:
                self._close_current_locked()
            with self._frame_cond:
                self._frame_cond.notify_all()

    def close(self) -> None:
        self._stop_event.set()
        with self._sync_cond:
            self._sync_cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ChessBench — Robotic Bullet Chess</title>
<style>
  :root {
    --bg: #14161a;
    --panel: #1e2128;
    --panel-2: #262a33;
    --border: #323744;
    --text: #e8ecf2;
    --muted: #939ba8;
    --accent: #3b82f6;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
    --sq-light: #f0d9b5;
    --sq-dark: #b58863;
    --sq-last-light: #cdd26a;
    --sq-last-dark: #aaa23a;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    overflow-x: hidden;
  }
  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 10px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 1.1rem;
    letter-spacing: -0.02em;
  }
  .badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    text-transform: uppercase;
  }
  .badge.live { color: var(--green); border-color: rgba(34,197,94,0.4); }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  select, input, button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.82rem;
    cursor: pointer;
  }
  button:hover { border-color: #4f576a; background: #2d323d; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.primary:hover { background: #2563eb; }
  button.warn { background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.55); color: #fcd34d; font-weight: 600; }
  button.warn:hover { background: rgba(245, 158, 11, 0.28); border-color: var(--amber); }
  button.active-pill { background: #2e3b55; border-color: var(--accent); color: #93c5fd; font-weight: 600; }

  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1.22fr) minmax(300px, 440px) minmax(265px, 330px);
    gap: 14px;
    padding: 14px 16px;
    max-width: 1640px;
    width: 100%;
    margin: 0 auto;
    align-items: start;
  }
  main > * { min-width: 0; }
  @media (max-width: 1180px) {
    main { grid-template-columns: minmax(0, 1.15fr) minmax(300px, 1fr); }
    .side-col { grid-column: 1 / -1; }
  }
  @media (max-width: 820px) {
    main { grid-template-columns: minmax(0, 1fr); }
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
  }
  .card-header {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.84rem;
    font-weight: 600;
  }
  .video-wrap {
    position: relative;
    background: #0b0c0f;
    aspect-ratio: 4 / 3;
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .video-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }
  .video-overlay-bar {
    padding: 10px 14px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    border-top: 1px solid var(--border);
    font-size: 0.8rem;
    color: var(--muted);
  }
  .pill-group { display: flex; flex-wrap: wrap; gap: 4px; }
  .pill-group button { padding: 4px 8px; font-size: 0.76rem; }

  /* Lichess / Chess.com Center Board Column */
  .board-column {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .player-bar {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    height: 84px;
    min-height: 84px;
    max-height: 84px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .player-bar.active-turn {
    border-color: var(--green);
    box-shadow: 0 0 0 1px rgba(34, 197, 94, 0.35);
  }
  .player-info { display: flex; flex-direction: column; gap: 3px; min-width: 0; flex: 1; overflow: hidden; }
  .player-title { display: flex; align-items: center; gap: 7px; font-weight: 700; font-size: 0.93rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .player-title span:last-child { overflow: hidden; text-overflow: ellipsis; }
  .color-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; border: 1px solid #666; flex-shrink: 0; }
  .color-dot.white { background: #f3f0e6; }
  .color-dot.black { background: #23262d; border-color: #888; }
  .robot-sub { font-size: 0.74rem; color: var(--muted); font-family: monospace; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .captured-row { font-size: 0.82rem; height: 18px; line-height: 18px; color: #cbd5e1; letter-spacing: -1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .mat-plus { font-size: 0.74rem; color: var(--green); font-weight: 700; margin-left: 5px; letter-spacing: 0; }

  .clock-box {
    flex-shrink: 0;
    font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
    font-size: 1.65rem;
    font-weight: 700;
    padding: 6px 14px;
    border-radius: 8px;
    background: #131519;
    border: 1px solid var(--border);
    min-width: 118px;
    text-align: right;
    letter-spacing: 0.02em;
  }
  .clock-box.running { background: #14291d; color: #4ade80; border-color: #22c55e; }
  .clock-box.low-time { background: #331515; color: #f87171; border-color: #ef4444; }

  .board-frame {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 8px;
    overflow: hidden;
    border: 3px solid #3a2b1f;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
  .chess-grid {
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    grid-template-rows: repeat(8, 1fr);
    width: 100%;
    height: 100%;
    user-select: none;
  }
  .sq {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .sq.light { background: var(--sq-light); }
  .sq.dark { background: var(--sq-dark); }
  .sq.light.last-mv { background: var(--sq-last-light); }
  .sq.dark.last-mv { background: var(--sq-last-dark); }
  .sq.in-check {
    background: radial-gradient(circle, rgba(239,68,68,0.92) 0%, rgba(185,28,28,0.55) 55%, transparent 90%);
  }
  .sq.selected {
    background: #648f47 !important;
    box-shadow: inset 0 0 0 3px rgba(255,255,255,0.45);
  }
  .sq.premove {
    background: #3b6ea8 !important;
    box-shadow: inset 0 0 0 2px rgba(147,197,253,0.75);
  }
  .sq.interactive { cursor: pointer; }
  .legal-dot {
    position: absolute;
    width: 28%; height: 28%;
    border-radius: 50%;
    background: rgba(20, 83, 45, 0.42);
    pointer-events: none;
  }
  .legal-ring {
    position: absolute;
    inset: 6%;
    border-radius: 50%;
    border: 4px solid rgba(20, 83, 45, 0.48);
    pointer-events: none;
  }
  .board-status-strip {
    height: 36px;
    min-height: 36px;
    max-height: 36px;
    padding: 0 12px;
    border-radius: 8px;
    font-size: 0.79rem;
    font-weight: 500;
    display: flex;
    align-items: center;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .board-status-strip span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    width: 100%;
  }
  .board-status-strip.human {
    background: rgba(34, 197, 94, 0.12);
    border-color: rgba(34, 197, 94, 0.42);
    color: #bbf7d0;
  }
  .board-status-strip.outcome {
    background: rgba(59, 130, 246, 0.16);
    border-color: rgba(59, 130, 246, 0.5);
    color: #bfdbfe;
    font-weight: 700;
    text-align: center;
  }
  .board-status-strip.warn {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.55);
    color: #fde68a;
  }
  .board-status-strip.alert {
    background: rgba(239, 68, 68, 0.14);
    border-color: rgba(239, 68, 68, 0.5);
    color: #fca5a5;
  }
  .promo-modal {
    position: absolute;
    inset: 0;
    background: rgba(12, 14, 18, 0.76);
    display: none;
    align-items: center;
    justify-content: center;
    gap: 10px;
    z-index: 20;
  }
  .promo-btn {
    width: 58px; height: 58px;
    border-radius: 10px;
    background: var(--sq-light);
    border: 2px solid var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 6px;
  }
  .promo-btn:hover { transform: scale(1.07); background: #fff; }
  .coord-rank {
    position: absolute; top: 2px; left: 4px;
    font-size: 0.65rem; font-weight: 700; opacity: 0.78;
  }
  .coord-file {
    position: absolute; bottom: 1px; right: 4px;
    font-size: 0.65rem; font-weight: 700; opacity: 0.78;
  }
  .sq.light .coord-rank, .sq.light .coord-file { color: var(--sq-dark); }
  .sq.dark .coord-rank, .sq.dark .coord-file { color: var(--sq-light); }
  .piece-svg { width: 84%; height: 84%; filter: drop-shadow(0 2px 2px rgba(0,0,0,0.28)); }

  .phys-layer {
    position: absolute; inset: 0; pointer-events: none;
  }
  .phys-dot {
    position: absolute;
    width: 8px; height: 8px;
    margin-left: -4px; margin-top: -4px;
    border-radius: 50%;
    border: 1.5px solid #000;
  }
  .phys-dot.ok { background: #22c55e; }
  .phys-dot.bad { background: #ef4444; width: 12px; height: 12px; margin-left: -6px; margin-top: -6px; }

  .alert-banner {
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.5);
    color: #fca5a5;
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 0.8rem;
    display: none;
  }
  .outcome-banner {
    background: rgba(59, 130, 246, 0.16);
    border: 1px solid rgba(59, 130, 246, 0.5);
    color: #bfdbfe;
    padding: 10px 14px;
    border-radius: 8px;
    font-weight: 700;
    text-align: center;
    display: none;
  }

  /* Right sidebar: Setup & Move List */
  .side-col { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
  .config-grid {
    padding: 12px 14px;
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 8px;
    font-size: 0.78rem;
  }
  .config-grid label { display: flex; flex-direction: column; gap: 3px; color: var(--muted); min-width: 0; }
  .config-grid select, .config-grid input, .config-grid button {
    width: 100%;
    min-width: 0;
    max-width: 100%;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .config-grid .full { grid-column: 1 / -1; }
  .move-list {
    max-height: 310px;
    overflow-y: auto;
    font-family: "JetBrains Mono", monospace;
    font-size: 0.8rem;
  }
  .move-row {
    display: grid;
    grid-template-columns: 38px 1fr 1fr;
    padding: 5px 14px;
    border-bottom: 1px solid rgba(255,255,255,0.04);
  }
  .move-row:nth-child(even) { background: rgba(255,255,255,0.02); }
  .move-num { color: var(--muted); }
  .mv-dur { color: var(--muted); font-size: 0.72rem; margin-left: 4px; }
  .stats-box {
    padding: 10px 14px;
    font-size: 0.78rem;
    color: var(--muted);
    display: flex;
    flex-direction: column;
    gap: 5px;
    border-top: 1px solid var(--border);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>♟️ ChessBench</span>
    <span class="badge live" id="statusBadge">PAUSED</span>
    <span class="badge" id="rtfBadge">1.0x RT</span>
  </div>
  <div class="toolbar">
    <button id="btnPlayPause" class="primary" onclick="togglePlayPause()">▶ Start / Resume</button>
    <button onclick="sendControl('step')">⏭ Step</button>
    <button onclick="sendControl('reset')">↺ Reset</button>
    <button class="warn" onclick="knockPiece()" title="Apply a physical knockover impulse to a standing piece (or Shift+Click any piece on the 2D board)">💥 Knock Piece</button>
    <button onclick="flipBoard()">⇅ Flip Board</button>
    <button id="btnPhysOverlay" onclick="togglePhysOverlay()">◎ Physical XY Dots</button>
  </div>
</header>

<main>
  <!-- Left: Live 3D MuJoCo Camera Feed -->
  <section class="card">
    <div class="card-header">
      <span>MuJoCo Live Robot Stream</span>
      <div class="pill-group" id="camButtons">
        <button onclick="setCam('broadcast')" data-cam="broadcast" class="active-pill">Broadcast</button>
        <button onclick="setCam('overhead')" data-cam="overhead">Overhead</button>
        <button onclick="setCam('white_wrist')" data-cam="white_wrist">W-Wrist</button>
        <button onclick="setCam('black_wrist')" data-cam="black_wrist">B-Wrist</button>
        <button onclick="setCam('white_view')" data-cam="white_view">W-Side</button>
        <button onclick="setCam('black_view')" data-cam="black_view">B-Side</button>
      </div>
    </div>
    <div class="video-wrap">
      <img id="mjpegImg" src="/api/stream.mjpg" alt="MuJoCo Live Stream" />
    </div>
    <div class="video-overlay-bar">
      <span>Playback Speed (Slow-Mo / Real-Time):</span>
      <div class="pill-group" id="speedButtons">
        <button onclick="setSpeed(0.25)" data-spd="0.25">0.25x</button>
        <button onclick="setSpeed(0.5)" data-spd="0.5">0.5x</button>
        <button onclick="setSpeed(1.0)" data-spd="1" class="active-pill">1.0x</button>
        <button onclick="setSpeed(2.0)" data-spd="2">2.0x</button>
        <button onclick="setSpeed(0.0)" data-spd="0">Max</button>
      </div>
    </div>
  </section>

  <!-- Center: Typical Lichess / Chess.com 2D Board & Clocks (Fixed-Height Top Elements = Zero Layout Shift!) -->
  <section class="board-column">
    <div id="boardStatusStrip" class="board-status-strip"><span id="boardStatusText">Ready — click Start or select Human to play</span></div>

    <!-- Top Player Bar -->
    <div id="topPlayerBar" class="player-bar">
      <div class="player-info">
        <div class="player-title">
          <span id="topDot" class="color-dot black"></span>
          <span id="topName">ApexBulletAgent</span>
        </div>
        <div class="robot-sub" id="topRobot">openarm / finray</div>
        <div class="captured-row"><span id="topCaptured"></span><span id="topMat" class="mat-plus"></span></div>
      </div>
      <div id="topClock" class="clock-box">00:30.0</div>
    </div>

    <!-- 2D Chessboard -->
    <div class="board-frame">
      <div id="chessGrid" class="chess-grid"></div>
      <div id="physLayer" class="phys-layer" style="display:none;"></div>
      <div id="promoModal" class="promo-modal"></div>
    </div>

    <!-- Bottom Player Bar -->
    <div id="botPlayerBar" class="player-bar">
      <div class="player-info">
        <div class="player-title">
          <span id="botDot" class="color-dot white"></span>
          <span id="botName">ApexBulletAgent</span>
        </div>
        <div class="robot-sub" id="botRobot">fanuc / robotiq</div>
        <div class="captured-row"><span id="botCaptured"></span><span id="botMat" class="mat-plus"></span></div>
      </div>
      <div id="botClock" class="clock-box">00:30.0</div>
    </div>

    <div id="alertBanner" class="alert-banner"></div>
  </section>

  <!-- Right: Match Setup & Move List -->
  <section class="side-col">
    <div class="card">
      <div class="card-header"><span>New Match Configuration</span></div>
      <div class="config-grid">
        <label>White Agent
          <select id="cfgWhiteAgent">
            <option value="human">🧑 human (Click/Drag Magic Play)</option>
            <option value="apex" selected>apex (GT Pose + C Bitboard Engine)</option>
            <option value="apex:rl_recover=true">apex_rl (Apex + Contact RL Recovery)</option>
            <option value="apex_noisy">apex_noisy (Noisy GT Pose + Adaptive Grasp)</option>
            <option value="apex_rgbd">apex_rgbd (No-GT RGB-D State Estimator)</option>
            <option value="never_timeout">never_timeout (Clock-Survival Baseline)</option>
            <option value="simple">simple (Naive Pick-and-Place Baseline)</option>
            <option value="magic_1000">magic_1000 (0.0s Heuristic ~1000 Anchor)</option>
            <option value="magic_sf1320">magic_sf1320 (0.0s Stockfish 17 — 1320 ELO)</option>
            <option value="magic_sf1500">magic_sf1500 (0.0s Stockfish 17 — 1500 ELO)</option>
            <option value="magic_sf1800">magic_sf1800 (0.0s Stockfish 17 — 1800 ELO)</option>
            <option value="magic_sf2000">magic_sf2000 (0.0s Stockfish 17 — 2000 ELO)</option>
            <option value="magic_apex">magic_apex (0.0s Pure Gen-3 Brain Oracle)</option>
            <option value="magic:engine=native,delay=0.05">magic (0.0s Native C Engine Oracle)</option>
          </select>
        </label>
        <label>Black Agent
          <select id="cfgBlackAgent">
            <option value="human">🧑 human (Click/Drag Magic Play)</option>
            <option value="apex" selected>apex (GT Pose + C Bitboard Engine)</option>
            <option value="apex:rl_recover=true">apex_rl (Apex + Contact RL Recovery)</option>
            <option value="apex_noisy">apex_noisy (Noisy GT Pose + Adaptive Grasp)</option>
            <option value="apex_rgbd">apex_rgbd (No-GT RGB-D State Estimator)</option>
            <option value="never_timeout">never_timeout (Clock-Survival Baseline)</option>
            <option value="simple">simple (Naive Pick-and-Place Baseline)</option>
            <option value="magic_1000">magic_1000 (0.0s Heuristic ~1000 Anchor)</option>
            <option value="magic_sf1320">magic_sf1320 (0.0s Stockfish 17 — 1320 ELO)</option>
            <option value="magic_sf1500">magic_sf1500 (0.0s Stockfish 17 — 1500 ELO)</option>
            <option value="magic_sf1800">magic_sf1800 (0.0s Stockfish 17 — 1800 ELO)</option>
            <option value="magic_sf2000">magic_sf2000 (0.0s Stockfish 17 — 2000 ELO)</option>
            <option value="magic_apex">magic_apex (0.0s Pure Gen-3 Brain Oracle)</option>
            <option value="magic:engine=native,delay=0.05">magic (0.0s Native C Engine Oracle)</option>
          </select>
        </label>
        <label>White Robot
          <select id="cfgWhiteRobot">
            <option value="fanuc" selected>FANUC LR Mate 200iD (6-DOF)</option>
            <option value="openarm">OpenArm v2 Humanoid (7-DOF)</option>
            <option value="agilus">KUKA Agilus R600 (6-DOF)</option>
            <option value="yaskawa">Yaskawa GP7 (927mm 6-DOF)</option>
            <option value="ur5e">Universal Robots UR5e</option>
            <option value="franka">Franka 7-DOF</option>
            <option value="scara">Yaskawa SG650 (4-DOF SCARA)</option>
          </select>
        </label>
        <label>Black Robot
          <select id="cfgBlackRobot">
            <option value="fanuc">FANUC LR Mate 200iD (6-DOF)</option>
            <option value="openarm" selected>OpenArm v2 Humanoid (7-DOF)</option>
            <option value="agilus">KUKA Agilus R600 (6-DOF)</option>
            <option value="yaskawa">Yaskawa GP7 (927mm 6-DOF)</option>
            <option value="ur5e">Universal Robots UR5e</option>
            <option value="franka">Franka 7-DOF</option>
            <option value="scara">Yaskawa SG650 (4-DOF SCARA)</option>
          </select>
        </label>
        <label>White Gripper
          <select id="cfgWhiteEE">
            <option value="robotiq" selected>Robotiq 2F-85 (Articulated Linkage)</option>
            <option value="finray">FinRay Compliant Adaptive (V-Ribbed)</option>
            <option value="dual_grip">Dual-Grip Human Hand (2-Piece Capture)</option>
            <option value="suction">Vacuum Suction</option>
          </select>
        </label>
        <label>Black Gripper
          <select id="cfgBlackEE">
            <option value="robotiq">Robotiq 2F-85 (Articulated Linkage)</option>
            <option value="finray" selected>FinRay Compliant Adaptive (V-Ribbed)</option>
            <option value="dual_grip">Dual-Grip Human Hand (2-Piece Capture)</option>
            <option value="suction">Vacuum Suction</option>
          </select>
        </label>
        <label>Piece Shapes
          <select id="cfgPieces">
            <option value="cylinder" selected>Cylinder</option>
            <option value="staunton">3D Tournament Staunton (Crowns + Knights)</option>
            <option value="sculpted">Sculpted Axisymmetric</option>
            <option value="box">Box / Cuboid</option>
          </select>
        </label>
        <label>Time Control
          <select id="cfgTC">
            <option value="15+0">15+0 Hyperbullet</option>
            <option value="30+0" selected>30+0 Ultrabullet</option>
            <option value="60+0">60+0 Bullet</option>
            <option value="60+1">60+1 Bullet</option>
            <option value="180+2">3+2 Blitz</option>
            <option value="300+5">5+5 Rapid</option>
            <option value="600+5">10+5 Rapid</option>
            <option value="900+10">15+10 Classical</option>
          </select>
        </label>
        <label class="full">Off-Turn Robot Policy
          <select id="cfgOffTurn">
            <option value="safe_zone" selected>Safe-Zone Pre-Positioning + Pondering</option>
            <option value="locked">Locked (Freeze arm off-turn)</option>
            <option value="unrestricted">Unrestricted Simultaneous (Contact penalty)</option>
          </select>
        </label>
        <button class="primary full" onclick="startNewMatch()">🚀 Launch New Match</button>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <span>Moves & Cycle Times</span>
        <button onclick="copyPGN()" style="padding:3px 8px;font-size:0.73rem;">Copy PGN</button>
      </div>
      <div id="moveList" class="move-list"></div>
      <div id="statsBox" class="stats-box">
        <div>Sim Time: <strong id="stSim">0.00s</strong> | Off-Turn: <strong id="stOffMode">safe_zone</strong></div>
        <div>Rejected Clock Hits: W=<strong id="stBadW">0</strong> B=<strong id="stBadB">0</strong></div>
        <div>Off-Turn Violations: W=<strong id="stVioW">0</strong> B=<strong id="stVioB">0</strong></div>
      </div>
    </div>
  </section>
</main>

<script>
let flipped = false;
let showPhysOverlay = false;
let latestState = null;
let selectedSq = null;
let dragOriginSq = null;
let pendingPromo = null;
let lastBoardSig = "";
let lastSeenKnockSeq = 0;
let knockNoticeUntil = 0;
const FILES_STR = "abcdefgh";

function sqToUci(sq) {
  const f = sq % 8;
  const r = Math.floor(sq / 8);
  return FILES_STR[f] + String(r + 1);
}

function parseUciSquares(uci) {
  if (!uci || uci.length < 4) return null;
  const f1 = FILES_STR.indexOf(uci[0]);
  const r1 = parseInt(uci[1], 10) - 1;
  const f2 = FILES_STR.indexOf(uci[2]);
  const r2 = parseInt(uci[3], 10) - 1;
  if (f1 < 0 || f2 < 0 || r1 < 0 || r1 > 7 || r2 < 0 || r2 > 7) return null;
  return { from: r1 * 8 + f1, to: r2 * 8 + f2 };
}

function activeHumanColor(st) {
  if (!st || st.outcome) return null;
  if (st.human_white && st.human_black) return st.turn;
  if (st.human_white) return "white";
  if (st.human_black) return "black";
  return null;
}

function isHumanPiece(ch, hColor) {
  if (!ch || !hColor) return false;
  return hColor === "white" ? (ch === ch.toUpperCase()) : (ch === ch.toLowerCase());
}

// Clean vector SVG chess pieces (cburnett-style Staunton silhouettes, 100% offline)
function pieceSVG(ch) {
  if (!ch) return "";
  const isW = ch === ch.toUpperCase();
  const fill = isW ? "#ffffff" : "#1b1e24";
  const stroke = isW ? "#181a1f" : "#0b0d11";
  const detail = isW ? "#181a1f" : "#e5e7eb";
  const t = ch.toUpperCase();
  let body = "";
  if (t === "P") {
    body = `<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>${!isW ? '<path d="M13 37.5h19" fill="none" stroke="' + detail + '" stroke-width="1.2" stroke-linecap="round"/>' : ""}`;
  } else if (t === "R") {
    body = `<g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/><path d="M11 14h23" fill="none" stroke="${detail}" stroke-width="1.2"/>${!isW ? '<path d="M14 17h17M14 29.5h17M12.5 32h20M11 36h23" fill="none" stroke="' + detail + '" stroke-width="1.15"/>' : ""}</g>`;
  } else if (t === "N") {
    body = `<g stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="${fill}" stroke="${stroke}" stroke-width="1.65"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.04-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.99-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.99 2.5-3c1 0 1 3 1 3" fill="${fill}" stroke="${stroke}" stroke-width="1.65"/><circle cx="15" cy="15.5" r="1.25" fill="${detail}" stroke="none"/><path d="M9.5 25.5a.9.9 0 1 1-1.3 0 .9.9 0 0 1 1.3 0z" fill="${detail}" stroke="none"/><path d="M24.55 10.4l-.45 1.45.5.15c3.15 1 5.65 2.49 7.9 6.75S35.75 29.06 35.25 39l-.05.5h2.25l.05-.5c.5-10.06-.88-16.85-3.25-21.34-2.37-4.49-5.79-6.64-9.19-7.16l-.51-.1z" fill="${detail}" stroke="none" opacity="${isW ? "0.18" : "0.85"}"/>${!isW ? '<path d="M15 36.5h22" fill="none" stroke="' + detail + '" stroke-width="1.15"/>' : ""}</g>`;
  } else if (t === "B") {
    body = `<g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.35.49-2.32.47-3-.5 1.35-1.46 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none" stroke="${detail}" stroke-width="1.5"/></g>`;
  } else if (t === "Q") {
    body = `<g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.6"/><circle cx="14" cy="9" r="2.6"/><circle cx="22.5" cy="8" r="2.6"/><circle cx="31" cy="9" r="2.6"/><circle cx="39" cy="12" r="2.6"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none" stroke="${detail}" stroke-width="1.35"/>${!isW ? '<path d="M11 38.5a35 35 1 0 0 23 0" fill="none" stroke="' + detail + '" stroke-width="1.2"/>' : ""}</g>`;
  } else if (t === "K") {
    body = `<g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none" stroke="${stroke}" stroke-width="2.1"/>${!isW ? '<path d="M22.5 11.63V6M20 8h5" fill="none" stroke="' + detail + '" stroke-width="1.0"/>' : ""}<path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none" stroke="${detail}" stroke-width="1.35"/></g>`;
  }
  return `<svg class="piece-svg" viewBox="0 0 45 45" aria-hidden="true">${body}</svg>`;
}

const UNICODE_MINI = {
  "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
  "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"
};

function fmtClock(sec) {
  const s = Math.max(0, sec);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10 + 1e-4);
  const mm = String(mins).padStart(2, "0");
  const ss = String(whole).padStart(2, "0");
  return `${mm}:${ss}.${tenths}`;
}

function renderBoard(st) {
  const grid = document.getElementById("chessGrid");
  const hColor = activeHumanColor(st);
  const isMyTurn = hColor && (st.turn === hColor);
  const legalList = isMyTurn ? (st.legal_moves_uci || []) : [];

  // Map legal destinations from `selectedSq` when it's our turn
  const legalDestSet = new Set();
  if (selectedSq !== null && isMyTurn) {
    const srcName = sqToUci(selectedSq);
    for (const u of legalList) {
      if (u.startsWith(srcName)) {
        const parsed = parseUciSquares(u);
        if (parsed) legalDestSet.add(parsed.to);
      }
    }
  }

  const pendUci = hColor === "white" ? st.pending_white : (hColor === "black" ? st.pending_black : null);
  const pendSq = parseUciSquares(pendUci);

  const sig = JSON.stringify([
    st.fen, flipped, selectedSq, pendUci, st.in_check, st.check_square,
    st.last_move ? st.last_move.uci : "", hColor, st.turn
  ]);
  if (sig !== lastBoardSig) {
    lastBoardSig = sig;
    let html = "";
    for (let row = 0; row < 8; row++) {
      const rankIdx = flipped ? row : (7 - row);
      for (let col = 0; col < 8; col++) {
        const fileIdx = flipped ? (7 - col) : col;
        const sq = rankIdx * 8 + fileIdx;
        const isLight = ((fileIdx + rankIdx) % 2) === 1;
        let cls = "sq " + (isLight ? "light" : "dark");
        if (hColor) cls += " interactive";
        if (st.last_move && (st.last_move.from === sq || st.last_move.to === sq)) {
          cls += " last-mv";
        }
        if (pendSq && (pendSq.from === sq || pendSq.to === sq)) {
          cls += " premove";
        }
        if (selectedSq === sq) {
          cls += " selected";
        }
        if (st.in_check && st.check_square === sq) {
          cls += " in-check";
        }
        const ch = st.board[sq];
        let inner = "";
        if (col === 0) inner += `<span class="coord-rank">${rankIdx + 1}</span>`;
        if (row === 7) inner += `<span class="coord-file">${FILES_STR[fileIdx]}</span>`;
        if (ch) inner += pieceSVG(ch);
        if (legalDestSet.has(sq)) {
          inner += ch ? `<span class="legal-ring"></span>` : `<span class="legal-dot"></span>`;
        }
        html += `<div class="${cls}" data-sq="${sq}">${inner}</div>`;
      }
    }
    grid.innerHTML = html;
  }

  const physEl = document.getElementById("physLayer");
  physEl.style.display = showPhysOverlay ? "block" : "none";
  if (showPhysOverlay && st.physical_pieces) {
    let dots = "";
    for (const p of st.physical_pieces) {
      const leftPct = (flipped ? (1.0 - p.nx) : p.nx) * 100.0;
      const topPct = (flipped ? p.ny : (1.0 - p.ny)) * 100.0;
      dots += `<div class="phys-dot ${p.ok ? 'ok' : 'bad'}" style="left:${leftPct}%;top:${topPct}%;" title="${p.name} (tilt ${p.tilt_deg}°)"></div>`;
    }
    physEl.innerHTML = dots;
  }
}

function eventToSquare(ev) {
  const grid = document.getElementById("chessGrid");
  const rect = grid.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const cx = ev.clientX - rect.left;
  const cy = ev.clientY - rect.top;
  if (cx < 0 || cy < 0 || cx >= rect.width || cy >= rect.height) return null;
  const col = Math.min(7, Math.max(0, Math.floor((cx / rect.width) * 8)));
  const row = Math.min(7, Math.max(0, Math.floor((cy / rect.height) * 8)));
  const rankIdx = flipped ? row : (7 - row);
  const fileIdx = flipped ? (7 - col) : col;
  return rankIdx * 8 + fileIdx;
}

async function sendHumanMove(color, uci) {
  selectedSq = null;
  dragOriginSq = null;
  hidePromoModal();
  const r = await fetch("/api/human_move", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({color, uci})
  });
  if (r.ok) applyState(await r.json());
}

function showPromoModal(color, fromSq, toSq) {
  pendingPromo = {color, fromSq, toSq};
  const modal = document.getElementById("promoModal");
  const pieces = color === "white" ? ["Q", "R", "B", "N"] : ["q", "r", "b", "n"];
  modal.innerHTML = pieces.map(p =>
    `<button class="promo-btn" onclick="confirmPromo('${p.toLowerCase()}')">${pieceSVG(p)}</button>`
  ).join("");
  modal.style.display = "flex";
}

function hidePromoModal() {
  pendingPromo = null;
  const modal = document.getElementById("promoModal");
  if (modal) modal.style.display = "none";
}

function confirmPromo(promoChar) {
  if (!pendingPromo) return;
  const uci = sqToUci(pendingPromo.fromSq) + sqToUci(pendingPromo.toSq) + promoChar;
  sendHumanMove(pendingPromo.color, uci);
}

function tryCommitHumanSquares(fromSq, toSq) {
  if (!latestState || fromSq === null || toSq === null || fromSq === toSq) return false;
  const hColor = activeHumanColor(latestState);
  if (!hColor) return false;
  const srcCh = latestState.board[fromSq];
  if (!isHumanPiece(srcCh, hColor)) return false;

  const baseUci = sqToUci(fromSq) + sqToUci(toSq);
  const toRank = Math.floor(toSq / 8);
  const isPawnPromo = (srcCh.toUpperCase() === "P") && ((hColor === "white" && toRank === 7) || (hColor === "black" && toRank === 0));

  if (latestState.turn === hColor) {
    const legals = latestState.legal_moves_uci || [];
    const matching = legals.filter(u => u.startsWith(baseUci));
    if (matching.length === 0) return false;
    if (isPawnPromo && matching.length > 1) {
      showPromoModal(hColor, fromSq, toSq);
      return true;
    }
    sendHumanMove(hColor, matching[0]);
    return true;
  } else {
    // Off-turn Lichess-style pre-move!
    sendHumanMove(hColor, isPawnPromo ? (baseUci + "q") : baseUci);
    return true;
  }
}

function setupBoardInteractions() {
  const grid = document.getElementById("chessGrid");
  grid.addEventListener("pointerdown", (ev) => {
    if (!latestState || pendingPromo) return;
    const sq = eventToSquare(ev);
    if (sq === null) return;
    if (ev.shiftKey) {
      ev.preventDefault();
      knockPiece(sq);
      return;
    }
    const hColor = activeHumanColor(latestState);
    if (!hColor) return;
    ev.preventDefault();

    // If a square is already selected and clicking a target square completes a move, execute immediately!
    if (selectedSq !== null && sq !== selectedSq) {
      if (tryCommitHumanSquares(selectedSq, sq)) return;
    }

    const ch = latestState.board[sq];
    if (isHumanPiece(ch, hColor)) {
      selectedSq = (selectedSq === sq) ? null : sq;
      dragOriginSq = sq;
      renderBoard(latestState);
    } else {
      selectedSq = null;
      dragOriginSq = null;
      // Clicking empty square while pre-move is queued cancels the pre-move
      const pend = hColor === "white" ? latestState.pending_white : latestState.pending_black;
      if (pend) sendHumanMove(hColor, null);
      else renderBoard(latestState);
    }
  });

  window.addEventListener("pointerup", (ev) => {
    if (dragOriginSq === null || !latestState || pendingPromo) return;
    const sq = eventToSquare(ev);
    const origin = dragOriginSq;
    dragOriginSq = null;
    if (sq !== null && sq !== origin) {
      tryCommitHumanSquares(origin, sq);
    }
  });
}

function updatePlayerCard(prefix, color, st) {
  const isW = color === "white";
  const clk = isW ? st.white_clock : st.black_clock;
  const active = (st.status === "running") && (st.turn === color);
  document.getElementById(prefix + "Dot").className = "color-dot " + color;
  document.getElementById(prefix + "Name").textContent = isW ? st.white_name : st.black_name;
  document.getElementById(prefix + "Robot").textContent = isW ? st.white_robot : st.black_robot;

  const caps = isW ? st.captured_by_white : st.captured_by_black;
  document.getElementById(prefix + "Captured").textContent = caps.map(c => UNICODE_MINI[c] || c).join(" ");
  const diff = isW ? st.material_diff_white : -st.material_diff_white;
  document.getElementById(prefix + "Mat").textContent = diff > 0 ? `+${diff}` : "";

  const bar = document.getElementById(prefix + "PlayerBar");
  bar.classList.toggle("active-turn", st.turn === color && st.status !== "finished");

  const clkEl = document.getElementById(prefix + "Clock");
  clkEl.textContent = fmtClock(clk);
  clkEl.className = "clock-box" + (clk < 10.0 ? " low-time" : (active ? " running" : ""));
}

function renderMoves(moveLog) {
  const box = document.getElementById("moveList");
  let html = "";
  for (let i = 0; i < moveLog.length; i += 2) {
    const w = moveLog[i];
    const b = moveLog[i + 1];
    const num = Math.floor(i / 2) + 1;
    const wCell = w ? `<span>${w.uci}<span class="mv-dur">(${w.dur.toFixed(1)}s)</span></span>` : "<span></span>";
    const bCell = b ? `<span>${b.uci}<span class="mv-dur">(${b.dur.toFixed(1)}s)</span></span>` : "<span></span>";
    html += `<div class="move-row"><span class="move-num">${num}.</span>${wCell}${bCell}</div>`;
  }
  const prevLen = box.dataset.count || "0";
  box.innerHTML = html;
  if (String(moveLog.length) !== prevLen) {
    box.scrollTop = box.scrollHeight;
    box.dataset.count = String(moveLog.length);
  }
}

function applyState(st) {
  latestState = st;
  document.getElementById("statusBadge").textContent = st.status.toUpperCase();
  document.getElementById("rtfBadge").textContent = `${st.rtf.toFixed(1)}x RT`;
  document.getElementById("btnPlayPause").textContent = (st.status === "running") ? "⏸ Pause" : "▶ Start / Resume";

  renderBoard(st);
  updatePlayerCard("top", flipped ? "white" : "black", st);
  updatePlayerCard("bot", flipped ? "black" : "white", st);
  renderMoves(st.move_log || []);

  document.getElementById("stSim").textContent = `${st.sim_time.toFixed(2)}s`;
  document.getElementById("stOffMode").textContent = st.off_turn_mode;
  document.getElementById("stBadW").textContent = st.white_illegal_presses;
  document.getElementById("stBadB").textContent = st.black_illegal_presses;
  document.getElementById("stVioW").textContent = st.white_off_turn_violations;
  document.getElementById("stVioB").textContent = st.black_off_turn_violations;

  const stripEl = document.getElementById("boardStatusStrip");
  const stripTxt = document.getElementById("boardStatusText");
  const alertEl = document.getElementById("alertBanner");
  const hColor = activeHumanColor(st);

  if (st.knock_seq && st.knock_seq !== lastSeenKnockSeq) {
    lastSeenKnockSeq = st.knock_seq;
    knockNoticeUntil = Date.now() + 3500;
  }

  if (st.outcome) {
    const msg = `🏁 Game Over: ${st.outcome.result} (${st.outcome.reason})`;
    stripEl.className = "board-status-strip outcome";
    stripTxt.textContent = msg;
    stripEl.title = msg;
  } else if (st.last_knock && Date.now() < knockNoticeUntil) {
    const suffix = st.status === "paused" ? " (click Start/Resume to watch physics)" : "";
    const msg = `💥 ${st.last_knock}${suffix}`;
    stripEl.className = "board-status-strip warn";
    stripTxt.textContent = msg;
    stripEl.title = msg;
  } else if (hColor) {
    const pend = hColor === "white" ? st.pending_white : st.pending_black;
    let msg = "";
    if (st.turn === hColor) {
      msg = `🧑 Your turn (${hColor}): click or drag a piece to move`;
    } else if (pend) {
      msg = `⏳ Pre-move: ${pend} (click empty square to cancel)`;
    } else {
      msg = `🤖 Robot moving... (click/drag a pre-move for ${hColor})`;
    }
    stripEl.className = "board-status-strip human";
    stripTxt.textContent = msg;
    stripEl.title = msg;
  } else if (st.last_rejection) {
    const msg = "⚠️ Referee Alert: " + st.last_rejection;
    stripEl.className = "board-status-strip alert";
    stripTxt.textContent = msg;
    stripEl.title = msg;
  } else {
    const turnStr = st.turn === "white" ? "White to move" : "Black to move";
    const msg = st.status === "running" ? `🟢 Live (${st.time_control}) • ${turnStr}` : `⏸ Paused (${st.time_control}) • ${turnStr}`;
    stripEl.className = "board-status-strip";
    stripTxt.textContent = msg;
    stripEl.title = msg;
  }

  // Only show full multi-line alert banner below the bottom player card if a human banner or outcome occupies the top strip
  if (st.last_rejection && (st.outcome || hColor)) {
    alertEl.style.display = "block";
    alertEl.textContent = "⚠️ Referee Alert: " + st.last_rejection;
  } else {
    alertEl.style.display = "none";
  }

  document.querySelectorAll("#camButtons button").forEach(b => {
    b.classList.toggle("active-pill", b.dataset.cam === st.camera);
  });
  document.querySelectorAll("#speedButtons button").forEach(b => {
    b.classList.toggle("active-pill", Number(b.dataset.spd) === Number(st.speed_mult));
  });
}

async function pollState() {
  try {
    const r = await fetch("/api/state");
    if (r.ok) applyState(await r.json());
  } catch (e) {}
}

async function sendControl(cmd, value=null) {
  const r = await fetch("/api/control", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({cmd, value})
  });
  if (r.ok) applyState(await r.json());
}

async function knockPiece(sq = null) {
  const payload = (sq !== null && sq !== undefined) ? {square: sq} : {};
  const r = await fetch("/api/knock", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  if (r.ok) applyState(await r.json());
}

function togglePlayPause() {
  if (latestState && latestState.status === "running") sendControl("pause");
  else sendControl("resume");
}
function setCam(cam) { sendControl("camera", cam); }
function setSpeed(spd) { sendControl("speed", spd); }
function flipBoard() { flipped = !flipped; if (latestState) applyState(latestState); }
function togglePhysOverlay() {
  showPhysOverlay = !showPhysOverlay;
  document.getElementById("btnPhysOverlay").classList.toggle("active-pill", showPhysOverlay);
  if (latestState) renderBoard(latestState);
}

async function startNewMatch() {
  selectedSq = null;
  dragOriginSq = null;
  hidePromoModal();
  const wAg = document.getElementById("cfgWhiteAgent").value;
  const bAg = document.getElementById("cfgBlackAgent").value;
  if (bAg.startsWith("human") && !wAg.startsWith("human")) flipped = true;
  else if (wAg.startsWith("human") && !bAg.startsWith("human")) flipped = false;
  const payload = {
    white_agent: wAg,
    black_agent: bAg,
    white_robot: document.getElementById("cfgWhiteRobot").value,
    black_robot: document.getElementById("cfgBlackRobot").value,
    white_ee: document.getElementById("cfgWhiteEE").value,
    black_ee: document.getElementById("cfgBlackEE").value,
    pieces: document.getElementById("cfgPieces").value,
    time_control: document.getElementById("cfgTC").value,
    off_turn_mode: document.getElementById("cfgOffTurn").value,
    auto_start: true
  };
  const r = await fetch("/api/start", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  if (r.ok) applyState(await r.json());
}

function copyPGN() {
  if (latestState && latestState.pgn) {
    navigator.clipboard.writeText(latestState.pgn);
  }
}

setupBoardInteractions();
async function pollLoop() {
  await pollState();
  setTimeout(pollLoop, 50);
}
pollLoop();
</script>
</body>
</html>
"""


def create_flask_app(server: ChessWebServer) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        return Response(_HTML_PAGE, mimetype="text/html")

    @app.get("/api/state")
    def api_state() -> Response:
        resp = jsonify(server.get_state())
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/api/frame.jpg")
    def api_frame() -> Response:
        resp = Response(server.get_jpeg(), mimetype="image/jpeg")
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/api/stream.mjpg")
    def api_stream() -> Response:
        def gen() -> Generator[bytes, None, None]:
            # Emit leading boundary once, then terminate EVERY frame with `\r\n--frame\r\n` so Chromium's
            # MultipartImageResourceParser calls FinishPart() and paints each frame IMMEDIATELY without
            # buffering it until the next frame arrives!
            yield b"--frame\r\n"
            last_seq = -1
            while not server._stop_event.is_set():
                seq, frame = server.wait_next_jpeg(last_seq, timeout=0.35)
                if frame and (seq != last_seq or last_seq == -1):
                    last_seq = seq
                    yield (
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                        + frame
                        + b"\r\n--frame\r\n"
                    )

        resp = Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["X-Accel-Buffering"] = "no"
        return resp

    @app.post("/api/control")
    def api_control() -> Response:
        body = request.get_json(force=True, silent=True) or {}
        st = server.control(str(body.get("cmd", "")), body.get("value"))
        return jsonify(st)

    @app.post("/api/knock")
    def api_knock() -> Response:
        body = request.get_json(force=True, silent=True) or {}
        st = server.knock_piece(body.get("square"))
        return jsonify(st)

    @app.post("/api/start")
    def api_start() -> Response:
        body = request.get_json(force=True, silent=True) or {}
        st = server.configure_and_start(body)
        return jsonify(st)

    @app.post("/api/human_move")
    def api_human_move() -> Response:
        body = request.get_json(force=True, silent=True) or {}
        st = server.submit_human_move(
            color_str=str(body.get("color", "white")),
            uci=body.get("uci"),
        )
        return jsonify(st)

    return app


def launch_web_ui(
    config: Optional[GameConfig] = None,
    white_spec: str = "apex",
    black_spec: str = "apex",
    host: str = "127.0.0.1",
    port: int = 8080,
    auto_start: bool = False,
) -> None:
    """Start the ChessBench live Lichess-style + MuJoCo Web Interface."""
    server = ChessWebServer(initial_config=config, white_spec=white_spec, black_spec=black_spec)
    if auto_start:
        server.control("resume")
    app = create_flask_app(server)
    print(f"\n🌐 ChessBench Web UI running at: http://{host}:{port}")
    print("   Open in your browser to watch live 2D board + bullet clocks + MuJoCo camera streams!\n")
    try:
        app.run(host=host, port=port, threaded=True, use_reloader=False)
    finally:
        server.close()
