"""Image-driven VLM / LLM Harnesses for ChessBench:

1. `VLMMoveAgent` (`'vlm_move'`):
   Feeds multi-camera RGB(-D) image observations + bullet clock telemetry + structured prompts to any
   pluggable VLM/LLM callable (`vlm_move_fn(packet) -> str | dict`), parses the returned UCI move
   (e.g. `'e2e4'` or JSON `{'move': 'e2e4'}`), and executes it either physically on the robot arm
   (supporting both state-estimated no-GT poses and privileged poses) or via `magic_move`.

2. `VLMEEPoseAgent` (`'vlm_ee'`):
   Feeds multi-camera RGB(-D) image observations + current EE pose + metric workspace coordinate guide
   to any VLM/LLM callable (`vlm_ee_fn(packet) -> waypoints | JSON | ndarray`) that commands 3D
   Cartesian End-Effector target poses (`[x, y, z, gripper]` or multi-waypoint skill sequences),
   stepping closed-loop through each waypoint with arrival tolerances, gripper dwells, and visual re-querying.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import json
import re
from typing import Any, Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from chessbench.chess_core import ChessState, Move, square_name, square_to_file_rank
from chessbench.config import Color
from chessbench.env.ik import yaw_quat
from chessbench.env.types import EnvInfo, Observation, ReferenceFrame, RobotAction
from .apex_agent import ApexBulletAgent
from .base import ChessAgent, register_agent


_UCI_REGEX = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbnQRBN]?)\b")


@dataclass
class EETargetWaypoint:
    """Single Cartesian end-effector target waypoint commanded by a VLM / LLM planner."""

    pos: np.ndarray                      # (3,) target [x, y, z] in meters (`frame` coordinates)
    gripper: float = 0.0                 # 0.0 = open, 1.0 = closed
    quat: Optional[np.ndarray] = None    # Optional (4,) [qw, qx, qy, qz]; None = top-down default
    yaw: Optional[float] = None          # Optional jaw yaw rotation around Z (radians)
    aux_gripper: Optional[float] = None  # Optional 2nd finger zone for `dual_grip`
    frame: ReferenceFrame = "world"
    tol_m: float = 0.008                 # 3D position arrival threshold (meters)
    dwell_steps: int = 2                 # Hold ticks after reaching `tol_m` (or gripper toggle)
    max_steps: int = 90                  # Timeout guard per waypoint so stalled commands re-query VLM
    label: str = ""


@dataclass
class VLMObservationPacket:
    """Self-contained multimodal observation & prompt bundle passed to VLM / LLM backends."""

    mode: Literal["move", "ee_pose"]
    player_color: str
    sim_time: float
    time_left_sec: float
    opponent_time_left_sec: float
    images: Dict[str, np.ndarray]
    depths: Dict[str, np.ndarray]
    ee_pos_world: Optional[np.ndarray]
    ee_quat_world: Optional[np.ndarray]
    ee_pos_base: Optional[np.ndarray]
    gripper_closed: float
    board_geometry: Dict[str, Any]
    system_prompt: str
    user_prompt: str
    turn_step_index: int = 0
    last_rejection_reason: Optional[str] = None
    previous_error_feedback: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def encode_images_png_base64(self) -> Dict[str, str]:
        """Encode all RGB `uint8` camera views into base64 PNG strings ready for multimodal HTTP APIs."""
        encoded: Dict[str, str] = {}
        for cam_name, rgb in self.images.items():
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".png", bgr)
            if ok:
                encoded[cam_name] = base64.b64encode(buf.tobytes()).decode("ascii")
        return encoded

    def to_openai_messages(self) -> List[Dict[str, Any]]:
        """Format prompts + base64 camera images into standard OpenAI / VLM chat-completions format."""
        content: List[Dict[str, Any]] = [{"type": "text", "text": self.user_prompt}]
        for cam_name, b64 in self.encode_images_png_base64().items():
            content.append({"type": "text", "text": f"[Camera: {cam_name}]"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]


def build_workspace_coordinate_guide(color: Color, env_info: EnvInfo) -> Dict[str, Any]:
    """Build exact metric coordinate dictionary of squares, board surface, clock, & tray for VLM prompts."""
    sq_s = float(env_info.square_size)
    z_top = float(env_info.board_top_z)
    square_centers: Dict[str, List[float]] = {}
    for sq in range(64):
        f, r = square_to_file_rank(sq)
        square_centers[square_name(sq)] = [
            round((f - 3.5) * sq_s, 4),
            round((r - 3.5) * sq_s, 4),
            round(z_top, 4),
        ]
    return {
        "frame": "world",
        "board_top_z_m": round(z_top, 4),
        "square_size_m": round(sq_s, 4),
        "recommended_grasp_z_m": round(z_top + 0.022, 4),
        "recommended_transit_z_m": round(z_top + 0.095, 4),
        "my_clock_button_xyz_m": [round(float(v), 4) for v in env_info.my_clock_button_pos],
        "clock_press_target_z_m": round(float(env_info.my_clock_button_pos[2]) - 0.011, 4),
        "my_capture_tray_xyz_m": [round(float(v), 4) for v in env_info.capture_slots[0]],
        "corner_squares_xyz_m": {
            k: square_centers[k] for k in ("a1", "h1", "a8", "h8", "e2", "e4", "d7", "d5")
        },
        "square_centers_xyz_m": square_centers,
    }


def parse_vlm_uci_response(
    raw_output: Union[str, Dict[str, Any], Move],
    legal_moves_uci: Optional[Sequence[str]] = None,
) -> str:
    """Extract a UCI chess move (`e2e4`, `e7e8q`, etc.) from free-form VLM text or JSON output."""
    if isinstance(raw_output, Move):
        return raw_output.uci

    if isinstance(raw_output, dict):
        cand = str(raw_output.get("move") or raw_output.get("uci") or "").strip().lower()
        if _UCI_REGEX.fullmatch(cand):
            return cand
        raw_text = json.dumps(raw_output)
    else:
        raw_text = str(raw_output).strip()

    # Try JSON block first if present
    if "{" in raw_text and "}" in raw_text:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        try:
            obj = json.loads(raw_text[start:end])
            if isinstance(obj, dict):
                cand = str(obj.get("move") or obj.get("uci") or "").strip().lower()
                if _UCI_REGEX.fullmatch(cand):
                    return cand
        except Exception:
            pass

    matches = [m.lower() for m in _UCI_REGEX.findall(raw_text)]
    if not matches:
        raise ValueError(f"Could not parse any UCI move from VLM response: {raw_text!r}")

    if legal_moves_uci:
        legal_set = set(legal_moves_uci)
        # Prefer last mentioned legal move (VLMs often reason through alternatives before stating final choice)
        for m in reversed(matches):
            if m in legal_set:
                return m
            if len(m) == 4 and (m + "q") in legal_set:
                return m + "q"
    return matches[-1]


def _coerce_single_waypoint(item: Any, default_frame: ReferenceFrame = "world") -> EETargetWaypoint:
    if isinstance(item, EETargetWaypoint):
        return item
    if isinstance(item, dict):
        pos = np.asarray(item.get("pos") or item.get("ee_pos") or item.get("xyz"), dtype=np.float64).ravel()
        if pos.shape[0] != 3:
            raise ValueError(f"Waypoint dict 'pos' must have 3 elements [x, y, z], got {pos}")
        grip = float(np.clip(item.get("gripper", 0.0), 0.0, 1.0))
        quat_raw = item.get("quat") or item.get("ee_quat")
        quat = np.asarray(quat_raw, dtype=np.float64).ravel() if quat_raw is not None else None
        yaw = float(item["yaw"]) if "yaw" in item and item["yaw"] is not None else None
        aux = float(item["aux_gripper"]) if "aux_gripper" in item and item["aux_gripper"] is not None else None
        frm: ReferenceFrame = "base" if str(item.get("frame", default_frame)).lower() == "base" else "world"
        return EETargetWaypoint(
            pos=pos,
            gripper=grip,
            quat=quat,
            yaw=yaw,
            aux_gripper=aux,
            frame=frm,
            tol_m=float(item.get("tol_m", 0.008)),
            dwell_steps=int(item.get("dwell_steps", 2)),
            max_steps=int(item.get("max_steps", 90)),
            label=str(item.get("label", "")),
        )

    arr = np.asarray(item, dtype=np.float64).ravel()
    if arr.shape[0] == 4:
        return EETargetWaypoint(pos=arr[:3], gripper=float(np.clip(arr[3], 0.0, 1.0)), frame=default_frame)
    if arr.shape[0] == 5:
        return EETargetWaypoint(
            pos=arr[:3],
            yaw=float(arr[3]),
            gripper=float(np.clip(arr[4], 0.0, 1.0)),
            frame=default_frame,
        )
    if arr.shape[0] == 8:
        return EETargetWaypoint(
            pos=arr[:3],
            quat=arr[3:7],
            gripper=float(np.clip(arr[7], 0.0, 1.0)),
            frame=default_frame,
        )
    raise ValueError(f"Unsupported EE waypoint format (expected 4D, 5D, 8D, or dict): {item!r}")


def parse_vlm_ee_commands(
    raw_output: Any,
    default_frame: ReferenceFrame = "world",
) -> List[EETargetWaypoint]:
    """Parse VLM / LLM output into one or more `EETargetWaypoint` commands.

    Accepts:
      - `EETargetWaypoint` or `Sequence[EETargetWaypoint]`
      - 1D `(4,)`/`(5,)`/`(8,)` array or 2D `(K, 4|5|8)` trajectory array
      - Dict `{'pos': [x,y,z], 'gripper': 1.0}` or `{'waypoints': [...]}`
      - Raw LLM string containing a JSON object or JSON list!
    """
    if isinstance(raw_output, EETargetWaypoint):
        return [raw_output]

    if isinstance(raw_output, str):
        txt = raw_output.strip()
        # Strip markdown ```json ... ``` fences if present
        if "```" in txt:
            parts = txt.split("```")
            for p in parts[1::2]:
                cleaned = p.lstrip("jsonJSON").strip()
                if cleaned.startswith("{") or cleaned.startswith("["):
                    txt = cleaned
                    break
        # Locate outermost JSON object or array
        i_obj = txt.find("{")
        i_arr = txt.find("[")
        if i_obj >= 0 and (i_arr < 0 or i_obj < i_arr):
            parsed = json.loads(txt[i_obj : txt.rfind("}") + 1])
        elif i_arr >= 0:
            parsed = json.loads(txt[i_arr : txt.rfind("]") + 1])
        else:
            raise ValueError(f"Could not find JSON EE command in VLM string: {raw_output!r}")
        return parse_vlm_ee_commands(parsed, default_frame=default_frame)

    if isinstance(raw_output, dict):
        if "waypoints" in raw_output:
            return [_coerce_single_waypoint(w, default_frame=default_frame) for w in raw_output["waypoints"]]
        return [_coerce_single_waypoint(raw_output, default_frame=default_frame)]

    if isinstance(raw_output, np.ndarray):
        if raw_output.ndim == 1:
            return [_coerce_single_waypoint(raw_output, default_frame=default_frame)]
        if raw_output.ndim == 2:
            return [_coerce_single_waypoint(raw_output[i], default_frame=default_frame) for i in range(raw_output.shape[0])]
        raise ValueError(f"Expected 1D or 2D ndarray of EE waypoints, got shape {raw_output.shape}")

    if isinstance(raw_output, (list, tuple)):
        if len(raw_output) == 0:
            raise ValueError("Empty waypoint list returned by VLM")
        if isinstance(raw_output[0], (int, float, np.floating)):
            return [_coerce_single_waypoint(raw_output, default_frame=default_frame)]
        return [_coerce_single_waypoint(w, default_frame=default_frame) for w in raw_output]

    raise ValueError(f"Unrecognized VLM EE command output: {type(raw_output)}")


VLMMoveCallable = Callable[[VLMObservationPacket], Union[str, Dict[str, Any], Move]]
VLMEECallable = Callable[[VLMObservationPacket], Any]


class VLMMoveAgent(ChessAgent):
    """Harness for a VLM / LLM that observes camera images and outputs a chess move in UCI format (`'e2e4'`).

    Supports two execution backends once the VLM chooses a UCI move:
      - `execution_mode='physical'` (default): executes the VLM's move using physical robot grasping,
        3D obstacle-clearing TOPP trajectories, and physical clock punching! Works BOTH with privileged
        board poses AND in pure no-ground-truth `pixels` mode via `RGBDBoardStateEstimator`!
      - `execution_mode='magic'`: executes via `RobotAction.magic_move(uci)` to isolate visual chess
        reasoning & VLM thinking speed on the bullet clock.
    """

    def __init__(
        self,
        vlm_move_fn: Optional[VLMMoveCallable] = None,
        execution_mode: Literal["physical", "magic"] = "physical",
        max_parse_retries: int = 2,
        use_state_estimator_if_no_gt: bool = True,
        prompt_level: Literal["vision_only", "vision_plus_fen", "vision_plus_legals"] = "vision_plus_legals",
        overlay_grid: bool = True,
        bill_latency: bool = True,
        seed: int = 0,
        name: str = "VLMMoveAgent",
    ) -> None:
        super().__init__(name=name)
        self.vlm_move_fn = vlm_move_fn or self._default_placeholder_vlm
        self.execution_mode = execution_mode
        self.max_parse_retries = max(1, int(max_parse_retries))
        self.use_state_estimator_if_no_gt = use_state_estimator_if_no_gt
        self.prompt_level = prompt_level
        self.overlay_grid = bool(overlay_grid)
        self.bill_latency = bool(bill_latency)
        self.parse_retries_total: int = 0
        self.fallbacks_total: int = 0

        self._executor = ApexBulletAgent(seed=seed, name=f"{name}_Executor")
        self._estimator: Any = None
        self._geom_guide: Dict[str, Any] = {}
        self._latest_obs: Optional[Observation] = None
        self._turn_active: bool = False
        self._pending_magic_uci: Optional[str] = None
        self._pending_magic_think_sec: float = 0.0
        self._pending_think_ticks: int = 0
        self._chosen_turn_id: int = -1
        self._turn_counter: int = 0
        self._last_chosen_fen: Optional[str] = None
        self._last_my_move: Any = None
        self._last_est_priv: Optional[PrivilegedBoardObs] = None

    @staticmethod
    def _default_placeholder_vlm(packet: VLMObservationPacket) -> str:
        """Placeholder stub when no external VLM API is attached yet (picks a legal or opening move)."""
        legals = packet.extra.get("estimated_legal_moves_uci") or packet.extra.get("legal_moves_uci")
        if legals:
            return json.dumps({"thought": "Placeholder VLM move stub", "move": legals[0]})
        return '{"move": "e2e4"}'

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        super().setup(color, env_info)
        self._executor.setup(color, env_info)
        self._geom_guide = build_workspace_coordinate_guide(color, env_info)
        if self.use_state_estimator_if_no_gt:
            from chessbench.perception import RGBDBoardStateEstimator

            self._estimator = RGBDBoardStateEstimator(env_info=env_info, player_color=color)

    def _build_packet(
        self,
        obs: Observation,
        est_priv: Any,
        error_feedback: Optional[str] = None,
    ) -> VLMObservationPacket:
        sys_prompt = (
            f"You are playing {self.color.value} in over-the-board robotic bullet chess. "
            "Inspect the camera image(s) of the physical chessboard and output ONE legal chess move "
            'in UCI notation inside JSON, e.g. {"thought": "brief visual check", "move": "e2e4"}.'
        )
        orient_line = (
            "Board orientation: overhead view is from Black's perspective — black pieces start on ranks 7-8 (bottom), white on ranks 1-2 (top); files h-a run left-to-right."
            if self.color == Color.BLACK
            else "Board orientation: overhead view is from White's perspective — white pieces start on ranks 1-2 (bottom), black on ranks 7-8 (top); files a-h run left-to-right."
        )
        usr_lines = [
            f"Color to move: {self.color.value}",
            f"Your remaining clock: {obs.clock.time_left(self.color):.2f}s | Opponent clock: {obs.clock.time_left(self.color.opponent):.2f}s",
            f"Available camera views: {list(obs.images.keys())}",
            orient_line,
        ]
        if obs.clock.last_rejection_reason:
            usr_lines.append(f"Referee warning on last clock press: {obs.clock.last_rejection_reason}")
        if error_feedback:
            usr_lines.append(f"Previous response error (please fix): {error_feedback}")

        extra: Dict[str, Any] = {"prompt_level": self.prompt_level}
        if obs.privileged is not None:
            extra["legal_moves_uci"] = list(obs.privileged.legal_moves_uci)
            extra["fen"] = obs.privileged.fen
        elif est_priv is not None:
            extra["estimated_fen"] = est_priv.fen
            extra["estimated_legal_moves_uci"] = list(est_priv.legal_moves_uci)

        # Prompt ablation control: include FEN / legal-move list according to `prompt_level`
        fen_hint = extra.get("fen") or extra.get("estimated_fen")
        legals_hint = extra.get("legal_moves_uci") or extra.get("estimated_legal_moves_uci")
        if self.prompt_level in ("vision_plus_fen", "vision_plus_legals") and fen_hint:
            usr_lines.append(f"Board FEN: {fen_hint}")
        if self.prompt_level == "vision_plus_legals" and legals_hint:
            usr_lines.append(f"Legal UCI moves: {' '.join(legals_hint)}")

        # Materialize lazy camera images (`obs.images[k]`) before optional static a-h / 1-8 coordinate overlay!
        pkt_images = {k: obs.images[k] for k in obs.images}
        if self.overlay_grid:
            from .vlm_providers import annotate_angled_grid, annotate_overhead_grid

            sq_s = float(self.env_info.square_size) if self.env_info is not None else 0.050
            z_top = float(self.env_info.board_top_z) if self.env_info is not None else 0.020
            if "overhead" in pkt_images and pkt_images["overhead"] is not None:
                pkt_images["overhead"] = annotate_overhead_grid(
                    pkt_images["overhead"],
                    self.color.value,
                    square_size=sq_s,
                    board_top_z=z_top,
                    crop_board=True,
                )
            if "board_angled" in pkt_images and pkt_images["board_angled"] is not None:
                pkt_images["board_angled"] = annotate_angled_grid(
                    pkt_images["board_angled"],
                    player_color="white",
                    square_size=sq_s,
                    board_top_z=z_top,
                )
            if "board_angled_black" in pkt_images and pkt_images["board_angled_black"] is not None:
                pkt_images["board_angled_black"] = annotate_angled_grid(
                    pkt_images["board_angled_black"],
                    player_color="black",
                    square_size=sq_s,
                    board_top_z=z_top,
                )

        return VLMObservationPacket(
            mode="move",
            player_color=self.color.value,
            sim_time=obs.sim_time,
            time_left_sec=obs.clock.time_left(self.color),
            opponent_time_left_sec=obs.clock.time_left(self.color.opponent),
            images=pkt_images,
            depths=obs.depths,
            ee_pos_world=obs.proprio.ee_pos_world.copy() if obs.proprio is not None else None,
            ee_quat_world=obs.proprio.ee_quat_world.copy() if obs.proprio is not None else None,
            ee_pos_base=obs.proprio.ee_pos_base.copy() if obs.proprio is not None else None,
            gripper_closed=obs.proprio.gripper_closed if obs.proprio is not None else 0.0,
            board_geometry=self._geom_guide,
            system_prompt=sys_prompt,
            user_prompt="\n".join(usr_lines),
            turn_step_index=self._turn_counter,
            last_rejection_reason=obs.clock.last_rejection_reason,
            previous_error_feedback=error_feedback,
            extra=extra,
        )

    def on_obs(self, obs: Observation) -> None:
        self._latest_obs = obs
        # Commit our own move to the perception tracker as soon as the turn switches away,
        # BEFORE running `estimator.update(obs)` so the tracker stays cleanly synchronized.
        if not obs.is_my_turn and self._turn_active:
            self._turn_active = False
            if self._estimator is not None and self._last_my_move is not None and hasattr(self._estimator, "notify_committed_own_move"):
                self._estimator.notify_committed_own_move(self._last_my_move)
            self._last_my_move = None

        # Keep perception state estimator updated across turns when running without ground-truth poses,
        # skipping redundant 50 Hz RGB-D segmentation while the physical trajectory is actively in flight
        # or while waiting out billed VLM inference latency ticks (board is stationary).
        est_priv = obs.privileged
        waiting_think = (
            obs.is_my_turn
            and self._turn_active
            and self._chosen_turn_id == self._turn_counter
            and (self._pending_think_ticks > 0 or self.execution_mode == "magic")
            and self._last_est_priv is not None
        )
        in_flight = (
            self.execution_mode == "physical"
            and obs.is_my_turn
            and self._turn_active
            and self._chosen_turn_id == self._turn_counter
            and bool(getattr(self._executor, "_plan_segments", None))
            and self._last_est_priv is not None
        )
        magic_opponent_wait = (
            self.execution_mode == "magic"
            and not obs.is_my_turn
            and self._last_est_priv is not None
        )
        if est_priv is None and self._estimator is not None:
            if waiting_think or in_flight or magic_opponent_wait:
                est_priv = self._last_est_priv
            else:
                est_priv = self._estimator.update(obs)
                self._last_est_priv = est_priv

        if not obs.is_my_turn:
            self._pending_magic_uci = None
            self._pending_think_ticks = 0
            if self.execution_mode == "physical" and est_priv is not None:
                obs_exec = obs if obs.privileged is not None else self._estimator.inject_estimated_obs(obs, est_priv)
                self._executor.on_obs(obs_exec)
            return

        cur_fen = est_priv.turn_start_fen if est_priv is not None else None
        if (not self._turn_active) or (cur_fen is not None and self._last_chosen_fen is not None and cur_fen != self._last_chosen_fen):
            self._turn_active = True
            self._turn_counter += 1
        self._executor._disable_pre_clock_gate = obs.privileged is None

        if self._chosen_turn_id != self._turn_counter:
            self._chosen_turn_id = self._turn_counter
            self._last_chosen_fen = cur_fen
            legal_hint = list(est_priv.legal_moves_uci) if est_priv is not None else None
            err_msg: Optional[str] = None
            chosen_uci: Optional[str] = None
            for attempt in range(self.max_parse_retries):
                pkt = self._build_packet(obs, est_priv, error_feedback=err_msg)
                try:
                    raw = self.vlm_move_fn(pkt)
                    cand = parse_vlm_uci_response(raw, legal_moves_uci=legal_hint)
                    if legal_hint and cand not in legal_hint:
                        raise ValueError(f"Move {cand!r} is not legal in current board state")
                    chosen_uci = cand
                    break
                except Exception as exc:
                    err_msg = str(exc)
                    if attempt + 1 < self.max_parse_retries:
                        self.parse_retries_total += 1
                        if hasattr(self.vlm_move_fn, "telemetry"):
                            self.vlm_move_fn.telemetry.parse_retries += 1  # type: ignore[attr-defined]

            if chosen_uci is None:
                self.fallbacks_total += 1
                if hasattr(self.vlm_move_fn, "telemetry"):
                    self.vlm_move_fn.telemetry.fallbacks += 1  # type: ignore[attr-defined]
                chosen_uci = legal_hint[0] if legal_hint else "e2e4"

            # Deterministically bill pure inference latency (excluding any 429 rate-limit sleeps!) onto the clock
            self._pending_think_ticks = 0
            self._pending_magic_think_sec = 0.0
            lat_s = 0.0
            if self.bill_latency and hasattr(self.vlm_move_fn, "telemetry"):
                lat_s = max(0.0, float(getattr(self.vlm_move_fn.telemetry, "last_call_latency_sec", 0.0)))  # type: ignore[attr-defined]
                if lat_s > 0.0:
                    if self.execution_mode == "magic":
                        # Charge exact think time directly onto the clock without spinning idle MuJoCo physics
                        self._pending_magic_think_sec = lat_s
                    elif self.env_info is not None:
                        self._pending_think_ticks = max(0, int(round(lat_s / max(1e-3, float(self.env_info.control_dt)))))

            if est_priv is not None:
                try:
                    self._last_my_move = ChessState.from_fen(est_priv.turn_start_fen).resolve_uci(chosen_uci)
                except Exception:
                    self._last_my_move = None

            if self.execution_mode == "magic":
                self._pending_magic_uci = chosen_uci
                return

            # Command physical executor to execute the VLM's exact chosen UCI move!
            if est_priv is None:
                raise RuntimeError("VLMMoveAgent in physical mode requires either privileged state or RGB-D images for state estimation")
            obs_exec = obs if obs.privileged is not None else self._estimator.inject_estimated_obs(obs, est_priv)
            st_for_mv = ChessState.from_fen(est_priv.turn_start_fen)
            forced_mv = st_for_mv.resolve_uci(chosen_uci)
            self._last_my_move = forced_mv
            self._executor._latest_obs = obs_exec
            self._executor._forced_external_move = forced_mv  # type: ignore[attr-defined]
            self._executor._current_turn_fen = None
            if self._pending_think_ticks == 0:
                self._executor.on_obs(obs_exec)
        elif self.execution_mode == "physical" and est_priv is not None:
            if self._pending_think_ticks == 0:
                obs_exec = obs if obs.privileged is not None else self._estimator.inject_estimated_obs(obs, est_priv)
                self._executor.on_obs(obs_exec)

    def get_action(self) -> RobotAction:
        obs = self._latest_obs
        if obs is None or not obs.is_my_turn:
            if self.execution_mode == "physical":
                return self._executor.get_action()
            return RobotAction.hold()
        if self._pending_think_ticks > 0:
            self._pending_think_ticks -= 1
            return RobotAction.hold()
        if self.execution_mode == "magic":
            if self._pending_magic_uci is not None:
                u = self._pending_magic_uci
                think_s = self._pending_magic_think_sec
                self._pending_magic_uci = None
                self._pending_magic_think_sec = 0.0
                return RobotAction.magic_move(u, think_time_sec=think_s)
            return RobotAction.hold()
        return self._executor.get_action()

    def close(self) -> None:
        self._executor.close()


class VLMEEPoseAgent(ChessAgent):
    """Harness for a VLM / LLM that observes camera images and commands 3D Cartesian EE poses (`'vlm_ee'`).

    The VLM callable `vlm_ee_fn(packet)` can return either:
      - A single 3D target waypoint (`[x, y, z, gripper]` or `{'pos': [x, y, z], 'gripper': 1.0}`) for
        closed-loop visual servoing, OR
      - A multi-waypoint skill sequence (`{'waypoints': [...]}`) for complete pick-place-clock turns!
    """

    def __init__(
        self,
        vlm_ee_fn: Optional[VLMEECallable] = None,
        default_frame: ReferenceFrame = "world",
        name: str = "VLMEEPoseAgent",
    ) -> None:
        super().__init__(name=name)
        self.vlm_ee_fn = vlm_ee_fn or self._default_hold_stub
        self.default_frame: ReferenceFrame = default_frame

        self._geom_guide: Dict[str, Any] = {}
        self._waypoints: Deque[EETargetWaypoint] = deque()
        self._active_wp: Optional[EETargetWaypoint] = None
        self._wp_steps: int = 0
        self._wp_dwell: int = 0
        self._query_idx: int = 0
        self._consecutive_errors: int = 0
        self._last_error: Optional[str] = None
        self._latest_obs: Optional[Observation] = None

    @staticmethod
    def _default_hold_stub(packet: VLMObservationPacket) -> Dict[str, Any]:
        """Safe hover stub when no external VLM callable is passed yet."""
        pos = packet.ee_pos_world if packet.ee_pos_world is not None else np.array([0.0, -0.26, 0.16])
        return {"pos": [float(pos[0]), float(pos[1]), float(pos[2])], "gripper": float(packet.gripper_closed), "max_steps": 10}

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        super().setup(color, env_info)
        self._geom_guide = build_workspace_coordinate_guide(color, env_info)

    def _build_ee_packet(self, obs: Observation) -> VLMObservationPacket:
        ee_w = obs.proprio.ee_pos_world.copy() if obs.proprio is not None else None
        ee_b = obs.proprio.ee_pos_base.copy() if obs.proprio is not None else None
        grip = obs.proprio.gripper_closed if obs.proprio is not None else 0.0
        clk_xyz = self._geom_guide.get("my_clock_button_xyz_m", [])
        sys_prompt = (
            f"You control the {self.color.value} robot manipulator in ChessBench via 3D Cartesian "
            f"end-effector target waypoints (`frame='{self.default_frame}'`, meters). "
            "Output JSON `{\"thought\": \"...\", \"waypoints\": [{\"pos\": [x, y, z], \"gripper\": 0.0_or_1.0, \"dwell_steps\": 2}]}` "
            "to pick a piece, place it legally, and press your chess clock button."
        )
        usr_lines = [
            f"Color: {self.color.value} | Clock left: {obs.clock.time_left(self.color):.2f}s",
            f"Current EE world xyz (m): {[round(float(v), 4) for v in ee_w] if ee_w is not None else 'unknown'} | gripper_closed={grip:.2f}",
            f"Board top Z: {self._geom_guide.get('board_top_z_m')} m | Recommended grasp Z: {self._geom_guide.get('recommended_grasp_z_m')} m | Safe transit Z: {self._geom_guide.get('recommended_transit_z_m')} m",
            f"Square center formula: x = (file_idx - 3.5) * {self._geom_guide.get('square_size_m')} m (a=0..h=7), y = (rank_idx - 3.5) * {self._geom_guide.get('square_size_m')} m (1=0..8=7)",
            f"Your capture tray xyz (m): {self._geom_guide.get('my_capture_tray_xyz_m')} (move any captured enemy piece off-board here before placing your piece!)",
            f"Your clock button xyz (m): {clk_xyz} (press down to z={self._geom_guide.get('clock_press_target_z_m')} m, then lift back up!)",
            f"Reference squares xyz (m): {self._geom_guide.get('corner_squares_xyz_m')}",
        ]
        if obs.clock.last_rejection_reason:
            usr_lines.append(f"Last clock press rejected: {obs.clock.last_rejection_reason}")
        if self._last_error:
            usr_lines.append(f"Previous output parse error: {self._last_error}")

        pkt_images = {k: obs.images[k] for k in obs.images}
        from .vlm_providers import annotate_angled_grid, annotate_overhead_grid

        sq_s = float(self.env_info.square_size) if self.env_info is not None else 0.050
        z_top = float(self.env_info.board_top_z) if self.env_info is not None else 0.020
        if "overhead" in pkt_images and pkt_images["overhead"] is not None:
            # Keep full-frame overhead in vlm_ee so the chess clock button & capture trays stay visible!
            pkt_images["overhead"] = annotate_overhead_grid(
                pkt_images["overhead"],
                self.color.value,
                square_size=sq_s,
                board_top_z=z_top,
                crop_board=False,
            )
        if "board_angled" in pkt_images and pkt_images["board_angled"] is not None:
            pkt_images["board_angled"] = annotate_angled_grid(
                pkt_images["board_angled"],
                player_color="white",
                square_size=sq_s,
                board_top_z=z_top,
            )
        if "board_angled_black" in pkt_images and pkt_images["board_angled_black"] is not None:
            pkt_images["board_angled_black"] = annotate_angled_grid(
                pkt_images["board_angled_black"],
                player_color="black",
                square_size=sq_s,
                board_top_z=z_top,
            )

        return VLMObservationPacket(
            mode="ee_pose",
            player_color=self.color.value,
            sim_time=obs.sim_time,
            time_left_sec=obs.clock.time_left(self.color),
            opponent_time_left_sec=obs.clock.time_left(self.color.opponent),
            images=pkt_images,
            depths=obs.depths,
            ee_pos_world=ee_w,
            ee_quat_world=obs.proprio.ee_quat_world.copy() if obs.proprio is not None else None,
            ee_pos_base=ee_b,
            gripper_closed=grip,
            board_geometry=self._geom_guide,
            system_prompt=sys_prompt,
            user_prompt="\n".join(usr_lines),
            turn_step_index=self._query_idx,
            last_rejection_reason=obs.clock.last_rejection_reason,
            previous_error_feedback=self._last_error,
        )

    def on_obs(self, obs: Observation) -> None:
        self._latest_obs = obs
        if not obs.is_my_turn:
            self._waypoints.clear()
            self._active_wp = None
            self._query_idx = 0
            self._consecutive_errors = 0
            return

        if self._active_wp is None and not self._waypoints and self._consecutive_errors < 3:
            self._query_idx += 1
            pkt = self._build_ee_packet(obs)
            try:
                raw = self.vlm_ee_fn(pkt)
                wps = parse_vlm_ee_commands(raw, default_frame=self.default_frame)
                self._waypoints.extend(wps)
                self._last_error = None
                self._consecutive_errors = 0
            except Exception as exc:
                self._last_error = str(exc)
                self._consecutive_errors += 1

    def get_action(self) -> RobotAction:
        obs = self._latest_obs
        if obs is None or not obs.is_my_turn or obs.proprio is None:
            return RobotAction.hold()

        if self._active_wp is None:
            if not self._waypoints:
                return RobotAction.hold()
            self._active_wp = self._waypoints.popleft()
            self._wp_steps = 0
            self._wp_dwell = 0

        wp = self._active_wp
        self._wp_steps += 1

        cur_pos = obs.proprio.ee_pos_base if wp.frame == "base" else obs.proprio.ee_pos_world
        dist = float(np.linalg.norm(cur_pos - wp.pos))
        if dist <= wp.tol_m:
            self._wp_dwell += 1
            if self._wp_dwell >= max(1, wp.dwell_steps):
                self._active_wp = None
        elif self._wp_steps >= max(1, wp.max_steps):
            self._active_wp = None

        target_quat = wp.quat
        if target_quat is None and wp.yaw is not None and self.env_info is not None:
            from chessbench.env.ik import make_grasp_quat

            target_quat = make_grasp_quat(jaw_yaw_world=wp.yaw, tilt_rad=0.0, tilt_azimuth_world=0.0)

        return RobotAction.ee_pose(
            pos=wp.pos,
            quat=target_quat,
            gripper=wp.gripper,
            frame=wp.frame,
            aux_gripper=wp.aux_gripper,
        )


def _make_vlm_move_agent(
    seed: int = 0,
    mode: str = "physical",
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    prompt: str = "vision_plus_legals",
    overlay: str = "true",
    temperature: str = "0.1",
    max_tokens: str = "512",
    thinking_budget: Optional[str] = None,
    thinking_level: Optional[str] = None,
    max_calls: Optional[str] = None,
    min_interval: str = "0.0",
    bill_latency: str = "true",
    **kw: object,
) -> VLMMoveAgent:
    vlm_fn = None
    name = "VLMMoveAgent"
    if provider is not None and str(provider).strip() != "":
        from .vlm_providers import make_vlm_backend

        backend = make_vlm_backend(
            provider=str(provider),
            model=str(model) if model else None,
            base_url=str(base_url) if base_url else None,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            thinking_budget=int(thinking_budget) if thinking_budget is not None else None,
            thinking_level=str(thinking_level) if thinking_level is not None else None,
            max_calls=int(max_calls) if max_calls is not None else None,
            min_interval_sec=float(min_interval),
        )
        vlm_fn = backend
        name = f"VLMMove({backend.provider}:{backend.model})"
    p_norm = str(prompt).strip().lower()
    if p_norm not in ("vision_only", "vision_plus_fen", "vision_plus_legals"):
        p_norm = "vision_plus_legals"
    ov = str(overlay).strip().lower() not in ("false", "0", "no", "off")
    bl = str(bill_latency).strip().lower() not in ("false", "0", "no", "off")
    return VLMMoveAgent(
        vlm_move_fn=vlm_fn,
        execution_mode="magic" if str(mode).lower() == "magic" else "physical",
        prompt_level=p_norm,  # type: ignore[arg-type]
        overlay_grid=ov,
        bill_latency=bl,
        seed=int(seed),
        name=name,
    )


def _make_vlm_ee_agent(
    frame: str = "world",
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: str = "0.1",
    max_tokens: str = "1024",
    thinking_budget: Optional[str] = None,
    thinking_level: Optional[str] = None,
    max_calls: Optional[str] = None,
    min_interval: str = "0.0",
    **kw: object,
) -> VLMEEPoseAgent:
    vlm_fn = None
    name = "VLMEEPoseAgent"
    if provider is not None and str(provider).strip() != "":
        from .vlm_providers import make_vlm_backend

        backend = make_vlm_backend(
            provider=str(provider),
            model=str(model) if model else None,
            base_url=str(base_url) if base_url else None,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            thinking_budget=int(thinking_budget) if thinking_budget is not None else None,
            thinking_level=str(thinking_level) if thinking_level is not None else None,
            max_calls=int(max_calls) if max_calls is not None else None,
            min_interval_sec=float(min_interval),
        )
        vlm_fn = backend
        name = f"VLMEE({backend.provider}:{backend.model})"
    return VLMEEPoseAgent(
        vlm_ee_fn=vlm_fn,
        default_frame="base" if str(frame).lower() == "base" else "world",
        name=name,
    )


register_agent("vlm_move", _make_vlm_move_agent)
register_agent("vlm_ee", _make_vlm_ee_agent)
