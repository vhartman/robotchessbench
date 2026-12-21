"""Example showing how to plug any Vision-Language-Action (VLA) or custom policy into ChessBench.

Run directly from CLI:
  python3 main.py --white examples/custom_vla_example.py:DemoChunkedVLAAgent --black magic --obs-white both --max-plies 4
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np

from chessbench import VLAPolicyAgent
from chessbench.chess_core import parse_square, square_to_file_rank


class DemoChunkedVLAAgent(VLAPolicyAgent):
    """Demonstrates wrapping an action-chunking 7D `ee_delta` VLA policy (`(H=4, 7)` chunks).

    In a real VLA integration (e.g. OpenVLA, pi0, Octo, ACT, LeRobot):
      - Replace `_dummy_vla_forward(vla_obs)` with `my_vla_model.predict_action(images, prompt, state)`.
      - `vla_obs["images"]["overhead"]` and `vla_obs["images"]["wrist"]` provide `HxWx3` uint8 RGB arrays.
      - `vla_obs["proprio"]["state_ee_base"]` provides `[x, y, z, qw, qx, qy, qz, gripper]` in robot base frame.
      - `vla_obs["language_instruction"]` provides either the raw chess goal or (with `use_chess_engine_hint=True`)
        the exact pick-and-place manipulation subgoal!
    """

    def __init__(self, **kwargs) -> None:
        self._phase: int = 0
        self._phase_steps: int = 0
        super().__init__(
            policy_fn=self._dummy_vla_forward,
            action_type="ee_delta",
            frame="world",
            replan_every=4,  # Execute 4-step chunks from a simulated 8-step VLA prediction horizon
            use_chess_engine_hint=True,
            name="DemoChunkedVLA",
        )

    def on_obs(self, obs) -> None:
        if not obs.is_my_turn:
            self._phase = 0
            self._phase_steps = 0
        super().on_obs(obs)

    def _square_world_xy(self, sq_str: str) -> np.ndarray:
        sq = parse_square(sq_str)
        f, r = square_to_file_rank(sq)
        return np.array([(f - 3.5) * 0.050, (r - 3.5) * 0.050], dtype=np.float64)

    def _dummy_vla_forward(self, vla_obs: Dict[str, Any]) -> np.ndarray:
        """Simulated 8-step action chunk `(8, 7)` `[dx, dy, dz, drx, dry, drz, gripper]`."""
        # Verify images and language prompt are present when `--obs-white pixels` or `both`
        _images = vla_obs["images"]
        _prompt = vla_obs["language_instruction"]
        ee_pos = vla_obs["proprio"]["ee_pos_world"]
        uci = vla_obs.get("target_move_uci", "e2e4")

        src_xy = self._square_world_xy(uci[:2])
        dst_xy = self._square_world_xy(uci[2:4])
        clk_y = -0.075 if vla_obs["player_color"] == "white" else 0.075
        clk_xy = np.array([0.335, clk_y], dtype=np.float64)

        # Simple Cartesian target sequence emitted as 8-step 7D `ee_delta` chunks: (pos, grip, min_calls)
        targets = [
            (np.array([src_xy[0], src_xy[1], 0.165]), 0.0, 1),
            (np.array([src_xy[0], src_xy[1], 0.041]), 0.0, 1),
            (np.array([src_xy[0], src_xy[1], 0.041]), 1.0, 3),  # Dwell while closing gripper
            (np.array([src_xy[0], src_xy[1], 0.165]), 1.0, 1),
            (np.array([dst_xy[0], dst_xy[1], 0.165]), 1.0, 1),
            (np.array([dst_xy[0], dst_xy[1], 0.044]), 1.0, 1),
            (np.array([dst_xy[0], dst_xy[1], 0.044]), 0.0, 3),  # Dwell while opening gripper
            (np.array([dst_xy[0], dst_xy[1], 0.165]), 0.0, 1),  # Lift straight up clear of pieces
            (np.array([clk_xy[0], clk_xy[1], 0.140]), 1.0, 1),
            (np.array([clk_xy[0], clk_xy[1], 0.047]), 1.0, 2),  # Press clock button
            (np.array([clk_xy[0], clk_xy[1], 0.150]), 0.0, 1),
        ]
        idx = min(self._phase, len(targets) - 1)
        goal_pos, grip, min_calls = targets[idx]
        if (self._phase_steps >= min_calls and np.linalg.norm(ee_pos - goal_pos) < 0.006) or self._phase_steps > 25:
            self._phase = (self._phase + 1) % len(targets)
            self._phase_steps = 0
            goal_pos, grip, min_calls = targets[self._phase]
        self._phase_steps += 1

        # Predict an 8-step chunk `(8, 7)` moving smoothly toward `goal_pos`
        chunk = np.zeros((8, 7), dtype=np.float64)
        sim_pos = ee_pos.copy()
        for t in range(8):
            diff = goal_pos - sim_pos
            dist = float(np.linalg.norm(diff))
            step_vec = diff if dist <= 0.008 else (diff / dist) * 0.008
            chunk[t, :3] = step_vec
            chunk[t, 6] = grip
            sim_pos = sim_pos + step_vec
        return chunk
