"""Example: Plugging a VLM / LLM into ChessBench via `VLMMoveAgent` & `VLMEEPoseAgent`.

Demonstrates:
1. `VLMMoveAgent`: VLM receives `overhead` + `wrist` RGB(-D) images (`obs.privileged is None`),
   formats `packet.to_openai_messages()`, and outputs a chess move (`{"move": "e2e4"}`) executed
   physically on the robot using `RGBDBoardStateEstimator`.
2. `VLMEEPoseAgent`: VLM receives camera images + workspace coordinate guide and directly commands
   a sequence of 3D Cartesian End-Effector waypoints (`[x, y, z, gripper]`) to pick a piece,
   place it on a target square, and punch the physical chess clock button.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chessbench import (
    GameConfig,
    MagicAgent,
    ObservationConfig,
    RobotSetupConfig,
    TimeControl,
    VLMEEPoseAgent,
    VLMMoveAgent,
    VLMObservationPacket,
    run_game,
)


def demo_vlm_move_backend(packet: VLMObservationPacket) -> str:
    """Drop-in hook for any OpenAI / Gemini / Anthropic / local VLM chat-completions call."""
    # Ready-to-send multimodal messages with base64 PNG images for external APIs:
    _messages = packet.to_openai_messages()
    assert set(packet.images.keys()) == {"overhead", "wrist"}

    # Replace this stub with `client.chat.completions.create(model=..., messages=_messages)`!
    legals = packet.extra.get("estimated_legal_moves_uci", ["e2e4"])
    chosen = "e2e4" if "e2e4" in legals else legals[0]
    return json.dumps({"thought": "Opening center pawn from camera view.", "move": chosen})


def demo_vlm_ee_waypoint_backend(packet: VLMObservationPacket) -> str:
    """Drop-in hook for a VLM / LLM commanding 3D Cartesian EE target poses (`[x, y, z, gripper]`)."""
    g = packet.board_geometry
    e2 = g["square_centers_xyz_m"]["e2"]
    e4 = g["square_centers_xyz_m"]["e4"]
    z_grasp = g["recommended_grasp_z_m"]
    z_high = g["recommended_transit_z_m"]
    clk = g["my_clock_button_xyz_m"]
    z_press = g["clock_press_target_z_m"]

    plan = {
        "thought": "Pick e2 pawn, carry above board to e4, release, and press clock button.",
        "waypoints": [
            {"pos": [e2[0], e2[1], z_high], "gripper": 0.0, "dwell_steps": 1, "label": "hover_e2"},
            {"pos": [e2[0], e2[1], z_grasp], "gripper": 0.0, "dwell_steps": 2, "label": "descend_e2"},
            {"pos": [e2[0], e2[1], z_grasp], "gripper": 1.0, "dwell_steps": 5, "label": "grasp_e2"},
            {"pos": [e2[0], e2[1], z_high], "gripper": 1.0, "dwell_steps": 1, "label": "lift_e2"},
            {"pos": [e4[0], e4[1], z_high], "gripper": 1.0, "dwell_steps": 1, "label": "carry_e4"},
            {"pos": [e4[0], e4[1], z_grasp + 0.002], "gripper": 1.0, "dwell_steps": 3, "label": "lower_e4"},
            {"pos": [e4[0], e4[1], z_grasp + 0.002], "gripper": 0.0, "dwell_steps": 4, "label": "release_e4"},
            {"pos": [e4[0], e4[1], z_high], "gripper": 0.0, "dwell_steps": 1, "label": "retract_e4"},
            {"pos": [clk[0], clk[1], clk[2] + 0.035], "gripper": 1.0, "dwell_steps": 1, "label": "hover_clock"},
            {"pos": [clk[0], clk[1], z_press], "gripper": 1.0, "dwell_steps": 3, "label": "press_clock"},
        ],
    }
    return f"```json\n{json.dumps(plan)}\n```"


if __name__ == "__main__":
    cfg = GameConfig(
        time_control=TimeControl.from_string("30+0"),
        white_robot=RobotSetupConfig(robot_type="fanuc"),
        black_robot=RobotSetupConfig(robot_type="fanuc", enabled=False),
        white_obs=ObservationConfig(mode="pixels", cameras=("overhead", "wrist"), image_size=(256, 256), include_depth=True),
        allow_magic_black=True,
        max_half_moves=2,
    )

    print("1) Running VLMMoveAgent (image-only, obs.privileged=None -> RGBDBoardStateEstimator -> physical move)...")
    res_mv = run_game(cfg, VLMMoveAgent(vlm_move_fn=demo_vlm_move_backend), MagicAgent(move_delay_sec=0.2), verbose=True)
    print("   Moves committed:", res_mv.moves_uci)

    print("\n2) Running VLMEEPoseAgent (image-only -> JSON 3D Cartesian EE waypoints -> physical move)...")
    res_ee = run_game(cfg, VLMEEPoseAgent(vlm_ee_fn=demo_vlm_ee_waypoint_backend), MagicAgent(move_delay_sec=0.2), verbose=True)
    print("   Moves committed:", res_ee.moves_uci)
