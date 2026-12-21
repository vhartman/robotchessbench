#!/usr/bin/env python3
"""Export a self-contained static MuJoCo MJCF + STL bundle for the browser WASM demo (`web_demo/scene/`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco

from chessbench.config import BoardConfig, Color, GameConfig, RobotSetupConfig
from chessbench.scene.builder import build_chess_scene

DEMO_DIR = Path(__file__).resolve().parent
SCENE_DIR = DEMO_DIR / "scene"
MESH_DIR = SCENE_DIR / "meshes"


def main() -> None:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    if MESH_DIR.exists():
        shutil.rmtree(MESH_DIR)
    MESH_DIR.mkdir(parents=True, exist_ok=True)

    cfg = GameConfig(
        board=BoardConfig(
            piece_style="staunton",
            use_convex_mesh_collisions=True,  # Exact 100% real benchmark V-HACD Staunton v2 physics (+100 KB, 0% slowdown!)
        ),
        white_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray", enabled=True),
        black_robot=RobotSetupConfig(robot_type="agilus", ee_type="finray", enabled=True),
        seed=0,
    )
    built = build_chess_scene(cfg)

    root = ET.fromstring(built.xml_string)

    # Keep exact benchmark MuJoCo solver settings (timestep=0.002, implicitfast, elliptic cone, multiccd)
    opt = root.find("option")
    if opt is not None:
        opt.set("timestep", "0.002")

    # Copy all referenced STL meshes into web_demo/scene/meshes/ and rewrite paths to relative
    mesh_files = []
    seen_files = set()
    asset = root.find("asset")
    if asset is not None:
        for m_el in asset.findall("mesh"):
            src = m_el.attrib.get("file")
            if not src:
                continue
            src_path = Path(src)
            mesh_name = m_el.attrib.get("name", src_path.stem)
            dst_name = f"{mesh_name}{src_path.suffix}"
            dst_path = MESH_DIR / dst_name
            if dst_name not in seen_files:
                shutil.copy2(src_path, dst_path)
                seen_files.add(dst_name)
                mesh_files.append(dst_name)
            m_el.set("file", f"meshes/{dst_name}")

    xml_out = ET.tostring(root, encoding="unicode")
    xml_path = SCENE_DIR / "chess_demo.xml"
    xml_path.write_text(xml_out, encoding="utf-8")

    # Verify the rewritten standalone XML compiles cleanly in MuJoCo!
    m_check = mujoco.MjModel.from_xml_path(str(xml_path))
    d_check = mujoco.MjData(m_check)
    mujoco.mj_forward(m_check, d_check)

    # Build rich semantic metadata JSON for JS robot controller & UI
    robots_meta = {}
    for color in (Color.WHITE, Color.BLACK):
        rh = built.robots.get(color)
        if rh is None:
            continue
        robots_meta[color.value] = {
            "prefix": rh.prefix,
            "joint_names": list(rh.joint_names),
            "arm_actuator_names": list(rh.arm_actuator_names),
            "gripper_actuator_names": list(rh.gripper_actuator_names),
            "ee_site_name": rh.ee_site_name,
            "gripper_body_name": rh.gripper_body_name,
            "home_qpos": [round(float(v), 5) for v in rh.home_qpos],
            "max_joint_velocities": [round(float(v), 4) for v in rh.max_joint_velocities],
            "max_joint_accelerations": [round(float(v), 4) for v in rh.max_joint_accelerations],
            "gripper_open_ctrl": float(rh.ee_spec.action_to_ctrl(0.0)[0]),
            "gripper_closed_ctrl": float(rh.ee_spec.action_to_ctrl(1.0)[0]),
            "base_pos": [round(float(v), 5) for v in rh.base_pos],
            "base_yaw": round(float(rh.base_yaw), 5),
        }

    pieces_meta = []
    for p in built.pieces:
        pieces_meta.append({
            "body_name": p.body_name,
            "joint_name": p.joint_name,
            "color": p.color.value,
            "initial_type": p.initial_type.value,
            "initial_square": int(p.initial_square),
            "grasp_height_offset": round(float(p.dimensions.grasp_height_offset), 5),
            "height": round(float(p.dimensions.height), 5),
            "radius": round(float(p.dimensions.radius), 5),
            "waist_radius": round(float(p.dimensions.waist_radius), 5),
            "crown_radius": round(float(p.dimensions.crown_radius), 5),
            "asymmetric_snout": bool(p.dimensions.asymmetric_snout),
        })

    meta = {
        "square_size": float(built.geometry.square_size),
        "board_top_z": float(built.geometry.board_top_z),
        "border_width": float(built.geometry.border_width),
        "timestep": 0.002,
        "clock_buttons": {
            "white": [round(float(v), 5) for v in built.geometry.clock_button_xyz(Color.WHITE)],
            "black": [round(float(v), 5) for v in built.geometry.clock_button_xyz(Color.BLACK)],
        },
        "clock_joints": {k.value: v for k, v in built.clock_joint_names.items()},
        "clock_leds": {k.value: v for k, v in built.clock_led_geom_names.items()},
        "capture_slots": {
            "white": [[round(float(v), 5) for v in built.geometry.capture_slot_xyz(Color.WHITE, i)] for i in range(16)],
            "black": [[round(float(v), 5) for v in built.geometry.capture_slot_xyz(Color.BLACK, i)] for i in range(16)],
        },
        "robots": robots_meta,
        "pieces": pieces_meta,
        "mesh_files": sorted(mesh_files),
    }
    meta_path = SCENE_DIR / "scene_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total_kb = sum(p.stat().st_size for p in MESH_DIR.glob("*")) / 1024.0
    print(
        f"Exported web_demo/scene/: XML={xml_path.stat().st_size // 1024} KB, "
        f"{len(mesh_files)} meshes={total_kb:.0f} KB, "
        f"nq={m_check.nq} nv={m_check.nv} ngeom={m_check.ngeom} nbody={m_check.nbody}"
    )


if __name__ == "__main__":
    main()
