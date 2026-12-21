"""Modular robot arm definitions: Yaskawa Motoman GP7/GP8 (high-speed), Universal Robots UR5e, and Franka."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from .end_effectors import EndEffectorSpec
from .robot_meshes import (
    ensure_agilus_meshes,
    ensure_fanuc_lrmate_meshes,
    ensure_openarm_meshes,
    ensure_scara_meshes,
    ensure_ur5e_meshes,
    ensure_yaskawa_gp7_meshes,
)


@dataclass
class BuiltRobotHandle:
    """Metadata for a robot spawned in the MuJoCo scene."""

    prefix: str
    joint_names: List[str]
    arm_actuator_names: List[str]
    gripper_actuator_names: List[str]
    ee_site_name: str
    gripper_body_name: str
    home_qpos: np.ndarray
    max_joint_velocities: np.ndarray
    max_joint_accelerations: np.ndarray
    actuator_kp: np.ndarray
    actuator_kv: np.ndarray
    base_pos: Tuple[float, float, float]
    base_yaw: float
    ee_spec: EndEffectorSpec


class RobotSpec(ABC):
    """Abstract articulated manipulator builder."""

    @property
    @abstractmethod
    def dof(self) -> int:
        ...

    @property
    @abstractmethod
    def default_home_qpos(self) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def max_joint_velocities(self) -> np.ndarray:
        """Datasheet maximum angular/linear velocities per joint (rad/s or m/s)."""

    @property
    def max_joint_accelerations(self) -> np.ndarray:
        """Maximum joint accelerations (rad/s^2 or m/s^2) for time-optimal planning."""
        return self.max_joint_velocities * 6.0

    @property
    def base_board_clearance_m(self) -> float:
        """Distance from outer board edge to robot base center (smaller for compact tabletop arms)."""
        return 0.225

    def add_assets(self, asset_el: ET.Element) -> None:
        """Register shared `<mesh>` or `<material>` tags (idempotent across multiple robots)."""
        pass

    @abstractmethod
    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        """Spawn the robot arm + attached end-effector into the MJCF XML."""


def _yaw_to_quat_str(yaw: float) -> str:
    w = float(np.cos(yaw * 0.5))
    z = float(np.sin(yaw * 0.5))
    return f"{w:.6f} 0 0 {z:.6f}"


def _ensure_mesh_asset(asset_el: ET.Element, name: str, filepath: str, scale: str = "") -> None:
    for child in asset_el.findall("mesh"):
        if child.attrib.get("name") == name:
            return
    attrib = {"name": name, "file": filepath}
    if scale:
        attrib["scale"] = scale
    ET.SubElement(asset_el, "mesh", **attrib)


class YaskawaGP7Robot(RobotSpec):
    """Yaskawa Motoman GP7/GP8 high-speed 6-axis industrial manipulator (~927 mm reach).

    Datasheet axis speeds (Yaskawa Sigma-7 servos):
      - S (Base turning):   375 deg/s (6.54 rad/s)
      - L (Lower arm):      315 deg/s (5.50 rad/s)
      - U (Upper arm):      410 deg/s (7.16 rad/s)
      - R (Wrist roll):     550 deg/s (9.60 rad/s)
      - B (Wrist bend):     550 deg/s (9.60 rad/s)
      - T (Wrist twist):   1000 deg/s (17.45 rad/s)
    """

    YASKAWA_BLUE = "0.04 0.30 0.76 1.0"
    YASKAWA_DARK = "0.17 0.19 0.22 1.0"
    YASKAWA_BADGE = "0.90 0.92 0.95 1.0"

    @property
    def dof(self) -> int:
        return 6

    @property
    def default_home_qpos(self) -> np.ndarray:
        # L + U + B = -0.66 + 2.34 + 1.4616 = 3.1416 (pi rad -> tool points straight down -Z_world)
        # Compact industrial crouch at y ≈ ±0.27m (completely outside the 8x8 board airspace!)
        return np.array([0.0, -0.66, 2.34, 0.0, 1.4616, 0.0], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        return np.array([6.54, 5.50, 7.16, 9.60, 9.60, 17.45], dtype=np.float64)

    def add_assets(self, asset_el: ET.Element) -> None:
        mdir = ensure_yaskawa_gp7_meshes()
        for stem in (
            "base_casting",
            "s_turret",
            "lower_arm_casting",
            "elbow_housing",
            "forearm_casting",
            "wrist_clevis",
        ):
            _ensure_mesh_asset(asset_el, f"yaskawa_{stem}", os.path.join(mdir, f"{stem}.stl"))

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        # Signature Yaskawa industrial cobalt blue (with subtle player accent stripe on elbow badge)
        blue = self.YASKAWA_BLUE
        dark = self.YASKAWA_DARK

        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )
        ET.SubElement(
            base,
            "geom",
            name=f"{prefix}base_vis",
            type="mesh",
            mesh="yaskawa_base_casting",
            rgba=dark,
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            base,
            "geom",
            name=f"{prefix}base_col",
            type="cylinder",
            pos="0 0 0.090",
            size="0.082 0.090",
            rgba=dark,
            group="3",
        )

        # 1. S-axis rotating turret (z = 0.180 -> shoulder at x=+0.040, z=0.330)
        s_link = ET.SubElement(base, "body", name=f"{prefix}s_link", pos="0 0 0.180", gravcomp="1")
        ET.SubElement(
            s_link, "joint", name=f"{prefix}joint_s", type="hinge", axis="0 0 1",
            range="-2.967 2.967", damping="3.5", armature="0.045",
        )
        ET.SubElement(
            s_link, "geom", name=f"{prefix}s_vis", type="mesh", mesh="yaskawa_s_turret",
            rgba=blue, contype="0", conaffinity="0",
        )
        ET.SubElement(
            s_link, "geom", name=f"{prefix}s_col", type="capsule", fromto="0 0 0.02 0.040 0 0.145",
            size="0.062", mass="5.2", group="3",
        )

        # 2. L-axis lower arm (0.445 m)
        l_link = ET.SubElement(s_link, "body", name=f"{prefix}l_link", pos="0.040 0 0.150", gravcomp="1")
        ET.SubElement(
            l_link, "joint", name=f"{prefix}joint_l", type="hinge", axis="0 1 0",
            range="-1.134 2.530", damping="4.0", armature="0.050",
        )
        ET.SubElement(
            l_link, "geom", name=f"{prefix}l_vis", type="mesh", mesh="yaskawa_lower_arm_casting",
            rgba=blue, contype="0", conaffinity="0",
        )
        # Side Yaskawa nameplate / player-color trim badge
        ET.SubElement(
            l_link, "geom", name=f"{prefix}l_badge", type="box", pos="0 0.056 0.220",
            size="0.018 0.002 0.095", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            l_link, "geom", name=f"{prefix}l_badge2", type="box", pos="0 -0.056 0.220",
            size="0.018 0.002 0.095", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            l_link, "geom", name=f"{prefix}l_col", type="capsule", fromto="0 0 0 0 0 0.445",
            size="0.048", mass="4.6", group="3",
        )

        # 3. U-axis elbow casting + rear Sigma-7 servo motor cowling
        u_link = ET.SubElement(l_link, "body", name=f"{prefix}u_link", pos="0 0 0.445", gravcomp="1")
        ET.SubElement(
            u_link, "joint", name=f"{prefix}joint_u", type="hinge", axis="0 1 0",
            range="-1.220 3.310", damping="3.2", armature="0.038",
        )
        ET.SubElement(
            u_link, "geom", name=f"{prefix}u_vis", type="mesh", mesh="yaskawa_elbow_housing",
            rgba=blue, contype="0", conaffinity="0",
        )
        ET.SubElement(
            u_link, "geom", name=f"{prefix}u_motor_cap", type="cylinder", pos="-0.140 0 0.040",
            quat="0.707107 0 0.707107 0", size="0.043 0.012", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            u_link, "geom", name=f"{prefix}u_col", type="capsule", fromto="-0.08 0 0.03 0.015 0 0.155",
            size="0.044", mass="3.4", group="3",
        )

        # 4. R-axis inline forearm roll (0.280 m; total elbow-to-wrist = 0.160 + 0.280 = 0.440 m)
        r_link = ET.SubElement(u_link, "body", name=f"{prefix}r_link", pos="0.015 0 0.160", gravcomp="1")
        ET.SubElement(
            r_link, "joint", name=f"{prefix}joint_r", type="hinge", axis="0 0 1",
            range="-3.310 3.310", damping="1.8", armature="0.020",
        )
        ET.SubElement(
            r_link, "geom", name=f"{prefix}r_vis", type="mesh", mesh="yaskawa_forearm_casting",
            rgba=blue, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_link, "geom", name=f"{prefix}r_col", type="capsule", fromto="0 0 0 0 0 0.280",
            size="0.034", mass="2.1", group="3",
        )

        # 5. B-axis compact wrist bend (0.065 m + 0.015 m flange = 0.080 m)
        b_link = ET.SubElement(r_link, "body", name=f"{prefix}b_link", pos="0 0 0.280", gravcomp="1")
        ET.SubElement(
            b_link, "joint", name=f"{prefix}joint_b", type="hinge", axis="0 1 0",
            range="-2.356 2.356", damping="1.4", armature="0.014",
        )
        ET.SubElement(
            b_link, "geom", name=f"{prefix}b_vis", type="mesh", mesh="yaskawa_wrist_clevis",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            b_link, "geom", name=f"{prefix}b_col", type="capsule", fromto="0 0 0 0 0 0.060",
            size="0.028", mass="0.9", group="3",
        )

        # 6. T-axis ultra-fast 1000 deg/s tool flange twist
        t_link = ET.SubElement(b_link, "body", name=f"{prefix}t_link", pos="0 0 0.065", gravcomp="1")
        ET.SubElement(
            t_link, "joint", name=f"{prefix}joint_t", type="hinge", axis="0 0 1",
            range="-6.283 6.283", damping="0.8", armature="0.014",
        )
        ET.SubElement(
            t_link, "geom", name=f"{prefix}t_flange", type="cylinder", pos="0 0 0.0075",
            size="0.026 0.0075", mass="0.35", rgba="0.72 0.74 0.77 1.0",
        )

        # High-bandwidth Sigma-7 industrial servo PD actuators
        joint_specs = [
            (f"{prefix}joint_s", f"{prefix}act_s", -2.967, 2.967, 1500, 85, 180),
            (f"{prefix}joint_l", f"{prefix}act_l", -1.134, 2.530, 1650, 95, 200),
            (f"{prefix}joint_u", f"{prefix}act_u", -1.220, 3.310, 1350, 75, 150),
            (f"{prefix}joint_r", f"{prefix}act_r", -3.310, 3.310,  750, 38,  70),
            (f"{prefix}joint_b", f"{prefix}act_b", -2.356, 2.356,  650, 32,  60),
            (f"{prefix}joint_t", f"{prefix}act_t", -6.283, 6.283,  420, 20,  35),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        for jname, aname, lo, hi, kp, kv, tau in joint_specs:
            ET.SubElement(
                actuator_el,
                "general",
                name=aname,
                joint=jname,
                biastype="affine",
                gainprm=f"{kp}",
                biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}",
                forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(aname)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}base", body2=f"{prefix}s_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}s_link", body2=f"{prefix}l_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}u_link", body2=f"{prefix}b_link")

        flange = ET.SubElement(t_link, "body", name=f"{prefix}flange", pos="0 0 0.015", gravcomp="1")
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)

        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el,
                "joint",
                name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint",
                joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )

        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=self.default_home_qpos.copy(),
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=np.array([20.0, 17.0, 20.0, 42.0, 40.0, 65.0], dtype=np.float64),
            actuator_kp=np.array([s[4] for s in joint_specs], dtype=np.float64),
            actuator_kv=np.array([s[5] for s in joint_specs], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


class UR5eRobot(RobotSpec):
    """Realistic Universal Robots UR5e 6-DOF collaborative robot (850 mm reach).

    Exact UR5e offset-shoulder & offset-wrist kinematics:
      - d1 = 0.1625 m, shoulder lateral offset = +0.138 m
      - upper arm a2 = 0.425 m, elbow pullback = -0.131 m
      - forearm a3 = 0.3922 m, wrist_1 lateral offset = +0.126 m (net d4 = 0.133 m)
      - wrist_2 d5 = 0.0997 m, wrist_3 d6 = 0.0996 m
      - Max joint speed: 180 deg/s (3.14 rad/s) across all 6 joints.
    """

    UR_BLUE = "0.33 0.63 0.84 1.0"
    UR_SILVER = "0.80 0.82 0.85 1.0"
    UR_DARK = "0.20 0.22 0.25 1.0"

    @property
    def dof(self) -> int:
        return 6

    @property
    def default_home_qpos(self) -> np.ndarray:
        # Slight pan (-0.32) centers the +0.133m offset wrist near x_world=0;
        # lift + elbow + wrist_1 = -0.55 + 2.15 + 1.5416 = 3.1416 = pi -> tool points straight down!
        return np.array([-0.32, -0.55, 2.15, 1.5416, 0.0, 0.0], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        return np.array([3.14, 3.14, 3.14, 3.14, 3.14, 3.14], dtype=np.float64)

    def add_assets(self, asset_el: ET.Element) -> None:
        mdir = ensure_ur5e_meshes()
        for stem in ("shoulder_housing", "elbow_housing", "wrist_housing"):
            _ensure_mesh_asset(asset_el, f"ur5e_{stem}", os.path.join(mdir, f"{stem}.stl"))

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        blue_cap = self.UR_BLUE
        silver = self.UR_SILVER
        dark = self.UR_DARK

        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}base_flange", type="cylinder",
            pos="0 0 0.012", size="0.075 0.012", rgba=silver,
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}pedestal", type="cylinder",
            pos="0 0 0.055", size="0.060 0.043", rgba=dark,
        )

        # 1. Shoulder Pan (d1 = 0.1625 m)
        sh_pan = ET.SubElement(base, "body", name=f"{prefix}shoulder_link", pos="0 0 0.1625", gravcomp="1")
        ET.SubElement(
            sh_pan, "joint", name=f"{prefix}shoulder_pan", type="hinge", axis="0 0 1",
            range="-6.283 6.283", damping="3.5", armature="0.04",
        )
        ET.SubElement(
            sh_pan, "geom", name=f"{prefix}sh_vis", type="mesh", mesh="ur5e_shoulder_housing",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            sh_pan, "geom", name=f"{prefix}sh_cap_top", type="cylinder", pos="0 0 0.069",
            size="0.058 0.004", rgba=blue_cap, contype="0", conaffinity="0",
        )
        ET.SubElement(
            sh_pan, "geom", name=f"{prefix}sh_col", type="cylinder", pos="0 0 0",
            size="0.058 0.065", mass="3.7", group="3",
        )

        # 2. Shoulder Lift (+0.138 m lateral offset, a2 = 0.425 m anodized silver tube)
        upper = ET.SubElement(sh_pan, "body", name=f"{prefix}upper_arm_link", pos="0 0.138 0", gravcomp="1")
        ET.SubElement(
            upper, "joint", name=f"{prefix}shoulder_lift", type="hinge", axis="0 1 0",
            range="-3.14 3.14", damping="4.0", armature="0.045",
        )
        # Shoulder joint motor housing + iconic UR blue cap on +Y side
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_hub0", type="cylinder", pos="0 0 0",
            quat="0.707107 0.707107 0 0", size="0.056 0.062", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_cap0", type="cylinder", pos="0 0.064 0",
            quat="0.707107 0.707107 0 0", size="0.054 0.004", rgba=blue_cap, contype="0", conaffinity="0",
        )
        # Brushed-silver anodized cylindrical tube + player color ring
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_tube_vis", type="cylinder", pos="0 0 0.2125",
            size="0.043 0.165", rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_ring", type="cylinder", pos="0 0 0.2125",
            size="0.0445 0.018", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        # Outer elbow motor housing on upper arm
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_hub1", type="cylinder", pos="0 0 0.425",
            quat="0.707107 0.707107 0 0", size="0.050 0.056", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_cap1", type="cylinder", pos="0 0.058 0.425",
            quat="0.707107 0.707107 0 0", size="0.048 0.004", rgba=blue_cap, contype="0", conaffinity="0",
        )
        ET.SubElement(
            upper, "geom", name=f"{prefix}ua_col", type="capsule", fromto="0 0 0 0 0 0.425",
            size="0.046", mass="8.39", group="3",
        )

        # 3. Elbow (-0.131 m lateral pullback, a3 = 0.3922 m anodized silver forearm tube)
        fore = ET.SubElement(upper, "body", name=f"{prefix}forearm_link", pos="0 -0.131 0.425", gravcomp="1")
        ET.SubElement(
            fore, "joint", name=f"{prefix}elbow", type="hinge", axis="0 1 0",
            range="-3.14 3.14", damping="3.2", armature="0.038",
        )
        ET.SubElement(
            fore, "geom", name=f"{prefix}fa_hub0", type="mesh", mesh="ur5e_elbow_housing",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            fore, "geom", name=f"{prefix}fa_cap0", type="cylinder", pos="0 -0.056 0",
            quat="0.707107 0.707107 0 0", size="0.046 0.004", rgba=blue_cap, contype="0", conaffinity="0",
        )
        ET.SubElement(
            fore, "geom", name=f"{prefix}fa_tube_vis", type="cylinder", pos="0 0 0.1961",
            size="0.036 0.155", rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            fore, "geom", name=f"{prefix}fa_hub1", type="cylinder", pos="0 0 0.3922",
            quat="0.707107 0.707107 0 0", size="0.038 0.044", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            fore, "geom", name=f"{prefix}fa_col", type="capsule", fromto="0 0 0 0 0 0.3922",
            size="0.038", mass="2.27", group="3",
        )

        # 4. Wrist 1 (+0.126 m lateral offset => net d4 = 0.133 m)
        w1 = ET.SubElement(fore, "body", name=f"{prefix}wrist_1_link", pos="0 0.126 0.3922", gravcomp="1")
        ET.SubElement(
            w1, "joint", name=f"{prefix}wrist_1", type="hinge", axis="0 1 0",
            range="-6.283 6.283", damping="1.5", armature="0.015",
        )
        ET.SubElement(
            w1, "geom", name=f"{prefix}w1_vis", type="mesh", mesh="ur5e_wrist_housing",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            w1, "geom", name=f"{prefix}w1_cap", type="cylinder", pos="0 0.048 0",
            quat="0.707107 0.707107 0 0", size="0.036 0.003", rgba=blue_cap, contype="0", conaffinity="0",
        )
        ET.SubElement(
            w1, "geom", name=f"{prefix}w1_col", type="capsule", fromto="0 -0.03 0 0 0 0.095",
            size="0.035", mass="1.219", group="3",
        )

        # 5. Wrist 2 (d5 = 0.0997 m orthogonal bend)
        w2 = ET.SubElement(w1, "body", name=f"{prefix}wrist_2_link", pos="0 0 0.0997", gravcomp="1")
        ET.SubElement(
            w2, "joint", name=f"{prefix}wrist_2", type="hinge", axis="1 0 0",
            range="-6.283 6.283", damping="1.2", armature="0.012",
        )
        ET.SubElement(
            w2, "geom", name=f"{prefix}w2_joint_drum", type="cylinder", pos="0 0 0",
            quat="0.707107 0 0.707107 0", size="0.036 0.039", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            w2, "geom", name=f"{prefix}w2_hub", type="cylinder", pos="0 0 0.045",
            size="0.036 0.048", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            w2, "geom", name=f"{prefix}w2_cap", type="cylinder", pos="0.041 0 0",
            quat="0.707107 0 0.707107 0", size="0.035 0.003", rgba=blue_cap, contype="0", conaffinity="0",
        )
        ET.SubElement(
            w2, "geom", name=f"{prefix}w2_col", type="capsule", fromto="0 0 0 0 0 0.085",
            size="0.034", mass="1.219", group="3",
        )

        # 6. Wrist 3 (d6 = 0.0996 m stainless tool output flange)
        w3 = ET.SubElement(w2, "body", name=f"{prefix}wrist_3_link", pos="0 0 0.085", gravcomp="1")
        ET.SubElement(
            w3, "joint", name=f"{prefix}wrist_3", type="hinge", axis="0 0 1",
            range="-6.283 6.283", damping="0.8", armature="0.008",
        )
        ET.SubElement(
            w3, "geom", name=f"{prefix}w3_flange", type="cylinder", pos="0 0 0.007",
            size="0.031 0.007", mass="0.188", rgba=silver,
        )

        joint_specs = [
            (f"{prefix}shoulder_pan",  f"{prefix}act_pan",   -6.283, 6.283, 850, 62, 150),
            (f"{prefix}shoulder_lift", f"{prefix}act_lift",  -3.140, 3.140, 950, 70, 150),
            (f"{prefix}elbow",         f"{prefix}act_elbow", -3.140, 3.140, 800, 58, 150),
            (f"{prefix}wrist_1",       f"{prefix}act_w1",    -6.283, 6.283, 420, 28,  28),
            (f"{prefix}wrist_2",       f"{prefix}act_w2",    -6.283, 6.283, 380, 25,  28),
            (f"{prefix}wrist_3",       f"{prefix}act_w3",    -6.283, 6.283, 280, 18,  28),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        for jname, aname, lo, hi, kp, kv, tau in joint_specs:
            ET.SubElement(
                actuator_el,
                "general",
                name=aname,
                joint=jname,
                biastype="affine",
                gainprm=f"{kp}",
                biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}",
                forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(aname)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}base", body2=f"{prefix}shoulder_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}shoulder_link", body2=f"{prefix}upper_arm_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}upper_arm_link", body2=f"{prefix}forearm_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}forearm_link", body2=f"{prefix}wrist_1_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}wrist_1_link", body2=f"{prefix}wrist_2_link")

        flange = ET.SubElement(w3, "body", name=f"{prefix}flange", pos="0 0 0.0146", gravcomp="1")
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)

        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el,
                "joint",
                name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint",
                joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )

        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=self.default_home_qpos.copy(),
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=np.array([15.0, 14.0, 18.0, 30.0, 30.0, 42.0], dtype=np.float64),
            actuator_kp=np.array([s[4] for s in joint_specs], dtype=np.float64),
            actuator_kv=np.array([s[5] for s in joint_specs], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


class FrankaLikeRobot(RobotSpec):
    """7-DOF articulated collaborative manipulator (~0.86m reach)."""

    @property
    def dof(self) -> int:
        return 7

    @property
    def default_home_qpos(self) -> np.ndarray:
        return np.array([0.0, -0.58, 0.0, 2.20, 0.0, 1.5216, 0.0], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        return np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61], dtype=np.float64)

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}pedestal", type="cylinder",
            pos="0 0 0.075", size="0.065 0.075", rgba="0.20 0.22 0.25 1.0",
        )
        links = [
            ("joint1", "0 0 0.150", "0 0 1", -2.90, 2.90, "0 0 0 0 0 0.183", 0.046, 2.8, 650, 52, 87),
            ("joint2", "0 0 0.183", "0 1 0", -1.85, 1.85, "0 0 0 0 0 0.160", 0.042, 2.5, 650, 52, 87),
            ("joint3", "0 0 0.160", "0 0 1", -2.90, 2.90, "0 0 0 0 0 0.165", 0.038, 2.2, 550, 44, 87),
            ("joint4", "0 0 0.165", "0 1 0", -0.20, 2.95, "0 0 0 0 0 0.190", 0.036, 2.0, 550, 44, 87),
            ("joint5", "0 0 0.190", "0 0 1", -2.90, 2.90, "0 0 0 0 0 0.195", 0.032, 1.5, 400, 30, 35),
            ("joint6", "0 0 0.195", "0 1 0", -0.50, 3.10, "0 0 0 0 0 0.085", 0.028, 1.2, 350, 25, 35),
            ("joint7", "0 0 0.085", "0 0 1", -3.05, 3.05, "0 0 0 0 0 0.030", 0.026, 0.7, 250, 16, 20),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        curr = base
        for idx, (jshort, pos, axis, lo, hi, fromto, rad, mass, kp, kv, tau) in enumerate(links):
            bname = f"{prefix}link{idx + 1}"
            jname = f"{prefix}{jshort}"
            curr = ET.SubElement(curr, "body", name=bname, pos=pos, gravcomp="1")
            ET.SubElement(
                curr, "joint", name=jname, type="hinge", axis=axis,
                range=f"{lo:.4f} {hi:.4f}", damping="3.0", armature="0.04",
            )
            rgba = tint_rgba if idx in (1, 3, 5) else "0.86 0.88 0.90 1.0"
            ET.SubElement(
                curr, "geom", name=f"{bname}_geom", type="capsule", fromto=fromto,
                size=f"{rad:.4f}", mass=f"{mass:.3f}", rgba=rgba,
            )
            act_name = f"{prefix}act_{jshort}"
            ET.SubElement(
                actuator_el, "general", name=act_name, joint=jname, biastype="affine",
                gainprm=f"{kp}", biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}", forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(act_name)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}base", body2=f"{prefix}link1")
        flange = ET.SubElement(curr, "body", name=f"{prefix}flange", pos="0 0 0.030", gravcomp="1")
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)
        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el, "joint", name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint", joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )
        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=self.default_home_qpos.copy(),
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=np.array([15.0, 15.0, 15.0, 15.0, 18.0, 18.0, 20.0], dtype=np.float64),
            actuator_kp=np.array([l[8] for l in links], dtype=np.float64),
            actuator_kv=np.array([l[9] for l in links], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


class AgilusR600Robot(RobotSpec):
    """Compact ultra-fast low-inertia 6-DOF tabletop manipulator (~615 mm reach, mounted at y=±0.345m).

    Modeled after KUKA KR 4 R600 AGILUS / ABB IRB 1100-4/0.58:
      - ~10x lower rotational inertia than 850-930mm arms (1.45 kg lower arm, 0.95 kg forearm!)
      - Singularity-free Y-X-Z Cardan wrist (`det(J_wrist) = 1.0` for all top-down grasps!)
      - Max joint velocities: [9.25, 9.23, 9.39, 10.47, 10.47, 13.96] rad/s (530-800 deg/s)
      - Max joint accelerations: [65, 58, 68, 95, 95, 130] rad/s^2
    """

    AGILUS_ORANGE = "0.95 0.42 0.08 1.0"
    AGILUS_WHITE = "0.91 0.92 0.94 1.0"
    AGILUS_DARK = "0.17 0.19 0.22 1.0"

    @property
    def dof(self) -> int:
        return 6

    @property
    def base_board_clearance_m(self) -> float:
        return 0.120  # Base sits compactly at y = ±(0.225 + 0.120) = ±0.345 m!

    @property
    def default_home_qpos(self) -> np.ndarray:
        # -0.88 + 2.30 + 1.7216 = 3.1416 (pi rad -> tool points straight down, parked at y ≈ ±0.26m)
        return np.array([0.0, -0.88, 2.30, 1.7216, 0.0, 0.0], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        return np.array([9.25, 9.23, 9.39, 10.47, 10.47, 13.96], dtype=np.float64)

    @property
    def max_joint_accelerations(self) -> np.ndarray:
        return np.array([65.0, 58.0, 68.0, 95.0, 95.0, 130.0], dtype=np.float64)

    def add_assets(self, asset_el: ET.Element) -> None:
        mdir = ensure_agilus_meshes()
        for stem in ("base", "turret", "lower_arm", "forearm"):
            _ensure_mesh_asset(asset_el, f"agilus_{stem}", os.path.join(mdir, f"{stem}.stl"))

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        orange = self.AGILUS_ORANGE
        pearl = self.AGILUS_WHITE
        dark = self.AGILUS_DARK

        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}base_vis", type="mesh", mesh="agilus_base",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}base_col", type="cylinder",
            pos="0 0 0.065", size="0.056 0.065", rgba=dark, group="3",
        )

        # 1. Turret pan (z = 0.130 -> shoulder at x=+0.025, z=0.245)
        j1_body = ET.SubElement(base, "body", name=f"{prefix}ag_link1", pos="0 0 0.130", gravcomp="1")
        ET.SubElement(
            j1_body, "joint", name=f"{prefix}ag_j1", type="hinge", axis="0 0 1",
            range="-3.14 3.14", damping="1.2", armature="0.014",
        )
        ET.SubElement(
            j1_body, "geom", name=f"{prefix}ag_l1_vis", type="mesh", mesh="agilus_turret",
            rgba=orange, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j1_body, "geom", name=f"{prefix}ag_l1_col", type="capsule", fromto="0 0 0.01 0.025 0 0.11",
            size="0.044", mass="2.1", group="3",
        )

        # 2. Lower arm pitch (0.295 m lightweight hollow casting)
        j2_body = ET.SubElement(j1_body, "body", name=f"{prefix}ag_link2", pos="0.025 0 0.115", gravcomp="1")
        ET.SubElement(
            j2_body, "joint", name=f"{prefix}ag_j2", type="hinge", axis="0 1 0",
            range="-1.85 2.45", damping="1.4", armature="0.015",
        )
        ET.SubElement(
            j2_body, "geom", name=f"{prefix}ag_l2_vis", type="mesh", mesh="agilus_lower_arm",
            rgba=orange, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j2_body, "geom", name=f"{prefix}ag_l2_stripe", type="box", pos="0 0.039 0.147",
            size="0.012 0.002 0.075", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j2_body, "geom", name=f"{prefix}ag_l2_col", type="capsule", fromto="0 0 0 0 0 0.310",
            size="0.035", mass="1.45", group="3",
        )

        # 3. Elbow pitch (0.305 m slim forearm)
        j3_body = ET.SubElement(j2_body, "body", name=f"{prefix}ag_link3", pos="0 0 0.310", gravcomp="1")
        ET.SubElement(
            j3_body, "joint", name=f"{prefix}ag_j3", type="hinge", axis="0 1 0",
            range="-1.60 3.10", damping="1.0", armature="0.011",
        )
        ET.SubElement(
            j3_body, "geom", name=f"{prefix}ag_l3_vis", type="mesh", mesh="agilus_forearm",
            rgba=pearl, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j3_body, "geom", name=f"{prefix}ag_l3_col", type="capsule", fromto="0 0 0 0 0 0.305",
            size="0.028", mass="0.95", group="3",
        )

        # 4-5-6: Singularity-free Y-X-Z Cardan wrist (harmonic-drive reflected rotor armature prevents contact buzz!)
        j4_body = ET.SubElement(j3_body, "body", name=f"{prefix}ag_wrist1", pos="0 0 0.305", gravcomp="1")
        ET.SubElement(
            j4_body, "joint", name=f"{prefix}ag_j4", type="hinge", axis="0 1 0",
            range="-3.14 3.14", damping="1.5", armature="0.020",
        )
        ET.SubElement(
            j4_body, "geom", name=f"{prefix}ag_w1_joint_vis", type="sphere", pos="0 0 0",
            size="0.029", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j4_body, "geom", name=f"{prefix}ag_w1_housing_vis", type="capsule", fromto="0 0 0 0 0 0.038",
            size="0.024", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j4_body, "geom", name=f"{prefix}ag_w1_geom", type="cylinder", pos="0 0 0.018",
            size="0.025 0.022", mass="0.45", rgba=dark, group="3",
        )

        j5_body = ET.SubElement(j4_body, "body", name=f"{prefix}ag_wrist2", pos="0 0 0.038", gravcomp="1")
        ET.SubElement(
            j5_body, "joint", name=f"{prefix}ag_j5", type="hinge", axis="1 0 0",
            range="-2.60 2.60", damping="1.2", armature="0.016",
        )
        ET.SubElement(
            j5_body, "geom", name=f"{prefix}ag_w2_knuckle_vis", type="sphere", pos="0 0 0",
            size="0.0255", rgba=orange, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j5_body, "geom", name=f"{prefix}ag_w2_neck_vis", type="cylinder", pos="0 0 0.014",
            size="0.0225 0.014", rgba=orange, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j5_body, "geom", name=f"{prefix}ag_w2_geom", type="cylinder", pos="0 0 0.014",
            size="0.023 0.016", mass="0.35", rgba=orange, group="3",
        )

        j6_body = ET.SubElement(j5_body, "body", name=f"{prefix}ag_wrist3", pos="0 0 0.028", gravcomp="1")
        ET.SubElement(
            j6_body, "joint", name=f"{prefix}ag_j6", type="hinge", axis="0 0 1",
            range="-6.283 6.283", damping="0.8", armature="0.012",
        )
        ET.SubElement(
            j6_body, "geom", name=f"{prefix}ag_w3_flange", type="cylinder", pos="0 0 0.005",
            size="0.022 0.005", mass="0.18", rgba="0.76 0.78 0.80 1.0",
        )

        joint_specs = [
            (f"{prefix}ag_j1", f"{prefix}act_ag1", -3.14, 3.14, 1050, 56, 110),
            (f"{prefix}ag_j2", f"{prefix}act_ag2", -1.85, 2.45, 1150, 62, 120),
            (f"{prefix}ag_j3", f"{prefix}act_ag3", -1.60, 3.10,  920, 48,  90),
            (f"{prefix}ag_j4", f"{prefix}act_ag4", -3.14, 3.14,  500, 34,  48),
            (f"{prefix}ag_j5", f"{prefix}act_ag5", -2.60, 2.60,  420, 28,  40),
            (f"{prefix}ag_j6", f"{prefix}act_ag6", -6.28, 6.28,  300, 20,  28),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        for jname, aname, lo, hi, kp, kv, tau in joint_specs:
            ET.SubElement(
                actuator_el, "general", name=aname, joint=jname, biastype="affine",
                gainprm=f"{kp}", biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}", forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(aname)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}base", body2=f"{prefix}ag_link1")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_link1", body2=f"{prefix}ag_link2")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_link2", body2=f"{prefix}ag_link3")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_link3", body2=f"{prefix}ag_wrist1")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_link3", body2=f"{prefix}ag_wrist2")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_link3", body2=f"{prefix}ag_wrist3")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_wrist1", body2=f"{prefix}ag_wrist2")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_wrist1", body2=f"{prefix}ag_wrist3")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}ag_wrist2", body2=f"{prefix}ag_wrist3")

        flange = ET.SubElement(j6_body, "body", name=f"{prefix}flange", pos="0 0 0.010", gravcomp="1")
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)
        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el, "joint", name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint", joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )

        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=self.default_home_qpos.copy(),
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=self.max_joint_accelerations,
            actuator_kp=np.array([s[4] for s in joint_specs], dtype=np.float64),
            actuator_kv=np.array([s[5] for s in joint_specs], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


class ScaraSG650Robot(RobotSpec):
    """Yaskawa SG650 / Epson LS6 class ultra-fast 4-DOF industrial SCARA (620 mm planar reach).

    Purpose-built for sub-second tabletop pick-and-place:
      - J1 (0.310m) & J2 (0.310m) swing purely horizontally (zero gravity torque, low inertia!)
      - J3 (0.42 kg hollow vertical Z-quill, 0..0.25m linear stroke at up to 2.2 m/s & 28 m/s^2!)
      - J4 (Theta tool yaw, 25 rad/s)
    """

    SCARA_WHITE = "0.92 0.94 0.97 1.0"
    SCARA_BLUE = "0.06 0.36 0.82 1.0"
    SCARA_DARK = "0.18 0.20 0.24 1.0"

    @property
    def dof(self) -> int:
        return 4

    @property
    def base_board_clearance_m(self) -> float:
        return 0.120  # Mounted at y = ±0.345 m

    @property
    def default_home_qpos(self) -> np.ndarray:
        # Parked on clock side (x_world ≈ +0.21m, y_world ≈ ±0.26m, z_ee ≈ 0.22m), 21cm clear of pedestal
        return np.array([-2.250, 2.200, 0.020, -0.050], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        # [j1 rad/s, j2 rad/s, z_quill m/s, theta rad/s]
        return np.array([12.5, 14.5, 2.20, 25.0], dtype=np.float64)

    @property
    def max_joint_accelerations(self) -> np.ndarray:
        return np.array([85.0, 105.0, 28.0, 180.0], dtype=np.float64)

    def add_assets(self, asset_el: ET.Element) -> None:
        mdir = ensure_scara_meshes()
        for stem in ("pedestal", "link1_arm", "link2_hood"):
            _ensure_mesh_asset(asset_el, f"scara_{stem}", os.path.join(mdir, f"{stem}.stl"))

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        white = self.SCARA_WHITE
        blue = self.SCARA_BLUE
        dark = self.SCARA_DARK

        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}sc_ped_vis", type="mesh", mesh="scara_pedestal",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}sc_ped_col", type="cylinder",
            pos="0 0 0.175", size="0.055 0.175", rgba=dark, group="3",
        )

        # J1: Horizontal planar arm 1 (L1 = 0.310 m along +X at z = 0.350 m)
        l1 = ET.SubElement(base, "body", name=f"{prefix}sc_link1", pos="0 0 0.350", gravcomp="1")
        ET.SubElement(
            l1, "joint", name=f"{prefix}sc_j1", type="hinge", axis="0 0 1",
            range="-2.95 2.95", damping="1.0", armature="0.012",
        )
        ET.SubElement(
            l1, "geom", name=f"{prefix}sc_l1_vis", type="mesh", mesh="scara_link1_arm",
            rgba=white, contype="0", conaffinity="0",
        )
        ET.SubElement(
            l1, "geom", name=f"{prefix}sc_l1_col", type="capsule", fromto="0 0 0 0.310 0 0",
            size="0.036", mass="1.50", group="3",
        )

        # J2: Horizontal planar arm 2 + hood (L2 = 0.310 m along +X at z = +0.045 -> 0.395 m)
        l2 = ET.SubElement(l1, "body", name=f"{prefix}sc_link2", pos="0.310 0 0.045", gravcomp="1")
        ET.SubElement(
            l2, "joint", name=f"{prefix}sc_j2", type="hinge", axis="0 0 1",
            range="-2.98 2.98", damping="0.8", armature="0.008",
        )
        ET.SubElement(
            l2, "geom", name=f"{prefix}sc_l2_vis", type="mesh", mesh="scara_link2_hood",
            rgba=blue, contype="0", conaffinity="0",
        )
        ET.SubElement(
            l2, "geom", name=f"{prefix}sc_l2_badge", type="box", pos="0.155 0.037 0.030",
            size="0.075 0.002 0.015", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            l2, "geom", name=f"{prefix}sc_l2_col", type="capsule", fromto="0 0 0.02 0.310 0 0.02",
            size="0.034", mass="0.95", group="3",
        )

        # J3: Featherweight vertical Z-quill at tip of Link 2 (x = 0.310, z_mount = -0.060 => world z = 0.335 m)
        quill = ET.SubElement(l2, "body", name=f"{prefix}sc_quill", pos="0.310 0 -0.060", gravcomp="1")
        ET.SubElement(
            quill, "joint", name=f"{prefix}sc_z", type="slide", axis="0 0 -1",
            range="0.000 0.235", damping="6.0", armature="0.004",
        )
        ET.SubElement(
            quill, "geom", name=f"{prefix}sc_spline_shaft", type="cylinder", pos="0 0 0.125",
            size="0.012 0.135", mass="0.34", rgba="0.78 0.80 0.84 1.0", contype="0", conaffinity="0",
        )

        # J4: Theta rotation + downward-flipped tool flange (`quat="0 1 0 0"` flips +Z_flange to -Z_world!)
        theta_body = ET.SubElement(quill, "body", name=f"{prefix}sc_theta_link", pos="0 0 0", gravcomp="1")
        ET.SubElement(
            theta_body, "joint", name=f"{prefix}sc_theta", type="hinge", axis="0 0 -1",
            range="-6.283 6.283", damping="0.8", armature="0.012",
        )
        ET.SubElement(
            theta_body, "geom", name=f"{prefix}sc_collar", type="cylinder", pos="0 0 0.006",
            size="0.020 0.006", mass="0.18", rgba=dark,
        )

        joint_specs = [
            (f"{prefix}sc_j1",    f"{prefix}act_sc1",   -2.95, 2.95,  1100, 52, 110),
            (f"{prefix}sc_j2",    f"{prefix}act_sc2",   -2.98, 2.98,   900, 42,  85),
            (f"{prefix}sc_z",     f"{prefix}act_scz",    0.00, 0.235, 3200, 110, 130),
            (f"{prefix}sc_theta", f"{prefix}act_scth",  -6.28, 6.28,   300,  20,  28),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        for jname, aname, lo, hi, kp, kv, tau in joint_specs:
            ET.SubElement(
                actuator_el, "general", name=aname, joint=jname, biastype="affine",
                gainprm=f"{kp}", biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}", forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(aname)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}base", body2=f"{prefix}sc_link1")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}sc_link1", body2=f"{prefix}sc_link2")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}sc_link2", body2=f"{prefix}sc_quill")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}sc_quill", body2=f"{prefix}sc_theta_link")

        flange = ET.SubElement(
            theta_body, "body", name=f"{prefix}flange", pos="0 0 0", quat="0 1 0 0", gravcomp="1"
        )
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)
        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el, "joint", name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint", joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )

        home_q = self.default_home_qpos.copy()
        if base_yaw < 0.0:
            # Mirror elbow toward +X_world (clock side) so Black SCARA's elbow also folds behind y >= +0.32m!
            home_q[0] = -home_q[0]
            home_q[1] = -home_q[1]
            home_q[3] = -home_q[3]

        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=home_q,
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=self.max_joint_accelerations,
            actuator_kp=np.array([s[4] for s in joint_specs], dtype=np.float64),
            actuator_kv=np.array([s[5] for s in joint_specs], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


class FanucLRMate200iDRobot(RobotSpec):
    """Official FANUC LR Mate 200iD high-speed compact 6-axis industrial manipulator (717 mm reach).

    Exact kinematics, link masses, joint limits, effort limits, and velocity limits from official
    Apache-2.0 `FANUC-CORPORATION/fanuc_description` (`lrmate200id_urdf_macro.xacro`):
      - J1: z = 0.330 m, axis (0,0,1), [-180, 180] deg, 450 deg/s (7.854 rad/s), 500 N·m, 5.62 kg
      - J2: x = 0.050 m, axis (0,1,0), [-100, 145] deg, 380 deg/s (6.632 rad/s), 500 N·m, 9.05 kg
      - J3: z = 0.330 m, axis (0,-1,0), [-70, 205] deg, 520 deg/s (9.076 rad/s), 200 N·m, 2.15 kg
      - J4: z = 0.035 m, axis (-1,0,0), [-190, 190] deg, 550 deg/s (9.599 rad/s), 70 N·m, 2.42 kg
      - J5: x = 0.335 m, axis (0,-1,0), [-125, 125] deg, 545 deg/s (9.512 rad/s), 40 N·m, 0.446 kg
      - J6: x = 0.080 m, axis (-1,0,0), [-360, 360] deg, 1000 deg/s (17.453 rad/s), 20 N·m
    """

    FANUC_YELLOW = "0.96 0.77 0.05 1.0"
    FANUC_DARK = "0.18 0.20 0.23 1.0"
    FANUC_RED = "0.84 0.14 0.14 1.0"

    @property
    def dof(self) -> int:
        return 6

    @property
    def base_board_clearance_m(self) -> float:
        return 0.145  # Mounted at y = ±(0.225 + 0.145) = ±0.370 m

    @property
    def default_home_qpos(self) -> np.ndarray:
        # Compact perimeter crouch at y ≈ ±0.265m, z_ee ≈ 0.28m; q2 - q3 - q5 = +pi/2 -> tool straight down!
        return np.array([0.0, -0.92, -1.15, 0.0, -1.3408, 0.0], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        # Official [450, 380, 520, 550, 545, 1000] deg/s
        return np.array([7.8540, 6.6323, 9.0757, 9.5993, 9.5120, 17.4533], dtype=np.float64)

    @property
    def max_joint_accelerations(self) -> np.ndarray:
        return np.array([40.0, 34.0, 48.0, 70.0, 75.0, 125.0], dtype=np.float64)

    def add_assets(self, asset_el: ET.Element) -> None:
        mdir = ensure_fanuc_lrmate_meshes()
        for stem in ("base_casting", "j1_turret", "j2_lower_arm", "j3_elbow", "j4_forearm", "j5_wrist"):
            _ensure_mesh_asset(asset_el, f"fanuc_{stem}", os.path.join(mdir, f"{stem}.stl"))

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        yellow = self.FANUC_YELLOW
        dark = self.FANUC_DARK
        red = self.FANUC_RED

        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}fn_base_vis", type="mesh", mesh="fanuc_base_casting",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            base, "geom", name=f"{prefix}fn_base_col", type="cylinder",
            pos="0 0 0.082", size="0.072 0.082", mass="5.30", rgba=dark, group="3",
        )

        # J1: Turret at z = 0.330 m
        j1_link = ET.SubElement(base, "body", name=f"{prefix}fn_j1_link", pos="0 0 0.330", gravcomp="1")
        ET.SubElement(
            j1_link, "joint", name=f"{prefix}fn_j1", type="hinge", axis="0 0 1",
            range="-3.1416 3.1416", damping="2.6", armature="0.032",
        )
        ET.SubElement(
            j1_link, "geom", name=f"{prefix}fn_j1_vis", type="mesh", mesh="fanuc_j1_turret",
            rgba=yellow, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j1_link, "geom", name=f"{prefix}fn_j1_col", type="capsule", fromto="0 0 -0.145 0.050 0 0.0",
            size="0.056", mass="5.62", group="3",
        )

        # J2: Lower arm at x = +0.050 m (0.330 m along +Z)
        j2_link = ET.SubElement(j1_link, "body", name=f"{prefix}fn_j2_link", pos="0.050 0 0", gravcomp="1")
        ET.SubElement(
            j2_link, "joint", name=f"{prefix}fn_j2", type="hinge", axis="0 1 0",
            range="-1.7453 2.5307", damping="3.2", armature="0.038",
        )
        ET.SubElement(
            j2_link, "geom", name=f"{prefix}fn_j2_vis", type="mesh", mesh="fanuc_j2_lower_arm",
            rgba=yellow, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j2_link, "geom", name=f"{prefix}fn_j2_badge", type="box", pos="0 0.049 0.165",
            size="0.015 0.002 0.082", rgba=red, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j2_link, "geom", name=f"{prefix}fn_j2_player", type="box", pos="0 -0.049 0.165",
            size="0.015 0.002 0.082", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j2_link, "geom", name=f"{prefix}fn_j2_col", type="capsule", fromto="0 0 0 0 0 0.330",
            size="0.044", mass="9.05", group="3",
        )

        # J3: Elbow at z = +0.330 m (`axis="0 -1 0"` per official FANUC URDF!)
        j3_link = ET.SubElement(j2_link, "body", name=f"{prefix}fn_j3_link", pos="0 0 0.330", gravcomp="1")
        ET.SubElement(
            j3_link, "joint", name=f"{prefix}fn_j3", type="hinge", axis="0 -1 0",
            range="-1.2217 3.5779", damping="2.2", armature="0.024",
        )
        ET.SubElement(
            j3_link, "geom", name=f"{prefix}fn_j3_vis", type="mesh", mesh="fanuc_j3_elbow",
            rgba=yellow, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j3_link, "geom", name=f"{prefix}fn_j3_col", type="capsule", fromto="-0.065 0 0.035 0.015 0 0.035",
            size="0.038", mass="2.15", group="3",
        )

        # J4: Inline forearm roll at z = +0.035 m (`axis="-1 0 0"`, extends +0.335 m along +X)
        j4_link = ET.SubElement(j3_link, "body", name=f"{prefix}fn_j4_link", pos="0 0 0.035", gravcomp="1")
        ET.SubElement(
            j4_link, "joint", name=f"{prefix}fn_j4", type="hinge", axis="-1 0 0",
            range="-3.3161 3.3161", damping="1.5", armature="0.020",
        )
        ET.SubElement(
            j4_link, "geom", name=f"{prefix}fn_j4_vis", type="mesh", mesh="fanuc_j4_forearm",
            rgba=yellow, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j4_link, "geom", name=f"{prefix}fn_j4_col", type="capsule", fromto="0 0 0 0.335 0 0",
            size="0.032", mass="2.42", group="3",
        )

        # J5: Wrist pitch at x = +0.335 m (`axis="0 -1 0"`)
        j5_link = ET.SubElement(j4_link, "body", name=f"{prefix}fn_j5_link", pos="0.335 0 0", gravcomp="1")
        ET.SubElement(
            j5_link, "joint", name=f"{prefix}fn_j5", type="hinge", axis="0 -1 0",
            range="-2.1817 2.1817", damping="1.2", armature="0.016",
        )
        ET.SubElement(
            j5_link, "geom", name=f"{prefix}fn_j5_vis", type="mesh", mesh="fanuc_j5_wrist",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            j5_link, "geom", name=f"{prefix}fn_j5_col", type="capsule", fromto="0 0 0 0.068 0 0",
            size="0.026", mass="0.446", group="3",
        )

        # J6: 1000 deg/s flange twist at x = +0.080 m (`axis="-1 0 0"`)
        j6_link = ET.SubElement(j5_link, "body", name=f"{prefix}fn_j6_link", pos="0.080 0 0", gravcomp="1")
        ET.SubElement(
            j6_link, "joint", name=f"{prefix}fn_j6", type="hinge", axis="-1 0 0",
            range="-6.2832 6.2832", damping="0.8", armature="0.012",
        )
        ET.SubElement(
            j6_link, "geom", name=f"{prefix}fn_j6_flange", type="cylinder",
            pos="0.005 0 0", quat="0.7071068 0 0.7071068 0",
            size="0.024 0.005", mass="0.12", rgba="0.75 0.77 0.80 1.0",
        )

        # Official effort limits [500, 500, 200, 70, 40, 20] N·m
        joint_specs = [
            (f"{prefix}fn_j1", f"{prefix}act_fn1", -3.1416, 3.1416, 1550, 80, 500),
            (f"{prefix}fn_j2", f"{prefix}act_fn2", -1.7453, 2.5307, 1750, 92, 500),
            (f"{prefix}fn_j3", f"{prefix}act_fn3", -1.2217, 3.5779, 1300, 68, 200),
            (f"{prefix}fn_j4", f"{prefix}act_fn4", -3.3161, 3.3161,  650, 36,  70),
            (f"{prefix}fn_j5", f"{prefix}act_fn5", -2.1817, 2.1817,  520, 30,  40),
            (f"{prefix}fn_j6", f"{prefix}act_fn6", -6.2832, 6.2832,  340, 20,  20),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        for jname, aname, lo, hi, kp, kv, tau in joint_specs:
            ET.SubElement(
                actuator_el, "general", name=aname, joint=jname, biastype="affine",
                gainprm=f"{kp}", biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}", forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(aname)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}base", body2=f"{prefix}fn_j1_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}fn_j1_link", body2=f"{prefix}fn_j2_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}fn_j2_link", body2=f"{prefix}fn_j3_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}fn_j2_link", body2=f"{prefix}fn_j4_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}fn_j3_link", body2=f"{prefix}fn_j4_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}fn_j4_link", body2=f"{prefix}fn_j5_link")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}fn_j5_link", body2=f"{prefix}fn_j6_link")

        # Rotate flange +90 deg about +Y so flange +Z points out of FANUC +X tool face!
        flange = ET.SubElement(
            j6_link, "body", name=f"{prefix}flange",
            pos="0.010 0 0", quat="0.7071068 0 0.7071068 0", gravcomp="1",
        )
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)
        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el, "joint", name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint", joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )

        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=self.default_home_qpos.copy(),
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=self.max_joint_accelerations,
            actuator_kp=np.array([s[4] for s in joint_specs], dtype=np.float64),
            actuator_kv=np.array([s[5] for s in joint_specs], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


class OpenArmTorsoRobot(RobotSpec):
    """Humanoid dual-shoulder OpenArm v2 upper-body embodiment from `mr_bench` (without UR10 carrier).

    Uses the official Apache-2.0 Enactic `openarm_v2.0` / `mr_bench` meshes, link masses, inertias,
    and calibrated wrist limits (`j6 in [-1.8, 1.8]`, `j7 in [-1.85, 1.85]`).
    - Mounted as a seated/standing humanoid torso at the table edge, shifted laterally by +0.148 m
      so the active 7-DOF right arm sits centered over the board (just like a right-handed human player).
    - Includes the complete mirrored left OpenArm v2 resting naturally beside the torso so future
      bimanual / two-handed play can activate the left 7-DOF chain without changing scene geometry.
    """

    OA_SILVER = "0.78 0.80 0.83 1.0"
    OA_DARK = "0.18 0.20 0.24 1.0"

    @property
    def dof(self) -> int:
        return 7

    @property
    def base_board_clearance_m(self) -> float:
        return 0.108  # Base at y = ±0.333 m (shoulder at y = ±0.315 m, z = 0.222 m -> 0-deg vertical on Ranks 1-6 + full Rank 8 reach!)

    @property
    def default_home_qpos(self) -> np.ndarray:
        # Balanced +X clock/kingside safe-zone flank ready pose (`FK = [±0.260, ∓0.165, 0.125]`, min margin >= 0.26 rad!)
        return np.array([0.78154, 2.28033, -1.31367, 1.60400, 1.16029, 0.96960, 0.76924], dtype=np.float64)

    @property
    def max_joint_velocities(self) -> np.ndarray:
        # Official OpenArm v2 / mr_bench ctrl_limits: [16.755, 16.755, 5.4454, 5.4454, 20.944, 20.944, 20.944] rad/s
        return np.array([16.755, 16.755, 5.4454, 5.4454, 20.944, 20.944, 20.944], dtype=np.float64)

    @property
    def max_joint_accelerations(self) -> np.ndarray:
        return np.array([52.0, 52.0, 38.0, 38.0, 85.0, 85.0, 95.0], dtype=np.float64)

    def add_assets(self, asset_el: ET.Element) -> None:
        bundled_dir, gen_dir = ensure_openarm_meshes()
        _ensure_mesh_asset(asset_el, "openarm_upper_torso", os.path.join(gen_dir, "upper_torso.stl"))
        for stem in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6"):
            fpath = os.path.join(bundled_dir, f"{stem}.stl")
            _ensure_mesh_asset(asset_el, f"openarm_r_{stem}", fpath)
            if stem in ("link3", "link4"):
                _ensure_mesh_asset(asset_el, f"openarm_l_{stem}", fpath)
            else:
                _ensure_mesh_asset(asset_el, f"openarm_l_{stem}", fpath, scale="1 -1 1")

    def build(
        self,
        worldbody_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        equality_el: ET.Element,
        prefix: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        ee_spec: EndEffectorSpec,
        tint_rgba: str,
    ) -> BuiltRobotHandle:
        silver = self.OA_SILVER
        dark = self.OA_DARK

        base = ET.SubElement(
            worldbody_el,
            "body",
            name=f"{prefix}base",
            pos=f"{base_pos[0]:.4f} {base_pos[1]:.4f} {base_pos[2]:.4f}",
            quat=_yaw_to_quat_str(base_yaw),
        )

        # Natural +14 deg inward human torso turn (`quat` for +0.24 rad about +Z) + +0.148m lateral shift
        # centers the active right shoulder across all 64 squares, clock, and capture tray!
        seat = ET.SubElement(base, "body", name=f"{prefix}oa_seat", pos="0.000 0.015 0.000", quat="0.9928086 0 0 0.1197122")
        torso = ET.SubElement(seat, "body", name=f"{prefix}oa_torso", pos="-0.035 0.148 0.000")
        ET.SubElement(
            torso, "geom", name=f"{prefix}oa_torso_vis", type="mesh", mesh="openarm_upper_torso",
            rgba=dark, contype="0", conaffinity="0",
        )
        # Subtle humanoid head/neck sensor pod & player-color chest accent
        ET.SubElement(
            torso, "geom", name=f"{prefix}oa_chest_trim", type="box",
            pos="0.047 0.0 0.200", size="0.003 0.068 0.035", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            torso, "geom", name=f"{prefix}oa_neck_vis", type="cylinder",
            pos="-0.008 0.0 0.340", size="0.026 0.024", rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            torso, "geom", name=f"{prefix}oa_head_vis", type="capsule",
            fromto="-0.008 -0.022 0.390 -0.008 0.022 0.390", size="0.044", rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            torso, "geom", name=f"{prefix}oa_visor_vis", type="box",
            pos="0.032 0.0 0.390", size="0.008 0.038 0.014", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            torso, "geom", name=f"{prefix}oa_torso_col", type="box",
            pos="-0.012 0.0 0.155", size="0.056 0.082 0.150", mass="13.89", rgba=dark, group="3",
        )

        # --- Resting Left OpenArm v2 (static visual pose tucked safely behind table edge, ready for future bimanual!) ---
        l_base = ET.SubElement(torso, "body", name=f"{prefix}oa_left_base", pos="0.030 0.043 0.222")
        ET.SubElement(l_base, "geom", type="mesh", mesh="openarm_l_base_link", rgba=silver, contype="0", conaffinity="0")
        # Posed gently backward & folded at rest (`j1=+0.38` about +Y -> tucked back, `j2=-0.22` abducted out, `j4=+1.15`)
        l_l1 = ET.SubElement(l_base, "body", name=f"{prefix}oa_left_l1", pos="0 0.0625 0", quat="0.982004 0 0.188859 0")
        ET.SubElement(l_l1, "geom", type="mesh", mesh="openarm_l_link1", rgba=silver, contype="0", conaffinity="0")
        l_l2 = ET.SubElement(l_l1, "body", name=f"{prefix}oa_left_l2", pos="0 0.060 0", quat="0.993956 0.109778 0 0")
        ET.SubElement(l_l2, "geom", type="mesh", mesh="openarm_l_link2", rgba=silver, contype="0", conaffinity="0")
        l_l3 = ET.SubElement(l_l2, "body", name=f"{prefix}oa_left_l3", pos="0 0 -0.06625")
        ET.SubElement(l_l3, "geom", type="mesh", mesh="openarm_l_link3", rgba=silver, contype="0", conaffinity="0")
        l_l4 = ET.SubElement(l_l3, "body", name=f"{prefix}oa_left_l4", pos="0 0 -0.15375", quat="0.891568 0 -0.452886 0")
        ET.SubElement(l_l4, "geom", type="mesh", mesh="openarm_l_link4", rgba=dark, contype="0", conaffinity="0")
        l_l5 = ET.SubElement(l_l4, "body", name=f"{prefix}oa_left_l5", pos="0 0 -0.0955")
        ET.SubElement(l_l5, "geom", type="mesh", mesh="openarm_l_link5", rgba=silver, contype="0", conaffinity="0")
        l_l6 = ET.SubElement(l_l5, "body", name=f"{prefix}oa_left_l6", pos="0 0 -0.1205")
        ET.SubElement(l_l6, "geom", type="mesh", mesh="openarm_l_link6", rgba=dark, contype="0", conaffinity="0")

        # --- Active 7-DOF Right OpenArm v2 (`v2.urdf` + `mr_bench` `right_openarm.g` kinematics & dynamics) ---
        r_base = ET.SubElement(torso, "body", name=f"{prefix}oa_right_base", pos="0.052 -0.019 0.222")
        ET.SubElement(
            r_base, "geom", name=f"{prefix}oa_rb_vis", type="mesh", mesh="openarm_r_base_link",
            rgba=silver, contype="0", conaffinity="0",
        )

        # Joint 1: Shoulder pitch (`0 -0.0625 0`, axis `0 -1 0`, [-1.3963, 3.4907])
        r_l1 = ET.SubElement(r_base, "body", name=f"{prefix}oa_r_link1", pos="0 -0.0625 0", gravcomp="1")
        ET.SubElement(
            r_l1, "joint", name=f"{prefix}oa_j1", type="hinge", axis="0 -1 0",
            range="-1.3963 3.4907", damping="1.6", armature="0.018",
        )
        ET.SubElement(
            r_l1, "geom", name=f"{prefix}oa_rl1_vis", type="mesh", mesh="openarm_r_link1",
            rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l1, "geom", name=f"{prefix}oa_rl1_col", type="capsule", fromto="0 -0.01 0 0 -0.06 0",
            size="0.038", mass="1.1417", group="3",
        )

        # Joint 2: Shoulder roll (`0 -0.060 0`, axis `-1 0 0`, [-0.17453, 3.3161])
        r_l2 = ET.SubElement(r_l1, "body", name=f"{prefix}oa_r_link2", pos="0 -0.060 0", gravcomp="1")
        ET.SubElement(
            r_l2, "joint", name=f"{prefix}oa_j2", type="hinge", axis="-1 0 0",
            range="-0.1745 3.3161", damping="1.6", armature="0.018",
        )
        ET.SubElement(
            r_l2, "geom", name=f"{prefix}oa_rl2_vis", type="mesh", mesh="openarm_r_link2",
            rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l2, "geom", name=f"{prefix}oa_rl2_col", type="capsule", fromto="0 0 0 0 0 -0.055",
            size="0.036", mass="0.2775", group="3",
        )

        # Joint 3: Humeral roll (`0 0 -0.06625`, axis `0 0 -1`, [-1.5708, 1.5708])
        r_l3 = ET.SubElement(r_l2, "body", name=f"{prefix}oa_r_link3", pos="0 0 -0.06625", gravcomp="1")
        ET.SubElement(
            r_l3, "joint", name=f"{prefix}oa_j3", type="hinge", axis="0 0 -1",
            range="-1.5708 1.5708", damping="1.4", armature="0.016",
        )
        ET.SubElement(
            r_l3, "geom", name=f"{prefix}oa_rl3_vis", type="mesh", mesh="openarm_r_link3",
            rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l3, "geom", name=f"{prefix}oa_rl3_band", type="cylinder", pos="0 0 -0.080",
            size="0.0355 0.014", rgba=tint_rgba, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l3, "geom", name=f"{prefix}oa_rl3_col", type="capsule", fromto="0 0 -0.01 0 0 -0.145",
            size="0.034", mass="1.0739", group="3",
        )

        # Joint 4: Elbow flexion (`0 0 -0.15375`, axis `0 -1 0`, [0.0, 2.4435])
        r_l4 = ET.SubElement(r_l3, "body", name=f"{prefix}oa_r_link4", pos="0 0 -0.15375", gravcomp="1")
        ET.SubElement(
            r_l4, "joint", name=f"{prefix}oa_j4", type="hinge", axis="0 -1 0",
            range="0.0000 2.4435", damping="1.4", armature="0.016",
        )
        ET.SubElement(
            r_l4, "geom", name=f"{prefix}oa_rl4_vis", type="mesh", mesh="openarm_r_link4",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l4, "geom", name=f"{prefix}oa_rl4_col", type="capsule", fromto="0 0 0 0 0 -0.085",
            size="0.032", mass="0.6349", group="3",
        )

        # Joint 5: Forearm roll (`0 0 -0.0955`, axis `0 0 -1`, [-1.5708, 1.5708])
        r_l5 = ET.SubElement(r_l4, "body", name=f"{prefix}oa_r_link5", pos="0 0 -0.0955", gravcomp="1")
        ET.SubElement(
            r_l5, "joint", name=f"{prefix}oa_j5", type="hinge", axis="0 0 -1",
            range="-1.5708 1.5708", damping="1.0", armature="0.014",
        )
        ET.SubElement(
            r_l5, "geom", name=f"{prefix}oa_rl5_vis", type="mesh", mesh="openarm_r_link5",
            rgba=silver, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l5, "geom", name=f"{prefix}oa_rl5_col", type="capsule", fromto="0 0 -0.01 0 0 -0.110",
            size="0.029", mass="0.6157", group="3",
        )

        # Joint 6: Wrist pitch (`0 0 -0.1205`, axis `0 1 0`, calibrated mr_bench limit [-1.8, 1.8])
        r_l6 = ET.SubElement(r_l5, "body", name=f"{prefix}oa_r_link6", pos="0 0 -0.1205", gravcomp="1")
        ET.SubElement(
            r_l6, "joint", name=f"{prefix}oa_j6", type="hinge", axis="0 1 0",
            range="-1.8000 1.8000", damping="0.9", armature="0.014",
        )
        ET.SubElement(
            r_l6, "geom", name=f"{prefix}oa_rl6_vis", type="mesh", mesh="openarm_r_link6",
            rgba=dark, contype="0", conaffinity="0",
        )
        ET.SubElement(
            r_l6, "geom", name=f"{prefix}oa_rl6_col", type="sphere", pos="0 0 0",
            size="0.026", mass="0.4752", group="3",
        )

        # Joint 7: Wrist deviation/roll (`0 0 0`, axis `1 0 0`, calibrated mr_bench limit [-1.85, 1.85])
        r_l7 = ET.SubElement(r_l6, "body", name=f"{prefix}oa_r_link7", pos="0 0 0", gravcomp="1")
        ET.SubElement(
            r_l7, "joint", name=f"{prefix}oa_j7", type="hinge", axis="1 0 0",
            range="-1.8500 1.8500", damping="0.8", armature="0.012",
        )
        ET.SubElement(
            r_l7, "geom", name=f"{prefix}oa_cuff", type="cylinder", pos="0 0 -0.0225",
            size="0.022 0.0225", mass="0.22", rgba=dark, group="3",
        )

        # Actuators: high-bandwidth PD matching OpenArm v2 Damiao quasi-direct-drive motors (40/40/27/27/7/7/7 N·m;
        # wrist force margins scaled consistently with 250 Hz parallel-jaw tool payload)
        joint_specs = [
            (f"{prefix}oa_j1", f"{prefix}act_oa1", -1.3963, 3.4907, 720, 42, 48),
            (f"{prefix}oa_j2", f"{prefix}act_oa2", -0.1745, 3.3161, 720, 42, 48),
            (f"{prefix}oa_j3", f"{prefix}act_oa3", -1.5708, 1.5708, 560, 32, 35),
            (f"{prefix}oa_j4", f"{prefix}act_oa4",  0.0000, 2.4435, 620, 36, 38),
            (f"{prefix}oa_j5", f"{prefix}act_oa5", -1.5708, 1.5708, 340, 20, 22),
            (f"{prefix}oa_j6", f"{prefix}act_oa6", -1.8000, 1.8000, 340, 20, 22),
            (f"{prefix}oa_j7", f"{prefix}act_oa7", -1.8500, 1.8500, 300, 18, 20),
        ]
        joint_names: List[str] = []
        arm_act_names: List[str] = []
        for jname, aname, lo, hi, kp, kv, tau in joint_specs:
            ET.SubElement(
                actuator_el, "general", name=aname, joint=jname, biastype="affine",
                gainprm=f"{kp}", biasprm=f"0 -{kp} -{kv}",
                ctrlrange=f"{lo:.4f} {hi:.4f}", forcerange=f"-{tau} {tau}",
            )
            joint_names.append(jname)
            arm_act_names.append(aname)

        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_torso", body2=f"{prefix}oa_r_link1")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_torso", body2=f"{prefix}oa_r_link2")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_torso", body2=f"{prefix}oa_r_link3")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link1", body2=f"{prefix}oa_r_link2")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link2", body2=f"{prefix}oa_r_link3")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link3", body2=f"{prefix}oa_r_link4")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link4", body2=f"{prefix}oa_r_link5")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link5", body2=f"{prefix}oa_r_link6")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link5", body2=f"{prefix}oa_r_link7")
        ET.SubElement(contact_el, "exclude", body1=f"{prefix}oa_r_link6", body2=f"{prefix}oa_r_link7")

        # Flip flange 180 deg around +Y (`quat="0 0 1 0"`) so flange +Z points down limb -Z (`0.045 + 0.095 = 0.140m` TCP)
        # and flange +Y aligns with ±X_world (identical yaw convention to all other ChessBench arms!)
        flange = ET.SubElement(
            r_l7, "body", name=f"{prefix}flange",
            pos="0 0 -0.045", quat="0 0 1 0", gravcomp="1",
        )
        grip_acts = ee_spec.attach(flange, actuator_el, tendon_el, contact_el, prefix)
        if len(grip_acts) == 1:
            ET.SubElement(
                equality_el, "joint", name=f"{prefix}finger_sync",
                joint1=f"{prefix}finger_left_joint", joint2=f"{prefix}finger_right_joint",
                polycoef="0 1 0 0 0",
            )

        return BuiltRobotHandle(
            prefix=prefix,
            joint_names=joint_names,
            arm_actuator_names=arm_act_names,
            gripper_actuator_names=grip_acts,
            ee_site_name=f"{prefix}ee_site",
            gripper_body_name=f"{prefix}gripper_base",
            home_qpos=self.default_home_qpos.copy(),
            max_joint_velocities=self.max_joint_velocities,
            max_joint_accelerations=self.max_joint_accelerations,
            actuator_kp=np.array([s[4] for s in joint_specs], dtype=np.float64),
            actuator_kv=np.array([s[5] for s in joint_specs], dtype=np.float64),
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
        )


ROBOT_REGISTRY: Dict[str, type[RobotSpec]] = {
    "fanuc": FanucLRMate200iDRobot,
    "lrmate": FanucLRMate200iDRobot,
    "fanuc_lrmate200id": FanucLRMate200iDRobot,
    "openarm": OpenArmTorsoRobot,
    "agilus": AgilusR600Robot,
    "kuka_agilus": AgilusR600Robot,
    "scara": ScaraSG650Robot,
    "yaskawa": YaskawaGP7Robot,
    "yaskawa_gp7": YaskawaGP7Robot,
    "yaskawa_gp8": YaskawaGP7Robot,
    "ur5e": UR5eRobot,
    "franka": FrankaLikeRobot,
}


def register_robot(name: str, cls: type[RobotSpec]) -> None:
    ROBOT_REGISTRY[name] = cls


def make_robot_spec(robot_type: str) -> RobotSpec:
    if robot_type not in ROBOT_REGISTRY:
        raise ValueError(f"Unknown robot_type {robot_type!r}. Available: {list(ROBOT_REGISTRY)}")
    return ROBOT_REGISTRY[robot_type]()
