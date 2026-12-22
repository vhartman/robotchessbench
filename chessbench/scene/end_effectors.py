"""Modular end-effector definitions for ChessBench (parallel-jaw gripper, suction, custom)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import xml.etree.ElementTree as ET


class EndEffectorSpec(ABC):
    """Abstract end-effector builder attached to the robot wrist flange.

    Convention in wrist mount frame:
    - `+Z` points forward out of the wrist flange toward the tool tip / grasped piece.
    - `+X` and `+Y` span the lateral plane (for parallel-jaw, fingers open/close along `±Y`).
    - Must define `<site name="{prefix}ee_site" .../>` at the tool center point (TCP)
      and `<camera name="{prefix}wrist_cam" .../>` looking toward the TCP.
    """

    @property
    @abstractmethod
    def tcp_offset_z(self) -> float:
        """Distance along local +Z from wrist mount to TCP `ee_site`."""

    @property
    @abstractmethod
    def num_actuators(self) -> int:
        """Number of gripper actuators exposed in MuJoCo `ctrl`."""

    @abstractmethod
    def attach(
        self,
        wrist_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        prefix: str,
    ) -> List[str]:
        """Attach end-effector XML under `wrist_el` and return list of actuator names."""

    @abstractmethod
    def action_to_ctrl(
        self,
        gripper_cmd: float,
        aux_gripper_cmd: Optional[float] = None,
    ) -> List[float]:
        """Map normalized `gripper_cmd` (and optional `aux_gripper_cmd`) in [0.0, 1.0] to actuator ctrl."""


class Robotiq2F85EE(EndEffectorSpec):
    """Robotiq 2F-85 style articulated 4-bar parallel-jaw gripper proportioned for over-the-board chess.

    Features the signature anodized charcoal coupling housing, blue Robotiq status LED strip,
    coupled outer/inner metallic 4-bar visual linkage bars with stainless pivot pins, slim
    precision collision fingers that clear 50 mm chess-square spacing, and grooved high-friction
    silicone fingertip pads with -7.5 mm spring preload for firm Staunton waist grasping.
    """

    MAX_OPEN_HALF = 0.0235  # 2.35 cm per finger => 4.7 cm max inner opening

    @property
    def tcp_offset_z(self) -> float:
        return 0.095

    @property
    def num_actuators(self) -> int:
        return 1

    def attach(
        self,
        wrist_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        prefix: str,
    ) -> List[str]:
        hand = ET.SubElement(
            wrist_el,
            "body",
            name=f"{prefix}gripper_base",
            pos="0 0 0",
            gravcomp="1",
        )
        # Robotiq 2F-85 anodized coupling collar + silver mount ring + chamfered actuator body
        ET.SubElement(
            hand,
            "geom",
            name=f"{prefix}robotiq_coupler",
            type="cylinder",
            pos="0 0 0.005",
            size="0.0235 0.005",
            mass="0.06",
            rgba="0.14 0.15 0.17 1.0",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            hand,
            "geom",
            name=f"{prefix}robotiq_ring",
            type="cylinder",
            pos="0 0 0.011",
            size="0.0245 0.002",
            mass="0.02",
            rgba="0.72 0.75 0.79 1.0",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            hand,
            "geom",
            name=f"{prefix}gripper_palm",
            type="box",
            pos="0 0 0.026",
            size="0.0155 0.0285 0.0135",
            mass="0.21",
            rgba="0.16 0.17 0.20 1.0",
        )
        # Signature Robotiq metallic side plates & blue status LED strips
        for sgn, tag in ((1.0, "f"), (-1.0, "b")):
            ET.SubElement(
                hand,
                "geom",
                name=f"{prefix}robotiq_led_{tag}",
                type="box",
                pos=f"{sgn * 0.0158:.4f} 0 0.020",
                size="0.0012 0.016 0.0025",
                rgba="0.10 0.58 0.96 1.0",
                contype="0",
                conaffinity="0",
            )
            ET.SubElement(
                hand,
                "geom",
                name=f"{prefix}robotiq_plate_{tag}",
                type="box",
                pos=f"{sgn * 0.0146:.4f} 0 0.036",
                size="0.0025 0.024 0.0055",
                rgba="0.58 0.61 0.65 1.0",
                contype="0",
                conaffinity="0",
            )
        # Eye-in-hand wrist camera looking forward (+Z in hand frame)
        ET.SubElement(
            hand,
            "camera",
            name=f"{prefix}wrist",
            pos="0.032 0 0.018",
            quat="0 1 0 0",
            fovy="62",
        )
        # Tool Center Point (TCP) right between the grooved silicone fingertip pads
        ET.SubElement(
            hand,
            "site",
            name=f"{prefix}ee_site",
            pos=f"0 0 {self.tcp_offset_z:.4f}",
            size="0.004",
            rgba="0.1 0.9 0.3 0.0",
        )

        # Dual Robotiq 2F-85 4-bar parallel-translating fingers (+Y left, -Y right)
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            fb = ET.SubElement(
                hand,
                "body",
                name=f"{prefix}{side}_finger",
                pos="0 0 0.042",
                gravcomp="1",
            )
            ET.SubElement(
                fb,
                "joint",
                name=f"{prefix}finger_{side}_joint",
                type="slide",
                axis=f"0 {sgn:.0f} 0",
                range=f"0.000 {self.MAX_OPEN_HALF:.4f}",
                damping="4.0",
                armature="0.01",
            )
            # Slim precision collision finger shank (matches proven neighbor-clearing footprint on 50 mm squares)
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_finger_shank",
                type="box",
                pos=f"0 {sgn * 0.0030:.4f} 0.029",
                size="0.0082 0.0014 0.029",
                mass="0.026",
                rgba="0.20 0.22 0.25 1.0",
            )
            # Robotiq 2F-85 articulated 4-bar visual outer knuckle & metallic coupler link
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_robotiq_outer_bar",
                type="capsule",
                fromto=f"0 {sgn * 0.0095:.4f} 0.002 0 {sgn * 0.0125:.4f} 0.024",
                size="0.0028",
                rgba="0.16 0.18 0.21 1.0",
                contype="0",
                conaffinity="0",
            )
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_robotiq_coupler_bar",
                type="capsule",
                fromto=f"0 {sgn * 0.0125:.4f} 0.024 0 {sgn * 0.0052:.4f} 0.044",
                size="0.0024",
                rgba="0.68 0.71 0.76 1.0",
                contype="0",
                conaffinity="0",
            )
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_robotiq_inner_bar",
                type="capsule",
                fromto=f"0 {sgn * 0.0040:.4f} 0.004 0 {sgn * 0.0058:.4f} 0.038",
                size="0.0022",
                rgba="0.34 0.36 0.40 1.0",
                contype="0",
                conaffinity="0",
            )
            # Stainless steel 4-bar pivot pins (visual)
            for py_p, pz_p, ptag in ((0.0095, 0.002, "p1"), (0.0125, 0.024, "p2"), (0.0052, 0.044, "p3")):
                ET.SubElement(
                    fb,
                    "geom",
                    name=f"{prefix}{side}_robotiq_{ptag}",
                    type="cylinder",
                    pos=f"0 {sgn * py_p:.4f} {pz_p:.4f}",
                    quat="0.707107 0 0.707107 0",
                    size="0.0022 0.0096",
                    rgba="0.80 0.82 0.86 1.0",
                    contype="0",
                    conaffinity="0",
                )
            # High-friction grooved black silicone Robotiq 2F-85 fingertip pad (bottom 11.0 mm below TCP)
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_finger_pad",
                type="box",
                pos=f"0 {sgn * 0.0012:.4f} 0.050",
                size="0.0086 0.0012 0.014",
                mass="0.012",
                rgba="0.10 0.11 0.12 1.0",
                condim="4",
                friction="2.0 0.09 0.025",
                solref="0.005 1.1",
                solimp="0.95 0.99 0.001",
            )

        ET.SubElement(
            contact_el,
            "exclude",
            body1=f"{prefix}left_finger",
            body2=f"{prefix}right_finger",
        )

        # Symmetric differential tendon + high-stiffness rack-and-pinion sync spring
        tend_name = f"{prefix}gripper_tendon"
        fixed = ET.SubElement(tendon_el, "fixed", name=tend_name)
        ET.SubElement(fixed, "joint", joint=f"{prefix}finger_left_joint", coef="0.5")
        ET.SubElement(fixed, "joint", joint=f"{prefix}finger_right_joint", coef="0.5")

        sync_tend = ET.SubElement(
            tendon_el,
            "fixed",
            name=f"{prefix}gripper_sync_tendon",
            stiffness="2600",
            damping="24",
            springlength="0",
        )
        ET.SubElement(sync_tend, "joint", joint=f"{prefix}finger_left_joint", coef="1.0")
        ET.SubElement(sync_tend, "joint", joint=f"{prefix}finger_right_joint", coef="-1.0")

        act_name = f"{prefix}gripper_act"
        ET.SubElement(
            actuator_el,
            "general",
            name=act_name,
            tendon=tend_name,
            biastype="affine",
            gainprm="440",
            biasprm="0 -440 -20",
            ctrlrange=f"-0.0080 {self.MAX_OPEN_HALF:.4f}",
            forcerange="-52 52",
        )
        return [act_name]

    def action_to_ctrl(
        self,
        gripper_cmd: float,
        aux_gripper_cmd: Optional[float] = None,
    ) -> List[float]:
        g = max(0.0, min(1.0, float(gripper_cmd)))
        if g <= 0.85:
            target = (1.0 - g) * self.MAX_OPEN_HALF
        else:
            t_85 = 0.15 * self.MAX_OPEN_HALF
            alpha = (g - 0.85) / 0.15
            target = (1.0 - alpha) * t_85 + alpha * (-0.0075)
        return [target]


class FinRayEE(EndEffectorSpec):
    """Compliant Festo-style Fin Ray Effect adaptive V-ribbed gripper for contoured 3D chess pieces.

    Each finger pairs a synchronized linear carriage with a spring-damped compliant Fin Ray distal
    beam (`finray_*_flex` hinge, stiffness=1.6 N·m/rad) and tapered V-ribbed TPU lattice. When
    closing around tapered 3D Staunton Kings/Queens/Knights or slightly off-center noisy-pose pieces,
    the distal pads passively wrap and conform to the piece's local contour for high-friction wrap grip.
    """

    MAX_OPEN_HALF = 0.0230  # 2.30 cm per finger => 4.6 cm wide adaptive funnel opening clearing 50 mm neighbors

    @property
    def tcp_offset_z(self) -> float:
        return 0.095

    @property
    def num_actuators(self) -> int:
        return 1

    def attach(
        self,
        wrist_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        prefix: str,
    ) -> List[str]:
        hand = ET.SubElement(
            wrist_el,
            "body",
            name=f"{prefix}gripper_base",
            pos="0 0 0",
            gravcomp="1",
        )
        # Compact brushed-aluminum Festo-style linear actuator manifold with signature teal accent
        ET.SubElement(
            hand,
            "geom",
            name=f"{prefix}finray_collar",
            type="cylinder",
            pos="0 0 0.006",
            size="0.022 0.006",
            mass="0.05",
            rgba="0.22 0.24 0.27 1.0",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            hand,
            "geom",
            name=f"{prefix}gripper_palm",
            type="box",
            pos="0 0 0.025",
            size="0.0165 0.030 0.0135",
            mass="0.20",
            rgba="0.72 0.75 0.79 1.0",
        )
        for sgn, tag in ((1.0, "f"), (-1.0, "b")):
            ET.SubElement(
                hand,
                "geom",
                name=f"{prefix}finray_accent_{tag}",
                type="box",
                pos=f"{sgn * 0.0168:.4f} 0 0.025",
                size="0.0012 0.022 0.0040",
                rgba="0.06 0.74 0.78 1.0",
                contype="0",
                conaffinity="0",
            )
        ET.SubElement(
            hand,
            "camera",
            name=f"{prefix}wrist",
            pos="0.032 0 0.018",
            quat="0 1 0 0",
            fovy="62",
        )
        ET.SubElement(
            hand,
            "site",
            name=f"{prefix}ee_site",
            pos=f"0 0 {self.tcp_offset_z:.4f}",
            size="0.004",
            rgba="0.1 0.9 0.3 0.0",
        )

        # Dual Fin Ray Effect fingers: linear carriage + compliant spring-hinged V-ribbed conforming tip!
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            fb = ET.SubElement(
                hand,
                "body",
                name=f"{prefix}{side}_finger",
                pos="0 0 0.042",
                gravcomp="1",
            )
            ET.SubElement(
                fb,
                "joint",
                name=f"{prefix}finger_{side}_joint",
                type="slide",
                axis=f"0 {sgn:.0f} 0",
                range=f"0.000 {self.MAX_OPEN_HALF:.4f}",
                damping="4.0",
                armature="0.01",
            )
            # Proximal Fin Ray mount block & upper V-ribs
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_finger_shank",
                type="box",
                pos=f"0 {sgn * 0.0032:.4f} 0.012",
                size="0.0082 0.0016 0.012",
                mass="0.018",
                rgba="0.18 0.22 0.25 1.0",
            )
            # Visual outer Fin Ray tapered V-spine (proximal) matching full finger width
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_finray_outer_prox",
                type="box",
                pos=f"0 {sgn * 0.0112:.4f} 0.012",
                euler=f"{sgn * 9.5:.1f} 0 0",
                size="0.0084 0.0013 0.011",
                rgba="0.06 0.74 0.78 1.0",
                contype="0",
                conaffinity="0",
            )
            ET.SubElement(
                fb,
                "geom",
                name=f"{prefix}{side}_finray_rib0",
                type="box",
                pos=f"0 {sgn * 0.0076:.4f} 0.008",
                size="0.0080 0.0036 0.0011",
                rgba="0.06 0.74 0.78 1.0",
                contype="0",
                conaffinity="0",
            )

            # Compliant hinged distal Fin Ray segment (passively conforms ±20 deg around tapered Staunton curves!)
            tip = ET.SubElement(
                fb,
                "body",
                name=f"{prefix}{side}_finray_tip",
                pos="0 0 0.022",
                gravcomp="1",
            )
            # Compliant Fin Ray Effect distal hinge (freely conforms ±20 deg around contoured Staunton curves!)
            ET.SubElement(
                tip,
                "joint",
                name=f"{prefix}finray_{side}_flex",
                type="hinge",
                axis="1 0 0",
                range="-0.36 0.36",
                stiffness="2.4",
                damping="0.45",
                armature="0.012",
            )
            # Flexible inner contact spine + high-friction wrap-around elastomer pad (bottom 11.0 mm below TCP!)
            ET.SubElement(
                tip,
                "geom",
                name=f"{prefix}{side}_finray_spine",
                type="box",
                pos=f"0 {sgn * 0.0030:.4f} 0.020",
                size="0.0082 0.0014 0.020",
                mass="0.012",
                rgba="0.10 0.62 0.66 1.0",
            )
            ET.SubElement(
                tip,
                "geom",
                name=f"{prefix}{side}_finger_pad",
                type="box",
                pos=f"0 {sgn * 0.0012:.4f} 0.028",
                size="0.0086 0.0012 0.014",
                mass="0.010",
                rgba="0.10 0.14 0.16 1.0",
                condim="4",
                friction="2.10 0.05 0.025",
                solref="0.005 1.1",
                solimp="0.95 0.99 0.001",
            )
            # Signature tapered Fin Ray outer diagonal beam & 3 angled cross-ribs (visual)
            ET.SubElement(
                tip,
                "geom",
                name=f"{prefix}{side}_finray_outer_dist",
                type="box",
                pos=f"0 {sgn * 0.0064:.4f} 0.020",
                euler=f"{sgn * 9.5:.1f} 0 0",
                size="0.0084 0.0013 0.0205",
                rgba="0.06 0.78 0.82 1.0",
                contype="0",
                conaffinity="0",
            )
            for rib_idx, (rz, ry_c, ry_w) in enumerate(((0.007, 0.0060, 0.0028), (0.018, 0.0051, 0.0021), (0.029, 0.0042, 0.0014))):
                ET.SubElement(
                    tip,
                    "geom",
                    name=f"{prefix}{side}_finray_rib{rib_idx + 1}",
                    type="box",
                    pos=f"0 {sgn * ry_c:.4f} {rz:.4f}",
                    size=f"0.0080 {ry_w:.4f} 0.0011",
                    rgba="0.06 0.78 0.82 1.0",
                    contype="0",
                    conaffinity="0",
                )

        # Exclude internal and opposing Fin Ray finger self-collisions
        for b1, b2 in (
            (f"{prefix}left_finger", f"{prefix}right_finger"),
            (f"{prefix}left_finray_tip", f"{prefix}right_finray_tip"),
            (f"{prefix}left_finger", f"{prefix}left_finray_tip"),
            (f"{prefix}right_finger", f"{prefix}right_finray_tip"),
            (f"{prefix}left_finger", f"{prefix}right_finray_tip"),
            (f"{prefix}right_finger", f"{prefix}left_finray_tip"),
        ):
            ET.SubElement(contact_el, "exclude", body1=b1, body2=b2)

        tend_name = f"{prefix}gripper_tendon"
        fixed = ET.SubElement(tendon_el, "fixed", name=tend_name)
        ET.SubElement(fixed, "joint", joint=f"{prefix}finger_left_joint", coef="0.5")
        ET.SubElement(fixed, "joint", joint=f"{prefix}finger_right_joint", coef="0.5")

        sync_tend = ET.SubElement(
            tendon_el,
            "fixed",
            name=f"{prefix}gripper_sync_tendon",
            stiffness="2600",
            damping="24",
            springlength="0",
        )
        ET.SubElement(sync_tend, "joint", joint=f"{prefix}finger_left_joint", coef="1.0")
        ET.SubElement(sync_tend, "joint", joint=f"{prefix}finger_right_joint", coef="-1.0")

        act_name = f"{prefix}gripper_act"
        ET.SubElement(
            actuator_el,
            "general",
            name=act_name,
            tendon=tend_name,
            biastype="affine",
            gainprm="420",
            biasprm="0 -420 -20",
            ctrlrange=f"-0.0085 {self.MAX_OPEN_HALF:.4f}",
            forcerange="-52 52",
        )
        return [act_name]

    def action_to_ctrl(
        self,
        gripper_cmd: float,
        aux_gripper_cmd: Optional[float] = None,
    ) -> List[float]:
        g = max(0.0, min(1.0, float(gripper_cmd)))
        if g <= 0.85:
            target = (1.0 - g) * self.MAX_OPEN_HALF
        else:
            t_85 = 0.15 * self.MAX_OPEN_HALF
            alpha = (g - 0.85) / 0.15
            target = (1.0 - alpha) * t_85 + alpha * (-0.0080)
        return [target]


# Backward-compatible alias (`ParallelJawEE` upgraded to realistic Robotiq 2F-85!)
ParallelJawEE = Robotiq2F85EE


class SuctionEE(EndEffectorSpec):
    """Industrial vacuum suction probe gripper (fast top-down pick & place)."""

    @property
    def tcp_offset_z(self) -> float:
        return 0.085

    @property
    def num_actuators(self) -> int:
        return 0  # Vacuum engagement handled cleanly via dynamic weld/spring in ChessBenchEnv

    def attach(
        self,
        wrist_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        prefix: str,
    ) -> List[str]:
        cup = ET.SubElement(
            wrist_el,
            "body",
            name=f"{prefix}gripper_base",
            pos="0 0 0",
            gravcomp="1",
        )
        ET.SubElement(
            cup,
            "geom",
            name=f"{prefix}suction_stem",
            type="cylinder",
            pos="0 0 0.038",
            size="0.011 0.035",
            mass="0.18",
            rgba="0.25 0.27 0.30 1.0",
        )
        ET.SubElement(
            cup,
            "geom",
            name=f"{prefix}suction_tip",
            type="cylinder",
            pos="0 0 0.079",
            size="0.0075 0.006",
            mass="0.02",
            rgba="0.15 0.55 0.85 1.0",
            condim="4",
            friction="1.5 0.03 0.01",
        )
        ET.SubElement(
            cup,
            "camera",
            name=f"{prefix}wrist",
            pos="0.030 0 0.018",
            quat="0 1 0 0",
            fovy="62",
        )
        ET.SubElement(
            cup,
            "site",
            name=f"{prefix}ee_site",
            pos=f"0 0 {self.tcp_offset_z:.4f}",
            size="0.005",
            rgba="0.1 0.7 0.95 0.6",
        )
        return []

    def action_to_ctrl(
        self,
        gripper_cmd: float,
        aux_gripper_cmd: Optional[float] = None,
    ) -> List[float]:
        return []


class DualGripHumanEE(EndEffectorSpec):
    """Human-inspired 2-zone hand: front thumb/index precision pinch + rear curling-palm capture pocket!

    Allows holding TWO chess pieces simultaneously in one hand during a capture:
    - Zone 1 (`gripper`, at `x_hand = 0.000, z_tcp = 0.095`): primary precision pinch fingers.
    - Zone 2 (`aux_gripper`, at `x_hand = -0.042, z_pocket = 0.089`): secondary palm-pocket fingers
      offset 4.2 cm behind Zone 1 and recessed 6 mm higher so a captured victim piece can be plucked
      and retained in the palm while Zone 1 picks and places the attacking piece in a single pass!
    """

    MAX_OPEN_HALF = 0.023
    POCKET_OFFSET_X = -0.042
    POCKET_OFFSET_Z = -0.028  # Aligned with rear pocket pad center (z_hand=0.067 vs tcp=0.095; 28 mm higher than front TCP)

    @property
    def tcp_offset_z(self) -> float:
        return 0.095

    @property
    def num_actuators(self) -> int:
        return 2

    def attach(
        self,
        wrist_el: ET.Element,
        actuator_el: ET.Element,
        tendon_el: ET.Element,
        contact_el: ET.Element,
        prefix: str,
    ) -> List[str]:
        hand = ET.SubElement(
            wrist_el,
            "body",
            name=f"{prefix}gripper_base",
            pos="0 0 0",
            gravcomp="1",
        )
        # Sleek compact palm housing covering front pinch (x=0) and rear palm pocket (x=-0.042)
        ET.SubElement(
            hand,
            "geom",
            name=f"{prefix}gripper_palm",
            type="box",
            pos="-0.021 0 0.015",
            size="0.028 0.017 0.011",
            mass="0.24",
            rgba="0.22 0.24 0.27 1.0",
        )
        ET.SubElement(
            hand,
            "camera",
            name=f"{prefix}wrist",
            pos="0.032 0 0.018",
            quat="0 1 0 0",
            fovy="62",
        )
        ET.SubElement(
            hand,
            "site",
            name=f"{prefix}ee_site",
            pos=f"0 0 {self.tcp_offset_z:.4f}",
            size="0.004",
            rgba="0.1 0.9 0.3 0.0",
        )
        ET.SubElement(
            hand,
            "site",
            name=f"{prefix}pocket_site",
            pos=f"{self.POCKET_OFFSET_X:.4f} 0 {self.tcp_offset_z + self.POCKET_OFFSET_Z:.4f}",
            size="0.004",
            rgba="0.95 0.6 0.1 0.5",
        )

        act_names: List[str] = []
        for zone_tag, x_off, z_base, pad_z, pad_hz, shank_hz, act_key in (
            ("finger", 0.000, 0.042, 0.050, 0.014, 0.028, "gripper_act"),
            ("pocket", self.POCKET_OFFSET_X, 0.024, 0.043, 0.012, 0.021, "aux_gripper_act"),
        ):
            for side, sgn, axis_str in (("left", 1.0, "0 1 0"), ("right", -1.0, "0 -1 0")):
                fb = ET.SubElement(
                    hand,
                    "body",
                    name=f"{prefix}{side}_{zone_tag}",
                    pos=f"{x_off:.4f} 0 {z_base:.4f}",
                    gravcomp="1",
                )
                ET.SubElement(
                    fb,
                    "joint",
                    name=f"{prefix}{zone_tag}_{side}_joint",
                    type="slide",
                    axis=axis_str,
                    range=f"0.000 {self.MAX_OPEN_HALF:.4f}",
                    damping="4.0",
                    armature="0.01",
                )
                ET.SubElement(
                    fb,
                    "geom",
                    name=f"{prefix}{side}_{zone_tag}_shank",
                    type="box",
                    pos=f"0 {sgn * 0.0038:.4f} {shank_hz:.4f}",
                    size=f"0.0082 0.0016 {shank_hz:.4f}",
                    mass="0.022",
                    rgba="0.35 0.37 0.40 1.0" if zone_tag == "finger" else "0.42 0.34 0.24 1.0",
                )
                ET.SubElement(
                    fb,
                    "geom",
                    name=f"{prefix}{side}_{zone_tag}_pad",
                    type="box",
                    pos=f"0 {sgn * 0.0012:.4f} {pad_z:.4f}",
                    size=f"0.0086 0.0012 {pad_hz:.4f}",
                    mass="0.010",
                    rgba="0.12 0.12 0.12 1.0",
                    condim="4",
                    friction="2.2 0.08 0.025",
                    solref="0.006 1.2",
                    solimp="0.95 0.99 0.001",
                )

            ET.SubElement(
                contact_el,
                "exclude",
                body1=f"{prefix}left_{zone_tag}",
                body2=f"{prefix}right_{zone_tag}",
            )
            tname = f"{prefix}{zone_tag}_tendon"
            fixed = ET.SubElement(tendon_el, "fixed", name=tname)
            ET.SubElement(fixed, "joint", joint=f"{prefix}{zone_tag}_left_joint", coef="0.5")
            ET.SubElement(fixed, "joint", joint=f"{prefix}{zone_tag}_right_joint", coef="0.5")

            st_sync = ET.SubElement(
                tendon_el,
                "fixed",
                name=f"{prefix}{zone_tag}_sync_tendon",
                stiffness="1500",
                damping="20",
                springlength="0",
            )
            ET.SubElement(st_sync, "joint", joint=f"{prefix}{zone_tag}_left_joint", coef="1.0")
            ET.SubElement(st_sync, "joint", joint=f"{prefix}{zone_tag}_right_joint", coef="-1.0")

            aname = f"{prefix}{act_key}"
            ET.SubElement(
                actuator_el,
                "general",
                name=aname,
                tendon=tname,
                biastype="affine",
                gainprm="340",
                biasprm="0 -340 -18",
                ctrlrange=f"-0.0080 {self.MAX_OPEN_HALF:.4f}",
                forcerange="-48 48",
            )
            act_names.append(aname)

        # Prevent sibling finger/pocket contact chatter inside the same hand
        for fb_a in ("left_finger", "right_finger"):
            for fb_b in ("left_pocket", "right_pocket"):
                ET.SubElement(
                    contact_el,
                    "exclude",
                    body1=f"{prefix}{fb_a}",
                    body2=f"{prefix}{fb_b}",
                )

        return act_names

    def action_to_ctrl(
        self,
        gripper_cmd: float,
        aux_gripper_cmd: Optional[float] = None,
    ) -> List[float]:
        def _map(val: float) -> float:
            g = max(0.0, min(1.0, float(val)))
            if g <= 0.85:
                return (1.0 - g) * self.MAX_OPEN_HALF
            t_85 = 0.15 * self.MAX_OPEN_HALF
            alpha = (g - 0.85) / 0.15
            return (1.0 - alpha) * t_85 + alpha * (-0.0075)

        # Default auxiliary palm pocket to closed/tucked (1.0) when not actively capturing
        g2 = 1.0 if aux_gripper_cmd is None else float(aux_gripper_cmd)
        return [_map(gripper_cmd), _map(g2)]


EE_REGISTRY: Dict[str, type[EndEffectorSpec]] = {
    "robotiq": Robotiq2F85EE,
    "finray": FinRayEE,
    "parallel_jaw": Robotiq2F85EE,
    "suction": SuctionEE,
    "dual_grip": DualGripHumanEE,
}


def register_end_effector(name: str, cls: type[EndEffectorSpec]) -> None:
    EE_REGISTRY[name] = cls


def make_end_effector(ee_type: str) -> EndEffectorSpec:
    if ee_type not in EE_REGISTRY:
        raise ValueError(f"Unknown ee_type {ee_type!r}. Available: {list(EE_REGISTRY)}")
    return EE_REGISTRY[ee_type]()
