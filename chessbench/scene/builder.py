"""Programmatic MJCF scene builder for ChessBench."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from chessbench.chess_core import ChessState, piece_char_info, square_name, square_to_file_rank
from chessbench.config import BoardConfig, Color, GameConfig, PieceType, RandomizationConfig
from .end_effectors import make_end_effector
from .pieces import PieceDimensions, PieceSet, make_piece_set
from .robots import BuiltRobotHandle, make_robot_spec


@dataclass
class PieceInstance:
    """Metadata for a single physical chess piece rigid body in MuJoCo."""

    body_name: str
    joint_name: str
    color: Color
    initial_type: PieceType
    current_type: PieceType
    initial_square: int
    dimensions: PieceDimensions


@dataclass
class BoardGeometry:
    """Continuous metric coordinates (meters) of squares, clock buttons, and capture trays."""

    square_size: float
    board_thickness: float
    border_width: float

    @property
    def playing_half_width(self) -> float:
        return 4.0 * self.square_size

    @property
    def outer_half_width(self) -> float:
        return self.playing_half_width + self.border_width

    @property
    def board_top_z(self) -> float:
        return self.board_thickness

    def square_to_xy(self, sq: int) -> Tuple[float, float]:
        f, r = square_to_file_rank(sq)
        x = (f - 3.5) * self.square_size
        y = (r - 3.5) * self.square_size
        return (x, y)

    def square_center_xyz(self, sq: int, z_offset: float = 0.0) -> np.ndarray:
        x, y = self.square_to_xy(sq)
        return np.array([x, y, self.board_top_z + z_offset], dtype=np.float64)

    def xy_to_square(self, x: float, y: float) -> Tuple[Optional[int], float]:
        """Map (x, y) to `(sq, max_axis_offset_m)`, or `(None, dist_outside)` if off the 8x8 grid."""
        half = 4.0 * self.square_size
        ax = -x if x < 0.0 else x
        ay = -y if y < 0.0 else y
        if ax > half or ay > half:
            dx = ax - half
            dy = ay - half
            return None, (dx if dx > dy else dy)
        s = self.square_size
        f = math.floor(x / s + 4.0)
        if f < 0:
            f = 0
        elif f > 7:
            f = 7
        r = math.floor(y / s + 4.0)
        if r < 0:
            r = 0
        elif r > 7:
            r = 7
        sq = r * 8 + f
        cx = (f - 3.5) * s
        cy = (r - 3.5) * s
        ox = x - cx
        if ox < 0.0:
            ox = -ox
        oy = y - cy
        if oy < 0.0:
            oy = -oy
        return sq, (ox if ox > oy else oy)

    @property
    def clock_center_xy(self) -> Tuple[float, float]:
        return (self.outer_half_width + 0.110, 0.0)

    def clock_button_xyz(self, color: Color) -> np.ndarray:
        cx, _ = self.clock_center_xy
        by = -0.075 if color == Color.WHITE else 0.075
        # Unpressed top surface of clock button is at z = 0.056 m
        return np.array([cx, by, 0.056], dtype=np.float64)

    def capture_slot_xyz(self, capturer: Color, slot_idx: int) -> np.ndarray:
        """Deterministic 4x4 grid of capture tray slots for removed opponent pieces."""
        idx = slot_idx % 16
        col = idx % 4
        row = idx // 4
        tray_cx = -(self.outer_half_width + 0.140)
        tray_cy = -0.125 if capturer == Color.WHITE else 0.125
        spacing = 0.042
        x = tray_cx + (col - 1.5) * spacing
        y_sign = -1.0 if capturer == Color.WHITE else 1.0
        y = tray_cy + y_sign * (row - 1.5) * spacing
        # Tray floor top is at z = 0.006 m
        return np.array([x, y, 0.006], dtype=np.float64)

    def is_in_offboard_zone(self, x: float, y: float) -> bool:
        """True if (x, y) is safely outside the 8x8 playing grid (including border clearance)."""
        margin = self.playing_half_width + 0.012
        return abs(x) > margin or abs(y) > margin


@dataclass
class BuiltScene:
    """Compiled MuJoCo model, XML string, and semantic handles."""

    xml_string: str
    model: mujoco.MjModel
    geometry: BoardGeometry
    piece_set: PieceSet
    pieces: List[PieceInstance]
    robots: Dict[Color, Optional[BuiltRobotHandle]] = field(default_factory=dict)
    clock_joint_names: Dict[Color, str] = field(default_factory=dict)
    clock_led_geom_names: Dict[Color, str] = field(default_factory=dict)


def _lookat_quat_str(cam_pos: Tuple[float, float, float], target: Tuple[float, float, float]) -> str:
    """Compute MuJoCo camera quaternion (`w x y z`) looking from `cam_pos` to `target` with +Z up."""
    p = np.array(cam_pos, dtype=np.float64)
    t = np.array(target, dtype=np.float64)
    forward = t - p
    forward /= np.linalg.norm(forward)
    # In MuJoCo camera frame: -Z is optical forward, +X is right, +Y is up
    z_cam = -forward
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(z_cam, up_world)) > 0.999:
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_cam = np.cross(up_world, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    rot = np.column_stack((x_cam, y_cam, z_cam))
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}"


def _euler_xyz_quat_str(rx: float, ry: float, rz: float) -> str:
    """Convert small XYZ Euler rotation (radians) into MuJoCo quaternion string `w x y z`."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = Rz @ Ry @ Rx
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.flatten())
    return f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}"


def _rgb_str(rgb: Tuple[float, float, float], alpha: Optional[float] = None) -> str:
    r, g, b = (float(np.clip(c, 0.02, 0.99)) for c in rgb)
    if alpha is None:
        return f"{r:.3f} {g:.3f} {b:.3f}"
    return f"{r:.3f} {g:.3f} {b:.3f} {float(alpha):.2f}"


def _spawn_tabletop_clutter(
    worldbody: ET.Element,
    rng: np.random.Generator,
    outer_hw: float,
    num_objects: int,
) -> None:
    """Spawn non-colliding realistic tabletop distractor clutter visible in RGB-D & broadcast cameras."""
    placed_xy: List[Tuple[float, float]] = []
    # Keep strictly outside:
    # - chessboard (`|x|<=outer_hw+0.025, |y|<=outer_hw+0.025`)
    # - capture trays (`x in [-0.47, -0.24], |y|<=0.25`)
    # - chess clock (`x in [0.25, 0.45], |y|<=0.155`)
    # - robot base pedestals (`|x|<=0.18, |y|>=0.28`)
    def _is_clear(cx: float, cy: float) -> bool:
        if abs(cx) < outer_hw + 0.060 and abs(cy) < outer_hw + 0.060:
            return False
        if -0.49 <= cx <= -0.22 and abs(cy) <= 0.255:
            return False
        if 0.23 <= cx <= 0.46 and abs(cy) <= 0.165:
            return False
        if abs(cx) <= 0.19 and abs(cy) >= 0.27:
            return False
        for px, py in placed_xy:
            if float(np.hypot(cx - px, cy - py)) < 0.095:
                return False
        return True

    clutter_kinds = ("mug", "book", "scoresheet", "pen", "coaster", "block", "bottle")
    for idx in range(max(0, int(num_objects))):
        chosen_xy = None
        for _ in range(40):
            # Bias ~60% of clutter inside overhead camera FOV (`[-0.42..0.42]`) and ~40% on outer table
            if rng.random() < 0.65:
                cx = float(rng.uniform(-0.43, 0.43))
                cy = float(rng.uniform(-0.42, 0.42))
            else:
                cx = float(rng.uniform(-0.60, 0.60))
                cy = float(rng.uniform(-0.62, 0.62))
            if _is_clear(cx, cy):
                chosen_xy = (cx, cy)
                break
        if chosen_xy is None:
            continue
        placed_xy.append(chosen_xy)
        cx, cy = chosen_xy
        yaw = float(rng.uniform(-np.pi, np.pi))
        q_str = f"{np.cos(0.5 * yaw):.5f} 0 0 {np.sin(0.5 * yaw):.5f}"
        kind = clutter_kinds[int(rng.integers(0, len(clutter_kinds)))]
        col = tuple(float(v) for v in rng.uniform(0.14, 0.90, size=3))
        cbody = ET.SubElement(worldbody, "body", name=f"clutter_{idx}_{kind}", pos=f"{cx:.4f} {cy:.4f} 0", quat=q_str)

        if kind == "mug":
            r_mug = float(rng.uniform(0.026, 0.036))
            h_mug = float(rng.uniform(0.036, 0.052))
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_body", type="cylinder",
                pos=f"0 0 {h_mug:.4f}", size=f"{r_mug:.4f} {h_mug:.4f}",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_coffee", type="cylinder",
                pos=f"0 0 {2.0 * h_mug - 0.004:.4f}", size=f"{r_mug * 0.86:.4f} 0.0045",
                rgba="0.16 0.10 0.07 1.0", contype="0", conaffinity="0",
            )
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_handle", type="box",
                pos=f"{r_mug + 0.008:.4f} 0 {h_mug:.4f}", size="0.008 0.004 0.018",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )
        elif kind == "book":
            sx = float(rng.uniform(0.045, 0.072))
            sy = float(rng.uniform(0.060, 0.090))
            sz = float(rng.uniform(0.008, 0.018))
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_cover", type="box",
                pos=f"0 0 {sz:.4f}", size=f"{sx:.4f} {sy:.4f} {sz:.4f}",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_pages", type="box",
                pos=f"0.002 0 {sz:.4f}", size=f"{sx * 0.94:.4f} {sy * 0.94:.4f} {sz * 0.78:.4f}",
                rgba="0.93 0.91 0.85 1.0", contype="0", conaffinity="0",
            )
        elif kind == "scoresheet":
            sx = float(rng.uniform(0.048, 0.075))
            sy = float(rng.uniform(0.065, 0.095))
            tint = float(rng.uniform(0.82, 0.96))
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_sheet", type="box",
                pos="0 0 0.0012", size=f"{sx:.4f} {sy:.4f} 0.0012",
                rgba=_rgb_str((tint, tint * 0.98, tint * 0.92), 1.0), contype="0", conaffinity="0",
            )
        elif kind == "pen":
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_pen", type="capsule",
                fromto="-0.065 0 0.005 0.065 0 0.005", size="0.0045",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )
        elif kind == "coaster":
            rc = float(rng.uniform(0.036, 0.050))
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_coaster", type="cylinder",
                pos="0 0 0.0025", size=f"{rc:.4f} 0.0025",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )
        elif kind == "bottle":
            rb = float(rng.uniform(0.022, 0.030))
            hb = float(rng.uniform(0.055, 0.085))
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_bot", type="cylinder",
                pos=f"0 0 {hb:.4f}", size=f"{rb:.4f} {hb:.4f}",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_cap", type="cylinder",
                pos=f"0 0 {2.0 * hb + 0.008:.4f}", size=f"{rb * 0.45:.4f} 0.008",
                rgba="0.88 0.88 0.90 1.0", contype="0", conaffinity="0",
            )
        else:
            sx = float(rng.uniform(0.016, 0.034))
            sy = float(rng.uniform(0.016, 0.034))
            sz = float(rng.uniform(0.012, 0.032))
            ET.SubElement(
                cbody, "geom", name=f"clutter_{idx}_blk", type="box",
                pos=f"0 0 {sz:.4f}", size=f"{sx:.4f} {sy:.4f} {sz:.4f}",
                rgba=_rgb_str(col, 1.0), contype="0", conaffinity="0",
            )


def build_chess_scene(config: GameConfig) -> BuiltScene:
    """Construct complete MJCF XML and compile `mujoco.MjModel` from `GameConfig`."""
    bcfg: BoardConfig = config.board
    rcfg_dom: RandomizationConfig = config.randomization
    rng_dom = np.random.default_rng(int(config.seed) * 7919 + 1337)
    geom = BoardGeometry(
        square_size=bcfg.square_size,
        board_thickness=bcfg.board_thickness,
        border_width=bcfg.border_width,
    )
    piece_set = make_piece_set(bcfg)
    initial_chess = ChessState.from_fen(config.starting_fen)

    mujoco_el = ET.Element("mujoco", model="chessbench")
    ET.SubElement(
        mujoco_el,
        "compiler",
        angle="radian",
        autolimits="true",
    )
    opt_el = ET.SubElement(
        mujoco_el,
        "option",
        timestep=f"{config.sim_dt:.5f}",
        gravity="0 0 -9.81",
        integrator="implicitfast",
        cone="elliptic",
        impratio="5",
    )
    # Multi-point CCD flat-face contact manifold eliminates Cylinder-Box single-point rocking/vibration!
    ET.SubElement(opt_el, "flag", multiccd="enable")
    visual_el = ET.SubElement(mujoco_el, "visual")
    ET.SubElement(visual_el, "global", offwidth="1280", offheight="960")

    if rcfg_dom.enabled and rcfg_dom.randomize_lighting:
        # Keep camera headlight restrained so overhead RGB-D never blows out white squares/pieces
        amb_base = float(rng_dom.uniform(0.12, 0.22))
        dif_base = float(rng_dom.uniform(0.06, 0.16))
        tint_w = rng_dom.uniform(0.92, 1.05, size=3)
        head_amb = _rgb_str(tuple(amb_base * tint_w))
        head_dif = _rgb_str(tuple(dif_base * tint_w))
        head_spec = _rgb_str(tuple(float(rng_dom.uniform(0.02, 0.08)) * np.ones(3)))
    else:
        head_amb = "0.18 0.18 0.20"
        head_dif = "0.12 0.12 0.12"
        head_spec = "0.05 0.05 0.05"
    ET.SubElement(visual_el, "headlight", ambient=head_amb, diffuse=head_dif, specular=head_spec)
    ET.SubElement(visual_el, "quality", shadowsize="2048")

    asset_el = ET.SubElement(mujoco_el, "asset")
    if rcfg_dom.enabled and rcfg_dom.randomize_textures:
        sky1 = _rgb_str(tuple(rng_dom.uniform(0.08, 0.45, size=3)))
        sky2 = _rgb_str(tuple(rng_dom.uniform(0.03, 0.22, size=3)))
        tbl_palettes = [
            ((0.24, 0.25, 0.28), (0.20, 0.21, 0.24)),  # studio slate
            ((0.52, 0.37, 0.24), (0.44, 0.30, 0.18)),  # warm oak
            ((0.30, 0.21, 0.15), (0.24, 0.16, 0.11)),  # dark walnut
            ((0.72, 0.70, 0.66), (0.64, 0.62, 0.58)),  # light lab laminate
            ((0.18, 0.32, 0.25), (0.14, 0.26, 0.20)),  # casino felt green
            ((0.22, 0.28, 0.38), (0.17, 0.22, 0.31)),  # navy workshop mat
            ((0.58, 0.55, 0.50), (0.49, 0.46, 0.42)),  # concrete stone
        ]
        t_rgb1, t_rgb2 = tbl_palettes[int(rng_dom.integers(0, len(tbl_palettes)))]
        t_rgb1 = tuple(float(np.clip(c + rng_dom.uniform(-0.06, 0.06), 0.05, 0.92)) for c in t_rgb1)
        t_rgb2 = tuple(float(np.clip(c + rng_dom.uniform(-0.06, 0.06), 0.04, 0.88)) for c in t_rgb2)
        tbl_builtin = str(rng_dom.choice(["flat", "checker", "gradient"]))
        tbl_mark = str(rng_dom.choice(["none", "random", "edge"]))
        tbl_refl = f"{float(rng_dom.uniform(0.02, 0.22)):.2f}"
        tbl_tex_attrs = {
            "name": "table_tex",
            "type": "2d",
            "builtin": tbl_builtin,
            "rgb1": _rgb_str(t_rgb1),
            "rgb2": _rgb_str(t_rgb2),
            "width": "128",
            "height": "128",
        }
        if tbl_mark != "none":
            tbl_tex_attrs["mark"] = tbl_mark
            tbl_tex_attrs["markrgb"] = _rgb_str(tuple(rng_dom.uniform(0.10, 0.85, size=3)))
    else:
        sky1 = "0.16 0.19 0.24"
        sky2 = "0.06 0.07 0.10"
        tbl_refl = "0.04"
        tbl_tex_attrs = {
            "name": "table_tex",
            "type": "2d",
            "builtin": "flat",
            "rgb1": "0.24 0.25 0.28",
            "width": "64",
            "height": "64",
        }

    ET.SubElement(
        asset_el,
        "texture",
        name="skybox",
        type="skybox",
        builtin="gradient",
        rgb1=sky1,
        rgb2=sky2,
        width="256",
        height="256",
    )
    ET.SubElement(asset_el, "texture", **tbl_tex_attrs)
    ET.SubElement(
        asset_el,
        "material",
        name="table_mat",
        texture="table_tex",
        texrepeat="6 6" if (rcfg_dom.enabled and rcfg_dom.randomize_textures) else "1 1",
        reflectance=tbl_refl,
    )
    piece_set.add_assets(asset_el)

    worldbody = ET.SubElement(mujoco_el, "worldbody")
    actuator_el = ET.SubElement(mujoco_el, "actuator")
    tendon_el = ET.SubElement(mujoco_el, "tendon")
    contact_el = ET.SubElement(mujoco_el, "contact")
    equality_el = ET.SubElement(mujoco_el, "equality")

    # Studio / randomized lighting (budget-normalized so overhead board highlights never clip to pure white)
    if rcfg_dom.enabled and rcfg_dom.randomize_lighting:
        kx, ky, kz = float(rng_dom.uniform(-0.85, 0.85)), float(rng_dom.uniform(-0.85, 0.85)), float(rng_dom.uniform(1.20, 2.00))
        fx, fy, fz = float(rng_dom.uniform(-0.85, 0.85)), float(rng_dom.uniform(-0.85, 0.85)), float(rng_dom.uniform(1.10, 1.85))
        use_accent = bool(rng_dom.random() < 0.65)
        raw_k = float(rng_dom.uniform(0.50, 0.85))
        raw_f = float(rng_dom.uniform(0.22, 0.48))
        raw_a = float(rng_dom.uniform(0.12, 0.30)) if use_accent else 0.0
        target_total = float(rng_dom.uniform(0.62, 0.86))
        scale_l = target_total / max(raw_k + raw_f + raw_a, 1e-6)
        kd_mag, fd_mag, ad_mag = raw_k * scale_l, raw_f * scale_l, raw_a * scale_l
        k_temp = rng_dom.uniform(0.86, 1.06, size=3)
        f_temp = rng_dom.uniform(0.86, 1.08, size=3)
        ET.SubElement(
            worldbody, "light", name="key_light",
            pos=f"{kx:.3f} {ky:.3f} {kz:.3f}",
            dir=f"{-kx * 0.45:.3f} {-ky * 0.45:.3f} -1.0",
            diffuse=_rgb_str(tuple(kd_mag * k_temp)),
            specular="0.18 0.18 0.18",
            castshadow="true",
        )
        ET.SubElement(
            worldbody, "light", name="fill_light",
            pos=f"{fx:.3f} {fy:.3f} {fz:.3f}",
            dir=f"{-fx * 0.45:.3f} {-fy * 0.45:.3f} -1.0",
            diffuse=_rgb_str(tuple(fd_mag * f_temp)),
            specular="0.10 0.10 0.10",
            castshadow="false",
        )
        if use_accent:
            ax, ay, az = float(rng_dom.uniform(-1.0, 1.0)), float(rng_dom.uniform(-1.0, 1.0)), float(rng_dom.uniform(0.90, 1.55))
            ET.SubElement(
                worldbody, "light", name="accent_light",
                pos=f"{ax:.3f} {ay:.3f} {az:.3f}",
                dir=f"{-ax * 0.55:.3f} {-ay * 0.55:.3f} -1.0",
                diffuse=_rgb_str(tuple(ad_mag * rng_dom.uniform(0.84, 1.08, size=3))),
                specular="0.08 0.08 0.08",
                castshadow="false",
            )
    else:
        ET.SubElement(worldbody, "light", name="key_light", pos="0.35 -0.45 1.55", dir="-0.18 0.22 -1", diffuse="0.58 0.56 0.52", specular="0.14 0.14 0.14", castshadow="true")
        ET.SubElement(worldbody, "light", name="fill_light", pos="-0.4 0.5 1.4", dir="0.2 -0.25 -1", diffuse="0.24 0.26 0.30", specular="0.06 0.06 0.06", castshadow="false")

    # Table surface at z = 0
    ET.SubElement(
        worldbody,
        "geom",
        name="table_top",
        type="box",
        pos="0 0 -0.025",
        size="0.68 0.72 0.025",
        material="table_mat",
        condim="4",
        friction="0.9 0.02 0.01",
        solref="0.008 1.2",
        solimp="0.95 0.99 0.001",
    )

    # Fixed cameras (with optional hand-eye extrinsic & FOV jitter on `overhead`!)
    if rcfg_dom.enabled and (
        rcfg_dom.camera_pos_jitter_m > 0.0
        or rcfg_dom.camera_rot_jitter_deg > 0.0
        or rcfg_dom.camera_fovy_jitter_deg > 0.0
    ):
        j_pos = float(rcfg_dom.camera_pos_jitter_m)
        cx_j = float(rng_dom.uniform(-j_pos, j_pos))
        cy_j = float(rng_dom.uniform(-j_pos, j_pos))
        cz_j = float(rng_dom.uniform(-j_pos, j_pos))
        j_rad = float(np.deg2rad(rcfg_dom.camera_rot_jitter_deg))
        ov_quat = _euler_xyz_quat_str(
            float(rng_dom.uniform(-j_rad, j_rad)),
            float(rng_dom.uniform(-j_rad, j_rad)),
            float(rng_dom.uniform(-j_rad, j_rad)),
        )
        ov_fovy = 54.0 + float(rng_dom.uniform(-rcfg_dom.camera_fovy_jitter_deg, rcfg_dom.camera_fovy_jitter_deg))
        ov_pos_str = f"{cx_j:.5f} {cy_j:.5f} {0.88 + cz_j:.5f}"
        ov_fovy_str = f"{ov_fovy:.3f}"
    else:
        ov_pos_str = "0 0 0.88"
        ov_quat = "1 0 0 0"
        ov_fovy_str = "54"

    ET.SubElement(
        worldbody,
        "camera",
        name="overhead",
        pos=ov_pos_str,
        quat=ov_quat,
        fovy=ov_fovy_str,
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="broadcast",
        pos="0.90 -0.76 0.84",
        quat=_lookat_quat_str((0.90, -0.76, 0.84), (0.0, 0.0, 0.15)),
        fovy="48",
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="board_angled",
        pos="0.52 -0.38 0.54",
        quat=_lookat_quat_str((0.52, -0.38, 0.54), (0.0, 0.0, 0.035)),
        fovy="43",
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="board_angled_black",
        pos="-0.52 0.38 0.54",
        quat=_lookat_quat_str((-0.52, 0.38, 0.54), (0.0, 0.0, 0.035)),
        fovy="43",
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="white_view",
        pos="0.0 -0.74 0.62",
        quat=_lookat_quat_str((0.0, -0.74, 0.62), (0.0, 0.03, 0.03)),
        fovy="48",
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="black_view",
        pos="0.0 0.74 0.62",
        quat=_lookat_quat_str((0.0, 0.74, 0.62), (0.0, -0.03, 0.03)),
        fovy="48",
    )

    # Chess board base + 64 colored visual tiles + single ultra-smooth collision slab!
    # Using a single flat collision slab for the 8x8 playing surface avoids piece edges catching
    # on microscopic seams between 64 individual box geoms!
    board_body = ET.SubElement(worldbody, "body", name="chess_board", pos="0 0 0")
    outer_hw = geom.outer_half_width
    play_hw = geom.playing_half_width
    half_th = bcfg.board_thickness * 0.5

    # Wooden frame + collision slab (with optional randomized tournament board palette!)
    if rcfg_dom.enabled and rcfg_dom.randomize_textures:
        board_palettes = [
            ((0.34, 0.22, 0.13), (0.90, 0.83, 0.70), (0.46, 0.31, 0.20)),  # classic walnut/maple
            ((0.14, 0.24, 0.16), (0.92, 0.92, 0.86), (0.28, 0.48, 0.32)),  # tournament green vinyl
            ((0.15, 0.22, 0.32), (0.89, 0.91, 0.93), (0.31, 0.44, 0.58)),  # tournament blue/ivory
            ((0.24, 0.24, 0.26), (0.85, 0.84, 0.82), (0.40, 0.42, 0.45)),  # slate marble
            ((0.42, 0.20, 0.14), (0.93, 0.86, 0.74), (0.56, 0.27, 0.20)),  # mahogany/birch
            ((0.50, 0.40, 0.26), (0.94, 0.88, 0.72), (0.64, 0.49, 0.31)),  # bamboo light wood
        ]
        fr_c, lt_c, dk_c = board_palettes[int(rng_dom.integers(0, len(board_palettes)))]
        frame_rgba = _rgb_str(tuple(c + rng_dom.uniform(-0.04, 0.04) for c in fr_c), 1.0)
        light_sq_rgba = _rgb_str(tuple(c + rng_dom.uniform(-0.04, 0.04) for c in lt_c), 1.0)
        dark_sq_rgba = _rgb_str(tuple(c + rng_dom.uniform(-0.04, 0.04) for c in dk_c), 1.0)
    else:
        frame_rgba = "0.34 0.22 0.13 1.0"
        light_sq_rgba = "0.90 0.83 0.70 1.0"
        dark_sq_rgba = "0.46 0.31 0.20 1.0"

    ET.SubElement(
        board_body,
        "geom",
        name="board_frame_col",
        type="box",
        pos=f"0 0 {half_th:.5f}",
        size=f"{outer_hw:.5f} {outer_hw:.5f} {half_th:.5f}",
        rgba=frame_rgba,
        condim="4",
        friction="0.95 0.02 0.01",
        solref="0.008 1.2",
        solimp="0.95 0.99 0.001",
    )
    # 64 ultra-thin non-colliding visual square tiles flush with board_top_z (+0.05 mm to avoid z-fighting)
    half_sq = bcfg.square_size * 0.5
    for sq in range(64):
        f, r = square_to_file_rank(sq)
        sx, sy = geom.square_to_xy(sq)
        # a1 (f=0, r=0) is dark!
        is_light = ((f + r) % 2) == 1
        ET.SubElement(
            board_body,
            "geom",
            name=f"tile_{square_name(sq)}",
            type="box",
            pos=f"{sx:.5f} {sy:.5f} {bcfg.board_thickness - 0.00003:.5f}",
            size=f"{half_sq:.5f} {half_sq:.5f} 0.00008",
            rgba=light_sq_rgba if is_light else dark_sq_rgba,
            contype="0",
            conaffinity="0",
        )

    # Capture trays (White's tray at y < 0, Black's tray at y > 0 along -X)
    tray_cx = -(outer_hw + 0.140)
    for capturer, tray_cy, rgba in (
        (Color.WHITE, -0.125, "0.28 0.30 0.34 1.0"),
        (Color.BLACK, 0.125, "0.28 0.30 0.34 1.0"),
    ):
        tname = f"{capturer.value}_capture_tray"
        tbody = ET.SubElement(worldbody, "body", name=tname, pos=f"{tray_cx:.4f} {tray_cy:.4f} 0")
        ET.SubElement(
            tbody,
            "geom",
            name=f"{tname}_floor",
            type="box",
            pos="0 0 0.003",
            size="0.095 0.095 0.003",
            rgba=rgba,
            condim="4",
            friction="1.1 0.02 0.01",
        )
        # Low protective walls around capture tray
        for w_idx, (wx, wy, sx, sy) in enumerate([
            (0.092, 0.0, 0.003, 0.095),
            (-0.092, 0.0, 0.003, 0.095),
            (0.0, 0.092, 0.095, 0.003),
            (0.0, -0.092, 0.095, 0.003),
        ]):
            ET.SubElement(
                tbody,
                "geom",
                name=f"{tname}_wall_{w_idx}",
                type="box",
                pos=f"{wx:.4f} {wy:.4f} 0.010",
                size=f"{sx:.4f} {sy:.4f} 0.010",
                rgba="0.36 0.38 0.42 1.0",
            )

    # Physical Chess Clock with spring-loaded push buttons & active-turn LED indicators!
    clk_x, clk_y = geom.clock_center_xy
    clock_body = ET.SubElement(worldbody, "body", name="chess_clock", pos=f"{clk_x:.4f} {clk_y:.4f} 0")
    ET.SubElement(
        clock_body,
        "geom",
        name="clock_housing",
        type="box",
        pos="0 0 0.022",
        size="0.052 0.130 0.022",
        rgba="0.16 0.17 0.20 1.0",
    )

    clock_joint_names: Dict[Color, str] = {}
    clock_led_names: Dict[Color, str] = {}
    for color, by, btn_rgba in (
        (Color.WHITE, -0.075, "0.90 0.88 0.82 1.0"),
        (Color.BLACK, 0.075, "0.28 0.30 0.35 1.0"),
    ):
        cname = color.value
        jname = f"{cname}_clock_btn_joint"
        led_name = f"{cname}_clock_led"
        btn_body = ET.SubElement(
            clock_body,
            "body",
            name=f"{cname}_clock_btn_body",
            pos=f"0 {by:.4f} 0.044",
            gravcomp="1",
        )
        # Positive joint travel = downward button press (`axis="0 0 -1"`), spring returns to 0
        ET.SubElement(
            btn_body,
            "joint",
            name=jname,
            type="slide",
            axis="0 0 -1",
            range="0.000 0.012",
            stiffness="140.0",
            damping="7.0",
            armature="0.005",
        )
        ET.SubElement(
            btn_body,
            "geom",
            name=f"{cname}_clock_btn_geom",
            type="cylinder",
            pos="0 0 0.006",
            size="0.032 0.006",
            mass="0.04",
            rgba=btn_rgba,
            friction="0.8 0.01 0.01",
        )
        # Status LED bar beside each button
        led_y = by * 0.42
        ET.SubElement(
            clock_body,
            "geom",
            name=led_name,
            type="box",
            pos=f"-0.032 {led_y:.4f} 0.045",
            size="0.008 0.018 0.002",
            rgba="0.15 0.85 0.30 1.0" if color == initial_chess.turn else "0.25 0.25 0.28 1.0",
            contype="0",
            conaffinity="0",
        )
        clock_joint_names[color] = jname
        clock_led_names[color] = led_name
        # Prevent spring-loaded push button from colliding with its own surrounding clock housing!
        ET.SubElement(contact_el, "exclude", body1="chess_clock", body2=f"{cname}_clock_btn_body")

    # Optional randomized piece material tints (realistic wooden/ivory/ebony/walnut tournament sets)
    w_piece_tint: Optional[Tuple[float, float, float]] = None
    b_piece_tint: Optional[Tuple[float, float, float]] = None
    if rcfg_dom.enabled and rcfg_dom.randomize_piece_colors:
        w_palettes = [
            (0.95, 0.91, 0.81),  # warm ivory
            (0.92, 0.92, 0.90),  # cool alabaster
            (0.88, 0.78, 0.62),  # natural boxwood
            (0.97, 0.95, 0.88),  # bright tournament cream
        ]
        b_palettes = [
            (0.16, 0.15, 0.15),  # ebony
            (0.28, 0.18, 0.12),  # dark rosewood
            (0.20, 0.22, 0.26),  # cool slate
            (0.34, 0.22, 0.14),  # dark walnut
        ]
        w_base = w_palettes[int(rng_dom.integers(0, len(w_palettes)))]
        b_base = b_palettes[int(rng_dom.integers(0, len(b_palettes)))]
        w_piece_tint = tuple(float(np.clip(c + rng_dom.uniform(-0.04, 0.04), 0.72, 0.99)) for c in w_base)
        b_piece_tint = tuple(float(np.clip(c + rng_dom.uniform(-0.04, 0.04), 0.08, 0.42)) for c in b_base)

    # Spawn chess pieces according to `config.starting_fen`
    pieces: List[PieceInstance] = []
    counts: Dict[str, int] = {}
    for sq, ch in enumerate(initial_chess.board):
        if ch is None:
            continue
        color, ptype = piece_char_info(ch)
        key = f"{color.value[0]}_{ptype.value}"
        idx = counts.get(key, 0)
        counts[key] = idx + 1
        bname = f"piece_{key}_{square_name(sq)}_{idx}"
        sx, sy = geom.square_to_xy(sq)
        p_body = piece_set.build_piece_body(
            worldbody,
            body_name=bname,
            color=color,
            ptype=ptype,
            pos_xyz=(sx, sy, geom.board_top_z + 0.0003),
        )
        if w_piece_tint is not None and b_piece_tint is not None:
            target_rgb = w_piece_tint if color == Color.WHITE else b_piece_tint
            for g_el in p_body.findall("geom"):
                rgba_s = g_el.get("rgba")
                if not rgba_s:
                    continue
                vals = [float(x) for x in rgba_s.split()]
                if len(vals) >= 3:
                    chroma = max(vals[:3]) - min(vals[:3])
                    # Preserve saturated accent emblems while tinting the neutral body/crown finish
                    if chroma < 0.22:
                        g_el.set("rgba", _rgb_str(target_rgb, vals[3] if len(vals) > 3 else 1.0))
        # In realistic 3D Staunton OTB play, Knights (and King crosses) are placed at natural non-cardinal yaws
        # so policies must inspect 3D piece orientation rather than assuming axis-aligned symmetry!
        if bcfg.piece_style == "staunton" and ptype in (PieceType.KNIGHT, PieceType.KING):
            base_face = float(0.5 * np.pi) if color == Color.WHITE else float(-0.5 * np.pi)
            jitter_table = (-0.62, 0.54, -0.41, 0.68)
            yaw_p = base_face + jitter_table[(sq + config.seed) % len(jitter_table)]
            p_body.set("quat", f"{np.cos(0.5 * yaw_p):.6f} 0 0 {np.sin(0.5 * yaw_p):.6f}")
        pieces.append(
            PieceInstance(
                body_name=bname,
                joint_name=f"{bname}_joint",
                color=color,
                initial_type=ptype,
                current_type=ptype,
                initial_square=sq,
                dimensions=piece_set.get_dimensions(ptype),
            )
        )

    # Spawn White and Black physical robots (each RobotSpec defines its ideal table clearance!)
    robots: Dict[Color, Optional[BuiltRobotHandle]] = {Color.WHITE: None, Color.BLACK: None}
    robot_placements = [
        (Color.WHITE, config.white_robot, -1.0, float(np.pi * 0.5), "0.92 0.55 0.20 1.0"),
        (Color.BLACK, config.black_robot, +1.0, float(-np.pi * 0.5), "0.25 0.52 0.88 1.0"),
    ]
    for color, rcfg, y_sign, base_yaw, tint in robot_placements:
        if not rcfg.enabled:
            continue
        rspec = make_robot_spec(rcfg.robot_type)
        rspec.add_assets(asset_el)
        ee_spec = make_end_effector(rcfg.ee_type)
        off_x, off_in, off_z = rcfg.base_offset_xyz
        base_pos = (
            float(off_x),
            y_sign * (outer_hw + rspec.base_board_clearance_m - float(off_in)),
            float(off_z),
        )
        prefix = f"{color.value}_"
        rh = rspec.build(
            worldbody_el=worldbody,
            actuator_el=actuator_el,
            tendon_el=tendon_el,
            contact_el=contact_el,
            equality_el=equality_el,
            prefix=prefix,
            base_pos=base_pos,
            base_yaw=base_yaw,
            ee_spec=ee_spec,
            tint_rgba=tint,
        )
        if rcfg.vel_scale != 1.0:
            rh.max_joint_velocities = rh.max_joint_velocities * float(rcfg.vel_scale)
        if rcfg.accel_scale != 1.0:
            rh.max_joint_accelerations = rh.max_joint_accelerations * float(rcfg.accel_scale)
        robots[color] = rh

    # Optional randomized tabletop clutter / surroundings distractors
    if rcfg_dom.enabled and rcfg_dom.randomize_clutter and rcfg_dom.num_clutter_objects > 0:
        _spawn_tabletop_clutter(worldbody, rng_dom, outer_hw=outer_hw, num_objects=rcfg_dom.num_clutter_objects)

    ET.indent(mujoco_el, space="  ")
    xml_string = ET.tostring(mujoco_el, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_string)

    # Scale motor torque & impedance stiffness proportionally when virtual accel/vel scaling > 1.0
    for color, rcfg, _ys, _by, _t in robot_placements:
        rh_c = robots.get(color)
        if rh_c is None:
            continue
        f_scale = max(1.0, float(rcfg.accel_scale), float(rcfg.vel_scale))
        if f_scale > 1.001:
            for an in rh_c.arm_actuator_names:
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                if aid >= 0:
                    model.actuator_forcerange[aid] *= f_scale
                    model.actuator_gainprm[aid, 0] *= f_scale
                    model.actuator_biasprm[aid, 1] *= f_scale
                    model.actuator_biasprm[aid, 2] *= float(np.sqrt(f_scale))

    return BuiltScene(
        xml_string=xml_string,
        model=model,
        geometry=geom,
        piece_set=piece_set,
        pieces=pieces,
        robots=robots,
        clock_joint_names=clock_joint_names,
        clock_led_geom_names=clock_led_names,
    )
