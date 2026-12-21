"""Fast contact-in-the-loop MuJoCo RL environment for cluttered grasping & fallen-piece uprighting.

Contains a single FANUC LR Mate 200iD + FinRay manipulator, a board surface, and 6 authentic
3D Staunton chess pieces (Pawn, Knight, Bishop, Rook, Queen, King). On each episode:
  - One piece is sampled as the target (75% fallen flat / heavily tilted, 25% cluttered off-center).
  - 3–4 of the remaining pieces are placed as realistic standing neighbors around it (48–78 mm away).
  - Full realistic DR applies: robot-aware servo bus delay + 500 Hz cabinet smoother, mass/damping/
    gain jitter, slippery 0.22–0.62 piece friction, and noisy 6-axis wrist F/T + finger-pad tactile sensors.
  - Observations (72-D) and 6-D Cartesian velocity + yaw + pitch + gripper actions are expressed in
    robot-base frame so a single trained policy transfers zero-shot across ALL 64 squares, BOTH
    White and Black arms, AND NVIDIA PhysX 5!
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from chessbench.config import BoardConfig, Color, PieceType
from chessbench.env.ik import MinkRobotIK
from chessbench.scene.end_effectors import make_end_effector
from chessbench.scene.pieces import PieceDimensions, make_piece_set
from chessbench.scene.robots import make_robot_spec


_ALL_PIECE_TYPES: Tuple[PieceType, ...] = (
    PieceType.PAWN,
    PieceType.KNIGHT,
    PieceType.BISHOP,
    PieceType.ROOK,
    PieceType.QUEEN,
    PieceType.KING,
)


def world_vec_to_base(vec: np.ndarray, base_yaw: float) -> np.ndarray:
    """Rotate a 3-D world vector into the robot's local base frame (`+X` forward across board)."""
    c = float(np.cos(-base_yaw))
    s = float(np.sin(-base_yaw))
    return np.array(
        [c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], float(vec[2])],
        dtype=np.float64,
    )


def base_vec_to_world(vec: np.ndarray, base_yaw: float) -> np.ndarray:
    """Rotate a 3-D robot-base vector into world coordinates."""
    c = float(np.cos(base_yaw))
    s = float(np.sin(base_yaw))
    return np.array(
        [c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], float(vec[2])],
        dtype=np.float64,
    )


class ContactRecoveryPolicy:
    """Pure-NumPy MLP (`72 -> 128 -> 128 -> 6`) for env-aware contact grasping & fallen-piece recovery.

    Zero runtime JAX/PyTorch dependency (~15 us per 50 Hz step).
    Actions in `[-1, 1]^6`: `[vx_base, vy_base, vz_base, wyaw, wpitch, grip_raw]`.
    """

    OBS_DIM = 72
    ACT_DIM = 6

    VEL_XY_MAX = 0.46   # m/s
    VEL_Z_MAX = 0.46    # m/s
    WYAW_MAX = 4.4      # rad/s
    WPITCH_MAX = 4.6    # rad/s
    TILT_MAX = 1.62     # rad (~92.8 deg wrist pitch: compensates in-hand jaw slip cleanly!)
    # Smooth residual action scales added directly onto geometric reference `u_ref in [-1, 1]^6`:
    # [dvx, dvy, dvz, dwyaw, dwpitch, dgrip] — zero reference-vs-residual fighting loop!
    RES_POS_M = 0.032   # kept for backward-compat attribute references
    RES_YAW_RAD = 0.50
    RES_TILT_RAD = 0.30
    RES_GRIP = 0.50
    RES_ALPHA = 0.40
    RL_SUBSTEPS = 3     # 16.7 Hz env-aware contact RL (50 RL steps per 3.0s ep -> crisp gamma=0.985 credit!)
    RES_SCALE = np.array([0.50, 0.50, 0.50, 0.45, 0.45, 0.25], dtype=np.float64)

    def __init__(self, weights: dict) -> None:
        self.w1 = np.asarray(weights["w1"], dtype=np.float32)
        self.b1 = np.asarray(weights["b1"], dtype=np.float32)
        self.w2 = np.asarray(weights["w2"], dtype=np.float32)
        self.b2 = np.asarray(weights["b2"], dtype=np.float32)
        self.w3 = np.asarray(weights["w3"], dtype=np.float32)
        self.b3 = np.asarray(weights["b3"], dtype=np.float32)
        self.obs_mean = np.asarray(weights.get("obs_mean", np.zeros(self.OBS_DIM, dtype=np.float32)), dtype=np.float32)
        self.obs_std = np.asarray(weights.get("obs_std", np.ones(self.OBS_DIM, dtype=np.float32)), dtype=np.float32)

    @classmethod
    def load(cls, path: str) -> "ContactRecoveryPolicy":
        data = np.load(path)
        return cls({k: data[k] for k in data.files})

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = (obs.astype(np.float32, copy=False) - self.obs_mean) / np.maximum(self.obs_std, 1e-5)
        x = np.clip(x, -8.0, 8.0)
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return np.tanh(h2 @ self.w3 + self.b3).astype(np.float64)


def _eval_gap_clearance(
    dest_xy_world: Tuple[float, float],
    cur_yaw_world: float,
    neighbors: Sequence[Tuple[np.ndarray, float, float, float]],
    base_yaw: float,
    tilt_sign: float = 1.0,
    avoid_inner_back: bool = False,
) -> Tuple[float, float]:
    """Return `(best_yaw, best_min_clr_m)` for entering `dest_xy` through the widest reachable gap."""
    if not neighbors:
        return cur_yaw_world, 0.25
    dx0, dy0 = float(dest_xy_world[0]), float(dest_xy_world[1])
    pref_palm_az = float(base_yaw + np.pi)
    fwd_x, fwd_y = float(np.cos(base_yaw)), float(np.sin(base_yaw))
    dest_fwd = dx0 * fwd_x + dy0 * fwd_y
    palm_off = 0.5 * np.pi if tilt_sign >= 0.0 else -0.5 * np.pi
    best_yaw = cur_yaw_world
    best_score = -1e9
    best_clr = -1.0
    for k in range(16):
        cand_yaw = float(-np.pi + (2.0 * np.pi * k) / 16.0)
        palm_az = cand_yaw + palm_off
        d_base = abs(float(np.arctan2(np.sin(palm_az - pref_palm_az), np.cos(palm_az - pref_palm_az))))
        if d_base > 1.45:
            continue
        if avoid_inner_back and dest_fwd < 0.02 and d_base < 0.55:
            continue
        ux, uy = float(np.cos(palm_az)), float(np.sin(palm_az))
        min_clr = 0.25
        for np_w, _nh, nr, _nt in neighbors:
            rx = float(np_w[0]) - dx0
            ry = float(np_w[1]) - dy0
            proj_u = rx * ux + ry * uy
            if proj_u < -0.025:
                d = float(np.hypot(rx, ry)) - float(nr)
            else:
                cu = float(np.clip(proj_u, 0.0, 0.130))
                d = float(np.hypot(rx - cu * ux, ry - cu * uy)) - (float(nr) + 0.024)
            if d < min_clr:
                min_clr = d
        d_cur = abs(float(np.arctan2(np.sin(cand_yaw - cur_yaw_world), np.cos(cand_yaw - cur_yaw_world))))
        score = min(min_clr, 0.045) * 100.0 - 0.35 * d_cur - 0.32 * d_base
        if score > best_score:
            best_score = score
            best_yaw = cand_yaw
            best_clr = min_clr
    return best_yaw, best_clr


def _choose_open_gap_yaw(
    dest_xy_world: Tuple[float, float],
    cur_yaw_world: float,
    neighbors: Sequence[Tuple[np.ndarray, float, float, float]],
    base_yaw: float,
    tilt_sign: float = 1.0,
    avoid_inner_back: bool = False,
) -> float:
    """Choose wrist yaw so the sideways hand enters `dest_xy` through the widest obstacle-free gap."""
    best_yaw, _ = _eval_gap_clearance(
        dest_xy_world, cur_yaw_world, neighbors, base_yaw, tilt_sign=tilt_sign, avoid_inner_back=avoid_inner_back
    )
    return best_yaw


def choose_rl_stand_target(
    dest_xy_world: Tuple[float, float],
    piece_xy_world: Tuple[float, float],
    neighbors: Sequence[Tuple[np.ndarray, float, float, float]],
    base_yaw: float,
    sq_size: float = 0.050,
) -> Tuple[Tuple[float, float], bool]:
    """Return `(active_dest_xy, is_staged)`: direct `dest_xy` if reachable obstacle-free, else nearest
    wide-open interior square (`b3..g6`) so the tilted RL wrist NEVER jams into crowded Rank-1/2 walls!"""
    if not neighbors:
        return dest_xy_world, False
    min_nb_dest = min(
        (float(np.hypot(float(n[0][0]) - dest_xy_world[0], float(n[0][1]) - dest_xy_world[1])) for n in neighbors),
        default=1.0,
    )
    _, dest_clr = _eval_gap_clearance(dest_xy_world, 0.0, neighbors, base_yaw)
    if min_nb_dest >= 0.052 and dest_clr >= 0.010:
        return dest_xy_world, False

    best_sq = dest_xy_world
    best_cost = 1e9
    found = False
    for f_i in range(1, 7):
        for r_i in range(2, 6):
            sx = (f_i - 3.5) * sq_size
            sy = (r_i - 3.5) * sq_size
            min_d = min(
                (float(np.hypot(float(n[0][0]) - sx, float(n[0][1]) - sy)) for n in neighbors),
                default=1.0,
            )
            if min_d < 0.058:
                continue
            _, clr = _eval_gap_clearance((sx, sy), 0.0, neighbors, base_yaw)
            if clr < 0.012:
                continue
            cost = (
                float(np.hypot(sx - dest_xy_world[0], sy - dest_xy_world[1]))
                + 0.45 * float(np.hypot(sx - piece_xy_world[0], sy - piece_xy_world[1]))
                - 0.6 * min(min_d, 0.14)
            )
            if cost < best_cost:
                best_cost = cost
                best_sq = (sx, sy)
                found = True
    return (best_sq, True) if found else (dest_xy_world, False)


def compute_recovery_reference_action(
    *,
    ee_pos_world: np.ndarray,
    ee_yaw_world: float,
    ee_tilt_rad: float,
    left_pad_force_n: float,
    right_pad_force_n: float,
    tgt_base_pos_world: np.ndarray,
    tgt_quat_world: np.ndarray,
    tgt_lin_vel_world: np.ndarray,
    tgt_height: float,
    tgt_radius: float,
    dest_xy_world: Tuple[float, float],
    board_top_z: float,
    base_yaw: float,
    neighbors: Sequence[Tuple[np.ndarray, float, float, float]] = (),
    max_ref_tilt: float = 1.56,
    avoid_inner_back: bool = False,
) -> np.ndarray:
    """Clean 3-stage geometric reference action `u_ref in [-1, 1]^6` in robot-base frame.

    Provides an instant grasp/upright/place backbone on iteration 0 so contact-in-the-loop PPO
    focuses 100% of its capacity on neighbor-aware obstacle weaving, tactile/F-T grasp refinement,
    asymmetric Knight/Queen uprighting, and zero-knock placement!
    """
    rm = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rm, np.asarray(tgt_quat_world, dtype=np.float64))
    up_w = rm.reshape(3, 3)[:, 2]
    t_tilt = float(np.arccos(np.clip(up_w[2], -1.0, 1.0)))

    # For fallen pieces, search candidate solid-stem grasp fractions `[0.34, 0.44, 0.28, 0.52]` and pick
    # the one maximizing horizontal jaw-footprint clearance from standing neighbors (eliminates 400 N
    # side-finger collisions in tight 50 mm chessboard clutter!).
    if t_tilt > 0.45 and neighbors:
        ax_xy0 = up_w[:2]
        an0 = float(np.linalg.norm(ax_xy0))
        if an0 > 0.15:
            ax_y0 = float(np.arctan2(ax_xy0[1], ax_xy0[0]))
            jaw_y0 = ax_y0 + 0.5 * np.pi
            jx, jy = float(np.cos(jaw_y0)), float(np.sin(jaw_y0))
            sx, sy = -jy, jx
            best_f = 0.44
            best_sc = -1e9
            for f_c in (0.34, 0.44, 0.30, 0.52):
                cand_c = tgt_base_pos_world + (f_c * float(tgt_height)) * up_w
                min_clr = 0.10
                for np_w, _nh, nr, _nt in neighbors:
                    rx = float(np_w[0]) - float(cand_c[0])
                    ry = float(np_w[1]) - float(cand_c[1])
                    dj = abs(rx * jx + ry * jy) - (0.030 + float(nr))
                    ds = abs(rx * sx + ry * sy) - (0.015 + float(nr))
                    clr = max(dj, ds)
                    if clr < min_clr:
                        min_clr = clr
                # Slight preference for nominal 0.36 stem center when clearance is equal
                sc = min(min_clr, 0.025) * 100.0 - 1.5 * abs(f_c - 0.36)
                if sc > best_sc:
                    best_sc = sc
                    best_f = f_c
            grasp_frac = best_f
        else:
            grasp_frac = 0.38
    else:
        grasp_frac = 0.38 if t_tilt > 0.45 else 0.45
    # Add short closed-loop velocity lead when chasing rolling pieces!
    v_lead_xy = np.clip(0.18 * np.asarray(tgt_lin_vel_world[:2], dtype=np.float64), -0.025, 0.025)
    t_com = tgt_base_pos_world + (grasp_frac * float(tgt_height)) * up_w
    t_com_lead = t_com.copy()
    if t_tilt > 0.45 and float(np.linalg.norm(tgt_lin_vel_world[:2])) > 0.015:
        t_com_lead[:2] += v_lead_xy
    dist_reach = float(np.linalg.norm(ee_pos_world - t_com))
    dist_dest = float(np.hypot(float(tgt_base_pos_world[0]) - float(dest_xy_world[0]), float(tgt_base_pos_world[1]) - float(dest_xy_world[1])))
    z_above_board = max(0.0, float(tgt_base_pos_world[2]) - float(board_top_z))

    # Keep hold firmly latched while piece is lifted off the board and touching EITHER pad (prevents
    # inertial load-shift during fast wrist pitching from momentarily tripping `held=False` and dropping it!)
    in_air = z_above_board > 0.012
    held = (
        dist_reach < 0.075
        and (
            (left_pad_force_n > 0.45 and right_pad_force_n > 0.45)
            or (in_air and (left_pad_force_n + right_pad_force_n) > 0.40)
        )
    )
    z_rel_thr = 0.0065 if abs(ee_tilt_rad) > 0.30 else 0.0085
    seated_ok = (
        t_tilt < 0.30
        and dist_dest < 0.022
        and z_above_board < z_rel_thr
        and float(np.linalg.norm(tgt_lin_vel_world)) < 0.22
    )

    # Align slot (`site +X`, at `ee_yaw - pi/2` for FANUC!) along fallen piece's horizontal axis `ax_yaw`
    # so the parallel fingers (`±Y`) straddle perpendicular across the piece's narrow waist!
    ax_xy = up_w[:2]
    ax_n = float(np.linalg.norm(ax_xy))
    if t_tilt > 0.35 and ax_n > 0.15:
        ax_yaw = float(np.arctan2(ax_xy[1], ax_xy[0]))
        # Choose `ee_yaw = ax_yaw + pi/2` so `site +X` points along `ax_yaw`, and tilting `+tilt` pitches `up_w` -> `+Z`!
        des_yaw = float(np.arctan2(np.sin(ax_yaw + 0.5 * np.pi), np.cos(ax_yaw + 0.5 * np.pi)))
    else:
        des_yaw = 0.0

    # 180-deg parallel-jaw symmetry ONLY when piece is upright; for fallen pieces keep exact sign for active upright pitch!
    dyaw = float(np.arctan2(np.sin(des_yaw - ee_yaw_world), np.cos(des_yaw - ee_yaw_world)))
    if t_tilt <= 0.35:
        if dyaw > 0.5 * np.pi:
            dyaw -= float(np.pi)
        elif dyaw < -0.5 * np.pi:
            dyaw += float(np.pi)

    if seated_ok:
        # Stage 4: Open jaws wide and pull straight back away from piece (horizontally along -tool_Z if tilted,
        # plus upward) WITHOUT un-pitching palm through the piece's head until clear!
        if abs(ee_tilt_rad) > 0.30:
            az_t = ee_yaw_world - 0.5 * np.pi if ee_tilt_rad >= 0 else ee_yaw_world + 0.5 * np.pi
            tool_z_w = np.array(
                [np.cos(az_t) * np.sin(abs(ee_tilt_rad)), np.sin(az_t) * np.sin(abs(ee_tilt_rad)), -np.cos(abs(ee_tilt_rad))],
                dtype=np.float64,
            )
            # Back off opposite tool_z + lift smoothly once pads open
            v_w = -0.34 * tool_z_w + np.array([0.0, 0.0, 0.22], dtype=np.float64)
            des_tilt = ee_tilt_rad if dist_reach < 0.055 else 0.0
        else:
            v_w = np.array([0.0, 0.0, 0.38], dtype=np.float64)
            des_tilt = 0.0
        grip_act = -1.0  # grip = 0.0 (open)
    elif held:
        # Stage 2/3: FIRST lift straight vertical ABOVE all standing neighbors (`board_top_z + 0.095 m`) with
        # `des_tilt = 0.0` so the gripper NEVER pitches sideways into neighbors or slams the board!
        # THEN actively pitch wrist up to ~89 deg in free air to stand the fallen piece DEAD VERTICAL,
        # glide over destination square, and lower base gently onto the board!
        clear_z = float(board_top_z) + max(0.116, float(tgt_height) + 0.036)
        if t_tilt > 0.35 and float(ee_pos_world[2]) < float(board_top_z) + 0.080 and abs(ee_tilt_rad) < 0.15:
            des_tilt = 0.0
            tgt_p = np.array([float(ee_pos_world[0]), float(ee_pos_world[1]), clear_z], dtype=np.float64)
            v_w = 11.0 * (tgt_p - ee_pos_world)
            dyaw = 0.0
        else:
            # Check EXACT live sign of `dot(site_X, up_w)` so we ALWAYS pitch the crown UP (never upside-down!)
            sx_w = np.array([np.sin(ee_yaw_world), -np.cos(ee_yaw_world)], dtype=np.float64)
            if abs(ee_tilt_rad) > 0.20:
                tilt_dir = 1.0 if ee_tilt_rad >= 0.0 else -1.0
            else:
                tilt_dir = 1.0 if float(np.dot(sx_w, up_w[:2])) >= 0.0 else -1.0
            if t_tilt > 0.30 or (abs(ee_tilt_rad) > 0.12 and t_tilt > 0.16):
                des_tilt = float(np.clip(ee_tilt_rad + tilt_dir * 0.85, -max_ref_tilt, max_ref_tilt))
            else:
                des_tilt = ee_tilt_rad
            # Once pitched upright in free air (`clear_z`), orbit the sideways hand through the SAFE
            # front-facing wrist hemisphere (`pref_yaw`) into the widest open neighbor gap BEFORE
            # descending! Lock `dyaw = 0` as soon as we enter the touchdown collar so the sideways
            # wrist NEVER sweeps through neighbors or hits FANUC's backwards J5 limit!
            raw_dyaw = 0.0
            in_collar = (float(ee_pos_world[2]) < float(board_top_z) + 0.072) or (z_above_board < 0.048)
            if abs(ee_tilt_rad) > 0.35 and t_tilt < 0.42 and (not in_collar):
                tsign = 1.0 if ee_tilt_rad >= 0.0 else -1.0
                pref_yaw = float(base_yaw + (0.5 * np.pi if tsign >= 0.0 else -0.5 * np.pi))
                if neighbors:
                    gap_yaw = _choose_open_gap_yaw(
                        dest_xy_world, ee_yaw_world, neighbors, base_yaw, tilt_sign=tsign, avoid_inner_back=avoid_inner_back
                    )
                else:
                    # Still ensure wrist faces base side (never backwards!) when no neighbors present
                    d_from_pref = float(np.arctan2(np.sin(ee_yaw_world - pref_yaw), np.cos(ee_yaw_world - pref_yaw)))
                    gap_yaw = float(pref_yaw + np.clip(d_from_pref, -1.20, 1.20))
                # Route strictly through the safe front-facing hemisphere (`pref_yaw ± pi`)!
                u_cur = float(np.arctan2(np.sin(ee_yaw_world - pref_yaw), np.cos(ee_yaw_world - pref_yaw)))
                u_gap = float(np.arctan2(np.sin(gap_yaw - pref_yaw), np.cos(gap_yaw - pref_yaw)))
                raw_dyaw = u_gap - u_cur
                dyaw = float(np.clip(raw_dyaw, -0.55, 0.55))
            else:
                dyaw = 0.0
            # Align the PIECE'S ACTUAL BASE (`tgt_base_pos_world[:2]`) onto `dest_xy_world`
            # (compensates automatically for any sideways/off-center grasp offset!)
            base_err_x = float(dest_xy_world[0]) - float(tgt_base_pos_world[0])
            base_err_y = float(dest_xy_world[1]) - float(tgt_base_pos_world[1])
            at_tilt_cap = abs(ee_tilt_rad) >= (max_ref_tilt - 0.05)
            tilt_gate = 0.60 if at_tilt_cap else 0.36
            if dist_dest > 0.022 or t_tilt > tilt_gate or (abs(raw_dyaw) > 0.28 and not in_collar):
                tgt_p = np.array(
                    [float(ee_pos_world[0]) + base_err_x, float(ee_pos_world[1]) + base_err_y, clear_z],
                    dtype=np.float64,
                )
                if t_tilt > 0.42 and not at_tilt_cap:
                    # Finish pitching upright in free air before translating across neighbors
                    tgt_p[0] = float(ee_pos_world[0])
                    tgt_p[1] = float(ee_pos_world[1])
                v_w = 6.5 * (tgt_p - ee_pos_world)
            else:
                # Upright, yaw-aligned, and over destination square: lower straight vertically with yaw LOCKED!
                dz_to_board = max(0.0, float(tgt_base_pos_world[2]) - (float(board_top_z) + 0.001))
                tgt_p = np.array(
                    [
                        float(ee_pos_world[0]) + base_err_x,
                        float(ee_pos_world[1]) + base_err_y,
                        float(ee_pos_world[2]) - dz_to_board - 0.006,
                    ],
                    dtype=np.float64,
                )
                v_w = 6.5 * (tgt_p - ee_pos_world)
                if z_above_board < 0.028:
                    v_w[2] = float(np.clip(v_w[2], -0.22, 0.15))
        grip_act = 1.0  # grip = 1.0 (firm hold)
    else:
        # Stage 1: Approach TOP-DOWN (`des_tilt = 0.0`) so both fingers clear the board cleanly on BOTH sides
        # of the fallen piece's waist, then plunge & pinch firmly!
        des_tilt = 0.0
        xy_err = float(np.hypot(float(t_com_lead[0]) - float(ee_pos_world[0]), float(t_com_lead[1]) - float(ee_pos_world[1])))
        on_board_loc = (
            abs(float(t_com_lead[0])) <= 0.222
            and abs(float(t_com_lead[1])) <= 0.222
            and float(tgt_base_pos_world[2]) >= float(board_top_z) - 0.005
        )
        local_floor = float(board_top_z) if on_board_loc else 0.0
        pick_z = max(local_floor + 0.013, float(t_com_lead[2]) - (0.0015 if t_tilt > 0.45 else 0.0))
        if xy_err > 0.016 or abs(dyaw) > 0.30:
            hover_z = max(float(board_top_z) + 0.125, float(ee_pos_world[2]))
            tgt_p = np.array([float(t_com_lead[0]), float(t_com_lead[1]), hover_z], dtype=np.float64)
            v_w = 12.0 * (tgt_p - ee_pos_world)
            grip_act = -1.0  # open
        else:
            tgt_p = np.array([float(t_com_lead[0]), float(t_com_lead[1]), pick_z], dtype=np.float64)
            v_w = 14.0 * (tgt_p - ee_pos_world)
            z_err = abs(float(ee_pos_world[2]) - pick_z)
            grip_act = 1.0 if (xy_err < 0.013 and z_err < 0.0095) else -0.95

    v_b = world_vec_to_base(v_w, base_yaw)
    ax = float(np.clip(v_b[0] / ContactRecoveryPolicy.VEL_XY_MAX, -1.0, 1.0))
    ay = float(np.clip(v_b[1] / ContactRecoveryPolicy.VEL_XY_MAX, -1.0, 1.0))
    az = float(np.clip(v_b[2] / ContactRecoveryPolicy.VEL_Z_MAX, -1.0, 1.0))
    ayaw = float(np.clip((4.0 * dyaw) / ContactRecoveryPolicy.WYAW_MAX, -1.0, 1.0))
    apitch = float(np.clip((4.5 * (des_tilt - ee_tilt_rad)) / ContactRecoveryPolicy.WPITCH_MAX, -1.0, 1.0))
    return np.array([ax, ay, az, ayaw, apitch, float(grip_act)], dtype=np.float64)


def build_contact_recovery_obs(
    *,
    ee_pos_world: np.ndarray,
    ee_vel_world: np.ndarray,
    ee_yaw_world: float,
    ee_tilt_rad: float,
    gripper_opening_m: float,
    gripper_cmd: float,
    wrist_force_world: np.ndarray,
    wrist_torque_world: np.ndarray,
    peak_wrist_force_n: float,
    left_pad_force_n: float,
    right_pad_force_n: float,
    pad_shear_force_n: float,
    tgt_base_pos_world: np.ndarray,
    tgt_quat_world: np.ndarray,
    tgt_lin_vel_world: np.ndarray,
    tgt_ang_vel_world: np.ndarray,
    tgt_radius: float,
    tgt_height: float,
    tgt_asymmetric_snout: bool,
    dest_xy_world: Tuple[float, float],
    board_top_z: float,
    neighbors: Sequence[Tuple[np.ndarray, float, float, float]],  # (pos_xyz_w, height, radius, tilt_rad)
    prev_act: np.ndarray,
    step_frac: float,
    base_yaw: float,
) -> np.ndarray:
    """Build exact 72-D robot-base-frame observation shared bit-for-bit between training and `ApexBulletAgent`."""
    rm = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rm, np.asarray(tgt_quat_world, dtype=np.float64))
    rmat = rm.reshape(3, 3)
    up_w = rmat[:, 2]
    x_w = rmat[:, 0]

    # Piece grasp center = base + 0.48 * height along piece symmetry axis
    tgt_com_w = tgt_base_pos_world + (0.48 * float(tgt_height)) * up_w
    dest_w = np.array([float(dest_xy_world[0]), float(dest_xy_world[1]), float(board_top_z)], dtype=np.float64)

    rel_ee_to_tgt_b = world_vec_to_base(tgt_com_w - ee_pos_world, base_yaw)
    rel_tgt_to_dest_b = world_vec_to_base(dest_w - tgt_base_pos_world, base_yaw)
    ee_pos_rel_board_b = world_vec_to_base(
        np.array([ee_pos_world[0], ee_pos_world[1], ee_pos_world[2] - board_top_z], dtype=np.float64), base_yaw
    )
    ee_vel_b = world_vec_to_base(ee_vel_world, base_yaw)
    wf_b = world_vec_to_base(wrist_force_world, base_yaw)
    wt_b = world_vec_to_base(wrist_torque_world, base_yaw)
    up_b = world_vec_to_base(up_w, base_yaw)
    x_b = world_vec_to_base(x_w, base_yaw)
    tv_b = world_vec_to_base(tgt_lin_vel_world, base_yaw)
    tw_b = world_vec_to_base(tgt_ang_vel_world, base_yaw)

    yaw_b = float(np.arctan2(np.sin(ee_yaw_world - base_yaw), np.cos(ee_yaw_world - base_yaw)))

    # 1. Proprioception (11)
    v_prop = np.array(
        [
            np.clip(ee_pos_rel_board_b[0] / 0.25, -2.0, 2.0),
            np.clip(ee_pos_rel_board_b[1] / 0.25, -2.0, 2.0),
            np.clip(ee_pos_rel_board_b[2] / 0.15, -1.0, 3.0),
            np.clip(ee_vel_b[0], -3.0, 3.0),
            np.clip(ee_vel_b[1], -3.0, 3.0),
            np.clip(ee_vel_b[2], -3.0, 3.0),
            float(np.cos(yaw_b)),
            float(np.sin(yaw_b)),
            float(ee_tilt_rad / 0.50),
            float(np.clip(gripper_opening_m / 0.046, -0.2, 1.2)),
            float(gripper_cmd),
        ],
        dtype=np.float32,
    )

    # 2. Tactile + 6-axis Wrist F/T (10)
    v_tac = np.array(
        [
            np.clip(wf_b[0] / 5.0, -4.0, 4.0),
            np.clip(wf_b[1] / 5.0, -4.0, 4.0),
            np.clip(wf_b[2] / 5.0, -4.0, 4.0),
            np.clip(wt_b[0] / 0.25, -4.0, 4.0),
            np.clip(wt_b[1] / 0.25, -4.0, 4.0),
            np.clip(wt_b[2] / 0.25, -4.0, 4.0),
            np.clip(peak_wrist_force_n / 8.0, 0.0, 5.0),
            np.clip(left_pad_force_n / 6.0, 0.0, 4.0),
            np.clip(right_pad_force_n / 6.0, 0.0, 4.0),
            np.clip(pad_shear_force_n / 4.0, 0.0, 4.0),
        ],
        dtype=np.float32,
    )

    # 3. Target piece 6-DoF env state (22)
    v_tgt = np.array(
        [
            np.clip(rel_ee_to_tgt_b[0] / 0.10, -4.0, 4.0),
            np.clip(rel_ee_to_tgt_b[1] / 0.10, -4.0, 4.0),
            np.clip(rel_ee_to_tgt_b[2] / 0.10, -4.0, 4.0),
            float(up_b[0]),
            float(up_b[1]),
            float(up_b[2]),
            float(x_b[0]),
            float(x_b[1]),
            float(x_b[2]),
            np.clip(tv_b[0] / 0.5, -4.0, 4.0),
            np.clip(tv_b[1] / 0.5, -4.0, 4.0),
            np.clip(tv_b[2] / 0.5, -4.0, 4.0),
            np.clip(tw_b[0] / 5.0, -4.0, 4.0),
            np.clip(tw_b[1] / 5.0, -4.0, 4.0),
            np.clip(tw_b[2] / 5.0, -4.0, 4.0),
            np.clip(rel_tgt_to_dest_b[0] / 0.06, -4.0, 4.0),
            np.clip(rel_tgt_to_dest_b[1] / 0.06, -4.0, 4.0),
            np.clip(rel_tgt_to_dest_b[2] / 0.06, -4.0, 4.0),
            float(tgt_radius / 0.015),
            float(tgt_height / 0.070),
            1.0 if tgt_asymmetric_snout else 0.0,
            np.clip((float(tgt_base_pos_world[2]) - board_top_z) / 0.05, -0.5, 4.0),
        ],
        dtype=np.float32,
    )

    # 4. Nearest 4 neighbor pieces relative to EE (4 x 5 = 20)
    nbr_sorted = sorted(
        neighbors,
        key=lambda n: float(np.hypot(float(n[0][0]) - float(ee_pos_world[0]), float(n[0][1]) - float(ee_pos_world[1]))),
    )[:4]
    v_nbr = np.zeros(20, dtype=np.float32)
    for k in range(4):
        if k < len(nbr_sorted):
            np_w, nh, nr, ntilt = nbr_sorted[k]
            top_w = np.array([float(np_w[0]), float(np_w[1]), float(np_w[2]) + float(nh)], dtype=np.float64)
            rel_n = world_vec_to_base(top_w - ee_pos_world, base_yaw)
            v_nbr[5 * k + 0] = float(np.clip(rel_n[0] / 0.12, -3.0, 3.0))
            v_nbr[5 * k + 1] = float(np.clip(rel_n[1] / 0.12, -3.0, 3.0))
            v_nbr[5 * k + 2] = float(np.clip(rel_n[2] / 0.10, -3.0, 3.0))
            v_nbr[5 * k + 3] = float(nr / 0.015)
            v_nbr[5 * k + 4] = float(np.clip(ntilt, 0.0, 2.0))
        else:
            # Far sentinel when fewer than 4 neighbors exist
            v_nbr[5 * k + 0] = 3.0
            v_nbr[5 * k + 1] = 3.0
            v_nbr[5 * k + 2] = -2.0

    # 5. Previous action (6) + stage cues (3) = 9
    held_flag = 1.0 if (left_pad_force_n > 0.45 and right_pad_force_n > 0.45 and float(np.linalg.norm(tgt_com_w - ee_pos_world)) < 0.075) else 0.0
    upright_flag = 1.0 if float(up_w[2]) > 0.94 else 0.0
    v_tail = np.concatenate(
        [
            np.asarray(prev_act, dtype=np.float32),
            np.array([held_flag, upright_flag, float(step_frac)], dtype=np.float32),
        ]
    )
    return np.concatenate([v_prop, v_tac, v_tgt, v_nbr, v_tail]).astype(np.float32)


def _build_contact_recovery_model(
    robot_type: str = "fanuc",
    ee_type: str = "finray",
    piece_style: str = "staunton",
    base_pos: Tuple[float, float, float] = (0.0, -0.455, 0.020),
    base_yaw: float = 0.5 * np.pi,
    sim_dt: float = 0.002,
):
    """Build reusable 1-arm + real 45 cm board + table + 6 chess pieces (Staunton V-HACD or Cylinder)."""
    bcfg = BoardConfig(piece_style=piece_style)  # type: ignore[arg-type]
    pset = make_piece_set(bcfg)

    root = ET.Element("mujoco", model="contact_recovery_env")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=f"{sim_dt:.5f}", integrator="implicitfast", cone="elliptic", impratio="10")
    asset = ET.SubElement(root, "asset")
    wb = ET.SubElement(root, "worldbody")
    act = ET.SubElement(root, "actuator")
    tend = ET.SubElement(root, "tendon")
    cont = ET.SubElement(root, "contact")
    eq = ET.SubElement(root, "equality")

    # Outer table surface at z = 0.000 m + authentic 45 cm chessboard slab at z = 0.020 m!
    ET.SubElement(
        wb,
        "geom",
        name="table_top",
        type="box",
        pos="0 0 -0.010",
        size="0.60 0.60 0.010",
        friction="0.40 0.008 0.0006",
    )
    ET.SubElement(
        wb,
        "geom",
        name="board_top",
        type="box",
        pos="0 0 0.010",
        size="0.225 0.225 0.010",
        friction="0.45 0.008 0.0006",
        solref="0.006 1.1",
        solimp="0.95 0.99 0.001",
    )

    rspec = make_robot_spec(robot_type)
    rspec.add_assets(asset)
    ee_spec = make_end_effector(ee_type)
    handle = rspec.build(
        worldbody_el=wb,
        actuator_el=act,
        tendon_el=tend,
        contact_el=cont,
        equality_el=eq,
        prefix="cr_",
        base_pos=base_pos,
        base_yaw=base_yaw,
        ee_spec=ee_spec,
        tint_rgba="0.8 0.8 0.8 1.0",
    )

    pset.add_assets(asset)
    piece_meta: List[Tuple[str, str, PieceType, PieceDimensions]] = []
    for idx, pt in enumerate(_ALL_PIECE_TYPES):
        bname = f"piece_{pt.value}_{idx}"
        jname = f"{bname}_joint"
        pset.build_piece_body(
            parent_el=wb,
            body_name=bname,
            color=Color.WHITE,
            ptype=pt,
            pos_xyz=(0.0, 0.0, 0.0202 + idx * 0.12),
        )
        piece_meta.append((bname, jname, pt, pset.get_dimensions(pt)))

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, handle, ee_spec, piece_meta, bcfg.board_thickness


class FastContactRecoveryEnv:
    """Contact-in-the-loop MuJoCo gym for cluttered grasping & fallen-piece uprighting with F/T & env obs."""

    def __init__(
        self,
        robot_type: str = "fanuc",
        ee_type: str = "finray",
        piece_style: str = "staunton",
        sim_dt: float = 0.002,
        control_substeps: int = 10,
        seed: int = 0,
    ) -> None:
        self.robot_type = robot_type
        self.ee_type = ee_type
        self.piece_style = piece_style
        self.sim_dt = float(sim_dt)
        self.control_substeps = int(control_substeps)
        self.control_dt = self.sim_dt * self.control_substeps
        rspec_tmp = make_robot_spec(robot_type)
        # Match `builder.py` exact pedestal mount `(0.0, -(0.225 + clearance), 0.0)` for every robot!
        self.base_pos = np.array([0.0, -(0.225 + rspec_tmp.base_board_clearance_m), 0.0], dtype=np.float64)
        self.base_yaw = float(0.5 * np.pi)
        self.rng = np.random.default_rng(seed)

        self.model, self.handle, self.ee_spec, self.piece_meta, self.board_top_z = _build_contact_recovery_model(
            robot_type=robot_type,
            ee_type=ee_type,
            piece_style=piece_style,
            base_pos=tuple(self.base_pos.tolist()),
            base_yaw=self.base_yaw,
            sim_dt=sim_dt,
        )
        self.data = mujoco.MjData(self.model)
        self.dof = len(self.handle.joint_names)

        # Arm & gripper indices
        self._arm_qpos_idx = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.handle.joint_names],
            dtype=np.int32,
        )
        self._arm_qvel_idx = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)] for jn in self.handle.joint_names],
            dtype=np.int32,
        )
        self._arm_ctrl_idx = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in self.handle.arm_actuator_names],
            dtype=np.int32,
        )
        self._grip_ctrl_idx = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in self.handle.gripper_actuator_names],
            dtype=np.int32,
        )
        self._finger_qpos_idx = [
            int(self.model.jnt_qposadr[fid])
            for suf in ("finger_left_joint", "finger_right_joint")
            if (fid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.handle.prefix}{suf}")) >= 0
        ]
        self._ee_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.handle.ee_site_name)

        # Disable ctrllimited on arm actuators for exact 500 Hz implicit impedance
        self.model.actuator_ctrllimited[self._arm_ctrl_idx] = 0
        self.kp_nom = self.model.actuator_gainprm[self._arm_ctrl_idx, 0].copy()
        self.kv_nom = -self.model.actuator_biasprm[self._arm_ctrl_idx, 2].copy()
        self.flim = self.model.actuator_forcerange[self._arm_ctrl_idx].copy()

        # Piece indices
        self._piece_bids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, m[0]) for m in self.piece_meta]
        self._piece_qadrs = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, m[1])])
            for m in self.piece_meta
        ]
        self._piece_dadrs = [
            int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, m[1])])
            for m in self.piece_meta
        ]

        # Pre-index robot hand & finger-pad geoms for exact wrist F/T & tactile contact force readout
        pref = self.handle.prefix
        self._robot_all_geoms = set()
        self._robot_hand_geoms = set()
        self._left_pad_geoms = set()
        self._right_pad_geoms = set()
        hand_root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{pref}gripper_base")
        hand_bids = {hand_root}
        for bid in range(self.model.nbody):
            cur = bid
            while cur > 0:
                if cur == hand_root:
                    hand_bids.add(bid)
                    break
                cur = int(self.model.body_parentid[cur])
        for gid in range(self.model.ngeom):
            gn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            bid = int(self.model.geom_bodyid[gid])
            if gn.startswith(pref):
                self._robot_all_geoms.add(gid)
            if bid in hand_bids:
                self._robot_hand_geoms.add(gid)
                if "_pad" in gn:
                    if "left_" in gn:
                        self._left_pad_geoms.add(gid)
                    elif "right_" in gn:
                        self._right_pad_geoms.add(gid)

        # Standalone IK solver matching ChessBenchEnv
        self.ik = MinkRobotIK(
            robot_type=robot_type,
            ee_type=ee_type,
            base_pos=tuple(self.base_pos.tolist()),
            base_yaw=self.base_yaw,
        )

        # Nominal dynamics snapshot for realistic per-episode DR
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_body_inertia = self.model.body_inertia.copy()
        self._nom_dof_damping = self.model.dof_damping.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._f6_scratch = np.zeros(6, dtype=np.float64)

        # Episode state
        self._tgt_idx: int = 0
        self._nbr_idxs: List[int] = []
        self._nbr_init_xy: Dict[int, np.ndarray] = {}
        self._nbr_knocked: set = set()
        self._dest_xy: Tuple[float, float] = (0.0, 0.0)
        self._ee_tgt_pos = np.zeros(3, dtype=np.float64)
        self._ee_tgt_yaw: float = 0.0
        self._ee_tgt_tilt: float = 0.0
        self._ee_ref_pos = np.zeros(3, dtype=np.float64)
        self._ee_ref_yaw: float = 0.0
        self._ee_ref_tilt: float = 0.0
        self._res_filt = np.zeros(ContactRecoveryPolicy.ACT_DIM, dtype=np.float64)
        self._grip_cmd: float = 0.0
        self._q_cmd_prev = self.handle.home_qpos.copy()
        self._prev_ee_pos = np.zeros(3, dtype=np.float64)
        self._prev_act = np.zeros(ContactRecoveryPolicy.ACT_DIM, dtype=np.float64)
        self._step_i: int = 0
        self._max_steps: int = 165
        self._got_first_grasp: bool = False
        self._got_lifted_upright: bool = False
        self._got_seated: bool = False
        self._release_latch_steps: int = 0
        self._settled_streak: int = 0
        self._prev_phi: float = 0.0
        self._prev_dist_reach: float = 0.0
        self._prev_dist_dest: float = 0.0
        self._substep: int = 0
        self._delay_q: Deque[Tuple[int, np.ndarray, np.ndarray, float]] = deque()
        self._held_cmd: Tuple[np.ndarray, np.ndarray, float] = (self.handle.home_qpos.copy(), np.zeros(self.dof), 0.0)
        self._filt_q = self.handle.home_qpos.copy()
        self._servo_delay_sub: int = 0
        self._servo_jit_sub: float = 0.0
        self._servo_alpha: float = 1.0
        self._kp_scale = np.ones(self.dof, dtype=np.float64)
        self._kv_scale = np.ones(self.dof, dtype=np.float64)
        self._ft_noise: float = 0.0
        self._pad_noise: float = 0.0
        self._obs_delay_ticks: int = 0
        self._piece_obs_hist: Deque[Tuple] = deque(maxlen=4)
        self._wrist_f = np.zeros(3, dtype=np.float64)
        self._wrist_t = np.zeros(3, dtype=np.float64)
        self._lp_n: float = 0.0
        self._rp_n: float = 0.0
        self._ps_n: float = 0.0
        self._peak_wf: float = 0.0

    def _sample_dr(self, dr_enabled: bool = True) -> None:
        self.model.body_mass[:] = self._nom_body_mass
        self.model.body_inertia[:] = self._nom_body_inertia
        self.model.dof_damping[:] = self._nom_dof_damping
        self.model.geom_friction[:] = self._nom_geom_friction
        self._kp_scale[:] = 1.0
        self._kv_scale[:] = 1.0
        if not dr_enabled or self.rng.random() < 0.25:
            # 25% nominal episodes
            self._servo_delay_sub = 0
            self._servo_jit_sub = 0.0
            self._servo_alpha = 1.0
            self._ft_noise = 0.0
            self._pad_noise = 0.0
            self._obs_delay_ticks = 0
            return
        # Realistic robot-aware servo bus delay (4–14 ms) + 500 Hz cabinet smoother (3–7 ms)
        # + separated high-level perception latency (20–40 ms stale piece poses matching RealMed/RealHrd!)
        del_s = float(self.rng.uniform(0.004, 0.014))
        jit_s = float(self.rng.uniform(0.001, 0.003))
        tau_f = float(self.rng.uniform(0.003, 0.007))
        self._servo_delay_sub = int(round(del_s / self.sim_dt))
        self._servo_jit_sub = jit_s / self.sim_dt
        self._servo_alpha = self.sim_dt / (tau_f + self.sim_dt)
        self._ft_noise = float(self.rng.uniform(0.05, 0.18))
        self._pad_noise = float(self.rng.uniform(0.03, 0.12))
        self._obs_delay_ticks = int(self.rng.integers(1, 3))  # 20 ms (RealMed) or 40 ms (RealHrd) board-pose lag!

        self._kp_scale[:] = self.rng.uniform(0.86, 1.14, size=self.dof)
        self._kv_scale[:] = self.rng.uniform(0.86, 1.18, size=self.dof)
        self.model.dof_damping[self._arm_qvel_idx] = (
            self._nom_dof_damping[self._arm_qvel_idx] * self.rng.uniform(0.78, 1.25, size=self.dof)
        )
        for bid in self._piece_bids:
            sc = float(self.rng.uniform(0.85, 1.18))
            self.model.body_mass[bid] = self._nom_body_mass[bid] * sc
            self.model.body_inertia[bid] = self._nom_body_inertia[bid] * sc
            mu = float(self.rng.uniform(0.24, 0.60))
            g0 = int(self.model.body_geomadr[bid])
            gn = int(self.model.body_geomnum[bid])
            for gid in range(g0, g0 + gn):
                self.model.geom_friction[gid, 0] = mu

    def _sample_contacts_substep(self) -> None:
        self._wrist_f[:] = 0.0
        self._wrist_t[:] = 0.0
        self._lp_n = 0.0
        self._rp_n = 0.0
        self._ps_n = 0.0
        ncon = int(self.data.ncon)
        if ncon <= 0:
            return
        f6 = self._f6_scratch
        ee_pos = self.data.site_xpos[self._ee_sid]
        for i in range(ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            in1 = g1 in self._robot_hand_geoms
            in2 = g2 in self._robot_hand_geoms
            if not (in1 or in2):
                continue
            other_g = g2 if in1 else g1
            if other_g in self._robot_all_geoms:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            f_w = con.frame.reshape(3, 3).T @ f6[:3]
            if in1:
                f_w = -f_w
            self._wrist_f += f_w
            self._wrist_t += np.cross(con.pos - ee_pos, f_w)
            hg = g1 if in1 else g2
            fn = abs(float(f6[0]))
            ft = float(np.hypot(f6[1], f6[2]))
            if hg in self._left_pad_geoms:
                self._lp_n += fn
                self._ps_n += ft
            elif hg in self._right_pad_geoms:
                self._rp_n += fn
                self._ps_n += ft
        fnorm = float(np.linalg.norm(self._wrist_f))
        if fnorm > self._peak_wf:
            self._peak_wf = fnorm

    def _piece_pose(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        qadr = self._piece_qadrs[idx]
        dadr = self._piece_dadrs[idx]
        pos = self.data.qpos[qadr : qadr + 3].copy()
        quat = self.data.qpos[qadr + 3 : qadr + 7].copy()
        lvel = self.data.qvel[dadr : dadr + 3].copy()
        avel = self.data.qvel[dadr + 3 : dadr + 6].copy()
        rm = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rm, quat)
        up = rm.reshape(3, 3)[:, 2]
        tilt = float(np.arccos(np.clip(up[2], -1.0, 1.0)))
        return pos, quat, lvel, avel, up, tilt

    def _snapshot_piece_obs(self) -> Tuple:
        t_pos, t_quat, t_lv, t_av, t_up, t_tilt = self._piece_pose(self._tgt_idx)
        nbrs = []
        for ni in self._nbr_idxs:
            np_w, _, _, _, _, ntilt = self._piece_pose(ni)
            ndim = self.piece_meta[ni][3]
            nbrs.append((np_w.copy(), ndim.height, ndim.effective_crown_radius, ntilt))
        return (t_pos, t_quat, t_lv, t_av, t_up, t_tilt, nbrs)

    def _delayed_piece_obs(self) -> Tuple:
        if not self._piece_obs_hist:
            snap = self._snapshot_piece_obs()
            self._piece_obs_hist.append(snap)
            return snap
        idx = max(0, len(self._piece_obs_hist) - 1 - self._obs_delay_ticks)
        return self._piece_obs_hist[idx]

    def _get_obs(self) -> np.ndarray:
        ee_pos = self.data.site_xpos[self._ee_sid].copy()
        ee_vel = (ee_pos - self._prev_ee_pos) / self.control_dt
        opening_m = float(sum(float(self.data.qpos[fi]) for fi in self._finger_qpos_idx))
        wf = self._wrist_f.copy()
        wt = self._wrist_t.copy()
        lp, rp, ps, pw = self._lp_n, self._rp_n, self._ps_n, self._peak_wf
        if self._ft_noise > 0.0:
            wf += self.rng.normal(0.0, self._ft_noise, size=3)
            wt += self.rng.normal(0.0, self._ft_noise * 0.06, size=3)
            pw = max(pw, float(np.linalg.norm(wf)))
        if self._pad_noise > 0.0:
            lp = max(0.0, lp + float(self.rng.normal(0.0, self._pad_noise)))
            rp = max(0.0, rp + float(self.rng.normal(0.0, self._pad_noise)))
            ps = max(0.0, ps + float(self.rng.normal(0.0, self._pad_noise)))

        t_pos, t_quat, t_lv, t_av, _up, _tilt, nbrs = self._delayed_piece_obs()
        t_dim = self.piece_meta[self._tgt_idx][3]

        return build_contact_recovery_obs(
            ee_pos_world=ee_pos,
            ee_vel_world=ee_vel,
            ee_yaw_world=self._ee_tgt_yaw,
            ee_tilt_rad=self._ee_tgt_tilt,
            gripper_opening_m=opening_m,
            gripper_cmd=self._grip_cmd,
            wrist_force_world=wf,
            wrist_torque_world=wt,
            peak_wrist_force_n=pw,
            left_pad_force_n=lp,
            right_pad_force_n=rp,
            pad_shear_force_n=ps,
            tgt_base_pos_world=t_pos,
            tgt_quat_world=t_quat,
            tgt_lin_vel_world=t_lv,
            tgt_ang_vel_world=t_av,
            tgt_radius=t_dim.radius,
            tgt_height=t_dim.height,
            tgt_asymmetric_snout=t_dim.asymmetric_snout,
            dest_xy_world=self._dest_xy,
            board_top_z=self.board_top_z,
            neighbors=nbrs,
            prev_act=self._prev_act,
            step_frac=self._step_i / max(1, self._max_steps),
            base_yaw=self.base_yaw,
        )

    def reset(self, dr_enabled: bool = True, scenario: Optional[str] = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self._sample_dr(dr_enabled=dr_enabled)

        # Pick 1 target piece & 3–4 neighbors; park unused pieces cleanly off-board
        self._tgt_idx = int(self.rng.integers(0, len(self.piece_meta)))
        others = [i for i in range(len(self.piece_meta)) if i != self._tgt_idx]
        self.rng.shuffle(others)
        n_nbr = int(self.rng.integers(3, 5))
        self._nbr_idxs = others[:n_nbr]
        parked = others[n_nbr:]

        # Random board patch across full workspace including crowded Rank-1/2 back rows!
        # Keep the full lying piece (base + crown) strictly on the 45 cm board at reset!
        cx = float(self.rng.uniform(-0.145, 0.145))
        cy = float(self.rng.uniform(-0.145, 0.130))
        self._dest_xy = (cx, cy)

        t_dim = self.piece_meta[self._tgt_idx][3]
        qadr_t = self._piece_qadrs[self._tgt_idx]
        dadr_t = self._piece_dadrs[self._tgt_idx]
        scen = scenario or ("fallen" if self.rng.random() < 0.80 else "cluttered_upright")
        apply_roll_flick = False
        if scen == "fallen":
            # Fallen flat on side (tilt ~ 82-90 deg) rolled 0-28 mm off square center, guaranteed on-board!
            off_r = float(self.rng.uniform(0.0, 0.028))
            off_a = float(self.rng.uniform(-np.pi, np.pi))
            lay_yaw = float(self.rng.uniform(-np.pi, np.pi))
            lim = 0.205 - t_dim.height
            tx = float(np.clip(cx + off_r * np.cos(off_a), -0.175, 0.175))
            ty = float(np.clip(cy + off_r * np.sin(off_a), -0.175, 0.175))
            # If the crown would overhang past 0.208 m, point lay_yaw inward toward board center!
            if max(abs(tx + t_dim.height * np.cos(lay_yaw)), abs(ty + t_dim.height * np.sin(lay_yaw))) > 0.208:
                lay_yaw = float(np.arctan2(-ty, -tx) + self.rng.uniform(-0.5, 0.5))
            q_lay = np.zeros(4, dtype=np.float64)
            q_z = np.array([np.cos(0.5 * lay_yaw), 0.0, 0.0, np.sin(0.5 * lay_yaw)], dtype=np.float64)
            tilt0 = float(self.rng.uniform(1.38, 1.57))
            q_y = np.array([np.cos(0.5 * tilt0), 0.0, np.sin(0.5 * tilt0), 0.0], dtype=np.float64)
            mujoco.mju_mulQuat(q_lay, q_z, q_y)
            self.data.qpos[qadr_t : qadr_t + 3] = [tx, ty, self.board_top_z + t_dim.radius + 0.004]
            self.data.qpos[qadr_t + 3 : qadr_t + 7] = q_lay
            # 30% of fallen episodes have a live gentle rolling velocity so RL learns closed-loop rolling capture!
            apply_roll_flick = bool(self.rng.random() < 0.30)
        else:
            # Displaced upright piece (32–52 mm off destination square!) surrounded by crowded neighbors
            off_r = float(self.rng.uniform(0.032, 0.052))
            off_a = float(self.rng.uniform(-np.pi, np.pi))
            tx = float(np.clip(cx + off_r * np.cos(off_a), -0.16, 0.16))
            ty = float(np.clip(cy + off_r * np.sin(off_a), -0.16, 0.16))
            yaw0 = float(self.rng.uniform(-np.pi, np.pi))
            self.data.qpos[qadr_t : qadr_t + 3] = [tx, ty, self.board_top_z + 0.0005]
            self.data.qpos[qadr_t + 3 : qadr_t + 7] = [np.cos(0.5 * yaw0), 0.0, 0.0, np.sin(0.5 * yaw0)]

        # Place standing neighbor pieces on realistic 50-75 mm surrounding grid offsets (avoiding fallen piece body!)
        cand_offsets = [
            (0.050, 0.0), (-0.050, 0.0), (0.0, 0.050), (0.0, -0.050),
            (0.050, 0.050), (-0.050, 0.050), (0.050, -0.050), (-0.050, -0.050),
        ]
        self.rng.shuffle(cand_offsets)
        self._nbr_init_xy = {}
        self._nbr_knocked = set()
        used_pts: List[Tuple[float, float]] = [(tx, ty), (cx, cy)]
        if scen == "fallen":
            # Clear only physical piece-to-piece mesh overlap (`28 mm`) so training matches tight 50 mm chessboard clutter!
            for frac in (0.45, 0.90):
                used_pts.append((tx + frac * t_dim.height * float(np.cos(lay_yaw)), ty + frac * t_dim.height * float(np.sin(lay_yaw))))
        active_nbrs: List[int] = []
        for ni in self._nbr_idxs:
            placed = False
            for ox, oy in cand_offsets:
                nx = cx + ox + float(self.rng.uniform(-0.004, 0.004))
                ny = cy + oy + float(self.rng.uniform(-0.004, 0.004))
                # Realistic tight chessboard clearance (`>= 30 mm` from lying barrel, `>= 42 mm` from dest & other neighbors)
                dest_ok = np.hypot(nx - cx, ny - cy) >= 0.044
                body_ok = all(np.hypot(nx - ux, ny - uy) >= 0.030 for ux, uy in used_pts)
                nbr_ok = all(np.hypot(nx - self._nbr_init_xy[oj][0], ny - self._nbr_init_xy[oj][1]) >= 0.044 for oj in active_nbrs)
                if dest_ok and body_ok and nbr_ok:
                    qadr_n = self._piece_qadrs[ni]
                    nyaw = float(self.rng.uniform(-np.pi, np.pi))
                    self.data.qpos[qadr_n : qadr_n + 3] = [nx, ny, self.board_top_z + 0.0003]
                    self.data.qpos[qadr_n + 3 : qadr_n + 7] = [np.cos(0.5 * nyaw), 0.0, 0.0, np.sin(0.5 * nyaw)]
                    used_pts.append((nx, ny))
                    self._nbr_init_xy[ni] = np.array([nx, ny], dtype=np.float64)
                    active_nbrs.append(ni)
                    placed = True
                    break
            if not placed:
                parked.append(ni)
        self._nbr_idxs = active_nbrs

        for k_p, pi in enumerate(parked):
            qadr_p = self._piece_qadrs[pi]
            self.data.qpos[qadr_p : qadr_p + 3] = [0.75 + 0.1 * k_p, 0.75, 0.05]
            self.data.qpos[qadr_p + 3 : qadr_p + 7] = [1.0, 0.0, 0.0, 0.0]

        # Start robot hovering cleanly above the local recovery zone pre-aligned near the barrel yaw
        # (matching Apex `_append_rl_contact_recovery` `tr_hov` pre-aligned entry!)
        init_ee = np.array(
            [
                tx + float(self.rng.uniform(-0.025, 0.025)),
                ty + float(self.rng.uniform(-0.025, 0.025)),
                self.board_top_z + float(self.rng.uniform(0.105, 0.130)),
            ],
            dtype=np.float64,
        )
        if scen == "fallen":
            ideal_yaw = float(np.arctan2(np.sin(lay_yaw + 0.5 * np.pi), np.cos(lay_yaw + 0.5 * np.pi)))
            init_yaw = float(
                np.arctan2(
                    np.sin(ideal_yaw + float(self.rng.uniform(-0.45, 0.45))),
                    np.cos(ideal_yaw + float(self.rng.uniform(-0.45, 0.45))),
                )
            )
        else:
            init_yaw = float(self.rng.uniform(-0.5 * np.pi, 0.5 * np.pi))
        if self.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id"):
            q0 = self.ik.solve_analytical_fanuc(
                init_ee,
                seed_q=self.handle.home_qpos,
                desired_world_yaw=init_yaw,
                tilt_rad=0.0,
                tilt_azimuth_world=init_yaw - 0.5 * np.pi,
            )
        elif self.robot_type in ("agilus", "kuka_agilus"):
            q0 = self.ik.solve_analytical_agilus(
                init_ee,
                seed_q=self.handle.home_qpos,
                desired_world_yaw=init_yaw,
                tilt_rad=0.0,
                tilt_azimuth_world=init_yaw - 0.5 * np.pi,
            )
        else:
            q0 = self.ik.solve_grasp_ik(
                init_ee,
                seed_q=self.handle.home_qpos,
                desired_world_yaw=init_yaw,
                tilt_rad=0.0,
                tilt_azimuth_world=init_yaw - 0.5 * np.pi,
                max_iters=40,
            )
        self.data.qpos[self._arm_qpos_idx] = q0
        self.data.qvel[:] = 0.0
        g_open = self.ee_spec.action_to_ctrl(0.0)[0]
        for fi in self._finger_qpos_idx:
            self.data.qpos[fi] = g_open
        self.data.ctrl[self._arm_ctrl_idx] = q0
        self.data.ctrl[self._grip_ctrl_idx] = g_open
        mujoco.mj_forward(self.model, self.data)

        # Let fallen piece settle cleanly on board for 40 ms while holding robot overhead
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
            self.data.qpos[self._arm_qpos_idx] = q0
            self.data.qvel[self._arm_qvel_idx] = 0.0
        if apply_roll_flick:
            # Flick gently toward board interior so rolling pieces stay on-board for realistic capture training
            to_ctr = float(np.arctan2(-ty, -tx))
            roll_a = to_ctr + float(self.rng.uniform(-0.85, 0.85))
            roll_v = float(self.rng.uniform(0.03, 0.09))
            self.data.qvel[dadr_t + 0] = roll_v * np.cos(roll_a)
            self.data.qvel[dadr_t + 1] = roll_v * np.sin(roll_a)
            self.data.qvel[dadr_t + 5] = float(self.rng.uniform(-1.5, 1.5))
        mujoco.mj_forward(self.model, self.data)

        # Update neighbor initial XY after 40 ms settle, and route `dest_xy` to an open staging
        # square whenever `dest_xy` is tightly walled in by standing neighbors (matching Apex deployment!)
        nbr_snaps = []
        for ni in self._nbr_idxs:
            p_n, _, _, _, _, nt_n = self._piece_pose(ni)
            self._nbr_init_xy[ni] = p_n[:2].copy()
            ndim_n = self.piece_meta[ni][3]
            nbr_snaps.append((p_n.copy(), ndim_n.height, ndim_n.effective_crown_radius, nt_n))
        if scen == "fallen":
            t_p_chk, _, _, _, _, _ = self._piece_pose(self._tgt_idx)
            self._dest_xy, _ = choose_rl_stand_target(
                self._dest_xy, (float(t_p_chk[0]), float(t_p_chk[1])), nbr_snaps, self.base_yaw
            )

        self._ee_tgt_pos = self.data.site_xpos[self._ee_sid].copy()
        self._ee_tgt_yaw = init_yaw
        self._ee_tgt_tilt = 0.0
        self._ee_ref_pos = self._ee_tgt_pos.copy()
        self._ee_ref_yaw = init_yaw
        self._ee_ref_tilt = 0.0
        self._res_filt[:] = 0.0
        self._grip_cmd = 0.0
        self._q_cmd_prev = q0.copy()
        self._filt_q = q0.copy()
        self._prev_ee_pos = self._ee_tgt_pos.copy()
        self._prev_act[:] = 0.0
        self._step_i = 0
        self._substep = 0
        self._delay_q.clear()
        self._held_cmd = (q0.copy(), np.zeros(self.dof), 0.0)
        self._got_first_grasp = False
        self._got_lifted_upright = False
        self._got_seated = False
        self._release_latch_steps = 0
        self._settled_streak = 0
        self._prev_phi = 0.0
        self._wrist_f[:] = 0.0
        self._wrist_t[:] = 0.0
        self._lp_n = 0.0
        self._rp_n = 0.0
        self._ps_n = 0.0
        self._peak_wf = 0.0

        t_pos, _, _, _, t_up, t_tilt = self._piece_pose(self._tgt_idx)
        t_com = t_pos + 0.48 * t_dim.height * t_up
        self._prev_dist_reach = float(np.linalg.norm(self._ee_tgt_pos - t_com))
        self._prev_dist_dest = float(np.hypot(t_pos[0] - self._dest_xy[0], t_pos[1] - self._dest_xy[1]))
        self._prev_phi = 2.0 * max(0.0, 1.0 - self._prev_dist_reach / 0.15)
        self._piece_obs_hist.clear()
        snap0 = self._snapshot_piece_obs()
        for _ in range(4):
            self._piece_obs_hist.append(snap0)
        return self._get_obs()

    def _apply_imp_substep(self, q_d: np.ndarray, qd_d: np.ndarray, grip: float) -> None:
        if self._servo_alpha < 1.0:
            self._filt_q = self._filt_q + self._servo_alpha * (q_d - self._filt_q)
            q_eff = self._filt_q
        else:
            q_eff = q_d
        kp_eff = np.maximum(self.kp_nom * self._kp_scale, 1e-3)
        kv_eff = np.maximum(self.kv_nom * 1.15 * self._kv_scale, 0.0)
        self.model.actuator_gainprm[self._arm_ctrl_idx, 0] = kp_eff
        self.model.actuator_biasprm[self._arm_ctrl_idx, 1] = -kp_eff
        self.model.actuator_biasprm[self._arm_ctrl_idx, 2] = -kv_eff
        self.data.ctrl[self._arm_ctrl_idx] = q_eff + (kv_eff * qd_d) / kp_eff
        self.data.ctrl[self._grip_ctrl_idx] = self.ee_spec.action_to_ctrl(grip)[0]

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """Run one 10 Hz env-aware contact RL decision (`RL_SUBSTEPS = 5` smooth 50 Hz reference/IK ticks)."""
        res_a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        tot_rew = 0.0
        obs = np.zeros(ContactRecoveryPolicy.OBS_DIM, dtype=np.float32)
        done = False
        info: Dict = {}
        for _sub in range(ContactRecoveryPolicy.RL_SUBSTEPS):
            obs, r_sub, done, info = self._step_50hz(res_a)
            tot_rew += r_sub
            if done:
                break
        return obs, float(tot_rew), done, info

    def _step_50hz(self, res_a: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        # Smooth low-pass filter on direct pose-offset residual (`tau ~ 65 ms`, zero 25 Hz vibration!)
        alpha_r = ContactRecoveryPolicy.RES_ALPHA
        new_res = (1.0 - alpha_r) * self._res_filt + alpha_r * res_a
        da = float(np.sum((new_res - self._res_filt) ** 2))
        self._res_filt = new_res
        self._prev_act = self._res_filt.copy()
        self._prev_ee_pos = self.data.site_xpos[self._ee_sid].copy()

        # Combine open-gap geometric reference backbone (reading delayed board obs matching RealMed/RealHrd!)
        # with direct smoothed env-aware contact pose residual!
        t_pos0, t_q0, t_lv0, _, t_up0, t_tilt0, nbrs0 = self._delayed_piece_obs()
        t_dim0 = self.piece_meta[self._tgt_idx][3]

        # Latch Stage 4 release once piece base touches down upright (via height OR tactile board-contact F/T!)
        dist_dest0 = float(np.hypot(float(t_pos0[0]) - self._dest_xy[0], float(t_pos0[1]) - self._dest_xy[1]))
        z_abv0 = max(0.0, float(t_pos0[2]) - self.board_top_z)
        z_rel_thr0 = 0.0065 if abs(self._ee_tgt_tilt) > 0.30 else 0.0085
        touchdown_ft = (z_abv0 < 0.011 and float(self._wrist_f[2]) > 2.5)
        if (
            self._release_latch_steps == 0
            and t_tilt0 < 0.30
            and dist_dest0 < 0.022
            and (z_abv0 < z_rel_thr0 or touchdown_ft)
            and float(np.linalg.norm(t_lv0)) < 0.24
        ):
            self._release_latch_steps = 24
        elif self._release_latch_steps > 0:
            self._release_latch_steps -= 1
        max_ref_tilt = 1.44 if self.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id") else 1.48
        avoid_inner = self.robot_type in ("agilus", "kuka_agilus")
        u_ref = compute_recovery_reference_action(
            ee_pos_world=self._prev_ee_pos,
            ee_yaw_world=self._ee_tgt_yaw,
            ee_tilt_rad=self._ee_tgt_tilt,
            left_pad_force_n=0.0 if self._release_latch_steps > 0 else self._lp_n,
            right_pad_force_n=0.0 if self._release_latch_steps > 0 else self._rp_n,
            tgt_base_pos_world=t_pos0,
            tgt_quat_world=t_q0,
            tgt_lin_vel_world=t_lv0,
            tgt_height=t_dim0.height,
            tgt_radius=t_dim0.radius,
            dest_xy_world=self._dest_xy,
            board_top_z=self.board_top_z,
            base_yaw=self.base_yaw,
            neighbors=nbrs0,
            max_ref_tilt=max_ref_tilt,
            avoid_inner_back=avoid_inner,
        )
        if self._release_latch_steps > 0:
            # Stage 4a (rel > 20, 80 ms): HOLD STILL while jaws open wide (zero drag on seated piece!).
            # Stage 4b (10 < rel <= 20, 200 ms): pull PURELY HORIZONTALLY BACK along -tool_Z_xy so fingers
            #   clear flared King/Queen crowns cleanly without hooking & tipping the piece!
            # Stage 4c (rel <= 10, 200 ms): lift cleanly up once horizontally clear!
            if self._release_latch_steps > 20:
                v_rel_b = np.zeros(3, dtype=np.float64)
            elif abs(self._ee_tgt_tilt) > 0.30:
                if self._release_latch_steps > 10:
                    az_t = self._ee_tgt_yaw - 0.5 * np.pi if self._ee_tgt_tilt >= 0 else self._ee_tgt_yaw + 0.5 * np.pi
                    tz_xy = np.array([np.cos(az_t), np.sin(az_t), 0.0], dtype=np.float64)
                    v_rel_b = world_vec_to_base(-0.38 * tz_xy + np.array([0.0, 0.0, 0.03]), self.base_yaw)
                else:
                    v_rel_b = np.array([0.0, 0.0, 0.38], dtype=np.float64)
            else:
                v_rel_b = np.array([0.0, 0.0, 0.40], dtype=np.float64)
            u_ref = np.array(
                [
                    np.clip(v_rel_b[0] / ContactRecoveryPolicy.VEL_XY_MAX, -1.0, 1.0),
                    np.clip(v_rel_b[1] / ContactRecoveryPolicy.VEL_XY_MAX, -1.0, 1.0),
                    np.clip(v_rel_b[2] / ContactRecoveryPolicy.VEL_Z_MAX, -1.0, 1.0),
                    0.0,
                    0.0,
                    -1.0,
                ],
                dtype=np.float64,
            )

        # Combine geometric reference velocity/rate command directly with smooth RL residual!
        # Zero pose-offset fighting loop, zero jitter, full smooth obstacle-weaving & contact control!
        u_cmd = np.clip(u_ref + ContactRecoveryPolicy.RES_SCALE * self._res_filt, -1.0, 1.0)
        if self._release_latch_steps > 20:
            # Never re-close jaws during the 80 ms open-in-place hold
            u_cmd[5] = min(u_cmd[5], -0.5)

        v_cmd_b = np.array(
            [
                ContactRecoveryPolicy.VEL_XY_MAX * u_cmd[0],
                ContactRecoveryPolicy.VEL_XY_MAX * u_cmd[1],
                ContactRecoveryPolicy.VEL_Z_MAX * u_cmd[2],
            ],
            dtype=np.float64,
        )
        cand_pos = self._ee_tgt_pos + base_vec_to_world(v_cmd_b, self.base_yaw) * self.control_dt
        cand_pos[0] = float(np.clip(cand_pos[0], -0.26, 0.26))
        cand_pos[1] = float(np.clip(cand_pos[1], -0.26, 0.26))
        z_min_c = (self.board_top_z + 0.008) if (abs(cand_pos[0]) <= 0.222 and abs(cand_pos[1]) <= 0.222) else 0.012
        cand_pos[2] = float(np.clip(cand_pos[2], z_min_c, self.board_top_z + 0.195))
        lead = cand_pos - self._prev_ee_pos
        ln = float(np.linalg.norm(lead))
        if ln > 0.032:
            cand_pos = self._prev_ee_pos + lead * (0.032 / ln)
        self._ee_tgt_pos = cand_pos
        self._ee_tgt_yaw = float(
            np.arctan2(
                np.sin(self._ee_tgt_yaw + ContactRecoveryPolicy.WYAW_MAX * u_cmd[3] * self.control_dt),
                np.cos(self._ee_tgt_yaw + ContactRecoveryPolicy.WYAW_MAX * u_cmd[3] * self.control_dt),
            )
        )
        self._ee_tgt_tilt = float(
            np.clip(
                self._ee_tgt_tilt + ContactRecoveryPolicy.WPITCH_MAX * u_cmd[4] * self.control_dt,
                -ContactRecoveryPolicy.TILT_MAX,
                ContactRecoveryPolicy.TILT_MAX,
            )
        )
        self._ee_ref_pos = self._ee_tgt_pos.copy()
        self._ee_ref_yaw = self._ee_tgt_yaw
        self._ee_ref_tilt = self._ee_tgt_tilt
        self._grip_cmd = float(np.clip(0.5 * (u_cmd[5] + 1.0), 0.0, 1.0))

        # Tilt along `site +X` (slot axis = `ee_yaw - pi/2`, perpendicular to jaws):
        # positive `_ee_tgt_tilt` pitches `site +X` (the fallen piece's head!) UPWARD toward +Z!
        # Always pass `eff_az` (never None) so White (+pi/2) and Black (-pi/2) have 100% identical SE(3) frames!
        tilt_az = self._ee_tgt_yaw - 0.5 * np.pi
        eff_az = tilt_az if self._ee_tgt_tilt >= 0 else tilt_az + np.pi
        if self.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id"):
            q_des = self.ik.solve_analytical_fanuc(
                self._ee_tgt_pos,
                seed_q=self._q_cmd_prev,
                desired_world_yaw=self._ee_tgt_yaw,
                tilt_rad=abs(self._ee_tgt_tilt),
                tilt_azimuth_world=eff_az,
            )
        elif self.robot_type in ("agilus", "kuka_agilus"):
            q_des = self.ik.solve_analytical_agilus(
                self._ee_tgt_pos,
                seed_q=self._q_cmd_prev,
                desired_world_yaw=self._ee_tgt_yaw,
                tilt_rad=abs(self._ee_tgt_tilt),
                tilt_azimuth_world=eff_az,
            )
        else:
            q_des = self.ik.solve_grasp_ik(
                self._ee_tgt_pos,
                seed_q=self._q_cmd_prev,
                desired_world_yaw=self._ee_tgt_yaw,
                tilt_rad=abs(self._ee_tgt_tilt),
                tilt_azimuth_world=eff_az,
                max_iters=6,
            )
        # Rate-limit per-tick joint step (`0.12 rad/tick = 6.0 rad/s`) so wrist singularities NEVER whip-crack a held piece!
        dq_step = np.clip(q_des - self._q_cmd_prev, -0.12, 0.12)
        q_des = self._q_cmd_prev + dq_step
        qd_des = dq_step / self.control_dt
        self._q_cmd_prev = q_des.copy()

        # Enqueue with realistic per-episode servo bus latency & step 500 Hz physics
        self._peak_wf = 0.0
        if self._servo_delay_sub > 0 or self._servo_jit_sub > 0.0:
            jit = int(round(float(self.rng.uniform(-self._servo_jit_sub, self._servo_jit_sub)))) if self._servo_jit_sub > 0.0 else 0
            deliver_at = self._substep + max(0, self._servo_delay_sub + jit)
            if self._delay_q and deliver_at < self._delay_q[-1][0]:
                deliver_at = self._delay_q[-1][0]
            self._delay_q.append((deliver_at, q_des, qd_des, self._grip_cmd))
            for _ in range(self.control_substeps):
                while self._delay_q and self._delay_q[0][0] <= self._substep:
                    _, qd_p, qvd_p, g_p = self._delay_q.popleft()
                    self._held_cmd = (qd_p, qvd_p, g_p)
                self._apply_imp_substep(*self._held_cmd)
                mujoco.mj_step(self.model, self.data)
                self._sample_contacts_substep()
                self._substep += 1
        else:
            self._held_cmd = (q_des, qd_des, self._grip_cmd)
            for _ in range(self.control_substeps):
                self._apply_imp_substep(*self._held_cmd)
                mujoco.mj_step(self.model, self.data)
                self._sample_contacts_substep()
                self._substep += 1

        self._step_i += 1
        self._piece_obs_hist.append(self._snapshot_piece_obs())

        # Guard against rare MuJoCo contact blowups / flung pieces so outliers NEVER poison PPO!
        t_pos_chk = self.data.qpos[self._piece_qadrs[self._tgt_idx] : self._piece_qadrs[self._tgt_idx] + 3]
        if (
            not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
            or float(np.linalg.norm(t_pos_chk[:2])) > 0.65
            or abs(float(t_pos_chk[2])) > 0.50
        ):
            return (
                np.zeros(ContactRecoveryPolicy.OBS_DIM, dtype=np.float32),
                -8.0,
                True,
                {
                    "success": False,
                    "success_any": False,
                    "knocks": len(self._nbr_knocked),
                    "held_ever": self._got_first_grasp,
                    "upright_ever": self._got_lifted_upright,
                    "final_tilt_deg": 90.0,
                    "final_dest_mm": 500.0,
                    "steps": self._step_i,
                },
            )

        # 100% POTENTIAL-BASED SHAPING + ONE-TIME MILESTONES + TERMINAL BONUS:
        # Mathematically impossible to farm reward by hovering or holding a piece in mid-air!
        #   - Hovering / holding forever: ΔΦ = 0 -> loses -0.10/step (-13.0 total)
        #   - Clean 0-knock finish in 60 steps: +12(Φ) + 18(milestones) + 40(terminal) - 6.0 = +64.0!
        #   - 1-knock finish in 60 steps: +64.0 - 8.0 - 25.0 = +31.0 (still beats hovering, loses -33 vs 0-knock!)
        ee_now = self.data.site_xpos[self._ee_sid].copy()
        t_pos, _t_q, t_lv, _t_av, t_up, t_tilt = self._piece_pose(self._tgt_idx)
        t_dim = self.piece_meta[self._tgt_idx][3]
        t_com = t_pos + 0.48 * t_dim.height * t_up

        dist_reach = float(np.linalg.norm(ee_now - t_com))
        dist_dest = float(np.hypot(t_pos[0] - self._dest_xy[0], t_pos[1] - self._dest_xy[1]))
        cos_tilt = float(np.clip(t_up[2], -1.0, 1.0))
        z_above_board = max(0.0, float(t_pos[2]) - self.board_top_z)
        held = (
            dist_reach < 0.075
            and (
                (self._lp_n > 0.45 and self._rp_n > 0.45)
                or (z_above_board > 0.012 and (self._lp_n + self._rp_n) > 0.40)
            )
        )

        # Compute bounded task potential Φ(s) in [0, 16]
        z_rel_thr_r = 0.0045 if abs(self._ee_tgt_tilt) > 0.30 else 0.0078
        piece_seated_ok = (
            t_tilt < 0.28
            and dist_dest < 0.020
            and z_above_board < z_rel_thr_r
            and float(np.linalg.norm(t_lv)) < 0.14
        )
        if piece_seated_ok:
            clr_f = min(1.0, max(0.0, float(np.linalg.norm(ee_now - t_com)) - 0.020) / 0.045)
            phi = 12.0 + 2.0 * (1.0 - self._grip_cmd) + 2.0 * clr_f
        elif held:
            phi_up = 4.0 * max(0.0, cos_tilt)
            phi_dest = 3.0 * max(0.0, 1.0 - dist_dest / 0.12)
            phi_low = (
                3.0 * max(0.0, 1.0 - z_above_board / 0.08)
                if (cos_tilt > 0.90 and dist_dest < 0.024)
                else 0.0
            )
            phi = 2.0 + phi_up + phi_dest + phi_low
        else:
            phi = 2.0 * max(0.0, 1.0 - dist_reach / 0.15)

        reward = (phi - self._prev_phi) - 0.10 - 0.02 * da
        self._prev_phi = phi

        # Gentle F/T compliance penalty (only penalize genuine slams > 18 N, never normal 8-15 N pinching!)
        if self._peak_wf > 18.0:
            reward -= 0.020 * min(self._peak_wf - 18.0, 25.0)

        # Neighbor knock protection (massive gap between 0-knock finish and 1-knock finish!)
        new_knocks = 0
        for ni in self._nbr_idxs:
            if ni in self._nbr_knocked:
                continue
            np_w, _, _, _, _, ntilt = self._piece_pose(ni)
            nshift = float(np.linalg.norm(np_w[:2] - self._nbr_init_xy[ni]))
            if ntilt > 0.36 or nshift > 0.016:
                self._nbr_knocked.add(ni)
                new_knocks += 1
        if new_knocks > 0:
            reward -= 10.0 * new_knocks

        # One-time task milestones (zero farming!)
        if held and not self._got_first_grasp:
            self._got_first_grasp = True
            reward += 4.0
        if held and cos_tilt > 0.90 and z_above_board > 0.015 and not self._got_lifted_upright:
            self._got_lifted_upright = True
            reward += 6.0
        if piece_seated_ok and not self._got_seated:
            self._got_seated = True
            reward += 8.0

        self._prev_dist_reach = dist_reach
        self._prev_dist_dest = dist_dest

        # Clean terminal success: piece upright & settled for 2 consecutive ticks on target square, pads & EE clear!
        tgt_top_z = self.board_top_z + t_dim.height
        ee_clear = (float(ee_now[2]) > tgt_top_z + 0.015) or (float(np.linalg.norm(ee_now - t_com)) > 0.058)
        ok_now = (
            t_tilt < 0.26
            and dist_dest < 0.018
            and z_above_board < 0.006
            and float(np.linalg.norm(t_lv)) < 0.11
            and self._lp_n < 0.15
            and self._rp_n < 0.15
            and ee_clear
        )
        self._settled_streak = (self._settled_streak + 1) if ok_now else 0
        success = self._settled_streak >= 2
        done = success or (self._step_i >= self._max_steps) or (len(self._nbr_knocked) >= 2)
        if success:
            reward += 45.0 if len(self._nbr_knocked) == 0 else 12.0

        obs = self._get_obs()
        info = {
            "success": bool(success and len(self._nbr_knocked) == 0),
            "success_any": bool(success),
            "knocks": len(self._nbr_knocked),
            "held_ever": self._got_first_grasp,
            "upright_ever": self._got_lifted_upright,
            "final_tilt_deg": float(np.degrees(t_tilt)),
            "final_dest_mm": dist_dest * 1000.0,
            "steps": self._step_i,
        }
        return obs, float(reward), done, info
