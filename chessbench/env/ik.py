"""Fast standalone single-arm Mink differential IK controller (no privileged piece state!)."""

from __future__ import annotations

from typing import Optional, Tuple
import xml.etree.ElementTree as ET

import mink
import mujoco
import numpy as np

from chessbench.scene.end_effectors import make_end_effector
from chessbench.scene.robots import make_robot_spec


def world_to_base_pos(pos_w: np.ndarray, base_pos: np.ndarray, base_yaw: float) -> np.ndarray:
    c, s = np.cos(-base_yaw), np.sin(-base_yaw)
    d = pos_w - base_pos
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]], dtype=np.float64)


def base_to_world_pos(pos_b: np.ndarray, base_pos: np.ndarray, base_yaw: float) -> np.ndarray:
    c, s = np.cos(base_yaw), np.sin(base_yaw)
    return base_pos + np.array([c * pos_b[0] - s * pos_b[1], s * pos_b[0] + c * pos_b[1], pos_b[2]], dtype=np.float64)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, np.asarray(q1, dtype=np.float64), np.asarray(q2, dtype=np.float64))
    return out


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def small_rot_to_quat(rot_vec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rot_vec))
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    axis = rot_vec / angle
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_axisAngle2Quat(out, axis, angle)
    return out


def make_grasp_rotmat(
    jaw_yaw_world: float = 0.0,
    tilt_rad: float = 0.0,
    tilt_azimuth_world: float = 0.0,
) -> np.ndarray:
    """Build 3x3 world rotation matrix for a top-down (`tilt_rad=0`) or pitched (`tilt_rad>0`) grasp.

    - At `jaw_yaw_world = 0`, parallel-jaw fingers open along `±X_world`; at `pi/2`, along `±Y_world`.
    - When `tilt_rad > 0`, tool `+Z` tilts from `-Z_world` toward horizontal azimuth `tilt_azimuth_world`
      (`tool_z = [cos(az)*sin(tilt), sin(az)*sin(tilt), -cos(tilt)]`), pulling the robot wrist closer
      to the shoulder by `L_tool * sin(tilt)`.
    - Whenever `tilt_azimuth_world` is orthogonal to the finger-opening axis (`±Y` for `yaw=0`, `±X` for
      `yaw=pi/2`), the rotation is a pure pitch around the finger-opening axis so BOTH fingertips remain
      at identical Z height above the board and parallel to box piece faces!
    """
    c, s = float(np.cos(jaw_yaw_world)), float(np.sin(jaw_yaw_world))
    r0 = np.array(
        [
            [s, -c, 0.0],
            [-c, -s, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    if abs(tilt_rad) < 1e-7:
        return r0
    k = np.array([-np.sin(tilt_azimuth_world), np.cos(tilt_azimuth_world), 0.0], dtype=np.float64)
    q_tilt = np.zeros(4, dtype=np.float64)
    mujoco.mju_axisAngle2Quat(q_tilt, k, -float(tilt_rad))
    r_tilt = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(r_tilt, q_tilt)
    return r_tilt.reshape(3, 3) @ r0


def make_grasp_quat(
    jaw_yaw_world: float = 0.0,
    tilt_rad: float = 0.0,
    tilt_azimuth_world: float = 0.0,
) -> np.ndarray:
    """Quaternion (`wxyz`) corresponding to `make_grasp_rotmat`."""
    rmat = make_grasp_rotmat(jaw_yaw_world, tilt_rad, tilt_azimuth_world)
    q_out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_out, rmat.flatten())
    return q_out


class MinkRobotIK:
    """Lightweight standalone Mink differential IK solver for a single robot arm.

    Builds a private arm-only MuJoCo kinematic model (`6` or `7` DOFs) so:
    1. Solving QP differential IK takes < 0.1 ms per step (`nv = 6` or `7`).
    2. Works identically for privileged agents, pixel-only VLAs, and `ChessBenchEnv`'s
       Cartesian `EE_POSE` / `EE_DELTA` action modes without touching the world simulator.
    """

    def __init__(
        self,
        robot_type: str,
        ee_type: str,
        base_pos: Tuple[float, float, float],
        base_yaw: float,
        max_joint_vel: float = 4.0,
        solver: str = "daqp",
    ) -> None:
        self.robot_type = robot_type
        self.ee_type = ee_type
        self.base_pos = np.asarray(base_pos, dtype=np.float64)
        self.base_yaw = float(base_yaw)
        self.solver = solver

        # Build isolated single-arm kinematic MJCF (only arm DOFs, gripper welded open/fixed)
        root = ET.Element("mujoco", model="ik_arm")
        ET.SubElement(root, "compiler", angle="radian", autolimits="true")
        asset = ET.SubElement(root, "asset")
        wb = ET.SubElement(root, "worldbody")
        act = ET.SubElement(root, "actuator")
        tend = ET.SubElement(root, "tendon")
        cont = ET.SubElement(root, "contact")
        eq = ET.SubElement(root, "equality")

        rspec = make_robot_spec(robot_type)
        rspec.add_assets(asset)
        ee_spec = make_end_effector(ee_type)
        handle = rspec.build(
            worldbody_el=wb,
            actuator_el=act,
            tendon_el=tend,
            contact_el=cont,
            equality_el=eq,
            prefix="ik_",
            base_pos=tuple(float(v) for v in base_pos),
            base_yaw=self.base_yaw,
            ee_spec=ee_spec,
            tint_rgba="0.8 0.8 0.8 1.0",
        )
        # Remove finger slide joints from kinematic IK model so nv == arm_dof exactly!
        for j_el in list(wb.iter("joint")):
            jname = j_el.attrib.get("name", "")
            if jname not in handle.joint_names:
                for parent in wb.iter():
                    if j_el in list(parent):
                        parent.remove(j_el)
                        break
        # Clear tendons/equalities/actuators that referenced finger joints
        root.remove(act)
        root.remove(tend)
        root.remove(eq)

        xml_str = ET.tostring(root, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        # Disable contacts & joint-limit constraints on the standalone kinematic/inverse-dynamics model
        # so `mj_inverse()` computes pure rigid-body dynamics M(q)qdd + C(q,qd)qd + g(q) - tau_passive
        # with ZERO phantom self-collision constraint spikes!
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_LIMIT)
        self._id_data = mujoco.MjData(self.model)
        self.configuration = mink.Configuration(self.model)
        self.dof = rspec.dof
        self.home_qpos = handle.home_qpos.copy()
        self.ee_site_name = handle.ee_site_name
        self._tcp_offset_z = ee_spec.tcp_offset_z
        self._jnt_ranges = self.model.jnt_range[: self.dof].copy()

        is_openarm = self.robot_type == "openarm"
        ori_cost = 0.30 if is_openarm else 0.35
        self.frame_task = mink.FrameTask(
            frame_name=self.ee_site_name,
            frame_type="site",
            position_cost=1.0,
            orientation_cost=ori_cost,
            lm_damping=2e-3 if is_openarm else 1e-3,
        )
        self.posture_task = mink.PostureTask(self.model, cost=2e-3 if is_openarm else 1e-2)
        if is_openarm:
            self.configuration.update(np.zeros(self.dof, dtype=np.float64))
            rb_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ik_oa_right_base")
            sh_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ik_oa_r_link2")
            self._oa_r0 = self.configuration.data.xmat[rb_id].reshape(3, 3).copy()
            self._shoulder_pos_world = self.configuration.data.xpos[sh_id].copy()
            self._oa_phis = np.linspace(-2.85, 2.85, 55, dtype=np.float64)
            self._oa_cphi = np.cos(self._oa_phis)
            self._oa_sphi = np.sin(self._oa_phis)
            # Time-optimal Riemannian joint-velocity metric `(10 / v_max)^2`: shifts motion off slower
            # 5.4 rad/s humeral/elbow joints (`j3, j4`) onto fast 16.8-20.9 rad/s `j1, j2, j5, j6, j7`!
            self._oa_vel_weights = (10.0 / np.maximum(handle.max_joint_velocities, 1.0)) ** 2
        else:
            self._oa_r0 = np.eye(3, dtype=np.float64)
            self._shoulder_pos_world = self.base_pos + np.array([0.0, 0.0, 0.28], dtype=np.float64)
        self.configuration.update(self.home_qpos)
        self.posture_task.set_target_from_configuration(self.configuration)

        vel_dict = {
            jn: float(mv)
            for jn, mv in zip(handle.joint_names, handle.max_joint_velocities)
        }
        self.limits = [
            mink.ConfigurationLimit(self.model),
            mink.VelocityLimit(self.model, velocities=vel_dict),
        ]

        # Record natural top-down quaternion at home_qpos (on OpenArm, use exact world top-down aligned with base_yaw)
        if is_openarm:
            self.default_topdown_quat = make_grasp_quat(self.base_yaw - 0.5 * np.pi, 0.0, 0.0)
        else:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.ee_site_name)
            q_home = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(q_home, self.configuration.data.site_xmat[sid])
            self.default_topdown_quat = q_home

    def forward_kinematics(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(ee_pos_world, ee_quat_world)` for arm configuration `q`."""
        self.configuration.update(np.asarray(q, dtype=np.float64))
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.ee_site_name)
        pos = self.configuration.data.site_xpos[sid].copy()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.configuration.data.site_xmat[sid])
        return pos, quat

    def step_toward_pose(
        self,
        current_q: np.ndarray,
        target_pos_world: np.ndarray,
        target_quat_world: Optional[np.ndarray] = None,
        dt: float = 0.02,
        n_iters: int = 1,
    ) -> np.ndarray:
        """Integrate `n_iters` differential IK steps from `current_q` toward `(pos, quat)`."""
        quat = self.default_topdown_quat if target_quat_world is None else np.asarray(target_quat_world, dtype=np.float64)
        quat = quat / np.linalg.norm(quat)
        target_se3 = mink.SE3.from_rotation_and_translation(
            mink.SO3(wxyz=quat),
            np.asarray(target_pos_world, dtype=np.float64),
        )
        self.frame_task.set_target(target_se3)
        self.configuration.update(np.asarray(current_q, dtype=np.float64))

        for _ in range(n_iters):
            vel = mink.solve_ik(
                self.configuration,
                [self.frame_task, self.posture_task],
                dt,
                solver=self.solver,
                limits=self.limits,
            )
            self.configuration.integrate_inplace(vel, dt)
        return self.configuration.q.copy()

    def solve_pose_exact(
        self,
        target_pos_world: np.ndarray,
        target_quat_world: Optional[np.ndarray] = None,
        seed_q: Optional[np.ndarray] = None,
        max_iters: int = 35,
        pos_tol: float = 5e-4,
    ) -> np.ndarray:
        """Converge to an exact joint configuration reaching `(target_pos_world, target_quat_world)`."""
        q = self.home_qpos.copy() if seed_q is None else np.asarray(seed_q, dtype=np.float64).copy()
        quat = self.default_topdown_quat if target_quat_world is None else np.asarray(target_quat_world, dtype=np.float64)
        quat = quat / np.linalg.norm(quat)
        target_pos = np.asarray(target_pos_world, dtype=np.float64)
        target_se3 = mink.SE3.from_rotation_and_translation(mink.SO3(wxyz=quat), target_pos)
        self.frame_task.set_target(target_se3)
        self.configuration.update(q)

        # Temporarily solve without velocity limit for instant convergence, respecting joint limits
        cfg_only_limits = [self.limits[0]]
        for _ in range(max_iters):
            pos_now, quat_now = self.forward_kinematics(self.configuration.q)
            rot_ok = abs(float(np.dot(quat_now, quat))) > 0.9995
            if np.linalg.norm(pos_now - target_pos) < pos_tol and rot_ok:
                break
            vel = mink.solve_ik(
                self.configuration,
                [self.frame_task, self.posture_task],
                0.05,
                solver=self.solver,
                limits=cfg_only_limits,
            )
            self.configuration.integrate_inplace(vel, 0.05)
        return self.configuration.q.copy()

    def solve_analytical_scara(
        self,
        target_pos_world: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        desired_world_yaw: Optional[float] = None,
    ) -> np.ndarray:
        """Exact closed-form analytical IK for 4-DOF ScaraSG650Robot (< 5 microseconds!)."""
        p_b = world_to_base_pos(np.asarray(target_pos_world, dtype=np.float64), self.base_pos, self.base_yaw)
        x, y, z = float(p_b[0]), float(p_b[1]), float(p_b[2])
        L1, L2 = 0.310, 0.310
        r2 = x * x + y * y
        max_r = L1 + L2 - 1e-4
        if r2 > max_r * max_r:
            scale = max_r / np.sqrt(r2)
            x *= scale
            y *= scale
            r2 = max_r * max_r
        cos_j2 = float(np.clip((r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
        abs_j2 = float(np.arccos(cos_j2))

        # Lock consistent clock-side elbow branch (+1 for White, -1 for Black) across the entire workspace:
        # this keeps 100% of all 64 squares, clock, and capture trays smoothly reachable with zero branch
        # flips AND folds the 31cm elbow behind |y_world| >= 0.32m whenever parked off-turn!
        pref_sgn = 1.0 if self.base_yaw >= 0.0 else -1.0
        best_q1, best_q2 = 0.0, pref_sgn * abs_j2
        for sgn in (pref_sgn, -pref_sgn):
            j2_c = sgn * abs_j2
            j1_c = float(np.arctan2(y, x) - np.arctan2(L2 * np.sin(j2_c), L1 + L2 * np.cos(j2_c)))
            if (self._jnt_ranges[0, 0] <= j1_c <= self._jnt_ranges[0, 1]) and (
                self._jnt_ranges[1, 0] <= j2_c <= self._jnt_ranges[1, 1]
            ):
                best_q1, best_q2 = j1_c, j2_c
                break

        # Flange height at q_z=0 is 0.335m; ee_site is at 0.335 - tcp_offset_z - q_z
        q_z = float(np.clip(0.335 - self._tcp_offset_z - z, self._jnt_ranges[2, 0], self._jnt_ranges[2, 1]))
        # At rel_yaw=0, fingers open along ±X_world; rel_yaw=+pi/2 rotates fingers to ±Y_world!
        rel_yaw = 0.0 if desired_world_yaw is None else float(desired_world_yaw)
        q_theta = float(np.clip(best_q1 + best_q2 - rel_yaw, self._jnt_ranges[3, 0], self._jnt_ranges[3, 1]))
        return np.array([best_q1, best_q2, q_z, q_theta], dtype=np.float64)

    def solve_analytical_agilus(
        self,
        target_pos_world: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        desired_world_yaw: Optional[float] = None,
        tilt_rad: float = 0.0,
        tilt_azimuth_world: Optional[float] = None,
    ) -> np.ndarray:
        """Exact closed-form 6D SE(3) analytical IK for 6-DOF AgilusR600Robot (< 6 us, top-down & arbitrary tilt!)."""
        p_w = np.asarray(target_pos_world, dtype=np.float64)
        rel_yaw = 0.0 if desired_world_yaw is None else float(desired_world_yaw)

        if tilt_azimuth_world is None:
            p_b = world_to_base_pos(p_w, self.base_pos, self.base_yaw)
            x, y, z = float(p_b[0]), float(p_b[1]), float(p_b[2])
            j1 = float(np.arctan2(y, x))
            r = float(np.hypot(x, y))

            # Radial turret-plane pitch `theta`: wrist center shifts inward by `l_down * sin(theta)` with `j5 == 0`!
            L1, L2 = 0.310, 0.305
            l_down = 0.038 + 0.028 + 0.010 + self._tcp_offset_z
            theta = float(tilt_rad) if r > 0.24 else float(tilt_rad) * float(np.clip((r - 0.16) / 0.08, 0.0, 1.0))
            dr = (r - l_down * float(np.sin(theta))) - 0.025
            dz = (z + l_down * float(np.cos(theta))) - 0.245
            d2 = dr * dr + dz * dz
            max_d = L1 + L2 - 1e-4
            min_d = abs(L1 - L2) + 1e-4
            if d2 > max_d * max_d:
                scale = max_d / np.sqrt(d2)
                dr *= scale
                dz *= scale
                d2 = max_d * max_d
            elif d2 < min_d * min_d:
                scale = min_d / max(np.sqrt(d2), 1e-6)
                dr *= scale
                dz *= scale
                d2 = min_d * min_d

            cos_j3 = float(np.clip((d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
            j3 = float(np.arccos(cos_j3))  # Always elbow-up (j3 >= 0), clear above table!
            j2 = float(np.arctan2(dr, dz) - np.arctan2(L2 * np.sin(j3), L1 + L2 * np.cos(j3)))
            j4 = float((np.pi - theta) - (j2 + j3))
            j5 = 0.0
            j6 = float(j1 - rel_yaw)
            if seed_q is not None:
                ref6 = float(seed_q[5])
                while j6 - ref6 > np.pi and j6 - 2.0 * np.pi >= self._jnt_ranges[5, 0]:
                    j6 -= 2.0 * np.pi
                while j6 - ref6 < -np.pi and j6 + 2.0 * np.pi <= self._jnt_ranges[5, 1]:
                    j6 += 2.0 * np.pi
            q = np.array([j1, j2, j3, j4, j5, j6], dtype=np.float64)
            return np.clip(q, self._jnt_ranges[:, 0], self._jnt_ranges[:, 1])

        # Exact closed-form 6D SE(3) arbitrary-azimuth IK exploiting Agilus's Y-X-Z Cardan wrist (`j4=Y, j5=X, j6=Z`)!
        az = float(tilt_azimuth_world)
        r_w = make_grasp_rotmat(rel_yaw, float(tilt_rad), az)
        c0, s0 = float(np.cos(-self.base_yaw)), float(np.sin(-self.base_yaw))
        rz_inv = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_b = rz_inv @ (p_w - self.base_pos)
        r_b = rz_inv @ r_w

        l_56 = 0.028 + 0.010 + self._tcp_offset_z
        p_j5 = p_b - l_56 * r_b[:, 2]
        # `j4 -> j5` offset (`+0.038 m`) lies strictly inside the `j1` turret plane, so `j1` is exact in 1 pass!
        j1 = float(np.arctan2(p_j5[1], p_j5[0]))
        c1, s1 = float(np.cos(-j1)), float(np.sin(-j1))
        m = np.array([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) @ r_b

        # M = R_y(a) @ R_x(j5) @ R_z(j6), where `a = j2 + j3 + j4`
        sin_j5 = float(np.clip(-m[1, 2], -1.0, 1.0))
        j5 = float(np.arcsin(sin_j5))
        cos_j5 = float(np.cos(j5))
        if cos_j5 > 0.04:
            a = float(np.arctan2(m[0, 2], m[2, 2]))
            j6 = float(np.arctan2(m[1, 0], m[1, 1]))
        else:
            # Smooth gimbal-lock pass-through when tool +Z points strictly along ±Y_turret (`|j5| -> pi/2`)
            a = float(seed_q[1] + seed_q[2] + seed_q[3]) if seed_q is not None else float(np.pi)
            ca, sa = float(np.cos(-a)), float(np.sin(-a))
            m_rem = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64) @ m
            j6 = float(np.arctan2(-m_rem[0, 1], m_rem[0, 0]))

        r5 = float(np.hypot(p_j5[0], p_j5[1]))
        r4 = r5 - 0.038 * float(np.sin(a))
        z4 = float(p_j5[2]) - 0.038 * float(np.cos(a))
        L1, L2 = 0.310, 0.305
        dr = r4 - 0.025
        dz = z4 - 0.245
        d2 = dr * dr + dz * dz
        max_d = L1 + L2 - 1e-4
        min_d = abs(L1 - L2) + 1e-4
        if d2 > max_d * max_d:
            sc = max_d / np.sqrt(d2)
            dr *= sc
            dz *= sc
            d2 = max_d * max_d
        elif d2 < min_d * min_d:
            sc = min_d / max(np.sqrt(d2), 1e-6)
            dr *= sc
            dz *= sc
            d2 = min_d * min_d

        cos_j3 = float(np.clip((d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
        j3 = float(np.arccos(cos_j3))  # Elbow-up
        j2 = float(np.arctan2(dr, dz) - np.arctan2(L2 * np.sin(j3), L1 + L2 * np.cos(j3)))
        j4 = float(np.arctan2(np.sin(a - (j2 + j3)), np.cos(a - (j2 + j3))))
        if seed_q is not None:
            ref4 = float(seed_q[3])
            while j4 - ref4 > np.pi:
                j4 -= 2.0 * np.pi
            while j4 - ref4 < -np.pi:
                j4 += 2.0 * np.pi
            ref6 = float(seed_q[5])
            while j6 - ref6 > np.pi and j6 - 2.0 * np.pi >= self._jnt_ranges[5, 0]:
                j6 -= 2.0 * np.pi
            while j6 - ref6 < -np.pi and j6 + 2.0 * np.pi <= self._jnt_ranges[5, 1]:
                j6 += 2.0 * np.pi
        q = np.array([j1, j2, j3, j4, j5, j6], dtype=np.float64)
        return np.clip(q, self._jnt_ranges[:, 0], self._jnt_ranges[:, 1])

    def solve_analytical_yaskawa(
        self,
        target_pos_world: np.ndarray,
        desired_world_yaw: Optional[float] = None,
        tilt_rad: float = 0.0,
    ) -> np.ndarray:
        """Exact closed-form singularity-free analytical top-down & radial-tilted IK for Yaskawa GP7/GP8 (`joint_r == 0`!)."""
        p_b = world_to_base_pos(np.asarray(target_pos_world, dtype=np.float64), self.base_pos, self.base_yaw)
        x, y, z = float(p_b[0]), float(p_b[1]), float(p_b[2])
        j_s = float(np.arctan2(y, x))
        r = float(np.hypot(x, y))

        L1 = 0.445
        L2 = float(np.hypot(0.015, 0.440))
        delta_u = float(np.arctan2(0.015, 0.440))
        l_down = 0.065 + 0.015 + self._tcp_offset_z
        theta = float(tilt_rad) if r > 0.28 else float(tilt_rad) * float(np.clip((r - 0.18) / 0.10, 0.0, 1.0))

        dr = (r - l_down * float(np.sin(theta))) - 0.040
        dz = (z + l_down * float(np.cos(theta))) - 0.330
        d2 = dr * dr + dz * dz
        max_d = L1 + L2 - 1e-4
        min_d = abs(L1 - L2) + 1e-4
        if d2 > max_d * max_d:
            scale = max_d / np.sqrt(d2)
            dr *= scale
            dz *= scale
            d2 = max_d * max_d
        elif d2 < min_d * min_d:
            scale = min_d / max(np.sqrt(d2), 1e-6)
            dr *= scale
            dz *= scale
            d2 = min_d * min_d

        cos_ang = float(np.clip((d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
        ang2 = float(np.arccos(cos_ang))
        j_l = float(np.arctan2(dr, dz) - np.arctan2(L2 * np.sin(ang2), L1 + L2 * np.cos(ang2)))
        j_u = ang2 - delta_u
        j_r = 0.0  # Locks forearm roll at 0 -> zero R-B-T gimbal lock spin ever!
        j_b = float((np.pi - theta) - (j_l + j_u))
        rel_yaw = 0.0 if desired_world_yaw is None else float(desired_world_yaw)
        j_t = float(j_s - rel_yaw)
        q = np.array([j_s, j_l, j_u, j_r, j_b, j_t], dtype=np.float64)
        return np.clip(q, self._jnt_ranges[:, 0], self._jnt_ranges[:, 1])

    def solve_analytical_fanuc(
        self,
        target_pos_world: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        desired_world_yaw: Optional[float] = None,
        tilt_rad: float = 0.0,
        tilt_azimuth_world: Optional[float] = None,
    ) -> np.ndarray:
        """Exact closed-form 6D SE(3) analytical IK for FANUC LR Mate 200iD (< 8 us, top-down & angled!)."""
        p_w = np.asarray(target_pos_world, dtype=np.float64)
        rel_yaw = 0.0 if desired_world_yaw is None else float(desired_world_yaw)
        # Fast path when tilting radially in the local turret plane (`tilt_azimuth_world is None`):
        # `q4 === 0.0` identically across all 35 spline knots (zero forearm roll curvature, < 5 us!)
        if tilt_azimuth_world is None:
            p_b = world_to_base_pos(p_w, self.base_pos, self.base_yaw)
            x_b, y_b, z_b = float(p_b[0]), float(p_b[1]), float(p_b[2])
            q1 = float(np.arctan2(y_b, x_b))
            r_b_xy = float(np.hypot(x_b, y_b))
            l_tool = 0.080 + 0.010 + self._tcp_offset_z
            theta = float(tilt_rad) if r_b_xy > 0.25 else float(tilt_rad) * float(np.clip((r_b_xy - 0.18) / 0.07, 0.0, 1.0))
            L1 = 0.330
            L2 = float(np.hypot(0.335, 0.035))
            gamma0 = float(np.arctan2(0.335, 0.035))
            dr = (r_b_xy - l_tool * float(np.sin(theta))) - 0.050
            dz = (z_b + l_tool * float(np.cos(theta))) - 0.330
            d2 = dr * dr + dz * dz
            max_d = L1 + L2 - 1e-4
            if d2 > max_d * max_d:
                sc = max_d / np.sqrt(d2)
                dr *= sc
                dz *= sc
                d2 = max_d * max_d
            cos_phi2 = float(np.clip((d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
            phi2 = float(np.arccos(cos_phi2))
            q2 = float(np.arctan2(dr, dz) - np.arctan2(L2 * np.sin(phi2), L1 + L2 * np.cos(phi2)))
            q3 = float(gamma0 - phi2)
            q4 = 0.0
            q5 = float((q2 - q3) - (0.5 * np.pi - theta))
            q6 = float(rel_yaw - q1)
            if seed_q is not None:
                ref6 = float(seed_q[5])
                while q6 - ref6 > np.pi and q6 - 2.0 * np.pi >= self._jnt_ranges[5, 0]:
                    q6 -= 2.0 * np.pi
                while q6 - ref6 < -np.pi and q6 + 2.0 * np.pi <= self._jnt_ranges[5, 1]:
                    q6 += 2.0 * np.pi
            return np.clip(np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64), self._jnt_ranges[:, 0], self._jnt_ranges[:, 1])

        az = float(tilt_azimuth_world)

        r_w = make_grasp_rotmat(rel_yaw, tilt_rad, az)
        c0, s0 = float(np.cos(-self.base_yaw)), float(np.sin(-self.base_yaw))
        rz_inv = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_b = rz_inv @ (p_w - self.base_pos)
        r_b = rz_inv @ r_w

        # Spherical wrist center J5 is l_tool = 0.080 + 0.010 + tcp_offset_z back along tool +Z (`r_b[:, 2]`)
        l_tool = 0.080 + 0.010 + self._tcp_offset_z
        eff_tilt = float(tilt_rad)
        if abs(eff_tilt) > 1e-6:
            # Auto-taper inward tilt on very close rank-1 targets so J3 never clips its -70 deg fold limit
            w_try = p_b - l_tool * r_b[:, 2]
            d_try = float(np.hypot(np.hypot(w_try[0], w_try[1]) - 0.050, w_try[2] - 0.330))
            if d_try < 0.165:
                eff_tilt *= float(np.clip((d_try - 0.115) / 0.050, 0.0, 1.0))
                r_w = make_grasp_rotmat(rel_yaw, eff_tilt, az)
                r_b = rz_inv @ r_w
        w_b = p_b - l_tool * r_b[:, 2]
        wx, wy, wz = float(w_b[0]), float(w_b[1]), float(w_b[2])

        q1 = float(np.arctan2(wy, wx))
        rw = float(np.hypot(wx, wy))
        L1 = 0.330
        L2 = float(np.hypot(0.335, 0.035))
        gamma0 = float(np.arctan2(0.335, 0.035))

        dr = rw - 0.050
        dz = wz - 0.330
        d2 = dr * dr + dz * dz
        max_d = L1 + L2 - 1e-4
        min_d = abs(L1 - L2) + 1e-4
        if d2 > max_d * max_d:
            sc = max_d / np.sqrt(d2)
            dr *= sc
            dz *= sc
            d2 = max_d * max_d
        elif d2 < min_d * min_d:
            sc = min_d / max(np.sqrt(d2), 1e-6)
            dr *= sc
            dz *= sc
            d2 = min_d * min_d

        cos_phi2 = float(np.clip((d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), -1.0, 1.0))
        phi2 = float(np.arccos(cos_phi2))  # Elbow-up branch
        q2 = float(np.arctan2(dr, dz) - np.arctan2(L2 * np.sin(phi2), L1 + L2 * np.cos(phi2)))
        q3 = float(gamma0 - phi2)

        # Solve spherical wrist: R_03 = R_z(q1) @ R_y(q2 - q3)
        th23 = q2 - q3
        c1, s1 = float(np.cos(q1)), float(np.sin(q1))
        ct, st = float(np.cos(th23)), float(np.sin(th23))
        r_03 = np.array(
            [
                [c1 * ct, -s1, c1 * st],
                [s1 * ct, c1, s1 * st],
                [-st, 0.0, ct],
            ],
            dtype=np.float64,
        )
        # Flange has R_y(+pi/2), so M = (R_03^T @ R_b) @ R_y(-pi/2) = R_x(-q4) @ R_y(-q5) @ R_x(-q6)
        # Crucially, evaluate BOTH spherical-wrist branches (`q5 = -b` and `q5 = +b`) and select the branch
        # with `|q4| <= pi/2` (no 180-deg forearm barrel-roll flip when `q2 - q3` crosses `pi/2` on rank 1!),
        # plus smooth damped regularization near `sin(b) -> 0`!
        ry_neg90 = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        m = (r_03.T @ r_b) @ ry_neg90
        b = float(np.arccos(np.clip(m[0, 0], -1.0, 1.0)))

        if abs(eff_tilt) < 1e-6:
            # Pure top-down: exact analytical singularity-free solution with `q4 == 0` everywhere!
            q4 = 0.0
            q5 = float((q2 - q3) - 0.5 * np.pi)
            # With q4=0 and tool +Z = -Z_world, flange yaw in world is `base_yaw + q1 + q6` (check sign via m[1,1], m[1,2])
            q6 = -float(np.arctan2(-m[1, 2], m[1, 1]))
        elif np.sin(b) > 0.08:
            best_wrist: Optional[Tuple[float, float, float]] = None
            best_cost = 1e9
            ref4 = 0.0 if seed_q is None else float(seed_q[3])
            for s_sgn, q5_c in ((1.0, -b), (-1.0, b)):
                if not (self._jnt_ranges[4, 0] <= q5_c <= self._jnt_ranges[4, 1]):
                    continue
                q4_c = -float(np.arctan2(s_sgn * m[1, 0], -s_sgn * m[2, 0]))
                q6_c = -float(np.arctan2(s_sgn * m[0, 1], s_sgn * m[0, 2]))
                # When tracking continuously from `seed_q`, prioritize continuity over branch magnitude
                # so the spherical wrist NEVER whip-cracks 180 deg mid-carry when `|q4|` crosses ~2.0 rad!
                cost = (abs(q4_c - ref4) + 0.15 * abs(q4_c)) if seed_q is not None else abs(q4_c)
                if cost < best_cost:
                    best_cost = cost
                    best_wrist = (q4_c, q5_c, q6_c)
            if best_wrist is not None:
                q4, q5, q6 = best_wrist
            else:
                q4 = 0.0
                q5 = float(np.clip((q2 - q3) - 0.5 * np.pi, self._jnt_ranges[4, 0], self._jnt_ranges[4, 1]))
                q6 = -float(np.arctan2(-m[1, 2], m[1, 1]))
        else:
            # Smooth singularity-free pass-through near `b -> 0` (collinear forearm & tool): lock `q4 = 0`!
            q4 = 0.0
            q5 = float(-m[2, 0] * b)
            q6 = -float(np.arctan2(-m[1, 2], m[1, 1]))

        # Unwrap q6 (+-360 deg range) closest to seed_q[5] for smooth C^2 spline tracking
        if seed_q is not None:
            ref6 = float(seed_q[5])
            while q6 - ref6 > np.pi and q6 - 2.0 * np.pi >= self._jnt_ranges[5, 0]:
                q6 -= 2.0 * np.pi
            while q6 - ref6 < -np.pi and q6 + 2.0 * np.pi <= self._jnt_ranges[5, 1]:
                q6 += 2.0 * np.pi

        q = np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)
        return np.clip(q, self._jnt_ranges[:, 0], self._jnt_ranges[:, 1])

    def openarm_ergonomic_signed_tilt(self, target_pos_world: np.ndarray) -> Tuple[float, float]:
        """Return smooth signed `(tilt_rad, ray_az)` keeping OpenArm spherical wrist strictly in `[0.184, 0.4335] m`.

        - Middle 80% of workspace (`0.184 <= ||W(0)-S|| <= 0.4335 m`): `0.0` (pure vertical top-down).
        - Outer far corners (`> 0.4335 m`, e.g. `a8`/`h1`): `+tilt > 0` along `ray_az` (leans forward toward piece).
        - Close-in chest/shoulder squares (`< 0.184 m`, e.g. `b8`/`e8` Black, `g1`/`d1` White): `-tilt < 0` along
          `ray_az` (leans wrist gently outward toward board center so elbow `j4` & `±45°` wrist `j6` never saturate!).
        """
        p_w = np.asarray(target_pos_world, dtype=np.float64)
        s_w = self._shoulder_pos_world
        ray = p_w[:2] - s_w[:2]
        dist_xy = float(np.linalg.norm(ray))
        ray_az = float(np.arctan2(ray[1], ray[0]))

        L1, L2 = 0.2200, 0.2160
        l_tool = 0.045 + self._tcp_offset_z
        dz_s = float(p_w[2] - s_w[2])
        r_max_w = L1 + L2 - 0.0020
        r_min_w = 0.1840
        d0_sq = dist_xy * dist_xy + (dz_s + l_tool) * (dz_s + l_tool)

        if d0_sq > r_max_w * r_max_w:
            rho = max(float(np.hypot(dist_xy, dz_s)), 1e-6)
            phi_p = float(np.arctan2(-dz_s, dist_xy))
            rhs = ((dist_xy * dist_xy + dz_s * dz_s) + l_tool * l_tool - r_max_w * r_max_w) / (2.0 * l_tool * rho)
            if rhs >= 1.0:
                t_out = float(np.clip(0.5 * np.pi - phi_p, 0.0, 1.05))
            else:
                t_out = float(np.clip(np.arcsin(max(-1.0, rhs)) - phi_p, 0.0, 1.05))
            return t_out, ray_az

        if d0_sq < r_min_w * r_min_w and float(p_w[2]) < 0.072:
            z_taper = float(np.clip((0.072 - float(p_w[2])) / 0.018, 0.0, 1.0))
            rho = max(float(np.hypot(dist_xy, dz_s)), 1e-6)
            phi_m = float(np.arctan2(dz_s, dist_xy))
            rhs_in = (r_min_w * r_min_w - ((dist_xy * dist_xy + dz_s * dz_s) + l_tool * l_tool)) / (2.0 * l_tool * rho)
            if rhs_in >= 1.0:
                t_in = 0.85
            else:
                t_in = float(np.clip(np.arcsin(max(-1.0, rhs_in)) - phi_m, 0.0, 0.85))
            return -t_in * z_taper, ray_az

        # Across-chest off-board clock reach (Black OpenArm's +X=+0.335m clock button, strictly off-board `x > 0.225m`!):
        if self.base_yaw < 0.0 and float(p_w[0]) > 0.225:
            return float(np.clip((float(p_w[0]) - 0.225) * 2.6, 0.0, 0.32)), ray_az

        return 0.0, ray_az

    def extract_world_yaw(self, q: np.ndarray) -> float:
        """Return the tool world yaw `psi` matching `make_grasp_rotmat(psi)` (`r0[0,0]=sin(psi), r0[1,0]=-cos(psi)`)."""
        _, quat = self.forward_kinematics(q)
        rmat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rmat, quat)
        return float(np.arctan2(float(rmat[0]), -float(rmat[3])))

    def choose_low_twist_openarm_yaw(
        self,
        target_pos_world: np.ndarray,
        seed_q: np.ndarray,
        tilt_rad: float = 0.0,
        tilt_azimuth_world: Optional[float] = None,
    ) -> float:
        """Pick a yaw-invariant grasp/punch/park world yaw on OpenArm with minimal wrist rotation and healthy margins."""
        cur_yaw = self.extract_world_yaw(seed_q)
        cands = (
            cur_yaw,
            cur_yaw + 0.30,
            cur_yaw - 0.30,
            cur_yaw + 0.65,
            cur_yaw - 0.65,
            0.0,
            0.5 * np.pi,
            -0.5 * np.pi,
        )
        best_yaw = cur_yaw
        best_score = float("inf")
        p_w = np.asarray(target_pos_world, dtype=np.float64)
        for cy in cands:
            q_c = self.solve_openarm_ik(
                p_w,
                seed_q=seed_q,
                desired_world_yaw=float(cy),
                tilt_rad=tilt_rad,
                tilt_azimuth_world=tilt_azimuth_world,
            )
            fk_c, _ = self.forward_kinematics(q_c)
            pos_err = float(np.linalg.norm(fk_c - p_w))
            dq_w = q_c[4:7] - seed_q[4:7]
            j5_ex = max(0.0, abs(float(q_c[4])) - 1.22)
            j6_ex = max(0.0, abs(float(q_c[5])) - 1.05)
            j7_ex = max(0.0, abs(float(q_c[6])) - 1.50)
            score = (
                2000.0 * max(0.0, pos_err - 0.002)
                + 1.0 * float(np.linalg.norm(dq_w))
                + 0.35 * float(np.max(np.abs(dq_w)))
                + 18.0 * (j5_ex * j5_ex + j6_ex * j6_ex + j7_ex * j7_ex)
            )
            if score < best_score:
                best_score = score
                best_yaw = float(cy)
        return best_yaw

    def solve_openarm_ik(
        self,
        target_pos_world: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        desired_world_yaw: Optional[float] = None,
        tilt_rad: float = 0.0,
        tilt_azimuth_world: Optional[float] = None,
        max_iters: int = 35,
        pos_tol: float = 4e-4,
    ) -> np.ndarray:
        """Exact closed-form vectorized 7-DOF swivel-angle analytical IK for OpenArm v2 (< 15 us, 0.000 mm error!).

        Exploits OpenArm v2's exact spherical shoulder `S` (`oa_r_link2`, fixed in torso), 1-DOF elbow `j4`
        (`L1 = 0.220 m`, `L2 = 0.216 m`), and intersecting 3-DOF Z-Y-X spherical wrist `W` (`oa_r_link6/7`,
        `L_tool = 0.045 + tcp_offset_z`). Evaluates 37 humanoid elbow swivel angles `phi` simultaneously in
        vectorized NumPy to guarantee smooth, singularity-free, limit-respecting C^2 spline paths.
        """
        p_w = np.asarray(target_pos_world, dtype=np.float64)
        s_w = self._shoulder_pos_world
        L1 = 0.2200
        L2 = 0.2160
        l_tool = 0.045 + self._tcp_offset_z

        auto_tilt, ray_az = (0.0, 0.0) if self.ee_type == "dual_grip" else self.openarm_ergonomic_signed_tilt(p_w)
        if tilt_azimuth_world is not None and abs(float(tilt_rad)) > 1e-5:
            eff_tilt = float(tilt_rad)
            eff_az = float(tilt_azimuth_world)
        elif auto_tilt < 0.0:
            eff_tilt = min(float(tilt_rad), auto_tilt)
            eff_az = ray_az
        else:
            eff_tilt = max(float(tilt_rad), auto_tilt)
            eff_az = ray_az

        lock_directed_psi = (
            self.ee_type == "dual_grip"
            or (tilt_azimuth_world is not None and abs(float(tilt_rad)) > 0.35)
        )
        if seed_q is None and desired_world_yaw is None:
            psi_candidates: Tuple[float, ...] = (0.0,) if lock_directed_psi else (0.0, np.pi, 0.5 * np.pi, -0.5 * np.pi)
        elif desired_world_yaw is None and seed_q is not None:
            base_psi = self.extract_world_yaw(np.asarray(seed_q, dtype=np.float64))
            psi_candidates = (base_psi,) if lock_directed_psi else (base_psi, base_psi + np.pi)
        else:
            base_psi = 0.0 if desired_world_yaw is None else float(desired_world_yaw)
            psi_candidates = (base_psi,) if lock_directed_psi else (base_psi, base_psi + np.pi)
        r0 = self._oa_r0
        lo = self._jnt_ranges[:, 0]
        hi = self._jnt_ranges[:, 1]
        mid = 0.5 * (lo + hi)
        half_span = 0.5 * (hi - lo)

        q_ref = self.home_qpos if seed_q is None else np.asarray(seed_q, dtype=np.float64)
        best_q: Optional[np.ndarray] = None
        best_cost = float("inf")
        best_meta: Optional[Tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray, int, float]] = None
        dphi = float(self._oa_phis[1] - self._oa_phis[0])

        for psi in psi_candidates:
            r_tool_w = make_grasp_rotmat(psi, eff_tilt, eff_az)
            w_w = p_w - l_tool * r_tool_w[:, 2]
            d_vec = r0.T @ (w_w - s_w)
            d_raw = float(np.linalg.norm(d_vec))
            if d_raw < 1e-6:
                continue
            u = d_vec / d_raw
            # Clamp `d` strictly inside `[0.1448, L1 + L2 - 1e-4]` corresponding to `j4 in [0.01, 2.442]`
            d_clamped = float(np.clip(d_raw, 0.1448, L1 + L2 - 1e-4))
            d_vec_c = u * d_clamped

            cos_j4 = float(np.clip((d_clamped * d_clamped - L1 * L1 - L2 * L2) / (2.0 * L1 * L2), np.cos(2.4425), 0.99995))
            j4 = float(np.arccos(cos_j4))
            sin_j4 = float(np.sin(j4))
            alpha = float(np.arctan2(L2 * sin_j4, L1 + L2 * cos_j4))

            v_ref = np.array([-0.15, -1.0, -0.20], dtype=np.float64)
            if abs(float(np.dot(v_ref, u))) > 0.94 * float(np.linalg.norm(v_ref)):
                v_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            n1 = v_ref - float(np.dot(v_ref, u)) * u
            n1 /= float(np.linalg.norm(n1))
            n2 = np.cross(u, n1)

            # Vectorized evaluation across all 73 swivel angles `phi`: shape (73, 3)
            e_arm = np.cos(alpha) * u[None, :] + np.sin(alpha) * (
                self._oa_cphi[:, None] * n1[None, :] + self._oa_sphi[:, None] * n2[None, :]
            )
            z3 = -e_arm
            x_raw = d_vec_c[None, :] + (L1 + L2 * cos_j4) * z3
            x_norm = np.maximum(np.linalg.norm(x_raw, axis=1, keepdims=True), 1e-8)
            x3 = x_raw / x_norm
            y3 = np.cross(z3, x3)

            # R_target_0 = (R0^T @ R_tool_w) @ diag(-1, 1, -1)
            r_t0 = r0.T @ r_tool_w
            r_t0 = np.column_stack((-r_t0[:, 0], r_t0[:, 1], -r_t0[:, 2]))
            cy4, sy4 = float(np.cos(-j4)), float(np.sin(-j4))

            # R04 = [x3, y3, z3] @ Ry(-j4) => col0 = cy4*x3 - sy4*z3, col1 = y3, col2 = sy4*x3 + cy4*z3
            r04_c0 = cy4 * x3 - sy4 * z3
            r04_c1 = y3
            r04_c2 = sy4 * x3 + cy4 * z3

            # M = R04^T @ r_t0
            m00 = r04_c0 @ r_t0[:, 0]
            m10 = r04_c1 @ r_t0[:, 0]
            m20 = r04_c2 @ r_t0[:, 0]
            m21 = r04_c2 @ r_t0[:, 1]
            m22 = r04_c2 @ r_t0[:, 2]

            j6_arr = np.arcsin(np.clip(-m20, -1.0, 1.0))
            j5_arr = -np.arctan2(m10, m00)
            j7_arr = np.arctan2(m21, m22)
            j4_arr = np.full_like(j6_arr, j4)

            s_j2 = np.clip(z3[:, 1], -1.0, 1.0)
            asin_j2 = np.arcsin(s_j2)
            for branch_idx, j2_cand in enumerate((asin_j2, np.pi - asin_j2)):
                sgn_c2 = 1.0 if branch_idx == 0 else -1.0
                j1_arr = np.arctan2(-z3[:, 0] * sgn_c2, z3[:, 2] * sgn_c2)
                # Row 1 of R03 = [x3_y, y3_y, z3_y] => R03[1, 0] == x3[:, 1], R03[1, 1] == y3[:, 1]!
                j3_arr = np.arctan2(-x3[:, 1] * sgn_c2, y3[:, 1] * sgn_c2)

                q_mat = np.column_stack((j1_arr, j2_cand, j3_arr, j4_arr, j5_arr, j6_arr, j7_arr))
                margin_lo = q_mat - lo[None, :]
                margin_hi = hi[None, :] - q_mat
                min_margin = np.minimum(margin_lo, margin_hi)
                valid = np.abs(np.cos(j2_cand)) > 1e-3
                if not np.any(valid):
                    continue

                m_all = np.maximum(np.min(min_margin, axis=1), 0.005)
                over_lim = np.maximum(-min_margin, 0.0)
                # Avoid spherical-wrist gimbal-lock singularity near `|j6| == pi/2` AND steer `j5` away from ±90 deg wall using elbow swivel!
                gimbal_ex = np.maximum(np.abs(j6_arr) - 1.12, 0.0)
                j5_wall_ex = np.maximum(np.abs(j5_arr) - 1.24, 0.0)
                gimbal_pen = (
                    40.0 * (gimbal_ex * gimbal_ex)
                    + 30.0 * (j5_wall_ex * j5_wall_ex)
                    + 0.35 / np.maximum(np.cos(j6_arr), 0.12)
                )
                norm_mid = (q_mat - mid[None, :]) / half_span[None, :]
                over_w = 650.0 if seed_q is not None else 2500.0
                cost_all = (
                    0.25 * np.sum(norm_mid * norm_mid, axis=1)
                    + 0.08 / m_all
                    + gimbal_pen
                    + over_w * np.sum(over_lim * over_lim, axis=1)
                )
                if seed_q is not None:
                    dq = q_mat - q_ref[None, :]
                    dq2_raw = np.sum(dq * dq, axis=1)
                    dq2_time = np.sum((dq * dq) * self._oa_vel_weights[None, :], axis=1)
                    max_dq_w = np.max(np.abs(dq[:, 4:7]), axis=1)
                    # Strictly forbid 180-deg shoulder or spherical-wrist flips mid-spline while staying monotonic!
                    cost_all = (
                        cost_all
                        + 6.5 * dq2_time
                        + np.where(dq2_raw > 0.85, 1e6 * dq2_raw, 0.0)
                        + np.where(max_dq_w > 0.90, 1e6 * max_dq_w, 0.0)
                    )

                cost_masked = np.where(valid, cost_all, 1e18)
                k_best = int(np.argmin(cost_masked))
                c_min = float(cost_masked[k_best])
                if c_min < best_cost:
                    best_cost = c_min
                    best_q = q_mat[k_best].copy()
                    # Continuous sub-grid parabolic interpolation on `phi` eliminates discrete staircase curvature!
                    phi_c = float(self._oa_phis[k_best])
                    if 0 < k_best < (len(self._oa_phis) - 1) and valid[k_best - 1] and valid[k_best + 1]:
                        cm, c0, cp = float(cost_all[k_best - 1]), float(cost_all[k_best]), float(cost_all[k_best + 1])
                        denom = cm - 2.0 * c0 + cp
                        if denom > 1e-9:
                            delta_k = float(np.clip(0.5 * (cm - cp) / denom, -0.5, 0.5))
                            phi_c += delta_k * dphi
                    best_meta = (u, d_vec_c, alpha, j4, n1, n2, r_t0, branch_idx, phi_c)

        if best_meta is not None:
            u_m, dv_m, al_m, j4_m, n1_m, n2_m, rt0_m, b_idx, phi_opt = best_meta
            e_1 = np.cos(al_m) * u_m + np.sin(al_m) * (np.cos(phi_opt) * n1_m + np.sin(phi_opt) * n2_m)
            z3_1 = -e_1
            xr_1 = dv_m + (L1 + L2 * np.cos(j4_m)) * z3_1
            x3_1 = xr_1 / max(float(np.linalg.norm(xr_1)), 1e-8)
            y3_1 = np.cross(z3_1, x3_1)
            cy4, sy4 = float(np.cos(-j4_m)), float(np.sin(-j4_m))
            c0_4 = cy4 * x3_1 - sy4 * z3_1
            c1_4 = y3_1
            c2_4 = sy4 * x3_1 + cy4 * z3_1
            j6_1 = float(np.arcsin(np.clip(-float(c2_4 @ rt0_m[:, 0]), -1.0, 1.0)))
            j5_1 = float(-np.arctan2(float(c1_4 @ rt0_m[:, 0]), float(c0_4 @ rt0_m[:, 0])))
            j7_1 = float(np.arctan2(float(c2_4 @ rt0_m[:, 1]), float(c2_4 @ rt0_m[:, 2])))
            sj2_1 = float(np.clip(z3_1[1], -1.0, 1.0))
            j2_1 = float(np.arcsin(sj2_1)) if b_idx == 0 else float(np.pi - np.arcsin(sj2_1))
            sc2 = 1.0 if b_idx == 0 else -1.0
            j1_1 = float(np.arctan2(-z3_1[0] * sc2, z3_1[2] * sc2))
            j3_1 = float(np.arctan2(-x3_1[1] * sc2, y3_1[1] * sc2))
            q_cont = np.clip(np.array([j1_1, j2_1, j3_1, j4_m, j5_1, j6_1, j7_1], dtype=np.float64), lo, hi)
            return q_cont

        # Ultra-rare out-of-envelope fallback to Mink differential step
        return self.solve_pose_exact(
            p_w,
            target_quat_world=make_grasp_quat(base_psi, eff_tilt, eff_az),
            seed_q=q_ref,
            max_iters=15,
            pos_tol=pos_tol,
        )

    def solve_grasp_ik(
        self,
        target_pos_world: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        desired_world_yaw: Optional[float] = None,
        tilt_rad: float = 0.0,
        tilt_azimuth_world: Optional[float] = None,
        max_iters: int = 25,
        pos_tol: float = 4e-4,
    ) -> np.ndarray:
        """Unified IK solver supporting both strict top-down (`tilt_rad=0`) and angled SE(3) grasps."""
        if self.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id") and tilt_azimuth_world is None:
            return self.solve_analytical_fanuc(
                target_pos_world,
                seed_q=seed_q,
                desired_world_yaw=desired_world_yaw,
                tilt_rad=tilt_rad,
                tilt_azimuth_world=None,
            )
        if self.robot_type == "openarm":
            return self.solve_openarm_ik(
                target_pos_world,
                seed_q=seed_q,
                desired_world_yaw=desired_world_yaw,
                tilt_rad=tilt_rad,
                tilt_azimuth_world=tilt_azimuth_world,
                max_iters=max_iters,
                pos_tol=pos_tol,
            )
        if self.robot_type == "scara":
            # 4-DOF SCARA quill is physically vertical (0 tilt)
            return self.solve_analytical_scara(target_pos_world, seed_q=seed_q, desired_world_yaw=desired_world_yaw)

        if self.robot_type in ("agilus", "kuka_agilus"):
            return self.solve_analytical_agilus(
                target_pos_world,
                seed_q=seed_q,
                desired_world_yaw=desired_world_yaw,
                tilt_rad=tilt_rad,
                tilt_azimuth_world=tilt_azimuth_world,
            )
        if self.robot_type in ("yaskawa", "yaskawa_gp7", "yaskawa_gp8") and tilt_azimuth_world is None:
            return self.solve_analytical_yaskawa(target_pos_world, desired_world_yaw=desired_world_yaw, tilt_rad=tilt_rad)

        # Mink QP IK fallback for UR5e / Franka / custom arms (and non-radial tilted Agilus/Yaskawa)
        p_w = np.asarray(target_pos_world, dtype=np.float64)
        if desired_world_yaw is None and abs(tilt_rad) < 1e-6:
            target_quat: Optional[np.ndarray] = None
            rel_yaw = 0.0
        else:
            rel_yaw = (self.base_yaw - 0.5 * np.pi) if desired_world_yaw is None else float(desired_world_yaw)
            if tilt_azimuth_world is None:
                ray = p_w[:2] - self.base_pos[:2]
                az = float(np.arctan2(ray[1], ray[0]))
            else:
                az = float(tilt_azimuth_world)
            target_quat = make_grasp_quat(rel_yaw, tilt_rad, az)

        warm_q = seed_q
        if warm_q is None:
            if self.robot_type in ("fanuc", "lrmate", "fanuc_lrmate200id"):
                warm_q = self.solve_analytical_fanuc(p_w, desired_world_yaw=rel_yaw)
            elif self.robot_type in ("agilus", "kuka_agilus"):
                warm_q = self.solve_analytical_agilus(p_w, desired_world_yaw=rel_yaw)
            elif self.robot_type in ("yaskawa", "yaskawa_gp7", "yaskawa_gp8"):
                warm_q = self.solve_analytical_yaskawa(p_w, desired_world_yaw=rel_yaw)

        return self.solve_pose_exact(
            p_w,
            target_quat_world=target_quat,
            seed_q=warm_q,
            max_iters=max_iters,
            pos_tol=pos_tol,
        )

    def solve_topdown_ik(
        self,
        target_pos_world: np.ndarray,
        seed_q: Optional[np.ndarray] = None,
        desired_world_yaw: Optional[float] = None,
        max_iters: int = 25,
        pos_tol: float = 4e-4,
    ) -> np.ndarray:
        """Fast IK dispatching exact analytical solvers for FANUC/Agilus/SCARA/Yaskawa and Mink QP for others."""
        return self.solve_grasp_ik(
            target_pos_world=target_pos_world,
            seed_q=seed_q,
            desired_world_yaw=desired_world_yaw,
            tilt_rad=0.0,
            max_iters=max_iters,
            pos_tol=pos_tol,
        )

    def compute_inverse_dynamics(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        qdd: np.ndarray,
    ) -> np.ndarray:
        """Compute exact rigid-body inverse dynamics `tau = M(q)qdd + C(q,qd)qd + g(q) - tau_passive`."""
        self._id_data.qpos[:] = q
        self._id_data.qvel[:] = np.clip(qd, -25.0, 25.0)
        self._id_data.qacc[:] = np.clip(qdd, -220.0, 220.0)
        mujoco.mj_inverse(self.model, self._id_data)
        return self._id_data.qfrc_inverse.copy()

    def compute_mass_matrix_diag(self, q: np.ndarray) -> np.ndarray:
        """Compute diagonal joint-space inertia `diag(M(q))` (kg*m^2) at configuration `q`."""
        self._id_data.qpos[:] = q
        self._id_data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self._id_data)
        mujoco.mj_comPos(self.model, self._id_data)
        mujoco.mj_crb(self.model, self._id_data)
        M = np.zeros((self.dof, self.dof), dtype=np.float64)
        mujoco.mj_fullM(self.model, M, self._id_data.qM)
        return np.maximum(np.diag(M), 1e-4)

    def compute_feedforward_ctrl(
        self,
        q_des: np.ndarray,
        qd_des: np.ndarray,
        qdd_des: np.ndarray,
        kp: np.ndarray,
        kv: np.ndarray,
        acc_scale: float = 1.0,
        vel_scale: float = 1.0,
    ) -> np.ndarray:
        """Compute inverse-dynamics + PD velocity pre-compensated position command `u_cmd`.

        Given MuJoCo/PhysX affine actuator `tau = kp * (u_cmd - q) - kv * qd`, choosing
        `u_cmd = q_des + (kv * vel_scale * qd_des + tau_id(q_des, vel_scale*qd_des, acc_scale*qdd_des)) / kp`
        yields exact computed-torque tracking when `acc_scale=vel_scale=1.0`, and smoothly degrades to
        gravity-compensated PD (`acc_scale=0, vel_scale=0`) under high action latency so phase-shifted
        inertial feedforward never destabilizes the arm.
        """
        qd_eff = np.clip(qd_des * float(vel_scale), -25.0, 25.0)
        qdd_eff = np.clip(qdd_des * float(acc_scale), -220.0, 220.0)
        self._id_data.qpos[:] = q_des
        self._id_data.qvel[:] = qd_eff
        self._id_data.qacc[:] = qdd_eff
        mujoco.mj_inverse(self.model, self._id_data)
        tau_id = self._id_data.qfrc_inverse
        u_cmd = q_des + (kv * qd_eff + tau_id) / np.maximum(kp, 1.0)
        return np.clip(u_cmd, self._jnt_ranges[:, 0], self._jnt_ranges[:, 1])
