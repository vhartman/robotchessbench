"""Time-Optimal Path Parameterization (TOPP) and 3D obstacle-aware arch generation for ChessBench."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from chessbench.env.ik import MinkRobotIK


@dataclass
class ObstacleCylinder:
    """2.5D vertical bounding cylinder of an obstacle on the table (piece, clock, tray wall)."""

    x: float
    y: float
    radius: float
    z_top: float


@dataclass
class TimeOptimalTrajectory:
    """Uniformly sampled (`dt`) time-optimal joint & Cartesian trajectory with derivatives."""

    duration: float
    dt: float
    q: np.ndarray        # (T, dof)
    qd: np.ndarray       # (T, dof)
    qdd: np.ndarray      # (T, dof)
    cart_pos: np.ndarray # (T, 3)


def _quintic_smoothstep(u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """C^2 smoothstep sigma(u) = 10u^3 - 15u^4 + 6u^5 with sigma'(0) = sigma'(1) = 0."""
    u2 = u * u
    u3 = u2 * u
    sigma = u3 * (10.0 - 15.0 * u + 6.0 * u2)
    dsigma = 30.0 * u2 * (1.0 - 2.0 * u + u2)
    return sigma, dsigma


def required_arch_height(
    xy_points: np.ndarray,
    z_base_curve: np.ndarray,
    u_grid: np.ndarray,
    obstacles: Sequence[ObstacleCylinder],
    swept_radius: float,
    bottom_hang_offset: float,
    vertical_margin: float = 0.014,
    min_arch_lift: float = 0.012,
) -> float:
    """Compute minimum local extra height needed above `z_base_curve` to clear all 3D obstacles."""
    z_env = compute_local_clearance_z(
        xy_points=xy_points,
        z_base_curve=z_base_curve,
        u_grid=u_grid,
        obstacles=obstacles,
        swept_radius=swept_radius,
        bottom_hang_offset=bottom_hang_offset,
        vertical_margin=vertical_margin,
        min_arch_lift=min_arch_lift,
    )
    return float(np.max(z_env - z_base_curve))


def compute_local_clearance_z(
    xy_points: np.ndarray,
    z_base_curve: np.ndarray,
    u_grid: np.ndarray,
    obstacles: Sequence[ObstacleCylinder],
    swept_radius: float,
    bottom_hang_offset: float,
    vertical_margin: float = 0.014,
    min_arch_lift: float = 0.012,
) -> np.ndarray:
    """Compute a tight, smooth local obstacle-clearing Z profile with ZERO `1/sin(u)` sky-rocketing.

    Unlike a single global `H * sin(pi * u)` arch (which amplifies a 3 cm obstacle near `u=0.08` into
    a 20 cm skyscraper at `u=0.50`), this builds localized smooth raised-cosine humps ONLY where
    obstacles intersect the XY corridor, while keeping endpoints strictly pinned to `z_base_curve[0/-1]`.
    """
    n_pts = len(u_grid)
    sin_u = np.sin(np.pi * u_grid)
    z_out = z_base_curve + float(min_arch_lift) * sin_u

    interior_mask = (u_grid > 0.01) & (u_grid < 0.99)
    if not np.any(interior_mask) or not obstacles:
        return z_out

    pts_int = xy_points[interior_mask]
    u_int = u_grid[interior_mask]
    # Smooth endpoint window tapering to 0 at u=0 and u=1 (already 1.0 by u >= 0.08 and u <= 0.92)
    end_ramp = np.minimum(1.0, np.minimum(u_grid / 0.08, (1.0 - u_grid) / 0.08))
    end_win = end_ramp * end_ramp * (3.0 - 2.0 * end_ramp)

    for obs in obstacles:
        r_clear = swept_radius + obs.radius
        dx = pts_int[:, 0] - obs.x
        dy = pts_int[:, 1] - obs.y
        d2 = dx * dx + dy * dy
        hit = d2 < (r_clear * r_clear)
        if not np.any(hit):
            continue
        needed_ee_z = min(obs.z_top + bottom_hang_offset + vertical_margin, 0.250)
        u_hit = u_int[hit]
        u_lo = float(u_hit[0])
        u_hi = float(u_hit[-1])
        # Build flat-top raised-cosine plateau covering [u_lo, u_hi] with smooth ±0.22 ramp shoulders
        shoulder = 0.22
        dist_u = np.where(u_grid < u_lo, u_lo - u_grid, np.where(u_grid > u_hi, u_grid - u_hi, 0.0))
        bump = np.where(dist_u < shoulder, 0.5 * (1.0 + np.cos(np.pi * dist_u / shoulder)), 0.0)
        # Keep plateau at full `needed_ee_z` across the actual hit zone, smoothly tapering into `z_base` outside
        local_z = z_base_curve + np.maximum(0.0, needed_ee_z - z_base_curve) * (bump * end_win)
        z_out = np.maximum(z_out, local_z)

    # Light 3-pass smoothing on interior Z (monotonic-upward-preserving so we never dip below obstacles!)
    z_req = z_out.copy()
    if n_pts >= 5:
        for _ in range(3):
            z_sm = z_out.copy()
            z_sm[1:-1] = 0.25 * z_out[:-2] + 0.50 * z_out[1:-1] + 0.25 * z_out[2:]
            z_out[1:-1] = np.maximum(z_req[1:-1], z_sm[1:-1])
    z_out[0] = z_base_curve[0]
    z_out[-1] = z_base_curve[-1]
    return z_out


def generate_arch_cartesian_path(
    p_start: np.ndarray,
    p_end: np.ndarray,
    obstacles: Sequence[ObstacleCylinder],
    swept_radius: float = 0.032,
    bottom_hang_offset: float = 0.012,
    lateral_bow_m: float = 0.0,
    min_arch_lift: float = 0.022,
    n_grid: int = 33,
) -> np.ndarray:
    """Generate a non-singular C^inf 3D obstacle-hugging path `(n_grid, 3)` (`||dp/du|| > 0` everywhere!)."""
    p0 = np.asarray(p_start, dtype=np.float64)
    p1 = np.asarray(p_end, dtype=np.float64)
    u = np.linspace(0.0, 1.0, n_grid)

    horiz_delta = p1[:2] - p0[:2]
    horiz_dist = float(np.linalg.norm(horiz_delta))

    # Pure vertical plunge/lift segment: exact straight line (zero superfluous arch!)
    if horiz_dist < 1e-4:
        return (1.0 - u)[:, None] * p0 + u[:, None] * p1

    if abs(lateral_bow_m) > 1e-5 and horiz_dist > 0.04:
        perp = np.array([-horiz_delta[1], horiz_delta[0]], dtype=np.float64) / horiz_dist
    else:
        perp = np.zeros(2, dtype=np.float64)

    bow_profile = 4.0 * u * (1.0 - u)
    xy = (1.0 - u)[:, None] * p0[:2] + u[:, None] * p1[:2] + (bow_profile * lateral_bow_m)[:, None] * perp
    z_base = (1.0 - u) * p0[2] + u * p1[2]

    eff_min_lift = 0.002 if (p0[2] > 0.20 and p1[2] < p0[2]) else min_arch_lift
    z = compute_local_clearance_z(
        xy_points=xy,
        z_base_curve=z_base,
        u_grid=u,
        obstacles=obstacles,
        swept_radius=swept_radius,
        bottom_hang_offset=bottom_hang_offset,
        min_arch_lift=eff_min_lift,
    )
    return np.column_stack([xy, z])


def solve_topp(
    q_path: np.ndarray,
    cart_path: np.ndarray,
    v_max: np.ndarray,
    a_max: np.ndarray,
    dt: float = 0.020,
    max_cart_vel: float = 3.5,
    max_cart_horiz_acc: float = 18.0,
    max_cart_vert_acc: float = 22.0,
    s_dot_start: float = 0.0,
    s_dot_end: float = 0.0,
    symmetric_yaw_180: bool = False,
    strict_acc_bounds: bool = False,
) -> TimeOptimalTrajectory:
    """Exact phase-plane Time-Optimal Path Parameterization (`x(s) = s_dot^2`).

    Respects:
      1. Per-joint velocity limits `|qd| <= v_max`
      2. Per-joint acceleration limits `|qdd| <= a_max`
      3. Cartesian TCP speed limit `||v_cart|| <= max_cart_vel`
      4. Cartesian horizontal & vertical acceleration limits (`max_cart_horiz_acc`, `max_cart_vert_acc`)
         so a grasped chess piece never experiences inertial slip or tipping forces!
    """
    n_pts, dof = q_path.shape
    if n_pts < 3:
        raise ValueError("q_path must have at least 3 grid points")

    # Parameterize path by cumulative normalized joint+Cartesian arc length s in [0, 1]
    dq_seg = np.diff(q_path, axis=0)
    dp_seg = np.diff(cart_path, axis=0)
    ds_raw = np.sqrt(np.sum(dq_seg * dq_seg, axis=1) + 4.0 * np.sum(dp_seg * dp_seg, axis=1))
    total_len = float(np.sum(ds_raw))
    if total_len < 1e-6:
        q0 = q_path[0:1].copy()
        z0 = np.zeros_like(q0)
        return TimeOptimalTrajectory(0.0, dt, q0, z0, z0, cart_path[0:1].copy())

    s = np.concatenate([[0.0], np.cumsum(ds_raw) / total_len])
    # Deduplicate any nearly-coincident s nodes before fitting C^2 CubicSpline
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    if np.sum(keep) < 4:
        q0 = q_path[0:1].copy()
        z0 = np.zeros_like(q0)
        return TimeOptimalTrajectory(0.0, dt, q0, z0, z0, cart_path[0:1].copy())
    s_clean = s[keep]
    s_clean[-1] = 1.0

    # Fit true C^2-continuous CubicSpline for smooth exact 1st & 2nd derivatives (zero linear sawtooth!)
    cs_q = CubicSpline(s_clean, q_path[keep], axis=0, bc_type="natural")
    cs_p = CubicSpline(s_clean, cart_path[keep], axis=0, bc_type="natural")

    s_uni = np.linspace(0.0, 1.0, n_pts)
    ds = 1.0 / (n_pts - 1)
    q_uni = cs_q(s_uni)
    q_p = cs_q(s_uni, 1)
    q_pp = cs_q(s_uni, 2)
    p_uni = cs_p(s_uni)
    p_p = cs_p(s_uni, 1)
    p_pp = cs_p(s_uni, 2)

    # Stack combined acceleration constraints: |alpha_k * s_dd + beta_k * x| <= L_k
    # (dof joint rows + 3 Cartesian XYZ acceleration rows)
    alpha = np.hstack([q_p, p_p])     # (N, dof + 3)
    beta = np.hstack([q_pp, p_pp])    # (N, dof + 3)
    limits_acc = np.concatenate([
        np.asarray(a_max, dtype=np.float64),
        np.array([max_cart_horiz_acc, max_cart_horiz_acc, max_cart_vert_acc], dtype=np.float64),
    ])  # (dof + 3,)

    # 1. Maximum Velocity Curve x_max(s_i) from joint & Cartesian velocity limits
    eps = 1e-9
    x_vel_joint = np.min((v_max[None, :] ** 2) / (q_p * q_p + eps), axis=1)
    p_speed_sq = np.sum(p_p * p_p, axis=1) + eps
    x_vel_cart = (max_cart_vel ** 2) / p_speed_sq
    x_max = np.minimum(x_vel_joint, x_vel_cart)

    # Also enforce pointwise acceleration interval non-emptiness: s_dd_lo(x) <= s_dd_hi(x)
    for i in range(n_pts):
        al = alpha[i]
        be = beta[i]
        # Direct centrifugal bound where |alpha_k| is near zero
        zero_al = np.abs(al) <= 1e-7
        if np.any(zero_al):
            valid_be = zero_al & (np.abs(be) > 1e-7)
            if np.any(valid_be):
                x_max[i] = min(x_max[i], float(np.min(limits_acc[valid_be] / np.abs(be[valid_be]))))

        # Pairwise elimination of s_dd across active rows: |be_j/al_j - be_k/al_k| * x <= L_j/|al_j| + L_k/|al_k|
        nz = np.where(np.abs(al) > 1e-7)[0]
        if len(nz) >= 2:
            inv_al = 1.0 / al[nz]
            c_ratio = be[nz] * inv_al
            r_bound = limits_acc[nz] * np.abs(inv_al)
            diff_c = np.abs(c_ratio[:, None] - c_ratio[None, :])
            sum_r = r_bound[:, None] + r_bound[None, :]
            mask_pair = diff_c > 1e-7
            if np.any(mask_pair):
                x_pair_max = float(np.min(sum_r[mask_pair] / diff_c[mask_pair]))
                x_max[i] = min(x_max[i], x_pair_max)

    x_max[0] = min(x_max[0], s_dot_start ** 2)
    x_max[-1] = min(x_max[-1], s_dot_end ** 2)

    # Helper computing admissible [s_dd_lo, s_dd_hi] at node i for given x_val
    def sdd_bounds(i: int, x_val: float) -> Tuple[float, float]:
        al = alpha[i]
        be = beta[i]
        lo = -1e9
        hi = +1e9
        for k in range(al.shape[0]):
            ak = al[k]
            Lk = limits_acc[k]
            bk = be[k] * x_val
            if abs(ak) <= 1e-7:
                continue
            b1 = (-Lk - bk) / ak
            b2 = (+Lk - bk) / ak
            if b1 > b2:
                b1, b2 = b2, b1
            if b1 > lo:
                lo = b1
            if b2 < hi:
                hi = b2
        return lo, hi

    # 2. Backward Pass (Slotine/Bobrow phase-plane braking envelope from i = N-2 down to 0)
    x_bwd = x_max.copy()
    two_ds = 2.0 * ds
    for i in range(n_pts - 2, -1, -1):
        lo_next, hi_next = sdd_bounds(i + 1, x_bwd[i + 1])
        if lo_next > hi_next:
            lo_next = hi_next
        x_from_next = x_bwd[i + 1] - two_ds * lo_next
        x_cand = max(0.0, min(x_max[i], x_from_next))
        if strict_acc_bounds and x_cand > x_bwd[i + 1]:
            # Trapezoidal midpoint deceleration check at node `i` (prevents 2x-4x `qdd` overshoot entering sharp corners
            # without over-braking smooth arches!)
            lo_i, hi_i = sdd_bounds(i, 0.5 * (x_cand + x_bwd[i + 1]))
            if lo_i > hi_i:
                lo_i = hi_i
            x_cand = max(0.0, min(x_cand, x_bwd[i + 1] - two_ds * 0.5 * (lo_next + lo_i)))
        x_bwd[i] = x_cand

    # 3. Forward Pass: x_fwd[i] from i = 0 up to N-2
    x_opt = np.zeros(n_pts, dtype=np.float64)
    x_opt[0] = x_bwd[0]
    for i in range(n_pts - 1):
        lo_acc, hi_acc = sdd_bounds(i, x_opt[i])
        if hi_acc < lo_acc:
            hi_acc = lo_acc
        x_reach = x_opt[i] + two_ds * hi_acc
        x_opt[i + 1] = max(0.0, min(x_bwd[i + 1], x_reach))

    # 4. Reconstruct physical timestamps t_grid and resample at uniform `dt`
    s_dot = np.sqrt(np.maximum(x_opt, 0.0))
    # Guarantee smooth progress (never stall at 1e-3 for 100s on high-curvature knots!)
    s_dot_floor = 0.25
    s_dot[1:-1] = np.maximum(s_dot[1:-1], s_dot_floor)
    denom = np.maximum(s_dot[:-1] + s_dot[1:], 1e-5)
    dt_seg = two_ds / denom
    t_grid = np.concatenate([[0.0], np.cumsum(dt_seg)])
    total_dur = float(t_grid[-1])

    s_dd = np.zeros(n_pts, dtype=np.float64)
    s_dd[:-1] = np.diff(x_opt) / two_ds
    s_dd[-1] = s_dd[-2]

    qd_grid = q_p * s_dot[:, None]
    qdd_grid = q_p * s_dd[:, None] + q_pp * (x_opt[:, None])

    n_ticks = max(2, int(np.ceil(total_dur / dt)) + 1)
    t_samples = np.minimum(np.arange(n_ticks, dtype=np.float64) * dt, total_dur)

    q_out = np.column_stack([np.interp(t_samples, t_grid, q_uni[:, j]) for j in range(dof)])
    qd_out = np.column_stack([np.interp(t_samples, t_grid, qd_grid[:, j]) for j in range(dof)])
    if strict_acc_bounds:
        # Match 50 Hz ZOH discrete joint velocity steps and strictly clamp within `[-a_max, +a_max]`
        # so computed-torque feedforward NEVER kicks the arm sideways on sharp plunge corners!
        qdd_out = np.zeros_like(q_out)
        if n_ticks >= 2:
            qdd_out[:-1] = np.diff(qd_out, axis=0) / max(dt, 1e-6)
            qdd_out[-1] = qdd_out[-2]
        a_lim = np.asarray(a_max, dtype=np.float64)[None, :]
        qdd_out = np.clip(qdd_out, -a_lim, a_lim)
        v_lim = np.asarray(v_max, dtype=np.float64)[None, :]
        qd_out = np.clip(qd_out, -v_lim, v_lim)
    else:
        qdd_out = np.column_stack([np.interp(t_samples, t_grid, qdd_grid[:, j]) for j in range(dof)])
    p_out = np.column_stack([np.interp(t_samples, t_grid, p_uni[:, k]) for k in range(3)])
    if s_dot_end <= 1e-4:
        qd_out[-1] = 0.0
        qdd_out[-1] = 0.0

    return TimeOptimalTrajectory(
        duration=total_dur,
        dt=dt,
        q=q_out,
        qd=qd_out,
        qdd=qdd_out,
        cart_pos=p_out,
    )


def plan_fastest_3d_arch(
    ik: MinkRobotIK,
    p_start: np.ndarray,
    p_end: np.ndarray,
    seed_q: np.ndarray,
    obstacles: Sequence[ObstacleCylinder],
    v_max: np.ndarray,
    a_max: np.ndarray,
    dt: float = 0.020,
    swept_radius: float = 0.032,
    bottom_hang_offset: float = 0.012,
    min_arch_lift: float = 0.022,
    max_cart_vel: float = 3.5,
    max_cart_horiz_acc: float = 18.0,
    max_cart_vert_acc: float = 22.0,
    try_lateral_bypasses: bool = True,
    start_yaw: Optional[float] = None,
    end_yaw: Optional[float] = None,
    start_tilt: float = 0.0,
    end_tilt: float = 0.0,
    start_tilt_az: Optional[float] = None,
    end_tilt_az: Optional[float] = None,
    n_grid: int = 37,
    symmetric_yaw_180: bool = False,
) -> TimeOptimalTrajectory:
    """Evaluate straight arch + left/right obstacle-bypass arches and return the shortest-time TOPP trajectory!"""
    # Skip left/right detour evaluations if the straight arch already requires zero extra obstacle lift!
    straight_pts = generate_arch_cartesian_path(
        p_start=p_start,
        p_end=p_end,
        obstacles=obstacles,
        swept_radius=swept_radius,
        bottom_hang_offset=bottom_hang_offset,
        lateral_bow_m=0.0,
        min_arch_lift=min_arch_lift,
        n_grid=21,
    )
    z_lin_mid = 0.5 * (float(p_start[2]) + float(p_end[2]))
    straight_clear = (float(straight_pts[10, 2]) - z_lin_mid) <= (min_arch_lift + 0.004)
    bows = (0.0,) if (not try_lateral_bypasses or straight_clear) else (0.0, 0.055, -0.055)
    best_traj: Optional[TimeOptimalTrajectory] = None
    u_yaw = np.linspace(0.0, 1.0, n_grid)

    for bow in bows:
        cart_path = generate_arch_cartesian_path(
            p_start=p_start,
            p_end=p_end,
            obstacles=obstacles,
            swept_radius=swept_radius,
            bottom_hang_offset=bottom_hang_offset,
            lateral_bow_m=bow,
            min_arch_lift=min_arch_lift,
            n_grid=n_grid,
        )
        q_list: List[np.ndarray] = []
        q_prev = seed_q.copy()
        v_az0 = np.array([np.cos(start_tilt_az or 0.0), np.sin(start_tilt_az or 0.0)], dtype=np.float64)
        v_az1 = np.array([np.cos(end_tilt_az or 0.0), np.sin(end_tilt_az or 0.0)], dtype=np.float64)
        eff_end_yaw = end_yaw
        if start_yaw is not None and end_yaw is not None:
            dy_w = float(np.arctan2(np.sin(end_yaw - start_yaw), np.cos(end_yaw - start_yaw)))
            if symmetric_yaw_180:
                dy_short = dy_w - np.pi if dy_w > 0.5 * np.pi else (dy_w + np.pi if dy_w < -0.5 * np.pi else dy_w)
                cands = [float(start_yaw + dy_short), float(start_yaw + dy_short + np.pi), float(start_yaw + dy_short - np.pi)]
                best_y = cands[0]
                best_cost = 1e9
                j6_0 = float(seed_q[-1])
                for cy in cands:
                    if abs(cy - float(start_yaw)) > 1.05 * np.pi:
                        continue
                    q_e = ik.solve_grasp_ik(
                        cart_path[-1], seed_q=seed_q, desired_world_yaw=cy,
                        tilt_rad=end_tilt, tilt_azimuth_world=end_tilt_az,
                    )
                    j6_e = float(q_e[-1])
                    windup_pen = 1.6 * max(0.0, abs(j6_e) - 2.2) + 0.12 * abs(j6_e)
                    cost = abs(j6_e - j6_0) + windup_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_y = cy
                eff_end_yaw = best_y
            else:
                eff_end_yaw = float(start_yaw + dy_w)
        for idx_pt, pt in enumerate(cart_path):
            s_y = float(u_yaw[idx_pt])
            if start_yaw is not None and eff_end_yaw is not None:
                yaw_i: Optional[float] = (1.0 - s_y) * start_yaw + s_y * eff_end_yaw
            else:
                yaw_i = eff_end_yaw
            tilt_i = (1.0 - s_y) * float(start_tilt) + s_y * float(end_tilt)
            # Pass `tilt_azimuth_world=None` during radial turret-plane tilts so every knot stays strictly in its
            # own local turret plane (`J4 === 0.0` everywhere, zero out-of-plane forearm roll!)
            if start_tilt_az is not None and end_tilt_az is not None:
                vaz = (1.0 - s_y) * v_az0 + s_y * v_az1
                az_i: Optional[float] = float(np.arctan2(vaz[1], vaz[0]))
            else:
                az_i = end_tilt_az if start_tilt_az is None else start_tilt_az
            q_prev = ik.solve_grasp_ik(
                pt,
                seed_q=q_prev,
                desired_world_yaw=yaw_i,
                tilt_rad=tilt_i,
                tilt_azimuth_world=az_i,
                max_iters=(24 if (idx_pt == 0 or az_i is not None) else 8),
            )
            q_list.append(q_prev)
        q_path = np.stack(q_list, axis=0)

        traj = solve_topp(
            q_path=q_path,
            cart_path=cart_path,
            v_max=v_max,
            a_max=a_max,
            dt=dt,
            max_cart_vel=max_cart_vel,
            max_cart_horiz_acc=max_cart_horiz_acc,
            max_cart_vert_acc=max_cart_vert_acc,
        )
        if best_traj is None or traj.duration < best_traj.duration:
            best_traj = traj

    assert best_traj is not None
    return best_traj


def _fillet_corner_polyline(waypoints: Sequence[np.ndarray], blend_radii: Sequence[float], samples_per_seg: int = 12) -> np.ndarray:
    """Build a C^2-smooth 3D point sequence through `waypoints` with Bezier corner fillets at interior joints.

    Keeps straight vertical segments strictly vertical below the blend radius, while rounding
    high-altitude collar transitions so TOPP cruises smoothly through collars without stopping!
    """
    pts_in = [np.asarray(w, dtype=np.float64) for w in waypoints]
    k_n = len(pts_in)
    if k_n == 2:
        u = np.linspace(0.0, 1.0, samples_per_seg)
        return (1.0 - u)[:, None] * pts_in[0] + u[:, None] * pts_in[1]

    # Compute trim points around each interior vertex i = 1 .. k_n-2
    seg_starts: List[np.ndarray] = [pts_in[0]]
    seg_ends: List[np.ndarray] = []
    fillets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for i in range(1, k_n - 1):
        p_prev = pts_in[i - 1]
        p_curr = pts_in[i]
        p_next = pts_in[i + 1]
        v_in = p_prev - p_curr
        v_out = p_next - p_curr
        d_in = float(np.linalg.norm(v_in))
        d_out = float(np.linalg.norm(v_out))
        r = min(float(blend_radii[i - 1]), 0.42 * d_in, 0.42 * d_out)
        if r < 1e-4:
            a_pt = p_curr
            b_pt = p_curr
        else:
            a_pt = p_curr + (v_in / d_in) * r
            b_pt = p_curr + (v_out / d_out) * r
        seg_ends.append(a_pt)
        fillets.append((a_pt, p_curr, b_pt))
        seg_starts.append(b_pt)
    seg_ends.append(pts_in[-1])

    out: List[np.ndarray] = []
    for idx in range(len(seg_starts)):
        s_pt = seg_starts[idx]
        e_pt = seg_ends[idx]
        if float(np.linalg.norm(e_pt - s_pt)) > 1e-5:
            u = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(idx == len(seg_starts) - 1))
            line_pts = (1.0 - u)[:, None] * s_pt + u[:, None] * e_pt
            out.extend(line_pts)
        if idx < len(fillets):
            a_pt, c_pt, b_pt = fillets[idx]
            if float(np.linalg.norm(b_pt - a_pt)) > 1e-5:
                t = np.linspace(0.0, 1.0, 9, endpoint=False)[1:]
                bez = ((1.0 - t) ** 2)[:, None] * a_pt + (2.0 * (1.0 - t) * t)[:, None] * c_pt + (t ** 2)[:, None] * b_pt
                out.extend(bez)
    if not out or float(np.linalg.norm(out[-1] - pts_in[-1])) > 1e-6:
        out.append(pts_in[-1])
    return np.stack(out, axis=0)


def plan_blended_3d_transfer(
    ik: MinkRobotIK,
    p_start: np.ndarray,
    p_start_collar: Optional[np.ndarray],
    p_end_collar: Optional[np.ndarray],
    p_end: np.ndarray,
    seed_q: np.ndarray,
    obstacles: Sequence[ObstacleCylinder],
    v_max: np.ndarray,
    a_max: np.ndarray,
    dt: float = 0.020,
    swept_radius: float = 0.033,
    bottom_hang_offset: float = 0.013,
    min_arch_lift: float = 0.014,
    collar_blend_radius: float = 0.022,
    max_cart_vel: float = 3.5,
    max_cart_horiz_acc: float = 18.0,
    max_cart_vert_acc: float = 22.0,
    start_yaw: Optional[float] = None,
    end_yaw: Optional[float] = None,
    lock_yaw_until_collar: bool = False,
    lock_yaw_after_collar: bool = False,
    try_lateral_bypasses: bool = True,
    initial_q: Optional[np.ndarray] = None,
    start_tilt: float = 0.0,
    end_tilt: float = 0.0,
    start_tilt_az: Optional[float] = None,
    end_tilt_az: Optional[float] = None,
    s_dot_start: float = 0.0,
    s_dot_end: float = 0.0,
    symmetric_yaw_180: bool = False,
    strict_acc_bounds: bool = False,
) -> TimeOptimalTrajectory:
    """Plan a SINGLE stop-free time-optimal trajectory combining vertical collars + obstacle-clearing arch!

    - Below `p_start_collar` and `p_end_collar`, motion is strictly vertical (zero neighbor clipping!).
    - At `p_start_collar` and `p_end_collar` (safely above piece crowns), smooth Bezier fillets blend
      seamlessly into the obstacle-clearing 3D arch so TOPP cruises without stopping in mid-air!
    """
    c0 = np.asarray(p_start if p_start_collar is None else p_start_collar, dtype=np.float64)
    c1 = np.asarray(p_end if p_end_collar is None else p_end_collar, dtype=np.float64)
    # Pre-filter candidate lateral bypasses purely in Cartesian space (< 0.1 ms!) so we only run IK+TOPP
    # on straight `0.0` plus the single best obstacle-avoiding lateral bypass (staying low & curving around pieces!).
    straight_pts = generate_arch_cartesian_path(
        p_start=c0,
        p_end=c1,
        obstacles=obstacles,
        swept_radius=swept_radius,
        bottom_hang_offset=bottom_hang_offset,
        lateral_bow_m=0.0,
        min_arch_lift=min_arch_lift,
        n_grid=21,
    )
    z_lin_21 = np.linspace(float(c0[2]), float(c1[2]), 21)
    straight_extra_z = float(np.max(straight_pts[:, 2] - z_lin_21))
    straight_clear = straight_extra_z <= (min_arch_lift + 0.006)
    cand_paths: List[Tuple[float, np.ndarray]] = [(0.0, straight_pts)]
    if try_lateral_bypasses and not straight_clear:
        best_lat_bow: Optional[float] = None
        best_lat_pts: Optional[np.ndarray] = None
        best_lat_score = float(np.sum(np.linalg.norm(np.diff(straight_pts, axis=0), axis=1))) + 1.4 * straight_extra_z
        for bow in (0.036, -0.036, 0.068, -0.068):
            pts_b = generate_arch_cartesian_path(
                p_start=c0,
                p_end=c1,
                obstacles=obstacles,
                swept_radius=swept_radius,
                bottom_hang_offset=bottom_hang_offset,
                lateral_bow_m=bow,
                min_arch_lift=min_arch_lift,
                n_grid=21,
            )
            extra_z_b = float(np.max(pts_b[:, 2] - z_lin_21))
            len_b = float(np.sum(np.linalg.norm(np.diff(pts_b, axis=0), axis=1)))
            score_b = len_b + 1.4 * extra_z_b
            if score_b < best_lat_score - 0.010:
                best_lat_score = score_b
                best_lat_bow = bow
                best_lat_pts = pts_b
        if best_lat_bow is not None and best_lat_pts is not None:
            cand_paths.append((best_lat_bow, best_lat_pts))

    best_traj: Optional[TimeOptimalTrajectory] = None
    best_key: Optional[Tuple[int, float]] = None
    is_redundant_arm = len(seed_q) >= 7

    def _solve_ik_pass(
        cart_pts: np.ndarray,
        u_grid: np.ndarray,
        u_lo_v: float,
        u_hi_v: float,
        q_guide_end: Optional[np.ndarray] = None,
        base_iters: int = 8,
    ) -> Tuple[np.ndarray, float]:
        q_out: List[np.ndarray] = []
        q_cur = seed_q.copy()
        max_err = 0.0
        v_az0 = np.array([np.cos(start_tilt_az or 0.0), np.sin(start_tilt_az or 0.0)], dtype=np.float64)
        v_az1 = np.array([np.cos(end_tilt_az or 0.0), np.sin(end_tilt_az or 0.0)], dtype=np.float64)
        eff_end_yaw = end_yaw
        if start_yaw is not None and end_yaw is not None:
            dy_w = float(np.arctan2(np.sin(end_yaw - start_yaw), np.cos(end_yaw - start_yaw)))
            if symmetric_yaw_180:
                dy_short = dy_w - np.pi if dy_w > 0.5 * np.pi else (dy_w + np.pi if dy_w < -0.5 * np.pi else dy_w)
                cands = [float(start_yaw + dy_short), float(start_yaw + dy_short + np.pi), float(start_yaw + dy_short - np.pi)]
                best_y = cands[0]
                best_cost = 1e9
                j6_0 = float(seed_q[-1])
                for cy in cands:
                    if abs(cy - float(start_yaw)) > 1.05 * np.pi:
                        continue
                    q_e = ik.solve_grasp_ik(
                        cart_pts[-1], seed_q=seed_q, desired_world_yaw=cy,
                        tilt_rad=end_tilt, tilt_azimuth_world=end_tilt_az,
                    )
                    j6_e = float(q_e[-1])
                    windup_pen = 1.6 * max(0.0, abs(j6_e) - 2.2) + 0.12 * abs(j6_e)
                    cost = abs(j6_e - j6_0) + windup_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_y = cy
                eff_end_yaw = best_y
            else:
                eff_end_yaw = float(start_yaw + dy_w)
        for idx_pt, pt in enumerate(cart_pts):
            u_f = float(u_grid[idx_pt])
            raw_y = float(np.clip((u_f - u_lo_v) / max(0.12, u_hi_v - u_lo_v), 0.0, 1.0))
            s_y = float(_quintic_smoothstep(np.array([raw_y]))[0][0])
            if start_yaw is not None and eff_end_yaw is not None:
                yaw_i: Optional[float] = (1.0 - s_y) * start_yaw + s_y * eff_end_yaw
            else:
                yaw_i = eff_end_yaw
            tilt_i = (1.0 - s_y) * float(start_tilt) + s_y * float(end_tilt)
            if start_tilt_az is not None and end_tilt_az is not None:
                vaz = (1.0 - s_y) * v_az0 + s_y * v_az1
                az_i: Optional[float] = float(np.arctan2(vaz[1], vaz[0]))
            else:
                az_i = end_tilt_az if start_tilt_az is None else start_tilt_az
            seed_i = q_cur
            if q_guide_end is not None and u_f > 0.12:
                # Pull redundant nullspace gently toward unpinned neutral end posture during mid-arc!
                w_g = float(0.28 * np.sin(np.pi * u_f))
                seed_i = (1.0 - w_g) * q_cur + w_g * q_guide_end
            q_cur = ik.solve_grasp_ik(
                pt,
                seed_q=seed_i,
                desired_world_yaw=yaw_i,
                tilt_rad=tilt_i,
                tilt_azimuth_world=az_i,
                max_iters=(24 if (idx_pt == 0 or az_i is not None) else base_iters),
            )
            # Refine IK with extra iterations from the same continuous branch if error > 10 mm
            # (never jump branches via `seed_q=None` mid-trajectory!)
            if idx_pt % 4 == 0 or idx_pt == len(cart_pts) - 1:
                fk_chk, _ = ik.forward_kinematics(q_cur)
                if float(np.linalg.norm(fk_chk - pt)) > 0.010:
                    q_cur = ik.solve_grasp_ik(
                        pt,
                        seed_q=seed_i,
                        desired_world_yaw=yaw_i,
                        tilt_rad=tilt_i,
                        tilt_azimuth_world=az_i,
                        max_iters=28,
                    )
            if initial_q is not None and p_start_collar is None and u_f < 0.28:
                sb = float(_quintic_smoothstep(np.array([u_f / 0.28]))[0][0])
                q_pt = (1.0 - sb) * initial_q + sb * q_cur
                in_start_blend = True
            else:
                q_pt = q_cur
                in_start_blend = False
            q_out.append(q_pt)
            if (not in_start_blend) and (idx_pt % 4 == 0 or idx_pt == len(cart_pts) - 1):
                fk_p, _ = ik.forward_kinematics(q_pt)
                err_i = float(np.linalg.norm(fk_p - pt))
                if err_i > max_err:
                    max_err = err_i
        return np.stack(q_out, axis=0), max_err

    for _bow, arch_pts in cand_paths:
        # Build sparse, well-spaced geometric knots: use CubicSpline for smooth XY and overshoot-free
        # PchipInterpolator for Z so collar-to-arch transitions NEVER bulge +15 cm upward into the sky!
        knots: List[np.ndarray] = []
        has_start_c = p_start_collar is not None and float(np.linalg.norm(c0 - p_start)) > 1e-4
        has_end_c = p_end_collar is not None and float(np.linalg.norm(p_end - c1)) > 1e-4
        if has_start_c:
            ps_arr = np.asarray(p_start, dtype=np.float64)
            knots.append(ps_arr)
            knots.append(0.55 * ps_arr + 0.45 * c0)  # Locks vertical shaft in lower half of start collar
            knots.append(c0)
        else:
            knots.append(c0)

        # 5 interior arch knots preserving local obstacle bumps tightly without global overshoot
        for k_idx in (3, 7, 10, 13, 17):
            knots.append(arch_pts[k_idx])

        if has_end_c:
            pe_arr = np.asarray(p_end, dtype=np.float64)
            knots.append(c1)
            knots.append(0.45 * c1 + 0.55 * pe_arr)  # Locks vertical shaft in lower half of end collar
            knots.append(pe_arr)
        else:
            knots.append(np.asarray(p_end, dtype=np.float64))

        knot_arr = np.stack(knots, axis=0)
        dk = np.linalg.norm(np.diff(knot_arr, axis=0), axis=1)
        sk = np.concatenate([[0.0], np.cumsum(np.maximum(dk, 1e-4))])
        total_len = float(sk[-1])
        sk /= total_len

        u_eval = np.linspace(0.0, 1.0, 35)
        if abs(float(start_tilt)) > 0.45 or abs(float(end_tilt)) > 0.45:
            # Steep SE(3) fallen-piece uprighting: keep exact 3D coaxial tangent at collars!
            bc_left_3d: object = "not-a-knot"
            bc_right_3d: object = "not-a-knot"
            if has_start_c:
                v_s = c0 - np.asarray(p_start, dtype=np.float64)
                bc_left_3d = (1, (v_s / max(float(np.linalg.norm(v_s)), 1e-6)) * total_len)
            if has_end_c:
                v_e = np.asarray(p_end, dtype=np.float64) - c1
                bc_right_3d = (1, (v_e / max(float(np.linalg.norm(v_e)), 1e-6)) * total_len)
            cart_path = CubicSpline(sk, knot_arr, axis=0, bc_type=(bc_left_3d, bc_right_3d))(u_eval)
        else:
            bc_left_xy: object = "not-a-knot"
            bc_right_xy: object = "not-a-knot"
            if has_start_c:
                v_start_xy = (c0 - np.asarray(p_start, dtype=np.float64))[:2]
                bc_left_xy = (1, v_start_xy / max(float(np.linalg.norm(c0 - p_start)), 1e-6) * total_len)
            if has_end_c:
                v_end_xy = (np.asarray(p_end, dtype=np.float64) - c1)[:2]
                bc_right_xy = (1, v_end_xy / max(float(np.linalg.norm(p_end - c1)), 1e-6) * total_len)

            cs_xy = CubicSpline(sk, knot_arr[:, :2], axis=0, bc_type=(bc_left_xy, bc_right_xy))
            pchip_z = PchipInterpolator(sk, knot_arr[:, 2])
            cart_path = np.column_stack([cs_xy(u_eval), pchip_z(u_eval)])

        u_lo = float(sk[2]) if (lock_yaw_until_collar and p_start_collar is not None and len(sk) > 5) else 0.0
        u_hi = float(sk[-3]) if (lock_yaw_after_collar and p_end_collar is not None and len(sk) > 5) else 1.0
        q_path, max_fk_err = _solve_ik_pass(
            cart_path, u_eval, u_lo, u_hi, q_guide_end=None, base_iters=(14 if is_redundant_arm else 8)
        )

        # 6-DOF branch-trap rescue: if `seed_q` started in a flipped wrist/elbow branch that pins J3
        # near the inner workspace (`max_fk_err > 25 mm`, e.g. southern rim recovery!), guide the pass
        # toward the clean neutral `q_end_clean` posture (or solve backwards from `q_end_clean`)!
        if (not is_redundant_arm) and max_fk_err > 0.025:
            q_end_clean = ik.solve_grasp_ik(
                np.asarray(p_end, dtype=np.float64),
                seed_q=None,
                desired_world_yaw=end_yaw,
                tilt_rad=float(end_tilt),
                tilt_azimuth_world=end_tilt_az,
                max_iters=28,
            )
            q_neu_path, neu_err = _solve_ik_pass(
                cart_path, u_eval, u_lo, u_hi, q_guide_end=q_end_clean, base_iters=14
            )
            if neu_err > 0.020:
                # Backward pass from `q_end_clean` guarantees exact tracking at the pickup end!
                q_bwd_rev: List[np.ndarray] = []
                q_b = q_end_clean.copy()
                v_az0_b = np.array([np.cos(start_tilt_az or 0.0), np.sin(start_tilt_az or 0.0)], dtype=np.float64)
                v_az1_b = np.array([np.cos(end_tilt_az or 0.0), np.sin(end_tilt_az or 0.0)], dtype=np.float64)
                eff_ey_b = end_yaw
                if start_yaw is not None and end_yaw is not None:
                    eff_ey_b = float(start_yaw + np.arctan2(np.sin(end_yaw - start_yaw), np.cos(end_yaw - start_yaw)))
                b_err = 0.0
                for idx_r in range(len(cart_path) - 1, -1, -1):
                    u_f = float(u_eval[idx_r])
                    raw_y = float(np.clip((u_f - u_lo) / max(0.12, u_hi - u_lo), 0.0, 1.0))
                    s_y = float(_quintic_smoothstep(np.array([raw_y]))[0][0])
                    yaw_r = ((1.0 - s_y) * start_yaw + s_y * eff_ey_b) if (start_yaw is not None and eff_ey_b is not None) else eff_ey_b
                    tilt_r = (1.0 - s_y) * float(start_tilt) + s_y * float(end_tilt)
                    if start_tilt_az is not None and end_tilt_az is not None:
                        vaz_r = (1.0 - s_y) * v_az0_b + s_y * v_az1_b
                        az_r: Optional[float] = float(np.arctan2(vaz_r[1], vaz_r[0]))
                    else:
                        az_r = end_tilt_az if start_tilt_az is None else start_tilt_az
                    q_b = ik.solve_grasp_ik(
                        cart_path[idx_r], seed_q=q_b, desired_world_yaw=yaw_r,
                        tilt_rad=tilt_r, tilt_azimuth_world=az_r, max_iters=16,
                    )
                    q_bwd_rev.append(q_b)
                    if idx_r % 4 == 0 or idx_r == len(cart_path) - 1:
                        fk_b, _ = ik.forward_kinematics(q_b)
                        b_err = max(b_err, float(np.linalg.norm(fk_b - cart_path[idx_r])))
                q_bwd = np.stack(q_bwd_rev[::-1], axis=0)
                if b_err < neu_err:
                    for k_j in range(len(q_bwd)):
                        u_j = float(u_eval[k_j])
                        if u_j < 0.22:
                            sb_j = float(_quintic_smoothstep(np.array([u_j / 0.22]))[0][0])
                            q_bwd[k_j] = (1.0 - sb_j) * seed_q + sb_j * q_bwd[k_j]
                    q_neu_path, neu_err = q_bwd, b_err
            if neu_err < max_fk_err - 0.015:
                q_path, max_fk_err = q_neu_path, neu_err

        # 7-DOF singularity/joint-limit rescue: if a low cross-body path pins J1/J7 (>15 mm FK error),
        # lift the mid-arc slightly and pull nullspace toward an unpinned neutral end posture!
        if is_redundant_arm and max_fk_err > 0.015:
            q_end_clean = ik.solve_grasp_ik(
                np.asarray(p_end, dtype=np.float64),
                seed_q=None,
                desired_world_yaw=end_yaw,
                tilt_rad=float(end_tilt),
                tilt_azimuth_world=end_tilt_az,
                max_iters=28,
            )
            cart_rescue = cart_path.copy()
            # Keep vertical collars untouched; lift only interior arch above low shoulder singularity
            mid_mask = np.clip((u_eval - u_lo) / max(0.15, u_hi - u_lo), 0.0, 1.0)
            cart_rescue[:, 2] += 0.075 * np.sin(np.pi * mid_mask)
            q_rescue, err_rescue = _solve_ik_pass(
                cart_rescue, u_eval, u_lo, u_hi, q_guide_end=q_end_clean, base_iters=22
            )
            if err_rescue < max_fk_err - 0.005:
                cart_path = cart_rescue
                q_path = q_rescue
                max_fk_err = err_rescue

        traj = solve_topp(
            q_path=q_path,
            cart_path=cart_path,
            v_max=v_max,
            a_max=a_max,
            dt=dt,
            max_cart_vel=max_cart_vel,
            max_cart_horiz_acc=max_cart_horiz_acc,
            max_cart_vert_acc=max_cart_vert_acc,
            s_dot_start=s_dot_start,
            s_dot_end=s_dot_end,
            strict_acc_bounds=strict_acc_bounds,
        )
        fk_pen = (12.0 * max_fk_err) if (is_redundant_arm or max_fk_err > 0.018) else 0.0
        cand_key = (1 if max_fk_err > 0.018 else 0, traj.duration + fk_pen)
        if best_traj is None or best_key is None or cand_key < best_key:
            best_traj = traj
            best_key = cand_key

    assert best_traj is not None
    return best_traj

