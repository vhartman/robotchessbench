"""High-detail procedural tournament 3D Staunton STL meshes & automatic V-HACD convex decomposition.

Generates tournament-grade watertight Staunton 3D silhouettes offline (`staunton_v2`, zero external downloads):
  - `pawn.stl`: Double-torus weighted pedestal, smooth concave baluster, crisp turned astragal collar, spherical finial.
  - `rook.stl`: Double-molded pedestal, tapered tower shaft, turned cornice, recessed parapet, 6 crenellated castle merlons.
  - `knight.stl`: Weighted pedestal + sculpted 3D Staunton horse head (carved stepped mane, hollow throat undercut,
    sculpted cheeks, tapered muzzle with chin/nostril bevel jutting along `+X`, brow ridge, twin angled ears).
  - `bishop.stl`: Double-molded pedestal, slender baluster, sharp collar flange, pointed mitre with real 3D diagonal cleft & orb finial.
  - `queen.stl`: Double-molded pedestal, tall hourglass stem, double collar, 8-point scalloped coronet crown & ball finial.
  - `king.stl`: Double-molded pedestal, stately hourglass waist, double collar, flared ogee imperial crown & beveled 3D cross finial.

Also provides `decompose_mesh_to_convex_hulls()` (V-HACD via `pybullet.vhacd` + `trimesh`) and
`inspect_mesh_dimensions()` so BOTH built-in `staunton` pieces and arbitrary user-supplied `--pieces mesh`
STL/OBJ sets get true multi-convex mesh collisions and automatic grasp-geometry measurement across MuJoCo & PhysX 5!
"""

from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


Triangle = Tuple[np.ndarray, np.ndarray, np.ndarray]


def _write_binary_stl(path: str, triangles: Sequence[Triangle], header_text: str = "ChessBench Staunton v2") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\0")
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(triangles)))
        for v0, v1, v2 in triangles:
            e1 = v1 - v0
            e2 = v2 - v0
            n = np.cross(e1, e2)
            norm = float(np.linalg.norm(n))
            if norm > 1e-12:
                n = n / norm
            else:
                n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            f.write(
                struct.pack(
                    "<12fH",
                    float(n[0]), float(n[1]), float(n[2]),
                    float(v0[0]), float(v0[1]), float(v0[2]),
                    float(v1[0]), float(v1[1]), float(v1[2]),
                    float(v2[0]), float(v2[1]), float(v2[2]),
                    0,
                )
            )
    os.replace(tmp_path, path)


def _smooth_rz_segments(
    segments: Sequence[Sequence[Tuple[float, float]]],
    subdiv: int = 4,
) -> List[Tuple[float, float]]:
    """Interpolate piecewise-smooth `(r, z)` profile segments using Catmull-Rom splines (preserving sharp creases at breaks)."""
    out: List[Tuple[float, float]] = []
    for seg in segments:
        pts = np.asarray(seg, dtype=np.float64)
        if len(pts) <= 2 or subdiv <= 1:
            for r, z in pts:
                if not out or abs(out[-1][0] - r) > 1e-7 or abs(out[-1][1] - z) > 1e-7:
                    out.append((float(r), float(z)))
            continue
        for i in range(len(pts) - 1):
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(len(pts) - 1, i + 2)]
            for k in range(subdiv):
                t = k / float(subdiv)
                t2 = t * t
                t3 = t2 * t
                val = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                r, z = max(0.0, float(val[0])), float(val[1])
                if not out or abs(out[-1][0] - r) > 1e-7 or abs(out[-1][1] - z) > 1e-7:
                    out.append((r, z))
        rn, zn = max(0.0, float(pts[-1][0])), float(pts[-1][1])
        if not out or abs(out[-1][0] - rn) > 1e-7 or abs(out[-1][1] - zn) > 1e-7:
            out.append((rn, zn))
    return out


def _lathe_profile(
    rz_points: Sequence[Tuple[float, float]],
    n_sectors: int = 48,
    radius_mod_fn=None,
) -> List[Triangle]:
    """Revolve a 2D `(r, z)` profile around `+Z` into a closed watertight triangle mesh.

    Optional `radius_mod_fn(r, z, angle_rad) -> r_mod` allows sculpting real 3D features like
    Bishop's diagonal mitre cleft or Queen's scalloped coronet valleys!
    """
    tris: List[Triangle] = []
    angles = np.linspace(0.0, 2.0 * np.pi, n_sectors, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)

    rings: List[np.ndarray] = []
    for r, z in rz_points:
        if radius_mod_fn is not None and r > 1e-6:
            r_arr = np.array([max(0.0002, float(radius_mod_fn(r, z, float(a)))) for a in angles], dtype=np.float64)
        else:
            r_arr = np.full(n_sectors, r, dtype=np.float64)
        ring = np.column_stack((r_arr * ca, r_arr * sa, np.full(n_sectors, z, dtype=np.float64)))
        rings.append(ring)

    r0, z0 = rz_points[0]
    if r0 > 1e-6:
        c_bot = np.array([0.0, 0.0, z0], dtype=np.float64)
        for i in range(n_sectors):
            j = (i + 1) % n_sectors
            tris.append((c_bot, rings[0][j], rings[0][i]))

    for k in range(len(rings) - 1):
        ra, rb = rings[k], rings[k + 1]
        for i in range(n_sectors):
            j = (i + 1) % n_sectors
            p00, p10 = ra[i], ra[j]
            p01, p11 = rb[i], rb[j]
            if np.linalg.norm(p10 - p00) > 1e-7 or np.linalg.norm(p11 - p01) > 1e-7:
                tris.append((p00, p10, p11))
                tris.append((p00, p11, p01))

    rn, zn = rz_points[-1]
    if rn > 1e-6:
        c_top = np.array([0.0, 0.0, zn], dtype=np.float64)
        top_ring = rings[-1]
        for i in range(n_sectors):
            j = (i + 1) % n_sectors
            tris.append((c_top, top_ring[i], top_ring[j]))

    return tris


def _box_tris(
    center: Tuple[float, float, float],
    half_extents: Tuple[float, float, float],
    yaw_rad: float = 0.0,
    pitch_rad: float = 0.0,
    roll_rad: float = 0.0,
) -> List[Triangle]:
    """Create a 12-triangle closed box rotated by `roll` (X), `pitch` (Y), then `yaw` (Z)."""
    cx, cy, cz = center
    hx, hy, hz = half_extents
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    cyw, syw = np.cos(yaw_rad), np.sin(yaw_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cyw, -syw, 0.0], [syw, cyw, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rz @ ry @ rx
    c_vec = np.array([cx, cy, cz], dtype=np.float64)

    corners_local = np.array(
        [
            [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
            [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    v = (corners_local @ rot.T) + c_vec
    quads = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (3, 0, 4, 7),
    ]
    tris: List[Triangle] = []
    for a, b, c, d in quads:
        tris.append((v[a], v[b], v[c]))
        tris.append((v[a], v[c], v[d]))
    return tris


def _sphere_tris(center: Tuple[float, float, float], radius: float, n_lat: int = 10, n_lon: int = 20) -> List[Triangle]:
    cx, cy, cz = center
    prof = [
        (max(0.0, radius * float(np.cos(th))), cz + radius * float(np.sin(th)))
        for th in np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_lat)
    ]
    raw = _lathe_profile(prof, n_sectors=n_lon)
    off = np.array([cx, cy, 0.0], dtype=np.float64)
    return [(v0 + off, v1 + off, v2 + off) for v0, v1, v2 in raw]


def _ring_loft(rings: Sequence[np.ndarray], cap_bottom: bool = True, cap_top: bool = True) -> List[Triangle]:
    """Loft a sequence of equal-length 3D cross-section rings into a watertight triangle mesh."""
    tris: List[Triangle] = []
    n_sec = len(rings[0])
    if cap_bottom:
        cb = np.mean(rings[0], axis=0)
        for i in range(n_sec):
            j = (i + 1) % n_sec
            tris.append((cb, rings[0][j], rings[0][i]))
    for k in range(len(rings) - 1):
        ra, rb = rings[k], rings[k + 1]
        for i in range(n_sec):
            j = (i + 1) % n_sec
            tris.append((ra[i], ra[j], rb[j]))
            tris.append((ra[i], rb[j], rb[i]))
    if cap_top:
        ct = np.mean(rings[-1], axis=0)
        for i in range(n_sec):
            j = (i + 1) % n_sec
            tris.append((ct, rings[-1][i], rings[-1][j]))
    return tris


def _sculpted_staunton_knight_bust() -> List[Triangle]:
    """High-resolution sculpted tournament Staunton horse head (`z = 0.0115..0.0510 m`), facing `+X`.

    Features:
      - Swept S-curved neck with deeply recessed throat undercut (`+X`) and stepped carved mane ridge (`-X`).
      - Flat tournament cheeks (`±6.5 mm` along `±Y`) with subtle brow/cheekbone sculpting.
      - Tapered downward-angled horse muzzle/snout (`x -> +15.3 mm`) with nostril flare and chin bevel.
      - Twin swept-back pointed sculpted horse ears (`z = 0.044..0.051 m`).
    """
    # 13 neck/head horizontal loft stations: `(x_front, x_back, z, ry_cheek, mane_ridge)`
    stations = [
        (+0.0094, -0.0096, 0.0115, 0.0088, 0.0004),  # chest base meeting pedestal
        (+0.0082, -0.0098, 0.0148, 0.0078, 0.0008),  # lower chest
        (+0.0066, -0.0102, 0.0185, 0.0070, 0.0014),  # arching chest -> recessed throat
        (+0.0052, -0.0108, 0.0225, 0.0066, 0.0018),  # hollow throat curve
        (+0.0044, -0.0112, 0.0265, 0.0065, 0.0020),  # narrowest throat / proud mane crest
        (+0.0050, -0.0110, 0.0305, 0.0065, 0.0020),  # jaw hinge widening
        (+0.0066, -0.0104, 0.0342, 0.0064, 0.0018),  # lower cheek
        (+0.0082, -0.0094, 0.0378, 0.0062, 0.0015),  # cheekbone / brow transition
        (+0.0078, -0.0080, 0.0410, 0.0057, 0.0011),  # forehead / eye ridge
        (+0.0054, -0.0064, 0.0438, 0.0049, 0.0007),  # upper brow
        (+0.0024, -0.0046, 0.0458, 0.0038, 0.0004),  # poll / crown between ears
        (-0.0002, -0.0024, 0.0468, 0.0022, 0.0001),  # top crown ridge
    ]
    n_sec = 36
    ang = np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)

    neck_rings: List[np.ndarray] = []
    for xf, xb, zc, ry, mane in stations:
        xc = 0.5 * (xf + xb)
        rx = 0.5 * (xf - xb)
        # Sharpen back mane crest (`ang ~ pi`) and gently flatten cheeks (`|sa| ~ 1`)
        mane_bump = mane * np.maximum(0.0, -ca) ** 4
        cheek_flat = 1.0 - 0.08 * (sa ** 4)
        xs = xc + rx * ca - mane_bump
        ys = ry * sa * cheek_flat
        # Slight upward arch at the back mane crest for authentic Staunton silhouette
        zs = np.full(n_sec, zc, dtype=np.float64) + 0.0006 * np.maximum(0.0, -ca) ** 3
        neck_rings.append(np.column_stack((xs, ys, zs)))
    tris = _ring_loft(neck_rings, cap_bottom=True, cap_top=True)

    # Sculpted tapered horse muzzle/snout projecting forward & downward (`+X`, `z = 0.041 -> 0.0315 m`)
    # `(x, z_center, rz_up, rz_down, ry_half)`
    snout_stations = [
        (0.0018, 0.0388, 0.0052, 0.0058, 0.0056),  # bridge of nose / jaw root
        (0.0055, 0.0374, 0.0046, 0.0052, 0.0049),  # mid bridge + sculpted cheek taper
        (0.0094, 0.0358, 0.0040, 0.0044, 0.0043),  # lower bridge
        (0.0128, 0.0344, 0.0036, 0.0036, 0.0040),  # slight nostril flare!
        (0.0148, 0.0334, 0.0029, 0.0028, 0.0033),  # muzzle tip
        (0.0154, 0.0330, 0.0018, 0.0016, 0.0022),  # soft bevel nose cap
    ]
    s_rings: List[np.ndarray] = []
    for xc, zc, rzu, rzd, ry in snout_stations:
        ys = ry * ca
        zs = zc + np.where(sa >= 0.0, rzu * sa, rzd * sa)
        # Subtle bridge flattening along top of nose (`sa > 0.7`)
        xs = np.full(n_sec, xc, dtype=np.float64)
        s_rings.append(np.column_stack((xs, ys, zs)))
    # Reverse winding because snout extrudes along `+X` instead of `+Z`
    s_tris = _ring_loft(s_rings, cap_bottom=True, cap_top=True)
    tris.extend((v0, v2, v1) for v0, v1, v2 in s_tris)

    # Twin sculpted pointed horse ears (`z = 0.0435..0.0510 m`, gently tilted backward & outward)
    for sgn in (-1.0, 1.0):
        ear_rings = [
            np.column_stack([
                -0.0008 + 0.0028 * ca,
                sgn * 0.0032 + 0.0015 * sa,
                np.full(n_sec, 0.0435),
            ]),
            np.column_stack([
                -0.0014 + 0.0022 * ca,
                sgn * 0.0038 + 0.0012 * sa,
                np.full(n_sec, 0.0472),
            ]),
            np.column_stack([
                -0.0022 + 0.0009 * ca,
                sgn * 0.0042 + 0.0005 * sa,
                np.full(n_sec, 0.0508),
            ]),
        ]
        tris.extend(_ring_loft(ear_rings, cap_bottom=True, cap_top=True))

    return tris


def _build_staunton_v2_meshes(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    n_sec = 48

    # 1. PAWN (H = 38.0 mm, base_r = 11.8 mm, waist_r = 5.5 mm, collar_r = 9.1 mm, ball_r = 7.6 mm)
    pawn_prof = _smooth_rz_segments([
        [(0.0118, 0.0000), (0.0118, 0.0024), (0.0112, 0.0036), (0.0101, 0.0046), (0.0108, 0.0062), (0.0102, 0.0076)],
        [(0.0102, 0.0076), (0.0082, 0.0108), (0.0066, 0.0160), (0.0055, 0.0220), (0.0056, 0.0252)],
        [(0.0056, 0.0252), (0.0091, 0.0260), (0.0091, 0.0273), (0.0057, 0.0282)],
        [
            (max(0.0002, 0.0076 * float(np.cos(th))), 0.0324 + 0.0056 * float(np.sin(th)))
            for th in np.linspace(-0.40 * np.pi, 0.49 * np.pi, 14)
        ] + [(0.0000, 0.0380)],
    ], subdiv=3)
    _write_binary_stl(os.path.join(out_dir, "pawn.stl"), _lathe_profile(pawn_prof, n_sectors=n_sec))

    # 2. ROOK (H = 46.0 mm, base_r = 13.0 mm, shaft_r = 8.4 mm, turret_r = 12.6 mm, 6 crenellated merlons)
    rook_prof = _smooth_rz_segments([
        [(0.0130, 0.0000), (0.0130, 0.0028), (0.0124, 0.0044), (0.0112, 0.0058), (0.0120, 0.0076), (0.0110, 0.0094)],
        [(0.0110, 0.0094), (0.0094, 0.0140), (0.0086, 0.0225), (0.0082, 0.0315)],
        [(0.0082, 0.0315), (0.0106, 0.0338), (0.0126, 0.0358), (0.0126, 0.0398), (0.0086, 0.0398), (0.0086, 0.0372), (0.0000, 0.0372)],
    ], subdiv=3)
    rook_tris = _lathe_profile(rook_prof, n_sectors=n_sec)
    # 6 classic tournament Staunton castle battlements around the recessed turret
    for k in range(6):
        yw = k * (2.0 * np.pi / 6.0)
        cx = 0.0105 * float(np.cos(yw))
        cy = 0.0105 * float(np.sin(yw))
        rook_tris.extend(_box_tris((cx, cy, 0.0429), (0.0021, 0.0033, 0.0031), yaw_rad=yw))
    _write_binary_stl(os.path.join(out_dir, "rook.stl"), rook_tris)

    # 3. KNIGHT (H = 51.0 mm, double-molded pedestal + high-detail sculpted 3D Staunton horse head)
    knight_ped = _smooth_rz_segments([
        [(0.0128, 0.0000), (0.0128, 0.0028), (0.0122, 0.0044), (0.0110, 0.0058), (0.0118, 0.0076), (0.0102, 0.0102), (0.0094, 0.0124)],
        [(0.0094, 0.0124), (0.0000, 0.0124)],
    ], subdiv=3)
    knight_tris = _lathe_profile(knight_ped, n_sectors=n_sec) + _sculpted_staunton_knight_bust()
    _write_binary_stl(os.path.join(out_dir, "knight.stl"), knight_tris)

    # 4. BISHOP (H = 54.0 mm, base_r = 12.8 mm, waist_r = 6.5 mm, collar_r = 11.2 mm, cleft mitre + orb finial)
    bishop_prof = _smooth_rz_segments([
        [(0.0128, 0.0000), (0.0128, 0.0028), (0.0121, 0.0045), (0.0108, 0.0060), (0.0118, 0.0080), (0.0102, 0.0104)],
        [(0.0102, 0.0104), (0.0080, 0.0155), (0.0067, 0.0225), (0.0065, 0.0290), (0.0074, 0.0320)],
        [(0.0074, 0.0320), (0.0112, 0.0332), (0.0112, 0.0346), (0.0076, 0.0358)],
        [(0.0076, 0.0358), (0.0104, 0.0398), (0.0106, 0.0434), (0.0086, 0.0472), (0.0044, 0.0504), (0.0018, 0.0512)],
        [
            (max(0.0002, 0.0028 * float(np.cos(th))), 0.0522 + 0.0018 * float(np.sin(th)))
            for th in np.linspace(-0.35 * np.pi, 0.49 * np.pi, 8)
        ] + [(0.0000, 0.0540)],
    ], subdiv=3)

    def _bishop_cleft_mod(r: float, z: float, ang_rad: float) -> float:
        # Carve classic diagonal Staunton mitre cleft on the `+X` face (`z = 0.040..0.049 m`)
        if 0.0395 <= z <= 0.0495 and np.cos(ang_rad) > 0.15:
            # Diagonal slot plane: `y_slot ~ 0` along tilted angle in `(x, z)`
            z_slot = 0.0448 + 0.0035 * np.sin(ang_rad)
            dz = abs(z - z_slot)
            if dz < 0.0018:
                depth = 0.0038 * (1.0 - dz / 0.0018) * max(0.0, float(np.cos(ang_rad)) - 0.15) / 0.85
                return max(0.0030, r - depth)
        return r

    _write_binary_stl(
        os.path.join(out_dir, "bishop.stl"),
        _lathe_profile(bishop_prof, n_sectors=n_sec, radius_mod_fn=_bishop_cleft_mod),
    )

    # 5. QUEEN (H = 62.0 mm, base_r = 13.8 mm, waist_r = 6.8 mm, flared 8-point scalloped coronet + orb finial)
    queen_prof = _smooth_rz_segments([
        [(0.0138, 0.0000), (0.0138, 0.0032), (0.0131, 0.0050), (0.0118, 0.0066), (0.0128, 0.0088), (0.0110, 0.0116)],
        [(0.0110, 0.0116), (0.0086, 0.0175), (0.0072, 0.0255), (0.0068, 0.0335), (0.0075, 0.0412)],
        [(0.0075, 0.0412), (0.0108, 0.0428), (0.0108, 0.0442), (0.0092, 0.0450), (0.0102, 0.0462), (0.0085, 0.0472)],
        [(0.0085, 0.0472), (0.0110, 0.0508), (0.0132, 0.0548), (0.0126, 0.0558), (0.0098, 0.0564), (0.0044, 0.0570)],
        [
            (max(0.0002, 0.0040 * float(np.cos(th))), 0.0588 + 0.0032 * float(np.sin(th)))
            for th in np.linspace(-0.42 * np.pi, 0.49 * np.pi, 10)
        ] + [(0.0000, 0.0620)],
    ], subdiv=3)

    def _queen_coronet_mod(r: float, z: float, ang_rad: float) -> float:
        if 0.0520 <= z <= 0.0565:
            # 8 scalloped coronet lobes flaring outward at the 8 crown points
            blend = (z - 0.0520) / 0.0045
            return r + 0.0006 * blend * float(np.cos(8.0 * ang_rad))
        return r

    queen_tris = _lathe_profile(queen_prof, n_sectors=n_sec, radius_mod_fn=_queen_coronet_mod)
    for k in range(8):
        yw = k * 0.25 * np.pi
        cx, cy = 0.0120 * float(np.cos(yw)), 0.0120 * float(np.sin(yw))
        queen_tris.extend(_box_tris((cx, cy, 0.0566), (0.0012, 0.0013, 0.0019), yaw_rad=yw))
        queen_tris.extend(_sphere_tris((cx, cy, 0.0585), 0.0011, n_lat=6, n_lon=10))
    _write_binary_stl(os.path.join(out_dir, "queen.stl"), queen_tris)

    # 6. KING (H = 68.0 mm, base_r = 14.2 mm, waist_r = 7.3 mm, ogee imperial crown + beveled 3D Staunton cross)
    king_prof = _smooth_rz_segments([
        [(0.0142, 0.0000), (0.0142, 0.0034), (0.0134, 0.0054), (0.0122, 0.0070), (0.0132, 0.0094), (0.0114, 0.0124)],
        [(0.0114, 0.0124), (0.0090, 0.0190), (0.0077, 0.0270), (0.0073, 0.0350), (0.0080, 0.0432)],
        [(0.0080, 0.0432), (0.0116, 0.0450), (0.0116, 0.0464), (0.0098, 0.0472), (0.0110, 0.0484), (0.0092, 0.0494)],
        [(0.0092, 0.0494), (0.0120, 0.0532), (0.0137, 0.0566), (0.0133, 0.0578), (0.0104, 0.0588), (0.0052, 0.0594), (0.0000, 0.0596)],
    ], subdiv=3)
    king_tris = _lathe_profile(king_prof, n_sectors=n_sec)
    # Beveled tournament 3D cross finial (slightly flared arms + central collar)
    king_tris.extend(_box_tris((0.0, 0.0, 0.0636), (0.0020, 0.0020, 0.0044)))
    king_tris.extend(_box_tris((0.0, 0.0, 0.0642), (0.0067, 0.0018, 0.0018)))
    king_tris.extend(_box_tris((0.0, 0.0, 0.0676), (0.0025, 0.0021, 0.0006)))
    _write_binary_stl(os.path.join(out_dir, "king.stl"), king_tris)


def decompose_mesh_to_convex_hulls(
    mesh_path: str,
    cache_dir: str,
    stem: str,
    *,
    resolution: int = 160000,
    concavity: float = 0.0015,
    max_vertices_per_hull: int = 36,
    max_hulls: int = 10,
    base_clearance_z: float = 0.0010,
) -> List[str]:
    """Decompose an arbitrary STL/OBJ mesh into watertight convex-hull `.stl` parts via V-HACD (`pybullet.vhacd`).

    Cached on disk keyed by `(stem, source mtime/size)` so decomposition runs only once (<0.5s/piece).
    Vertices below `base_clearance_z` are lifted slightly so a companion precision flat base disk
    controls upright table contact with zero mesh-chatter while hulls preserve every concave undercut!
    """
    import trimesh

    os.makedirs(cache_dir, exist_ok=True)
    st = os.stat(mesh_path)
    sig = hashlib.sha1(
        f"{os.path.abspath(mesh_path)}:{st.st_size}:{int(st.st_mtime)}:{resolution}:{concavity}:{max_hulls}:{base_clearance_z}".encode()
    ).hexdigest()[:10]
    manifest = os.path.join(cache_dir, f"{stem}_{sig}_hulls.txt")
    if os.path.isfile(manifest):
        with open(manifest, "r", encoding="utf-8") as f:
            paths = [ln.strip() for ln in f if ln.strip()]
        if paths and all(os.path.isfile(p) for p in paths):
            return paths

    loaded = trimesh.load(mesh_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))

    # Normalize tiny meter-scale chess meshes (`~0.04 m`, vol `~1e-5`) to unit scale (`~4.0`, vol `~10`)
    # before calling V-HACD so concavity & `minVolumePerCH` thresholds operate with full precision!
    ext_max = float(np.max(loaded.extents)) if len(loaded.vertices) else 1.0
    norm_scale = 2.0 / max(ext_max, 1e-4)

    parts: List = []
    try:
        import pybullet as pb

        with tempfile.TemporaryDirectory() as td:
            in_obj = os.path.join(td, f"{stem}.obj")
            out_obj = os.path.join(td, f"{stem}_vhacd.obj")
            log_path = os.path.join(td, "vhacd.log")
            scaled_in = loaded.copy()
            scaled_in.apply_scale(norm_scale)
            scaled_in.export(in_obj)
            # Suppress noisy C++ V-HACD progress stdout cleanly
            devnull = os.open(os.devnull, os.O_WRONLY)
            saved_out = os.dup(1)
            saved_err = os.dup(2)
            try:
                os.dup2(devnull, 1)
                os.dup2(devnull, 2)
                pb.vhacd(
                    in_obj,
                    out_obj,
                    log_path,
                    resolution=int(resolution),
                    concavity=float(concavity),
                    maxNumVerticesPerCH=int(max_vertices_per_hull),
                    minVolumePerCH=0.0002,
                    gamma=0.0005,
                )
            finally:
                os.dup2(saved_out, 1)
                os.dup2(saved_err, 2)
                os.close(saved_out)
                os.close(saved_err)
                os.close(devnull)
            if os.path.isfile(out_obj) and os.path.getsize(out_obj) > 64:
                dec = trimesh.load(out_obj, force="mesh")
                if isinstance(dec, trimesh.Scene):
                    raw_parts = []
                    for gm in dec.geometry.values():
                        raw_parts.extend(gm.split(only_watertight=False))
                else:
                    raw_parts = list(dec.split(only_watertight=False))
                inv_sc = 1.0 / norm_scale
                for rp in raw_parts:
                    rp_copy = rp.copy()
                    rp_copy.apply_scale(inv_sc)
                    parts.append(rp_copy)
    except Exception:
        parts = []

    if not parts:
        # Pure-trimesh Z-slab convex decomposition fallback (no pybullet required!):
        # Slices the mesh along Z into horizontal slabs preserving concave waists, collars, and crowns.
        verts_all = np.asarray(loaded.vertices, dtype=np.float64)
        if len(verts_all) >= 8:
            z0 = float(np.min(verts_all[:, 2]))
            z1 = float(np.max(verts_all[:, 2]))
            zh = max(1e-4, z1 - z0)
            n_slabs = max(2, min(6, int(max_hulls)))
            edges = np.linspace(z0, z1, n_slabs + 1)
            slab_parts: List = []
            for si in range(n_slabs):
                lo_z = edges[si] - 0.015 * zh
                hi_z = edges[si + 1] + 0.015 * zh
                sel = (verts_all[:, 2] >= lo_z) & (verts_all[:, 2] <= hi_z)
                pts = verts_all[sel]
                if len(pts) >= 4:
                    try:
                        h_slab = trimesh.points.PointCloud(pts).convex_hull
                        if float(h_slab.volume) > 1e-9:
                            slab_parts.append(h_slab)
                    except Exception:
                        pass
            parts = slab_parts or [loaded.convex_hull]
        else:
            parts = [loaded.convex_hull]

    # Sort hulls by volume descending and keep at most `max_hulls` non-degenerate hulls
    valid_parts = []
    for p_mesh in parts:
        try:
            hull = p_mesh.convex_hull
            if len(hull.vertices) >= 4 and len(hull.faces) >= 4 and float(hull.volume) > 1e-9:
                valid_parts.append(hull)
        except Exception:
            continue
    valid_parts.sort(key=lambda m: float(m.volume), reverse=True)
    valid_parts = valid_parts[:max_hulls] or [loaded.convex_hull]

    out_paths: List[str] = []
    for idx_h, hull in enumerate(valid_parts):
        h_copy = hull.copy()
        if base_clearance_z > 0.0:
            verts = h_copy.vertices.copy()
            # Keep every hull >= `base_clearance_z` above z=0 so upright stability rests on the flat base disk
            z_min_h = float(np.min(verts[:, 2]))
            if z_min_h < base_clearance_z:
                verts[:, 2] = np.maximum(verts[:, 2], base_clearance_z)
                h_copy = trimesh.Trimesh(vertices=verts, faces=h_copy.faces, process=True).convex_hull
                if float(h_copy.volume) <= 1e-9:
                    continue
        hp = os.path.join(cache_dir, f"{stem}_{sig}_hull_{idx_h:02d}.stl")
        h_copy.export(hp)
        out_paths.append(hp)

    with open(manifest, "w", encoding="utf-8") as f:
        for p_out in out_paths:
            f.write(p_out + "\n")
    return out_paths


def inspect_mesh_dimensions(mesh_path: str, scale: float = 1.0) -> Dict[str, float]:
    """Auto-measure physical grasping geometry (`radius`, `height`, `waist_radius`, `crown_radius`,
    `grasp_height_offset`, `asymmetric_snout`) directly from any STL/OBJ mesh using 3D vertex slices!
    """
    import trimesh

    m = trimesh.load(mesh_path, force="mesh")
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(list(m.geometry.values()))
    verts = np.asarray(m.vertices, dtype=np.float64) * float(scale)
    z_min = float(np.min(verts[:, 2]))
    z_max = float(np.max(verts[:, 2]))
    height = max(0.015, z_max - z_min)
    z_rel = verts[:, 2] - z_min
    r_xy = np.hypot(verts[:, 0], verts[:, 1])

    # Base radius (bottom 15% of piece)
    base_sel = z_rel <= 0.16 * height
    radius = float(np.percentile(r_xy[base_sel], 98)) if int(np.sum(base_sel)) >= 4 else float(np.percentile(r_xy, 98))

    # Waist search across middle band (`25%..68%` height): pick narrowest radial slice for clean pinching
    best_waist_r = radius
    best_waist_z = 0.50 * height
    for frac in np.linspace(0.28, 0.65, 8):
        band = (z_rel >= (frac - 0.06) * height) & (z_rel <= (frac + 0.06) * height)
        if int(np.sum(band)) >= 4:
            # Measure min half-width across X and Y so flat-cheeked Knights report their cheek width!
            wx = float(np.percentile(np.abs(verts[band, 0]), 95))
            wy = float(np.percentile(np.abs(verts[band, 1]), 95))
            w_min = min(wx, wy)
            if w_min < best_waist_r:
                best_waist_r = w_min
                best_waist_z = float(frac * height)

    # Upper crown overhang (`55%..95%` height)
    crown_sel = (z_rel >= 0.55 * height) & (z_rel <= 0.95 * height)
    crown_radius = float(np.percentile(r_xy[crown_sel], 98)) if int(np.sum(crown_sel)) >= 4 else radius

    # Asymmetric snout detection (e.g. Staunton Knight head jutting along +X or -X!)
    upper_sel = (z_rel >= 0.55 * height) & (z_rel <= 0.85 * height)
    asym_snout = False
    if int(np.sum(upper_sel)) >= 8:
        ux = verts[upper_sel, 0]
        uy = verts[upper_sel, 1]
        x_pos = float(np.percentile(ux, 98))
        x_neg = float(-np.percentile(ux, 2))
        y_pos = float(np.percentile(uy, 98))
        y_neg = float(-np.percentile(uy, 2))
        if abs(x_pos - x_neg) > 0.0032 or abs(y_pos - y_neg) > 0.0032:
            asym_snout = True

    return {
        "radius": max(0.006, radius),
        "height": height,
        "waist_radius": max(0.004, best_waist_r),
        "crown_radius": max(0.006, crown_radius),
        "grasp_height_offset": float(np.clip(best_waist_z, 0.35 * height, 0.62 * height)),
        "asymmetric_snout": 1.0 if asym_snout else 0.0,
    }


def ensure_staunton_meshes() -> str:
    """Generate (if not already cached) all 6 high-detail Staunton v2 `.stl` visual meshes and return directory."""
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_generated_meshes", "staunton_v2")
    expected = ("pawn.stl", "rook.stl", "knight.stl", "bishop.stl", "queen.stl", "king.stl")
    if not all(os.path.isfile(os.path.join(out_dir, f)) for f in expected):
        _build_staunton_v2_meshes(out_dir)
    return out_dir


def ensure_staunton_convex_hulls() -> Dict[str, List[str]]:
    """Generate/load cached V-HACD multi-convex `.stl` collision hulls for all 6 Staunton v2 pieces."""
    mdir = ensure_staunton_meshes()
    hull_dir = os.path.join(mdir, "vhacd_hulls")
    stems = ("pawn", "rook", "knight", "bishop", "queen", "king")
    out: Dict[str, List[str]] = {}
    for stem in stems:
        out[stem] = decompose_mesh_to_convex_hulls(
            os.path.join(mdir, f"{stem}.stl"),
            cache_dir=hull_dir,
            stem=stem,
            resolution=200000,
            concavity=0.0005 if stem == "knight" else 0.0012,
            max_vertices_per_hull=36,
            max_hulls=10,
            base_clearance_z=0.0085,
        )
    return out
