"""Procedural CAD-style 3D STL mesh generator for realistic UR5e and Yaskawa Motoman GP7/GP8 links."""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import trimesh


MESH_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets",
    "generated_meshes",
)


def _tapered_arm_casting(
    length: float,
    r_start: Tuple[float, float],
    r_end: Tuple[float, float],
    n_sections: int = 16,
    n_circle: int = 24,
    arch_x: float = 0.0,
) -> trimesh.Trimesh:
    """Create a smooth lofted industrial cast-aluminum robot arm link along +Z (0..length).

    `r_start = (rx0, ry0)`, `r_end = (rx1, ry1)` define elliptical rounded-industrial cross-sections,
    with optional curved spine `arch_x * sin(pi * t)` like Yaskawa Motoman castings.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n_circle, endpoint=False)
    # Superellipse exponent p=2.5 gives crisp cast-metal chamfered-box-cylinder industrial silhouette!
    ca = np.cos(angles)
    sa = np.sin(angles)
    p = 2.4
    ux = np.sign(ca) * (np.abs(ca) ** (2.0 / p))
    uy = np.sign(sa) * (np.abs(sa) ** (2.0 / p))

    verts: List[List[float]] = []
    for i in range(n_sections):
        t = i / (n_sections - 1)
        z = t * length
        # Smooth S-curve taper
        s = 3 * t * t - 2 * t * t * t
        rx = r_start[0] * (1.0 - s) + r_end[0] * s
        ry = r_start[1] * (1.0 - s) + r_end[1] * s
        cx = arch_x * np.sin(np.pi * t)
        for k in range(n_circle):
            verts.append([cx + rx * ux[k], ry * uy[k], z])

    # Bottom and top center vertices for watertight end caps
    bot_center_idx = len(verts)
    verts.append([0.0, 0.0, 0.0])
    top_center_idx = len(verts)
    verts.append([0.0, 0.0, length])

    faces: List[List[int]] = []
    for i in range(n_sections - 1):
        row0 = i * n_circle
        row1 = (i + 1) * n_circle
        for k in range(n_circle):
            kn = (k + 1) % n_circle
            v00 = row0 + k
            v01 = row0 + kn
            v10 = row1 + k
            v11 = row1 + kn
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])

    # Caps
    for k in range(n_circle):
        kn = (k + 1) % n_circle
        faces.append([bot_center_idx, kn, k])
        top_row = (n_sections - 1) * n_circle
        faces.append([top_center_idx, top_row + k, top_row + kn])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64))
    mesh.fix_normals()
    return mesh


def _cylinder_along_axis(radius: float, length: float, axis: str = "y", center: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=28)
    if axis == "y":
        rot = trimesh.transformations.rotation_matrix(np.pi * 0.5, [1.0, 0.0, 0.0])
        cyl.apply_transform(rot)
    elif axis == "x":
        rot = trimesh.transformations.rotation_matrix(np.pi * 0.5, [0.0, 1.0, 0.0])
        cyl.apply_transform(rot)
    cyl.apply_translation(center)
    return cyl


def ensure_yaskawa_gp7_meshes() -> str:
    """Generate and cache realistic 3D industrial casting STL files for Yaskawa Motoman GP7/GP8."""
    out_dir = os.path.join(MESH_CACHE_DIR, "yaskawa_gp7")
    marker = os.path.join(out_dir, "forearm_casting.stl")
    if os.path.isfile(marker):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)

    # 1. Base pedestal casting (flanged industrial mounting base + motor rear block)
    flange = trimesh.creation.cylinder(radius=0.105, height=0.028, sections=32)
    flange.apply_translation([0.0, 0.0, 0.014])
    column = _tapered_arm_casting(0.155, (0.088, 0.088), (0.076, 0.076))
    column.apply_translation([0.0, 0.0, 0.025])
    connector_box = trimesh.creation.box(extents=[0.095, 0.115, 0.105])
    connector_box.apply_translation([-0.055, 0.0, 0.075])
    base_mesh = trimesh.util.concatenate([flange, column, connector_box])
    base_mesh.export(os.path.join(out_dir, "base_casting.stl"))

    # 2. S-axis rotating turret (swept forward +40mm crane shoulder bracket)
    turret_col = _tapered_arm_casting(0.135, (0.076, 0.076), (0.068, 0.074), arch_x=0.022)
    ear_hub = _cylinder_along_axis(radius=0.064, length=0.142, axis="y", center=(0.040, 0.0, 0.150))
    turret_neck = trimesh.creation.box(extents=[0.095, 0.118, 0.085])
    turret_neck.apply_translation([0.020, 0.0, 0.125])
    turret_mesh = trimesh.util.concatenate([turret_col, turret_neck, ear_hub])
    turret_mesh.export(os.path.join(out_dir, "s_turret.stl"))

    # 3. L-axis lower arm casting (streamlined Yaskawa curved tapered beam, 0.445 m joint-to-joint)
    l_hub0 = _cylinder_along_axis(radius=0.060, length=0.126, axis="y", center=(0.0, 0.0, 0.0))
    l_beam = _tapered_arm_casting(0.445, (0.056, 0.054), (0.046, 0.046), arch_x=-0.018)
    l_hub1 = _cylinder_along_axis(radius=0.052, length=0.114, axis="y", center=(0.0, 0.0, 0.445))
    l_mesh = trimesh.util.concatenate([l_hub0, l_beam, l_hub1])
    l_mesh.export(os.path.join(out_dir, "lower_arm_casting.stl"))

    # 4. U-axis elbow & rear servo motor housing (characteristic Yaskawa rear overhang motor cowling!)
    u_hub = _cylinder_along_axis(radius=0.050, length=0.110, axis="y", center=(0.0, 0.0, 0.0))
    rear_motor = _tapered_arm_casting(0.145, (0.050, 0.052), (0.042, 0.044))
    rear_motor.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0.0, 1.0, 0.0]))
    rear_motor.apply_translation([-0.135, 0.0, 0.040])
    riser = _tapered_arm_casting(0.160, (0.048, 0.050), (0.042, 0.042), arch_x=0.015)
    riser.apply_translation([0.015, 0.0, 0.0])
    u_mesh = trimesh.util.concatenate([u_hub, rear_motor, riser])
    u_mesh.export(os.path.join(out_dir, "elbow_housing.stl"))

    # 5. R-axis tapered forearm tube (0.280 m streamlined hollow-wrist forearm)
    forearm = _tapered_arm_casting(0.280, (0.042, 0.042), (0.033, 0.034))
    wrist_fork = _cylinder_along_axis(radius=0.034, length=0.076, axis="y", center=(0.0, 0.0, 0.280))
    forearm_mesh = trimesh.util.concatenate([forearm, wrist_fork])
    forearm_mesh.export(os.path.join(out_dir, "forearm_casting.stl"))

    # 6. B-axis compact industrial wrist clevis (0.080 m)
    b_hub = _cylinder_along_axis(radius=0.031, length=0.068, axis="y", center=(0.0, 0.0, 0.0))
    b_snout = _tapered_arm_casting(0.065, (0.031, 0.031), (0.027, 0.027))
    b_mesh = trimesh.util.concatenate([b_hub, b_snout])
    b_mesh.export(os.path.join(out_dir, "wrist_clevis.stl"))

    return out_dir


def ensure_ur5e_meshes() -> str:
    """Generate and cache realistic Universal Robots UR5e joint housing & brushed-tube STL meshes."""
    out_dir = os.path.join(MESH_CACHE_DIR, "ur5e")
    marker = os.path.join(out_dir, "wrist_housing.stl")
    if os.path.isfile(marker):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Rounded L-shaped UR joint housing (motor cylinder along Z + perpendicular collar along Y)
    def ur_joint_housing(radius: float, h_z: float, arm_y: float) -> trimesh.Trimesh:
        c_z = trimesh.creation.cylinder(radius=radius, height=h_z, sections=32)
        c_y = _cylinder_along_axis(radius=radius * 0.94, length=arm_y, axis="y", center=(0.0, arm_y * 0.25, 0.0))
        sp = trimesh.creation.icosphere(subdivisions=2, radius=radius * 0.98)
        m = trimesh.util.concatenate([c_z, c_y, sp])
        m.fix_normals()
        return m

    ur_joint_housing(0.060, 0.135, 0.138).export(os.path.join(out_dir, "shoulder_housing.stl"))
    ur_joint_housing(0.052, 0.120, 0.130).export(os.path.join(out_dir, "elbow_housing.stl"))
    ur_joint_housing(0.038, 0.092, 0.095).export(os.path.join(out_dir, "wrist_housing.stl"))
    return out_dir


def ensure_agilus_meshes() -> str:
    """Generate compact, low-inertia KUKA KR 4 R600 AGILUS / ABB IRB 1100 class 3D arm castings."""
    out_dir = os.path.join(MESH_CACHE_DIR, "agilus_r600")
    marker = os.path.join(out_dir, "forearm.stl")
    if os.path.isfile(marker):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Compact base pedestal
    flange = trimesh.creation.cylinder(radius=0.068, height=0.020, sections=28)
    flange.apply_translation([0.0, 0.0, 0.010])
    body = _tapered_arm_casting(0.115, (0.058, 0.058), (0.052, 0.052))
    body.apply_translation([0.0, 0.0, 0.015])
    trimesh.util.concatenate([flange, body]).export(os.path.join(out_dir, "base.stl"))

    # Turret (z=0.130 -> shoulder at x=+0.025, z=0.115 => total shoulder height 0.245m)
    turret = _tapered_arm_casting(0.105, (0.052, 0.052), (0.046, 0.048), arch_x=0.014)
    hub = _cylinder_along_axis(radius=0.044, length=0.096, axis="y", center=(0.025, 0.0, 0.115))
    trimesh.util.concatenate([turret, hub]).export(os.path.join(out_dir, "turret.stl"))

    # Slim hollow-cast lower arm (0.310 m)
    h0 = _cylinder_along_axis(radius=0.042, length=0.088, axis="y", center=(0.0, 0.0, 0.0))
    beam = _tapered_arm_casting(0.310, (0.039, 0.036), (0.032, 0.032), arch_x=-0.010)
    h1 = _cylinder_along_axis(radius=0.036, length=0.080, axis="y", center=(0.0, 0.0, 0.310))
    trimesh.util.concatenate([h0, beam, h1]).export(os.path.join(out_dir, "lower_arm.stl"))

    # Compact lightweight forearm (0.305 m)
    eh = _cylinder_along_axis(radius=0.035, length=0.076, axis="y", center=(0.0, 0.0, 0.0))
    rear_cap = _tapered_arm_casting(0.065, (0.033, 0.034), (0.026, 0.028))
    rear_cap.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0.0, 1.0, 0.0]))
    rear_cap.apply_translation([-0.065, 0.0, 0.0])
    f_beam = _tapered_arm_casting(0.305, (0.033, 0.033), (0.026, 0.026))
    trimesh.util.concatenate([eh, rear_cap, f_beam]).export(os.path.join(out_dir, "forearm.stl"))
    return out_dir


def ensure_scara_meshes() -> str:
    """Generate sleek Yaskawa SG650 / Epson LS6 class high-speed 4-axis SCARA 3D housings."""
    out_dir = os.path.join(MESH_CACHE_DIR, "scara_sg650")
    marker = os.path.join(out_dir, "link2_hood.stl")
    if os.path.isfile(marker):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Rigid pedestal tower (0.350 m tall)
    ped_flange = trimesh.creation.cylinder(radius=0.072, height=0.020, sections=28)
    ped_flange.apply_translation([0.0, 0.0, 0.010])
    tower = _tapered_arm_casting(0.335, (0.060, 0.062), (0.052, 0.054))
    tower.apply_translation([0.0, 0.0, 0.015])
    trimesh.util.concatenate([ped_flange, tower]).export(os.path.join(out_dir, "pedestal.stl"))

    # Link 1 horizontal planar arm along +X (0.310 m)
    c0 = trimesh.creation.cylinder(radius=0.052, height=0.056, sections=28)
    c1 = trimesh.creation.cylinder(radius=0.044, height=0.056, sections=28)
    c1.apply_translation([0.310, 0.0, 0.0])
    bar1 = trimesh.creation.box(extents=[0.310, 0.082, 0.052])
    bar1.apply_translation([0.155, 0.0, 0.0])
    m1 = trimesh.util.concatenate([c0, bar1, c1])
    m1.fix_normals()
    m1.export(os.path.join(out_dir, "link1_arm.stl"))

    # Link 2 streamlined SCARA cowling hood along +X (0.310 m, houses ball-screw Z-quill)
    d0 = trimesh.creation.cylinder(radius=0.045, height=0.095, sections=28)
    d0.apply_translation([0.0, 0.0, 0.025])
    d1 = trimesh.creation.cylinder(radius=0.038, height=0.115, sections=28)
    d1.apply_translation([0.310, 0.0, 0.035])
    hood = trimesh.creation.box(extents=[0.310, 0.072, 0.090])
    hood.apply_translation([0.155, 0.0, 0.028])
    m2 = trimesh.util.concatenate([d0, hood, d1])
    m2.fix_normals()
    m2.export(os.path.join(out_dir, "link2_hood.stl"))
    return out_dir


def ensure_fanuc_lrmate_meshes() -> str:
    """Generate CAD-style 3D industrial casting STL meshes for FANUC LR Mate 200iD (717 mm reach)."""
    out_dir = os.path.join(MESH_CACHE_DIR, "fanuc_lrmate200id")
    marker = os.path.join(out_dir, "j5_wrist.stl")
    if os.path.isfile(marker):
        return out_dir
    os.makedirs(out_dir, exist_ok=True)

    # 1. Base casting (0..0.165 m, dark charcoal mounting pedestal + rear connector block)
    flange = trimesh.creation.cylinder(radius=0.088, height=0.022, sections=32)
    flange.apply_translation([0.0, 0.0, 0.011])
    col = _tapered_arm_casting(0.148, (0.076, 0.076), (0.068, 0.068))
    col.apply_translation([0.0, 0.0, 0.017])
    rear_plug = trimesh.creation.box(extents=[0.075, 0.092, 0.088])
    rear_plug.apply_translation([-0.052, 0.0, 0.062])
    trimesh.util.concatenate([flange, col, rear_plug]).export(os.path.join(out_dir, "base_casting.stl"))

    # 2. J1 rotating turret (in J1_link frame at z=0.330: spans z=-0.165..0.0 with J2 shoulder at x=+0.050, z=0)
    turret = _tapered_arm_casting(0.165, (0.068, 0.068), (0.060, 0.064), arch_x=0.024)
    turret.apply_translation([0.0, 0.0, -0.165])
    clevis_neck = trimesh.creation.box(extents=[0.088, 0.106, 0.082])
    clevis_neck.apply_translation([0.025, 0.0, -0.032])
    ear_hub = _cylinder_along_axis(radius=0.056, length=0.126, axis="y", center=(0.050, 0.0, 0.0))
    trimesh.util.concatenate([turret, clevis_neck, ear_hub]).export(os.path.join(out_dir, "j1_turret.stl"))

    # 3. J2 lower arm casting (0.330 m along +Z)
    h0 = _cylinder_along_axis(radius=0.054, length=0.114, axis="y", center=(0.0, 0.0, 0.0))
    beam = _tapered_arm_casting(0.330, (0.050, 0.048), (0.042, 0.042), arch_x=-0.012)
    h1 = _cylinder_along_axis(radius=0.046, length=0.102, axis="y", center=(0.0, 0.0, 0.330))
    trimesh.util.concatenate([h0, beam, h1]).export(os.path.join(out_dir, "j2_lower_arm.stl"))

    # 4. J3 elbow casting (+0.035 m vertical offset + rear FANUC rounded housing)
    eh = _cylinder_along_axis(radius=0.045, length=0.098, axis="y", center=(0.0, 0.0, 0.0))
    riser = _tapered_arm_casting(0.055, (0.044, 0.045), (0.040, 0.040))
    riser.apply_translation([0.0, 0.0, -0.010])
    rear_hood = _tapered_arm_casting(0.095, (0.042, 0.044), (0.035, 0.036))
    rear_hood.apply_transform(trimesh.transformations.rotation_matrix(-np.pi * 0.5, [0.0, 1.0, 0.0]))
    rear_hood.apply_translation([0.015, 0.0, 0.035])
    trimesh.util.concatenate([eh, riser, rear_hood]).export(os.path.join(out_dir, "j3_elbow.stl"))

    # 5. J4 enclosed forearm casting (0.335 m horizontally along +X!)
    fa = _tapered_arm_casting(0.335, (0.039, 0.040), (0.031, 0.032))
    fa.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0.0, 1.0, 0.0]))
    fork = _cylinder_along_axis(radius=0.032, length=0.072, axis="y", center=(0.335, 0.0, 0.0))
    trimesh.util.concatenate([fa, fork]).export(os.path.join(out_dir, "j4_forearm.stl"))

    # 6. J5 dark wrist clevis (0.080 m along +X to J6 flange)
    wh = _cylinder_along_axis(radius=0.029, length=0.064, axis="y", center=(0.0, 0.0, 0.0))
    snout = _tapered_arm_casting(0.068, (0.028, 0.028), (0.024, 0.024))
    snout.apply_transform(trimesh.transformations.rotation_matrix(np.pi * 0.5, [0.0, 1.0, 0.0]))
    trimesh.util.concatenate([wh, snout]).export(os.path.join(out_dir, "j5_wrist.stl"))
    return out_dir


def ensure_openarm_meshes() -> Tuple[str, str]:
    """Return `(bundled_openarm_dir, generated_torso_dir)` with tabletop-clipped `upper_torso.stl`."""
    bundled_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "assets",
        "openarm",
    )
    gen_dir = os.path.join(MESH_CACHE_DIR, "openarm_torso")
    torso_out = os.path.join(gen_dir, "upper_torso.stl")
    if not os.path.isfile(torso_out):
        os.makedirs(gen_dir, exist_ok=True)
        raw_body = trimesh.load(os.path.join(bundled_dir, "body_link0.stl"))
        # Clamp lower stand vertices up to z_cut = 0.443 m and shift to z = 0 so shoulders sit at z = 0.255 m!
        z_cut = 0.443
        v = np.array(raw_body.vertices, dtype=np.float64).copy()
        f = np.array(raw_body.faces, dtype=np.int64)
        keep_f = np.any(v[f, 2] > z_cut + 1e-4, axis=1)
        v[:, 2] = np.maximum(v[:, 2], z_cut) - z_cut
        sliced = trimesh.Trimesh(vertices=v, faces=f[keep_f], process=True)
        ped = trimesh.creation.cylinder(radius=0.082, height=0.016, sections=28)
        ped.apply_translation([-0.010, 0.0, 0.008])
        chest = trimesh.creation.box(extents=[0.115, 0.175, 0.200])
        chest.apply_translation([-0.012, 0.0, 0.155])
        merged = trimesh.util.concatenate([ped, chest, sliced])
        merged.fix_normals()
        merged.export(torso_out)
    return bundled_dir, gen_dir


