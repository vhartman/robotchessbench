"""NVIDIA PhysX 5 (`sapien 3`) Physics Backend for ChessBench Sim-to-Sim Transfer Validation.

Compiles the exact MuJoCo `BuiltScene` / `MjModel` kinematics, collision primitives (table, board,
walled trays, 3D Staunton multi-primitive pieces, 6/7-DOF robot arms, FinRay/Robotiq grippers, and
spring-loaded chess clock buttons) directly into a live `sapien.Scene` running NVIDIA PhysX 5's
TGS contact & rigid-body solver — WITHOUT ever calling `mujoco.mj_step()`.

Because `SapienChessBenchEnv` inherits all observations, `BoardValidator` rules, clock logic,
`DynamicsRealismConfig` latency/noise, and camera rendering from `ChessBenchEnv`, ANY ChessBench
agent (`apex`, `apex_v4`, `apex_noisy`, `apex_rgbd`, `vlm_move`, ...) runs zero-shot in PhysX 5!
"""

from __future__ import annotations

from collections import deque
import os
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from chessbench.chess_core import ChessOutcome, Move, TerminationReason
from chessbench.config import Color, GameConfig
from .chess_env import ChessBenchEnv, DualObservation
from .ik import quat_mul
from .types import ActionMode, RobotAction, StepResult


_Q_X_TO_Z = np.array([0.7071067811865476, 0.0, -0.7071067811865476, 0.0], dtype=np.float64)


def _quat_from_x_to(axis: np.ndarray) -> np.ndarray:
    """Return unit quaternion `(w, x, y, z)` rotating `+X = (1, 0, 0)` onto unit vector `axis`."""
    u = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(u))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = u / n
    dot = float(u[0])
    if dot > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    # cross([1,0,0], u) = [0, -u[2], u[1]]
    q = np.array([1.0 + dot, 0.0, -u[2], u[1]], dtype=np.float64)
    return q / float(np.linalg.norm(q))


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector `v` by unit quaternion `q = (w, x, y, z)`."""
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul(quat_mul(q, qv), _quat_conj(q))[1:]


def _pose_mul(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return p1 + _rot_vec(q1, p2), quat_mul(q1, q2)


class SapienChessBenchEnv(ChessBenchEnv):
    """Drop-in ChessBench environment stepped by NVIDIA PhysX 5 (`sapien 3`) instead of MuJoCo."""

    def __init__(
        self,
        config: Optional[GameConfig] = None,
        enable_sapien_visuals: bool = False,
    ) -> None:
        import sapien
        import sapien.physx as physx

        self._sapien = sapien
        self._physx = physx
        self._enable_sapien_visuals = bool(enable_sapien_visuals)
        self._sapien_scene = None
        self._sapien_cam = None
        self._sapien_cam_spec: Optional[Tuple[int, int, float]] = None
        self._sapien_pieces: List = []
        self._sapien_robots: Dict[Color, object] = {}
        self._sapien_robot_arm_joints: Dict[Color, List] = {}
        self._sapien_robot_grip_joints: Dict[Color, List] = {}
        self._sapien_robot_q_order: Dict[Color, List[Tuple[int, int]]] = {}
        self._sapien_clock_arts: Dict[Color, object] = {}
        self._sapien_clock_joints: Dict[Color, object] = {}
        self._sapien_sim_time: float = 0.0
        self._sapien_mesh_stl_cache: Dict[int, str] = {}
        super().__init__(config=config)

    def _export_mujoco_mesh_stl(self, mesh_id: int) -> Optional[str]:
        """Export a MuJoCo compiled `mjGEOM_MESH` asset (with exact scale applied) to a cached binary STL for PhysX 5."""
        if mesh_id < 0 or mesh_id >= int(self.model.nmesh):
            return None
        if mesh_id in self._sapien_mesh_stl_cache and os.path.isfile(self._sapien_mesh_stl_cache[mesh_id]):
            return self._sapien_mesh_stl_cache[mesh_id]
        import hashlib
        import tempfile
        from chessbench.scene.staunton_meshes import _write_binary_stl

        v0 = int(self.model.mesh_vertadr[mesh_id])
        nv = int(self.model.mesh_vertnum[mesh_id])
        f0 = int(self.model.mesh_faceadr[mesh_id])
        nf = int(self.model.mesh_facenum[mesh_id])
        if nv < 4 or nf < 4:
            return None
        verts = self.model.mesh_vert[v0 : v0 + nv].astype(np.float64)
        faces = self.model.mesh_face[f0 : f0 + nf]
        mname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or f"mesh_{mesh_id}"
        sig = hashlib.sha1(verts.tobytes()).hexdigest()[:10]
        cache_dir = os.path.join(tempfile.gettempdir(), "chessbench_sapien_hulls")
        os.makedirs(cache_dir, exist_ok=True)
        out_stl = os.path.join(cache_dir, f"{mname}_{sig}.stl")
        if not os.path.isfile(out_stl):
            tris = [(verts[int(a)], verts[int(b)], verts[int(c)]) for a, b, c in faces]
            _write_binary_stl(out_stl, tris, header_text=f"ChessBench PhysX5 {mname}")
        self._sapien_mesh_stl_cache[mesh_id] = out_stl
        return out_stl

    def _sapien_geom_material(self, gid: int):
        """Convert a MuJoCo geom's RGBA/material into a SAPIEN 3 PBR RenderMaterial."""
        sapien = self._sapien
        matid = int(self.model.geom_matid[gid])
        if matid >= 0:
            rgba = self.model.mat_rgba[matid].astype(np.float64)
            shine = float(self.model.mat_shininess[matid])
        else:
            rgba = self.model.geom_rgba[gid].astype(np.float64)
            shine = 0.25
        roughness = float(np.clip(0.85 - 0.55 * shine, 0.22, 0.88))
        return sapien.render.RenderMaterial(
            base_color=[float(rgba[0]), float(rgba[1]), float(rgba[2]), float(max(0.1, rgba[3]))],
            roughness=roughness,
            metallic=0.12 if shine > 0.4 else 0.04,
        )

    def _add_body_visuals(
        self,
        builder,
        bid: int,
        world_p: Optional[np.ndarray] = None,
        world_q: Optional[np.ndarray] = None,
    ) -> int:
        """Attach MuJoCo visual geoms (`geom_group < 3`) of body `bid` to a SAPIEN builder."""
        if not self._enable_sapien_visuals:
            return 0
        sapien = self._sapien
        g_start = int(self.model.body_geomadr[bid])
        g_num = int(self.model.body_geomnum[bid])
        added = 0
        for gid in range(g_start, g_start + g_num):
            if int(self.model.geom_group[gid]) >= 3:
                continue
            gtype = int(self.model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            gpos = self.model.geom_pos[gid].astype(np.float64)
            gquat = self.model.geom_quat[gid].astype(np.float64)
            if world_p is not None and world_q is not None:
                gpos, gquat = _pose_mul(world_p, world_q, gpos, gquat)
            gsize = self.model.geom_size[gid].astype(np.float64)
            rmat = self._sapien_geom_material(gid)
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                builder.add_box_visual(
                    pose=sapien.Pose(p=gpos.tolist(), q=gquat.tolist()),
                    half_size=gsize[:3].tolist(),
                    material=rmat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                builder.add_sphere_visual(
                    pose=sapien.Pose(p=gpos.tolist(), q=gquat.tolist()),
                    radius=float(gsize[0]),
                    material=rmat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                q_c = quat_mul(gquat, _Q_X_TO_Z)
                builder.add_cylinder_visual(
                    pose=sapien.Pose(p=gpos.tolist(), q=q_c.tolist()),
                    radius=float(gsize[0]),
                    half_length=float(gsize[1]),
                    material=rmat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                q_c = quat_mul(gquat, _Q_X_TO_Z)
                builder.add_capsule_visual(
                    pose=sapien.Pose(p=gpos.tolist(), q=q_c.tolist()),
                    radius=float(gsize[0]),
                    half_length=float(gsize[1]),
                    material=rmat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(self.model.geom_dataid[gid])
                stl_path = self._export_mujoco_mesh_stl(mesh_id)
                if stl_path is not None:
                    builder.add_visual_from_file(
                        filename=stl_path,
                        pose=sapien.Pose(p=gpos.tolist(), q=gquat.tolist()),
                        material=rmat,
                    )
                    added += 1
        return added

    def _add_body_collisions(self, builder, bid: int, mat, is_piece: bool = False) -> int:
        """Attach all active MuJoCo collision geoms of body `bid` to a SAPIEN actor/link builder."""
        sapien = self._sapien
        g_start = int(self.model.body_geomadr[bid])
        g_num = int(self.model.body_geomnum[bid])
        added = 0
        for gid in range(g_start, g_start + g_num):
            if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                continue
            gtype = int(self.model.geom_type[gid])
            gpos = self.model.geom_pos[gid].astype(np.float64)
            gquat = self.model.geom_quat[gid].astype(np.float64)
            gsize = self.model.geom_size[gid].astype(np.float64)
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                builder.add_box_collision(
                    half_size=gsize[:3].tolist(),
                    pose=sapien.Pose(p=gpos.tolist(), q=gquat.tolist()),
                    material=mat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                builder.add_sphere_collision(
                    radius=float(gsize[0]),
                    pose=sapien.Pose(p=gpos.tolist(), q=gquat.tolist()),
                    material=mat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                # PhysX cylinder axis is local +X; MuJoCo cylinder axis is local +Z
                q_c = quat_mul(gquat, _Q_X_TO_Z)
                builder.add_cylinder_collision(
                    radius=float(gsize[0]),
                    half_length=float(gsize[1]),
                    pose=sapien.Pose(p=gpos.tolist(), q=q_c.tolist()),
                    material=mat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                q_c = quat_mul(gquat, _Q_X_TO_Z)
                builder.add_capsule_collision(
                    radius=float(gsize[0]),
                    half_length=float(gsize[1]),
                    pose=sapien.Pose(p=gpos.tolist(), q=q_c.tolist()),
                    material=mat,
                )
                added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mesh_id = int(self.model.geom_dataid[gid])
                stl_path = self._export_mujoco_mesh_stl(mesh_id)
                if stl_path is not None:
                    builder.add_convex_collision_from_file(
                        filename=stl_path,
                        pose=sapien.Pose(p=gpos.tolist(), q=gquat.tolist()),
                        material=mat,
                    )
                    added += 1
            elif gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                # Ground plane at z=0 handled explicitly by add_ground / table box
                continue
        return added

    def _build_sapien_world(self) -> None:
        """Compile current MuJoCo `self.model` (including any `DynamicsRealismConfig` jitter) into PhysX 5."""
        sapien = self._sapien
        physx = self._physx

        scene_cfg = physx.PhysxSceneConfig()
        scene_cfg.gravity = np.array([0.0, 0.0, -9.81], dtype=np.float32)
        scene_cfg.bounce_threshold = 0.25
        scene_cfg.enable_tgs = True
        scene_cfg.enable_friction_every_iteration = True
        scene_cfg.enable_pcm = True
        scene_cfg.enable_enhanced_determinism = True
        physx.set_scene_config(scene_cfg)

        body_cfg = physx.PhysxBodyConfig()
        body_cfg.solver_position_iterations = 16
        body_cfg.solver_velocity_iterations = 4
        physx.set_body_config(body_cfg)

        scene = sapien.Scene()
        scene.set_timestep(float(self.config.sim_dt))
        self._sapien_scene = scene
        self._sapien_cam = None
        self._sapien_cam_spec = None
        if self._enable_sapien_visuals:
            scene.set_ambient_light([0.36, 0.38, 0.42])
            scene.add_directional_light([0.35, 0.55, -0.85], [1.75, 1.70, 1.60], shadow=True)
            scene.add_directional_light([-0.45, -0.35, -0.75], [0.55, 0.62, 0.72], shadow=False)
            floor_b = scene.create_actor_builder()
            floor_b.add_box_visual(
                pose=sapien.Pose(p=[0.0, 0.0, -0.60]),
                half_size=[4.0, 4.0, 0.02],
                material=sapien.render.RenderMaterial(base_color=[0.11, 0.13, 0.16, 1.0], roughness=0.95, metallic=0.0),
            )
            floor_b.set_initial_pose(sapien.Pose())
            floor_b.build_static(name="sapien_visual_floor")

        cp = getattr(self, "_sampled_contact_params", {})
        restit = float(cp.get("restitution", 0.04))
        f_scale = float(cp.get("finger_friction_scale", 1.0))
        b_mu_mj = float(cp.get("board_friction", 0.95))
        # Scale PhysX board friction proportionally around nominal (0.95 -> 0.52 static / 0.45 dynamic)
        b_scale = np.clip(b_mu_mj / 0.95, 0.35, 1.35)
        board_mat = physx.PhysxMaterial(
            static_friction=float(0.52 * b_scale),
            dynamic_friction=float(0.45 * b_scale),
            restitution=restit,
        )
        # PhysX 5 averages material friction: 0.5*(2.4 + 0.52) = 1.46 static / 0.5*(2.1 + 0.45) = 1.28 dynamic,
        # scaled by randomized finger pad friction when `DynamicsRealismConfig.enabled` is True.
        finger_mat = physx.PhysxMaterial(
            static_friction=float(2.4 * f_scale),
            dynamic_friction=float(2.1 * f_scale),
            restitution=min(0.12, 0.5 * restit),
        )

        # Build parent -> children map of MuJoCo body tree
        children: Dict[int, List[int]] = {b: [] for b in range(self.model.nbody)}
        for b in range(1, self.model.nbody):
            children[int(self.model.body_parentid[b])].append(b)

        piece_bid_set = set(self._piece_body_ids)
        clock_jids = {
            c: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for c, jn in self.scene.clock_joint_names.items()
        }
        clock_bids = {int(self.model.jnt_bodyid[jid]): c for c, jid in clock_jids.items()}

        # Map robot root bodies (top-level child of worldbody whose subtree contains robot arm joints)
        robot_joint_sets: Dict[Color, set] = {}
        for c, rh in self.scene.robots.items():
            if rh is None:
                continue
            robot_joint_sets[c] = set(rh.joint_names)

        def _subtree_bodies(root_b: int) -> List[int]:
            out = [root_b]
            for ch in children[root_b]:
                out.extend(_subtree_bodies(ch))
            return out

        robot_root_bids: Dict[int, Color] = {}
        for top_b in children[0]:
            sub = _subtree_bodies(top_b)
            sub_jnames = set()
            for sb in sub:
                j0 = int(self.model.body_jntadr[sb])
                jn_cnt = int(self.model.body_jntnum[sb])
                for jid in range(j0, j0 + jn_cnt):
                    nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                    if nm:
                        sub_jnames.add(nm)
            for c, rj in robot_joint_sets.items():
                if sub_jnames & rj:
                    robot_root_bids[top_b] = c
                    break

        # 1. Static world environment (worldbody geoms + all static bodies: table, board, border, trays, clock box)
        static_b = scene.create_actor_builder()
        n_stat = self._add_body_collisions(static_b, 0, board_mat)
        self._add_body_visuals(static_b, 0)
        for top_b in children[0]:
            if top_b in piece_bid_set or top_b in robot_root_bids or top_b in clock_bids:
                continue
            # Traverse static subtree (skip any clock button child bodies!)
            stack = [(top_b, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))]
            while stack:
                cb, pp, pq = stack.pop()
                if cb in clock_bids or cb in piece_bid_set or cb in robot_root_bids:
                    continue
                bp = self.model.body_pos[cb].astype(np.float64)
                bq = self.model.body_quat[cb].astype(np.float64)
                wp, wq = _pose_mul(pp, pq, bp, bq)
                self._add_body_visuals(static_b, cb, wp, wq)
                g0 = int(self.model.body_geomadr[cb])
                gn = int(self.model.body_geomnum[cb])
                for gid in range(g0, g0 + gn):
                    if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                        continue
                    gp, gq = _pose_mul(
                        wp, wq, self.model.geom_pos[gid].astype(np.float64), self.model.geom_quat[gid].astype(np.float64)
                    )
                    gsz = self.model.geom_size[gid].astype(np.float64)
                    gt = int(self.model.geom_type[gid])
                    if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                        static_b.add_box_collision(half_size=gsz[:3].tolist(), pose=sapien.Pose(p=gp.tolist(), q=gq.tolist()), material=board_mat)
                        n_stat += 1
                    elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                        static_b.add_cylinder_collision(radius=float(gsz[0]), half_length=float(gsz[1]), pose=sapien.Pose(p=gp.tolist(), q=quat_mul(gq, _Q_X_TO_Z).tolist()), material=board_mat)
                        n_stat += 1
                    elif gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                        static_b.add_sphere_collision(radius=float(gsz[0]), pose=sapien.Pose(p=gp.tolist(), q=gq.tolist()), material=board_mat)
                        n_stat += 1
                for ch in children[cb]:
                    stack.append((ch, wp, wq))
        if n_stat > 0:
            static_b.collision_groups = [1, 1, 16, 0]
            static_b.set_initial_pose(sapien.Pose())
            static_b.build_static(name="chessbench_static_world")

        # 2. All 32 dynamic chess pieces (exact compound Staunton/cylinder/box/mesh collisions + mass/inertia/friction!)
        self._sapien_pieces = []
        for idx, p in enumerate(self.scene.pieces):
            bid = self._piece_body_ids[idx]
            g0 = int(self.model.body_geomadr[bid])
            gn = int(self.model.body_geomnum[bid])
            mu_slide = 0.45
            for gid in range(g0, g0 + gn):
                if int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0:
                    mu_slide = float(self.model.geom_friction[gid, 0])
                    break
            p_mat = physx.PhysxMaterial(
                static_friction=min(1.5, mu_slide * 1.15),
                dynamic_friction=max(0.15, mu_slide),
                restitution=restit,
            )
            ab = scene.create_actor_builder()
            self._add_body_collisions(ab, bid, p_mat, is_piece=True)
            self._add_body_visuals(ab, bid)
            mass = max(0.005, float(self.model.body_mass[bid]))
            iner = np.maximum(self.model.body_inertia[bid].astype(np.float64), 2e-6)
            ipos = self.model.body_ipos[bid].astype(np.float64)
            iquat = self.model.body_iquat[bid].astype(np.float64)
            ab.set_mass_and_inertia(mass, sapien.Pose(p=ipos.tolist(), q=iquat.tolist()), iner.tolist())
            ab.set_initial_pose(sapien.Pose(p=[0.0, 0.0, 0.5]))
            actor = ab.build(name=p.body_name)
            # Mild linear/angular damping matching physical felt-on-wood settling + standard PhysX 5
            # tabletop depenetration cap (`1.2 m/s`) & 4 mm contact offset (prevents TGS ghost impulses!)
            rc = actor.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if rc is not None:
                rc.linear_damping = 0.25
                rc.angular_damping = 0.35
                rc.max_depenetration_velocity = 1.2
                for shp in rc.get_collision_shapes():
                    shp.set_contact_offset(0.004)
                    shp.set_rest_offset(0.0)
            self._sapien_pieces.append(actor)

        # 3. Spring-loaded chess clock buttons (2 prismatic articulations)
        self._sapien_clock_arts = {}
        self._sapien_clock_joints = {}
        for bid, c in clock_bids.items():
            jid = clock_jids[c]
            # World pose of button's parent body (clock housing)
            par_b = int(self.model.body_parentid[bid])
            p_par = self.data.xpos[par_b].astype(np.float64)
            q_par = self.data.xquat[par_b].astype(np.float64)
            bp = self.model.body_pos[bid].astype(np.float64)
            bq = self.model.body_quat[bid].astype(np.float64)
            jpos = self.model.jnt_pos[jid].astype(np.float64)
            jaxis = self.model.jnt_axis[jid].astype(np.float64)
            q_ax = _quat_from_x_to(jaxis)
            lim = self.model.jnt_range[jid].astype(np.float64)
            stiff = float(self.model.jnt_stiffness[jid])
            damp = float(self.model.dof_damping[int(self.model.jnt_dofadr[jid])])

            artb = scene.create_articulation_builder()
            root_lb = artb.create_link_builder()
            root_lb.set_name(f"clock_root_{c.value}")
            btn_lb = artb.create_link_builder(root_lb)
            btn_lb.set_name(f"clock_btn_{c.value}")
            btn_lb.set_joint_name(self.scene.clock_joint_names[c])
            pip_p, pip_q = _pose_mul(bp, bq, jpos, q_ax)
            btn_lb.set_joint_properties(
                "prismatic",
                limits=[[float(lim[0]), float(lim[1])]],
                pose_in_parent=sapien.Pose(p=pip_p.tolist(), q=pip_q.tolist()),
                pose_in_child=sapien.Pose(p=jpos.tolist(), q=q_ax.tolist()),
                friction=0.0,
                damping=max(0.5, damp),
            )
            self._add_body_collisions(btn_lb, bid, board_mat)
            self._add_body_visuals(btn_lb, bid)
            btn_lb.set_mass_and_inertia(
                max(0.01, float(self.model.body_mass[bid])),
                sapien.Pose(p=self.model.body_ipos[bid].tolist()),
                np.maximum(self.model.body_inertia[bid], 1e-5).tolist(),
            )
            btn_lb.collision_groups = [1, 1, 16, 0]
            art = artb.build(fix_root_link=True)
            art.set_pose(sapien.Pose(p=p_par.tolist(), q=q_par.tolist()))
            for lnk in art.get_links():
                lnk.disable_gravity = True
            j_btn = art.get_active_joints()[0]
            btn_arm = float(self.model.dof_armature[int(self.model.jnt_dofadr[jid])])
            if btn_arm > 0.0:
                j_btn.set_armature([btn_arm])
            j_btn.set_drive_property(stiffness=max(40.0, stiff), damping=max(2.0, damp), force_limit=60.0)
            j_btn.set_drive_target(0.0)
            self._sapien_clock_arts[c] = art
            self._sapien_clock_joints[c] = j_btn

        # 4. Robot arms + grippers (exact MuJoCo kinematic chain compiled to PhysX 5 articulations!)
        self._sapien_robots = {}
        self._sapien_robot_arm_joints = {}
        self._sapien_robot_grip_joints = {}
        self._sapien_robot_q_order = {}
        for root_bid, c in robot_root_bids.items():
            rh = self.scene.robots[c]
            assert rh is not None
            artb = scene.create_articulation_builder()
            link_map = {}

            def _build_robot_subtree(bid: int, parent_lb) -> None:
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                lb = artb.create_link_builder(parent_lb)
                lb.set_name(bname)
                j_cnt = int(self.model.body_jntnum[bid])
                bp = self.model.body_pos[bid].astype(np.float64)
                bq = self.model.body_quat[bid].astype(np.float64)
                if parent_lb is not None:
                    if j_cnt == 0:
                        lb.set_joint_name(f"fixed_{bname}")
                        lb.set_joint_properties(
                            "fixed",
                            limits=[],
                            pose_in_parent=sapien.Pose(p=bp.tolist(), q=bq.tolist()),
                            pose_in_child=sapien.Pose(),
                        )
                    else:
                        jid = int(self.model.body_jntadr[bid])
                        jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"j_{jid}"
                        jtype_mj = int(self.model.jnt_type[jid])
                        jtype_sp = "prismatic" if jtype_mj == int(mujoco.mjtJoint.mjJNT_SLIDE) else "revolute"
                        jpos = self.model.jnt_pos[jid].astype(np.float64)
                        jaxis = self.model.jnt_axis[jid].astype(np.float64)
                        q_ax = _quat_from_x_to(jaxis)
                        pip_p, pip_q = _pose_mul(bp, bq, jpos, q_ax)
                        if bool(self.model.jnt_limited[jid]):
                            lim = [[float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])]]
                        else:
                            lim = [[-1e4, 1e4]]
                        damp = float(self.model.dof_damping[int(self.model.jnt_dofadr[jid])])
                        lb.set_joint_name(jname)
                        lb.set_joint_properties(
                            jtype_sp,
                            limits=lim,
                            pose_in_parent=sapien.Pose(p=pip_p.tolist(), q=pip_q.tolist()),
                            pose_in_child=sapien.Pose(p=jpos.tolist(), q=q_ax.tolist()),
                            friction=0.0,
                            damping=max(0.05, damp),
                        )
                # High-friction finger pads on gripper bodies; standard material on arm links
                is_grip = any(k in bname for k in ("finger", "pad", "finray", "jaw", "gripper", "knuckle"))
                self._add_body_collisions(lb, bid, finger_mat if is_grip else board_mat)
                self._add_body_visuals(lb, bid)
                mass = max(0.02, float(self.model.body_mass[bid]))
                iner = np.maximum(self.model.body_inertia[bid].astype(np.float64), 1e-5)
                ipos = self.model.body_ipos[bid].astype(np.float64)
                iquat = self.model.body_iquat[bid].astype(np.float64)
                lb.set_mass_and_inertia(mass, sapien.Pose(p=ipos.tolist(), q=iquat.tolist()), iner.tolist())
                # Disable robot self-collisions within its own articulation (group bit 4 for W, 8 for B)
                grp = 4 if c == Color.WHITE else 8
                lb.collision_groups = [1, 1, grp, 0]
                link_map[bid] = lb
                for ch in children[bid]:
                    _build_robot_subtree(ch, lb)

            _build_robot_subtree(root_bid, None)
            art = artb.build(fix_root_link=True)
            rp = self.model.body_pos[root_bid].astype(np.float64)
            rq = self.model.body_quat[root_bid].astype(np.float64)
            art.set_pose(sapien.Pose(p=rp.tolist(), q=rq.tolist()))

            # Map PhysX active joints to MuJoCo joint names, armatures, & actuator PD gains
            j_by_name = {j.get_name(): (idx_j, j) for idx_j, j in enumerate(art.get_active_joints())}
            for jn, (_idx_j, j_obj) in j_by_name.items():
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    j_arm = float(self.model.dof_armature[int(self.model.jnt_dofadr[jid])])
                    if j_arm > 0.0:
                        j_obj.set_armature([j_arm])
            actuated_jnames = set()
            arm_js = []
            for jn, an in zip(rh.joint_names, rh.arm_actuator_names):
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                kp = float(self.model.actuator_gainprm[aid, 0]) if aid >= 0 else 1000.0
                kv = float(-self.model.actuator_biasprm[aid, 2]) if aid >= 0 else 60.0
                flim = (
                    float(max(abs(self.model.actuator_forcerange[aid, 0]), abs(self.model.actuator_forcerange[aid, 1])))
                    if (aid >= 0 and bool(self.model.actuator_forcelimited[aid]))
                    else 250.0
                )
                idx_j, j_obj = j_by_name[jn]
                j_obj.set_drive_property(stiffness=kp, damping=kv, force_limit=max(40.0, flim))
                arm_js.append((idx_j, j_obj))
                actuated_jnames.add(jn)

            # Each gripper actuator may drive a single joint (mjTRN_JOINT) OR a fixed tendon coupling
            # left + right fingers (mjTRN_TENDON, as on FinRay & Robotiq 2F-85).
            grip_groups: List[List[Tuple[int, object]]] = []
            for an in rh.gripper_actuator_names:
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                if aid < 0:
                    grip_groups.append([])
                    continue
                kp = float(self.model.actuator_gainprm[aid, 0])
                kv = float(-self.model.actuator_biasprm[aid, 2])
                flim = (
                    float(max(abs(self.model.actuator_forcerange[aid, 0]), abs(self.model.actuator_forcerange[aid, 1])))
                    if bool(self.model.actuator_forcelimited[aid])
                    else 60.0
                )
                trntype = int(self.model.actuator_trntype[aid])
                driven: List[Tuple[int, object]] = []
                if trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
                    tid = int(self.model.actuator_trnid[aid, 0])
                    w0 = int(self.model.tendon_adr[tid])
                    wn = int(self.model.tendon_num[tid])
                    for w in range(w0, w0 + wn):
                        jid = int(self.model.wrap_objid[w])
                        coef = abs(float(self.model.wrap_prm[w])) or 0.5
                        jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                        if jn in j_by_name:
                            idx_j, j_obj = j_by_name[jn]
                            j_damp = float(self.model.dof_damping[int(self.model.jnt_dofadr[jid])])
                            # Exact MuJoCo fixed-tendon per-finger projection (`L = sum coef_i * q_i`)
                            st_g = max(60.0, kp * coef)
                            j_obj.set_drive_property(
                                stiffness=st_g,
                                damping=max(8.0, kv * coef + j_damp),
                                force_limit=max(20.0, flim * coef),
                            )
                            driven.append((idx_j, j_obj))
                            actuated_jnames.add(jn)
                else:
                    jid = int(self.model.actuator_trnid[aid, 0])
                    jn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                    if jn in j_by_name:
                        idx_j, j_obj = j_by_name[jn]
                        j_damp = float(self.model.dof_damping[int(self.model.jnt_dofadr[jid])])
                        st_g = max(60.0, kp)
                        j_obj.set_drive_property(
                            stiffness=st_g,
                            damping=max(8.0, kv + j_damp),
                            force_limit=max(20.0, flim),
                        )
                        driven.append((idx_j, j_obj))
                        actuated_jnames.add(jn)
                grip_groups.append(driven)

            # Configure passive spring-loaded joints (e.g. FinRay compliant flex tips)
            for jn, (_idx_j, j_obj) in j_by_name.items():
                if jn in actuated_jnames:
                    continue
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if jid >= 0:
                    stiff = float(self.model.jnt_stiffness[jid])
                    damp = float(self.model.dof_damping[int(self.model.jnt_dofadr[jid])])
                    if stiff > 0.0:
                        j_obj.set_drive_property(stiffness=stiff, damping=max(0.10, damp), force_limit=20.0)
                        j_obj.set_drive_target(0.0)

            # Full active-joint mapping for syncing PhysX qpos/qvel -> MuJoCo data (for FK/obs/rendering)
            q_order: List[Tuple[int, int, int]] = []
            for idx_j, j_obj in enumerate(art.get_active_joints()):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j_obj.get_name())
                if jid >= 0:
                    q_order.append((idx_j, int(self.model.jnt_qposadr[jid]), int(self.model.jnt_dofadr[jid])))

            # Mirror MuJoCo `body_gravcomp` (internal servo gravity compensation on robot arm links),
            # tighten contact offset to 4 mm (eliminating 20 mm broadphase ghost contacts on 45 mm squares),
            # and enable stable torsional patch friction on compliant gripper finger pads.
            for lnk in art.get_links():
                lname = lnk.get_name()
                l_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, lname)
                if l_bid >= 0 and float(self.model.body_gravcomp[l_bid]) >= 0.99:
                    lnk.disable_gravity = True
                is_pad_lnk = any(k in lname for k in ("finger", "pad", "finray", "jaw", "knuckle"))
                pr_sc = float(cp.get("patch_radius_scale", 1.0))
                for shp in lnk.get_collision_shapes():
                    shp.set_contact_offset(0.004)
                    shp.set_rest_offset(0.0)
                    if is_pad_lnk:
                        shp.set_patch_radius(0.005 * pr_sc)
                        shp.set_min_patch_radius(0.003 * pr_sc)

            self._sapien_robots[c] = art
            self._sapien_robot_arm_joints[c] = arm_js
            self._sapien_robot_grip_joints[c] = grip_groups
            self._sapien_robot_q_order[c] = q_order
            self._sapien_robot_last_mode = getattr(self, "_sapien_robot_last_mode", {})
            self._sapien_robot_last_mode[c] = "position"

            # Index hand & pad link names for PhysX 5 6-axis wrist F/T & finger-pad contact force sensing
            self._sapien_all_links = getattr(self, "_sapien_all_links", {})
            self._sapien_hand_links = getattr(self, "_sapien_hand_links", {})
            self._sapien_left_pad_links = getattr(self, "_sapien_left_pad_links", {})
            self._sapien_right_pad_links = getattr(self, "_sapien_right_pad_links", {})
            all_ln, hand_ln, lpad_ln, rpad_ln = set(), set(), set(), set()
            for lnk in art.get_links():
                lname = lnk.get_name()
                all_ln.add(lname)
                l_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, lname)
                if l_bid >= 0:
                    g0 = int(self.model.body_geomadr[l_bid])
                    gn = int(self.model.body_geomnum[l_bid])
                    b_geoms = set(range(g0, g0 + gn))
                    if b_geoms & self._robot_hand_geoms[c]:
                        hand_ln.add(lname)
                    if b_geoms & self._robot_left_pad_geoms[c]:
                        lpad_ln.add(lname)
                    if b_geoms & self._robot_right_pad_geoms[c]:
                        rpad_ln.add(lname)
            self._sapien_all_links[c] = all_ln
            self._sapien_hand_links[c] = hand_ln
            self._sapien_left_pad_links[c] = lpad_ln
            self._sapien_right_pad_links[c] = rpad_ln

    def _sync_pieces_to_sapien(self) -> None:
        """Push piece poses/zero-vels from `self.data` into PhysX 5 (e.g. after magic move / promotion)."""
        sapien = self._sapien
        physx = self._physx
        for idx, actor in enumerate(self._sapien_pieces):
            qadr = int(self.validator._jnt_qpos_adrs[idx])
            p = self.data.qpos[qadr : qadr + 3]
            q = self.data.qpos[qadr + 3 : qadr + 7]
            actor.set_pose(sapien.Pose(p=p.tolist(), q=q.tolist()))
            rc = actor.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if rc is not None:
                rc.set_linear_velocity([0.0, 0.0, 0.0])
                rc.set_angular_velocity([0.0, 0.0, 0.0])

    def _sync_mujoco_to_sapien(self) -> None:
        """Push initial piece poses, robot qpos, and clock button state from `self.data` into PhysX 5."""
        self._sync_pieces_to_sapien()

        for c, art in self._sapien_robots.items():
            q_sp = np.zeros(art.dof, dtype=np.float32)
            for idx_j, mj_qadr, _mj_dadr in self._sapien_robot_q_order[c]:
                q_sp[idx_j] = float(self.data.qpos[mj_qadr])
            art.set_qpos(q_sp)
            art.set_qvel(np.zeros(art.dof, dtype=np.float32))
            for idx_j, j_obj in self._sapien_robot_arm_joints[c]:
                j_obj.set_drive_target(float(q_sp[idx_j]))
            for grp_js in self._sapien_robot_grip_joints[c]:
                for idx_j, j_obj in grp_js:
                    j_obj.set_drive_target(float(q_sp[idx_j]))

        for c, art in self._sapien_clock_arts.items():
            art.set_qpos(np.zeros(art.dof, dtype=np.float32))
            art.set_qvel(np.zeros(art.dof, dtype=np.float32))
            self._sapien_clock_joints[c].set_drive_target(0.0)

    def _sync_sapien_to_mujoco(self) -> None:
        """Read live PhysX 5 poses/velocities into `self.data` (kinematics only — NO `mj_step`!)."""
        physx = self._physx
        for idx, actor in enumerate(self._sapien_pieces):
            pose = actor.get_pose()
            qadr = int(self.validator._jnt_qpos_adrs[idx])
            dadr = int(self.validator._jnt_dof_adrs[idx])
            self.data.qpos[qadr : qadr + 3] = pose.p
            self.data.qpos[qadr + 3 : qadr + 7] = pose.q
            rc = actor.find_component_by_type(physx.PhysxRigidDynamicComponent)
            if rc is not None:
                self.data.qvel[dadr : dadr + 3] = rc.get_linear_velocity()
                self.data.qvel[dadr + 3 : dadr + 6] = rc.get_angular_velocity()

        for c, art in self._sapien_robots.items():
            q_sp = art.get_qpos()
            qd_sp = art.get_qvel()
            for idx_j, mj_qadr, mj_dadr in self._sapien_robot_q_order[c]:
                self.data.qpos[mj_qadr] = float(q_sp[idx_j])
                self.data.qvel[mj_dadr] = float(qd_sp[idx_j])

        for c, art in self._sapien_clock_arts.items():
            self.data.qpos[self._clock_qpos_adr[c]] = float(art.get_qpos()[0])

        self.data.time = self._sapien_sim_time
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def reset(self) -> DualObservation:
        super().reset()
        self._sapien_sim_time = 0.0
        self._build_sapien_world()
        self._sync_mujoco_to_sapien()
        self._sync_sapien_to_mujoco()
        return self.get_obs()

    def _sample_sapien_contact_sensors_substep(self) -> None:
        """Compute exact 6-axis external wrist F/T & finger-pad contact forces in NVIDIA PhysX 5."""
        assert self._sapien_scene is not None
        for c in (Color.WHITE, Color.BLACK):
            self._wrist_force_world[c][:] = 0.0
            self._wrist_torque_world[c][:] = 0.0
            self._left_pad_force_n[c] = 0.0
            self._right_pad_force_n[c] = 0.0
            self._pad_shear_force_n[c] = 0.0

        contacts = self._sapien_scene.get_contacts()
        if not contacts:
            return
        inv_dt = 1.0 / max(1e-6, float(self.config.sim_dt))
        hand_map = getattr(self, "_sapien_hand_links", {})
        all_map = getattr(self, "_sapien_all_links", {})
        lpad_map = getattr(self, "_sapien_left_pad_links", {})
        rpad_map = getattr(self, "_sapien_right_pad_links", {})

        for con in contacts:
            if len(con.bodies) < 2 or not con.points:
                continue
            n0 = con.bodies[0].entity.name
            n1 = con.bodies[1].entity.name
            for c in (Color.WHITE, Color.BLACK):
                hand_ln = hand_map.get(c)
                if not hand_ln:
                    continue
                in0 = n0 in hand_ln
                in1 = n1 in hand_ln
                if not (in0 or in1):
                    continue
                other_n = n1 if in0 else n0
                if other_n in all_map.get(c, ()):
                    continue
                hand_n = n0 if in0 else n1
                sign = 1.0 if in0 else -1.0
                ee_pos = self.data.site_xpos[self._robot_ee_site_id[c]]
                is_lp = hand_n in lpad_map.get(c, ())
                is_rp = hand_n in rpad_map.get(c, ())
                for pt in con.points:
                    f_w = sign * np.asarray(pt.impulse, dtype=np.float64) * inv_dt
                    self._wrist_force_world[c] += f_w
                    p_pos = np.asarray(pt.position, dtype=np.float64)
                    self._wrist_torque_world[c] += np.cross(p_pos - ee_pos, f_w)
                    if is_lp or is_rp:
                        nrm = np.asarray(pt.normal, dtype=np.float64)
                        fn_s = float(np.dot(f_w, nrm))
                        fn = abs(fn_s)
                        ft = float(np.linalg.norm(f_w - fn_s * nrm))
                        if is_lp:
                            self._left_pad_force_n[c] += fn
                            self._pad_shear_force_n[c] += ft
                        else:
                            self._right_pad_force_n[c] += fn
                            self._pad_shear_force_n[c] += ft

        for c in (Color.WHITE, Color.BLACK):
            fnorm = float(np.linalg.norm(self._wrist_force_world[c]))
            if fnorm > self._peak_wrist_force_n[c]:
                self._peak_wrist_force_n[c] = fnorm

    def _apply_sapien_controls(self) -> None:
        """Transfer updated position / impedance / torque commands into PhysX 5 joint drives & generalized forces."""
        sim_dt = float(self.config.sim_dt)
        for c in (Color.WHITE, Color.BLACK):
            if c not in self._sapien_robots:
                continue
            art = self._sapien_robots[c]
            mode = self._held_arm_mode.get(c, "position")
            a_ids = self._robot_arm_ctrl_idx[c]
            kp_sc = self._arm_kp_scale.get(c, np.ones(len(a_ids)))
            flim_arr = self.model.actuator_forcerange[a_ids]
            qf = np.zeros(art.dof, dtype=np.float32)
            tau_f = float(self._robot_servo_filter_tau.get(c, 0.0))
            alpha = (sim_dt / (tau_f + sim_dt)) if tau_f > 1e-6 else 1.0

            if mode == "torque":
                tau_raw = self._held_arm_torque_ff[c]
                assert tau_raw is not None
                for i, ((idx_j, j_obj), a_idx) in enumerate(zip(self._sapien_robot_arm_joints[c], a_ids)):
                    j_obj.set_drive_property(stiffness=0.0, damping=0.0, force_limit=0.0)
                    qf[idx_j] = float(np.clip(tau_raw[i] * kp_sc[i], flim_arr[i, 0], flim_arr[i, 1]))
            elif mode == "impedance":
                q_des_raw = self._held_arm_target[c]
                qd_des_raw = self._held_arm_vel_target[c]
                tau_ff_raw = self._held_arm_torque_ff[c]
                if alpha < 1.0:
                    q_cur = self._filt_arm_target[c]
                    if q_cur is None or q_cur.shape != q_des_raw.shape:
                        q_cur = self.data.qpos[self._robot_qpos_idx[c]].copy()
                    q_des = q_cur + alpha * (q_des_raw - q_cur)
                    self._filt_arm_target[c] = q_des
                    if qd_des_raw is not None:
                        qdf = self._filt_arm_vel_target[c]
                        if qdf is None or qdf.shape != qd_des_raw.shape:
                            qdf = qd_des_raw.copy()
                        qd_des = qdf + alpha * (qd_des_raw - qdf)
                        self._filt_arm_vel_target[c] = qd_des
                    else:
                        qd_des = None
                    if tau_ff_raw is not None:
                        tf = self._filt_arm_torque_ff[c]
                        if tf is None or tf.shape != tau_ff_raw.shape:
                            tf = tau_ff_raw.copy()
                        tau_ff = tf + alpha * (tau_ff_raw - tf)
                        self._filt_arm_torque_ff[c] = tau_ff
                    else:
                        tau_ff = None
                else:
                    q_des, qd_des, tau_ff = q_des_raw, qd_des_raw, tau_ff_raw
                for i, ((idx_j, j_obj), a_idx) in enumerate(zip(self._sapien_robot_arm_joints[c], a_ids)):
                    kp_v = float(self.model.actuator_gainprm[a_idx, 0])
                    kv_v = float(-self.model.actuator_biasprm[a_idx, 2])
                    fl = float(max(abs(flim_arr[i, 0]), abs(flim_arr[i, 1])))
                    j_obj.set_drive_property(stiffness=kp_v, damping=kv_v, force_limit=max(40.0, fl))
                    j_obj.set_drive_target(float(q_des[i]))
                    j_obj.set_drive_velocity_target(float(qd_des[i]) if qd_des is not None else 0.0)
                    if tau_ff is not None:
                        qf[idx_j] = float(np.clip(tau_ff[i] * kp_sc[i], flim_arr[i, 0], flim_arr[i, 1]))
            else:
                prev_mode = getattr(self, "_sapien_robot_last_mode", {}).get(c, "position")
                arm_ctrl = self.data.ctrl[a_ids]
                if alpha < 1.0:
                    q_cur = self._filt_arm_target[c]
                    if q_cur is None or q_cur.shape != arm_ctrl.shape:
                        q_cur = self.data.qpos[self._robot_qpos_idx[c]].copy()
                    arm_ctrl = q_cur + alpha * (arm_ctrl - q_cur)
                    self._filt_arm_target[c] = arm_ctrl
                for i, ((idx_j, j_obj), a_idx) in enumerate(zip(self._sapien_robot_arm_joints[c], a_ids)):
                    if prev_mode != "position":
                        kp_v = float(self._active_actuator_gainprm[a_idx, 0])
                        kv_v = float(-self._active_actuator_biasprm[a_idx, 2])
                        fl = float(max(abs(flim_arr[i, 0]), abs(flim_arr[i, 1])))
                        j_obj.set_drive_property(stiffness=kp_v, damping=kv_v, force_limit=max(40.0, fl))
                    j_obj.set_drive_target(float(arm_ctrl[i]))
                    j_obj.set_drive_velocity_target(0.0)

            self._sapien_robot_last_mode[c] = mode
            art.set_qf(qf)

            grip_ctrl = self.data.ctrl[self._robot_grip_ctrl_idx[c]]
            for grp_js, tgt in zip(self._sapien_robot_grip_joints[c], grip_ctrl):
                t_val = float(tgt)
                for _idx_j, j_obj in grp_js:
                    j_obj.set_drive_target(t_val)

    def step(self, actions: Sequence[Optional[RobotAction]]) -> StepResult:
        """Advance one control step (`control_substeps` NVIDIA PhysX 5 substeps — zero MuJoCo physics!)."""
        if self.done:
            return StepResult(done=True, outcome=self.outcome)

        a_white, a_black = actions[0], actions[1]
        active = self.chess_state.turn
        active_action = a_white if active == Color.WHITE else a_black

        move_committed: Optional[Move] = None
        mover: Optional[Color] = None
        rejected_reason: Optional[str] = None

        if active_action is not None and active_action.mode == ActionMode.MAGIC_MOVE:
            assert active_action.magic_uci is not None
            mv = self._execute_magic_move(active, active_action.magic_uci)
            self._sync_pieces_to_sapien()
            mover = active
            move_committed = mv
            self._commit_valid_move(active, mv)
            self._update_piece_knockover_metrics(active)
            self.step_count += 1
            self._maybe_record_video_frame()
            return StepResult(done=self.done, outcome=self.outcome, move_committed=move_committed, mover=mover)

        # Apply 500 Hz stochastic FIFO action latency if enabled
        use_delay_queue = self._enqueue_delayed_actions(a_white, a_black)
        if not use_delay_queue:
            self._apply_robot_action(Color.WHITE, a_white)
            self._apply_robot_action(Color.BLACK, a_black)
            self._apply_sapien_controls()

        # Step NVIDIA PhysX 5 at 500 Hz!
        assert self._sapien_scene is not None
        self._peak_wrist_force_n[Color.WHITE] = 0.0
        self._peak_wrist_force_n[Color.BLACK] = 0.0
        has_filt = any(self._robot_servo_filter_tau[c] > 1e-6 for c in (Color.WHITE, Color.BLACK))
        for _ in range(self.config.control_substeps):
            delivered = use_delay_queue and self._deliver_due_actions()
            if delivered or has_filt:
                self._apply_sapien_controls()
            self._sapien_scene.step()
            self._sample_sapien_contact_sensors_substep()
            self._sapien_sim_time += float(self.config.sim_dt)
            self._sim_substep_count += 1

            cur_active = self.chess_state.turn
            self.clocks[cur_active] -= self.config.sim_dt
            if self.clocks[cur_active] <= 0.0:
                self.clocks[cur_active] = 0.0
                self.done = True
                self.outcome = ChessOutcome(winner=cur_active.opponent, reason=TerminationReason.TIME_FORFEIT)
                break

            for c in (Color.WHITE, Color.BLACK):
                travel = float(self._sapien_clock_arts[c].get_qpos()[0])
                if travel <= self.CLOCK_RELEASE_TRAVEL:
                    self._clock_armed[c] = True

            act_travel = float(self._sapien_clock_arts[cur_active].get_qpos()[0])
            if self._clock_armed[cur_active] and act_travel >= self.CLOCK_PRESS_TRAVEL:
                self._clock_armed[cur_active] = False
                self._sync_sapien_to_mujoco()
                self._update_piece_knockover_metrics(cur_active)
                val = self.validator.validate_turn_completion(
                    self.data, self.chess_state, robot_near_board_check=None
                )
                if val.is_valid and val.matched_move is not None:
                    move_committed = val.matched_move
                    mover = cur_active
                    self._commit_valid_move(cur_active, val.matched_move)
                    if val.matched_move.promotion is not None:
                        self._sync_pieces_to_sapien()
                else:
                    self._illegal_presses[cur_active] += 1
                    rejected_reason = val.error_reason or "Invalid board state on clock press"
                    self._last_rejection_reason = rejected_reason
                    self._update_clock_leds(rejected=True)
                if self.done:
                    break

        self._sync_sapien_to_mujoco()
        self._update_piece_knockover_metrics(active)

        self.step_count += 1
        if not self.done and self.data.time >= self.config.max_sim_duration_sec:
            self.done = True
            self.outcome = ChessOutcome(winner=None, reason=TerminationReason.SIM_TIMEOUT)

        self._maybe_record_video_frame()
        return StepResult(
            done=self.done,
            outcome=self.outcome,
            move_committed=move_committed,
            mover=mover,
            clock_rejected_reason=rejected_reason,
            info={
                "sim_time": float(self.data.time),
                "white_clock": self.clocks[Color.WHITE],
                "black_clock": self.clocks[Color.BLACK],
                "fen": self.chess_state.to_fen(),
                "sim_backend": "sapien_physx5",
            },
        )

    def render_sapien(
        self,
        width: int = 800,
        height: int = 540,
        eye: Sequence[float] = (0.72, -0.78, 0.68),
        target: Sequence[float] = (0.02, 0.0, 0.08),
        fovy_deg: float = 42.0,
    ) -> np.ndarray:
        """Render an RGB uint8 frame directly from SAPIEN 3's Vulkan renderer (`enable_sapien_visuals=True`)."""
        if not self._enable_sapien_visuals or self._sapien_scene is None:
            raise RuntimeError("SapienChessBenchEnv must be created with enable_sapien_visuals=True to call render_sapien()")
        sapien = self._sapien
        spec = (int(width), int(height), float(fovy_deg))
        if self._sapien_cam is None or self._sapien_cam_spec != spec:
            if self._sapien_cam is not None:
                self._sapien_scene.remove_camera(self._sapien_cam)
            fovy_rad = float(np.deg2rad(fovy_deg))
            self._sapien_cam = self._sapien_scene.add_camera(
                name="physx_broadcast",
                width=int(width),
                height=int(height),
                fovy=fovy_rad,
                near=0.05,
                far=10.0,
            )
            self._sapien_cam_spec = spec

        # SAPIEN camera looks along +X, with +Y left and +Z up
        eye_v = np.asarray(eye, dtype=np.float64)
        tgt_v = np.asarray(target, dtype=np.float64)
        fwd = tgt_v - eye_v
        fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        left = np.cross(up_ref, fwd)
        left = left / max(1e-9, float(np.linalg.norm(left)))
        up = np.cross(fwd, left)
        rot = np.stack([fwd, left, up], axis=1)
        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = rot
        mat4[:3, 3] = eye_v
        self._sapien_cam.set_local_pose(sapien.Pose(mat4))

        self._sapien_scene.update_render()
        self._sapien_cam.take_picture()
        rgba = self._sapien_cam.get_picture("Color")
        rgb = np.clip(rgba[:, :, :3], 0.0, 1.0)
        return (rgb * 255.0 + 0.5).astype(np.uint8)

    def close(self) -> None:
        self._sapien_cam = None
        self._sapien_cam_spec = None
        self._sapien_pieces = []
        self._sapien_robots = {}
        self._sapien_robot_arm_joints = {}
        self._sapien_robot_grip_joints = {}
        self._sapien_robot_q_order = {}
        self._sapien_clock_arts = {}
        self._sapien_clock_joints = {}
        self._sapien_scene = None
        super().close()
