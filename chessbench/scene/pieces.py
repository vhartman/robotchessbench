"""Modular piece sets for ChessBench (cylinder, box, sculpted primitives, and 3D meshes)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

from chessbench.config import BoardConfig, Color, PieceType
from .staunton_meshes import (
    decompose_mesh_to_convex_hulls,
    ensure_staunton_convex_hulls,
    ensure_staunton_meshes,
    inspect_mesh_dimensions,
)


@dataclass(frozen=True)
class PieceDimensions:
    """Nominal & grasp-specific dimensions of a piece (meters, kg) used for grasping & validation."""

    radius: float
    height: float
    grasp_height_offset: float  # Recommended grasp Z above piece base
    mass: float
    crown_radius: float = 0.0   # Upper crown/snout overhang radius (0.0 => same as `radius`)
    waist_radius: float = 0.0   # Actual pinch half-width at `grasp_height_offset` (0.0 => same as `radius`)
    asymmetric_snout: bool = False  # True when local +X has an asymmetric overhang (3D Knight snout)

    @property
    def effective_crown_radius(self) -> float:
        return self.crown_radius if self.crown_radius > 0.0 else self.radius

    @property
    def effective_waist_radius(self) -> float:
        return self.waist_radius if self.waist_radius > 0.0 else self.radius


_BASE_DIMS: Dict[PieceType, PieceDimensions] = {
    PieceType.PAWN: PieceDimensions(radius=0.0100, height=0.036, grasp_height_offset=0.020, mass=0.024),
    PieceType.ROOK: PieceDimensions(radius=0.0110, height=0.044, grasp_height_offset=0.024, mass=0.032),
    PieceType.KNIGHT: PieceDimensions(radius=0.0108, height=0.047, grasp_height_offset=0.025, mass=0.030),
    PieceType.BISHOP: PieceDimensions(radius=0.0108, height=0.051, grasp_height_offset=0.027, mass=0.031),
    PieceType.QUEEN: PieceDimensions(radius=0.0115, height=0.058, grasp_height_offset=0.031, mass=0.036),
    PieceType.KING: PieceDimensions(radius=0.0120, height=0.064, grasp_height_offset=0.034, mass=0.040),
}

_WHITE_RGBA = "0.93 0.90 0.82 1.0"
_BLACK_RGBA = "0.18 0.19 0.22 1.0"

# Distinct visual accent colors per piece type on top cap (non-colliding!) so vision/VLA
# policies can distinguish piece types even with simple cylinder or box collision primitives.
_ACCENT_RGB: Dict[PieceType, Tuple[str, str]] = {
    PieceType.PAWN: ("0.85 0.82 0.74 1.0", "0.26 0.27 0.30 1.0"),
    PieceType.ROOK: ("0.30 0.55 0.85 1.0", "0.25 0.48 0.78 1.0"),
    PieceType.KNIGHT: ("0.30 0.75 0.45 1.0", "0.22 0.65 0.36 1.0"),
    PieceType.BISHOP: ("0.75 0.42 0.85 1.0", "0.65 0.32 0.75 1.0"),
    PieceType.QUEEN: ("0.92 0.32 0.35 1.0", "0.85 0.25 0.28 1.0"),
    PieceType.KING: ("0.95 0.78 0.18 1.0", "0.90 0.72 0.12 1.0"),
}


class PieceSet(ABC):
    """Abstract factory generating MJCF assets and piece bodies."""

    def __init__(self, board_cfg: BoardConfig) -> None:
        self.board_cfg = board_cfg
        self.scale = board_cfg.piece_scale

    def get_dimensions(self, ptype: PieceType) -> PieceDimensions:
        d = _BASE_DIMS[ptype]
        s = self.scale
        return PieceDimensions(
            radius=d.radius * s,
            height=d.height * s,
            grasp_height_offset=d.grasp_height_offset * s,
            mass=d.mass * (s ** 3),
            crown_radius=d.effective_crown_radius * s,
            waist_radius=d.effective_waist_radius * s,
            asymmetric_snout=d.asymmetric_snout,
        )

    def add_assets(self, asset_el: ET.Element) -> None:
        """Add any `<mesh>` or `<material>` tags required by this piece set."""
        pass

    @abstractmethod
    def build_piece_body(
        self,
        parent_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        pos_xyz: Tuple[float, float, float],
    ) -> ET.Element:
        """Attach a `<body name=body_name>` with `<freejoint/>` and geoms.

        Convention: body origin `(0, 0, 0)` in body frame is at the **bottom base**
        of the piece (so resting on a board of height `z_top` places body at `z = z_top`).
        """

    def _add_visual_emblem(
        self,
        body_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        dims: PieceDimensions,
    ) -> None:
        """Optional non-colliding crown marker (disabled by default for realistic dot-free vision)."""
        if not self.board_cfg.show_piece_emblems:
            return
        accent = _ACCENT_RGB[ptype][0 if color == Color.WHITE else 1]
        r = dims.radius
        h = dims.height
        if ptype == PieceType.PAWN:
            ET.SubElement(
                body_el,
                "geom",
                name=f"{body_name}_emblem",
                type="sphere",
                pos=f"0 0 {h + 0.002 * self.scale:.5f}",
                size=f"{r * 0.42:.5f}",
                rgba=accent,
                contype="0",
                conaffinity="0",
                mass="0",
            )
        elif ptype == PieceType.KING:
            ET.SubElement(
                body_el,
                "geom",
                name=f"{body_name}_emblem",
                type="box",
                pos=f"0 0 {h + 0.003 * self.scale:.5f}",
                size=f"{r * 0.48:.5f} {r * 0.18:.5f} {0.003 * self.scale:.5f}",
                rgba=accent,
                contype="0",
                conaffinity="0",
                mass="0",
            )
        else:
            ET.SubElement(
                body_el,
                "geom",
                name=f"{body_name}_emblem",
                type="cylinder",
                pos=f"0 0 {h + 0.0012 * self.scale:.5f}",
                size=f"{r * 0.62:.5f} {0.0012 * self.scale:.5f}",
                rgba=accent,
                contype="0",
                conaffinity="0",
                mass="0",
            )


class CylinderPieceSet(PieceSet):
    """Simple high-friction cylindrical pieces (varying height & radius per piece type)."""

    def build_piece_body(
        self,
        parent_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        pos_xyz: Tuple[float, float, float],
    ) -> ET.Element:
        dims = self.get_dimensions(ptype)
        rgba = _WHITE_RGBA if color == Color.WHITE else _BLACK_RGBA
        body = ET.SubElement(
            parent_el,
            "body",
            name=body_name,
            pos=f"{pos_xyz[0]:.5f} {pos_xyz[1]:.5f} {pos_xyz[2]:.5f}",
        )
        ET.SubElement(body, "freejoint", name=f"{body_name}_joint")
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_col",
            type="cylinder",
            pos=f"0 0 {dims.height * 0.5:.5f}",
            size=f"{dims.radius:.5f} {dims.height * 0.5:.5f}",
            mass=f"{dims.mass * 0.996:.5f}",
            rgba=rgba,
            condim="4",
            friction="1.3 0.025 0.01",
            solref="0.008 1.2",
            solimp="0.95 0.99 0.001",
        )
        # Coaxial internal barrel capsule (group 3, recessed 0.65 mm inside flat end-caps so upright pieces
        # rest 100% cleanly on the multi-point flat cylinder disk with zero chatter, while fallen horizontal
        # pieces use exact Capsule-Box line contact instead of sinking into the board).
        cap_r = max(0.001, dims.radius - 0.00025)
        cap_z0 = min(dims.height * 0.45, cap_r + 0.00065)
        cap_z1 = max(dims.height * 0.55, dims.height - cap_r - 0.00065)
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_barrel_col",
            type="capsule",
            fromto=f"0 0 {cap_z0:.5f} 0 0 {cap_z1:.5f}",
            size=f"{cap_r:.5f}",
            mass=f"{dims.mass * 0.004:.5f}",
            group="3",
            rgba="0 0 0 0",
            condim="4",
            friction="1.3 0.025 0.01",
            solref="0.008 1.2",
            solimp="0.95 0.99 0.001",
        )
        self._add_visual_emblem(body, body_name, color, ptype, dims)
        return body


class BoxPieceSet(PieceSet):
    """Simple high-friction box/cuboid pieces."""

    def build_piece_body(
        self,
        parent_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        pos_xyz: Tuple[float, float, float],
    ) -> ET.Element:
        dims = self.get_dimensions(ptype)
        rgba = _WHITE_RGBA if color == Color.WHITE else _BLACK_RGBA
        half_w = dims.radius * 0.88
        body = ET.SubElement(
            parent_el,
            "body",
            name=body_name,
            pos=f"{pos_xyz[0]:.5f} {pos_xyz[1]:.5f} {pos_xyz[2]:.5f}",
        )
        ET.SubElement(body, "freejoint", name=f"{body_name}_joint")
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_col",
            type="box",
            pos=f"0 0 {dims.height * 0.5:.5f}",
            size=f"{half_w:.5f} {half_w:.5f} {dims.height * 0.5:.5f}",
            mass=f"{dims.mass:.5f}",
            rgba=rgba,
            condim="4",
            friction="1.3 0.025 0.01",
            solref="0.006 1.1",
            solimp="0.95 0.99 0.001",
        )
        self._add_visual_emblem(body, body_name, color, ptype, dims)
        return body


class SculptedPieceSet(PieceSet):
    """Multi-geom Staunton-inspired pieces (heavy base + slimmer stem + collar/head) for harder grasping."""

    def build_piece_body(
        self,
        parent_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        pos_xyz: Tuple[float, float, float],
    ) -> ET.Element:
        dims = self.get_dimensions(ptype)
        rgba = _WHITE_RGBA if color == Color.WHITE else _BLACK_RGBA
        body = ET.SubElement(
            parent_el,
            "body",
            name=body_name,
            pos=f"{pos_xyz[0]:.5f} {pos_xyz[1]:.5f} {pos_xyz[2]:.5f}",
        )
        ET.SubElement(body, "freejoint", name=f"{body_name}_joint")

        base_h = dims.height * 0.24
        stem_h = dims.height * 0.52
        head_h = dims.height * 0.24

        # Heavy wide base (lowers CoM for realistic stability, harder if grasped off-center)
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_base",
            type="cylinder",
            pos=f"0 0 {base_h * 0.5:.5f}",
            size=f"{dims.radius * 1.12:.5f} {base_h * 0.5:.5f}",
            mass=f"{dims.mass * 0.55:.5f}",
            rgba=rgba,
            condim="4",
            friction="1.2 0.025 0.01",
            solref="0.008 1.2",
            solimp="0.95 0.99 0.001",
        )
        # Slimmer waist stem + internal barrel capsule for clean horizontal box contact
        stem_r = dims.radius * 0.72
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_col",
            type="cylinder",
            pos=f"0 0 {base_h + stem_h * 0.5:.5f}",
            size=f"{stem_r:.5f} {stem_h * 0.5:.5f}",
            mass=f"{dims.mass * 0.296:.5f}",
            rgba=rgba,
            condim="4",
            friction="1.2 0.025 0.01",
            solref="0.008 1.2",
            solimp="0.95 0.99 0.001",
        )
        s_r = max(0.001, stem_r - 0.00025)
        s_z0 = base_h + min(stem_h * 0.45, s_r + 0.00065)
        s_z1 = base_h + max(stem_h * 0.55, stem_h - s_r - 0.00065)
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_barrel_col",
            type="capsule",
            fromto=f"0 0 {s_z0:.5f} 0 0 {s_z1:.5f}",
            size=f"{s_r:.5f}",
            mass=f"{dims.mass * 0.004:.5f}",
            group="3",
            rgba="0 0 0 0",
            condim="4",
            friction="1.2 0.025 0.01",
            solref="0.008 1.2",
            solimp="0.95 0.99 0.001",
        )
        # Top head/collar
        head_type = "sphere" if ptype in (PieceType.PAWN, PieceType.BISHOP) else "cylinder"
        head_size = (
            f"{dims.radius * 0.78:.5f}"
            if head_type == "sphere"
            else f"{dims.radius * 0.88:.5f} {head_h * 0.5:.5f}"
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_head",
            type=head_type,
            pos=f"0 0 {base_h + stem_h + head_h * 0.5:.5f}",
            size=head_size,
            mass=f"{dims.mass * 0.15:.5f}",
            rgba=rgba,
            condim="4",
            friction="1.2 0.025 0.01",
            solref="0.006 1.1",
            solimp="0.95 0.99 0.001",
        )
        self._add_visual_emblem(body, body_name, color, ptype, dims)
        return body


class MeshPieceSet(PieceSet):
    """Extensible 3D mesh piece loader (loads STL/OBJ files per piece type from `board_cfg.mesh_dir`).

    Expected filenames in `mesh_dir`: `pawn.stl` (or `.obj`), `knight.stl`, `bishop.stl`,
    `rook.stl`, `queen.stl`, `king.stl`. Optional collision submeshes `pawn_col.stl`, etc.
    """

    _NAMES = {
        PieceType.PAWN: "pawn",
        PieceType.KNIGHT: "knight",
        PieceType.BISHOP: "bishop",
        PieceType.ROOK: "rook",
        PieceType.QUEEN: "queen",
        PieceType.KING: "king",
    }

    def __init__(self, board_cfg: BoardConfig) -> None:
        super().__init__(board_cfg)
        if not board_cfg.mesh_dir:
            raise ValueError("BoardConfig.mesh_dir must be provided when piece_style='mesh'")
        self.mesh_dir = os.path.abspath(board_cfg.mesh_dir)
        self._auto_dims_cache: Dict[PieceType, PieceDimensions] = {}
        self._hull_paths: Dict[PieceType, List[str]] = {}

    def _resolve_file(self, stem: str) -> Optional[str]:
        for ext in (".stl", ".obj", ".STL", ".OBJ"):
            candidate = os.path.join(self.mesh_dir, stem + ext)
            if os.path.isfile(candidate):
                return candidate
        return None

    def get_dimensions(self, ptype: PieceType) -> PieceDimensions:
        if ptype in self._auto_dims_cache:
            return self._auto_dims_cache[ptype]
        base = super().get_dimensions(ptype)
        vis_path = self._resolve_file(self._NAMES[ptype])
        if vis_path is not None:
            try:
                m = inspect_mesh_dimensions(vis_path, scale=self.scale)
                dims = PieceDimensions(
                    radius=float(m["radius"]),
                    height=float(m["height"]),
                    grasp_height_offset=float(m["grasp_height_offset"]),
                    mass=base.mass,
                    crown_radius=float(m["crown_radius"]),
                    waist_radius=float(m["waist_radius"]),
                    asymmetric_snout=bool(m["asymmetric_snout"] > 0.5),
                )
                self._auto_dims_cache[ptype] = dims
                return dims
            except Exception:
                pass
        self._auto_dims_cache[ptype] = base
        return base

    def add_assets(self, asset_el: ET.Element) -> None:
        s = f"{self.scale:.5f} {self.scale:.5f} {self.scale:.5f}"
        cache_dir = os.path.join(self.mesh_dir, ".vhacd_cache")
        for ptype, stem in self._NAMES.items():
            vis_path = self._resolve_file(stem)
            if vis_path is None:
                raise FileNotFoundError(
                    f"Missing mesh file for {ptype.name} ({stem}.stl/.obj) in {self.mesh_dir}"
                )
            ET.SubElement(asset_el, "mesh", name=f"piece_mesh_{stem}", file=vis_path, scale=s)
            col_path = self._resolve_file(f"{stem}_col") or vis_path
            if self.board_cfg.use_convex_mesh_collisions:
                hulls = decompose_mesh_to_convex_hulls(
                    col_path, cache_dir=cache_dir, stem=stem, base_clearance_z=0.0012
                )
                self._hull_paths[ptype] = hulls
                for idx_h, hp in enumerate(hulls):
                    ET.SubElement(asset_el, "mesh", name=f"piece_col_{stem}_{idx_h}", file=hp, scale=s)
            else:
                self._hull_paths[ptype] = []
                ET.SubElement(asset_el, "mesh", name=f"piece_col_{stem}", file=col_path, scale=s)

    def build_piece_body(
        self,
        parent_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        pos_xyz: Tuple[float, float, float],
    ) -> ET.Element:
        dims = self.get_dimensions(ptype)
        stem = self._NAMES[ptype]
        rgba = _WHITE_RGBA if color == Color.WHITE else _BLACK_RGBA
        body = ET.SubElement(
            parent_el,
            "body",
            name=body_name,
            pos=f"{pos_xyz[0]:.5f} {pos_xyz[1]:.5f} {pos_xyz[2]:.5f}",
        )
        ET.SubElement(body, "freejoint", name=f"{body_name}_joint")
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_vis",
            type="mesh",
            mesh=f"piece_mesh_{stem}",
            rgba=rgba,
            contype="0",
            conaffinity="0",
            mass="0",
        )
        hulls = self._hull_paths.get(ptype, [])
        if hulls:
            # Precision weighted flat pedestal disk (`z = 0..0.008 m`) + V-HACD multi-convex hulls!
            base_h = min(0.009 * self.scale, 0.25 * dims.height)
            ET.SubElement(
                body,
                "geom",
                name=f"{body_name}_base_col",
                type="cylinder",
                pos=f"0 0 {0.5 * base_h:.5f}",
                size=f"{dims.radius * 0.96:.5f} {0.5 * base_h:.5f}",
                rgba="0 0 0 0",
                group="3",
                mass=f"{dims.mass * 0.55:.5f}",
                condim="4",
                friction="1.45 0.030 0.012",
                solref="0.008 1.2",
                solimp="0.95 0.99 0.001",
            )
            hull_mass = (dims.mass * 0.45) / max(1, len(hulls))
            for idx_h in range(len(hulls)):
                ET.SubElement(
                    body,
                    "geom",
                    name=f"{body_name}_col_{idx_h}",
                    type="mesh",
                    mesh=f"piece_col_{stem}_{idx_h}",
                    rgba="0 0 0 0",
                    group="3",
                    mass=f"{hull_mass:.5f}",
                    condim="4",
                    friction="1.45 0.030 0.012",
                    solref="0.008 1.2",
                    solimp="0.95 0.99 0.001",
                )
        else:
            ET.SubElement(
                body,
                "geom",
                name=f"{body_name}_col",
                type="mesh",
                mesh=f"piece_col_{stem}",
                rgba=rgba,
                group="3",
                mass=f"{dims.mass:.5f}",
                condim="4",
                friction="1.45 0.030 0.012",
                solref="0.008 1.2",
                solimp="0.95 0.99 0.001",
            )
        return body


class StauntonPieceSet(PieceSet):
    """Realistic 3D tournament Staunton chess set (`'staunton'`) requiring real-world 6-DOF grasping:

    - Procedurally generated watertight 3D `.stl` visual meshes (`staunton_meshes.py`).
    - Multi-convex physical collision geometry (`group='3'`) with:
        * **King (`K`)**: Wide flared imperial crown (`r = 14.6 mm`) + 3D orthogonal cross finial (`±6.8 mm` crossbar
          up to `z = 68 mm`) overhanging a slender sculpted waist (`r = 7.3 mm`).
        * **Queen (`Q`)**: Wide flared coronet crown (`r = 14.3 mm`) + finial ball overhanging a slender `6.8 mm` waist.
        * **Knight (`N`)**: Asymmetric 3D horse head with flat cheeks (`±6.6 mm` along local `±Y`), arched mane, and
          forward-overhanging tapered horse snout (`+15.4 mm` along local `+X` at `z = 33..40 mm`)!
        * **Rook (`R`)**: 4 crenellated castle battlements (`r = 12.6 mm`) around a hollow parapet above an `8.4 mm` shaft.
        * **Bishop (`B`)**: Pointed mitre + sharp neck collar (`r = 11.2 mm`) above a `6.5 mm` waist.
        * **Pawn (`P`)**: Weighted pedestal, slender `5.6 mm` stem, `9.1 mm` collar ring, and `7.6 mm` spherical finial.
    """

    _STAUNTON_DIMS: Dict[PieceType, PieceDimensions] = {
        PieceType.PAWN: PieceDimensions(
            radius=0.0118, height=0.038, grasp_height_offset=0.0225, mass=0.026,
            crown_radius=0.0092, waist_radius=0.0076, asymmetric_snout=False,
        ),
        PieceType.ROOK: PieceDimensions(
            radius=0.0130, height=0.046, grasp_height_offset=0.023, mass=0.036,
            crown_radius=0.0128, waist_radius=0.0085, asymmetric_snout=False,
        ),
        PieceType.KNIGHT: PieceDimensions(
            radius=0.0128, height=0.051, grasp_height_offset=0.027, mass=0.034,
            crown_radius=0.0154, waist_radius=0.0066, asymmetric_snout=True,
        ),
        PieceType.BISHOP: PieceDimensions(
            radius=0.0128, height=0.054, grasp_height_offset=0.022, mass=0.034,
            crown_radius=0.0114, waist_radius=0.0066, asymmetric_snout=False,
        ),
        PieceType.QUEEN: PieceDimensions(
            radius=0.0138, height=0.062, grasp_height_offset=0.030, mass=0.042,
            crown_radius=0.0138, waist_radius=0.0069, asymmetric_snout=False,
        ),
        PieceType.KING: PieceDimensions(
            radius=0.0142, height=0.068, grasp_height_offset=0.032, mass=0.046,
            crown_radius=0.0139, waist_radius=0.0074, asymmetric_snout=False,
        ),
    }

    _MESH_STEMS = {
        PieceType.PAWN: "pawn",
        PieceType.ROOK: "rook",
        PieceType.KNIGHT: "knight",
        PieceType.BISHOP: "bishop",
        PieceType.QUEEN: "queen",
        PieceType.KING: "king",
    }

    def get_dimensions(self, ptype: PieceType) -> PieceDimensions:
        d = self._STAUNTON_DIMS[ptype]
        s = self.scale
        return PieceDimensions(
            radius=d.radius * s,
            height=d.height * s,
            grasp_height_offset=d.grasp_height_offset * s,
            mass=d.mass * (s ** 3),
            crown_radius=d.crown_radius * s,
            waist_radius=d.waist_radius * s,
            asymmetric_snout=d.asymmetric_snout,
        )

    def add_assets(self, asset_el: ET.Element) -> None:
        mdir = ensure_staunton_meshes()
        sc = f"{self.scale:.5f} {self.scale:.5f} {self.scale:.5f}"
        self._vhacd_hulls: Dict[str, List[str]] = (
            ensure_staunton_convex_hulls() if self.board_cfg.use_convex_mesh_collisions else {}
        )
        for ptype, stem in self._MESH_STEMS.items():
            ET.SubElement(
                asset_el,
                "mesh",
                name=f"staunton_mesh_{stem}",
                file=os.path.join(mdir, f"{stem}.stl"),
                scale=sc,
            )
            for idx_h, hp in enumerate(self._vhacd_hulls.get(stem, [])):
                ET.SubElement(
                    asset_el,
                    "mesh",
                    name=f"staunton_col_{stem}_{idx_h}",
                    file=hp,
                    scale=sc,
                )

    def build_piece_body(
        self,
        parent_el: ET.Element,
        body_name: str,
        color: Color,
        ptype: PieceType,
        pos_xyz: Tuple[float, float, float],
    ) -> ET.Element:
        dims = self.get_dimensions(ptype)
        s = self.scale
        rgba = _WHITE_RGBA if color == Color.WHITE else _BLACK_RGBA
        stem = self._MESH_STEMS[ptype]

        body = ET.SubElement(
            parent_el,
            "body",
            name=body_name,
            pos=f"{pos_xyz[0]:.5f} {pos_xyz[1]:.5f} {pos_xyz[2]:.5f}",
        )
        ET.SubElement(body, "freejoint", name=f"{body_name}_joint")

        # 3D sculpted Staunton visual mesh + subtle crown accent
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_vis",
            type="mesh",
            mesh=f"staunton_mesh_{stem}",
            rgba=rgba,
            contype="0",
            conaffinity="0",
            mass="0",
        )
        self._add_visual_emblem(body, body_name, color, ptype, dims)

        def _cgeom(suffix: str, gtype: str, mass_frac: float, **attrs: str) -> None:
            ET.SubElement(
                body,
                "geom",
                name=f"{body_name}_{suffix}",
                type=gtype,
                mass=f"{dims.mass * mass_frac:.5f}",
                group="3",
                rgba="0 0 0 0",
                condim="4",
                friction="1.45 0.030 0.012",
                solref="0.008 1.2",
                solimp="0.95 0.99 0.001",
                **attrs,
            )

        # Weighted flat circular pedestal base (triple-weighted tournament low CoM so pieces sit rock-solid!)
        base_h = 0.010 * s
        _cgeom(
            "base_col", "cylinder", 0.58 if ptype == PieceType.KNIGHT else 0.53,
            pos=f"0 0 {0.5 * base_h:.5f}",
            size=f"{dims.radius:.5f} {0.5 * base_h:.5f}",
        )
        # Internal horizontal-support sphere recessed 0.70 mm above z=0 (never touches board when upright,
        # while giving clean curved contact when picking horizontal fallen pieces off the flat table/board).
        r_bsph = min(dims.radius - 0.0003 * s, 0.48 * dims.height)
        _cgeom(
            "base_sph_col", "sphere", 0.02,
            pos=f"0 0 {r_bsph + 0.00070 * s:.5f}",
            size=f"{r_bsph:.5f}",
        )
        vhacd_list = getattr(self, "_vhacd_hulls", {}).get(stem, [])
        if self.board_cfg.use_convex_mesh_collisions and vhacd_list:
            # Real V-HACD multi-convex mesh collision hulls matching the sculpted Staunton v2 visual mesh!
            rem_frac = (0.40 if ptype == PieceType.KNIGHT else 0.45) / max(1, len(vhacd_list))
            for idx_h in range(len(vhacd_list)):
                _cgeom(f"hull_{idx_h}_col", "mesh", rem_frac, mesh=f"staunton_col_{stem}_{idx_h}")
            return body

        if ptype == PieceType.PAWN:
            _cgeom("stem_col", "capsule", 0.20, fromto=f"0 0 {0.010*s:.5f} 0 0 {0.025*s:.5f}", size=f"{0.0058*s:.5f}")
            _cgeom("collar_col", "cylinder", 0.08, pos=f"0 0 {0.0268*s:.5f}", size=f"{0.0091*s:.5f} {0.0012*s:.5f}")
            _cgeom("ball_col", "sphere", 0.16, pos=f"0 0 {0.0324*s:.5f}", size=f"{0.0076*s:.5f}")

        elif ptype == PieceType.ROOK:
            _cgeom("shaft_col", "cylinder", 0.24, pos=f"0 0 {0.0225*s:.5f}", size=f"{0.0085*s:.5f} {0.0115*s:.5f}")
            _cgeom("shaft_cap", "capsule", 0.02, fromto=f"0 0 {0.016*s:.5f} 0 0 {0.029*s:.5f}", size=f"{0.0084*s:.5f}")
            _cgeom("cornice_col", "cylinder", 0.10, pos=f"0 0 {0.0372*s:.5f}", size=f"{0.0126*s:.5f} {0.0022*s:.5f}")
            # 4 crenellated battlements around hollow center turret
            for idx_m, (mx, my, sx, sy) in enumerate([
                (0.0102, 0.0, 0.0024, 0.0044),
                (-0.0102, 0.0, 0.0024, 0.0044),
                (0.0, 0.0102, 0.0044, 0.0024),
                (0.0, -0.0102, 0.0044, 0.0024),
            ]):
                _cgeom(
                    f"merlon_{idx_m}_col", "box", 0.02,
                    pos=f"{mx*s:.5f} {my*s:.5f} {0.0428*s:.5f}",
                    size=f"{sx*s:.5f} {sy*s:.5f} {0.0032*s:.5f}",
                )

        elif ptype == PieceType.KNIGHT:
            # Flat-cheeked horse neck (`±6.5 mm` along local ±Y, `±8.2 mm` along local ±X)
            _cgeom(
                "cheeks_col", "box", 0.24,
                pos=f"{-0.0018*s:.5f} 0 {0.0265*s:.5f}",
                size=f"{0.0080*s:.5f} {0.0065*s:.5f} {0.0135*s:.5f}",
            )
            # Overhanging asymmetric horse snout jutting +15.2 mm forward along local +X!
            _cgeom(
                "snout_col", "capsule", 0.14,
                fromto=f"{0.0005*s:.5f} 0 {0.0390*s:.5f} {0.0132*s:.5f} 0 {0.0340*s:.5f}",
                size=f"{0.0040*s:.5f}",
            )
            # Pointed ears crown
            _cgeom(
                "ears_col", "box", 0.06,
                pos=f"{-0.0008*s:.5f} 0 {0.0468*s:.5f}",
                size=f"{0.0024*s:.5f} {0.0048*s:.5f} {0.0036*s:.5f}",
            )

        elif ptype == PieceType.BISHOP:
            _cgeom("waist_col", "cylinder", 0.20, pos=f"0 0 {0.0215*s:.5f}", size=f"{0.0066*s:.5f} {0.0105*s:.5f}")
            _cgeom("waist_cap", "capsule", 0.02, fromto=f"0 0 {0.015*s:.5f} 0 0 {0.028*s:.5f}", size=f"{0.0065*s:.5f}")
            _cgeom("collar_col", "cylinder", 0.08, pos=f"0 0 {0.0340*s:.5f}", size=f"{0.0112*s:.5f} {0.0012*s:.5f}")
            _cgeom("mitre_col", "sphere", 0.11, pos=f"0 0 {0.0425*s:.5f}", size=f"{0.0105*s:.5f}")
            _cgeom("tip_col", "sphere", 0.03, pos=f"0 0 {0.0518*s:.5f}", size=f"{0.0030*s:.5f}")

        elif ptype == PieceType.QUEEN:
            _cgeom("waist_col", "cylinder", 0.22, pos=f"0 0 {0.0275*s:.5f}", size=f"{0.0069*s:.5f} {0.0165*s:.5f}")
            _cgeom("waist_cap", "capsule", 0.02, fromto=f"0 0 {0.016*s:.5f} 0 0 {0.039*s:.5f}", size=f"{0.0068*s:.5f}")
            _cgeom("collar_col", "cylinder", 0.05, pos=f"0 0 {0.0450*s:.5f}", size=f"{0.0108*s:.5f} {0.0012*s:.5f}")
            # Flared overhanging coronet crown (`r = 14.3 mm > 2 * waist_r`!)
            _cgeom("coronet_col", "cylinder", 0.11, pos=f"0 0 {0.0538*s:.5f}", size=f"{0.0143*s:.5f} {0.0032*s:.5f}")
            _cgeom("coronet_sph", "sphere", 0.02, pos=f"0 0 {0.050*s:.5f}", size=f"{0.0141*s:.5f}")
            _cgeom("finial_col", "sphere", 0.02, pos=f"0 0 {0.0592*s:.5f}", size=f"{0.0043*s:.5f}")

        elif ptype == PieceType.KING:
            _cgeom("waist_col", "cylinder", 0.21, pos=f"0 0 {0.0290*s:.5f}", size=f"{0.0074*s:.5f} {0.0175*s:.5f}")
            _cgeom("waist_cap", "capsule", 0.02, fromto=f"0 0 {0.017*s:.5f} 0 0 {0.041*s:.5f}", size=f"{0.0073*s:.5f}")
            _cgeom("collar_col", "cylinder", 0.05, pos=f"0 0 {0.0470*s:.5f}", size=f"{0.0116*s:.5f} {0.0012*s:.5f}")
            # Flared overhanging imperial crown (`r = 14.6 mm`) + 3D orthogonal cross finial (`±6.8 mm` crossbar)!
            _cgeom("crown_col", "cylinder", 0.10, pos=f"0 0 {0.0552*s:.5f}", size=f"{0.0146*s:.5f} {0.0032*s:.5f}")
            _cgeom("crown_sph", "sphere", 0.02, pos=f"0 0 {0.052*s:.5f}", size=f"{0.0144*s:.5f}")
            _cgeom("cross_v_col", "box", 0.02, pos=f"0 0 {0.0633*s:.5f}", size=f"{0.0020*s:.5f} {0.0020*s:.5f} {0.0047*s:.5f}")
            _cgeom("cross_h_col", "box", 0.02, pos=f"0 0 {0.0642*s:.5f}", size=f"{0.0068*s:.5f} {0.0019*s:.5f} {0.0019*s:.5f}")

        return body


PIECE_SET_REGISTRY: Dict[str, type[PieceSet]] = {
    "cylinder": CylinderPieceSet,
    "box": BoxPieceSet,
    "sculpted": SculptedPieceSet,
    "staunton": StauntonPieceSet,
    "mesh": MeshPieceSet,
}


def register_piece_set(name: str, cls: type[PieceSet]) -> None:
    PIECE_SET_REGISTRY[name] = cls


def make_piece_set(board_cfg: BoardConfig) -> PieceSet:
    if board_cfg.piece_style not in PIECE_SET_REGISTRY:
        raise ValueError(
            f"Unknown piece_style {board_cfg.piece_style!r}. Available: {list(PIECE_SET_REGISTRY)}"
        )
    return PIECE_SET_REGISTRY[board_cfg.piece_style](board_cfg)
