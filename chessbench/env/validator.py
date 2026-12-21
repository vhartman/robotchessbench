"""Continuous-to-discrete physical chess board validator (FIDE displacement & legal move check)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from chessbench.chess_core import ChessState, square_name
from chessbench.chess_core.rules import make_piece_char
from chessbench.config import BoardConfig, Color, PieceType
from chessbench.scene import BoardGeometry, PieceInstance
from .types import PieceStateObs, TurnValidationResult


class PhysicalBoardValidator:
    """Inspects MuJoCo 3D piece rigid bodies and validates FIDE turn completion."""

    def __init__(
        self,
        model: mujoco.MjModel,
        geometry: BoardGeometry,
        board_cfg: BoardConfig,
        pieces: List[PieceInstance],
    ) -> None:
        self.model = model
        self.geometry = geometry
        self.board_cfg = board_cfg
        self.pieces = pieces
        self._body_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, p.body_name)
            for p in pieces
        ]
        self._jnt_qpos_adrs = [
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
            for p in pieces
        ]
        self._jnt_dof_adrs = [
            model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, p.joint_name)]
            for p in pieces
        ]

    def extract_piece_states(self, data: mujoco.MjData) -> Tuple[PieceStateObs, ...]:
        max_offset = self.board_cfg.square_tolerance_ratio * self.board_cfg.square_size
        max_tilt = self.board_cfg.max_tilt_rad
        board_top_z = self.geometry.board_top_z
        geom = self.geometry
        qpos_arr = data.qpos
        qvel_arr = data.qvel
        xmat_arr = data.xmat
        out: List[PieceStateObs] = []

        for idx, p in enumerate(self.pieces):
            bid = self._body_ids[idx]
            qadr = self._jnt_qpos_adrs[idx]
            dadr = self._jnt_dof_adrs[idx]

            pos = qpos_arr[qadr : qadr + 3].copy()
            quat = qpos_arr[qadr + 3 : qadr + 7].copy()
            lin_vel = qvel_arr[dadr : dadr + 3].copy()

            # Body rotation matrix column 2 is piece's local +Z axis in world frame (`xmat[bid]` is flat 9-vec)
            xm = xmat_arr[bid]
            z_up = float(xm[8])
            if z_up > 1.0:
                z_up = 1.0
            elif z_up < -1.0:
                z_up = -1.0
            tilt_rad = math.acos(z_up)
            is_upright = tilt_rad <= max_tilt

            px_f = float(pos[0])
            py_f = float(pos[1])
            pz_f = float(pos[2])
            is_off_board = geom.is_in_offboard_zone(px_f, py_f)
            raw_sq, sq_offset = geom.xy_to_square(px_f, py_f)

            # Piece rests on a valid board square only if within tolerance, near board_top_z, and upright
            dz = pz_f - board_top_z
            if (raw_sq is not None) and (sq_offset <= max_offset) and is_upright and (-0.025 < dz < 0.025):
                valid_sq = raw_sq
            else:
                valid_sq = None

            dims = p.dimensions
            gh = dims.grasp_height_offset
            grasp_pos = np.array(
                [px_f + float(xm[2]) * gh, py_f + float(xm[5]) * gh, pz_f + float(xm[8]) * gh],
                dtype=np.float64,
            )

            out.append(
                PieceStateObs(
                    body_name=p.body_name,
                    color=p.color,
                    piece_type=p.current_type,
                    pos=pos,
                    grasp_pos=grasp_pos,
                    height=dims.height,
                    radius=dims.radius,
                    quat=quat,
                    lin_vel=lin_vel,
                    tilt_rad=tilt_rad,
                    is_upright=is_upright,
                    is_off_board=is_off_board,
                    square=valid_sq,
                    square_offset_m=sq_offset,
                    crown_radius=dims.effective_crown_radius,
                    waist_radius=dims.effective_waist_radius,
                    asymmetric_snout=dims.asymmetric_snout,
                )
            )
        return tuple(out)

    def summarize_grid(
        self,
        piece_states: Tuple[PieceStateObs, ...],
    ) -> Tuple[Tuple[Optional[str], ...], Tuple[str, ...], List[str]]:
        """Map continuous piece poses to `(observed_grid_64, displaced_piece_names, errors)`."""
        grid: List[Optional[str]] = [None] * 64
        occupant_name: Dict[int, str] = {}
        displaced: List[str] = []
        errors: List[str] = []
        max_vel_sq = self.board_cfg.max_velocity_mps * self.board_cfg.max_velocity_mps

        for ps in piece_states:
            if ps.is_off_board:
                # Off-board captured pieces don't need to be centered on squares, just off the playing grid
                continue

            # Piece is on (or near/above) the 8x8 playing board!
            if not ps.is_upright:
                displaced.append(ps.body_name)
                errors.append(f"{ps.body_name} is knocked over (tilt={math.degrees(ps.tilt_rad):.1f} deg)")
                continue

            lv = ps.lin_vel
            spd_sq = float(lv[0]) * float(lv[0]) + float(lv[1]) * float(lv[1]) + float(lv[2]) * float(lv[2])
            if spd_sq > max_vel_sq:
                displaced.append(ps.body_name)
                errors.append(f"{ps.body_name} is still moving ({math.sqrt(spd_sq):.2f} m/s)")
                continue

            if ps.square is None:
                displaced.append(ps.body_name)
                errors.append(f"{ps.body_name} is between squares / misaligned or held in air")
                continue

            if grid[ps.square] is not None:
                displaced.append(ps.body_name)
                errors.append(
                    f"Two pieces ({occupant_name[ps.square]} and {ps.body_name}) occupy {square_name(ps.square)}"
                )
                continue

            grid[ps.square] = make_piece_char(ps.color, ps.piece_type)
            occupant_name[ps.square] = ps.body_name

        return tuple(grid), tuple(displaced), errors

    def validate_turn_completion(
        self,
        data: mujoco.MjData,
        chess_state: ChessState,
        robot_near_board_check: Optional[str] = None,
    ) -> TurnValidationResult:
        """Check if pressing the chess clock right now completes a legal FIDE move."""
        if robot_near_board_check is not None:
            return TurnValidationResult(
                is_valid=False,
                error_reason=robot_near_board_check,
            )

        piece_states = self.extract_piece_states(data)
        grid, displaced, errors = self.summarize_grid(piece_states)

        if errors:
            return TurnValidationResult(
                is_valid=False,
                observed_grid=grid,
                displaced_pieces=displaced,
                error_reason="Physical board disorder (must restore pieces on your time): " + "; ".join(errors[:3]),
            )

        if list(grid) == chess_state.board:
            return TurnValidationResult(
                is_valid=False,
                observed_grid=grid,
                displaced_pieces=displaced,
                error_reason="No move made yet (board matches turn-start position)",
            )

        matched = chess_state.match_observed_grid(list(grid))
        if matched is None:
            return TurnValidationResult(
                is_valid=False,
                observed_grid=grid,
                displaced_pieces=displaced,
                error_reason="Observed board does not match any legal chess move",
            )

        return TurnValidationResult(
            is_valid=True,
            matched_move=matched,
            observed_grid=grid,
            displaced_pieces=(),
            error_reason=None,
        )
