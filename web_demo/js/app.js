/**
 * RobotChessBench Browser Demo — Faithful Apex (KUKA Agilus, GT) on Real MuJoCo WASM + Three.js.
 * Zero fake uprighting / zero teleport shortcuts on robot turns:
 *   - Real 6-DOF SE(3) wrist-pitch uprighting of knocked-over Staunton pieces
 *   - Real MuJoCo referee validation (rejects clock press & flashes red LED if any piece is still tilted or misplaced!)
 *   - Off-turn safe-zone pre-positioning
 *   - Human (White) vs. Physical Apex Agilus (Black), OR Apex Agilus vs. Apex Agilus bullet duel!
 */

import loadMujoco from '../lib/mujoco/mujoco.js';
import { ChessGame, WHITE, BLACK, sqName, searchBestMove, ELO_PRESETS } from './chess_engine.js';
import { ApexAgilusAgent } from './robot_controller.js';
import { MuJoCoThreeRenderer } from './mujoco_renderer.js';

const UNICODE_PIECES = {
  K: '♔\uFE0E', Q: '♕\uFE0E', R: '♖\uFE0E', B: '♗\uFE0E', N: '♘\uFE0E', P: '♙\uFE0E',
  k: '♚\uFE0E', q: '♛\uFE0E', r: '♜\uFE0E', b: '♝\uFE0E', n: '♞\uFE0E', p: '♟\uFE0E',
};

/**
 * Crisp high-contrast Staunton vector SVG pieces (cburnett-style silhouettes, 100% offline).
 * Solid ivory-white fill + bold dark outline for White; deep charcoal fill + silver inner detail for Black.
 */
function pieceSVG(ch) {
  if (!ch) return '';
  const isW = ch === ch.toUpperCase();
  const fill = isW ? '#ffffff' : '#1b1e24';
  const stroke = isW ? '#181a1f' : '#0b0d11';
  const detail = isW ? '#181a1f' : '#e5e7eb';
  const t = ch.toUpperCase();
  let body = '';

  if (t === 'P') {
    body = `
      <path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z"
        fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>
      ${!isW ? '<path d="M13 37.5h19" fill="none" stroke="' + detail + '" stroke-width="1.2" stroke-linecap="round"/>' : ''}`;
  } else if (t === 'R') {
    body = `
      <g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">
        <path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/>
        <path d="M34 14l-3 3H14l-3-3"/>
        <path d="M31 17v12.5H14V17"/>
        <path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/>
        <path d="M11 14h23" fill="none" stroke="${detail}" stroke-width="1.2"/>
        ${!isW ? '<path d="M14 17h17M14 29.5h17M12.5 32h20M11 36h23" fill="none" stroke="' + detail + '" stroke-width="1.15"/>' : ''}
      </g>`;
  } else if (t === 'N') {
    body = `
      <g stroke-linecap="round" stroke-linejoin="round">
        <path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" fill="${fill}" stroke="${stroke}" stroke-width="1.65"/>
        <path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.04-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.99-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.99 2.5-3c1 0 1 3 1 3" fill="${fill}" stroke="${stroke}" stroke-width="1.65"/>
        <circle cx="15" cy="15.5" r="1.25" fill="${detail}" stroke="none"/>
        <path d="M9.5 25.5a.9.9 0 1 1-1.3 0 .9.9 0 0 1 1.3 0z" fill="${detail}" stroke="none"/>
        <path d="M24.55 10.4l-.45 1.45.5.15c3.15 1 5.65 2.49 7.9 6.75S35.75 29.06 35.25 39l-.05.5h2.25l.05-.5c.5-10.06-.88-16.85-3.25-21.34-2.37-4.49-5.79-6.64-9.19-7.16l-.51-.1z" fill="${detail}" stroke="none" opacity="${isW ? '0.18' : '0.85'}"/>
        ${!isW ? '<path d="M15 36.5h22" fill="none" stroke="' + detail + '" stroke-width="1.15"/>' : ''}
      </g>`;
  } else if (t === 'B') {
    body = `
      <g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">
        <path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.35.49-2.32.47-3-.5 1.35-1.46 3-2 3-2z"/>
        <path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/>
        <circle cx="22.5" cy="8" r="2.5"/>
        <path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none" stroke="${detail}" stroke-width="1.5"/>
      </g>`;
  } else if (t === 'Q') {
    body = `
      <g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="6" cy="12" r="2.6"/>
        <circle cx="14" cy="9" r="2.6"/>
        <circle cx="22.5" cy="8" r="2.6"/>
        <circle cx="31" cy="9" r="2.6"/>
        <circle cx="39" cy="12" r="2.6"/>
        <path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/>
        <path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/>
        <path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none" stroke="${detail}" stroke-width="1.35"/>
        ${!isW ? '<path d="M11 38.5a35 35 1 0 0 23 0" fill="none" stroke="' + detail + '" stroke-width="1.2"/>' : ''}
      </g>`;
  } else if (t === 'K') {
    body = `
      <g fill="${fill}" stroke="${stroke}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">
        <path d="M22.5 11.63V6M20 8h5" fill="none" stroke="${stroke}" stroke-width="2.1"/>
        ${!isW ? '<path d="M22.5 11.63V6M20 8h5" fill="none" stroke="' + detail + '" stroke-width="1.0"/>' : ''}
        <path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/>
        <path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/>
        <path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none" stroke="${detail}" stroke-width="1.35"/>
      </g>`;
  }
  return `<svg class="piece-svg" viewBox="0 0 45 45" aria-hidden="true">${body}</svg>`;
}

const MAT_ORDER = ['Q', 'R', 'B', 'N', 'P'];
const MAT_VALUE = { Q: 9, R: 5, B: 3, N: 3, P: 1 };

const TIME_CONTROLS = {
  '30+0':   { base: 30,  inc: 0,  label: '30+0 Hyperbullet' },
  '60+1':   { base: 60,  inc: 1,  label: '60+1 Bullet' },
  '180+2':  { base: 180, inc: 2,  label: '3+2 Blitz' },
  '300+5':  { base: 300, inc: 5,  label: '5+5 Rapid' },
  '600+5':  { base: 600, inc: 5,  label: '10+5 Rapid' },
  '900+10': { base: 900, inc: 10, label: '15+10 Classical' },
};

class PieceTracker {
  constructor(mujoco, model, data, sceneMeta) {
    this.mujoco = mujoco;
    this.model = model;
    this.data = data;
    this.sceneMeta = sceneMeta;

    const OBJ_BODY = mujoco.mjtObj.mjOBJ_BODY.value;
    const OBJ_JOINT = mujoco.mjtObj.mjOBJ_JOINT.value;

    this.pieces = sceneMeta.pieces.map((p) => {
      const bodyId = mujoco.mj_name2id(model, OBJ_BODY, p.body_name);
      const jntId = mujoco.mj_name2id(model, OBJ_JOINT, p.joint_name);
      return {
        ...p,
        bodyId,
        jntId,
        qposAdr: model.jnt_qposadr[jntId],
        dofAdr: model.jnt_dofadr[jntId],
        currentSquare: p.initial_square,
        captured: false,
      };
    });
  }

  reset() {
    for (const p of this.pieces) {
      p.currentSquare = p.initial_square;
      p.captured = false;
    }
  }

  squareCenter(sq) {
    const f = sq & 7;
    const r = sq >> 3;
    const s = this.sceneMeta.square_size;
    return [(f - 3.5) * s, (r - 3.5) * s, this.sceneMeta.board_top_z];
  }

  getPieceAtSquare(sq) {
    return this.pieces.find((p) => !p.captured && p.currentSquare === sq) || null;
  }

  getLivePiecePos(p) {
    const off = p.bodyId * 3;
    return [this.data.xpos[off], this.data.xpos[off + 1], this.data.xpos[off + 2]];
  }

  getPiecePoseInfo(p) {
    const qOff = p.bodyId * 4;
    const qw = this.data.xquat[qOff];
    const qx = this.data.xquat[qOff + 1];
    const qy = this.data.xquat[qOff + 2];
    const qz = this.data.xquat[qOff + 3];
    // Local +Z axis (base -> crown) in world frame
    const zx = 2 * (qx * qz + qw * qy);
    const zy = 2 * (qy * qz - qw * qx);
    const zz = Math.max(-1, Math.min(1, 1 - 2 * (qx * qx + qy * qy)));
    const tiltRad = Math.acos(zz);
    const tiltDeg = (tiltRad * 180) / Math.PI;
    const axisAngle = Math.atan2(zy, zx);
    const linVelXY = [this.data.qvel[p.dofAdr], this.data.qvel[p.dofAdr + 1]];
    return { tiltRad, tiltDeg, axisW: [zx, zy, zz], axisAngle, linVelXY };
  }

  findDisorderedPieces(excludeBodyNames = []) {
    const ex = new Set(excludeBodyNames);
    const out = [];
    for (const p of this.pieces) {
      if (p.captured || p.currentSquare < 0 || ex.has(p.body_name)) continue;
      const pos = this.getLivePiecePos(p);
      const home = this.squareCenter(p.currentSquare);
      const info = this.getPiecePoseInfo(p);
      const drift = Math.hypot(pos[0] - home[0], pos[1] - home[1]);
      if (info.tiltDeg > 28 || drift > 0.024 || pos[2] < this.sceneMeta.board_top_z - 0.008) {
        out.push({ piece: p, pos, drift, ...info });
      }
    }
    return out;
  }

  /**
   * Real MuJoCo Referee check after a robot finishes executing `mv` and punches its clock!
   */
  verifyMovePhysically(mv) {
    const ex = [];
    if (mv.captured) {
      const capSq = mv.isEnPassant ? mv.epCaptureSq : mv.to;
      const cp = this.getPieceAtSquare(capSq);
      if (cp) {
        ex.push(cp.body_name);
        const cpos = this.getLivePiecePos(cp);
        if (Math.abs(cpos[0]) < 0.215 && Math.abs(cpos[1]) < 0.215) {
          return {
            ok: false,
            reason: `Referee: captured ${cp.initial_type} still on board — must clear to tray!`,
            moverIncomplete: true,
          };
        }
      }
    }
    const mover = this.getPieceAtSquare(mv.from);
    if (mover) ex.push(mover.body_name);
    if (mv.castle) {
      const rk = this.getPieceAtSquare(mv.rookFrom);
      if (rk) ex.push(rk.body_name);
    }

    // 1. Did any OTHER piece get knocked over or pushed off its square?
    const otherDisordered = this.findDisorderedPieces(ex);
    if (otherDisordered.length > 0) {
      const it = otherDisordered[0];
      return {
        ok: false,
        reason: `Referee: ${it.piece.initial_type} on ${sqName(it.piece.currentSquare)} tilted ${it.tiltDeg.toFixed(0)}° — must upright!`,
        disordered: otherDisordered,
      };
    }

    // 2. Did the moved piece actually land upright on `mv.to`?
    if (mover) {
      const pos = this.getLivePiecePos(mover);
      const dest = this.squareCenter(mv.to);
      const info = this.getPiecePoseInfo(mover);
      const dist = Math.hypot(pos[0] - dest[0], pos[1] - dest[1]);
      if (info.tiltDeg > 28 || dist > 0.024) {
        return {
          ok: false,
          reason: `Referee: ${mover.initial_type} did not settle upright on ${sqName(mv.to)} (err ${(dist * 1000).toFixed(0)}mm, tilt ${info.tiltDeg.toFixed(0)}°)`,
          moverIncomplete: true,
        };
      }
    }

    // 3. If castling, check rook landed on `mv.rookTo`
    if (mv.castle) {
      const rk = this.getPieceAtSquare(mv.rookFrom);
      if (rk) {
        const pos = this.getLivePiecePos(rk);
        const dest = this.squareCenter(mv.rookTo);
        const info = this.getPiecePoseInfo(rk);
        if (info.tiltDeg > 28 || Math.hypot(pos[0] - dest[0], pos[1] - dest[1]) > 0.024) {
          return { ok: false, reason: `Referee: castling rook not seated on ${sqName(mv.rookTo)}`, moverIncomplete: true };
        }
      }
    }
    return { ok: true };
  }

  /**
   * Apply a realistic physical knockover impulse in MuJoCo to an active standing piece!
   */
  knockPiece(targetSq = -1) {
    const candidates = this.pieces.filter((p) => {
      if (p.captured || p.currentSquare < 0) return false;
      const { tiltDeg } = this.getPiecePoseInfo(p);
      return tiltDeg < 22;
    });
    if (candidates.length === 0) return null;

    let chosen = null;
    if (targetSq >= 0) {
      chosen = candidates.find((p) => p.currentSquare === targetSq) || null;
    }
    if (!chosen) {
      candidates.sort((a, b) => {
        const da = Math.abs((a.currentSquare & 7) - 3.5) + Math.abs((a.currentSquare >> 3) - 3.5);
        const db = Math.abs((b.currentSquare & 7) - 3.5) + Math.abs((b.currentSquare >> 3) - 3.5);
        return da - db + (Math.random() - 0.5) * 3.0;
      });
      chosen = candidates[0];
    }

    // Tip the piece past its wide Staunton base balance point (24 deg) + clean angular kick
    // so heavy Kings, Queens, and Rooks reliably fall onto their side instead of rocking back upright!
    const angle = Math.random() * Math.PI * 2;
    const tiltAxisX = -Math.sin(angle);
    const tiltAxisY = Math.cos(angle);
    const halfTilt = (34.0 * Math.PI) / 360.0;
    const tw = Math.cos(halfTilt);
    const tx = tiltAxisX * Math.sin(halfTilt);
    const ty = tiltAxisY * Math.sin(halfTilt);

    const q = chosen.qposAdr;
    const qw = this.data.qpos[q + 3];
    const qx = this.data.qpos[q + 4];
    const qy = this.data.qpos[q + 5];
    const qz = this.data.qpos[q + 6];
    // Left-multiply world-frame tilt quaternion onto current orientation
    const nw = tw * qw - tx * qx - ty * qy;
    const nx = tw * qx + tx * qw + ty * qz;
    const ny = tw * qy - tx * qz + ty * qw;
    const nz = tw * qz + tx * qy - ty * qx;
    const nrm = Math.hypot(nw, nx, ny, nz) || 1.0;
    this.data.qpos[q + 2] += 0.008;
    this.data.qpos[q + 3] = nw / nrm;
    this.data.qpos[q + 4] = nx / nrm;
    this.data.qpos[q + 5] = ny / nrm;
    this.data.qpos[q + 6] = nz / nrm;

    const vLin = 0.28;
    const vAng = 26.0;
    const d = chosen.dofAdr;
    this.data.qvel[d + 0] = Math.cos(angle) * vLin;
    this.data.qvel[d + 1] = Math.sin(angle) * vLin;
    this.data.qvel[d + 2] = 0.12;
    this.data.qvel[d + 3] = tiltAxisX * vAng;
    this.data.qvel[d + 4] = tiltAxisY * vAng;
    this.data.qvel[d + 5] = (Math.random() - 0.5) * 3.0;
    this.mujoco.mj_forward(this.model, this.data);
    return chosen;
  }

  commitMoveLogical(mv) {
    if (mv.captured) {
      const capSq = mv.isEnPassant ? mv.epCaptureSq : mv.to;
      const capPiece = this.getPieceAtSquare(capSq);
      if (capPiece) {
        capPiece.captured = true;
        capPiece.currentSquare = -1;
      }
    }
    const mover = this.getPieceAtSquare(mv.from);
    if (mover) mover.currentSquare = mv.to;
    if (mv.castle) {
      const rook = this.getPieceAtSquare(mv.rookFrom);
      if (rook) rook.currentSquare = mv.rookTo;
    }
  }

  placePieceInstant(piece, xyz) {
    const q = piece.qposAdr;
    const d = piece.dofAdr;
    this.data.qpos[q + 0] = xyz[0];
    this.data.qpos[q + 1] = xyz[1];
    this.data.qpos[q + 2] = xyz[2] + 0.0005;
    this.data.qpos[q + 3] = 1.0;
    this.data.qpos[q + 4] = 0.0;
    this.data.qpos[q + 5] = 0.0;
    this.data.qpos[q + 6] = 0.0;
    for (let i = 0; i < 6; i++) this.data.qvel[d + i] = 0.0;
  }

  applyMoveInstant(mv, captureSlots, captureIndexRef) {
    if (mv.captured) {
      const capSq = mv.isEnPassant ? mv.epCaptureSq : mv.to;
      const capPiece = this.getPieceAtSquare(capSq);
      if (capPiece) {
        const slot = captureSlots[captureIndexRef.count % captureSlots.length];
        captureIndexRef.count++;
        this.placePieceInstant(capPiece, slot);
        capPiece.captured = true;
        capPiece.currentSquare = -1;
      }
    }
    const mover = this.getPieceAtSquare(mv.from);
    if (mover) {
      this.placePieceInstant(mover, this.squareCenter(mv.to));
      mover.currentSquare = mv.to;
    }
    if (mv.castle) {
      const rook = this.getPieceAtSquare(mv.rookFrom);
      if (rook) {
        this.placePieceInstant(rook, this.squareCenter(mv.rookTo));
        rook.currentSquare = mv.rookTo;
      }
    }
    this.mujoco.mj_forward(this.model, this.data);
  }
}

class DemoApp {
  constructor() {
    this.els = {
      viewport: document.getElementById('viewport'),
      loadingOverlay: document.getElementById('loading-overlay'),
      loadingStatus: document.getElementById('loading-status'),
      clockWhite: document.getElementById('clock-white'),
      clockBlack: document.getElementById('clock-black'),
      cardWhite: document.getElementById('card-white'),
      cardBlack: document.getElementById('card-black'),
      statusWhite: document.getElementById('status-white'),
      statusBlack: document.getElementById('status-black'),
      matWhite: document.getElementById('mat-white'),
      matBlack: document.getElementById('mat-black'),
      roleWhite: document.getElementById('role-white'),
      roleBlack: document.getElementById('role-black'),
      banner: document.getElementById('game-banner'),
      modeSelect: document.getElementById('mode-select'),
      tcSelect: document.getElementById('tc-select'),
      speedSelect: document.getElementById('speed-select'),
      eloBlackSelect: document.getElementById('elo-black-select'),
      eloWhiteSelect: document.getElementById('elo-white-select'),
      eloBlackGroup: document.getElementById('elo-black-group'),
      eloWhiteGroup: document.getElementById('elo-white-group'),
      eloBlackLabel: document.getElementById('elo-black-label'),
      humanUntimedCheck: document.getElementById('human-untimed'),
      humanUntimedRow: document.getElementById('human-untimed-row'),
      humanRobotCheck: document.getElementById('human-robot-exec'),
      humanRobotRow: document.getElementById('human-robot-row'),
      humanRobotLabel: document.getElementById('human-robot-label'),
      btnKnock: document.getElementById('btn-knock'),
      btnReset: document.getElementById('btn-reset'),
      miniBoard: document.getElementById('mini-board'),
      promoOverlay: document.getElementById('promo-overlay'),
      promoChoices: document.getElementById('promo-choices'),
      moveLog: document.getElementById('move-log'),
      metricFps: document.getElementById('metric-fps'),
      metricSimSpeed: document.getElementById('metric-sim-speed'),
      metricMoves: document.getElementById('metric-moves'),
      metricRecoveries: document.getElementById('metric-recoveries'),
    };

    this.game = new ChessGame();
    this.mode = 'human_white';
    this.tcKey = '60+1';
    this.simSpeed = 1.0;
    this.humanUsesRobot = false;
    this.humanUntimed = false;
    this.robotElo = { white: '1800', black: '1800' };
    this._pendingPromoMatches = null;

    this.clocks = { white: 60, black: 60 };
    this.gameOver = false;
    this.gameStarted = false;
    this.selectedSq = -1;
    this.legalMovesFromSelected = [];
    this.premoveSelectedSq = -1;
    this.premoveTargets = [];
    this.premove = null;
    this.lastMove = null;
    this.humanCaptureRef = { count: 0 };

    this._frames = 0;
    this._simAccum = 0;
    this._lastMetricT = performance.now();
    this._lastFrameT = performance.now();
    this._physRemainder = 0;
    this._aiThinkCooldown = 0;
    this._drag = null;
  }

  async init() {
    try {
      this._setLoading('Loading MuJoCo 4.2 WASM runtime (~5.9 MB)...');
      this.mujoco = await loadMujoco();

      this._setLoading('Mounting scene assets & Staunton v2 meshes...');
      const [metaResp, xmlResp] = await Promise.all([
        fetch('./scene/scene_meta.json'),
        fetch('./scene/chess_demo.xml'),
      ]);
      this.sceneMeta = await metaResp.json();
      const xmlText = await xmlResp.text();

      try { this.mujoco.FS.mkdir('/working'); } catch (_) {}
      try { this.mujoco.FS.mkdir('/working/meshes'); } catch (_) {}
      this.mujoco.FS.writeFile('/working/chess_demo.xml', xmlText);

      await Promise.all(
        this.sceneMeta.mesh_files.map(async (fname) => {
          const resp = await fetch(`./scene/meshes/${fname}`);
          const buf = new Uint8Array(await resp.arrayBuffer());
          this.mujoco.FS.writeFile(`/working/meshes/${fname}`, buf);
        }),
      );

      this._setLoading('Compiling MuJoCo physics model...');
      this.model = this.mujoco.MjModel.mj_loadXML('/working/chess_demo.xml');
      this.data = new this.mujoco.MjData(this.model);

      this.robots = {
        white: new ApexAgilusAgent(this.mujoco, this.model, this.data, this.sceneMeta, WHITE),
        black: new ApexAgilusAgent(this.mujoco, this.model, this.data, this.sceneMeta, BLACK),
      };
      for (const col of [WHITE, BLACK]) {
        this.robots[col].onStatusChange = (c, txt) => this._updateRobotStatus(c, txt);
      }

      this.pieceTracker = new PieceTracker(this.mujoco, this.model, this.data, this.sceneMeta);
      this.renderer = new MuJoCoThreeRenderer(
        this.els.viewport, this.mujoco, this.model, this.data, this.sceneMeta,
      );

      this._bindUI();
      this.resetGame();

      this.els.loadingOverlay.classList.add('hidden');
      this._lastFrameT = performance.now();
      requestAnimationFrame((t) => this._loop(t));
    } catch (err) {
      console.error(err);
      this._setLoading(`Failed to initialize MuJoCo WASM: ${err.message}`);
    }
  }

  _setLoading(msg) {
    if (this.els.loadingStatus) this.els.loadingStatus.textContent = msg;
  }

  _isHumanMode() {
    return this.mode === 'human_white' || this.mode === 'human_black';
  }

  _humanColor() {
    return this.mode === 'human_black' ? BLACK : WHITE;
  }

  _robotColor() {
    return this.mode === 'human_black' ? WHITE : BLACK;
  }

  _isOwnPieceChar(ch) {
    if (!ch) return false;
    return this._humanColor() === WHITE ? (ch === ch.toUpperCase()) : (ch === ch.toLowerCase());
  }

  _setCameraPresetUI(preset) {
    document.querySelectorAll('[data-cam]').forEach((b) => {
      b.classList.toggle('active', b.dataset.cam === preset);
    });
    if (this.renderer) this.renderer.setCameraPreset(preset);
  }

  _syncControlsUI() {
    const isDuel = this.mode === 'robot_vs_robot';
    const hCol = this._humanColor();
    const rCol = this._robotColor();
    if (this.els.eloWhiteGroup) this.els.eloWhiteGroup.style.display = isDuel ? '' : 'none';
    if (this.els.eloBlackGroup) this.els.eloBlackGroup.classList.toggle('full', !isDuel);
    if (this.els.eloBlackLabel) this.els.eloBlackLabel.textContent = isDuel ? 'Black Robot ELO' : 'Robot Strength';
    if (!isDuel && this.els.eloBlackSelect) {
      this.els.eloBlackSelect.value = this.robotElo[rCol];
    }
    if (this.els.humanUntimedRow) this.els.humanUntimedRow.style.display = isDuel ? 'none' : '';
    if (this.els.humanRobotRow) this.els.humanRobotRow.style.display = isDuel ? 'none' : '';
    if (this.els.humanRobotLabel) {
      this.els.humanRobotLabel.textContent = `${hCol === WHITE ? 'White' : 'Black'} KUKA arm physically plays my moves`;
    }
    if (this.els.roleWhite) {
      this.els.roleWhite.textContent = (!isDuel && hCol === WHITE) ? 'Human' : `Agilus (~${this.robotElo.white})`;
    }
    if (this.els.roleBlack) {
      this.els.roleBlack.textContent = (!isDuel && hCol === BLACK) ? 'Human' : `Agilus (~${this.robotElo.black})`;
    }
  }

  _bindUI() {
    this.els.modeSelect.addEventListener('change', (e) => {
      this.mode = e.target.value;
      this._syncControlsUI();
      this._setCameraPresetUI(this.mode === 'human_black' ? 'black' : 'broadcast');
      this.resetGame();
    });
    this.els.tcSelect.addEventListener('change', (e) => {
      this.tcKey = e.target.value;
      this.resetGame();
    });
    this.els.speedSelect.addEventListener('change', (e) => {
      this.simSpeed = parseFloat(e.target.value) || 1.0;
    });
    if (this.els.eloBlackSelect) {
      this.els.eloBlackSelect.addEventListener('change', (e) => {
        if (this.mode === 'robot_vs_robot') {
          this.robotElo.black = e.target.value;
        } else {
          this.robotElo[this._robotColor()] = e.target.value;
        }
        this._syncControlsUI();
      });
    }
    if (this.els.eloWhiteSelect) {
      this.els.eloWhiteSelect.addEventListener('change', (e) => {
        this.robotElo.white = e.target.value;
        this._syncControlsUI();
      });
    }
    if (this.els.humanUntimedCheck) {
      this.els.humanUntimedCheck.addEventListener('change', (e) => {
        this.humanUntimed = !!e.target.checked;
        this._updateClocksUI();
      });
    }
    this.els.humanRobotCheck.addEventListener('change', (e) => {
      this.humanUsesRobot = !!e.target.checked;
    });
    this.els.btnReset.addEventListener('click', () => this.resetGame());
    this.els.btnKnock.addEventListener('click', () => this._triggerKnockover(-1));
    if (this.els.promoOverlay) {
      this.els.promoOverlay.addEventListener('click', (e) => {
        if (e.target === this.els.promoOverlay) this._closePromoPicker();
      });
    }
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && this._pendingPromoMatches) this._closePromoPicker();
    });
    this._syncControlsUI();

    document.querySelectorAll('[data-cam]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.renderer.setCameraPreset(btn.dataset.cam);
      });
    });

    let downX = 0, downY = 0;
    const dom = this.renderer.renderer.domElement;
    dom.addEventListener('pointerdown', (e) => { downX = e.clientX; downY = e.clientY; });
    dom.addEventListener('pointerup', (e) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const sq = this.renderer.pickBoardSquare(e.clientX, e.clientY);
      if (sq < 0) return;
      if (e.shiftKey) this._triggerKnockover(sq);
      else this._handleSquareClick(sq);
    });

    this._bindMiniBoardPointerEvents();
  }

  _clearDragVisuals() {
    if (this._drag && this._drag.ghost && this._drag.ghost.parentNode) {
      this._drag.ghost.parentNode.removeChild(this._drag.ghost);
    }
    if (this.els.miniBoard) {
      this.els.miniBoard.querySelectorAll('.mb-sq.dragging, .mb-sq.drop-hover').forEach((el) => {
        el.classList.remove('dragging', 'drop-hover');
      });
    }
  }

  _bindMiniBoardPointerEvents() {
    const boardEl = this.els.miniBoard;
    if (!boardEl) return;

    const getSqAtPoint = (clientX, clientY) => {
      const el = document.elementFromPoint(clientX, clientY);
      const cell = el && el.closest ? el.closest('.mb-sq') : null;
      if (!cell || !boardEl.contains(cell)) return -1;
      const v = parseInt(cell.dataset.sq, 10);
      return Number.isNaN(v) ? -1 : v;
    };

    const clearDragVisuals = () => this._clearDragVisuals();

    boardEl.addEventListener('contextmenu', (e) => {
      if (this.premove || this.premoveSelectedSq >= 0) {
        e.preventDefault();
        this._clearPremove();
      }
    });

    boardEl.addEventListener('pointerdown', (e) => {
      if (e.button !== undefined && e.button !== 0 && e.pointerType === 'mouse') return;
      const cell = e.target && e.target.closest ? e.target.closest('.mb-sq') : null;
      if (!cell) return;
      const sq = parseInt(cell.dataset.sq, 10);
      if (Number.isNaN(sq)) return;

      const ch = this.game.board[sq];
      const isOwnPiece = this._isOwnPieceChar(ch);

      // Premove path: during human vs. robot when it is NOT currently the human's interactive turn
      if (!this._isHumanTurn()) {
        if (this.gameOver || !this._isHumanMode() || this._pendingPromoMatches) return;
        const isPmTarget = this.premoveSelectedSq >= 0 && this.premoveTargets.includes(sq);
        if (isPmTarget && sq !== this.premoveSelectedSq) {
          this._setPremove(this.premoveSelectedSq, sq);
          return;
        }
        if (isOwnPiece) {
          e.preventDefault();
          const wasPmSelected = this.premoveSelectedSq === sq;
          const targets = this._generatePremoveTargets(sq);
          this.premove = null;
          this.premoveSelectedSq = targets.length > 0 ? sq : -1;
          this.premoveTargets = targets;
          this._renderMiniBoard();
          if (targets.length > 0) {
            this._drag = {
              pointerId: e.pointerId,
              sq,
              ch,
              wasSelected: wasPmSelected,
              isPremove: true,
              startX: e.clientX,
              startY: e.clientY,
              active: false,
              ghost: null,
              hoverSq: -1,
            };
          }
        } else {
          this._clearPremove();
        }
        return;
      }

      // Belt-and-suspenders: never keep stale premove highlights once it is the human's turn
      if (this.premove || this.premoveSelectedSq >= 0 || this.premoveTargets.length > 0) {
        this.premove = null;
        this.premoveSelectedSq = -1;
        this.premoveTargets = [];
      }

      const wasSelected = this.selectedSq === sq;
      const isLegalTarget = this.selectedSq >= 0 && this.legalMovesFromSelected.some((m) => m.to === sq);

      if (isLegalTarget && !isOwnPiece) {
        // Direct tap on legal destination square
        this._commitMoveToSquare(sq);
        return;
      }

      if (isOwnPiece) {
        e.preventDefault();
        const allLegal = this.game.generateLegalMoves();
        const fromHere = allLegal.filter((m) => m.from === sq);
        if (fromHere.length === 0) {
          this.selectedSq = -1;
          this.legalMovesFromSelected = [];
          this._updateHighlights();
          this._renderMiniBoard();
          return;
        }
        this.selectedSq = sq;
        this.legalMovesFromSelected = fromHere;
        this._updateHighlights();
        this._renderMiniBoard();

        this._drag = {
          pointerId: e.pointerId,
          sq,
          ch,
          wasSelected,
          isPremove: false,
          startX: e.clientX,
          startY: e.clientY,
          active: false,
          ghost: null,
          hoverSq: -1,
        };
      } else {
        this.selectedSq = -1;
        this.legalMovesFromSelected = [];
        this._updateHighlights();
        this._renderMiniBoard();
      }
    });

    window.addEventListener('pointermove', (e) => {
      const d = this._drag;
      if (!d || e.pointerId !== d.pointerId) return;
      if (!d.active) {
        if (Math.hypot(e.clientX - d.startX, e.clientY - d.startY) < 5) return;
        d.active = true;
        const srcCell = boardEl.querySelector(`.mb-sq[data-sq="${d.sq}"]`);
        if (srcCell) srcCell.classList.add('dragging');
        const ghost = document.createElement('div');
        ghost.className = `drag-ghost ${d.ch === d.ch.toUpperCase() ? 'piece-w' : 'piece-b'}`;
        ghost.innerHTML = pieceSVG(d.ch);
        document.body.appendChild(ghost);
        d.ghost = ghost;
      }
      e.preventDefault();
      if (d.ghost) {
        d.ghost.style.left = `${e.clientX}px`;
        d.ghost.style.top = `${e.clientY}px`;
      }
      const overSq = getSqAtPoint(e.clientX, e.clientY);
      if (overSq !== d.hoverSq) {
        if (d.hoverSq >= 0) {
          const prev = boardEl.querySelector(`.mb-sq[data-sq="${d.hoverSq}"]`);
          if (prev) prev.classList.remove('drop-hover');
        }
        d.hoverSq = overSq;
        const validTarget = d.isPremove
          ? (overSq >= 0 && this.premoveTargets.includes(overSq))
          : (overSq >= 0 && this.legalMovesFromSelected.some((m) => m.to === overSq));
        if (validTarget) {
          const next = boardEl.querySelector(`.mb-sq[data-sq="${overSq}"]`);
          if (next) next.classList.add('drop-hover');
        }
      }
    }, { passive: false });

    const finishDrag = (e, cancelled) => {
      const d = this._drag;
      if (!d || e.pointerId !== d.pointerId) return;
      const wasActive = d.active;
      const srcSq = d.sq;
      const wasSelected = d.wasSelected;
      const isPremove = d.isPremove;
      clearDragVisuals();
      this._drag = null;

      if (cancelled || this.gameOver) return;

      if (isPremove) {
        if (this._isHumanTurn()) {
          // Turn switched to human before pointerup — transition cleanly out of premove mode!
          this.premove = null;
          this.premoveSelectedSq = -1;
          this.premoveTargets = [];
          if (wasActive) {
            const dropSq = getSqAtPoint(e.clientX, e.clientY);
            const matches = dropSq >= 0
              ? this.game.generateLegalMoves().filter((m) => m.from === srcSq && m.to === dropSq)
              : [];
            if (matches.length > 0) {
              this._dispatchHumanMatches(matches);
              return;
            }
            this.selectedSq = -1;
            this.legalMovesFromSelected = [];
            this._updateHighlights();
            this._renderMiniBoard();
          } else {
            // Simple click that started on opponent's turn and released on human's turn
            const fromHere = this._isOwnPieceChar(this.game.board[srcSq])
              ? this.game.generateLegalMoves().filter((m) => m.from === srcSq)
              : [];
            if (!wasSelected && fromHere.length > 0) {
              this.selectedSq = srcSq;
              this.legalMovesFromSelected = fromHere;
            } else {
              this.selectedSq = -1;
              this.legalMovesFromSelected = [];
            }
            this._updateHighlights();
            this._renderMiniBoard();
          }
          return;
        }
        if (wasActive) {
          const dropSq = getSqAtPoint(e.clientX, e.clientY);
          if (dropSq >= 0 && this.premoveTargets.includes(dropSq)) {
            this._setPremove(srcSq, dropSq);
          } else if (dropSq !== srcSq) {
            this._clearPremove();
          }
        } else if (wasSelected) {
          this._clearPremove();
        }
        return;
      }

      if (!this._isHumanTurn()) return;
      if (wasActive) {
        const dropSq = getSqAtPoint(e.clientX, e.clientY);
        if (dropSq >= 0 && this.legalMovesFromSelected.some((m) => m.to === dropSq)) {
          this._commitMoveToSquare(dropSq);
        } else if (dropSq !== srcSq) {
          this.selectedSq = -1;
          this.legalMovesFromSelected = [];
          this._updateHighlights();
          this._renderMiniBoard();
        }
      } else if (wasSelected) {
        // Second click on already-selected piece deselects it
        this.selectedSq = -1;
        this.legalMovesFromSelected = [];
        this._updateHighlights();
        this._renderMiniBoard();
      }
    };

    window.addEventListener('pointerup', (e) => finishDrag(e, false));
    window.addEventListener('pointercancel', (e) => finishDrag(e, true));
  }

  _generatePremoveTargets(fromSq) {
    const ch = this.game.board[fromSq];
    if (!this._isOwnPieceChar(ch)) return [];
    const isW = this._humanColor() === WHITE;
    const pt = ch.toUpperCase();
    const r = fromSq >> 3, f = fromSq & 7;
    const targets = [];
    const add = (nr, nf) => {
      if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) targets.push(nr * 8 + nf);
    };
    const addRays = (dirs) => {
      for (const [dr, df] of dirs) {
        for (let nr = r + dr, nf = f + df; nr >= 0 && nr < 8 && nf >= 0 && nf < 8; nr += dr, nf += df) {
          targets.push(nr * 8 + nf);
        }
      }
    };
    if (pt === 'P') {
      const dir = isW ? 1 : -1;
      const startRank = isW ? 1 : 6;
      add(r + dir, f);
      if (r === startRank) add(r + 2 * dir, f);
      add(r + dir, f - 1);
      add(r + dir, f + 1);
    } else if (pt === 'N') {
      for (const [dr, df] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]]) add(r + dr, f + df);
    } else if (pt === 'B') {
      addRays([[1,1],[1,-1],[-1,1],[-1,-1]]);
    } else if (pt === 'R') {
      addRays([[1,0],[-1,0],[0,1],[0,-1]]);
    } else if (pt === 'Q') {
      addRays([[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]]);
    } else if (pt === 'K') {
      for (let dr = -1; dr <= 1; dr++) {
        for (let df = -1; df <= 1; df++) {
          if (dr !== 0 || df !== 0) add(r + dr, f + df);
        }
      }
      if (isW && fromSq === 4) {
        if (this.game.castling.wK) targets.push(6);
        if (this.game.castling.wQ) targets.push(2);
      } else if (!isW && fromSq === 60) {
        if (this.game.castling.bK) targets.push(62);
        if (this.game.castling.bQ) targets.push(58);
      }
    }
    return targets;
  }

  _setPremove(fromSq, toSq) {
    this.premove = { from: fromSq, to: toSq };
    this.premoveSelectedSq = -1;
    this.premoveTargets = [];
    this._renderMiniBoard();
    this._setBanner(`Premove queued: ${sqName(fromSq)}→${sqName(toSq)} (right-click board to cancel).`, 'info');
  }

  _clearPremove() {
    this.premove = null;
    this.premoveSelectedSq = -1;
    this.premoveTargets = [];
    this._renderMiniBoard();
  }

  _openPromoPicker(matches) {
    if (!this.els.promoOverlay || !this.els.promoChoices) {
      const mv = matches.find((m) => m.promo === 'Q') || matches[0];
      this._executePlayerMove(this._humanColor(), mv, this.humanUsesRobot);
      return;
    }
    this._pendingPromoMatches = matches;
    const isW = this._humanColor() === WHITE;
    const defs = [
      { code: 'Q', label: 'Queen' },
      { code: 'R', label: 'Rook' },
      { code: 'B', label: 'Bishop' },
      { code: 'N', label: 'Knight' },
    ];
    this.els.promoChoices.innerHTML = '';
    for (const def of defs) {
      const mv = matches.find((m) => m.promo === def.code);
      if (!mv) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `promo-btn ${isW ? 'piece-w' : 'piece-b'}`;
      const glyphChar = isW ? def.code : def.code.toLowerCase();
      btn.innerHTML = `<span class="glyph">${pieceSVG(glyphChar)}</span><span class="lbl">${def.label}</span>`;
      btn.addEventListener('click', () => {
        this._closePromoPicker();
        this._executePlayerMove(this._humanColor(), mv, this.humanUsesRobot);
      });
      this.els.promoChoices.appendChild(btn);
    }
    this.els.promoOverlay.classList.add('open');
  }

  _closePromoPicker() {
    this._pendingPromoMatches = null;
    if (this.els.promoOverlay) this.els.promoOverlay.classList.remove('open');
    this.selectedSq = -1;
    this.legalMovesFromSelected = [];
    this._updateHighlights();
    this._renderMiniBoard();
  }

  _dispatchHumanMatches(matches) {
    this.selectedSq = -1;
    this.legalMovesFromSelected = [];
    this._updateHighlights();
    this._renderMiniBoard();
    if (matches.length > 1 && matches.some((m) => m.promo)) {
      this._openPromoPicker(matches);
      return true;
    }
    this._executePlayerMove(this._humanColor(), matches[0], this.humanUsesRobot);
    return true;
  }

  _commitMoveToSquare(sq) {
    const matches = this.legalMovesFromSelected.filter((m) => m.to === sq);
    if (matches.length === 0) return false;
    return this._dispatchHumanMatches(matches);
  }

  resetGame() {
    this._closePromoPicker();
    this._clearDragVisuals();
    this._drag = null;
    this.mujoco.mj_resetData(this.model, this.data);
    this.robots.white.reset();
    this.robots.black.reset();
    this.mujoco.mj_forward(this.model, this.data);
    for (let i = 0; i < 20; i++) this.mujoco.mj_step(this.model, this.data);

    this.pieceTracker.reset();
    this.game.reset();

    const tc = TIME_CONTROLS[this.tcKey];
    this.clocks = { white: tc.base, black: tc.base };
    this.gameOver = false;
    // Start immediately when White is a robot (Robot Duel OR Human playing Black)
    this.gameStarted = this.mode !== 'human_white';
    this.selectedSq = -1;
    this.legalMovesFromSelected = [];
    this.premoveSelectedSq = -1;
    this.premoveTargets = [];
    this.premove = null;
    this.lastMove = null;
    this.humanCaptureRef = { count: 0 };
    this._aiThinkCooldown = 0.20;

    if (this.mode === 'human_white') {
      this._setBanner('Your turn (White) — drag or click a piece on the board!', 'info');
    } else if (this.mode === 'human_black') {
      this._setBanner('White Apex Agilus opening... You play Black!', 'info');
    } else {
      this._setBanner('Live Robot Match: Apex KUKA Agilus (White) vs. Apex KUKA Agilus (Black)', 'info');
    }
    this._renderMiniBoard();
    this._renderMoveLog();
    this._updateClocksUI();
    this._updateMaterialUI();
    this._updateHighlights();
    this.renderer.setActiveClockLed(WHITE, false);
  }

  _anyActiveTurnBusy() {
    return (this.robots.white.busy && !this.robots.white.isOffTurnMove) ||
           (this.robots.black.busy && !this.robots.black.isOffTurnMove);
  }

  _triggerKnockover(targetSq = -1) {
    const knocked = this.pieceTracker.knockPiece(targetSq);
    if (!knocked) return;
    const label = `${knocked.color === WHITE ? 'White' : 'Black'} ${knocked.initial_type} on ${sqName(knocked.currentSquare)}`;
    this._setBanner(`Knocked over ${label}! Watch Apex physically upright it via SE(3) wrist-pitch.`, 'warn');

    // If it's Human's turn and idle, wait for the knocked piece to finish rolling (< 2 cm/s),
    // then let the human's side Apex arm physically upright it via real SE(3) wrist-pitch!
    const hCol = this._humanColor();
    if (!this._anyActiveTurnBusy() && !this.gameOver && this._isHumanMode() && this.game.turn === hCol) {
      const waitSettleThenRecover = (pollsLeft, triesLeft) => {
        if (this._anyActiveTurnBusy() || this.gameOver) {
          // Ensure human's idle arm doesn't remain parked over the board if another move started
          this.robots[hCol].returnToHome();
          return;
        }
        const fallen = this.pieceTracker.findDisorderedPieces();
        if (fallen.length === 0) {
          this.robots[hCol].returnToHome();
          this._setBanner(`Piece physically uprighted! Your turn (${hCol === WHITE ? 'White' : 'Black'}).`, 'info');
          return;
        }
        const maxSpd = Math.max(...fallen.map((f) => Math.hypot(f.linVelXY[0], f.linVelXY[1])));
        if (maxSpd > 0.018 && pollsLeft > 0) {
          setTimeout(() => waitSettleThenRecover(pollsLeft - 1, triesLeft), 150);
          return;
        }
        if (triesLeft <= 0) {
          this.robots[hCol].returnToHome();
          this._setBanner('Recovery attempts exhausted — try again or click New Game.', 'warn');
          return;
        }
        this.robots[hCol].recoverOneDisordered(fallen, this.pieceTracker, () => {
          setTimeout(() => waitSettleThenRecover(8, triesLeft - 1), 320);
        });
      };
      setTimeout(() => waitSettleThenRecover(12, 8), 500);
    }
  }

  _isHumanTurn() {
    return (
      !this.gameOver &&
      !this._pendingPromoMatches &&
      this._isHumanMode() &&
      this.game.turn === this._humanColor() &&
      !this._anyActiveTurnBusy()
    );
  }

  _handleSquareClick(sq) {
    if (!this._isHumanTurn()) return;

    if (this.selectedSq >= 0) {
      const matches = this.legalMovesFromSelected.filter((m) => m.to === sq);
      if (matches.length > 0) {
        this._dispatchHumanMatches(matches);
        return;
      }
    }

    const ch = this.game.board[sq];
    if (this._isOwnPieceChar(ch)) {
      const allLegal = this.game.generateLegalMoves();
      const fromHere = allLegal.filter((m) => m.from === sq);
      if (fromHere.length > 0) {
        this.selectedSq = sq;
        this.legalMovesFromSelected = fromHere;
        this._updateHighlights();
        this._renderMiniBoard();
        return;
      }
    }
    this.selectedSq = -1;
    this.legalMovesFromSelected = [];
    this._updateHighlights();
    this._renderMiniBoard();
  }

  _executePlayerMove(color, mv, usePhysicalRobot, retryCount = 0) {
    this.gameStarted = true;
    const san = mv.san || this.game.formatSAN(mv);
    const mvWithSan = { ...mv, san };
    const tc = TIME_CONTROLS[this.tcKey];

    if (!usePhysicalRobot) {
      this.pieceTracker.applyMoveInstant(mvWithSan, this.sceneMeta.capture_slots[color], this.humanCaptureRef);
      this.game.makeMove(mvWithSan);
      this.lastMove = mvWithSan;
      this.clocks[color] += tc.inc;
      // If the human's arm was left out over the board (e.g. mid-recovery), retract it home cleanly
      if (this._isHumanMode() && color === this._humanColor()) {
        this.robots[color].returnToHome();
      }
      this._afterMoveCommitted();
      return;
    }

    const tag = retryCount > 0 ? ` (referee retry #${retryCount})` : '';
    this._setBanner(`${color === WHITE ? 'White' : 'Black'} Apex Agilus executing ${san}${tag}...`, retryCount > 0 ? 'warn' : 'info');

    // Off-turn safe-zone pre-positioning for the waiting robot!
    const opp = color === WHITE ? BLACK : WHITE;
    if (this.mode === 'robot_vs_robot' || opp === this._robotColor()) {
      this.robots[opp].prePositionOffTurn(mvWithSan.to);
    }

    this.robots[color].executeMove(mvWithSan, this.pieceTracker, (clockPressed) => {
      if (this.gameOver) return;
      // Strict Real MuJoCo Referee verification — NEVER allows continuing with a disordered board!
      const verdict = this.pieceTracker.verifyMovePhysically(mvWithSan);
      if (!verdict.ok || !clockPressed) {
        if (clockPressed) {
          this.renderer.setActiveClockLed(color, true); // Flash red referee rejection LED!
          this._setBanner(verdict.reason, 'warn');
        } else {
          this._setBanner(verdict.ok ? 'Punching clock...' : 'Recovering knocked piece before hitting clock...', 'info');
        }
        // Wait briefly for pieces to settle, then stay on the SAME player's clock and continue closed-loop recovery!
        const nextRetry = clockPressed ? retryCount + 1 : retryCount;
        setTimeout(() => {
          if (!this.gameOver) this._executePlayerMove(color, mvWithSan, true, nextRetry);
        }, clockPressed ? 200 : 110);
        return;
      }

      this.pieceTracker.commitMoveLogical(mvWithSan);
      this.game.makeMove(mvWithSan);
      this.lastMove = mvWithSan;
      this.clocks[color] += tc.inc;
      // If the human's arm physically executed the move, retract it back home out of the camera view
      if (this._isHumanMode() && color === this._humanColor()) {
        this.robots[color].returnToHome();
      }
      this._afterMoveCommitted();
    });
  }

  _afterMoveCommitted() {
    this._renderMoveLog();
    this._renderMiniBoard();
    this._updateHighlights();
    this._updateClocksUI();
    this._updateMaterialUI();

    const out = this.game.getOutcome();
    if (out.over) {
      this.gameOver = true;
      this._clearDragVisuals();
      this._drag = null;
      this.premove = null;
      this.premoveSelectedSq = -1;
      this.premoveTargets = [];
      this._renderMiniBoard();
      const msg = out.winner
        ? `${out.reason}! ${out.winner === WHITE ? 'White' : 'Black'} wins.`
        : `Draw by ${out.reason}.`;
      this._setBanner(msg, 'done');
      return;
    }

    this.renderer.setActiveClockLed(this.game.turn, false);
    this._aiThinkCooldown = 0.05;
    if (this._isHumanTurn()) {
      const hCol = this._humanColor();
      const hName = hCol === WHITE ? 'White' : 'Black';
      // 1. Execute queued premove immediately if still legal on the new board state
      if (this.premove) {
        const pm = this.premove;
        this.premove = null;
        this.premoveSelectedSq = -1;
        this.premoveTargets = [];
        this._clearDragVisuals();
        this._drag = null;
        const legal = this.game.generateLegalMoves();
        const matches = legal.filter((m) => m.from === pm.from && m.to === pm.to);
        if (matches.length > 0) {
          const mv = matches.find((m) => m.promo === 'Q') || matches[0];
          this._renderMiniBoard();
          setTimeout(() => {
            if (this._isHumanTurn()) this._executePlayerMove(hCol, mv, this.humanUsesRobot);
          }, 0);
          return;
        }
        this._renderMiniBoard();
      } else if (this._drag && this._drag.isPremove) {
        // 2. User was mid-drag on a premove when opponent finished — promote to live turn drag (or cancel if captured/pinned)
        const d = this._drag;
        this.premoveSelectedSq = -1;
        this.premoveTargets = [];
        const fromHere = this._isOwnPieceChar(this.game.board[d.sq])
          ? this.game.generateLegalMoves().filter((m) => m.from === d.sq)
          : [];
        if (fromHere.length > 0) {
          d.isPremove = false;
          d.hoverSq = -1;
          this.selectedSq = d.sq;
          this.legalMovesFromSelected = fromHere;
          this._updateHighlights();
          this._renderMiniBoard();
          if (d.active && this.els.miniBoard) {
            const srcCell = this.els.miniBoard.querySelector(`.mb-sq[data-sq="${d.sq}"]`);
            if (srcCell) srcCell.classList.add('dragging');
          }
        } else {
          this._clearDragVisuals();
          this._drag = null;
          this.selectedSq = -1;
          this.legalMovesFromSelected = [];
          this._updateHighlights();
          this._renderMiniBoard();
        }
      } else if (this.premoveSelectedSq >= 0 || this.premoveTargets.length > 0) {
        // 3. User had clicked a piece to premove when opponent finished — promote to normal selection (or clear)
        const pmSq = this.premoveSelectedSq;
        this.premoveSelectedSq = -1;
        this.premoveTargets = [];
        const fromHere = pmSq >= 0 && this._isOwnPieceChar(this.game.board[pmSq])
          ? this.game.generateLegalMoves().filter((m) => m.from === pmSq)
          : [];
        if (fromHere.length > 0) {
          this.selectedSq = pmSq;
          this.legalMovesFromSelected = fromHere;
        } else {
          this.selectedSq = -1;
          this.legalMovesFromSelected = [];
        }
        this._updateHighlights();
        this._renderMiniBoard();
      }
      this._setBanner(
        this.game.inCheck(hCol) ? `Check! Your turn (${hName}).` : `Your turn (${hName}).`,
        this.game.inCheck(hCol) ? 'warn' : 'info',
      );
    }
  }

  _maybeStartAIMove(dt) {
    if (this.gameOver || this._anyActiveTurnBusy()) return;
    const turn = this.game.turn;
    const isAI = this.mode === 'robot_vs_robot' || turn === this._robotColor();
    if (!isAI) return;

    this._aiThinkCooldown -= dt;
    if (this._aiThinkCooldown > 0) return;

    const eloKey = this.robotElo[turn] || '1800';
    const best = searchBestMove(this.game, {
      elo: eloKey,
      timePressure: this.clocks[turn] < 10,
    });
    if (!best) return;
    this._executePlayerMove(turn, best, true, 0);
  }

  _updateHighlights() {
    const checkSq = this.game.inCheck(this.game.turn) ? this.game.findKing(this.game.turn) : -1;
    this.renderer.updateBoardHighlights({
      selectedSq: this.selectedSq,
      legalTargets: this.legalMovesFromSelected.map((m) => m.to),
      lastFrom: this.lastMove ? this.lastMove.from : -1,
      lastTo: this.lastMove ? this.lastMove.to : -1,
      checkSq,
    });
  }

  _updateRobotStatus(color, txt) {
    const el = color === WHITE ? this.els.statusWhite : this.els.statusBlack;
    if (el) el.textContent = txt;
  }

  _setBanner(text, kind = 'info') {
    this.els.banner.textContent = text;
    this.els.banner.dataset.kind = kind;
  }

  _formatClock(sec) {
    const s = Math.max(0, sec);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    if (s < 10) return `${m}:${rem.toFixed(1).padStart(4, '0')}`;
    return `${m}:${Math.floor(rem).toString().padStart(2, '0')}`;
  }

  _isUntimed(color) {
    return this._isHumanMode() && color === this._humanColor() && this.humanUntimed;
  }

  _updateClocksUI() {
    const wUntimed = this._isUntimed(WHITE);
    const bUntimed = this._isUntimed(BLACK);
    this.els.clockWhite.textContent = wUntimed ? '∞' : this._formatClock(this.clocks.white);
    this.els.clockBlack.textContent = bUntimed ? '∞' : this._formatClock(this.clocks.black);
    this.els.cardWhite.classList.toggle('active', !this.gameOver && this.game.turn === WHITE);
    this.els.cardBlack.classList.toggle('active', !this.gameOver && this.game.turn === BLACK);
    this.els.clockWhite.classList.toggle('low', !wUntimed && this.clocks.white < 10);
    this.els.clockBlack.classList.toggle('low', !bUntimed && this.clocks.black < 10);
  }

  _updateMaterialUI() {
    if (!this.els.matWhite || !this.els.matBlack) return;
    const cntW = { Q: 0, R: 0, B: 0, N: 0, P: 0 };
    const cntB = { Q: 0, R: 0, B: 0, N: 0, P: 0 };
    let scoreW = 0;
    let scoreB = 0;

    for (let sq = 0; sq < 64; sq++) {
      const ch = this.game.board[sq];
      if (!ch) continue;
      const pt = ch.toUpperCase();
      if (!(pt in MAT_VALUE)) continue;
      if (ch === pt) {
        cntW[pt]++;
        scoreW += MAT_VALUE[pt];
      } else {
        cntB[pt]++;
        scoreB += MAT_VALUE[pt];
      }
    }

    const diff = scoreW - scoreB;
    let htmlW = '';
    let htmlB = '';
    // Lichess-style piece imbalance: show extra pieces each side holds (solid silhouettes) + net +N advantage
    for (const pt of MAT_ORDER) {
      const d = cntW[pt] - cntB[pt];
      const glyph = UNICODE_PIECES[pt.toLowerCase()];
      if (d > 0) {
        htmlW += `<span class="mat-piece pw">${glyph.repeat(d)}</span>`;
      } else if (d < 0) {
        htmlB += `<span class="mat-piece pb">${glyph.repeat(-d)}</span>`;
      }
    }
    if (diff > 0) htmlW += `<span class="mat-adv">+${diff}</span>`;
    if (diff < 0) htmlB += `<span class="mat-adv">+${-diff}</span>`;

    this.els.matWhite.innerHTML = htmlW;
    this.els.matBlack.innerHTML = htmlB;
  }

  _renderMiniBoard() {
    const container = this.els.miniBoard;
    if (!container) return;
    container.innerHTML = '';
    const legalSet = new Set(this.legalMovesFromSelected.map((m) => m.to));
    const pmTargetSet = new Set(this.premoveTargets);
    const flipped = this.mode === 'human_black';
    for (let row = 0; row < 8; row++) {
      const r = flipped ? row : (7 - row);
      for (let col = 0; col < 8; col++) {
        const f = flipped ? (7 - col) : col;
        const sq = r * 8 + f;
        const cell = document.createElement('button');
        cell.type = 'button';
        cell.dataset.sq = String(sq);
        cell.className = `mb-sq ${(r + f) % 2 === 1 ? 'light' : 'dark'}`;
        if (sq === this.selectedSq) cell.classList.add('selected');
        else if (sq === this.premoveSelectedSq) cell.classList.add('premove-sel');
        else if (this.premove && (sq === this.premove.from || sq === this.premove.to)) cell.classList.add('premove');
        else if (this.lastMove && (sq === this.lastMove.from || sq === this.lastMove.to)) cell.classList.add('last');
        if (legalSet.has(sq)) cell.classList.add('legal');
        else if (pmTargetSet.has(sq)) cell.classList.add('premove-target');

        const ch = this.game.board[sq];
        if (ch) {
          cell.innerHTML = pieceSVG(ch);
          cell.classList.add(ch === ch.toUpperCase() ? 'piece-w' : 'piece-b');
        }
        cell.title = sqName(sq);
        container.appendChild(cell);
      }
    }
  }

  _renderMoveLog() {
    const log = this.els.moveLog;
    if (!log) return;
    const h = this.game.history;
    if (h.length === 0) {
      log.innerHTML = '<div class="move-empty">No moves yet</div>';
      return;
    }
    let html = '';
    for (let i = 0; i < h.length; i += 2) {
      const n = (i >> 1) + 1;
      const w = h[i] ? h[i].san : '';
      const b = h[i + 1] ? h[i + 1].san : '';
      html += `<div class="move-row"><span class="mv-n">${n}.</span><span class="mv-w">${w}</span><span class="mv-b">${b}</span></div>`;
    }
    log.innerHTML = html;
    log.scrollTop = log.scrollHeight;
  }

  _loop(now) {
    requestAnimationFrame((t) => this._loop(t));

    const wallDt = Math.min(0.05, Math.max(0.001, (now - this._lastFrameT) / 1000));
    this._lastFrameT = now;

    const dtPhys = this.model.opt.timestep;
    this._physRemainder += wallDt * this.simSpeed;
    const maxSubsteps = 24;
    let steps = 0;

    while (this._physRemainder >= dtPhys && steps < maxSubsteps) {
      if (this.gameStarted && !this.gameOver) {
        const active = this.game.turn;
        if (!this._isUntimed(active)) {
          this.clocks[active] -= dtPhys;
          if (this.clocks[active] <= 0) {
            this.clocks[active] = 0;
            this.gameOver = true;
            const winner = active === WHITE ? 'Black' : 'White';
            this._setBanner(`Time forfeit! ${winner} wins on the clock.`, 'done');
          }
        }
      }

      this.robots.white.step(dtPhys);
      this.robots.black.step(dtPhys);
      this.mujoco.mj_step(this.model, this.data);

      this._physRemainder -= dtPhys;
      this._simAccum += dtPhys;
      steps++;
    }
    if (steps === maxSubsteps) this._physRemainder = 0;

    this._maybeStartAIMove(wallDt);
    this._updateClocksUI();
    this.renderer.syncAndRender();

    this._frames++;
    const elapsed = (now - this._lastMetricT) / 1000;
    if (elapsed >= 0.4) {
      const fps = this._frames / elapsed;
      const rtf = this._simAccum / elapsed;
      this.els.metricFps.textContent = `${Math.round(fps)} FPS`;
      this.els.metricSimSpeed.textContent = `${rtf.toFixed(2)}× RT`;
      this.els.metricMoves.textContent = `${this.game.history.length} plies`;
      const rec = this.robots.white.recoveriesCount + this.robots.black.recoveriesCount;
      this.els.metricRecoveries.textContent = `${rec}`;
      this._frames = 0;
      this._simAccum = 0;
      this._lastMetricT = now;
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  const app = new DemoApp();
  window.__chessbenchDemo = app;
  app.init();
});
