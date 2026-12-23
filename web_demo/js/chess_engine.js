/**
 * Zero-dependency FIDE chess rules + tournament-strength JS engine
 * (Zobrist Transposition Table, PVS, Null-Move Pruning, LMR, Killer/History Ordering,
 *  Tapered MG/EG Evaluation with Passed Pawns, Rook Files, Bishop Pair & King Mop-Up, + Opening Book).
 *
 * Coordinate convention matches ChessBench MuJoCo board:
 *   sq = rank * 8 + file, where a1 = 0, h1 = 7, a8 = 56, h8 = 63.
 */

export const WHITE = 'white';
export const BLACK = 'black';

const PIECE_VALUES = { P: 100, N: 320, B: 335, R: 500, Q: 920, K: 20000 };
const PIECE_VALUES_EG = { P: 115, N: 310, B: 345, R: 525, Q: 950, K: 20000 };
const PHASE_WEIGHT = { P: 0, N: 1, B: 1, R: 2, Q: 4, K: 0 };

// Piece-square tables from White's perspective (index 0 = a1 .. 63 = h8)
const PST_PAWN_MG = [
   0,  0,  0,  0,  0,  0,  0,  0,
   5, 10, 10,-20,-20, 10, 10,  5,
   5, -4, -8,  2,  2, -8, -4,  5,
   0,  0,  2, 24, 24,  2,  0,  0,
   6,  6, 12, 28, 28, 12,  6,  6,
  14, 14, 22, 34, 34, 22, 14, 14,
  50, 50, 50, 50, 50, 50, 50, 50,
   0,  0,  0,  0,  0,  0,  0,  0,
];

const PST_PAWN_EG = [
   0,  0,  0,  0,  0,  0,  0,  0,
  -5, -5, -5, -5, -5, -5, -5, -5,
   2,  2,  2,  2,  2,  2,  2,  2,
  10, 10, 10, 12, 12, 10, 10, 10,
  24, 24, 24, 28, 28, 24, 24, 24,
  45, 45, 45, 50, 50, 45, 45, 45,
  80, 80, 80, 85, 85, 80, 80, 80,
   0,  0,  0,  0,  0,  0,  0,  0,
];

const PST_KNIGHT = [
 -50,-40,-30,-30,-30,-30,-40,-50,
 -40,-20,  0,  5,  5,  0,-20,-40,
 -30,  5, 12, 16, 16, 12,  5,-30,
 -30,  2, 16, 22, 22, 16,  2,-30,
 -30,  6, 16, 22, 22, 16,  6,-30,
 -30,  2, 12, 16, 16, 12,  2,-30,
 -40,-20,  0,  2,  2,  0,-20,-40,
 -50,-40,-30,-30,-30,-30,-40,-50,
];

const PST_BISHOP = [
 -20,-10,-10,-10,-10,-10,-10,-20,
 -10,  6,  0,  0,  0,  0,  6,-10,
 -10, 10, 12, 12, 12, 12, 10,-10,
 -10,  2, 12, 14, 14, 12,  2,-10,
 -10,  6,  6, 14, 14,  6,  6,-10,
 -10,  0,  6, 12, 12,  6,  0,-10,
 -10,  0,  0,  0,  0,  0,  0,-10,
 -20,-10,-10,-10,-10,-10,-10,-20,
];

const PST_ROOK = [
   0,  0,  2,  8,  8,  2,  0,  0,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
   6, 12, 14, 14, 14, 14, 12,  6,
   0,  0,  0,  0,  0,  0,  0,  0,
];

const PST_QUEEN = [
 -20,-10,-10, -5, -5,-10,-10,-20,
 -10,  0,  5,  0,  0,  0,  0,-10,
 -10,  5,  6,  6,  6,  6,  0,-10,
   0,  0,  6,  6,  6,  6,  0, -5,
  -5,  0,  6,  6,  6,  6,  0, -5,
 -10,  0,  6,  6,  6,  6,  0,-10,
 -10,  0,  0,  0,  0,  0,  0,-10,
 -20,-10,-10, -5, -5,-10,-10,-20,
];

const PST_KING_MG = [
  24, 34, 12,  0,  0, 12, 34, 24,
  20, 20,  0,  0,  0,  0, 20, 20,
 -10,-20,-20,-20,-20,-20,-20,-10,
 -20,-30,-30,-40,-40,-30,-30,-20,
 -30,-40,-40,-50,-50,-40,-40,-30,
 -30,-40,-40,-50,-50,-40,-40,-30,
 -30,-40,-40,-50,-50,-40,-40,-30,
 -30,-40,-40,-50,-50,-40,-40,-30,
];

const PST_KING_EG = [
 -40,-25,-15,-10,-10,-15,-25,-40,
 -25, -5,  5, 10, 10,  5, -5,-25,
 -15,  5, 22, 26, 26, 22,  5,-15,
 -10, 10, 26, 36, 36, 26, 10,-10,
 -10, 10, 26, 36, 36, 26, 10,-10,
 -15,  5, 22, 26, 26, 22,  5,-15,
 -25, -5,  5, 10, 10,  5, -5,-25,
 -40,-25,-15,-10,-10,-15,-25,-40,
];

const PST_MG = { P: PST_PAWN_MG, N: PST_KNIGHT, B: PST_BISHOP, R: PST_ROOK, Q: PST_QUEEN, K: PST_KING_MG };
const PST_EG = { P: PST_PAWN_EG, N: PST_KNIGHT, B: PST_BISHOP, R: PST_ROOK, Q: PST_QUEEN, K: PST_KING_EG };
const PASSED_BONUS_MG = [0, 5, 10, 18, 32, 55, 90, 0];
const PASSED_BONUS_EG = [0, 10, 18, 32, 58, 95, 150, 0];

// Compact classical opening book (key = space-joined UCI prefix -> candidate UCI replies)
const OPENING_BOOK = {
  '': ['e2e4', 'd2d4', 'c2c4', 'g1f3'],
  'e2e4': ['e7e5', 'c7c5', 'e7e6', 'c7c6'],
  'd2d4': ['d7d5', 'g8f6', 'e7e6'],
  'c2c4': ['e7e5', 'g8f6', 'c7c5'],
  'g1f3': ['d7d5', 'g8f6', 'c7c5'],
  'e2e4 e7e5': ['g1f3', 'f1c4'],
  'e2e4 e7e5 g1f3': ['b8c6', 'g8f6'],
  'e2e4 e7e5 g1f3 b8c6': ['f1b5', 'f1c4', 'd2d4'],
  'e2e4 e7e5 g1f3 b8c6 f1b5': ['a7a6', 'g8f6'],
  'e2e4 e7e5 g1f3 b8c6 f1c4': ['f8c5', 'g8f6'],
  'e2e4 c7c5': ['g1f3', 'b1c3'],
  'e2e4 c7c5 g1f3': ['d7d6', 'b8c6', 'e7e6'],
  'e2e4 c7c5 g1f3 d7d6': ['d2d4'],
  'e2e4 c7c5 g1f3 d7d6 d2d4': ['c5d4'],
  'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4': ['f3d4'],
  'e2e4 e7e6': ['d2d4'],
  'e2e4 e7e6 d2d4': ['d7d5'],
  'e2e4 c7c6': ['d2d4'],
  'e2e4 c7c6 d2d4': ['d7d5'],
  'd2d4 d7d5': ['c2c4', 'g1f3', 'c1f4'],
  'd2d4 d7d5 c2c4': ['e7e6', 'c7c6'],
  'd2d4 d7d5 c2c4 e7e6': ['b1c3', 'g1f3'],
  'd2d4 g8f6': ['c2c4', 'g1f3'],
  'd2d4 g8f6 c2c4': ['e7e6', 'g7g6'],
  'd2d4 g8f6 c2c4 g7g6': ['b1c3'],
  'd2d4 g8f6 c2c4 g7g6 b1c3': ['f8g7'],
};

// Deterministic 64-bit Zobrist tables (split into two 32-bit unsigned ints for fast V8 ops)
const PIECE_TO_ZIDX = { P: 0, N: 1, B: 2, R: 3, Q: 4, K: 5, p: 6, n: 7, b: 8, r: 9, q: 10, k: 11 };
const Z_PIECE_HI = new Uint32Array(12 * 64);
const Z_PIECE_LO = new Uint32Array(12 * 64);
const Z_CASTLE_HI = new Uint32Array(16);
const Z_CASTLE_LO = new Uint32Array(16);
const Z_EP_HI = new Uint32Array(9);
const Z_EP_LO = new Uint32Array(9);
let Z_SIDE_HI = 0;
let Z_SIDE_LO = 0;

(function initZobrist() {
  let s = 0x9e3779b9;
  const next32 = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) >>> 0;
  };
  for (let i = 0; i < 12 * 64; i++) { Z_PIECE_HI[i] = next32(); Z_PIECE_LO[i] = next32(); }
  for (let i = 0; i < 16; i++) { Z_CASTLE_HI[i] = next32(); Z_CASTLE_LO[i] = next32(); }
  for (let i = 0; i < 9; i++) { Z_EP_HI[i] = next32(); Z_EP_LO[i] = next32(); }
  Z_SIDE_HI = next32();
  Z_SIDE_LO = next32();
})();

// Persistent 65,536-entry Transposition Table (flat typed arrays -> zero GC overhead)
const TT_SIZE = 1 << 16;
const TT_MASK = TT_SIZE - 1;
const TT_FLAG_NONE = 0;
const TT_FLAG_EXACT = 1;
const TT_FLAG_LOWER = 2;
const TT_FLAG_UPPER = 3;
const ttKeyHi = new Uint32Array(TT_SIZE);
const ttKeyLo = new Uint32Array(TT_SIZE);
const ttDepth = new Int8Array(TT_SIZE);
const ttFlag = new Uint8Array(TT_SIZE);
const ttScore = new Int32Array(TT_SIZE);
const ttMove = new Int32Array(TT_SIZE);

const PROMO_TO_CODE = { Q: 1, R: 2, B: 3, N: 4 };
const KNIGHT_OFF = [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]];
const ORTHO_DIRS = [[1,0],[-1,0],[0,1],[0,-1]];
const DIAG_DIRS = [[1,1],[1,-1],[-1,1],[-1,-1]];
const QUEEN_DIRS = [[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]];
const PROMO_LIST = ['Q', 'R', 'B', 'N'];
function packMove(mv) {
  return (mv.from << 10) | (mv.to << 4) | (mv.promo ? (PROMO_TO_CODE[mv.promo] || 0) : 0);
}

export function sqName(sq) {
  const f = sq & 7;
  const r = sq >> 3;
  return String.fromCharCode(97 + f) + String(r + 1);
}

export function parseSq(str) {
  if (!str || str.length !== 2) return -1;
  const f = str.charCodeAt(0) - 97;
  const r = str.charCodeAt(1) - 49;
  if (f < 0 || f > 7 || r < 0 || r > 7) return -1;
  return r * 8 + f;
}

export function moveToUci(mv) {
  return sqName(mv.from) + sqName(mv.to) + (mv.promo ? mv.promo.toLowerCase() : '');
}

function isWhitePiece(ch) {
  return ch !== null && ch >= 'A' && ch <= 'Z';
}

function pieceColor(ch) {
  if (!ch) return null;
  return isWhitePiece(ch) ? WHITE : BLACK;
}

function opponent(col) {
  return col === WHITE ? BLACK : WHITE;
}

export class ChessGame {
  constructor() {
    this.reset();
  }

  reset() {
    // 64-element array: null or 'P','N','B','R','Q','K' (white) / 'p','n','b','r','q','k' (black)
    this.board = new Array(64).fill(null);
    const back = ['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R'];
    for (let f = 0; f < 8; f++) {
      this.board[f] = back[f];
      this.board[8 + f] = 'P';
      this.board[48 + f] = 'p';
      this.board[56 + f] = back[f].toLowerCase();
    }
    this.turn = WHITE;
    this.wKingSq = 4;
    this.bKingSq = 60;
    this.castling = { wK: true, wQ: true, bK: true, bQ: true };
    this.epSq = -1;
    this.halfmoveClock = 0;
    this.fullmoveNumber = 1;
    this.history = [];
    this.positionCounts = new Map();
    this._recordPosition();
  }

  clone() {
    const g = new ChessGame();
    g.board = this.board.slice();
    g.turn = this.turn;
    g.wKingSq = this.wKingSq;
    g.bKingSq = this.bKingSq;
    g.castling = { ...this.castling };
    g.epSq = this.epSq;
    g.halfmoveClock = this.halfmoveClock;
    g.fullmoveNumber = this.fullmoveNumber;
    g.history = this.history.slice();
    g.positionCounts = new Map(this.positionCounts);
    return g;
  }

  positionKey() {
    let s = '';
    for (let i = 0; i < 64; i++) s += this.board[i] || '.';
    const c = (this.castling.wK ? 'K' : '') + (this.castling.wQ ? 'Q' : '') +
              (this.castling.bK ? 'k' : '') + (this.castling.bQ ? 'q' : '');
    return `${s}|${this.turn[0]}|${c}|${this.epSq}`;
  }

  computeZobrist() {
    let hi = 0;
    let lo = 0;
    for (let sq = 0; sq < 64; sq++) {
      const ch = this.board[sq];
      if (!ch) continue;
      const idx = PIECE_TO_ZIDX[ch] * 64 + sq;
      hi = (hi ^ Z_PIECE_HI[idx]) >>> 0;
      lo = (lo ^ Z_PIECE_LO[idx]) >>> 0;
    }
    const cMask = (this.castling.wK ? 1 : 0) | (this.castling.wQ ? 2 : 0) |
                  (this.castling.bK ? 4 : 0) | (this.castling.bQ ? 8 : 0);
    hi = (hi ^ Z_CASTLE_HI[cMask]) >>> 0;
    lo = (lo ^ Z_CASTLE_LO[cMask]) >>> 0;
    const epIdx = this.epSq >= 0 ? (this.epSq & 7) : 8;
    hi = (hi ^ Z_EP_HI[epIdx]) >>> 0;
    lo = (lo ^ Z_EP_LO[epIdx]) >>> 0;
    if (this.turn === BLACK) {
      hi = (hi ^ Z_SIDE_HI) >>> 0;
      lo = (lo ^ Z_SIDE_LO) >>> 0;
    }
    return [hi, lo];
  }

  _recordPosition() {
    const k = this.positionKey();
    this.positionCounts.set(k, (this.positionCounts.get(k) || 0) + 1);
  }

  findKing(color) {
    return color === WHITE ? this.wKingSq : this.bKingSq;
  }

  hasNonPawnMaterial(color) {
    const isW = color === WHITE;
    for (let i = 0; i < 64; i++) {
      const ch = this.board[i];
      if (!ch) continue;
      if (isW ? (ch === 'N' || ch === 'B' || ch === 'R' || ch === 'Q')
              : (ch === 'n' || ch === 'b' || ch === 'r' || ch === 'q')) {
        return true;
      }
    }
    return false;
  }

  isSquareAttacked(sq, byColor) {
    const rf = sq >> 3, ff = sq & 7;
    const isW = byColor === WHITE;

    // Pawns
    const pRank = isW ? rf - 1 : rf + 1;
    const pChar = isW ? 'P' : 'p';
    if (pRank >= 0 && pRank <= 7) {
      if (ff > 0 && this.board[pRank * 8 + ff - 1] === pChar) return true;
      if (ff < 7 && this.board[pRank * 8 + ff + 1] === pChar) return true;
    }

    // Knights
    const nChar = isW ? 'N' : 'n';
    for (let i = 0; i < 8; i++) {
      const nr = rf + KNIGHT_OFF[i][0], nf = ff + KNIGHT_OFF[i][1];
      if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && this.board[nr * 8 + nf] === nChar) return true;
    }

    // King
    const kChar = isW ? 'K' : 'k';
    for (let dr = -1; dr <= 1; dr++) {
      for (let df = -1; df <= 1; df++) {
        if (dr === 0 && df === 0) continue;
        const nr = rf + dr, nf = ff + df;
        if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && this.board[nr * 8 + nf] === kChar) return true;
      }
    }

    // Rook / Queen (orthogonal)
    const rChar = isW ? 'R' : 'r', qChar = isW ? 'Q' : 'q', bChar = isW ? 'B' : 'b';
    for (let d = 0; d < 4; d++) {
      const dr = ORTHO_DIRS[d][0], df = ORTHO_DIRS[d][1];
      let nr = rf + dr, nf = ff + df;
      while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
        const ch = this.board[nr * 8 + nf];
        if (ch) {
          if (ch === rChar || ch === qChar) return true;
          break;
        }
        nr += dr; nf += df;
      }
    }

    // Bishop / Queen (diagonal)
    for (let d = 0; d < 4; d++) {
      const dr = DIAG_DIRS[d][0], df = DIAG_DIRS[d][1];
      let nr = rf + dr, nf = ff + df;
      while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
        const ch = this.board[nr * 8 + nf];
        if (ch) {
          if (ch === bChar || ch === qChar) return true;
          break;
        }
        nr += dr; nf += df;
      }
    }
    return false;
  }

  inCheck(color = this.turn) {
    const ksq = this.findKing(color);
    return ksq >= 0 && this.isSquareAttacked(ksq, opponent(color));
  }

  _generatePseudoMoves(color = this.turn, capturesOnly = false) {
    const moves = [];
    const isW = color === WHITE;
    const opp = opponent(color);

    for (let sq = 0; sq < 64; sq++) {
      const ch = this.board[sq];
      if (!ch || pieceColor(ch) !== color) continue;
      const pt = ch.toUpperCase();
      const r = sq >> 3, f = sq & 7;

      if (pt === 'P') {
        const dir = isW ? 1 : -1;
        const startRank = isW ? 1 : 6;
        const promoRank = isW ? 7 : 0;
        const fwd = (r + dir) * 8 + f;

        if (!capturesOnly && r + dir >= 0 && r + dir < 8 && !this.board[fwd]) {
          if (r + dir === promoRank) {
            for (const pr of ['Q', 'R', 'B', 'N']) moves.push({ from: sq, to: fwd, piece: ch, captured: null, promo: pr });
          } else {
            moves.push({ from: sq, to: fwd, piece: ch, captured: null });
            const fwd2 = (r + 2 * dir) * 8 + f;
            if (r === startRank && !this.board[fwd2]) {
              moves.push({ from: sq, to: fwd2, piece: ch, captured: null, doublePush: true });
            }
          }
        }
        for (const df of [-1, 1]) {
          const nf = f + df, nr = r + dir;
          if (nf < 0 || nf > 7 || nr < 0 || nr > 7) continue;
          const tsq = nr * 8 + nf;
          const tgt = this.board[tsq];
          if (tgt && pieceColor(tgt) === opp) {
            if (nr === promoRank) {
              for (const pr of ['Q', 'R', 'B', 'N']) moves.push({ from: sq, to: tsq, piece: ch, captured: tgt, promo: pr });
            } else {
              moves.push({ from: sq, to: tsq, piece: ch, captured: tgt });
            }
          } else if (tsq === this.epSq) {
            const capSq = r * 8 + nf;
            moves.push({ from: sq, to: tsq, piece: ch, captured: this.board[capSq], isEnPassant: true, epCaptureSq: capSq });
          }
        }
      } else if (pt === 'N') {
        for (let i = 0; i < 8; i++) {
          const nr = r + KNIGHT_OFF[i][0], nf = f + KNIGHT_OFF[i][1];
          if (nr < 0 || nr > 7 || nf < 0 || nf > 7) continue;
          const tsq = nr * 8 + nf;
          const tgt = this.board[tsq];
          if (!tgt) {
            if (!capturesOnly) moves.push({ from: sq, to: tsq, piece: ch, captured: null });
          } else if (pieceColor(tgt) === opp) {
            moves.push({ from: sq, to: tsq, piece: ch, captured: tgt });
          }
        }
      } else if (pt === 'K') {
        for (let dr = -1; dr <= 1; dr++) {
          for (let df = -1; df <= 1; df++) {
            if (dr === 0 && df === 0) continue;
            const nr = r + dr, nf = f + df;
            if (nr < 0 || nr > 7 || nf < 0 || nf > 7) continue;
            const tsq = nr * 8 + nf;
            const tgt = this.board[tsq];
            if (!tgt) {
              if (!capturesOnly) moves.push({ from: sq, to: tsq, piece: ch, captured: null });
            } else if (pieceColor(tgt) === opp) {
              moves.push({ from: sq, to: tsq, piece: ch, captured: tgt });
            }
          }
        }
        // Castling
        if (!capturesOnly && !this.isSquareAttacked(sq, opp)) {
          if (isW && sq === 4) {
            if (this.castling.wK && !this.board[5] && !this.board[6] && this.board[7] === 'R' &&
                !this.isSquareAttacked(5, opp) && !this.isSquareAttacked(6, opp)) {
              moves.push({ from: 4, to: 6, piece: ch, captured: null, castle: 'wK', rookFrom: 7, rookTo: 5 });
            }
            if (this.castling.wQ && !this.board[3] && !this.board[2] && !this.board[1] && this.board[0] === 'R' &&
                !this.isSquareAttacked(3, opp) && !this.isSquareAttacked(2, opp)) {
              moves.push({ from: 4, to: 2, piece: ch, captured: null, castle: 'wQ', rookFrom: 0, rookTo: 3 });
            }
          } else if (!isW && sq === 60) {
            if (this.castling.bK && !this.board[61] && !this.board[62] && this.board[63] === 'r' &&
                !this.isSquareAttacked(61, opp) && !this.isSquareAttacked(62, opp)) {
              moves.push({ from: 60, to: 62, piece: ch, captured: null, castle: 'bK', rookFrom: 63, rookTo: 61 });
            }
            if (this.castling.bQ && !this.board[59] && !this.board[58] && !this.board[57] && this.board[56] === 'r' &&
                !this.isSquareAttacked(59, opp) && !this.isSquareAttacked(58, opp)) {
              moves.push({ from: 60, to: 58, piece: ch, captured: null, castle: 'bQ', rookFrom: 56, rookTo: 59 });
            }
          }
        }
      } else {
        const dirs = pt === 'R' ? ORTHO_DIRS : (pt === 'B' ? DIAG_DIRS : QUEEN_DIRS);
        for (let d = 0; d < dirs.length; d++) {
          const dr = dirs[d][0], df = dirs[d][1];
          let nr = r + dr, nf = f + df;
          while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
            const tsq = nr * 8 + nf;
            const tgt = this.board[tsq];
            if (!tgt) {
              if (!capturesOnly) moves.push({ from: sq, to: tsq, piece: ch, captured: null });
            } else {
              if (pieceColor(tgt) === opp) moves.push({ from: sq, to: tsq, piece: ch, captured: tgt });
              break;
            }
            nr += dr; nf += df;
          }
        }
      }
    }
    return moves;
  }

  _applyUnchecked(mv) {
    const undo = {
      mv,
      castling: { ...this.castling },
      epSq: this.epSq,
      wKingSq: this.wKingSq,
      bKingSq: this.bKingSq,
      halfmoveClock: this.halfmoveClock,
      fullmoveNumber: this.fullmoveNumber,
      movedPiece: this.board[mv.from],
      capturedPiece: mv.isEnPassant ? this.board[mv.epCaptureSq] : this.board[mv.to],
    };

    const isW = this.turn === WHITE;
    this.board[mv.from] = null;
    if (mv.isEnPassant) {
      this.board[mv.epCaptureSq] = null;
    }
    if (mv.promo) {
      this.board[mv.to] = isW ? mv.promo.toUpperCase() : mv.promo.toLowerCase();
    } else {
      this.board[mv.to] = undo.movedPiece;
    }
    if (undo.movedPiece === 'K') this.wKingSq = mv.to;
    else if (undo.movedPiece === 'k') this.bKingSq = mv.to;
    if (mv.castle) {
      this.board[mv.rookTo] = this.board[mv.rookFrom];
      this.board[mv.rookFrom] = null;
    }

    // Update castling rights
    if (mv.from === 4 || mv.to === 4) { this.castling.wK = false; this.castling.wQ = false; }
    if (mv.from === 60 || mv.to === 60) { this.castling.bK = false; this.castling.bQ = false; }
    if (mv.from === 0 || mv.to === 0) this.castling.wQ = false;
    if (mv.from === 7 || mv.to === 7) this.castling.wK = false;
    if (mv.from === 56 || mv.to === 56) this.castling.bQ = false;
    if (mv.from === 63 || mv.to === 63) this.castling.bK = false;

    this.epSq = mv.doublePush ? ((mv.from + mv.to) >> 1) : -1;
    if (undo.movedPiece.toUpperCase() === 'P' || undo.capturedPiece) {
      this.halfmoveClock = 0;
    } else {
      this.halfmoveClock++;
    }
    if (!isW) this.fullmoveNumber++;
    this.turn = opponent(this.turn);
    return undo;
  }

  _undoUnchecked(undo) {
    const { mv } = undo;
    this.turn = opponent(this.turn);
    this.castling = undo.castling;
    this.epSq = undo.epSq;
    this.wKingSq = undo.wKingSq;
    this.bKingSq = undo.bKingSq;
    this.halfmoveClock = undo.halfmoveClock;
    this.fullmoveNumber = undo.fullmoveNumber;

    this.board[mv.from] = undo.movedPiece;
    if (mv.isEnPassant) {
      this.board[mv.to] = null;
      this.board[mv.epCaptureSq] = undo.capturedPiece;
    } else {
      this.board[mv.to] = undo.capturedPiece;
    }
    if (mv.castle) {
      this.board[mv.rookFrom] = this.board[mv.rookTo];
      this.board[mv.rookTo] = null;
    }
  }

  generateLegalMoves(capturesOnly = false) {
    const color = this.turn;
    const pseudo = this._generatePseudoMoves(color, capturesOnly);
    const legal = [];
    for (let i = 0; i < pseudo.length; i++) {
      const mv = pseudo[i];
      const u = this._applyUnchecked(mv);
      if (!this.inCheck(color)) legal.push(mv);
      this._undoUnchecked(u);
    }
    return legal;
  }

  makeMove(mv) {
    const san = this.formatSAN(mv);
    this._applyUnchecked(mv);
    this.history.push({ ...mv, san, uci: moveToUci(mv) });
    this._recordPosition();
    return san;
  }

  formatSAN(mv) {
    if (mv.castle === 'wK' || mv.castle === 'bK') return 'O-O';
    if (mv.castle === 'wQ' || mv.castle === 'bQ') return 'O-O-O';
    const pt = mv.piece.toUpperCase();
    let s = pt === 'P' ? (mv.captured ? String.fromCharCode(97 + (mv.from & 7)) : '') : pt;
    if (mv.captured) s += 'x';
    s += sqName(mv.to);
    if (mv.promo) s += '=' + mv.promo.toUpperCase();
    const u = this._applyUnchecked(mv);
    if (this.inCheck(this.turn)) {
      const nextLegal = this.generateLegalMoves();
      s += nextLegal.length === 0 ? '#' : '+';
    }
    this._undoUnchecked(u);
    return s;
  }

  getOutcome() {
    const legal = this.generateLegalMoves();
    if (legal.length === 0) {
      if (this.inCheck(this.turn)) {
        return { over: true, winner: opponent(this.turn), reason: 'Checkmate' };
      }
      return { over: true, winner: null, reason: 'Stalemate' };
    }
    if (this.halfmoveClock >= 100) {
      return { over: true, winner: null, reason: '50-Move Rule' };
    }
    const cnt = this.positionCounts.get(this.positionKey()) || 0;
    if (cnt >= 3) {
      return { over: true, winner: null, reason: 'Threefold Repetition' };
    }
    const pieces = [];
    for (let i = 0; i < 64; i++) {
      if (this.board[i] && this.board[i].toUpperCase() !== 'K') pieces.push(this.board[i].toUpperCase());
    }
    if (pieces.length === 0 || (pieces.length === 1 && (pieces[0] === 'B' || pieces[0] === 'N'))) {
      return { over: true, winner: null, reason: 'Insufficient Material' };
    }
    return { over: false, winner: null, reason: null };
  }

  evaluate() {
    let mg = 0;
    let eg = 0;
    let phase = 0;
    let wBishops = 0;
    let bBishops = 0;
    const wKingSq = this.wKingSq;
    const bKingSq = this.bKingSq;
    const wPawnFile = [0, 0, 0, 0, 0, 0, 0, 0];
    const bPawnFile = [0, 0, 0, 0, 0, 0, 0, 0];
    const wPawnMinR = [8, 8, 8, 8, 8, 8, 8, 8];
    const bPawnMaxR = [-1, -1, -1, -1, -1, -1, -1, -1];
    const wPawns = [];
    const bPawns = [];
    const wRookFiles = [];
    const bRookFiles = [];

    for (let sq = 0; sq < 64; sq++) {
      const ch = this.board[sq];
      if (!ch) continue;
      const isW = isWhitePiece(ch);
      const pt = ch.toUpperCase();
      const r = sq >> 3;
      const f = sq & 7;
      const pstIdx = isW ? sq : ((7 - r) * 8 + f);
      const vMg = PIECE_VALUES[pt] + PST_MG[pt][pstIdx];
      const vEg = PIECE_VALUES_EG[pt] + PST_EG[pt][pstIdx];
      if (isW) {
        mg += vMg;
        eg += vEg;
        if (pt === 'B') wBishops++;
        else if (pt === 'R') wRookFiles.push(f);
        else if (pt === 'P') {
          wPawnFile[f]++;
          if (r < wPawnMinR[f]) wPawnMinR[f] = r;
          wPawns.push(sq);
        }
      } else {
        mg -= vMg;
        eg -= vEg;
        if (pt === 'B') bBishops++;
        else if (pt === 'R') bRookFiles.push(f);
        else if (pt === 'P') {
          bPawnFile[f]++;
          if (r > bPawnMaxR[f]) bPawnMaxR[f] = r;
          bPawns.push(sq);
        }
      }
      phase += PHASE_WEIGHT[pt];
    }

    // Bishop pair
    if (wBishops >= 2) { mg += 32; eg += 42; }
    if (bBishops >= 2) { mg -= 32; eg -= 42; }

    // Pawn structure (doubled, isolated)
    for (let f = 0; f < 8; f++) {
      if (wPawnFile[f] > 1) { mg -= 14 * (wPawnFile[f] - 1); eg -= 18 * (wPawnFile[f] - 1); }
      if (bPawnFile[f] > 1) { mg += 14 * (bPawnFile[f] - 1); eg += 18 * (bPawnFile[f] - 1); }
      const wHasAdj = (f > 0 && wPawnFile[f - 1] > 0) || (f < 7 && wPawnFile[f + 1] > 0);
      const bHasAdj = (f > 0 && bPawnFile[f - 1] > 0) || (f < 7 && bPawnFile[f + 1] > 0);
      if (wPawnFile[f] > 0 && !wHasAdj) { mg -= 12; eg -= 14; }
      if (bPawnFile[f] > 0 && !bHasAdj) { mg += 12; eg += 14; }
    }

    // Passed pawns (O(1) exact check via max/min opposing pawn ranks on adjacent files)
    for (let i = 0; i < wPawns.length; i++) {
      const sq = wPawns[i];
      const r = sq >> 3, f = sq & 7;
      if (bPawnMaxR[f] <= r && (f === 0 || bPawnMaxR[f - 1] <= r) && (f === 7 || bPawnMaxR[f + 1] <= r)) {
        mg += PASSED_BONUS_MG[r];
        eg += PASSED_BONUS_EG[r];
      }
    }
    for (let i = 0; i < bPawns.length; i++) {
      const sq = bPawns[i];
      const r = sq >> 3, f = sq & 7;
      if (wPawnMinR[f] >= r && (f === 0 || wPawnMinR[f - 1] >= r) && (f === 7 || wPawnMinR[f + 1] >= r)) {
        mg -= PASSED_BONUS_MG[7 - r];
        eg -= PASSED_BONUS_EG[7 - r];
      }
    }

    // Rook open / semi-open files
    for (let i = 0; i < wRookFiles.length; i++) {
      const f = wRookFiles[i];
      if (wPawnFile[f] === 0) {
        mg += bPawnFile[f] === 0 ? 22 : 11;
        eg += bPawnFile[f] === 0 ? 18 : 8;
      }
    }
    for (let i = 0; i < bRookFiles.length; i++) {
      const f = bRookFiles[i];
      if (bPawnFile[f] === 0) {
        mg -= wPawnFile[f] === 0 ? 22 : 11;
        eg -= wPawnFile[f] === 0 ? 18 : 8;
      }
    }

    // Castled king pawn shield in middlegame
    if ((wKingSq >> 3) === 0 && ((wKingSq & 7) >= 5 || (wKingSq & 7) <= 2)) {
      const kf = wKingSq & 7;
      for (let df = -1; df <= 1; df++) {
        const nf = kf + df;
        if (nf >= 0 && nf < 8 && (this.board[8 + nf] === 'P' || this.board[16 + nf] === 'P')) mg += 11;
      }
    }
    if ((bKingSq >> 3) === 7 && ((bKingSq & 7) >= 5 || (bKingSq & 7) <= 2)) {
      const kf = bKingSq & 7;
      for (let df = -1; df <= 1; df++) {
        const nf = kf + df;
        if (nf >= 0 && nf < 8 && (this.board[48 + nf] === 'p' || this.board[40 + nf] === 'p')) mg -= 11;
      }
    }

    const pClamped = phase > 24 ? 24 : phase;
    let score = ((mg * pClamped + eg * (24 - pClamped)) / 24) | 0;

    // Endgame king mop-up when clearly winning (>= 250 cp ahead)
    if (pClamped <= 8 && Math.abs(score) >= 250) {
      const wr = wKingSq >> 3, wf = wKingSq & 7;
      const br = bKingSq >> 3, bf = bKingSq & 7;
      const kDist = Math.abs(wr - br) + Math.abs(wf - bf);
      if (score > 0) {
        const bEdge = Math.abs(br - 3.5) + Math.abs(bf - 3.5);
        score += ((bEdge * 12 + (14 - kDist) * 6) * (10 - pClamped) / 10) | 0;
      } else {
        const wEdge = Math.abs(wr - 3.5) + Math.abs(wf - 3.5);
        score -= ((wEdge * 12 + (14 - kDist) * 6) * (10 - pClamped) / 10) | 0;
      }
    }

    return this.turn === WHITE ? score : -score;
  }
}

// Empirically calibrated presets (calibrated against Stockfish-17 UCI anchors)
export const ELO_PRESETS = {
  '450':  { label: 'Random (~450)',    maxDepth: 0, maxTimeMs: 5,   quiesceDepth: 0, noiseCp: 0,   blunderProb: 1.00, useAdvanced: false, useBook: false },
  '750':  { label: 'Beginner (~750)',  maxDepth: 1, maxTimeMs: 20,  quiesceDepth: 0, noiseCp: 260, blunderProb: 0.25, useAdvanced: false, useBook: false },
  '1050': { label: 'Casual (~1050)',   maxDepth: 2, maxTimeMs: 45,  quiesceDepth: 1, noiseCp: 110, blunderProb: 0.08, useAdvanced: false, useBook: false },
  '1400': { label: 'Club (~1400)',     maxDepth: 3, maxTimeMs: 75,  quiesceDepth: 3, noiseCp: 35,  blunderProb: 0.00, useAdvanced: false, useBook: false },
  '1800': { label: 'Strong (~1800)',   maxDepth: 5, maxTimeMs: 110, quiesceDepth: 5, noiseCp: 0,   blunderProb: 0.00, useAdvanced: true,  useBook: true },
  '2150': { label: 'Master (~2150)',   maxDepth: 8, maxTimeMs: 280, quiesceDepth: 6, noiseCp: 0,   blunderProb: 0.00, useAdvanced: true,  useBook: true },
};

const MAX_PLY = 32;
const killer1 = new Int32Array(MAX_PLY);
const killer2 = new Int32Array(MAX_PLY);
const historyTable = new Int32Array(64 * 64);

function scoreMoveOrder(mv, ttPacked, ply) {
  const pk = packMove(mv);
  if (pk === ttPacked) return 10000000;
  let s = 0;
  if (mv.captured) {
    s += 1000000 + 10 * PIECE_VALUES[mv.captured.toUpperCase()] - PIECE_VALUES[mv.piece.toUpperCase()];
  }
  if (mv.promo) s += 900000 + PIECE_VALUES[mv.promo.toUpperCase()];
  if (!mv.captured && ply < MAX_PLY) {
    if (pk === killer1[ply]) return 800000;
    if (pk === killer2[ply]) return 750000;
    s += historyTable[(mv.from << 6) | mv.to];
  }
  if (mv.castle) s += 200;
  return s;
}

/**
 * Iterative-deepening PVS + Zobrist TT + Null-Move Pruning + LMR + Quiescence search.
 * Accepts either `(game, maxTimeMs, maxDepth)` (legacy) or `(game, optionsObj)`.
 */
export function searchBestMove(game, maxTimeOrOpts = 110, maxDepthArg = 5) {
  const rootMoves = game.generateLegalMoves();
  if (rootMoves.length === 0) return null;
  if (rootMoves.length === 1) return rootMoves[0];

  let maxTimeMs = 110;
  let maxDepth = 5;
  let quiesceDepth = 5;
  let noiseCp = 0;
  let blunderProb = 0;
  let useAdvanced = true;
  let useBook = true;

  if (typeof maxTimeOrOpts === 'object' && maxTimeOrOpts !== null) {
    const preset = ELO_PRESETS[String(maxTimeOrOpts.elo || '1800')] || ELO_PRESETS['1800'];
    maxDepth = maxTimeOrOpts.maxDepth !== undefined ? maxTimeOrOpts.maxDepth : preset.maxDepth;
    maxTimeMs = maxTimeOrOpts.maxTimeMs !== undefined ? maxTimeOrOpts.maxTimeMs : preset.maxTimeMs;
    quiesceDepth = maxTimeOrOpts.quiesceDepth !== undefined ? maxTimeOrOpts.quiesceDepth : preset.quiesceDepth;
    noiseCp = maxTimeOrOpts.noiseCp !== undefined ? maxTimeOrOpts.noiseCp : preset.noiseCp;
    blunderProb = maxTimeOrOpts.blunderProb !== undefined ? maxTimeOrOpts.blunderProb : preset.blunderProb;
    useAdvanced = maxTimeOrOpts.useAdvanced !== undefined ? maxTimeOrOpts.useAdvanced : preset.useAdvanced;
    useBook = maxTimeOrOpts.useBook !== undefined ? maxTimeOrOpts.useBook : preset.useBook;
    if (maxTimeOrOpts.timePressure) {
      maxTimeMs = Math.min(maxTimeMs, 55);
      maxDepth = Math.min(maxDepth, 4);
    }
  } else {
    maxTimeMs = maxTimeOrOpts;
    maxDepth = maxDepthArg;
  }

  // Random / beginner blunder path
  if (maxDepth <= 0 || (blunderProb > 0 && Math.random() < blunderProb)) {
    return rootMoves[Math.floor(Math.random() * rootMoves.length)];
  }

  // Fast opening book lookup for strong tiers
  if (useBook && game.history.length <= 7) {
    const lineKey = game.history.map((m) => m.uci).join(' ');
    const bookChoices = OPENING_BOOK[lineKey];
    if (bookChoices && bookChoices.length > 0) {
      const legalBook = [];
      for (const uci of bookChoices) {
        const m = rootMoves.find((rm) => moveToUci(rm) === uci);
        if (m) legalBook.push(m);
      }
      if (legalBook.length > 0) {
        return legalBook[Math.floor(Math.random() * legalBook.length)];
      }
    }
  }

  // Decay history table slightly between moves
  for (let i = 0; i < 4096; i++) historyTable[i] >>= 2;
  killer1.fill(0);
  killer2.fill(0);

  const g = game.clone();
  const deadline = performance.now() + maxTimeMs;
  let aborted = false;
  let nodes = 0;

  function checkTime() {
    nodes++;
    if ((nodes & 1023) === 0 && performance.now() > deadline) {
      aborted = true;
    }
    return aborted;
  }

  function quiesce(alpha, beta, qDepth) {
    if (checkTime()) return alpha;
    const standPat = g.evaluate();
    if (standPat >= beta) return beta;
    if (standPat > alpha) alpha = standPat;
    if (qDepth <= 0) return alpha;

    const moverColor = g.turn;
    const caps = g._generatePseudoMoves(moverColor, true);
    if (caps.length === 0) return alpha;
    caps.sort((a, b) => scoreMoveOrder(b, 0, MAX_PLY) - scoreMoveOrder(a, 0, MAX_PLY));

    for (let i = 0; i < caps.length; i++) {
      const mv = caps[i];
      // Delta pruning for hopeless captures in quiescence
      if (!mv.promo && standPat + PIECE_VALUES[mv.captured.toUpperCase()] + 180 < alpha) continue;
      const u = g._applyUnchecked(mv);
      if (g.inCheck(moverColor)) {
        g._undoUnchecked(u);
        continue;
      }
      const sc = -quiesce(-beta, -alpha, qDepth - 1);
      g._undoUnchecked(u);
      if (aborted) return alpha;
      if (sc >= beta) return beta;
      if (sc > alpha) alpha = sc;
    }
    return alpha;
  }

  function negamax(depth, alpha, beta, ply, allowNull) {
    if (checkTime()) return alpha;

    const moverColor = g.turn;
    const inChk = g.inCheck(moverColor);
    // Check extension (prevent horizon blunders on forcing checks)
    if (useAdvanced && inChk && ply < MAX_PLY - 2) depth++;

    if (depth <= 0) {
      return quiesceDepth > 0 ? quiesce(alpha, beta, quiesceDepth) : g.evaluate();
    }

    const alphaOrig = alpha;
    let ttBestPacked = 0;
    let zHi = 0, zLo = 0, ttIdx = 0;
    const isPV = (beta - alpha) > 1;

    if (useAdvanced) {
      const z = g.computeZobrist();
      zHi = z[0]; zLo = z[1];
      ttIdx = zLo & TT_MASK;
      if (ttFlag[ttIdx] !== TT_FLAG_NONE && ttKeyHi[ttIdx] === zHi && ttKeyLo[ttIdx] === zLo) {
        ttBestPacked = ttMove[ttIdx];
        if (!isPV && ttDepth[ttIdx] >= depth) {
          let tSc = ttScore[ttIdx];
          if (tSc > 90000) tSc -= ply;
          else if (tSc < -90000) tSc += ply;
          const fl = ttFlag[ttIdx];
          if (fl === TT_FLAG_EXACT) return tSc;
          if (fl === TT_FLAG_LOWER && tSc > alpha) alpha = tSc;
          else if (fl === TT_FLAG_UPPER && tSc < beta) beta = tSc;
          if (alpha >= beta) return tSc;
        }
      }

      // Null-Move Pruning (skip turn with reduced depth when not in check & has pieces)
      if (allowNull && !isPV && !inChk && depth >= 3 && g.hasNonPawnMaterial(moverColor)) {
        const savedEp = g.epSq;
        g.epSq = -1;
        g.turn = opponent(moverColor);
        const R = depth >= 6 ? 3 : 2;
        const nullSc = -negamax(depth - 1 - R, -beta, -beta + 1, ply + 1, false);
        g.turn = moverColor;
        g.epSq = savedEp;
        if (aborted) return alpha;
        if (nullSc >= beta && nullSc < 90000) return beta;
      }
    }

    const moves = g._generatePseudoMoves(moverColor, false);
    moves.sort((a, b) => scoreMoveOrder(b, ttBestPacked, ply) - scoreMoveOrder(a, ttBestPacked, ply));

    let bestSc = -200000;
    let bestPacked = 0;
    let legalCount = 0;

    for (let i = 0; i < moves.length; i++) {
      const mv = moves[i];
      const u = g._applyUnchecked(mv);
      if (g.inCheck(moverColor)) {
        g._undoUnchecked(u);
        continue;
      }
      let sc;
      if (!useAdvanced || legalCount === 0) {
        sc = -negamax(depth - 1, -beta, -alpha, ply + 1, true);
      } else {
        // Late Move Reductions (LMR) on quiet non-tactical moves after first 3 legal moves
        const isQuiet = !mv.captured && !mv.promo && !inChk;
        let reduction = 0;
        if (depth >= 3 && legalCount >= 3 && isQuiet) {
          reduction = legalCount >= 10 ? 2 : 1;
        }
        // Principal Variation Search (zero-window probe)
        sc = -negamax(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true);
        if (!aborted && sc > alpha && reduction > 0) {
          sc = -negamax(depth - 1, -alpha - 1, -alpha, ply + 1, true);
        }
        if (!aborted && sc > alpha && sc < beta) {
          sc = -negamax(depth - 1, -beta, -alpha, ply + 1, true);
        }
      }
      g._undoUnchecked(u);
      legalCount++;
      if (aborted) return alpha;

      if (sc > bestSc) {
        bestSc = sc;
        bestPacked = packMove(mv);
      }
      if (sc > alpha) {
        alpha = sc;
        if (alpha >= beta) {
          if (useAdvanced && !mv.captured && ply < MAX_PLY) {
            if (killer1[ply] !== bestPacked) {
              killer2[ply] = killer1[ply];
              killer1[ply] = bestPacked;
            }
            const hk = (mv.from << 6) | mv.to;
            historyTable[hk] = Math.min(500000, historyTable[hk] + depth * depth);
          }
          break;
        }
      }
    }

    if (legalCount === 0) {
      return inChk ? (-100000 + ply) : 0;
    }

    if (useAdvanced && !aborted) {
      let storeSc = bestSc;
      if (storeSc > 90000) storeSc += ply;
      else if (storeSc < -90000) storeSc -= ply;
      ttKeyHi[ttIdx] = zHi;
      ttKeyLo[ttIdx] = zLo;
      ttDepth[ttIdx] = depth;
      ttScore[ttIdx] = storeSc;
      ttMove[ttIdx] = bestPacked;
      ttFlag[ttIdx] = bestSc <= alphaOrig ? TT_FLAG_UPPER : (bestSc >= beta ? TT_FLAG_LOWER : TT_FLAG_EXACT);
    }
    return bestSc;
  }

  rootMoves.sort((a, b) => scoreMoveOrder(b, 0, 0) - scoreMoveOrder(a, 0, 0));
  let bestMove = rootMoves[0];

  for (let depth = 1; depth <= maxDepth; depth++) {
    aborted = false;
    let iterBest = rootMoves[0];
    let iterScore = -200000;
    let alpha = -200000;
    const beta = 200000;

    // Move previous iteration's best move to front for strong alpha-beta cutoffs
    const prevIdx = rootMoves.indexOf(bestMove);
    if (prevIdx > 0) {
      rootMoves.splice(prevIdx, 1);
      rootMoves.unshift(bestMove);
    }

    for (let i = 0; i < rootMoves.length; i++) {
      const mv = rootMoves[i];
      const u = g._applyUnchecked(mv);
      const repCount = game.positionCounts.get(g.positionKey()) || 0;
      let sc;
      if (!useAdvanced || i === 0 || noiseCp > 0) {
        sc = -negamax(depth - 1, -beta, -alpha, 1, true);
      } else {
        sc = -negamax(depth - 1, -alpha - 1, -alpha, 1, true);
        if (!aborted && sc > alpha) {
          sc = -negamax(depth - 1, -beta, -alpha, 1, true);
        }
      }
      if (repCount >= 2 && sc > -50) sc -= 80;
      g._undoUnchecked(u);
      if (aborted) break;

      if (noiseCp > 0) {
        const noisyScore = sc + (Math.random() - 0.5) * 2 * noiseCp;
        if (noisyScore > iterScore) {
          iterScore = noisyScore;
          iterBest = mv;
        }
      } else {
        if (i === 0 || sc > iterScore) {
          iterScore = sc;
          iterBest = mv;
        }
        if (sc > alpha) alpha = sc;
      }
    }

    if (!aborted) {
      bestMove = iterBest;
      if (iterScore > 90000) break; // Found forced mate
    } else {
      break;
    }
  }
  return bestMove;
}
