/*
 * ChessBench Native C99 Bitboard Chess Engine (fast_engine.c)
 *
 * Zero-dependency, GIL-free high-speed alpha-beta + PeSTO tapered evaluation engine
 * designed for low-latency robotic bullet chess (~2M-5M nodes/sec -> depth 7-10 in 30-60 ms).
 */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

/* Piece indices */
enum {
    WP = 0, WN = 1, WB = 2, WR = 3, WQ = 4, WK = 5,
    BP = 6, BN = 7, BB = 8, BR = 9, BQ = 10, BK = 11,
    NO_PIECE = 12
};

enum { WHITE = 0, BLACK = 1 };

/* Move flags */
enum {
    MV_NORMAL = 0,
    MV_EP = 1,
    MV_CASTLE = 2,
    MV_DBL_PAWN = 3
};

/* Promotion codes (1..4) */
enum {
    PROMO_NONE = 0,
    PROMO_N = 1,
    PROMO_B = 2,
    PROMO_R = 3,
    PROMO_Q = 4
};

#define MAKE_MOVE(f, t, pr, fl) \
    ((uint32_t)((f) | ((t) << 6) | ((pr) << 12) | ((fl) << 15)))
#define MV_FROM(m)  ((int)((m) & 63))
#define MV_TO(m)    ((int)(((m) >> 6) & 63))
#define MV_PROMO(m) ((int)(((m) >> 12) & 7))
#define MV_FLAG(m)  ((int)(((m) >> 15) & 3))

#define INF_SCORE  30000
#define MATE_SCORE 29000
#define MATE_BOUND 28000
#define MAX_PLY    64
#define MAX_HIST   1024

static inline int lsb(uint64_t b) { return __builtin_ctzll(b); }
static inline int msb(uint64_t b) { return 63 - __builtin_clzll(b); }
static inline int popcnt(uint64_t b) { return __builtin_popcountll(b); }
static inline int pop_lsb(uint64_t *b) {
    int sq = __builtin_ctzll(*b);
    *b &= *b - 1;
    return sq;
}

/* Precomputed attack & mask tables */
static int g_tables_ready = 0;
static uint64_t KNIGHT_ATT[64];
static uint64_t KING_ATT[64];
static uint64_t PAWN_ATT[2][64];
/* Directions: 0=N, 1=S, 2=E, 3=W, 4=NE, 5=NW, 6=SE, 7=SW */
static uint64_t RAY_ATT[8][64];
static uint64_t FILE_MASK[8];
static uint64_t ADJ_FILE_MASK[8];
static uint64_t PASSED_MASK[2][64];
static uint64_t KING_ZONE[2][64];

/* Zobrist keys */
static uint64_t Z_PIECE[12][64];
static uint64_t Z_SIDE;
static uint64_t Z_CASTLE[16];
static uint64_t Z_EP[65];

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* PeSTO Tapered Piece Values (MG, EG) */
static const int MG_VAL[6] = { 82, 337, 365, 477, 1025, 0 };
static const int EG_VAL[6] = { 94, 281, 297, 512,  936, 0 };
static const int SEE_VAL[7] = { 100, 320, 330, 500, 950, 20000, 0 };

/* PeSTO Piece-Square Tables (Rank 8 -> Rank 1, White perspective) */
static const int MG_PST_RAW[6][64] = {
    /* Pawn */
    {
          0,   0,   0,   0,   0,   0,   0,   0,
         98, 134,  61,  95,  68, 126,  34, -11,
         -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    /* Knight */
    {
       -167, -89, -34, -49,  61, -97, -15,-107,
        -73, -41,  72,  36,  23,  62,   7, -17,
        -47,  60,  37,  65,  84, 129,  73,  44,
         -9,  17,  19,  53,  37,  69,  18,  22,
        -13,   4,  16,  13,  28,  19,  21,  -8,
        -23,  -9,  12,  10,  19,  17,  25, -16,
        -29, -53, -12,  -3,  -1,  18, -14, -19,
       -105, -21, -58, -33, -17, -28, -19, -23
    },
    /* Bishop */
    {
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
         -4,   5,  19,  50,  37,  37,   7,  -2,
         -6,  13,  13,  26,  34,  12,  10,   4,
          0,  15,  15,  15,  14,  27,  18,  10,
          4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21
    },
    /* Rook */
    {
         32,  42,  32,  51,  63,   9,  31,  43,
         27,  32,  58,  62,  80,  67,  26,  44,
         -5,  19,  26,  36,  17,  45,  61,  16,
        -24, -11,   7,  26,  24,  35,  -8, -20,
        -36, -26, -12,  -1,   9,  -7,   6, -23,
        -45, -25, -16, -17,   3,   0,  -5, -33,
        -44, -16, -20,  -9,  -1,  11,  -6, -71,
        -19, -13,   1,  17,  16,   7, -37, -26
    },
    /* Queen */
    {
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
         -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
         -1, -18,  -9,  10, -15, -25, -31, -50
    },
    /* King */
    {
        -65,  23,  16, -15, -56, -34,   2,  13,
         29,  -1, -20,  -7,  -8,  -4, -38, -29,
         -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
          1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14
    }
};

static const int EG_PST_RAW[6][64] = {
    /* Pawn */
    {
          0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
         94, 100,  85,  67,  56,  53,  82,  84,
         32,  24,  13,   5,  -2,   4,  17,  17,
         13,   9,  -3,  -7,  -7,  -8,   3,  -1,
          4,   7,  -6,   1,   0,  -5,  -1,  -8,
         13,   8,   8,  10,  13,   0,   2,  -7,
          0,   0,   0,   0,   0,   0,   0,   0
    },
    /* Knight */
    {
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64
    },
    /* Bishop */
    {
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
         -8,  -4,   7, -12,  -3, -13,  -4, -14,
          2,  -8,   0,  -1,  -2,   6,   0,   4,
         -3,   9,  12,   9,  14,  10,   3,   2,
         -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17
    },
    /* Rook */
    {
         13,  10,  18,  15,  12,  12,   8,   5,
         11,  13,  13,  11,  -3,   3,   8,   3,
          7,   7,   7,   5,   4,  -3,  -5,  -3,
          4,   3,  13,   1,   2,   1,  -1,   2,
          3,   5,   8,   4,  -5,  -6,  -8, -11,
         -4,   0,  -5,  -1,  -7, -12,  -8, -16,
         -6,  -6,   0,   2,  -9,  -9, -11,  -3,
         -9,   2,   3,  -1,  -5, -13,   4, -20
    },
    /* Queen */
    {
         -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
          3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41
    },
    /* King */
    {
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
         10,  17,  23,  15,  20,  45,  44,  13,
         -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43
    }
};

static int MG_TABLE[12][64];
static int EG_TABLE[12][64];
static int CENTER_MANHATTAN[64];
static const int PASSED_MG[8] = { 0, 5, 10, 20, 35, 60, 100, 0 };
static const int PASSED_EG[8] = { 0, 12, 22, 38, 65, 110, 175, 0 };

/* Castling mask per square: bit0=WK, bit1=WQ, bit2=BK, bit3=BQ */
static const uint8_t CASTLE_MASK[64] = {
    13,15,15,15,12,15,15,14,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,
     7,15,15,15, 3,15,15,11
};

static void init_tables(void) {
    if (g_tables_ready) return;
    g_tables_ready = 1;

    uint64_t rng = 0x20261213C4E55B01ULL;
    for (int p = 0; p < 12; p++)
        for (int s = 0; s < 64; s++)
            Z_PIECE[p][s] = splitmix64(&rng);
    Z_SIDE = splitmix64(&rng);
    for (int i = 0; i < 16; i++) Z_CASTLE[i] = splitmix64(&rng);
    for (int i = 0; i < 65; i++) Z_EP[i] = splitmix64(&rng);

    for (int f = 0; f < 8; f++) {
        uint64_t fm = 0;
        for (int r = 0; r < 8; r++) fm |= 1ULL << (r * 8 + f);
        FILE_MASK[f] = fm;
    }
    for (int f = 0; f < 8; f++) {
        ADJ_FILE_MASK[f] = (f > 0 ? FILE_MASK[f - 1] : 0ULL) | (f < 7 ? FILE_MASK[f + 1] : 0ULL);
    }

    static const int kn_df[8] = { -2,-1, 1, 2, 2, 1,-1,-2 };
    static const int kn_dr[8] = { -1,-2,-2,-1, 1, 2, 2, 1 };
    static const int dir_df[8] = {  0,  0,  1, -1,  1, -1,  1, -1 };
    static const int dir_dr[8] = {  1, -1,  0,  0,  1,  1, -1, -1 };

    for (int sq = 0; sq < 64; sq++) {
        int f = sq & 7, r = sq >> 3;

        /* Knight */
        uint64_t ka = 0;
        for (int i = 0; i < 8; i++) {
            int nf = f + kn_df[i], nr = r + kn_dr[i];
            if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) ka |= 1ULL << (nr * 8 + nf);
        }
        KNIGHT_ATT[sq] = ka;

        /* King */
        uint64_t kga = 0;
        for (int df = -1; df <= 1; df++) {
            for (int dr = -1; dr <= 1; dr++) {
                if (df == 0 && dr == 0) continue;
                int nf = f + df, nr = r + dr;
                if (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) kga |= 1ULL << (nr * 8 + nf);
            }
        }
        KING_ATT[sq] = kga;

        /* King zone (3x3 around king + 1 rank forward) */
        uint64_t kz_w = kga | (1ULL << sq);
        if (r < 6) kz_w |= (kga << 8);
        KING_ZONE[WHITE][sq] = kz_w;
        uint64_t kz_b = kga | (1ULL << sq);
        if (r > 1) kz_b |= (kga >> 8);
        KING_ZONE[BLACK][sq] = kz_b;

        /* Pawn attacks */
        uint64_t paw = 0, pab = 0;
        if (r < 7) {
            if (f > 0) paw |= 1ULL << ((r + 1) * 8 + f - 1);
            if (f < 7) paw |= 1ULL << ((r + 1) * 8 + f + 1);
        }
        if (r > 0) {
            if (f > 0) pab |= 1ULL << ((r - 1) * 8 + f - 1);
            if (f < 7) pab |= 1ULL << ((r - 1) * 8 + f + 1);
        }
        PAWN_ATT[WHITE][sq] = paw;
        PAWN_ATT[BLACK][sq] = pab;

        /* Sliding rays */
        for (int d = 0; d < 8; d++) {
            uint64_t ray = 0;
            int nf = f + dir_df[d], nr = r + dir_dr[d];
            while (nf >= 0 && nf < 8 && nr >= 0 && nr < 8) {
                ray |= 1ULL << (nr * 8 + nf);
                nf += dir_df[d];
                nr += dir_dr[d];
            }
            RAY_ATT[d][sq] = ray;
        }

        /* Passed pawn masks */
        uint64_t span = FILE_MASK[f] | ADJ_FILE_MASK[f];
        uint64_t ahead_w = 0, ahead_b = 0;
        for (int rr = r + 1; rr < 8; rr++) ahead_w |= (0xFFULL << (rr * 8));
        for (int rr = r - 1; rr >= 0; rr--) ahead_b |= (0xFFULL << (rr * 8));
        PASSED_MASK[WHITE][sq] = span & ahead_w;
        PASSED_MASK[BLACK][sq] = span & ahead_b;

        /* Center Manhattan distance */
        int dfc = (f <= 3) ? (3 - f) : (f - 4);
        int drc = (r <= 3) ? (3 - r) : (r - 4);
        CENTER_MANHATTAN[sq] = dfc + drc;

        /* PeSTO PSTs indexed directly by sq = rank*8 + file */
        int w_idx = (7 - r) * 8 + f;
        int b_idx = r * 8 + f;
        for (int pt = 0; pt < 6; pt++) {
            MG_TABLE[pt][sq]     = MG_VAL[pt] + MG_PST_RAW[pt][w_idx];
            EG_TABLE[pt][sq]     = EG_VAL[pt] + EG_PST_RAW[pt][w_idx];
            MG_TABLE[pt + 6][sq] = MG_VAL[pt] + MG_PST_RAW[pt][b_idx];
            EG_TABLE[pt + 6][sq] = EG_VAL[pt] + EG_PST_RAW[pt][b_idx];
        }
    }
}

/* Sliding attack helpers (classical ray scan with hardware BSF/BSR) */
static inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    uint64_t att = 0, b;
    /* NE (+9, positive -> lsb) */
    b = RAY_ATT[4][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[4][lsb(b & occ)];
    /* NW (+7, positive -> lsb) */
    b = RAY_ATT[5][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[5][lsb(b & occ)];
    /* SE (-7, negative -> msb) */
    b = RAY_ATT[6][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[6][msb(b & occ)];
    /* SW (-9, negative -> msb) */
    b = RAY_ATT[7][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[7][msb(b & occ)];
    return att;
}

static inline uint64_t rook_attacks(int sq, uint64_t occ) {
    uint64_t att = 0, b;
    /* N (+8 -> lsb) */
    b = RAY_ATT[0][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[0][lsb(b & occ)];
    /* E (+1 -> lsb) */
    b = RAY_ATT[2][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[2][lsb(b & occ)];
    /* S (-8 -> msb) */
    b = RAY_ATT[1][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[1][msb(b & occ)];
    /* W (-1 -> msb) */
    b = RAY_ATT[3][sq]; att |= b;
    if (b & occ) att ^= RAY_ATT[3][msb(b & occ)];
    return att;
}

/* Position representation */
typedef struct {
    uint8_t captured;
    uint8_t castle;
    uint8_t ep_sq;
    uint8_t halfmove;
    uint64_t hash;
} Undo;

typedef struct {
    uint64_t bb[12];
    uint64_t occ[3];
    uint8_t board[64];
    int side;
    uint8_t castle;   /* bit0=WK, bit1=WQ, bit2=BK, bit3=BQ */
    uint8_t ep_sq;    /* 0..63 or 64 if none */
    uint8_t halfmove;
    uint64_t hash;
    int hist_len;
    uint64_t hash_hist[MAX_HIST];
} Pos;

static uint64_t compute_hash(const Pos *pos) {
    uint64_t h = 0;
    for (int sq = 0; sq < 64; sq++) {
        uint8_t p = pos->board[sq];
        if (p != NO_PIECE) h ^= Z_PIECE[p][sq];
    }
    if (pos->side == BLACK) h ^= Z_SIDE;
    h ^= Z_CASTLE[pos->castle];
    h ^= Z_EP[pos->ep_sq];
    return h;
}

static int parse_fen(Pos *pos, const char *fen) {
    memset(pos, 0, sizeof(Pos));
    for (int i = 0; i < 64; i++) pos->board[i] = NO_PIECE;
    pos->ep_sq = 64;

    const char *p = fen;
    int r = 7, f = 0;
    while (*p && *p != ' ') {
        if (*p == '/') {
            r--; f = 0;
        } else if (*p >= '1' && *p <= '8') {
            f += *p - '0';
        } else {
            uint8_t pc = NO_PIECE;
            switch (*p) {
                case 'P': pc = WP; break; case 'N': pc = WN; break;
                case 'B': pc = WB; break; case 'R': pc = WR; break;
                case 'Q': pc = WQ; break; case 'K': pc = WK; break;
                case 'p': pc = BP; break; case 'n': pc = BN; break;
                case 'b': pc = BB; break; case 'r': pc = BR; break;
                case 'q': pc = BQ; break; case 'k': pc = BK; break;
                default: return 0;
            }
            int sq = r * 8 + f;
            pos->board[sq] = pc;
            pos->bb[pc] |= 1ULL << sq;
            pos->occ[pc >= 6 ? BLACK : WHITE] |= 1ULL << sq;
            f++;
        }
        p++;
    }
    pos->occ[2] = pos->occ[0] | pos->occ[1];

    if (*p == ' ') p++;
    pos->side = (*p == 'b') ? BLACK : WHITE;
    while (*p && *p != ' ') p++;
    if (*p == ' ') p++;

    pos->castle = 0;
    while (*p && *p != ' ') {
        if (*p == 'K') pos->castle |= 1;
        else if (*p == 'Q') pos->castle |= 2;
        else if (*p == 'k') pos->castle |= 4;
        else if (*p == 'q') pos->castle |= 8;
        p++;
    }
    if (*p == ' ') p++;

    if (*p >= 'a' && *p <= 'h' && p[1] >= '1' && p[1] <= '8') {
        pos->ep_sq = (uint8_t)((p[1] - '1') * 8 + (p[0] - 'a'));
    }
    while (*p && *p != ' ') p++;
    if (*p == ' ') {
        p++;
        pos->halfmove = (uint8_t)atoi(p);
    }

    pos->hash = compute_hash(pos);
    pos->hist_len = 0;
    return 1;
}

static inline int is_attacked(const Pos *pos, int sq, int by_side) {
    int off = by_side * 6;
    /* Pawns attacking `sq` sit on squares attacked by opposite-colored pawn at `sq` */
    if (PAWN_ATT[by_side ^ 1][sq] & pos->bb[off + 0]) return 1;
    if (KNIGHT_ATT[sq] & pos->bb[off + 1]) return 1;
    if (KING_ATT[sq] & pos->bb[off + 5]) return 1;
    uint64_t bq = pos->bb[off + 2] | pos->bb[off + 4];
    if (bq && (bishop_attacks(sq, pos->occ[2]) & bq)) return 1;
    uint64_t rq = pos->bb[off + 3] | pos->bb[off + 4];
    if (rq && (rook_attacks(sq, pos->occ[2]) & rq)) return 1;
    return 0;
}

static inline int in_check(const Pos *pos, int side) {
    uint64_t kbb = pos->bb[side * 6 + 5];
    if (!kbb) return 0;
    return is_attacked(pos, lsb(kbb), side ^ 1);
}

static inline void put_piece(Pos *pos, int sq, uint8_t pc) {
    uint64_t m = 1ULL << sq;
    pos->board[sq] = pc;
    pos->bb[pc] |= m;
    pos->occ[pc >= 6 ? BLACK : WHITE] |= m;
    pos->occ[2] |= m;
    pos->hash ^= Z_PIECE[pc][sq];
}

static inline void remove_piece(Pos *pos, int sq, uint8_t pc) {
    uint64_t m = ~(1ULL << sq);
    pos->board[sq] = NO_PIECE;
    pos->bb[pc] &= m;
    pos->occ[pc >= 6 ? BLACK : WHITE] &= m;
    pos->occ[2] &= m;
    pos->hash ^= Z_PIECE[pc][sq];
}

static inline void move_piece(Pos *pos, int from, int to, uint8_t pc) {
    uint64_t m = (1ULL << from) | (1ULL << to);
    pos->board[from] = NO_PIECE;
    pos->board[to] = pc;
    pos->bb[pc] ^= m;
    pos->occ[pc >= 6 ? BLACK : WHITE] ^= m;
    pos->occ[2] ^= m;
    pos->hash ^= Z_PIECE[pc][from] ^ Z_PIECE[pc][to];
}

static inline void make_move(Pos *pos, uint32_t mv, Undo *u) {
    int from = MV_FROM(mv), to = MV_TO(mv), promo = MV_PROMO(mv), flag = MV_FLAG(mv);
    int us = pos->side;
    uint8_t pc = pos->board[from];
    uint8_t cap = (flag == MV_EP) ? (uint8_t)((us ^ 1) * 6) : pos->board[to];

    u->captured = cap;
    u->castle = pos->castle;
    u->ep_sq = pos->ep_sq;
    u->halfmove = pos->halfmove;
    u->hash = pos->hash;

    if (pos->hist_len < MAX_HIST) pos->hash_hist[pos->hist_len++] = pos->hash;

    pos->hash ^= Z_CASTLE[pos->castle] ^ Z_EP[pos->ep_sq];
    pos->ep_sq = 64;
    pos->castle &= CASTLE_MASK[from] & CASTLE_MASK[to];

    if (pc == WP || pc == BP || cap != NO_PIECE) pos->halfmove = 0;
    else pos->halfmove++;

    if (flag == MV_EP) {
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        remove_piece(pos, cap_sq, cap);
        move_piece(pos, from, to, pc);
    } else if (flag == MV_CASTLE) {
        move_piece(pos, from, to, pc);
        if (to == 6)       move_piece(pos, 7, 5, WR);
        else if (to == 2)  move_piece(pos, 0, 3, WR);
        else if (to == 62) move_piece(pos, 63, 61, BR);
        else if (to == 58) move_piece(pos, 56, 59, BR);
    } else {
        if (cap != NO_PIECE) remove_piece(pos, to, cap);
        if (promo != PROMO_NONE) {
            remove_piece(pos, from, pc);
            put_piece(pos, to, (uint8_t)(us * 6 + promo));
        } else {
            move_piece(pos, from, to, pc);
        }
        if (flag == MV_DBL_PAWN) {
            pos->ep_sq = (uint8_t)((from + to) >> 1);
        }
    }

    pos->side ^= 1;
    pos->hash ^= Z_SIDE ^ Z_CASTLE[pos->castle] ^ Z_EP[pos->ep_sq];
}

static inline void unmake_move(Pos *pos, uint32_t mv, const Undo *u) {
    int from = MV_FROM(mv), to = MV_TO(mv), promo = MV_PROMO(mv), flag = MV_FLAG(mv);
    pos->side ^= 1;
    int us = pos->side;
    if (pos->hist_len > 0) pos->hist_len--;

    if (flag == MV_EP) {
        uint8_t pc = pos->board[to];
        move_piece(pos, to, from, pc);
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        put_piece(pos, cap_sq, u->captured);
    } else if (flag == MV_CASTLE) {
        uint8_t pc = pos->board[to];
        move_piece(pos, to, from, pc);
        if (to == 6)       move_piece(pos, 5, 7, WR);
        else if (to == 2)  move_piece(pos, 3, 0, WR);
        else if (to == 62) move_piece(pos, 61, 63, BR);
        else if (to == 58) move_piece(pos, 59, 56, BR);
    } else {
        if (promo != PROMO_NONE) {
            remove_piece(pos, to, pos->board[to]);
            put_piece(pos, from, (uint8_t)(us * 6));
        } else {
            move_piece(pos, to, from, pos->board[to]);
        }
        if (u->captured != NO_PIECE) {
            put_piece(pos, to, u->captured);
        }
    }

    pos->castle = u->castle;
    pos->ep_sq = u->ep_sq;
    pos->halfmove = u->halfmove;
    pos->hash = u->hash;
}

static inline void make_null_move(Pos *pos, Undo *u) {
    u->captured = NO_PIECE;
    u->castle = pos->castle;
    u->ep_sq = pos->ep_sq;
    u->halfmove = pos->halfmove;
    u->hash = pos->hash;
    if (pos->hist_len < MAX_HIST) pos->hash_hist[pos->hist_len++] = pos->hash;
    pos->hash ^= Z_EP[pos->ep_sq] ^ Z_SIDE;
    pos->ep_sq = 64;
    pos->hash ^= Z_EP[64];
    pos->side ^= 1;
}

static inline void unmake_null_move(Pos *pos, const Undo *u) {
    pos->side ^= 1;
    if (pos->hist_len > 0) pos->hist_len--;
    pos->ep_sq = u->ep_sq;
    pos->hash = u->hash;
}

/* Pseudo-legal move generator (all moves or tactical captures+promotions only) */
static int gen_moves(const Pos *pos, uint32_t *moves, int tactical_only) {
    int n = 0;
    int us = pos->side, them = us ^ 1;
    int off = us * 6;
    uint64_t our_occ = pos->occ[us], their_occ = pos->occ[them], all_occ = pos->occ[2];
    uint64_t empty = ~all_occ;

    /* Pawns */
    uint64_t pawns = pos->bb[off + 0];
    if (us == WHITE) {
        /* Single pushes */
        uint64_t push1 = (pawns << 8) & empty;
        uint64_t promo_push = push1 & 0xFF00000000000000ULL;
        uint64_t quiet_push = push1 & ~0xFF00000000000000ULL;
        while (promo_push) {
            int to = pop_lsb(&promo_push);
            moves[n++] = MAKE_MOVE(to - 8, to, PROMO_Q, MV_NORMAL);
            moves[n++] = MAKE_MOVE(to - 8, to, PROMO_N, MV_NORMAL);
            if (!tactical_only) {
                moves[n++] = MAKE_MOVE(to - 8, to, PROMO_R, MV_NORMAL);
                moves[n++] = MAKE_MOVE(to - 8, to, PROMO_B, MV_NORMAL);
            }
        }
        if (!tactical_only) {
            uint64_t push2 = ((quiet_push & 0x0000000000FF0000ULL) << 8) & empty;
            while (quiet_push) {
                int to = pop_lsb(&quiet_push);
                moves[n++] = MAKE_MOVE(to - 8, to, PROMO_NONE, MV_NORMAL);
            }
            while (push2) {
                int to = pop_lsb(&push2);
                moves[n++] = MAKE_MOVE(to - 16, to, PROMO_NONE, MV_DBL_PAWN);
            }
        }
        /* Captures left (+7) & right (+9) */
        uint64_t cap_l = ((pawns & ~FILE_MASK[0]) << 7) & their_occ;
        uint64_t cap_r = ((pawns & ~FILE_MASK[7]) << 9) & their_occ;
        while (cap_l) {
            int to = pop_lsb(&cap_l);
            if (to >= 56) {
                moves[n++] = MAKE_MOVE(to - 7, to, PROMO_Q, MV_NORMAL);
                moves[n++] = MAKE_MOVE(to - 7, to, PROMO_N, MV_NORMAL);
                if (!tactical_only) {
                    moves[n++] = MAKE_MOVE(to - 7, to, PROMO_R, MV_NORMAL);
                    moves[n++] = MAKE_MOVE(to - 7, to, PROMO_B, MV_NORMAL);
                }
            } else {
                moves[n++] = MAKE_MOVE(to - 7, to, PROMO_NONE, MV_NORMAL);
            }
        }
        while (cap_r) {
            int to = pop_lsb(&cap_r);
            if (to >= 56) {
                moves[n++] = MAKE_MOVE(to - 9, to, PROMO_Q, MV_NORMAL);
                moves[n++] = MAKE_MOVE(to - 9, to, PROMO_N, MV_NORMAL);
                if (!tactical_only) {
                    moves[n++] = MAKE_MOVE(to - 9, to, PROMO_R, MV_NORMAL);
                    moves[n++] = MAKE_MOVE(to - 9, to, PROMO_B, MV_NORMAL);
                }
            } else {
                moves[n++] = MAKE_MOVE(to - 9, to, PROMO_NONE, MV_NORMAL);
            }
        }
        if (pos->ep_sq < 64) {
            uint64_t ep_att = PAWN_ATT[BLACK][pos->ep_sq] & pawns;
            while (ep_att) {
                int from = pop_lsb(&ep_att);
                moves[n++] = MAKE_MOVE(from, pos->ep_sq, PROMO_NONE, MV_EP);
            }
        }
    } else {
        /* Black pawns */
        uint64_t push1 = (pawns >> 8) & empty;
        uint64_t promo_push = push1 & 0x00000000000000FFULL;
        uint64_t quiet_push = push1 & ~0x00000000000000FFULL;
        while (promo_push) {
            int to = pop_lsb(&promo_push);
            moves[n++] = MAKE_MOVE(to + 8, to, PROMO_Q, MV_NORMAL);
            moves[n++] = MAKE_MOVE(to + 8, to, PROMO_N, MV_NORMAL);
            if (!tactical_only) {
                moves[n++] = MAKE_MOVE(to + 8, to, PROMO_R, MV_NORMAL);
                moves[n++] = MAKE_MOVE(to + 8, to, PROMO_B, MV_NORMAL);
            }
        }
        if (!tactical_only) {
            uint64_t push2 = ((quiet_push & 0x0000FF0000000000ULL) >> 8) & empty;
            while (quiet_push) {
                int to = pop_lsb(&quiet_push);
                moves[n++] = MAKE_MOVE(to + 8, to, PROMO_NONE, MV_NORMAL);
            }
            while (push2) {
                int to = pop_lsb(&push2);
                moves[n++] = MAKE_MOVE(to + 16, to, PROMO_NONE, MV_DBL_PAWN);
            }
        }
        uint64_t cap_l = ((pawns & ~FILE_MASK[7]) >> 7) & their_occ;
        uint64_t cap_r = ((pawns & ~FILE_MASK[0]) >> 9) & their_occ;
        while (cap_l) {
            int to = pop_lsb(&cap_l);
            if (to <= 7) {
                moves[n++] = MAKE_MOVE(to + 7, to, PROMO_Q, MV_NORMAL);
                moves[n++] = MAKE_MOVE(to + 7, to, PROMO_N, MV_NORMAL);
                if (!tactical_only) {
                    moves[n++] = MAKE_MOVE(to + 7, to, PROMO_R, MV_NORMAL);
                    moves[n++] = MAKE_MOVE(to + 7, to, PROMO_B, MV_NORMAL);
                }
            } else {
                moves[n++] = MAKE_MOVE(to + 7, to, PROMO_NONE, MV_NORMAL);
            }
        }
        while (cap_r) {
            int to = pop_lsb(&cap_r);
            if (to <= 7) {
                moves[n++] = MAKE_MOVE(to + 9, to, PROMO_Q, MV_NORMAL);
                moves[n++] = MAKE_MOVE(to + 9, to, PROMO_N, MV_NORMAL);
                if (!tactical_only) {
                    moves[n++] = MAKE_MOVE(to + 9, to, PROMO_R, MV_NORMAL);
                    moves[n++] = MAKE_MOVE(to + 9, to, PROMO_B, MV_NORMAL);
                }
            } else {
                moves[n++] = MAKE_MOVE(to + 9, to, PROMO_NONE, MV_NORMAL);
            }
        }
        if (pos->ep_sq < 64) {
            uint64_t ep_att = PAWN_ATT[WHITE][pos->ep_sq] & pawns;
            while (ep_att) {
                int from = pop_lsb(&ep_att);
                moves[n++] = MAKE_MOVE(from, pos->ep_sq, PROMO_NONE, MV_EP);
            }
        }
    }

    uint64_t target_mask = tactical_only ? their_occ : ~our_occ;

    /* Knights */
    uint64_t b = pos->bb[off + 1];
    while (b) {
        int from = pop_lsb(&b);
        uint64_t att = KNIGHT_ATT[from] & target_mask;
        while (att) moves[n++] = MAKE_MOVE(from, pop_lsb(&att), PROMO_NONE, MV_NORMAL);
    }
    /* Bishops */
    b = pos->bb[off + 2];
    while (b) {
        int from = pop_lsb(&b);
        uint64_t att = bishop_attacks(from, all_occ) & target_mask;
        while (att) moves[n++] = MAKE_MOVE(from, pop_lsb(&att), PROMO_NONE, MV_NORMAL);
    }
    /* Rooks */
    b = pos->bb[off + 3];
    while (b) {
        int from = pop_lsb(&b);
        uint64_t att = rook_attacks(from, all_occ) & target_mask;
        while (att) moves[n++] = MAKE_MOVE(from, pop_lsb(&att), PROMO_NONE, MV_NORMAL);
    }
    /* Queens */
    b = pos->bb[off + 4];
    while (b) {
        int from = pop_lsb(&b);
        uint64_t att = (bishop_attacks(from, all_occ) | rook_attacks(from, all_occ)) & target_mask;
        while (att) moves[n++] = MAKE_MOVE(from, pop_lsb(&att), PROMO_NONE, MV_NORMAL);
    }
    /* King */
    b = pos->bb[off + 5];
    if (b) {
        int from = lsb(b);
        uint64_t att = KING_ATT[from] & target_mask;
        while (att) moves[n++] = MAKE_MOVE(from, pop_lsb(&att), PROMO_NONE, MV_NORMAL);

        /* Castling */
        if (!tactical_only) {
            if (us == WHITE && from == 4) {
                if ((pos->castle & 1) && !(all_occ & 0x60ULL) &&
                    !is_attacked(pos, 4, BLACK) && !is_attacked(pos, 5, BLACK) && !is_attacked(pos, 6, BLACK)) {
                    moves[n++] = MAKE_MOVE(4, 6, PROMO_NONE, MV_CASTLE);
                }
                if ((pos->castle & 2) && !(all_occ & 0x0EULL) &&
                    !is_attacked(pos, 4, BLACK) && !is_attacked(pos, 3, BLACK) && !is_attacked(pos, 2, BLACK)) {
                    moves[n++] = MAKE_MOVE(4, 2, PROMO_NONE, MV_CASTLE);
                }
            } else if (us == BLACK && from == 60) {
                if ((pos->castle & 4) && !(all_occ & (0x60ULL << 56)) &&
                    !is_attacked(pos, 60, WHITE) && !is_attacked(pos, 61, WHITE) && !is_attacked(pos, 62, WHITE)) {
                    moves[n++] = MAKE_MOVE(60, 62, PROMO_NONE, MV_CASTLE);
                }
                if ((pos->castle & 8) && !(all_occ & (0x0EULL << 56)) &&
                    !is_attacked(pos, 60, WHITE) && !is_attacked(pos, 59, WHITE) && !is_attacked(pos, 58, WHITE)) {
                    moves[n++] = MAKE_MOVE(60, 58, PROMO_NONE, MV_CASTLE);
                }
            }
        }
    }
    return n;
}

/* Static Exchange Evaluation (SEE) for capture pruning & ordering */
static uint64_t attackers_to(const Pos *pos, int sq, uint64_t occ) {
    uint64_t bq = pos->bb[WB] | pos->bb[WQ] | pos->bb[BB] | pos->bb[BQ];
    uint64_t rq = pos->bb[WR] | pos->bb[WQ] | pos->bb[BR] | pos->bb[BQ];
    return (PAWN_ATT[BLACK][sq] & pos->bb[WP])
         | (PAWN_ATT[WHITE][sq] & pos->bb[BP])
         | (KNIGHT_ATT[sq] & (pos->bb[WN] | pos->bb[BN]))
         | (KING_ATT[sq] & (pos->bb[WK] | pos->bb[BK]))
         | (bishop_attacks(sq, occ) & bq)
         | (rook_attacks(sq, occ) & rq);
}

static int see_eval(const Pos *pos, uint32_t mv) {
    int from = MV_FROM(mv), to = MV_TO(mv), flag = MV_FLAG(mv), promo = MV_PROMO(mv);
    int gain[32];
    int d = 0;

    uint8_t att_pc = pos->board[from];
    int att_pt = att_pc % 6;
    uint8_t cap_pc = (flag == MV_EP) ? WP : pos->board[to];
    int cap_pt = (cap_pc == NO_PIECE) ? 6 : (cap_pc % 6);

    gain[0] = SEE_VAL[cap_pt];
    if (promo != PROMO_NONE) {
        gain[0] += SEE_VAL[promo] - SEE_VAL[0];
        att_pt = promo;
    }

    uint64_t occ = pos->occ[2] ^ (1ULL << from);
    if (flag == MV_EP) {
        int ep_cap = (pos->side == WHITE) ? (to - 8) : (to + 8);
        occ ^= (1ULL << ep_cap);
    }

    int side = pos->side ^ 1;
    uint64_t bq = pos->bb[WB] | pos->bb[WQ] | pos->bb[BB] | pos->bb[BQ];
    uint64_t rq = pos->bb[WR] | pos->bb[WQ] | pos->bb[BR] | pos->bb[BQ];
    uint64_t all_att = attackers_to(pos, to, occ) & occ;

    while (1) {
        uint64_t side_att = all_att & pos->occ[side];
        if (!side_att) break;

        /* Find least valuable attacker for `side` */
        int lva_pt = -1;
        uint64_t lva_bb = 0;
        int off = side * 6;
        for (int pt = 0; pt < 6; pt++) {
            uint64_t sub = side_att & pos->bb[off + pt];
            if (sub) {
                lva_pt = pt;
                lva_bb = sub & (~sub + 1); /* lowest set bit */
                break;
            }
        }
        if (lva_pt < 0) break;

        d++;
        gain[d] = SEE_VAL[att_pt] - gain[d - 1];
        if (gain[d] < 0 && -gain[d - 1] < 0) {
            /* Even if we stand pat or recapture, cannot improve */
        }
        att_pt = lva_pt;
        occ ^= lva_bb;

        /* Reveal X-ray sliders behind removed piece */
        if (lva_pt == 0 || lva_pt == 2 || lva_pt == 4)
            all_att |= bishop_attacks(to, occ) & bq;
        if (lva_pt == 3 || lva_pt == 4)
            all_att |= rook_attacks(to, occ) & rq;
        all_att &= occ;
        side ^= 1;
        if (d >= 30) break;
    }

    while (d > 0) {
        gain[d - 1] = -((-gain[d - 1] > gain[d]) ? -gain[d - 1] : gain[d]);
        d--;
    }
    return gain[0];
}

/* Rich Tapered PeSTO + Mobility + Pawn Structure + King Safety + Mop-Up Evaluation */
static inline int cheb_dist(int sq1, int sq2) {
    int df = abs((sq1 & 7) - (sq2 & 7));
    int dr = abs((sq1 >> 3) - (sq2 >> 3));
    return df > dr ? df : dr;
}

static inline int manh_dist(int sq1, int sq2) {
    return abs((sq1 & 7) - (sq2 & 7)) + abs((sq1 >> 3) - (sq2 >> 3));
}

static int evaluate_ex(const Pos *pos, int eg_mode) {
    int mg = 0, eg = 0, phase = 0;
    uint64_t all_occ = pos->occ[2];
    uint64_t wp = pos->bb[WP], bp = pos->bb[BP];

    /* Pawn attack bitboards (used for safe mobility & king safety) */
    uint64_t wp_att = ((wp & ~FILE_MASK[0]) << 7) | ((wp & ~FILE_MASK[7]) << 9);
    uint64_t bp_att = ((bp & ~FILE_MASK[7]) >> 7) | ((bp & ~FILE_MASK[0]) >> 9);

    int wk_sq = pos->bb[WK] ? lsb(pos->bb[WK]) : 4;
    int bk_sq = pos->bb[BK] ? lsb(pos->bb[BK]) : 60;
    uint64_t w_kzone = KING_ZONE[WHITE][wk_sq];
    uint64_t b_kzone = KING_ZONE[BLACK][bk_sq];

    int w_att_cnt = 0, w_att_wt = 0;
    int b_att_cnt = 0, b_att_wt = 0;
    int w_non_king_mat = 0, b_non_king_mat = 0;
    int w_pass_eg_extra = 0, b_pass_eg_extra = 0;
    uint64_t w_pass_bb = 0ULL, b_pass_bb = 0ULL;

    /* Pawns */
    uint64_t b = wp;
    while (b) {
        int sq = pop_lsb(&b);
        int f = sq & 7, r = sq >> 3;
        mg += MG_TABLE[WP][sq];
        eg += EG_TABLE[WP][sq];
        /* Passed pawn */
        if (!(PASSED_MASK[WHITE][sq] & bp)) {
            w_pass_bb |= (1ULL << sq);
            int p_mg = PASSED_MG[r];
            int p_eg = PASSED_EG[r];
            /* Unblocked / protected bonus */
            if (!(all_occ & (1ULL << (sq + 8)))) { p_mg += p_mg >> 3; p_eg += p_eg >> 2; }
            if (wp_att & (1ULL << sq)) { p_mg += 8; p_eg += 14; }
            mg += p_mg;
            eg += p_eg;
            if (eg_mode >= 1 && r >= 3) {
                /* King escort & enemy-king distance + connected/rook-behind-passer endgame leverage */
                int scale = r - 2;
                int promo_sq = 56 + f;
                int opp_d = cheb_dist(bk_sq, sq + 8);
                int own_d = cheb_dist(wk_sq, sq + 8);
                w_pass_eg_extra += scale * (6 * opp_d - 4 * own_d);
                /* King leading passed pawn into key squares */
                if ((wk_sq >> 3) > r && abs((wk_sq & 7) - f) <= 1) w_pass_eg_extra += 26;
                if (r >= 5 && (wp_att & (1ULL << sq))) w_pass_eg_extra += 26;
                if (r >= 5 && !(all_occ & (1ULL << (sq + 8)))) w_pass_eg_extra += 18 * (r - 4);
                /* Rook behind passed pawn (Tarrasch rule) */
                if (pos->bb[WR] & FILE_MASK[f]) {
                    int wr_sq = lsb(pos->bb[WR] & FILE_MASK[f]);
                    if ((wr_sq >> 3) < r) w_pass_eg_extra += 24;
                }
                /* Rule-of-the-square unstoppable passer when opponent has no pieces */
                if ((pos->occ[BLACK] ^ pos->bb[BK] ^ bp) == 0ULL) {
                    int steps_to_q = 7 - r;
                    int opp_steps = cheb_dist(bk_sq, promo_sq) - (pos->side == BLACK ? 1 : 0);
                    if (opp_steps > steps_to_q && !(RAY_ATT[0][sq] & pos->occ[WHITE])) {
                        w_pass_eg_extra += 220 + 28 * r;
                    }
                }
            }
        }
        /* Isolated pawn */
        if (!(ADJ_FILE_MASK[f] & wp)) { mg -= 12; eg -= 16; }
        /* Doubled pawn */
        if (popcnt(FILE_MASK[f] & wp) > 1) { mg -= 8; eg -= 15; }
        /* Connected / phalanx pawn */
        if (wp_att & (1ULL << sq)) { mg += 7; eg += 5; }
    }
    b = bp;
    while (b) {
        int sq = pop_lsb(&b);
        int f = sq & 7, r = sq >> 3;
        mg -= MG_TABLE[BP][sq];
        eg -= EG_TABLE[BP][sq];
        if (!(PASSED_MASK[BLACK][sq] & wp)) {
            b_pass_bb |= (1ULL << sq);
            int rr = 7 - r;
            int p_mg = PASSED_MG[rr];
            int p_eg = PASSED_EG[rr];
            if (!(all_occ & (1ULL << (sq - 8)))) { p_mg += p_mg >> 3; p_eg += p_eg >> 2; }
            if (bp_att & (1ULL << sq)) { p_mg += 8; p_eg += 14; }
            mg -= p_mg;
            eg -= p_eg;
            if (eg_mode >= 1 && rr >= 3) {
                int scale = rr - 2;
                int promo_sq = f;
                int opp_d = cheb_dist(wk_sq, sq - 8);
                int own_d = cheb_dist(bk_sq, sq - 8);
                b_pass_eg_extra += scale * (6 * opp_d - 4 * own_d);
                if ((bk_sq >> 3) < r && abs((bk_sq & 7) - f) <= 1) b_pass_eg_extra += 26;
                if (rr >= 5 && (bp_att & (1ULL << sq))) b_pass_eg_extra += 26;
                if (rr >= 5 && !(all_occ & (1ULL << (sq - 8)))) b_pass_eg_extra += 18 * (rr - 4);
                if (pos->bb[BR] & FILE_MASK[f]) {
                    int br_sq = msb(pos->bb[BR] & FILE_MASK[f]);
                    if ((br_sq >> 3) > r) b_pass_eg_extra += 24;
                }
                if ((pos->occ[WHITE] ^ pos->bb[WK] ^ wp) == 0ULL) {
                    int steps_to_q = r;
                    int opp_steps = cheb_dist(wk_sq, promo_sq) - (pos->side == WHITE ? 1 : 0);
                    if (opp_steps > steps_to_q && !(RAY_ATT[1][sq] & pos->occ[BLACK])) {
                        b_pass_eg_extra += 220 + 28 * rr;
                    }
                }
            }
        }
        if (!(ADJ_FILE_MASK[f] & bp)) { mg += 12; eg += 16; }
        if (popcnt(FILE_MASK[f] & bp) > 1) { mg += 8; eg += 15; }
        if (bp_att & (1ULL << sq)) { mg -= 7; eg -= 5; }
    }
    if (eg_mode >= 1) {
        eg += (w_pass_eg_extra - b_pass_eg_extra);
        /* Connected side-by-side passed pawns in endgame are devastating */
        if (w_pass_bb && ((((w_pass_bb & ~FILE_MASK[7]) << 1) & w_pass_bb) != 0ULL)) eg += 38;
        if (b_pass_bb && ((((b_pass_bb & ~FILE_MASK[7]) << 1) & b_pass_bb) != 0ULL)) eg -= 38;
    }

    uint64_t w_safe = ~(pos->occ[WHITE] | bp_att);
    uint64_t b_safe = ~(pos->occ[BLACK] | wp_att);

    /* Knights */
    b = pos->bb[WN];
    while (b) {
        int sq = pop_lsb(&b);
        mg += MG_TABLE[WN][sq]; eg += EG_TABLE[WN][sq];
        phase += 1; w_non_king_mat += 320;
        uint64_t att = KNIGHT_ATT[sq];
        int mob = popcnt(att & w_safe);
        mg += (mob - 4) * 4; eg += (mob - 4) * 4;
        if (att & b_kzone) { w_att_cnt++; w_att_wt += 2 * popcnt(att & b_kzone); }
    }
    b = pos->bb[BN];
    while (b) {
        int sq = pop_lsb(&b);
        mg -= MG_TABLE[BN][sq]; eg -= EG_TABLE[BN][sq];
        phase += 1; b_non_king_mat += 320;
        uint64_t att = KNIGHT_ATT[sq];
        int mob = popcnt(att & b_safe);
        mg -= (mob - 4) * 4; eg -= (mob - 4) * 4;
        if (att & w_kzone) { b_att_cnt++; b_att_wt += 2 * popcnt(att & w_kzone); }
    }

    /* Bishops */
    int wb_cnt = 0, bb_cnt = 0;
    b = pos->bb[WB];
    while (b) {
        int sq = pop_lsb(&b);
        wb_cnt++;
        mg += MG_TABLE[WB][sq]; eg += EG_TABLE[WB][sq];
        phase += 1; w_non_king_mat += 330;
        uint64_t att = bishop_attacks(sq, all_occ);
        int mob = popcnt(att & w_safe);
        mg += (mob - 6) * 4; eg += (mob - 6) * 5;
        if (att & b_kzone) { w_att_cnt++; w_att_wt += 2 * popcnt(att & b_kzone); }
    }
    if (wb_cnt >= 2) { mg += 32; eg += 48; }

    b = pos->bb[BB];
    while (b) {
        int sq = pop_lsb(&b);
        bb_cnt++;
        mg -= MG_TABLE[BB][sq]; eg -= EG_TABLE[BB][sq];
        phase += 1; b_non_king_mat += 330;
        uint64_t att = bishop_attacks(sq, all_occ);
        int mob = popcnt(att & b_safe);
        mg -= (mob - 6) * 4; eg -= (mob - 6) * 5;
        if (att & w_kzone) { b_att_cnt++; b_att_wt += 2 * popcnt(att & w_kzone); }
    }
    if (bb_cnt >= 2) { mg -= 32; eg -= 48; }

    /* Rooks */
    b = pos->bb[WR];
    while (b) {
        int sq = pop_lsb(&b);
        int f = sq & 7, r = sq >> 3;
        mg += MG_TABLE[WR][sq]; eg += EG_TABLE[WR][sq];
        phase += 2; w_non_king_mat += 500;
        uint64_t att = rook_attacks(sq, all_occ);
        int mob = popcnt(att & w_safe);
        mg += (mob - 7) * 2; eg += (mob - 7) * 4;
        if (!(FILE_MASK[f] & wp)) {
            if (!(FILE_MASK[f] & bp)) { mg += 24; eg += 12; }
            else                      { mg += 12; eg += 8; }
        }
        if (r == 6) { mg += 20; eg += 32; }
        if (att & b_kzone) { w_att_cnt++; w_att_wt += 3 * popcnt(att & b_kzone); }
    }
    b = pos->bb[BR];
    while (b) {
        int sq = pop_lsb(&b);
        int f = sq & 7, r = sq >> 3;
        mg -= MG_TABLE[BR][sq]; eg -= EG_TABLE[BR][sq];
        phase += 2; b_non_king_mat += 500;
        uint64_t att = rook_attacks(sq, all_occ);
        int mob = popcnt(att & b_safe);
        mg -= (mob - 7) * 2; eg -= (mob - 7) * 4;
        if (!(FILE_MASK[f] & bp)) {
            if (!(FILE_MASK[f] & wp)) { mg -= 24; eg -= 12; }
            else                      { mg -= 12; eg -= 8; }
        }
        if (r == 1) { mg -= 20; eg -= 32; }
        if (att & w_kzone) { b_att_cnt++; b_att_wt += 3 * popcnt(att & w_kzone); }
    }

    /* Queens */
    b = pos->bb[WQ];
    while (b) {
        int sq = pop_lsb(&b);
        mg += MG_TABLE[WQ][sq]; eg += EG_TABLE[WQ][sq];
        phase += 4; w_non_king_mat += 900;
        uint64_t att = bishop_attacks(sq, all_occ) | rook_attacks(sq, all_occ);
        int mob = popcnt(att & w_safe);
        mg += (mob - 14) * 1; eg += (mob - 14) * 2;
        if (att & b_kzone) { w_att_cnt++; w_att_wt += 5 * popcnt(att & b_kzone); }
    }
    b = pos->bb[BQ];
    while (b) {
        int sq = pop_lsb(&b);
        mg -= MG_TABLE[BQ][sq]; eg -= EG_TABLE[BQ][sq];
        phase += 4; b_non_king_mat += 900;
        uint64_t att = bishop_attacks(sq, all_occ) | rook_attacks(sq, all_occ);
        int mob = popcnt(att & b_safe);
        mg -= (mob - 14) * 1; eg -= (mob - 14) * 2;
        if (att & w_kzone) { b_att_cnt++; b_att_wt += 5 * popcnt(att & w_kzone); }
    }

    /* Kings + Pawn Shield + King Safety */
    mg += MG_TABLE[WK][wk_sq] - MG_TABLE[BK][bk_sq];
    eg += EG_TABLE[WK][wk_sq] - EG_TABLE[BK][bk_sq];

    if (phase >= 8) {
        int wkf = wk_sq & 7, wkr = wk_sq >> 3;
        if (wkr <= 1 && (wkf >= 5 || wkf <= 2)) {
            for (int df = -1; df <= 1; df++) {
                int sf = wkf + df;
                if (sf >= 0 && sf < 8) {
                    if (wp & (1ULL << (8 + sf)))       mg += 14;
                    else if (wp & (1ULL << (16 + sf))) mg += 7;
                    else                               mg -= 14;
                    if (!(FILE_MASK[sf] & wp))         mg -= 10;
                }
            }
        }
        int bkf = bk_sq & 7, bkr = bk_sq >> 3;
        if (bkr >= 6 && (bkf >= 5 || bkf <= 2)) {
            for (int df = -1; df <= 1; df++) {
                int sf = bkf + df;
                if (sf >= 0 && sf < 8) {
                    if (bp & (1ULL << (48 + sf)))      mg -= 14;
                    else if (bp & (1ULL << (40 + sf))) mg -= 7;
                    else                               mg += 14;
                    if (!(FILE_MASK[sf] & bp))         mg += 10;
                }
            }
        }
        /* Quadratic king attack scaling when >= 2 attackers converge */
        static const int ATT_SCALE[8] = { 0, 0, 50, 75, 88, 94, 97, 100 };
        if (w_att_cnt >= 2) {
            int sc = ATT_SCALE[w_att_cnt < 8 ? w_att_cnt : 7];
            mg += (w_att_wt * 6 * sc) / 100;
        }
        if (b_att_cnt >= 2) {
            int sc = ATT_SCALE[b_att_cnt < 8 ? b_att_cnt : 7];
            mg -= (b_att_wt * 6 * sc) / 100;
        }
    }

    if (phase > 24) phase = 24;
    int score = (mg * phase + eg * (24 - phase)) / 24;

    /* Tempo bonus */
    score += (pos->side == WHITE) ? 10 : -10;

    /* Winning Endgame Checkmate Mop-Up & Simplification */
    int wp_cnt = popcnt(wp), bp_cnt = popcnt(bp);
    int mat_diff = (w_non_king_mat - b_non_king_mat) + 100 * (wp_cnt - bp_cnt);
    if (eg_mode >= 1) {
        if (mat_diff >= 120) {
            /* Trade-down incentive when ahead (keep pawns, simplify pieces!) */
            if (wp_cnt > 0 || w_non_king_mat >= 500) {
                int cap_d = mat_diff < 1000 ? mat_diff : 1000;
                score += ((cap_d / 110) * (24 - phase)) / 2;
            }
            if (mat_diff >= 260 && b_non_king_mat <= 1150) {
                int kdist = manh_dist(wk_sq, bk_sq);
                if (b_non_king_mat <= 500) {
                    /* Strong decisive mop-up (K+Q/K+R/K+2B/K+B+N vs K): crush enemy king to edge & close king distance! */
                    score += 36 * CENTER_MANHATTAN[bk_sq] + 22 * (14 - kdist);
                    /* Extra push into corner when losing side has zero pawns & zero pieces */
                    if (b_non_king_mat == 0 && bp_cnt == 0) {
                        int bf = bk_sq & 7, br = bk_sq >> 3;
                        int corner_d = (bf < 4 ? bf : 7 - bf) + (br < 4 ? br : 7 - br);
                        score += 12 * (6 - corner_d);
                    }
                } else {
                    score += 22 * CENTER_MANHATTAN[bk_sq] + 12 * (14 - kdist);
                }
            }
        } else if (mat_diff <= -120) {
            int adiff = -mat_diff;
            if (bp_cnt > 0 || b_non_king_mat >= 500) {
                int cap_d = adiff < 1000 ? adiff : 1000;
                score -= ((cap_d / 110) * (24 - phase)) / 2;
            }
            if (adiff >= 260 && w_non_king_mat <= 1150) {
                int kdist = manh_dist(wk_sq, bk_sq);
                if (w_non_king_mat <= 500) {
                    score -= 36 * CENTER_MANHATTAN[wk_sq] + 22 * (14 - kdist);
                    if (w_non_king_mat == 0 && wp_cnt == 0) {
                        int wf = wk_sq & 7, wr = wk_sq >> 3;
                        int corner_d = (wf < 4 ? wf : 7 - wf) + (wr < 4 ? wr : 7 - wr);
                        score -= 12 * (6 - corner_d);
                    }
                } else {
                    score -= 22 * CENTER_MANHATTAN[wk_sq] + 12 * (14 - kdist);
                }
            }
        }
    } else {
        if (mat_diff >= 240) {
            score += ((mat_diff / 140) * (24 - phase)) / 2;
            if (b_non_king_mat <= 1150) {
                int kdist = manh_dist(wk_sq, bk_sq);
                score += 18 * CENTER_MANHATTAN[bk_sq] + 9 * (14 - kdist);
            }
        } else if (mat_diff <= -240) {
            score -= (((-mat_diff) / 140) * (24 - phase)) / 2;
            if (w_non_king_mat <= 1150) {
                int kdist = manh_dist(wk_sq, bk_sq);
                score -= 18 * CENTER_MANHATTAN[wk_sq] + 9 * (14 - kdist);
            }
        }
    }

    return (pos->side == WHITE) ? score : -score;
}

/* Transposition Table */
enum { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

typedef struct {
    uint64_t key;
    uint32_t move;
    int16_t score;
    int8_t depth;
    uint8_t flag;
} TTEntry;

typedef struct {
    TTEntry *tt;
    size_t tt_mask;
    uint32_t killers[MAX_PLY][2];
    int history[2][64][64];
    uint64_t nodes;
    double deadline_sec;
    int allow_abort;
    int aborted;
    int root_eval;
    int endgame_mode;
    volatile int *ext_abort;
} EngineCtx;

static inline int eval_ctx(const EngineCtx *ctx, const Pos *pos) {
    return evaluate_ex(pos, ctx->endgame_mode);
}

void cb_engine_set_endgame_mode(EngineCtx *ctx, int mode) {
    if (!ctx) return;
    ctx->endgame_mode = mode;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

EngineCtx *cb_engine_create(int size_pow2) {
    init_tables();
    if (size_pow2 < 12) size_pow2 = 12;
    if (size_pow2 > 22) size_pow2 = 22;
    EngineCtx *ctx = (EngineCtx *)calloc(1, sizeof(EngineCtx));
    if (!ctx) return NULL;
    size_t n = (size_t)1ULL << size_pow2;
    ctx->tt = (TTEntry *)calloc(n, sizeof(TTEntry));
    if (!ctx->tt) { free(ctx); return NULL; }
    ctx->tt_mask = n - 1;
    return ctx;
}

void cb_engine_destroy(EngineCtx *ctx) {
    if (!ctx) return;
    free(ctx->tt);
    free(ctx);
}

void cb_engine_clear_tt(EngineCtx *ctx) {
    if (!ctx || !ctx->tt) return;
    memset(ctx->tt, 0, (ctx->tt_mask + 1) * sizeof(TTEntry));
    memset(ctx->killers, 0, sizeof(ctx->killers));
    memset(ctx->history, 0, sizeof(ctx->history));
}

static inline int check_abort(EngineCtx *ctx) {
    if (ctx->ext_abort && *(ctx->ext_abort)) {
        ctx->aborted = 1;
        return 1;
    }
    if (ctx->allow_abort && now_sec() >= ctx->deadline_sec) {
        ctx->aborted = 1;
        return 1;
    }
    return 0;
}

static inline int draw_score(const EngineCtx *ctx, int ply) {
    int persp = (ply & 1) == 0 ? ctx->root_eval : -ctx->root_eval;
    if (ctx->endgame_mode >= 1) {
        if (persp > 35) {
            int pen = 45 + persp / 3;
            if (pen > 225) pen = 225;
            return -pen;
        }
        if (persp < -90) {
            int bon = 35 + (-persp) / 5;
            if (bon > 120) bon = 120;
            return bon;
        }
        /* Mild fighting contempt in equal positions so strong engines avoid sterile early repetitions */
        return (ply & 1) == 0 ? -12 : 12;
    }
    if (persp > 90) return -65;
    if (persp < -130) return 35;
    return 0;
}

static inline int is_repetition(const Pos *pos, int ply) {
    int lim = pos->hist_len - pos->halfmove;
    if (lim < 0) lim = 0;
    int hits = 0;
    for (int i = pos->hist_len - 2; i >= lim; i -= 2) {
        if (pos->hash_hist[i] == pos->hash) {
            /* In-tree 2-fold or 3-fold including game history */
            int plies_back = pos->hist_len - i;
            if (plies_back <= ply) return 1;
            hits++;
            if (hits >= 2) return 1;
        }
    }
    return 0;
}

static inline int is_insufficient_material(const Pos *pos) {
    if (pos->bb[WP] | pos->bb[BP] | pos->bb[WR] | pos->bb[BR] | pos->bb[WQ] | pos->bb[BQ]) return 0;
    int minors = popcnt(pos->bb[WN] | pos->bb[WB] | pos->bb[BN] | pos->bb[BB]);
    return minors <= 1;
}

static inline int score_move(const EngineCtx *ctx, const Pos *pos, uint32_t mv, uint32_t tt_mv, int ply) {
    if (mv == tt_mv) return 20000000;
    int from = MV_FROM(mv), to = MV_TO(mv), promo = MV_PROMO(mv), flag = MV_FLAG(mv);
    uint8_t cap = (flag == MV_EP) ? WP : pos->board[to];
    if (cap != NO_PIECE || promo != PROMO_NONE) {
        int vic_v = (cap == NO_PIECE) ? 0 : SEE_VAL[cap % 6];
        int att_v = SEE_VAL[pos->board[from] % 6];
        int pr_v = (promo != PROMO_NONE) ? SEE_VAL[promo] : 0;
        int mvv = vic_v * 16 - att_v + pr_v * 16;
        /* Demote losing captures below killers using SEE */
        if (cap != NO_PIECE && att_v > vic_v && see_eval(pos, mv) < 0) {
            return -100000 + mvv;
        }
        return 10000000 + mvv;
    }
    if (ply < MAX_PLY) {
        if (mv == ctx->killers[ply][0]) return 9000000;
        if (mv == ctx->killers[ply][1]) return 8900000;
    }
    int h = ctx->history[pos->side][from][to];
    if (flag == MV_CASTLE) h += 5000;
    return h;
}

static inline void pick_next_move(uint32_t *moves, int *scores, int n, int idx) {
    int best_i = idx;
    int best_s = scores[idx];
    for (int j = idx + 1; j < n; j++) {
        if (scores[j] > best_s) {
            best_s = scores[j];
            best_i = j;
        }
    }
    if (best_i != idx) {
        uint32_t tm = moves[idx]; moves[idx] = moves[best_i]; moves[best_i] = tm;
        int ts = scores[idx]; scores[idx] = scores[best_i]; scores[best_i] = ts;
    }
}

static int qsearch(EngineCtx *ctx, Pos *pos, int alpha, int beta, int ply) {
    ctx->nodes++;
    if ((ctx->nodes & 2047) == 0 && check_abort(ctx)) return eval_ctx(ctx, pos);

    int stand_pat = eval_ctx(ctx, pos);
    if (ply >= MAX_PLY - 1) return stand_pat;
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    uint32_t moves[128];
    int scores[128];
    int n = gen_moves(pos, moves, 1);
    for (int i = 0; i < n; i++) {
        uint32_t mv = moves[i];
        int cap_pt = (MV_FLAG(mv) == MV_EP) ? 0 : (pos->board[MV_TO(mv)] == NO_PIECE ? 6 : pos->board[MV_TO(mv)] % 6);
        int att_pt = pos->board[MV_FROM(mv)] % 6;
        int pr_v = MV_PROMO(mv) ? SEE_VAL[MV_PROMO(mv)] : 0;
        scores[i] = SEE_VAL[cap_pt] * 16 - SEE_VAL[att_pt] + pr_v * 16;
    }

    int us = pos->side;
    Undo u;
    for (int i = 0; i < n; i++) {
        pick_next_move(moves, scores, n, i);
        uint32_t mv = moves[i];
        int pr = MV_PROMO(mv);
        uint8_t cap = (MV_FLAG(mv) == MV_EP) ? WP : pos->board[MV_TO(mv)];
        int gain = (cap == NO_PIECE ? 0 : SEE_VAL[cap % 6]) + (pr ? SEE_VAL[pr] : 0);

        /* Delta pruning */
        if (stand_pat + gain + 200 < alpha && pr == PROMO_NONE) continue;
        /* SEE pruning: skip strictly losing captures in quiescence */
        if (pr == PROMO_NONE && see_eval(pos, mv) < 0) continue;

        make_move(pos, mv, &u);
        if (in_check(pos, us)) {
            unmake_move(pos, mv, &u);
            continue;
        }
        int sc = -qsearch(ctx, pos, -beta, -alpha, ply + 1);
        unmake_move(pos, mv, &u);

        if (ctx->aborted) return alpha;
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

static int negamax(EngineCtx *ctx, Pos *pos, int depth, int alpha, int beta, int ply, int allow_null) {
    ctx->nodes++;
    if ((ctx->nodes & 2047) == 0 && check_abort(ctx)) return eval_ctx(ctx, pos);

    if (ply > 0) {
        if (pos->halfmove >= 100 || is_repetition(pos, ply) || is_insufficient_material(pos)) {
            return draw_score(ctx, ply);
        }
        /* Mate distance pruning */
        if (alpha < -MATE_SCORE + ply) alpha = -MATE_SCORE + ply;
        if (beta > MATE_SCORE - ply - 1) beta = MATE_SCORE - ply - 1;
        if (alpha >= beta) return alpha;
    }

    if (ply >= MAX_PLY - 1) return eval_ctx(ctx, pos);

    int us = pos->side;
    int in_chk = in_check(pos, us);
    int chk_ext_lim = (ctx->endgame_mode >= 1) ? 22 : 16;
    if (in_chk && ply < chk_ext_lim) depth++;

    if (depth <= 0) {
        return qsearch(ctx, pos, alpha, beta, ply);
    }

    int is_pv = (beta - alpha) > 1;
    int alpha_orig = alpha;
    uint32_t tt_mv = 0;

    TTEntry *tte = &ctx->tt[pos->hash & ctx->tt_mask];
    if (tte->key == pos->hash && tte->flag != TT_NONE) {
        tt_mv = tte->move;
        if (!is_pv && tte->depth >= depth && ply > 1) {
            int tsc = tte->score;
            if (tsc > MATE_BOUND) tsc -= ply;
            else if (tsc < -MATE_BOUND) tsc += ply;
            if (tte->flag == TT_EXACT) return tsc;
            if (tte->flag == TT_LOWER && tsc >= beta) return tsc;
            if (tte->flag == TT_UPPER && tsc <= alpha) return tsc;
        }
    }

    int static_eval = 0;
    uint64_t our_non_pawn = pos->bb[us * 6 + 1] | pos->bb[us * 6 + 2] | pos->bb[us * 6 + 3] | pos->bb[us * 6 + 4];
    int no_eg_prune = (ctx->endgame_mode >= 1) && (!our_non_pawn || popcnt(pos->occ[2]) <= 6);
    if (!in_chk && !is_pv) {
        static_eval = eval_ctx(ctx, pos);
        /* Reverse Futility Pruning (Static Null Move) — disabled in zugzwang/pawn endgames! */
        if (!no_eg_prune && depth <= 3 && beta < MATE_BOUND && static_eval - 85 * depth >= beta) {
            return static_eval;
        }
        /* Null-Move Pruning (disabled in pawn endgames to avoid zugzwang) */
        if (allow_null && depth >= 3 && our_non_pawn && static_eval >= beta) {
            int R = 2 + (depth >= 6 ? 1 : 0);
            Undo nu;
            make_null_move(pos, &nu);
            int nsc = -negamax(ctx, pos, depth - 1 - R, -beta, -beta + 1, ply + 1, 0);
            unmake_null_move(pos, &nu);
            if (ctx->aborted) return alpha;
            if (nsc >= beta && nsc < MATE_BOUND) return beta;
        }
    }

    uint32_t moves[256];
    int scores[256];
    int n = gen_moves(pos, moves, 0);
    for (int i = 0; i < n; i++) {
        scores[i] = score_move(ctx, pos, moves[i], tt_mv, ply);
    }

    int best_val = -INF_SCORE;
    uint32_t best_mv = 0;
    int legal_cnt = 0;
    int is_eg_node = (ctx->endgame_mode >= 1) && (popcnt(pos->occ[2]) <= 10);
    Undo u;

    for (int i = 0; i < n; i++) {
        pick_next_move(moves, scores, n, i);
        uint32_t mv = moves[i];
        int is_cap = (pos->board[MV_TO(mv)] != NO_PIECE) || (MV_FLAG(mv) == MV_EP) || (MV_PROMO(mv) != PROMO_NONE);

        /* Passed-pawn push to 7th rank (or 6th rank in low-piece endgames) extension */
        int ext = 0;
        if (ctx->endgame_mode >= 1 && ply < 20 && !is_cap) {
            uint8_t mpc = pos->board[MV_FROM(mv)];
            if (mpc == WP) {
                int tr = MV_TO(mv) >> 3;
                if ((tr == 6 || (is_eg_node && tr == 5)) && !(PASSED_MASK[WHITE][MV_TO(mv)] & pos->bb[BP])) {
                    ext = 1;
                }
            } else if (mpc == BP) {
                int tr = MV_TO(mv) >> 3;
                if ((tr == 1 || (is_eg_node && tr == 2)) && !(PASSED_MASK[BLACK][MV_TO(mv)] & pos->bb[WP])) {
                    ext = 1;
                }
            }
        }

        /* Futility pruning on quiet moves at depth == 1 (disabled in zugzwang/pawn endgames!) */
        if (!no_eg_prune && !is_pv && !in_chk && !ext && depth == 1 && legal_cnt >= 1 && !is_cap && static_eval + 135 <= alpha) {
            continue;
        }

        make_move(pos, mv, &u);
        if (in_check(pos, us)) {
            unmake_move(pos, mv, &u);
            continue;
        }
        legal_cnt++;
        int gives_chk = in_check(pos, pos->side);

        int next_depth = depth - 1 + ext;
        int val;
        if (legal_cnt == 1) {
            val = -negamax(ctx, pos, next_depth, -beta, -alpha, ply + 1, 1);
        } else {
            int red = 0;
            if (depth >= 3 && legal_cnt >= 4 && !is_cap && !in_chk && !gives_chk && !ext) {
                red = 1 + (depth >= 5 && legal_cnt >= 10 && !is_eg_node ? 1 : 0);
                if (scores[i] >= 8900000) red = 0; /* Don't reduce killers */
                if (red > next_depth - 1) red = next_depth - 1;
                if (red < 0) red = 0;
            }
            val = -negamax(ctx, pos, next_depth - red, -alpha - 1, -alpha, ply + 1, 1);
            if (!ctx->aborted && val > alpha && red > 0) {
                val = -negamax(ctx, pos, next_depth, -alpha - 1, -alpha, ply + 1, 1);
            }
            if (!ctx->aborted && val > alpha && is_pv) {
                val = -negamax(ctx, pos, next_depth, -beta, -alpha, ply + 1, 1);
            }
        }
        unmake_move(pos, mv, &u);

        if (ctx->aborted) return best_val > -INF_SCORE ? best_val : eval_ctx(ctx, pos);

        if (val > best_val) {
            best_val = val;
            best_mv = mv;
        }
        if (val > alpha) {
            alpha = val;
        }
        if (alpha >= beta) {
            if (!is_cap && ply < MAX_PLY) {
                if (mv != ctx->killers[ply][0]) {
                    ctx->killers[ply][1] = ctx->killers[ply][0];
                    ctx->killers[ply][0] = mv;
                }
                int f = MV_FROM(mv), t = MV_TO(mv);
                ctx->history[us][f][t] += depth * depth * 16;
                if (ctx->history[us][f][t] > 4000000) {
                    for (int a = 0; a < 64; a++)
                        for (int b2 = 0; b2 < 64; b2++)
                            ctx->history[us][a][b2] >>= 1;
                }
            }
            break;
        }
    }

    if (legal_cnt == 0) {
        return in_chk ? (-MATE_SCORE + ply) : draw_score(ctx, ply);
    }

    if (!ctx->aborted) {
        uint8_t fl = (best_val <= alpha_orig) ? TT_UPPER : (best_val >= beta ? TT_LOWER : TT_EXACT);
        int store_sc = best_val;
        if (store_sc > MATE_BOUND) store_sc += ply;
        else if (store_sc < -MATE_BOUND) store_sc -= ply;
        if (tte->key != pos->hash || depth >= tte->depth - 1 || fl == TT_EXACT) {
            tte->key = pos->hash;
            tte->move = best_mv;
            tte->score = (int16_t)store_sc;
            tte->depth = (int8_t)depth;
            tte->flag = fl;
        }
    }
    return best_val;
}

static void move_to_uci(uint32_t mv, char out[6]) {
    int f = MV_FROM(mv), t = MV_TO(mv), pr = MV_PROMO(mv);
    out[0] = (char)('a' + (f & 7));
    out[1] = (char)('1' + (f >> 3));
    out[2] = (char)('a' + (t & 7));
    out[3] = (char)('1' + (t >> 3));
    if (pr == PROMO_N) { out[4] = 'n'; out[5] = '\0'; }
    else if (pr == PROMO_B) { out[4] = 'b'; out[5] = '\0'; }
    else if (pr == PROMO_R) { out[4] = 'r'; out[5] = '\0'; }
    else if (pr == PROMO_Q) { out[4] = 'q'; out[5] = '\0'; }
    else { out[4] = '\0'; }
}

static int apply_uci_move(Pos *pos, const char *uci) {
    uint32_t moves[256];
    int n = gen_moves(pos, moves, 0);
    int us = pos->side;
    Undo u;
    char buf[6];
    for (int i = 0; i < n; i++) {
        move_to_uci(moves[i], buf);
        if (strcmp(buf, uci) == 0) {
            make_move(pos, moves[i], &u);
            if (in_check(pos, us)) {
                unmake_move(pos, moves[i], &u);
                continue;
            }
            return 1;
        }
    }
    return 0;
}

/* Perft verification entry point */
static uint64_t perft_rec(Pos *pos, int depth) {
    if (depth == 0) return 1;
    uint32_t moves[256];
    int n = gen_moves(pos, moves, 0);
    int us = pos->side;
    uint64_t total = 0;
    Undo u;
    for (int i = 0; i < n; i++) {
        make_move(pos, moves[i], &u);
        if (!in_check(pos, us)) {
            total += perft_rec(pos, depth - 1);
        }
        unmake_move(pos, moves[i], &u);
    }
    return total;
}

uint64_t cb_perft(const char *fen, int depth) {
    init_tables();
    Pos pos;
    if (!parse_fen(&pos, fen)) return 0;
    return perft_rec(&pos, depth);
}

/*
 * Main entry point: Iterative deepening root search with multi-move exact scoring within `eval_margin_cp`.
 * - `initial_fen`: starting FEN of the game (or current FEN if `history_uci` is empty)
 * - `history_uci`: space-separated UCI moves from `initial_fen` (for exact 3-fold repetition tracking)
 * - `fallback_fen`: current FEN used if replaying `history_uci` fails
 * - Outputs sorted UCI moves in `out_ucis` (6 bytes per move) and scores in `out_scores`.
 */
int cb_rank_moves(
    EngineCtx *ctx,
    const char *initial_fen,
    const char *history_uci,
    const char *fallback_fen,
    int max_depth,
    double time_budget_sec,
    int eval_margin_cp,
    volatile int *ext_abort,
    char *out_ucis,
    int *out_scores,
    int max_out,
    int *out_depth_reached,
    uint64_t *out_nodes
) {
    if (!ctx) return 0;
    init_tables();

    Pos pos;
    int ok = 0;
    if (initial_fen && initial_fen[0] && history_uci && history_uci[0]) {
        if (parse_fen(&pos, initial_fen)) {
            ok = 1;
            const char *p = history_uci;
            char tok[8];
            while (*p) {
                while (*p == ' ') p++;
                if (!*p) break;
                int k = 0;
                while (*p && *p != ' ' && k < 6) tok[k++] = *p++;
                tok[k] = '\0';
                if (!apply_uci_move(&pos, tok)) { ok = 0; break; }
            }
        }
    }
    if (!ok) {
        if (!parse_fen(&pos, (fallback_fen && fallback_fen[0]) ? fallback_fen : initial_fen)) return 0;
    }

    /* Collect all legal root moves */
    uint32_t pseudo[256];
    uint32_t legal[256];
    int pn = gen_moves(&pos, pseudo, 0);
    int n_legal = 0;
    int us = pos.side;
    Undo u;
    for (int i = 0; i < pn; i++) {
        make_move(&pos, pseudo[i], &u);
        if (!in_check(&pos, us)) legal[n_legal++] = pseudo[i];
        unmake_move(&pos, pseudo[i], &u);
    }
    if (n_legal == 0) return 0;
    if (n_legal == 1) {
        if (max_out >= 1) {
            move_to_uci(legal[0], out_ucis);
            out_scores[0] = 0;
        }
        if (out_depth_reached) *out_depth_reached = 1;
        if (out_nodes) *out_nodes = 1;
        return 1;
    }

    /* Age history table gently so cross-move move ordering stays sharp */
    for (int s = 0; s < 2; s++)
        for (int a = 0; a < 64; a++)
            for (int b2 = 0; b2 < 64; b2++)
                ctx->history[s][a][b2] >>= 2;

    if (max_depth < 1) max_depth = 1;
    if (max_depth > 20) max_depth = 20;

    ctx->nodes = 0;
    ctx->aborted = 0;
    ctx->ext_abort = ext_abort;
    ctx->deadline_sec = now_sec() + (time_budget_sec > 0.001 ? time_budget_sec : 0.001);
    ctx->root_eval = eval_ctx(ctx, &pos);

    /* Initial heuristic ordering */
    TTEntry *tt_root = &ctx->tt[pos.hash & ctx->tt_mask];
    uint32_t tt_mv = (tt_root->key == pos.hash && tt_root->flag != TT_NONE) ? tt_root->move : 0;

    int heur[256];
    int exact_scores[256];
    int order_scores[256];
    for (int i = 0; i < n_legal; i++) {
        heur[i] = score_move(ctx, &pos, legal[i], tt_mv, 0);
        exact_scores[i] = -25000;
        order_scores[i] = heur[i];
    }
    /* Sort legal moves by initial heuristic */
    for (int i = 0; i < n_legal - 1; i++) {
        int best = i;
        for (int j = i + 1; j < n_legal; j++)
            if (order_scores[j] > order_scores[best]) best = j;
        if (best != i) {
            uint32_t tm = legal[i]; legal[i] = legal[best]; legal[best] = tm;
            int th = heur[i]; heur[i] = heur[best]; heur[best] = th;
            int to = order_scores[i]; order_scores[i] = order_scores[best]; order_scores[best] = to;
        }
    }

    uint32_t best_mv = legal[0];
    int best_sc = 0;
    int depth_reached = 0;

    for (int d = 1; d <= max_depth; d++) {
        if (d > 2 && check_abort(ctx)) break;
        ctx->allow_abort = (d > 2);
        ctx->aborted = 0;

        int alpha = -INF_SCORE;
        int beta = INF_SCORE;
        int d_exact[256];
        int d_is_exact[256];
        memset(d_is_exact, 0, sizeof(int) * n_legal);

        int d_best_sc = -INF_SCORE;
        uint32_t d_best_mv = legal[0];
        int completed = 0;

        for (int i = 0; i < n_legal; i++) {
            uint32_t mv = legal[i];
            make_move(&pos, mv, &u);
            int sc;
            int is_ex = 0;

            if (i == 0 || d == 1) {
                /* Aspiration window on PV move for d >= 4 */
                if (i == 0 && d >= 4 && eval_margin_cp == 0 && best_sc > -MATE_BOUND && best_sc < MATE_BOUND) {
                    int asp_a = best_sc - 40, asp_b = best_sc + 40;
                    sc = -negamax(ctx, &pos, d - 1, -asp_b, -asp_a, 1, 1);
                    if (!ctx->aborted && (sc <= asp_a || sc >= asp_b)) {
                        sc = -negamax(ctx, &pos, d - 1, -INF_SCORE, INF_SCORE, 1, 1);
                    }
                } else {
                    int win_hi = (d > 1) ? -alpha : INF_SCORE;
                    sc = -negamax(ctx, &pos, d - 1, -beta, win_hi, 1, 1);
                }
                is_ex = 1;
            } else {
                int floor_sc = alpha - (eval_margin_cp > 0 ? eval_margin_cp : 0);
                if (floor_sc < -INF_SCORE) floor_sc = -INF_SCORE;
                sc = -negamax(ctx, &pos, d - 1, -floor_sc - 1, -floor_sc, 1, 1);
                if (!ctx->aborted && sc > floor_sc) {
                    sc = -negamax(ctx, &pos, d - 1, -beta, -floor_sc, 1, 1);
                    is_ex = 1;
                }
            }
            unmake_move(&pos, mv, &u);

            if (ctx->aborted && d > 1) break;
            completed++;

            if (is_ex) {
                d_exact[i] = sc;
                d_is_exact[i] = 1;
                if (sc > d_best_sc) {
                    d_best_sc = sc;
                    d_best_mv = mv;
                }
                if (sc > alpha) alpha = sc;
                if (sc >= MATE_SCORE - 2) break;
            }
        }

        if (completed == n_legal || d == 1 || d_best_sc >= MATE_SCORE - 2) {
            best_mv = d_best_mv;
            best_sc = d_best_sc;
            depth_reached = d;
            int fail_low = best_sc - (eval_margin_cp > 0 ? eval_margin_cp : 0) - 4000;
            for (int i = 0; i < n_legal; i++) {
                exact_scores[i] = d_is_exact[i] ? d_exact[i] : fail_low;
                order_scores[i] = d_is_exact[i] ? d_exact[i] : (fail_low + (heur[i] >> 12));
            }
            /* Re-sort legal moves for next iteration (PV move first!) */
            for (int i = 0; i < n_legal - 1; i++) {
                int best = i;
                for (int j = i + 1; j < n_legal; j++) {
                    int b_is_pv = (legal[best] == best_mv);
                    int j_is_pv = (legal[j] == best_mv);
                    if (j_is_pv && !b_is_pv) { best = j; continue; }
                    if (b_is_pv && !j_is_pv) continue;
                    if (order_scores[j] > order_scores[best] ||
                        (order_scores[j] == order_scores[best] && heur[j] > heur[best])) {
                        best = j;
                    }
                }
                if (best != i) {
                    uint32_t tm = legal[i]; legal[i] = legal[best]; legal[best] = tm;
                    int th = heur[i]; heur[i] = heur[best]; heur[best] = th;
                    int te = exact_scores[i]; exact_scores[i] = exact_scores[best]; exact_scores[best] = te;
                    int to = order_scores[i]; order_scores[i] = order_scores[best]; order_scores[best] = to;
                }
            }
            /* Store root TT */
            tt_root->key = pos.hash;
            tt_root->move = best_mv;
            tt_root->score = (int16_t)best_sc;
            tt_root->depth = (int8_t)d;
            tt_root->flag = TT_EXACT;
        } else if (completed >= 1 && d_is_exact[0]) {
            /* Partial iteration: adopt improved move if found */
            if (d_best_sc > d_exact[0]) {
                best_mv = d_best_mv;
                best_sc = d_best_sc;
                /* Move best_mv to index 0 */
                for (int i = 1; i < n_legal; i++) {
                    if (legal[i] == best_mv) {
                        uint32_t tm = legal[0]; legal[0] = legal[i]; legal[i] = tm;
                        int te = exact_scores[0]; exact_scores[0] = d_best_sc; exact_scores[i] = te;
                        break;
                    }
                }
            } else {
                best_sc = d_exact[0];
                exact_scores[0] = best_sc;
            }
        }

        if (ctx->aborted || best_sc >= MATE_SCORE - 2) break;
    }

    int n_out = (n_legal < max_out) ? n_legal : max_out;
    for (int i = 0; i < n_out; i++) {
        move_to_uci(legal[i], out_ucis + i * 6);
        out_scores[i] = exact_scores[i];
    }
    if (out_depth_reached) *out_depth_reached = depth_reached;
    if (out_nodes) *out_nodes = ctx->nodes;
    return n_out;
}
