"""ELO rating tracker and round-robin robotic chess tournament runner."""

from __future__ import annotations

import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import multiprocessing
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from chessbench.agents import make_agent
from chessbench.chess_core import TerminationReason
from chessbench.config import Color, GameConfig, ObservationConfig
from .runner import GameResult, run_game


@dataclass
class AgentStats:
    name: str
    rating: float = 1200.0
    rating_se: Optional[float] = None
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    # Granular win reasons
    wins_by_checkmate: int = 0
    wins_by_timeout: int = 0
    wins_by_forfeit: int = 0
    # Granular loss reasons
    losses_by_checkmate: int = 0
    losses_by_timeout: int = 0
    losses_by_forfeit: int = 0
    # Granular draw reasons
    draws_by_stalemate: int = 0
    draws_by_repetition: int = 0
    draws_by_fifty_move: int = 0
    draws_by_insufficient: int = 0
    draws_by_max_moves: int = 0
    draws_by_sim_timeout: int = 0
    # Color & physical execution diagnostics
    games_as_white: int = 0
    games_as_black: int = 0
    wins_as_white: int = 0
    wins_as_black: int = 0
    time_forfeits: int = 0  # kept for backward compatibility (== losses_by_timeout)
    illegal_clock_presses: int = 0
    off_turn_violations: int = 0
    pieces_knocked: int = 0
    total_moves: int = 0
    total_move_time_sec: float = 0.0
    total_compute_sec: float = 0.0
    fastest_move_sec: Optional[float] = None
    slowest_move_sec: Optional[float] = None

    @property
    def avg_move_time_sec(self) -> float:
        return self.total_move_time_sec / self.total_moves if self.total_moves > 0 else 0.0

    @property
    def avg_compute_ms_per_move(self) -> float:
        return (1000.0 * self.total_compute_sec / self.total_moves) if self.total_moves > 0 else 0.0

    @property
    def draws_chess(self) -> int:
        return (
            self.draws_by_stalemate
            + self.draws_by_repetition
            + self.draws_by_fifty_move
            + self.draws_by_insufficient
        )

    @property
    def draws_limit(self) -> int:
        return self.draws_by_max_moves + self.draws_by_sim_timeout

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["avg_move_time_sec"] = round(self.avg_move_time_sec, 4)
        d["avg_compute_ms_per_move"] = round(self.avg_compute_ms_per_move, 3)
        d["knocks_per_game"] = round(self.pieces_knocked / self.games, 3) if self.games > 0 else 0.0
        d["draws_chess"] = self.draws_chess
        d["draws_limit"] = self.draws_limit
        return d


class EloTracker:
    """Standard Elo rating tracker across wildly different robotic / VLA / classical policies."""

    def __init__(
        self,
        initial_elo: float = 1200.0,
        k_factor: float = 32.0,
        anchored_agents: Optional[Set[str]] = None,
    ) -> None:
        self.initial_elo = float(initial_elo)
        self.k_factor = float(k_factor)
        self.anchored_agents = anchored_agents or set()
        self.anchor_name: Optional[str] = None
        self.anchor_rating: Optional[float] = None
        self.stats: Dict[str, AgentStats] = {}
        self.history: List[Dict] = []

    def ensure_agent(self, name: str, initial_rating: Optional[float] = None) -> AgentStats:
        if name not in self.stats:
            self.stats[name] = AgentStats(
                name=name,
                rating=self.initial_elo if initial_rating is None else float(initial_rating),
            )
        return self.stats[name]

    @staticmethod
    def _record_win_loss_reason(winner_st: AgentStats, loser_st: AgentStats, reason: TerminationReason) -> None:
        if reason == TerminationReason.CHECKMATE:
            winner_st.wins_by_checkmate += 1
            loser_st.losses_by_checkmate += 1
        elif reason == TerminationReason.TIME_FORFEIT:
            winner_st.wins_by_timeout += 1
            loser_st.losses_by_timeout += 1
            loser_st.time_forfeits += 1
        else:
            winner_st.wins_by_forfeit += 1
            loser_st.losses_by_forfeit += 1

    @staticmethod
    def _record_draw_reason(st: AgentStats, reason: TerminationReason) -> None:
        if reason == TerminationReason.STALEMATE:
            st.draws_by_stalemate += 1
        elif reason == TerminationReason.THREEFOLD_REPETITION:
            st.draws_by_repetition += 1
        elif reason == TerminationReason.FIFTY_MOVE_RULE:
            st.draws_by_fifty_move += 1
        elif reason == TerminationReason.INSUFFICIENT_MATERIAL:
            st.draws_by_insufficient += 1
        elif reason == TerminationReason.MAX_MOVES_REACHED:
            st.draws_by_max_moves += 1
        else:
            st.draws_by_sim_timeout += 1

    @staticmethod
    def _record_move_dur(st: AgentStats, dur: float) -> None:
        st.total_moves += 1
        st.total_move_time_sec += dur
        if st.fastest_move_sec is None or dur < st.fastest_move_sec:
            st.fastest_move_sec = dur
        if st.slowest_move_sec is None or dur > st.slowest_move_sec:
            st.slowest_move_sec = dur

    def record_game(
        self,
        result: GameResult,
        white_key: Optional[str] = None,
        black_key: Optional[str] = None,
    ) -> None:
        w_id = white_key or result.white_name
        b_id = black_key or result.black_name
        ws = self.ensure_agent(w_id)
        bs = self.ensure_agent(b_id)

        reason = result.outcome.reason
        ws.games_as_white += 1
        bs.games_as_black += 1

        if result.outcome.winner == Color.WHITE:
            s_w, s_b = 1.0, 0.0
            ws.wins += 1
            ws.wins_as_white += 1
            bs.losses += 1
            self._record_win_loss_reason(ws, bs, reason)
        elif result.outcome.winner == Color.BLACK:
            s_w, s_b = 0.0, 1.0
            ws.losses += 1
            bs.wins += 1
            bs.wins_as_black += 1
            self._record_win_loss_reason(bs, ws, reason)
        else:
            s_w, s_b = 0.5, 0.5
            ws.draws += 1
            bs.draws += 1
            self._record_draw_reason(ws, reason)
            self._record_draw_reason(bs, reason)

        ws.games += 1
        bs.games += 1
        ws.illegal_clock_presses += result.white_illegal_presses
        bs.illegal_clock_presses += result.black_illegal_presses
        ws.off_turn_violations += result.white_off_turn_violations
        bs.off_turn_violations += result.black_off_turn_violations
        ws.pieces_knocked += result.white_pieces_knocked
        bs.pieces_knocked += result.black_pieces_knocked
        ws.total_compute_sec += result.white_compute_sec
        bs.total_compute_sec += result.black_compute_sec

        for mover, _, dur in result.move_log:
            if mover == Color.WHITE.value:
                self._record_move_dur(ws, dur)
            else:
                self._record_move_dur(bs, dur)

        e_w = 1.0 / (1.0 + 10.0 ** ((bs.rating - ws.rating) / 400.0))
        e_b = 1.0 - e_w

        if w_id not in self.anchored_agents:
            ws.rating += self.k_factor * (s_w - e_w)
        if b_id not in self.anchored_agents:
            bs.rating += self.k_factor * (s_b - e_b)

        self.history.append(
            {
                "white": w_id,
                "black": b_id,
                "result": result.outcome.result_str,
                "winner": result.outcome.winner.value if result.outcome.winner else None,
                "reason": reason.value,
                "plies": len(result.moves_uci),
                "sim_duration_sec": round(result.sim_duration_sec, 2),
                "white_time_left_sec": round(result.white_time_left_sec, 2),
                "black_time_left_sec": round(result.black_time_left_sec, 2),
                "white_avg_move_sec": round(result.avg_white_move_sec, 3),
                "black_avg_move_sec": round(result.avg_black_move_sec, 3),
                "white_illegal_presses": result.white_illegal_presses,
                "black_illegal_presses": result.black_illegal_presses,
                "white_off_turn_violations": result.white_off_turn_violations,
                "black_off_turn_violations": result.black_off_turn_violations,
                "white_pieces_knocked": result.white_pieces_knocked,
                "black_pieces_knocked": result.black_pieces_knocked,
                "white_elo_after": round(ws.rating, 1),
                "black_elo_after": round(bs.rating, 1),
            }
        )

    def termination_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for m in self.history:
            r = str(m["reason"])
            counts[r] = counts.get(r, 0) + 1
        return counts

    def summary_dict(self) -> Dict:
        total = len(self.history)
        w_wins = sum(1 for m in self.history if m["result"] == "1-0")
        b_wins = sum(1 for m in self.history if m["result"] == "0-1")
        draws = total - w_wins - b_wins
        term = self.termination_counts()
        total_knocks = sum(
            int(m.get("white_pieces_knocked", 0)) + int(m.get("black_pieces_knocked", 0))
            for m in self.history
        )
        return {
            "total_games": total,
            "white_wins": w_wins,
            "black_wins": b_wins,
            "draws": draws,
            "decisive_games": w_wins + b_wins,
            "actual_chess_wins": term.get(TerminationReason.CHECKMATE.value, 0),
            "timeout_wins": term.get(TerminationReason.TIME_FORFEIT.value, 0),
            "timeout_losses": term.get(TerminationReason.TIME_FORFEIT.value, 0),
            "total_pieces_knocked": total_knocks,
            "termination_counts": term,
        }

    def calibrate_ratings(
        self,
        anchor_name: Optional[str] = None,
        anchor_rating: float = 1000.0,
        prior_scale_elo: float = 400.0,
        max_iters: int = 80,
        anchors: Optional[Dict[str, float]] = None,
    ) -> None:
        """Fit order-invariant regularized Bradley-Terry / Elo MAP ratings pinned to one or more anchor agents.

        Solves for ratings `r_i` maximizing log-likelihood of all recorded match outcomes in `self.history`
        subject to `r[a] === anchor_map[a]` for every anchor `a` (e.g. Stockfish `UCI_Elo` anchors
        `{magic_sf1320: 1320, magic_sf1500: 1500, magic_sf1800: 1800, magic_sf2000: 2000}` or single
        `magic_1000 = 1000.0`) plus a weak Gaussian prior so even undefeated or winless agents receive
        finite, calibrated ELO ratings with exact Hessian standard errors (`±SE`).
        """
        import math

        anchor_map: Dict[str, float] = {}
        if anchors:
            for k_a, v_a in anchors.items():
                anchor_map[str(k_a)] = float(v_a)
        elif anchor_name is not None:
            anchor_map[str(anchor_name)] = float(anchor_rating)
        if not anchor_map:
            raise ValueError("calibrate_ratings requires either `anchor_name` or non-empty `anchors`")
        for k_a in anchor_map:
            if k_a not in self.stats:
                raise ValueError(f"Anchor agent {k_a!r} not found in tracker ({list(self.stats)})")

        names = list(self.stats.keys())
        idx_map = {n: i for i, n in enumerate(names)}
        anchor_indices = {idx_map[k_a]: v_a for k_a, v_a in anchor_map.items()}
        prior_center = float(np.mean(list(anchor_map.values())))
        n = len(names)
        scale = math.log(10.0) / 400.0
        inv_var = 1.0 / (float(prior_scale_elo) ** 2)

        # Extract `(wi, bi, s_w)` tuples from history
        games: List[tuple[int, int, float]] = []
        for m in self.history:
            w_n, b_n, res_s = str(m["white"]), str(m["black"]), str(m["result"])
            if w_n not in idx_map or b_n not in idx_map:
                continue
            sw = 1.0 if res_s == "1-0" else (0.0 if res_s == "0-1" else 0.5)
            games.append((idx_map[w_n], idx_map[b_n], sw))

        r = np.full(n, prior_center, dtype=np.float64)
        for a_idx, a_val in anchor_indices.items():
            r[a_idx] = a_val
        free = [i for i in range(n) if i not in anchor_indices]
        H = np.zeros((n, n), dtype=np.float64)
        for _ in range(max_iters):
            grad = np.zeros(n, dtype=np.float64)
            H.fill(0.0)
            for i in free:
                grad[i] -= (r[i] - prior_center) * inv_var
                H[i, i] += inv_var
            for wi, bi, sw in games:
                z = max(-30.0, min(30.0, scale * float(r[wi] - r[bi])))
                pw = 1.0 / (1.0 + math.exp(-z))
                diff = sw - pw
                w_info = scale * scale * pw * (1.0 - pw)
                grad[wi] += scale * diff
                grad[bi] -= scale * diff
                H[wi, wi] += w_info
                H[bi, bi] += w_info
                H[wi, bi] -= w_info
                H[bi, wi] -= w_info
            if not free:
                break
            H_ff = H[np.ix_(free, free)]
            try:
                step_f = np.linalg.solve(H_ff, grad[free])
            except np.linalg.LinAlgError:
                step_f = grad[free] / np.maximum(np.diag(H_ff), 1e-12)
            step_f = np.clip(step_f, -120.0, 120.0)
            r[free] += step_f
            for a_idx, a_val in anchor_indices.items():
                r[a_idx] = a_val
            if float(np.max(np.abs(step_f))) < 1e-5:
                break

        se = np.zeros(n, dtype=np.float64)
        if free:
            H_ff = H[np.ix_(free, free)]
            try:
                cov_ff = np.linalg.inv(H_ff)
                for k_i, i in enumerate(free):
                    se[i] = math.sqrt(max(0.0, float(cov_ff[k_i, k_i])))
            except np.linalg.LinAlgError:
                for i in free:
                    se[i] = math.sqrt(1.0 / max(float(H[i, i]), 1e-12))

        for n_k, r_val, se_val in zip(names, r, se):
            self.stats[n_k].rating = float(r_val)
            self.stats[n_k].rating_se = 0.0 if n_k in anchor_map else round(float(se_val), 1)
        for k_a in anchor_map:
            self.anchored_agents.add(k_a)
        self.anchor_map: Dict[str, float] = dict(anchor_map)
        first_k = next(iter(anchor_map))
        self.anchor_name = first_k
        self.anchor_rating = float(anchor_map[first_k])

    def leaderboard(self) -> List[AgentStats]:
        return sorted(self.stats.values(), key=lambda s: s.rating, reverse=True)

    def format_leaderboard(self, detailed: bool = True) -> str:
        header = (
            f"{'Rank':<5} {'Agent':<24} {'ELO (±SE)':>13} {'Games':>5} "
            f"{'W-D-L':>9} {'Win(Mate/Time)':>15} {'Loss(Mate/Time)':>15} "
            f"{'Draw(Chs/Cap)':>13} {'Knocks':>6} {'BadPrs':>6} {'OffVio':>6} {'Fast(s)':>7} {'AvgMv(s)':>8}"
        )
        sep = "-" * len(header)
        rows = [header, sep]
        for idx, st in enumerate(self.leaderboard(), start=1):
            wdl = f"{st.wins}-{st.draws}-{st.losses}"
            w_mt = f"{st.wins_by_checkmate}/{st.wins_by_timeout}"
            if st.wins_by_forfeit > 0:
                w_mt += f"+{st.wins_by_forfeit}"
            l_mt = f"{st.losses_by_checkmate}/{st.losses_by_timeout}"
            if st.losses_by_forfeit > 0:
                l_mt += f"+{st.losses_by_forfeit}"
            d_cc = f"{st.draws_chess}/{st.draws_limit}"
            fast_s = f"{st.fastest_move_sec:7.2f}" if st.fastest_move_sec is not None else f"{'-':>7}"
            if st.rating_se is not None and st.rating_se > 0.0:
                elo_s = f"{st.rating:6.1f} ±{st.rating_se:4.0f}"
            else:
                elo_s = f"{st.rating:13.1f}"
            rows.append(
                f"{idx:<5} {st.name:<24} {elo_s:>13} {st.games:5d} "
                f"{wdl:>9} {w_mt:>15} {l_mt:>15} "
                f"{d_cc:>13} {st.pieces_knocked:6d} {st.illegal_clock_presses:6d} {st.off_turn_violations:6d} "
                f"{fast_s} {st.avg_move_time_sec:8.2f}"
            )

        if detailed and self.history:
            s = self.summary_dict()
            total = max(1, s["total_games"])
            term = s["termination_counts"]
            mates = term.get(TerminationReason.CHECKMATE.value, 0)
            timeouts = term.get(TerminationReason.TIME_FORFEIT.value, 0)
            forfeits = term.get(TerminationReason.ILLEGAL_ACTION_FORFEIT.value, 0)
            stale = term.get(TerminationReason.STALEMATE.value, 0)
            rep = term.get(TerminationReason.THREEFOLD_REPETITION.value, 0)
            fifty = term.get(TerminationReason.FIFTY_MOVE_RULE.value, 0)
            insuff = term.get(TerminationReason.INSUFFICIENT_MATERIAL.value, 0)
            max_m = term.get(TerminationReason.MAX_MOVES_REACHED.value, 0)
            sim_t = term.get(TerminationReason.SIM_TIMEOUT.value, 0)

            rows.append(sep)
            amap = getattr(self, "anchor_map", None)
            if amap and len(amap) > 1:
                a_desc = ", ".join(f"{k}={v:.0f}" for k, v in sorted(amap.items(), key=lambda kv: kv[1]))
                rows.append(f"ELO Calibration: Multi-Anchor Bradley-Terry MAP pinned to [{a_desc}]")
            elif self.anchor_name is not None and self.anchor_rating is not None:
                rows.append(
                    f"ELO Calibration: Bradley-Terry MAP anchored to {self.anchor_name} = {self.anchor_rating:.1f} ELO"
                )
            rows.append(
                f"Tournament Outcome Summary ({s['total_games']} games | "
                f"White {s['white_wins']} - {s['draws']} Draws - Black {s['black_wins']}):"
            )
            rows.append(
                f"  Decisive Wins : {s['decisive_games']:3d} ({100.0 * s['decisive_games'] / total:5.1f}%) -> "
                f"Actual Checkmate: {mates} ({100.0 * mates / total:4.1f}%) | "
                f"Timeout: {timeouts} ({100.0 * timeouts / total:4.1f}%)"
                + (f" | Forfeit: {forfeits}" if forfeits else "")
            )
            rows.append(
                f"  Draws         : {s['draws']:3d} ({100.0 * s['draws'] / total:5.1f}%) -> "
                f"Repetition: {rep} | Stalemate: {stale} | 50-Move: {fifty} | "
                f"InsuffMat: {insuff} | MaxPlies: {max_m}"
                + (f" | SimTimeout: {sim_t}" if sim_t else "")
            )
            rows.append(
                f"  Disorder Stats: Total Pieces Knocked/Thrown: {s['total_pieces_knocked']} "
                f"({s['total_pieces_knocked'] / total:.2f}/game) | "
                f"Losses by Timeout: {timeouts}/{s['decisive_games']} decisive games "
                f"({100.0 * timeouts / max(1, s['decisive_games']):.1f}%)"
            )
        return "\n".join(rows)

    def save_json(self, path: str) -> None:
        payload = {
            "summary": self.summary_dict(),
            "leaderboard": [s.to_dict() for s in self.leaderboard()],
            "matches": self.history,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


def _run_tournament_match_worker(
    job: Tuple[int, str, str, GameConfig],
) -> Tuple[int, str, str, GameResult]:
    """Top-level worker for parallel `run_tournament(..., workers>1)` execution."""
    match_idx, w_spec, b_spec, cfg = job
    w_agent = make_agent(w_spec, seed=cfg.seed * 2)
    b_agent = make_agent(b_spec, seed=cfg.seed * 2 + 1)
    try:
        res = run_game(cfg, w_agent, b_agent, verbose=False)
    finally:
        w_agent.close()
        b_agent.close()
    return (match_idx, w_spec, b_spec, res)


def _infer_calibrated_anchor_elo(spec: str) -> Optional[float]:
    """Infer known anchor ELO for Stockfish (`magic_sf1320`, `magic_sf1500`, `magic_sf:elo=1600`) or `magic_1000`/`magic_1500`."""
    low = spec.strip().lower()
    head, _, rest = low.partition(":")
    if head.startswith("magic_sf"):
        suffix = head[len("magic_sf") :]
        if suffix.isdigit():
            return float(int(suffix))
        for part in rest.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() == "elo":
                    try:
                        return float(v.strip())
                    except ValueError:
                        return None
        return None
    if head in ("magic_1000", "magic_1500"):
        for part in rest.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() == "elo":
                    try:
                        return float(v.strip())
                    except ValueError:
                        pass
        return float(int(head.split("_", 1)[1]))
    return None


def run_tournament(
    agent_specs: Sequence[str],
    base_config: GameConfig,
    rounds: int = 1,
    verbose: bool = True,
    save_json_path: Optional[str] = None,
    anchor_spec: Optional[str] = None,
    anchor_elo: float = 1000.0,
    workers: int = 1,
) -> EloTracker:
    """Run a color-balanced round-robin ELO tournament across `agent_specs`.

    Supports single-anchor calibration (`anchor_spec`, e.g. `'magic_1000'` or `'magic_sf1500'`) AND
    automatic multi-anchor Stockfish calibration whenever `magic_sf*` agents (e.g. `magic_sf1320`,
    `magic_sf1500`, `magic_sf1800`, `magic_sf2000`) are included in `agent_specs`!
    """
    specs: List[str] = list(agent_specs)
    anchor_map: Dict[str, float] = {}
    if anchor_spec is not None:
        if anchor_spec not in specs:
            specs.append(anchor_spec)
        inferred = _infer_calibrated_anchor_elo(anchor_spec)
        eff_val = float(anchor_elo) if (anchor_elo != 1000.0 or inferred is None) else inferred
        anchor_map[anchor_spec] = eff_val
    else:
        # Prefer Stockfish UCI_Elo anchors if present (multi-anchor!); else fall back to magic_1000 / magic_1500
        sf_anchors = {
            sp: float(val)
            for sp in specs
            if sp.strip().lower().split(":", 1)[0].startswith("magic_sf")
            for val in [_infer_calibrated_anchor_elo(sp)]
            if val is not None
        }
        if sf_anchors:
            anchor_map = sf_anchors
        else:
            for sp in specs:
                head = sp.strip().lower().split(":", 1)[0]
                if head in ("magic_1000", "magic_1500"):
                    val = _infer_calibrated_anchor_elo(sp)
                    if val is not None:
                        anchor_map[sp] = val

    if len(specs) < 2:
        raise ValueError("Tournament requires at least 2 agent specs")

    init_elo = float(np.mean(list(anchor_map.values()))) if anchor_map else 1200.0
    tracker = EloTracker(
        initial_elo=init_elo,
        anchored_agents=set(anchor_map.keys()),
    )
    for sp in specs:
        tracker.ensure_agent(sp, initial_rating=anchor_map.get(sp))

    jobs: List[Tuple[int, str, str, GameConfig]] = []
    match_idx = 0
    for _r in range(rounds):
        for i in range(len(specs)):
            for j in range(len(specs)):
                if i == j:
                    continue
                w_spec = specs[i]
                b_spec = specs[j]
                match_idx += 1
                cfg = copy.deepcopy(base_config)
                cfg.seed = base_config.seed + match_idx
                w_low = w_spec.strip().lower()
                b_low = b_spec.strip().lower()
                w_head = w_low.split(":", 1)[0]
                b_head = b_low.split(":", 1)[0]
                if w_head == "human" or w_head.startswith("magic") or (w_head == "vlm_move" and "mode=magic" in w_low):
                    cfg.white_robot.enabled = False
                    cfg.allow_magic_white = True
                if b_head == "human" or b_head.startswith("magic") or (b_head == "vlm_move" and "mode=magic" in b_low):
                    cfg.black_robot.enabled = False
                    cfg.allow_magic_black = True
                w_rgbd = w_head == "apex_rgbd" or (w_head == "apex" and "obs=rgbd" in w_low)
                b_rgbd = b_head == "apex_rgbd" or (b_head == "apex" and "obs=rgbd" in b_low)
                if cfg.white_obs.mode == "privileged":
                    if w_rgbd:
                        cfg.white_obs = ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True)
                    elif w_head in ("vlm_move", "vlm_ee"):
                        cfg.white_obs = ObservationConfig(mode="pixels", include_depth=True)
                if cfg.black_obs.mode == "privileged":
                    if b_rgbd:
                        cfg.black_obs = ObservationConfig(mode="pixels", cameras=("overhead",), image_size=(256, 256), include_depth=True)
                    elif b_head in ("vlm_move", "vlm_ee"):
                        cfg.black_obs = ObservationConfig(mode="pixels", include_depth=True)
                jobs.append((match_idx, w_spec, b_spec, cfg))

    n_workers = max(1, int(workers))
    if n_workers > 1 and len(jobs) > 1:
        # Use 'spawn' context so MuJoCo EGL OpenGL contexts are cleanly created per worker process!
        ctx = multiprocessing.get_context("spawn")
        results_by_idx: Dict[int, Tuple[str, str, GameResult]] = {}
        with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=ctx) as pool:
            futs = [pool.submit(_run_tournament_match_worker, job) for job in jobs]
            for fut in as_completed(futs):
                m_idx, w_s, b_s, res = fut.result()
                results_by_idx[m_idx] = (w_s, b_s, res)
                if verbose:
                    print(
                        f"[Match {m_idx}/{len(jobs)}] {w_s} vs {b_s} -> {res.outcome.result_str} "
                        f"({res.outcome.reason.value}, {len(res.moves_uci)} plies, "
                        f"W_left={res.white_time_left_sec:.1f}s, B_left={res.black_time_left_sec:.1f}s)",
                        flush=True,
                    )
        for m_idx in sorted(results_by_idx):
            w_s, b_s, res = results_by_idx[m_idx]
            tracker.record_game(res, white_key=w_s, black_key=b_s)
    else:
        for m_idx, w_spec, b_spec, cfg in jobs:
            w_agent = make_agent(w_spec, seed=cfg.seed * 2)
            b_agent = make_agent(b_spec, seed=cfg.seed * 2 + 1)
            if verbose:
                print(f"[Match {m_idx}] White={w_spec} vs Black={b_spec} ...")
            try:
                res = run_game(cfg, w_agent, b_agent, verbose=False)
            finally:
                w_agent.close()
                b_agent.close()
            tracker.record_game(res, white_key=w_spec, black_key=b_spec)
            if verbose:
                print(
                    f"  -> {res.outcome.result_str} ({res.outcome.reason.value}, {len(res.moves_uci)} plies, "
                    f"W_left={res.white_time_left_sec:.1f}s, B_left={res.black_time_left_sec:.1f}s)"
                )

    if anchor_map:
        tracker.calibrate_ratings(anchors=anchor_map)

    if save_json_path:
        tracker.save_json(save_json_path)
    return tracker
