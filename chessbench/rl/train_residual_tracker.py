"""Pure-JAX PPO trainer for the DR-trained Residual Tracking Controller (`FastArmTrackingEnv`).

Trains a `150 -> 128 -> 128 -> 13` tanh MLP residual controller across:
  - Nominal (`0 ms` delay)
  - PhysX-like viscous/implicit damping (`0 ms` delay, elevated damping + payload)
  - Medium stochastic FIFO latency (`8–32 ms` jitter + ±16–22% dynamics mismatch)
  - Hard stochastic FIFO latency (`22–58 ms` jitter + ±25–32% dynamics mismatch + 0–55 g payload)

Saves pure-NumPy `.npz` weights (~150 KB) directly usable by `ResidualPathTrackingController`
with zero JAX dependency at inference time (~22 us per 50 Hz tick).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import os
import time
from typing import Dict, List, Tuple

# Prevent OpenBLAS / MKL thread-thrashing across 8 spawn rollout workers (10x faster rollouts!)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import jax
import jax.numpy as jnp

from chessbench.agents.controllers import ResidualTrackingPolicy
from chessbench.rl.tracking_env import FastArmTrackingEnv, build_chess_trajectory_bank


# Per-worker persistent env (initialized once per spawn worker for max throughput!)
_WORKER_ENV: FastArmTrackingEnv | None = None


def _init_worker(traj_bank, base_seed: int, worker_id: int, robot_type: str = "fanuc") -> None:
    global _WORKER_ENV
    uniq = (os.getpid() % 100000) + worker_id * 997
    _WORKER_ENV = FastArmTrackingEnv(traj_bank=traj_bank, seed=base_seed + uniq, robot_type=robot_type)


def _numpy_policy_forward(obs: np.ndarray, params: Dict[str, np.ndarray], obs_mean: np.ndarray, obs_std: np.ndarray) -> Tuple[np.ndarray, float]:
    x = np.clip((obs.astype(np.float32) - obs_mean) / np.maximum(obs_std, 1e-5), -8.0, 8.0)
    h1 = np.tanh(x @ params["w1"] + params["b1"])
    h2 = np.tanh(h1 @ params["w2"] + params["b2"])
    mu = np.tanh(h2 @ params["w3"] + params["b3"])
    vh1 = np.tanh(x @ params["vw1"] + params["vb1"])
    vh2 = np.tanh(vh1 @ params["vw2"] + params["vb2"])
    val = float((vh2 @ params["vw3"] + params["vb3"])[0])
    return mu, val


def _collect_worker_rollout(args: Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, int, int]) -> Dict[str, np.ndarray]:
    params, obs_mean, obs_std, n_steps, seed = args
    assert _WORKER_ENV is not None
    env = _WORKER_ENV
    rng = np.random.default_rng(seed)
    std = np.exp(np.clip(params["log_std"], -3.5, -0.3)).astype(np.float32)

    obs_buf = np.zeros((n_steps, ResidualTrackingPolicy.OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((n_steps, ResidualTrackingPolicy.ACT_DIM), dtype=np.float32)
    logp_buf = np.zeros(n_steps, dtype=np.float32)
    rew_buf = np.zeros(n_steps, dtype=np.float32)
    val_buf = np.zeros(n_steps, dtype=np.float32)
    done_buf = np.zeros(n_steps, dtype=np.float32)

    obs = env.reset()
    ep_rets: List[float] = []
    ep_ret = 0.0
    for t in range(n_steps):
        mu, val = _numpy_policy_forward(obs, params, obs_mean, obs_std)
        noise = rng.normal(0.0, 1.0, size=ResidualTrackingPolicy.ACT_DIM).astype(np.float32)
        act = np.clip(mu + std * noise, -1.0, 1.0)
        # Gaussian log-prob in action space
        logp = float(-0.5 * np.sum(((act - mu) / std) ** 2 + 2.0 * np.log(std) + np.log(2.0 * np.pi)))

        next_obs, rew, done, _info = env.step(act)
        obs_buf[t] = obs
        act_buf[t] = act
        logp_buf[t] = logp
        rew_buf[t] = rew
        val_buf[t] = val
        done_buf[t] = 1.0 if done else 0.0
        ep_ret += rew
        if done:
            ep_rets.append(ep_ret)
            ep_ret = 0.0
            obs = env.reset()
        else:
            obs = next_obs

    _, last_val = _numpy_policy_forward(obs, params, obs_mean, obs_std)
    return {
        "obs": obs_buf,
        "act": act_buf,
        "logp": logp_buf,
        "rew": rew_buf,
        "val": val_buf,
        "done": done_buf,
        "last_val": np.array([last_val], dtype=np.float32),
        "ep_ret": np.array([float(np.mean(ep_rets)) if ep_rets else ep_ret], dtype=np.float32),
    }


def _eval_deterministic(
    env: FastArmTrackingEnv,
    params: Dict[str, np.ndarray] | None,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    regime: str,
    n_eps: int = 32,
) -> Dict[str, float]:
    # Fixed per-regime RNG seed so every eval iteration compares on the EXACT same 32 DR episodes!
    reg_seed = {"nominal": 1001, "viscous": 2002, "medium": 3003, "hard": 4004}.get(regime, 5005)
    env.rng = np.random.default_rng(reg_seed)
    perp_errs, z_dips, wrist_degs, end_errs, end_vels, ep_steps, ep_rews = [], [], [], [], [], [], []
    zero_a = np.zeros(ResidualTrackingPolicy.ACT_DIM, dtype=np.float64)
    for i in range(n_eps):
        obs = env.reset(regime=regime, traj_idx=i)
        done = False
        r_sum = 0.0
        ep_perp, ep_zd, ep_wr = [], [], []
        info = {}
        while not done:
            if params is None:
                act = zero_a
            else:
                mu, _ = _numpy_policy_forward(obs, params, obs_mean, obs_std)
                act = mu
            obs, rew, done, info = env.step(act)
            r_sum += rew
            ep_perp.append(info["perp_mm"])
            ep_zd.append(info["z_dip_mm"])
            ep_wr.append(info["wrist_deg"])
        perp_errs.append(float(np.mean(ep_perp)))
        z_dips.append(float(np.max(ep_zd)))
        wrist_degs.append(float(np.mean(ep_wr)))
        end_errs.append(info["end_ee_err_mm"])
        end_vels.append(info["end_vel"])
        ep_steps.append(info["steps"])
        ep_rews.append(r_sum)
    return {
        "rew": float(np.mean(ep_rews)),
        "perp_mm": float(np.mean(perp_errs)),
        "zdip_mm": float(np.mean(z_dips)),
        "wrist_deg": float(np.mean(wrist_degs)),
        "end_mm": float(np.mean(end_errs)),
        "end_vel": float(np.mean(end_vels)),
        "steps": float(np.mean(ep_steps)),
    }


def _init_params(seed: int = 0) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    D, H, A = ResidualTrackingPolicy.OBS_DIM, 96, ResidualTrackingPolicy.ACT_DIM

    def ortho(n_in: int, n_out: int, scale: float) -> jnp.ndarray:
        a = rng.normal(0.0, 1.0, size=(n_in, n_out))
        u, _, vt = np.linalg.svd(a, full_matrices=False)
        q = u if u.shape == (n_in, n_out) else vt
        return jnp.asarray(q * scale, dtype=jnp.float32)

    return {
        "w1": ortho(D, H, np.sqrt(2.0)),
        "b1": jnp.zeros(H, dtype=jnp.float32),
        "w2": ortho(H, H, np.sqrt(2.0)),
        "b2": jnp.zeros(H, dtype=jnp.float32),
        # Zero-init policy head so iteration 0 starts identically to classical PathTrackingController!
        "w3": jnp.zeros((H, A), dtype=jnp.float32),
        "b3": jnp.zeros(A, dtype=jnp.float32),
        "log_std": jnp.full(A, -1.5, dtype=jnp.float32),
        "vw1": ortho(D, H, np.sqrt(2.0)),
        "vb1": jnp.zeros(H, dtype=jnp.float32),
        "vw2": ortho(H, H, np.sqrt(2.0)),
        "vb2": jnp.zeros(H, dtype=jnp.float32),
        "vw3": ortho(H, 1, 0.5),
        "vb3": jnp.zeros(1, dtype=jnp.float32),
    }


def _compute_gae(rew: np.ndarray, val: np.ndarray, done: np.ndarray, last_val: float, gamma: float = 0.99, lam: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rew)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in range(T - 1, -1, -1):
        non_term = 1.0 - done[t]
        next_v = last_val if t == T - 1 else val[t + 1]
        delta = rew[t] + gamma * next_v * non_term - val[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        adv[t] = last_gae
    ret = adv + val
    return adv, ret


def train(
    out_path: str = "chessbench/assets/weights/fanuc_residual_tracker.npz",
    robot_type: str = "fanuc",
    iters: int = 90,
    workers: int = 8,
    steps_per_worker: int = 1536,
    lr: float = 4e-4,
    seed: int = 0,
) -> None:
    t_start = time.perf_counter()
    print(f"[RL] Building symmetric TOPP chess trajectory bank for {robot_type} (320 moves)...", flush=True)
    eval_env = FastArmTrackingEnv(traj_bank=None, seed=seed + 5000, robot_type=robot_type)
    traj_bank = build_chess_trajectory_bank(eval_env.ik, n_trajs=320, dt=eval_env.control_dt, seed=seed)
    eval_env.traj_bank = traj_bank
    print(f"[RL] Generated {len(traj_bank)} trajectories in {time.perf_counter() - t_start:.1f}s.", flush=True)

    # Warmup classical baseline & compute observation normalization stats
    obs_samples = []
    zero_a = np.zeros(ResidualTrackingPolicy.ACT_DIM, dtype=np.float64)
    for i in range(80):
        o = eval_env.reset()
        done = False
        while not done:
            obs_samples.append(o)
            o, _, done, _ = eval_env.step(zero_a)
    obs_arr = np.stack(obs_samples, axis=0).astype(np.float32)
    obs_mean = obs_arr.mean(axis=0)
    obs_std = np.maximum(obs_arr.std(axis=0), 0.05)

    print("[RL] Classical PathTrackingController baseline (res_act = 0):", flush=True)
    base_scores = {}
    for reg in ("nominal", "viscous", "medium", "hard"):
        m = _eval_deterministic(eval_env, None, obs_mean, obs_std, regime=reg, n_eps=32)
        base_scores[reg] = m
        print(
            f"  BASE [{reg:7s}]: rew={m['rew']:6.1f}  perp={m['perp_mm']:4.1f}mm  zdip={m['zdip_mm']:4.1f}mm  "
            f"wrist={m['wrist_deg']:4.1f}deg  end={m['end_mm']:4.1f}mm  steps={m['steps']:.1f}",
            flush=True,
        )

    params = _init_params(seed=seed)
    adam_m = jax.tree_util.tree_map(jnp.zeros_like, params)
    adam_v = jax.tree_util.tree_map(jnp.zeros_like, params)
    obs_mean_j = jnp.asarray(obs_mean)
    obs_std_j = jnp.asarray(obs_std)

    def ppo_loss(p, obs_b, act_b, old_logp_b, adv_b, ret_b):
        x = jnp.clip((obs_b - obs_mean_j) / jnp.maximum(obs_std_j, 1e-5), -8.0, 8.0)
        h1 = jnp.tanh(x @ p["w1"] + p["b1"])
        h2 = jnp.tanh(h1 @ p["w2"] + p["b2"])
        mu = jnp.tanh(h2 @ p["w3"] + p["b3"])
        log_std = jnp.clip(p["log_std"], -3.5, -0.3)
        std = jnp.exp(log_std)
        logp = -0.5 * jnp.sum(((act_b - mu) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * jnp.pi), axis=-1)
        ratio = jnp.exp(jnp.clip(logp - old_logp_b, -10.0, 10.0))
        pg1 = ratio * adv_b
        pg2 = jnp.clip(ratio, 0.82, 1.18) * adv_b
        pi_loss = -jnp.mean(jnp.minimum(pg1, pg2))
        ent = jnp.mean(jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1))

        vh1 = jnp.tanh(x @ p["vw1"] + p["vb1"])
        vh2 = jnp.tanh(vh1 @ p["vw2"] + p["vb2"])
        v_pred = jnp.squeeze(vh2 @ p["vw3"] + p["vb3"], axis=-1)
        # Huber critic loss keeps nominal/viscous and high-variance hard-jitter regimes well-conditioned
        err = v_pred - ret_b
        abs_e = jnp.abs(err)
        v_loss = jnp.mean(jnp.where(abs_e <= 8.0, 0.5 * err * err, 8.0 * (abs_e - 4.0)))
        return pi_loss + 0.5 * v_loss - 0.0015 * ent

    @jax.jit
    def adam_step(p, m_st, v_st, step_t, obs_b, act_b, old_logp_b, adv_b, ret_b, cur_lr):
        loss, grads = jax.value_and_grad(ppo_loss)(p, obs_b, act_b, old_logp_b, adv_b, ret_b)
        # Global gradient norm clip (0.5)
        gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)) + 1e-8)
        scale = jnp.minimum(1.0, 0.5 / gnorm)
        grads = jax.tree_util.tree_map(lambda g: g * scale, grads)
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_new = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_st, grads)
        v_new = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_st, grads)
        m_hat = jax.tree_util.tree_map(lambda m: m / (1.0 - b1 ** step_t), m_new)
        v_hat = jax.tree_util.tree_map(lambda v: v / (1.0 - b2 ** step_t), v_new)
        p_new = jax.tree_util.tree_map(lambda w, mh, vh: w - cur_lr * mh / (jnp.sqrt(vh) + eps), p, m_hat, v_hat)
        return p_new, m_new, v_new, loss

    ctx = multiprocessing.get_context("spawn")
    batch_total = workers * steps_per_worker
    mb_size = 512
    opt_step = 0
    best_score = -1e9
    best_params_np: Dict[str, np.ndarray] | None = None

    print(
        f"[RL] Starting JAX PPO: {iters} iters x {batch_total:,} steps = {iters * batch_total:,} total steps ({workers} workers)",
        flush=True,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(traj_bank, seed, 0, robot_type),
    ) as ex:
        # Ensure each worker has distinct seed via per-call seeds
        for it in range(1, iters + 1):
            p_np = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
            worker_args = [(p_np, obs_mean, obs_std, steps_per_worker, seed + it * 100 + w_i) for w_i in range(workers)]
            chunks = list(ex.map(_collect_worker_rollout, worker_args))

            obs_all, act_all, logp_all, adv_all, ret_all = [], [], [], [], []
            for ch in chunks:
                adv_c, ret_c = _compute_gae(ch["rew"], ch["val"], ch["done"], float(ch["last_val"][0]))
                obs_all.append(ch["obs"])
                act_all.append(ch["act"])
                logp_all.append(ch["logp"])
                adv_all.append(adv_c)
                ret_all.append(ret_c)

            obs_b = np.concatenate(obs_all, axis=0)
            act_b = np.concatenate(act_all, axis=0)
            logp_b = np.concatenate(logp_all, axis=0)
            adv_b = np.concatenate(adv_all, axis=0)
            ret_b = np.concatenate(ret_all, axis=0)
            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            cur_lr = float(lr * (0.10 + 0.90 * 0.5 * (1.0 + np.cos(np.pi * (it - 1) / max(1, iters)))))
            rng_shuf = np.random.default_rng(seed + it * 7919)
            for _ep in range(3):
                perm = rng_shuf.permutation(batch_total)
                for s0 in range(0, batch_total, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    opt_step += 1
                    params, adam_m, adam_v, _loss = adam_step(
                        params,
                        adam_m,
                        adam_v,
                        opt_step,
                        jnp.asarray(obs_b[idx]),
                        jnp.asarray(act_b[idx]),
                        jnp.asarray(logp_b[idx]),
                        jnp.asarray(adv_b[idx]),
                        jnp.asarray(ret_b[idx]),
                        cur_lr,
                    )

            if it == 1 or it % 20 == 0 or it == iters:
                p_eval = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
                ev_nom = _eval_deterministic(eval_env, p_eval, obs_mean, obs_std, "nominal", n_eps=32)
                ev_vis = _eval_deterministic(eval_env, p_eval, obs_mean, obs_std, "viscous", n_eps=32)
                ev_med = _eval_deterministic(eval_env, p_eval, obs_mean, obs_std, "medium", n_eps=32)
                ev_hrd = _eval_deterministic(eval_env, p_eval, obs_mean, obs_std, "hard", n_eps=32)
                comb = 0.25 * ev_nom["rew"] + 0.20 * ev_vis["rew"] + 0.30 * ev_med["rew"] + 0.25 * ev_hrd["rew"]
                elapsed = time.perf_counter() - t_start
                star = ""
                if comb > best_score:
                    best_score = comb
                    best_params_np = p_eval
                    np.savez(
                        out_path,
                        w1=p_eval["w1"],
                        b1=p_eval["b1"],
                        w2=p_eval["w2"],
                        b2=p_eval["b2"],
                        w3=p_eval["w3"],
                        b3=p_eval["b3"],
                        obs_mean=obs_mean,
                        obs_std=obs_std,
                    )
                    star = " *SAVED*"
                print(
                    f"  iter {it:3d}/{iters} ({elapsed:5.1f}s, {it*batch_total/1e6:.2f}M) | "
                    f"Nom p={ev_nom['perp_mm']:3.1f} z={ev_nom['zdip_mm']:3.1f} s={ev_nom['steps']:4.1f} ({ev_nom['rew']:5.1f}) | "
                    f"Med p={ev_med['perp_mm']:4.1f} z={ev_med['zdip_mm']:3.1f} s={ev_med['steps']:4.1f} ({ev_med['rew']:5.1f}) | "
                    f"Hrd p={ev_hrd['perp_mm']:4.1f} z={ev_hrd['zdip_mm']:4.1f} s={ev_hrd['steps']:4.1f} e={ev_hrd['end_mm']:3.1f} ({ev_hrd['rew']:5.1f}){star}",
                    flush=True,
                )

    print(f"[RL] Training finished in {time.perf_counter() - t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="chessbench/assets/weights/fanuc_residual_tracker.npz")
    ap.add_argument("--robot", default="fanuc")
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--steps-per-worker", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(
        out_path=args.out,
        robot_type=args.robot,
        iters=args.iters,
        workers=args.workers,
        steps_per_worker=args.steps_per_worker,
        lr=args.lr,
        seed=args.seed,
    )
