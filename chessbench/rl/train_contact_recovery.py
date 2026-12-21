"""Pure-JAX PPO trainer for Env-Aware Contact Grasping & Fallen-Piece Recovery (`FastContactRecoveryEnv`).

Trains a `72 -> 128 -> 128 -> 6` tanh MLP operating in robot-base Cartesian velocity + wrist yaw +
active wrist pitch + gripper space, conditioned on:
  - Proprioception (`ee_pos`, `ee_vel`, `yaw`, `tilt`, `opening_m`, `grip_cmd`)
  - Live 6-axis wrist F/T & left/right finger-pad normal/shear contact forces (with realistic noise)
  - Target piece 6-DoF pose, axis, snout flag, dimensions & destination square
  - Nearest 4 standing/fallen neighbor piece poses & heights (true env-aware collision avoidance!)

Saves pure-NumPy `.npz` weights (~120 KB) directly usable by `ApexBulletAgent` with zero JAX runtime
dependency (~15 us per 50 Hz tick).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import os
import time
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import jax
import jax.numpy as jnp

from chessbench.rl.contact_recovery_env import ContactRecoveryPolicy, FastContactRecoveryEnv


_WORKER_ENV: FastContactRecoveryEnv | None = None


def _init_worker(base_seed: int, env_specs: Tuple[Tuple[str, str, str], ...]) -> None:
    global _WORKER_ENV
    w_name = multiprocessing.current_process().name
    try:
        w_idx = int(w_name.split("-")[-1]) - 1
    except Exception:
        w_idx = os.getpid()
    rtype, eetype, pstyle = env_specs[w_idx % len(env_specs)]
    _WORKER_ENV = FastContactRecoveryEnv(
        robot_type=rtype,
        ee_type=eetype,
        piece_style=pstyle,
        seed=base_seed + (os.getpid() % 100000),
    )


def _np_forward(obs: np.ndarray, p: Dict[str, np.ndarray], obs_mean: np.ndarray, obs_std: np.ndarray) -> Tuple[np.ndarray, float]:
    x = np.clip((obs.astype(np.float32) - obs_mean) / np.maximum(obs_std, 1e-5), -8.0, 8.0)
    h1 = np.tanh(x @ p["w1"] + p["b1"])
    h2 = np.tanh(h1 @ p["w2"] + p["b2"])
    mu = np.tanh(h2 @ p["w3"] + p["b3"])
    vh1 = np.tanh(x @ p["vw1"] + p["vb1"])
    vh2 = np.tanh(vh1 @ p["vw2"] + p["vb2"])
    val = float((vh2 @ p["vw3"] + p["vb3"])[0])
    return mu, val


def _collect_worker(args: Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, int, int]) -> Dict[str, np.ndarray]:
    params, obs_mean, obs_std, n_steps, seed = args
    assert _WORKER_ENV is not None
    env = _WORKER_ENV
    rng = np.random.default_rng(seed)
    std = np.exp(np.clip(params["log_std"], -2.8, -1.0)).astype(np.float32)

    obs_buf = np.zeros((n_steps, ContactRecoveryPolicy.OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((n_steps, ContactRecoveryPolicy.ACT_DIM), dtype=np.float32)
    logp_buf = np.zeros(n_steps, dtype=np.float32)
    rew_buf = np.zeros(n_steps, dtype=np.float32)
    val_buf = np.zeros(n_steps, dtype=np.float32)
    done_buf = np.zeros(n_steps, dtype=np.float32)

    obs = env.reset(dr_enabled=True)
    ep_rets: List[float] = []
    cur_ret = 0.0
    for t in range(n_steps):
        mu, val = _np_forward(obs, params, obs_mean, obs_std)
        noise = rng.normal(0.0, 1.0, size=ContactRecoveryPolicy.ACT_DIM).astype(np.float32)
        # Keep sampled action unclipped for 100% exact Gaussian logp (env clips to [-1, 1] internally!)
        act = (mu + std * noise).astype(np.float32)
        logp = float(-0.5 * np.sum(((act - mu) / std) ** 2 + 2.0 * np.log(std) + np.log(2.0 * np.pi)))

        next_obs, rew, done, _info = env.step(act)
        obs_buf[t] = obs
        act_buf[t] = act
        logp_buf[t] = logp
        rew_buf[t] = rew
        val_buf[t] = val
        done_buf[t] = 1.0 if done else 0.0
        cur_ret += rew
        if done:
            ep_rets.append(cur_ret)
            cur_ret = 0.0
            obs = env.reset(dr_enabled=True)
        else:
            obs = next_obs

    _, last_val = _np_forward(obs, params, obs_mean, obs_std)
    return {
        "obs": obs_buf,
        "act": act_buf,
        "logp": logp_buf,
        "rew": rew_buf,
        "val": val_buf,
        "done": done_buf,
        "last_val": np.array([last_val], dtype=np.float32),
        "ep_ret": np.array([float(np.mean(ep_rets)) if ep_rets else cur_ret], dtype=np.float32),
    }


def _eval_deterministic(
    env: FastContactRecoveryEnv,
    params: Dict[str, np.ndarray],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    n_eps: int = 40,
    scenario: str | None = None,
    dr_enabled: bool = True,
) -> Dict[str, float]:
    env.rng = np.random.default_rng(7777 if scenario is None else (8888 if scenario == "fallen" else 9999))
    succ0, succ_any, held, upright, knocks, steps, rews, tilts = [], [], [], [], [], [], [], []
    for _ in range(n_eps):
        obs = env.reset(dr_enabled=dr_enabled, scenario=scenario)
        done = False
        r_sum = 0.0
        info = {}
        while not done:
            mu, _ = _np_forward(obs, params, obs_mean, obs_std)
            obs, rew, done, info = env.step(mu)
            r_sum += rew
        succ0.append(1.0 if info["success"] else 0.0)
        succ_any.append(1.0 if info["success_any"] else 0.0)
        held.append(1.0 if info["held_ever"] else 0.0)
        upright.append(1.0 if info["upright_ever"] else 0.0)
        knocks.append(float(info["knocks"]))
        steps.append(float(info["steps"]))
        tilts.append(float(info["final_tilt_deg"]))
        rews.append(r_sum)
    return {
        "rew": float(np.mean(rews)),
        "succ0": 100.0 * float(np.mean(succ0)),
        "succ_any": 100.0 * float(np.mean(succ_any)),
        "held": 100.0 * float(np.mean(held)),
        "upright": 100.0 * float(np.mean(upright)),
        "knocks": float(np.mean(knocks)),
        "steps": float(np.mean(steps)),
        "tilt": float(np.mean(tilts)),
    }


def _init_params(seed: int = 0, hidden: int = 192) -> Dict[str, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    D, H, A = ContactRecoveryPolicy.OBS_DIM, hidden, ContactRecoveryPolicy.ACT_DIM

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
        # Zero-init residual policy head so iteration 0 starts identically to the geometric contact backbone!
        "w3": jnp.zeros((H, A), dtype=jnp.float32),
        "b3": jnp.zeros(A, dtype=jnp.float32),
        "log_std": jnp.full(A, -2.00, dtype=jnp.float32),
        "vw1": ortho(D, H, np.sqrt(2.0)),
        "vb1": jnp.zeros(H, dtype=jnp.float32),
        "vw2": ortho(H, H, np.sqrt(2.0)),
        "vb2": jnp.zeros(H, dtype=jnp.float32),
        "vw3": ortho(H, 1, 0.5),
        "vb3": jnp.zeros(1, dtype=jnp.float32),
    }


def _compute_gae(rew: np.ndarray, val: np.ndarray, done: np.ndarray, last_val: float, gamma: float = 0.985, lam: float = 0.96) -> Tuple[np.ndarray, np.ndarray]:
    T = len(rew)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in range(T - 1, -1, -1):
        non_term = 1.0 - done[t]
        next_v = last_val if t == T - 1 else val[t + 1]
        delta = rew[t] + gamma * next_v * non_term - val[t]
        last_gae = delta + gamma * lam * non_term * last_gae
        adv[t] = last_gae
    return adv, adv + val


def train(
    out_path: str = "chessbench/assets/weights/multi_contact_recovery.npz",
    env_specs: Tuple[Tuple[str, str, str], ...] = (
        ("agilus", "finray", "staunton"),
        ("agilus", "finray", "cylinder"),
        ("fanuc", "robotiq", "staunton"),
        ("fanuc", "robotiq", "cylinder"),
        ("fanuc", "finray", "staunton"),
        ("agilus", "finray", "staunton"),
    ),
    iters: int = 320,
    workers: int = 6,
    steps_per_worker: int = 512,
    lr: float = 2.5e-4,
    hidden: int = 192,
    seed: int = 0,
) -> None:
    t_start = time.perf_counter()
    unique_specs = list(dict.fromkeys(env_specs))
    eval_envs = {
        f"{rt[:2]}/{ee[:3]}/{ps[:3]}": FastContactRecoveryEnv(
            robot_type=rt, ee_type=ee, piece_style=ps, seed=seed + 5000 + i * 17
        )
        for i, (rt, ee, ps) in enumerate(unique_specs)
    }

    # Frozen observation normalization collected across all target robots/grippers/pieces from the exact `u_ref` backbone
    # so `old_logp` and `new_logp` NEVER suffer off-policy normalization drift!
    obs_samples = []
    for _tag, e_rt in eval_envs.items():
        for ep_i in range(max(12, 50 // len(eval_envs))):
            o = e_rt.reset(dr_enabled=True)
            for _t in range(45):
                obs_samples.append(o)
                probe = np.zeros(ContactRecoveryPolicy.ACT_DIM) if ep_i < 6 else e_rt.rng.normal(0.0, 0.25, size=ContactRecoveryPolicy.ACT_DIM)
                o, _, d, _ = e_rt.step(probe)
                if d:
                    break
    oa = np.stack(obs_samples, axis=0).astype(np.float32)
    obs_mean = oa.mean(axis=0)
    obs_std = np.maximum(oa.std(axis=0), 0.10)

    params = _init_params(seed=seed, hidden=hidden)
    adam_m = jax.tree_util.tree_map(jnp.zeros_like, params)
    adam_v = jax.tree_util.tree_map(jnp.zeros_like, params)
    critic_keys = {"vw1", "vb1", "vw2", "vb2", "vw3", "vb3"}

    def ppo_loss(p, obs_b, act_b, old_logp_b, adv_b, ret_b, om, os_, ent_c, actor_mult):
        x = jnp.clip((obs_b - om) / jnp.maximum(os_, 1e-5), -8.0, 8.0)
        h1 = jnp.tanh(x @ p["w1"] + p["b1"])
        h2 = jnp.tanh(h1 @ p["w2"] + p["b2"])
        mu = jnp.tanh(h2 @ p["w3"] + p["b3"])
        log_std = jnp.clip(p["log_std"], -2.8, -1.0)
        std = jnp.exp(log_std)
        logp = -0.5 * jnp.sum(((act_b - mu) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * np.pi), axis=-1)
        log_ratio = jnp.clip(logp - old_logp_b, -10.0, 10.0)
        ratio = jnp.exp(log_ratio)
        approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
        clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > 0.20).astype(jnp.float32))
        pg1 = ratio * adv_b
        pg2 = jnp.clip(ratio, 0.80, 1.20) * adv_b
        pi_loss = -jnp.mean(jnp.minimum(pg1, pg2))
        ent = jnp.mean(jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1))

        vh1 = jnp.tanh(x @ p["vw1"] + p["vb1"])
        vh2 = jnp.tanh(vh1 @ p["vw2"] + p["vb2"])
        v_pred = jnp.squeeze(vh2 @ p["vw3"] + p["vb3"], axis=-1)
        err = v_pred - ret_b
        abs_e = jnp.abs(err)
        v_loss = jnp.mean(jnp.where(abs_e <= 15.0, 0.5 * err * err, 15.0 * (abs_e - 7.5)))
        total = actor_mult * (pi_loss - ent_c * ent) + 0.5 * v_loss
        return total, (approx_kl, clip_frac, v_loss, jnp.mean(jnp.abs(mu)))

    @jax.jit
    def adam_step(p, m_st, v_st, step_t, obs_b, act_b, old_logp_b, adv_b, ret_b, om, os_, cur_lr, ent_c, actor_mult):
        (loss, aux), grads = jax.value_and_grad(ppo_loss, has_aux=True)(
            p, obs_b, act_b, old_logp_b, adv_b, ret_b, om, os_, ent_c, actor_mult
        )
        # Separate actor & critic gradient clipping so large critic value errors NEVER shrink actor gradients!
        a_gnorm = jnp.sqrt(sum(jnp.sum(grads[k] * grads[k]) for k in grads if k not in critic_keys) + 1e-8)
        c_gnorm = jnp.sqrt(sum(jnp.sum(grads[k] * grads[k]) for k in grads if k in critic_keys) + 1e-8)
        a_scale = jnp.minimum(1.0, 0.5 / a_gnorm)
        c_scale = jnp.minimum(1.0, 1.0 / c_gnorm)
        grads = {k: grads[k] * (c_scale if k in critic_keys else a_scale) for k in grads}
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_new = jax.tree_util.tree_map(lambda m, g: b1 * m + (1.0 - b1) * g, m_st, grads)
        v_new = jax.tree_util.tree_map(lambda v, g: b2 * v + (1.0 - b2) * (g * g), v_st, grads)
        m_hat = jax.tree_util.tree_map(lambda m: m / (1.0 - b1 ** step_t), m_new)
        v_hat = jax.tree_util.tree_map(lambda v: v / (1.0 - b2 ** step_t), v_new)
        # Use 2.5x faster critic LR so value baseline stays razor-sharp!
        p_new = {
            k: p[k] - (cur_lr * (2.5 if k in critic_keys else actor_mult)) * m_hat[k] / (jnp.sqrt(v_hat[k]) + eps)
            for k in p
        }
        return p_new, m_new, v_new, loss, aux

    ctx = multiprocessing.get_context("spawn")
    batch_total = workers * steps_per_worker
    mb_size = 256
    opt_step = 0
    best_score = -1e9
    warmup_iters = 6

    spec_label = "+".join(eval_envs.keys())
    print(
        f"[ContactRL V2 16.7Hz] Starting JAX PPO ({spec_label}): {iters} iters x {batch_total:,} steps = {iters * batch_total:,} total RL steps ({workers} workers, H={hidden}, {warmup_iters} critic warmup)",
        flush=True,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(seed, env_specs),
    ) as ex:
        for it in range(1, iters + 1):
            p_np = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
            w_args = [(p_np, obs_mean, obs_std, steps_per_worker, seed + it * 100 + w_i) for w_i in range(workers)]
            chunks = list(ex.map(_collect_worker, w_args))

            obs_all, act_all, logp_all, adv_all, ret_all, val_all, ep_rets = [], [], [], [], [], [], []
            for ch in chunks:
                adv_c, ret_c = _compute_gae(ch["rew"], ch["val"], ch["done"], float(ch["last_val"][0]))
                obs_all.append(ch["obs"])
                act_all.append(ch["act"])
                logp_all.append(ch["logp"])
                adv_all.append(adv_c)
                ret_all.append(ret_c)
                val_all.append(ch["val"])
                ep_rets.append(float(ch["ep_ret"][0]))

            obs_b = np.concatenate(obs_all, axis=0)
            act_b = np.concatenate(act_all, axis=0)
            logp_b = np.concatenate(logp_all, axis=0)
            adv_b = np.concatenate(adv_all, axis=0)
            ret_b = np.concatenate(ret_all, axis=0)
            val_b = np.concatenate(val_all, axis=0)
            ev_var = float(1.0 - np.var(ret_b - val_b) / (np.var(ret_b) + 1e-8))
            roll_ret = float(np.mean(ep_rets))
            adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

            frac = (it - 1) / max(1, iters)
            cur_lr = float(lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac))))
            ent_c = float(0.002 * (1.0 - 0.80 * frac))
            actor_mult = 0.0 if it <= warmup_iters else 1.0
            om_j = jnp.asarray(obs_mean)
            os_j = jnp.asarray(obs_std)

            rng_shuf = np.random.default_rng(seed + it * 7919)
            kls, cfs, mus = [], [], []
            for _ep in range(4):
                perm = rng_shuf.permutation(batch_total)
                ep_kls = []
                for s0 in range(0, batch_total, mb_size):
                    idx = perm[s0 : s0 + mb_size]
                    opt_step += 1
                    params, adam_m, adam_v, _loss, (kl_v, cf_v, _vl, mu_v) = adam_step(
                        params,
                        adam_m,
                        adam_v,
                        opt_step,
                        jnp.asarray(obs_b[idx]),
                        jnp.asarray(act_b[idx]),
                        jnp.asarray(logp_b[idx]),
                        jnp.asarray(adv_b[idx]),
                        jnp.asarray(ret_b[idx]),
                        om_j,
                        os_j,
                        cur_lr,
                        ent_c,
                        actor_mult,
                    )
                    ep_kls.append(float(kl_v))
                    cfs.append(float(cf_v))
                    mus.append(float(mu_v))
                kls.extend(ep_kls)
                if actor_mult > 0.0 and float(np.mean(ep_kls)) > 0.018:
                    break

            if it == 1 or it % 15 == 0 or it == iters:
                p_eval = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
                comb_list = []
                parts = []
                for tag, e_rt in eval_envs.items():
                    ev_f = _eval_deterministic(e_rt, p_eval, obs_mean, obs_std, n_eps=20, scenario="fallen", dr_enabled=True)
                    ev_u = _eval_deterministic(e_rt, p_eval, obs_mean, obs_std, n_eps=8, scenario="cluttered_upright", dr_enabled=True)
                    c_rt = 0.78 * (ev_f["succ0"] - 14.0 * ev_f["knocks"] + 0.3 * ev_f["rew"]) + 0.22 * (
                        ev_u["succ0"] - 14.0 * ev_u["knocks"] + 0.3 * ev_u["rew"]
                    )
                    comb_list.append(c_rt)
                    parts.append(
                        f"{tag}[F:{ev_f['succ0']:4.0f}% k={ev_f['knocks']:.2f} U:{ev_u['succ0']:4.0f}%]"
                    )
                comb = float(np.mean(comb_list))
                elapsed = time.perf_counter() - t_start
                star = ""
                if comb > best_score:
                    best_score = comb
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
                std_m = float(np.mean(np.exp(np.clip(p_eval["log_std"], -2.8, -1.0))))
                print(
                    f"  it {it:3d}/{iters} ({elapsed:5.1f}s) | roll={roll_ret:+5.1f} ev={ev_var:+.2f} kl={np.mean(kls):.4f} |mu|={np.mean(mus):.2f} std={std_m:.2f} | "
                    + " ".join(parts)
                    + star,
                    flush=True,
                )

    print(f"[ContactRL] Finished in {time.perf_counter() - t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="chessbench/assets/weights/multi_contact_recovery.npz")
    ap.add_argument(
        "--specs",
        nargs="+",
        default=[
            "agilus:finray:staunton",
            "agilus:finray:cylinder",
            "fanuc:robotiq:staunton",
            "fanuc:robotiq:cylinder",
            "fanuc:finray:staunton",
            "agilus:finray:staunton",
        ],
        help="Worker specs as robot:ee:piece_style",
    )
    ap.add_argument("--iters", type=int, default=320)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps-per-worker", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    parsed_specs = tuple(tuple(s.split(":")) for s in args.specs)
    train(
        out_path=args.out,
        env_specs=parsed_specs,  # type: ignore[arg-type]
        iters=args.iters,
        workers=args.workers,
        steps_per_worker=args.steps_per_worker,
        lr=args.lr,
        hidden=args.hidden,
        seed=args.seed,
    )
