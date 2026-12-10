"""Train Pure-JAX GPU-Vectorized PPO Baseline on SpaceCapture-MJX (poinsot_tumble).

Measures sample efficiency (capture SR, non-ejection, base attitude disturbance vs. env steps)
for apples-to-apples comparison against CoMo-WM (which uses only ~38.4k offline env steps!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax

from como_wm.baselines.ppo_mjx import (
    ActorCritic,
    Transition,
    gaussian_entropy,
    gaussian_log_prob,
    obs_norm_init,
    obs_norm_update,
    obs_normalize,
)
from como_wm.envs.space_capture import SpaceCaptureConfig, SpaceCaptureMJX


def train_ppo_mjx(
    task_mode: str = "poinsot_tumble",
    num_envs: int = 256,
    rollout_len: int = 32,
    total_updates: int = 125,  # 125 * 256 * 32 = 1,024,000 control steps (~8.2M physics substeps!)
    ppo_epochs: int = 4,
    num_minibatches: int = 8,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.005,
    vf_coef: float = 0.5,
    lr: float = 3e-4,
    seed: int = 0,
):
    print(f"=== Training Pure-JAX PPO on SpaceCapture-MJX ({task_mode}) | devices={jax.devices()} ===")
    env = SpaceCaptureMJX(SpaceCaptureConfig(task_mode=task_mode))
    v_reset = jax.vmap(env.reset)
    v_step = jax.vmap(env.step)

    rng = jax.random.PRNGKey(seed)
    rng, k_env, k_net = jax.random.split(rng, 3)
    env_keys = jax.random.split(k_env, num_envs)
    env_state = jax.jit(v_reset)(env_keys)

    obs_dim = env_state.obs.shape[-1]
    net = ActorCritic(action_dim=env.action_dim, hidden_dim=256)
    params = net.init(k_net, jnp.zeros((1, obs_dim), dtype=jnp.float32))
    norm_state = obs_norm_init(obs_dim)

    total_grad_steps = total_updates * ppo_epochs * num_minibatches
    sched = optax.linear_schedule(lr, 3e-5, total_grad_steps)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(sched, eps=1e-5))
    opt_state = opt.init(params)

    @jax.jit
    def update_step(carry, _):
        params, opt_state, norm_state, env_state, rng = carry

        # 1. Collect rollout_len parallel steps across num_envs on GPU!
        def env_step_fn(step_carry, _):
            st, cur_rng = step_carry
            cur_rng, k_act, k_rst = jax.random.split(cur_rng, 3)
            obs_n = obs_normalize(norm_state, st.obs)
            mean, log_std, val = net.apply(params, obs_n)
            std = jnp.exp(log_std)
            act_raw = mean + std * jax.random.normal(k_act, mean.shape)
            act = jnp.clip(act_raw, -1.0, 1.0)
            log_p = gaussian_log_prob(mean, log_std, act)

            next_st, rew, done, info = v_step(st, act)
            # Vectorized auto-reset where done == True
            rst_keys = jax.random.split(k_rst, num_envs)
            rst_st = v_reset(rst_keys)
            final_st = jax.tree_util.tree_map(
                lambda r, s: jnp.where(done.reshape((-1,) + (1,) * (r.ndim - 1)), r, s),
                rst_st,
                next_st,
            )
            tr = Transition(
                obs=st.obs,
                action=act,
                log_prob=log_p,
                reward=rew,
                done=done.astype(jnp.float32),
                value=val,
                captured=info["captured"].astype(jnp.float32),
                ejected=info["ejected"].astype(jnp.float32),
                max_att_deg=info["max_base_att_deg"],
                pos_err=info["pos_err"],
            )
            return (final_st, cur_rng), tr

        (env_state, rng), traj = jax.lax.scan(env_step_fn, (env_state, rng), None, length=rollout_len)
        norm_state = obs_norm_update(norm_state, traj.obs)

        # 2. Compute GAE advantages
        last_obs_n = obs_normalize(norm_state, env_state.obs)
        _, _, last_val = net.apply(params, last_obs_n)

        def gae_fn(gae_carry, tr: Transition):
            gae, next_val = gae_carry
            not_done = 1.0 - tr.done
            delta = tr.reward + gamma * next_val * not_done - tr.value
            gae = delta + gamma * gae_lambda * not_done * gae
            return (gae, tr.value), gae

        _, adv = jax.lax.scan(gae_fn, (jnp.zeros_like(last_val), last_val), traj, reverse=True)
        returns = adv + traj.value

        # 3. PPO epochs over minibatches
        batch_size = rollout_len * num_envs
        mb_size = batch_size // num_minibatches
        flat_obs = obs_normalize(norm_state, traj.obs).reshape(batch_size, obs_dim)
        flat_act = traj.action.reshape(batch_size, env.action_dim)
        flat_lp = traj.log_prob.reshape(batch_size)
        flat_adv = adv.reshape(batch_size)
        flat_ret = returns.reshape(batch_size)
        flat_adv = (flat_adv - jnp.mean(flat_adv)) / (jnp.std(flat_adv) + 1e-8)

        def epoch_fn(ep_carry, _):
            p, ost, erng = ep_carry
            erng, k_perm = jax.random.split(erng)
            perm = jax.random.permutation(k_perm, batch_size)
            mb_idx = perm.reshape(num_minibatches, mb_size)

            def mb_fn(mb_carry, idx):
                p_, ost_ = mb_carry
                ob, ab, lpb, advb, retb = (
                    flat_obs[idx],
                    flat_act[idx],
                    flat_lp[idx],
                    flat_adv[idx],
                    flat_ret[idx],
                )

                def loss_fn(params_):
                    mean, log_std, val = net.apply(params_, ob)
                    new_lp = gaussian_log_prob(mean, log_std, ab)
                    ratio = jnp.exp(new_lp - lpb)
                    pg1 = ratio * advb
                    pg2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advb
                    pg_loss = -jnp.mean(jnp.minimum(pg1, pg2))
                    vf_loss = 0.5 * jnp.mean((val - retb) ** 2)
                    ent = jnp.mean(gaussian_entropy(log_std))
                    return pg_loss + vf_coef * vf_loss - ent_coef * ent

                loss_val, grads = jax.value_and_grad(loss_fn)(p_)
                updates, ost_ = opt.update(grads, ost_, p_)
                p_ = optax.apply_updates(p_, updates)
                return (p_, ost_), loss_val

            (p, ost), losses = jax.lax.scan(mb_fn, (p, ost), mb_idx)
            return (p, ost, erng), jnp.mean(losses)

        (params, opt_state, rng), ep_losses = jax.lax.scan(
            epoch_fn, (params, opt_state, rng), None, length=ppo_epochs
        )

        # Episode-end statistics (only where done == 1)
        done_sum = jnp.maximum(jnp.sum(traj.done), 1.0)
        ep_sr = jnp.sum(traj.captured * traj.done) / done_sum * 100.0
        ep_ne = (1.0 - jnp.sum(traj.ejected * traj.done) / done_sum) * 100.0
        ep_att = jnp.sum(traj.max_att_deg * traj.done) / done_sum
        metrics = {
            "loss": jnp.mean(ep_losses),
            "mean_rew": jnp.mean(traj.reward),
            "mean_pos_err": jnp.mean(traj.pos_err),
            "done_count": jnp.sum(traj.done),
            "ep_sr_pct": ep_sr,
            "ep_non_eject_pct": ep_ne,
            "ep_max_att_deg": ep_att,
        }
        return (params, opt_state, norm_state, env_state, rng), metrics

    # Run in chunks of 5 updates for clean logging
    chunk = 5
    n_chunks = total_updates // chunk
    carry = (params, opt_state, norm_state, env_state, rng)
    log_rows = []
    t_start = time.perf_counter()

    @jax.jit
    def run_chunk(c):
        return jax.lax.scan(update_step, c, None, length=chunk)

    for ci in range(1, n_chunks + 1):
        carry, chunk_met = run_chunk(carry)
        jax.block_until_ready(chunk_met["loss"])
        env_steps = ci * chunk * num_envs * rollout_len
        elapsed = time.perf_counter() - t_start
        row = {
            "env_steps": int(env_steps),
            "elapsed_s": float(elapsed),
            "mean_rew": float(jnp.mean(chunk_met["mean_rew"])),
            "mean_pos_err": float(jnp.mean(chunk_met["mean_pos_err"])),
            "ep_sr_pct": float(jnp.mean(chunk_met["ep_sr_pct"])),
            "ep_non_eject_pct": float(jnp.mean(chunk_met["ep_non_eject_pct"])),
            "ep_max_att_deg": float(jnp.mean(chunk_met["ep_max_att_deg"])),
        }
        log_rows.append(row)
        if ci % 5 == 0 or ci == 1 or ci == n_chunks:
            print(
                f"  [PPO-MJX {task_mode:14s}] steps={env_steps:9,d} ({elapsed:5.1f}s) | "
                f"rew={row['mean_rew']:6.2f} | pos_err={row['mean_pos_err']:.3f}m | "
                f"SR={row['ep_sr_pct']:5.1f}% | NonEject={row['ep_non_eject_pct']:5.1f}% | "
                f"Att={row['ep_max_att_deg']:5.1f}deg"
            )

    return log_rows


def main():
    root = Path(__file__).resolve().parent.parent
    results = {}
    for mode in ["static_float", "poinsot_tumble"]:
        results[mode] = train_ppo_mjx(task_mode=mode, total_updates=125, seed=0)

    out_path = root / "runs" / "ppo_mjx_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved PPO-MJX baseline curves -> {out_path}")


if __name__ == "__main__":
    main()
