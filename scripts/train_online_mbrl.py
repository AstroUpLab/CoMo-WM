"""Week 3/4 Online Closed-Loop MBRL / DAgger Refinement Loop for CoMo-WM.

Closes the sim-to-world-model covariate shift gap in the critical final 5cm microgravity capture zone:
  1. Executes closed-loop CoMo-WM + Latent MPPI rollouts in true MuJoCo across randomized mass ratios
     and Poinsot tumbling targets.
  2. Aggregates closed-loop transitions into the replay buffer (mixed 50/50 with offline buffer).
  3. Fine-tunes CoMo-WM (protecting Stage-1 calibrated arm_coupling_net) and distills MPPI's
     improved soft-capture actions back into PolicyPriorNet (TD-MPC2 style policy improvement).
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import flax.serialization as fser
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax

from como_wm.envs.space_capture import ASSET_PATH, SpaceCaptureConfig
from como_wm.models.como_wm import (
    CoMoWorldModel,
    StructuredState,
    extract_se3_invariant_features,
    rollout_world_model,
    structured_state_loss,
)
from como_wm.planning.mppi import MPPIConfig, mppi_init, mppi_plan
from como_wm.planning.policy_prior import (
    PolicyPriorNet,
    extract_policy_features,
    load_policy_prior,
)
from scripts.eval_closedloop_mppi import (
    _mj_to_structured,
    evaluate_closedloop,
    load_checkpoint,
)
from scripts.train_openloop_wm import load_npz_split, slice_batch


def collect_online_mppi_episodes(
    model: CoMoWorldModel,
    params,
    policy_net: PolicyPriorNet,
    policy_params,
    mppi_cfg: MPPIConfig,
    n_episodes: int = 24,
    horizon: int = 120,
    K: int = 16,
    seed: int = 500,
) -> Dict[str, np.ndarray]:
    """Roll out CoMo-WM + MPPI in closed-loop MuJoCo to collect on-policy MBRL trajectories."""
    env_cfg = SpaceCaptureConfig(task_mode="poinsot_tumble")
    rng_np = np.random.default_rng(seed)
    rng_jax = jax.random.PRNGKey(seed)

    @jax.jit
    def plan_step(s0, inv_hist, act_hist, mppi_state, R_b_ref, step_rng):
        ctx = model.apply(params, inv_hist[None], act_hist[None], method=model.encode_context)
        ctx = jax.tree_util.tree_map(lambda x: x[0], ctx)
        return mppi_plan(
            model,
            params,
            s0,
            ctx,
            mppi_state,
            R_b_ref,
            step_rng,
            mppi_cfg,
            policy_net=policy_net,
            policy_params=policy_params,
        )

    base_model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    sat_id = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, "sat_base")
    tg_id = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, "target_body")
    lt_adr = int(base_model.sensor_adr[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SENSOR, "left_touch")])
    rt_adr = int(base_model.sensor_adr[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SENSOR, "right_touch")])
    q_nom = np.array([0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0], dtype=np.float64)

    keys = ["p_b", "R_b", "v_b_body", "w_b_body", "q", "qd", "p_o", "R_o", "v_o_body", "w_o_body", "in_contact"]
    all_eps: List[Dict[str, np.ndarray]] = []

    for ep in range(n_episodes):
        mj_m = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        bm_scale = float(rng_np.uniform(0.55, 2.0))
        tm_scale = float(rng_np.uniform(0.5, 2.0))
        mj_m.body_mass[sat_id] *= bm_scale
        mj_m.body_inertia[sat_id] *= bm_scale
        mj_m.body_mass[tg_id] *= tm_scale
        mj_m.body_inertia[tg_id] *= tm_scale

        data = mujoco.MjData(mj_m)
        data.qpos[0:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        data.qpos[7:14] = q_nom + rng_np.uniform(-0.10, 0.10, size=7)
        data.qpos[14:16] = [0.055, 0.055]
        t_pos = rng_np.uniform(env_cfg.target_pos_min, env_cfg.target_pos_max)
        ax = rng_np.normal(size=3)
        ax /= np.linalg.norm(ax) + 1e-8
        ang = rng_np.uniform(-0.4, 0.4)
        t_quat = np.concatenate([[np.cos(0.5 * ang)], ax * np.sin(0.5 * ang)])
        data.qpos[16:23] = np.concatenate([t_pos, t_quat])
        data.qvel[15:18] = rng_np.uniform(-env_cfg.drift_vel_max, env_cfg.drift_vel_max, size=3)
        data.qvel[18:21] = rng_np.uniform(-env_cfg.spin_vel_max, env_cfg.spin_vel_max, size=3)
        mujoco.mj_forward(mj_m, data)

        R_b_ref = jnp.eye(3, dtype=jnp.float32)
        s_cur = _mj_to_structured(data)
        inv0 = np.asarray(extract_se3_invariant_features(s_cur))
        inv_buf = deque([inv0] * K, maxlen=K)
        act_buf = deque([np.zeros(8, dtype=np.float32)] * K, maxlen=K)
        mppi_st = mppi_init(mppi_cfg)

        buf = {k: [] for k in keys}
        acts = []

        def _append_step(st: StructuredState, ic: float):
            for field in keys[:-1]:
                buf[field].append(np.asarray(getattr(st, field), dtype=np.float32))
            buf["in_contact"].append(np.float32(ic))

        _append_step(s_cur, 0.0)
        for _step in range(horizon):
            inv_hist = jnp.asarray(np.stack(inv_buf, axis=0))
            act_hist = jnp.asarray(np.stack(act_buf, axis=0))
            rng_jax, k_plan = jax.random.split(rng_jax)
            act_jax, mppi_st, _ = plan_step(s_cur, inv_hist, act_hist, mppi_st, R_b_ref, k_plan)
            act = np.asarray(act_jax, dtype=np.float32)

            data.ctrl[:7] = act[:7]
            data.ctrl[7:9] = 0.5 * (act[7] + 1.0) * 0.065
            had_c = False
            for _ in range(env_cfg.n_substeps):
                mujoco.mj_step(mj_m, data)
                if data.ncon > 0 or (data.sensordata[lt_adr] + data.sensordata[rt_adr]) > 0.1:
                    had_c = True
            mujoco.mj_fwdPosition(mj_m, data)
            mujoco.mj_fwdVelocity(mj_m, data)

            s_cur = _mj_to_structured(data)
            inv_buf.append(np.asarray(extract_se3_invariant_features(s_cur)))
            act_buf.append(act)
            _append_step(s_cur, float(had_c))
            acts.append(act)

        ep_dict = {k: np.stack(buf[k], axis=0) for k in keys}
        ep_dict["actions"] = np.stack(acts, axis=0)
        ep_dict["base_mass_scale"] = np.float32(bm_scale)
        all_eps.append(ep_dict)

    return {k: np.stack([e[k] for e in all_eps], axis=0) for k in all_eps[0].keys()}


def main():
    root = Path(__file__).resolve().parent.parent
    ckpt_dir = root / "checkpoints"
    K, H_train = 16, 15

    model = CoMoWorldModel(
        use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True
    )
    params = load_checkpoint(model, ckpt_dir / "como-wm_ours_ic-cls.msgpack", K=K)
    policy_net, policy_params = load_policy_prior(ckpt_dir / "policy_prior.msgpack")

    off_s, off_a, off_c, off_m = load_npz_split(root / "data" / "space_capture_train.npz")
    mppi_cfg = MPPIConfig(lambda_att=3.0, num_samples=256, num_iters=2)

    all_s, all_a, all_c = off_s, off_a, off_c
    rng = jax.random.PRNGKey(2027)

    history_log = []
    for rnd in range(1, 3):
        print(f"\n================ Online MBRL Round {rnd}/2 ================")
        t0 = time.perf_counter()
        new_ep = collect_online_mppi_episodes(
            model, params, policy_net, policy_params, mppi_cfg, n_episodes=24, horizon=120, K=K, seed=500 + rnd * 100
        )
        print(
            f"  Collected 24 closed-loop MPPI episodes in {time.perf_counter()-t0:.1f}s "
            f"(contact frames={100*float(np.mean(new_ep['in_contact'])):.1f}%)"
        )

        new_s = StructuredState(**{f: jnp.asarray(new_ep[f]) for f in StructuredState._fields})
        new_a = jnp.asarray(new_ep["actions"])
        new_c = jnp.asarray(new_ep["in_contact"])

        all_s = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a, b], axis=0), all_s, new_s)
        all_a = jnp.concatenate([all_a, new_a], axis=0)
        all_c = jnp.concatenate([all_c, new_c], axis=0)
        inv_all = jax.vmap(extract_se3_invariant_features)(all_s)
        n_ep, T_act, _ = all_a.shape

        # Fine-tune CoMo-WM with protected slow LR on arm_coupling_net
        sched = optax.cosine_decay_schedule(init_value=3e-4, decay_steps=1200, alpha=0.1)

        def label_fn(p):
            def _mark(path, _leaf):
                keys = [getattr(k, "key", str(k)) for k in path]
                return "slow" if "arm_coupling_net" in keys else "fast"
            return jax.tree_util.tree_map_with_path(_mark, p)

        opt = optax.chain(
            optax.clip_by_global_norm(3.0),
            optax.multi_transform(
                {"fast": optax.adamw(sched, weight_decay=1e-4), "slow": optax.adamw(lambda s: 0.1 * sched(s), weight_decay=1e-4)},
                label_fn(params),
            ),
        )
        opt_state = opt.init(params)

        @jax.jit
        def ft_step(p, ost, kr):
            k1, k2 = jax.random.split(kr)
            # 50% stratified sampling favoring newest online episodes
            ep_old = jax.random.randint(k1, (64,), 0, n_ep)
            ep_new = jax.random.randint(k2, (64,), n_ep - 24, n_ep)
            ep_ids = jnp.concatenate([ep_old, ep_new], axis=0)
            t0_ids = jax.random.randint(k2, (128,), K, T_act - H_train - 1)
            ih, ah, s0_b, ac, tgt, ct = slice_batch(all_s, all_a, all_c, inv_all, ep_ids, t0_ids, K, H_train)

            def loss_fn(p_):
                ctx = model.apply(p_, ih, ah, method=model.encode_context)
                pred, aux = rollout_world_model(model, p_, s0_b, ac, ctx)
                total, met = structured_state_loss(pred, tgt, aux, contact_target=ct)
                s_curr = jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b[:-1]], 0), s0_b, tgt)
                ctx_b = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None], (H_train,) + x.shape), ctx)
                l_mom = model.apply(p_, s_curr, tgt, ctx_b, 1.0 - ct, method=model.agent_momentum_consistency_loss)
                return total + 20.0 * l_mom, met

            (_, met), g = jax.value_and_grad(loss_fn, has_aux=True)(p)
            u, ost = opt.update(g, ost, p)
            return optax.apply_updates(p, u), ost, met

        for step in range(1, 1201):
            rng, kr = jax.random.split(rng)
            params, opt_state, met = ft_step(params, opt_state, kr)
        print(f"  WM fine-tuned (1200 steps): loss={float(met['loss']):.4f}, Rb={float(met['loss_Rb']):.4f}")

        # Distill ONLY successful/low-error episodes mixed with original clean demos (never clone failures!)
        new_feats_ep = jax.vmap(extract_policy_features)(
            jax.tree_util.tree_map(lambda x: x[:, :-1], new_s)
        )  # (E_new, T, 46)
        ep_min_dist = np.asarray(jnp.min(new_feats_ep[:, :, -1], axis=-1))
        elite_mask = ep_min_dist < 0.045
        if int(np.sum(elite_mask)) >= 3:
            elite_feats = new_feats_ep[elite_mask].reshape(-1, 46)
            elite_acts = new_a[elite_mask].reshape(-1, 8)
            pi_opt = optax.adamw(1e-4, weight_decay=1e-4)
            pi_ost = pi_opt.init(policy_params)

            @jax.jit
            def pi_step(pp, ost, kr):
                idx = jax.random.randint(kr, (128,), 0, elite_feats.shape[0])
                xb, yb = elite_feats[idx], elite_acts[idx]
                l, g = jax.value_and_grad(lambda p_: jnp.mean((policy_net.apply(p_, xb) - yb) ** 2))(pp)
                u, ost = pi_opt.update(g, ost, pp)
                return optax.apply_updates(pp, u), ost, l

            for _ in range(150):
                rng, kr = jax.random.split(rng)
                policy_params, pi_ost, pi_l = pi_step(policy_params, pi_ost, kr)
            print(f"  PolicyPrior elite-distilled ({int(np.sum(elite_mask))}/24 eps): mse={float(pi_l):.5f}")
        else:
            print(f"  PolicyPrior kept unchanged ({int(np.sum(elite_mask))}/24 elite eps < 3)")

        # Quick round evaluation on poinsot_tumble (ID) & OOD-StrongCoupling
        eval_cfg = MPPIConfig(lambda_att=3.0)
        m_id = evaluate_closedloop(
            model, params, "poinsot_tumble", eval_cfg, n_episodes=15, is_ood_strong=False,
            policy_net=policy_net, policy_params=policy_params,
        )
        m_ood = evaluate_closedloop(
            model, params, "poinsot_tumble", eval_cfg, n_episodes=15, is_ood_strong=True,
            policy_net=policy_net, policy_params=policy_params,
        )
        print(
            f"  [Round {rnd} Eval] ID Poinsot: SR={m_id['sr_pct']:5.1f}% NonEject={m_id['non_eject_pct']:5.1f}% Att={m_id['max_base_att_deg']:5.2f}deg | "
            f"OOD StrongCoupling: SR={m_ood['sr_pct']:5.1f}% NonEject={m_ood['non_eject_pct']:5.1f}% Att={m_ood['max_base_att_deg']:5.2f}deg"
        )
        history_log.append({"round": rnd, "id_poinsot": m_id, "ood_strong": m_ood})

    (ckpt_dir / "como-wm_online_mbrl.msgpack").write_bytes(fser.to_bytes(params))
    (ckpt_dir / "policy_prior_online.msgpack").write_bytes(fser.to_bytes(policy_params))
    out_path = root / "runs" / "online_mbrl_log.json"
    out_path.write_text(json.dumps(history_log, indent=2))
    print(f"\nSaved online MBRL checkpoints & log -> {out_path}")


if __name__ == "__main__":
    main()
