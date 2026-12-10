"""Week 2 Core Experiment: Head-to-head open-loop multi-step World Model benchmark on SpaceCapture.

Trains & evaluates 4 models on RTX 4090 (pure JAX) across BOTH In-Distribution and OOD-Physics splits:
  1. CoMo-WM (Ours)             : SE(3)-equivariant coadjoint momentum + symmetric impulse gate + context c_t
  2. CoMo-WM w/o Impulse Gate   : Smooth conservation-only ablation (tests need for hybrid impulse jump!)
  3. CoMo-WM w/o Context (c_t)  : Fixed inertia ablation (tests need for online mass-ratio adaptation!)
  4. BlackBox-MLP (SE(3)-inv)   : Unstructured residual MLP baseline (tests need for conservation structure!)

Reports H=10 and H=25 open-loop rollout errors:
  - Base Attitude Error (deg)
  - Target Position Error (cm) & Target Orientation Error (deg)
  - Contact-Event Slice Target Velocity Error (m/s)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import flax.serialization as fser
import jax
import jax.numpy as jnp
import numpy as np
import optax

from como_wm.envs.physics_utils import rot_error_angle
from como_wm.models.como_wm import (
    CoMoWorldModel,
    StructuredState,
    extract_se3_invariant_features,
    rollout_world_model,
    structured_state_loss,
)


def load_npz_split(path: Path) -> Tuple[StructuredState, jax.Array, jax.Array, jax.Array]:
    d = np.load(path)
    states = StructuredState(
        p_b=jnp.asarray(d["p_b"]),
        R_b=jnp.asarray(d["R_b"]),
        v_b_body=jnp.asarray(d["v_b_body"]),
        w_b_body=jnp.asarray(d["w_b_body"]),
        q=jnp.asarray(d["q"]),
        qd=jnp.asarray(d["qd"]),
        p_o=jnp.asarray(d["p_o"]),
        R_o=jnp.asarray(d["R_o"]),
        v_o_body=jnp.asarray(d["v_o_body"]),
        w_o_body=jnp.asarray(d["w_o_body"]),
    )
    actions = jnp.asarray(d["actions"])
    in_contact = jnp.asarray(d["in_contact"])
    base_mass_scale = jnp.asarray(d["base_mass_scale"])
    return states, actions, in_contact, base_mass_scale


def slice_batch(
    states: StructuredState,
    actions: jax.Array,
    in_contact: jax.Array,
    inv_all: jax.Array,
    ep_ids: jax.Array,
    t0_ids: jax.Array,
    K: int,
    H: int,
):
    """Gather (B, K, ...) context windows, initial s0 (B, ...), action chunks (H, B, 8), target traj (H, B, ...)."""
    hist_offsets = jnp.arange(-K, 0)[None, :]  # (1, K)
    hist_t = t0_ids[:, None] + hist_offsets  # (B, K)
    inv_hist = inv_all[ep_ids[:, None], hist_t]  # (B, K, 42)
    act_hist = actions[ep_ids[:, None], hist_t]  # (B, K, 8)

    s0 = jax.tree_util.tree_map(lambda x: x[ep_ids, t0_ids], states)

    roll_offsets = jnp.arange(H)[None, :]  # (1, H)
    act_t = t0_ids[:, None] + roll_offsets  # (B, H)
    act_chunk = jnp.swapaxes(actions[ep_ids[:, None], act_t], 0, 1)  # (H, B, 8)

    tgt_t = act_t + 1  # (B, H)
    tgt_traj = jax.tree_util.tree_map(
        lambda x: jnp.swapaxes(x[ep_ids[:, None], tgt_t], 0, 1), states
    )
    tgt_contact = jnp.swapaxes(in_contact[ep_ids[:, None], tgt_t], 0, 1)  # (H, B)
    return inv_hist, act_hist, s0, act_chunk, tgt_traj, tgt_contact


def evaluate_model(
    model: CoMoWorldModel,
    params,
    states: StructuredState,
    actions: jax.Array,
    in_contact: jax.Array,
    base_mass_scale: jax.Array,
    K: int = 16,
    H: int = 25,
) -> Dict[str, float]:
    """Evaluate open-loop multi-step prediction accuracy across fixed sliding windows."""
    inv_all = jax.vmap(extract_se3_invariant_features)(states)
    n_ep, T_act, _ = actions.shape

    starts = jnp.array([K, 30, 55, T_act - H - 1], dtype=jnp.int32)
    ep_grid, t_grid = jnp.meshgrid(jnp.arange(n_ep), starts, indexing="ij")
    ep_ids = ep_grid.reshape(-1)
    t0_ids = t_grid.reshape(-1)

    inv_hist, act_hist, s0, act_chunk, tgt_traj, _ = slice_batch(
        states, actions, in_contact, inv_all, ep_ids, t0_ids, K, H
    )

    @jax.jit
    def eval_fn(p):
        ctx = model.apply(p, inv_hist, act_hist, method=model.encode_context)
        pred, aux = rollout_world_model(model, p, s0, act_chunk, ctx)
        return pred, aux, ctx

    pred, aux, ctx = eval_fn(params)

    out = {}
    for h_idx, h_label in [(9, "H10"), (H - 1, f"H{H}")]:
        base_att_deg = rot_error_angle(pred.R_b[h_idx], tgt_traj.R_b[h_idx]) * (180.0 / jnp.pi)
        tg_pos_cm = jnp.linalg.norm(pred.p_o[h_idx] - tgt_traj.p_o[h_idx], axis=-1) * 100.0
        tg_rot_deg = rot_error_angle(pred.R_o[h_idx], tgt_traj.R_o[h_idx]) * (180.0 / jnp.pi)
        base_pos_cm = jnp.linalg.norm(pred.p_b[h_idx] - tgt_traj.p_b[h_idx], axis=-1) * 100.0

        out[f"{h_label}_base_att_deg"] = float(jnp.mean(base_att_deg))
        out[f"{h_label}_base_pos_cm"] = float(jnp.mean(base_pos_cm))
        out[f"{h_label}_tg_pos_cm"] = float(jnp.mean(tg_pos_cm))
        out[f"{h_label}_tg_rot_deg"] = float(jnp.mean(tg_rot_deg))

    # Unsupervised mass-ratio identification correlation on free-flight context windows
    hist_t = t0_ids[:, None] + jnp.arange(-K, 0)[None, :]
    hist_is_free = np.asarray(jnp.all(in_contact[ep_ids[:, None], hist_t] < 0.5, axis=-1))
    true_m = np.asarray(base_mass_scale[ep_ids])
    pred_m = np.asarray(ctx.theta_base[:, 0])
    if np.sum(hist_is_free) > 5 and np.std(pred_m[hist_is_free]) > 1e-6:
        out["mass_id_corr"] = float(np.corrcoef(true_m[hist_is_free], pred_m[hist_is_free])[0, 1])
    elif np.std(pred_m) > 1e-6:
        out["mass_id_corr"] = float(np.corrcoef(true_m, pred_m)[0, 1])
    else:
        out["mass_id_corr"] = 0.0

    # Contact-rich window subset (windows where contact occurs within rollout)
    roll_t = t0_ids[:, None] + jnp.arange(H)[None, :] + 1
    win_has_contact = jnp.any(in_contact[ep_ids[:, None], roll_t] > 0.5, axis=-1)
    tg_pos_all_cm = jnp.linalg.norm(pred.p_o[-1] - tgt_traj.p_o[-1], axis=-1) * 100.0
    tg_vel_err = jnp.linalg.norm(pred.v_o_body[-1] - tgt_traj.v_o_body[-1], axis=-1)
    if bool(jnp.any(win_has_contact)):
        out["contact_H25_tg_pos_cm"] = float(jnp.mean(tg_pos_all_cm[win_has_contact]))
        out["contact_H25_tg_vel_ms"] = float(jnp.mean(tg_vel_err[win_has_contact]))
    else:
        out["contact_H25_tg_pos_cm"] = 0.0
        out["contact_H25_tg_vel_ms"] = 0.0

    # Conservation audit (for conservation-structured models, aux.P_total_world is populated)
    if model.use_momentum_structure:
        P_drift = jnp.max(jnp.linalg.norm(aux.P_total_world - aux.P_total_world[0:1], axis=-1))
        L_drift = jnp.max(jnp.linalg.norm(aux.L_total_world - aux.L_total_world[0:1], axis=-1))
        out["model_P_drift"] = float(P_drift)
        out["model_L_drift"] = float(L_drift)
    else:
        out["model_P_drift"] = float("nan")
        out["model_L_drift"] = float("nan")
    return out


def train_variant(
    name: str,
    model: CoMoWorldModel,
    train_tuple,
    val_id_tuple,
    val_ood_tuple,
    n_steps: int = 4000,
    batch_size: int = 128,
    K: int = 16,
    H_train: int = 15,
    lr: float = 1e-3,
    seed: int = 0,
    soft_physics_weight: float = 0.0,
):
    train_states, train_actions, train_contact, _ = train_tuple
    inv_train = jax.vmap(extract_se3_invariant_features)(train_states)
    n_ep, T_act, _ = train_actions.shape

    rng = jax.random.PRNGKey(seed)
    rng, k_init = jax.random.split(rng)

    # Init params using dummy batch
    ep0 = jnp.zeros((2,), dtype=jnp.int32)
    t0 = jnp.full((2,), K, dtype=jnp.int32)
    ih, ah, s0, ac, _, _ = slice_batch(
        train_states, train_actions, train_contact, inv_train, ep0, t0, K, H_train
    )
    params = model.init(
        k_init, method=lambda m: m.step(s0, ac[0], m.encode_context(ih, ah))
    )

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-4, peak_value=lr, warmup_steps=300, decay_steps=max(n_steps, 400), end_value=3e-5
    )

    # Protect Stage-1 calibrated arm_coupling_net with a 0.15x LR multiplier during Stage-2 rollout tuning
    def label_fn(p):
        def _mark(path, _leaf):
            keys = [getattr(k, "key", str(k)) for k in path]
            if model.use_momentum_structure and model.use_ic_cls and "arm_coupling_net" in keys:
                return "slow"
            return "fast"
        return jax.tree_util.tree_map_with_path(_mark, p)

    optimizer = optax.chain(
        optax.clip_by_global_norm(3.0),
        optax.multi_transform(
            {
                "fast": optax.adamw(schedule, weight_decay=1e-4),
                "slow": optax.adamw(lambda step: 0.15 * schedule(step), weight_decay=1e-4),
            },
            label_fn(params),
        ),
    )
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, step_rng):
        k_ep, k_t = jax.random.split(step_rng)
        ep_ids = jax.random.randint(k_ep, (batch_size,), 0, n_ep)
        t0_ids = jax.random.randint(k_t, (batch_size,), K, T_act - H_train - 1)
        inv_hist, act_hist, s0_b, act_chunk, tgt_traj, tgt_contact = slice_batch(
            train_states, train_actions, train_contact, inv_train, ep_ids, t0_ids, K, H_train
        )

        def loss_fn(p):
            ctx = model.apply(p, inv_hist, act_hist, method=model.encode_context)
            pred, aux = rollout_world_model(model, p, s0_b, act_chunk, ctx)
            ct = tgt_contact if model.use_impulse_gate else None
            total, metrics = structured_state_loss(pred, tgt_traj, aux, contact_target=ct)
            if model.use_momentum_structure:
                # Cross-horizon unsupervised velocity-space momentum consistency loss on future free-flight pairs
                s_curr_all = jax.tree_util.tree_map(
                    lambda a, b: jnp.concatenate([a[None, ...], b[:-1]], axis=0), s0_b, tgt_traj
                )
                ctx_bcast = jax.tree_util.tree_map(
                    lambda x: jnp.broadcast_to(x[None, ...], (H_train,) + x.shape), ctx
                )
                free_mask = 1.0 - tgt_contact
                loss_mom = model.apply(
                    p,
                    s_curr_all,
                    tgt_traj,
                    ctx_bcast,
                    free_mask,
                    method=model.agent_momentum_consistency_loss,
                )
                total = total + 25.0 * loss_mom
                metrics["loss_mom"] = loss_mom
            elif (not model.use_momentum_structure) and soft_physics_weight > 0.0:
                # Soft-Physics-Loss (PINN-style) baseline: penalize predicted free-flight world-frame
                # linear & Poinsot angular momentum violations without hard coadjoint structure
                R_o_all = jnp.concatenate([s0_b.R_o[None], pred.R_o], axis=0)
                v_o_all = jnp.concatenate([s0_b.v_o_body[None], pred.v_o_body], axis=0)
                w_o_all = jnp.concatenate([s0_b.w_o_body[None], pred.w_o_body], axis=0)
                v_o_w = jnp.einsum("...ij,...j->...i", R_o_all, v_o_all)
                I_o_nom = jnp.array([0.06, 0.11, 0.16], dtype=jnp.float32)
                L_o_w = jnp.einsum("...ij,...j->...i", R_o_all, I_o_nom * w_o_all)
                free_mask = (1.0 - tgt_contact)[..., None]
                loss_soft_p = jnp.mean(free_mask * jnp.square(v_o_w[1:] - v_o_w[:-1]))
                loss_soft_L = jnp.mean(free_mask * jnp.square(L_o_w[1:] - L_o_w[:-1]))
                total = total + soft_physics_weight * (loss_soft_p + 10.0 * loss_soft_L)
            return total, metrics

        (loss_val, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, metrics

    t_start = time.perf_counter()

    # Stage 1 (for IC-CLS models): fast 25s unsupervised free-flight momentum pretraining
    # on the exact same training split (zero privileged labels!)
    if model.use_momentum_structure and model.use_ic_cls:
        n_pre = 5000
        pre_sched = optax.warmup_cosine_decay_schedule(1e-4, 2e-3, 200, n_pre, 5e-5)
        pre_opt = optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(pre_sched, weight_decay=1e-4))
        pre_opt_state = pre_opt.init(params)

        @jax.jit
        def pretrain_step(p, opt_st, step_rng):
            k_ep, k_t = jax.random.split(step_rng)
            ep_ids = jax.random.randint(k_ep, (batch_size,), 0, n_ep)
            t0_ids = jax.random.randint(k_t, (batch_size,), K, T_act - H_train - 1)
            inv_hist, act_hist, s0_b, _, tgt_traj, tgt_contact = slice_batch(
                train_states, train_actions, train_contact, inv_train, ep_ids, t0_ids, K, H_train
            )

            def mom_loss_fn(p_):
                ctx = model.apply(p_, inv_hist, act_hist, method=model.encode_context)
                s_curr_all = jax.tree_util.tree_map(
                    lambda a, b: jnp.concatenate([a[None, ...], b[:-1]], axis=0), s0_b, tgt_traj
                )
                ctx_bcast = jax.tree_util.tree_map(
                    lambda x: jnp.broadcast_to(x[None, ...], (H_train,) + x.shape), ctx
                )
                return model.apply(
                    p_,
                    s_curr_all,
                    tgt_traj,
                    ctx_bcast,
                    1.0 - tgt_contact,
                    method=model.agent_momentum_consistency_loss,
                )

            l_val, grads = jax.value_and_grad(mom_loss_fn)(p)
            upd, opt_st = pre_opt.update(grads, opt_st, p)
            return optax.apply_updates(p, upd), opt_st, l_val

        for pre_step in range(1, n_pre + 1):
            rng, k_pre = jax.random.split(rng)
            params, pre_opt_state, l_mom = pretrain_step(params, pre_opt_state, k_pre)
        print(f"  [{name:22s}] Stage-1 unsup momentum pretrain ({n_pre} steps) -> mom_loss={float(l_mom):.5e}")

    last_loss = 0.0
    for step in range(1, n_steps + 1):
        rng, k_step = jax.random.split(rng)
        params, opt_state, metrics = train_step(params, opt_state, k_step)
        if step % 1000 == 0 or step == n_steps:
            last_loss = float(metrics["loss"])
            print(
                f"  [{name:22s}] step={step:4d}/{n_steps} | loss={last_loss:.4f} "
                f"| po={float(metrics['loss_po']):.4f} | Rb={float(metrics['loss_Rb']):.4f} "
                f"| gamma={float(metrics['mean_gamma']):.3f}"
            )
    train_sec = time.perf_counter() - t_start

    id_metrics = evaluate_model(model, params, *val_id_tuple, K=K, H=25)
    ood_metrics = evaluate_model(model, params, *val_ood_tuple, K=K, H=25)
    print(f"  -> Done in {train_sec:.1f}s")
    print(
        f"     [ID  H=25] BaseAtt={id_metrics['H25_base_att_deg']:5.2f} deg | "
        f"TgPos={id_metrics['H25_tg_pos_cm']:5.2f} cm | TgRot={id_metrics['H25_tg_rot_deg']:5.2f} deg | "
        f"ContactTgPos={id_metrics['contact_H25_tg_pos_cm']:5.2f} cm | MassR={id_metrics['mass_id_corr']:.3f}"
    )
    print(
        f"     [OOD H=25] BaseAtt={ood_metrics['H25_base_att_deg']:5.2f} deg | "
        f"TgPos={ood_metrics['H25_tg_pos_cm']:5.2f} cm | TgRot={ood_metrics['H25_tg_rot_deg']:5.2f} deg | "
        f"ContactTgPos={ood_metrics['contact_H25_tg_pos_cm']:5.2f} cm | MassR={ood_metrics['mass_id_corr']:.3f}"
    )

    ckpt_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    slug = (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("+", "_")
    )
    ckpt_path = ckpt_dir / f"{slug}.msgpack"
    ckpt_path.write_bytes(fser.to_bytes(params))
    print(f"     Saved checkpoint -> {ckpt_path.name}")
    return {"train_sec": train_sec, "id": id_metrics, "ood": ood_metrics, "ckpt": str(ckpt_path)}


def main():
    print(f"Running Open-Loop World Model Benchmark on {jax.devices()}")
    data_dir = Path(__file__).resolve().parent.parent / "data"
    train_tuple = load_npz_split(data_dir / "space_capture_train.npz")
    val_id_tuple = load_npz_split(data_dir / "space_capture_val_id.npz")
    val_ood_tuple = load_npz_split(data_dir / "space_capture_val_ood.npz")

    variants = [
        (
            "CoMo-WM (Ours+IC-CLS)",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=True),
        ),
        (
            "CoMo-WM w/o IC-CLS",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=True, use_ic_cls=False),
        ),
        (
            "CoMo-WM w/o Impulse",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=False, use_context=True, use_ic_cls=True),
        ),
        (
            "CoMo-WM w/o Context",
            CoMoWorldModel(use_momentum_structure=True, use_impulse_gate=True, use_context=False, use_ic_cls=False),
        ),
        (
            "BlackBox-MLP (SE3)",
            CoMoWorldModel(use_momentum_structure=False, use_impulse_gate=False, use_context=True, use_ic_cls=False),
        ),
    ]

    results = {}
    for name, model in variants:
        print(f"\n=== Training {name} ===")
        results[name] = train_variant(name, model, train_tuple, val_id_tuple, val_ood_tuple)

    out_path = Path(__file__).resolve().parent.parent / "runs" / "openloop_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full open-loop benchmark results to {out_path}")


if __name__ == "__main__":
    main()
