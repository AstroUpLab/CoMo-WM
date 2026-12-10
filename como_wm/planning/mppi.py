"""Pure-JAX Parallel Conservation-Aware Latent MPPI Planner (TD-MPC2 style with Policy Prior).

Combines:
  - Learned SE(3)-invariant policy prior rollouts (25% of candidates, TD-MPC2 style)
  - Temporally smooth MPPI action perturbations around warm-started plan (75% of candidates)
  - Exact pure-JAX analytical EE/handle geometry + velocity-envelope braking + canister clearance
  - Test-time zero-shot tunable base attitude penalty `lambda_att` (ICML Fig. 5 Pareto Frontier!)
  - Anti-ejection pre-contact impulse penalty using CoMo-WM's symmetric impulse gate
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp

from como_wm.envs.physics_utils import (
    get_fk_fn,
    rot_error_angle,
    target_grasp_site_in_world,
)
from como_wm.models.como_wm import (
    CoMoWorldModel,
    PhysicsContext,
    StructuredState,
    rollout_world_model,
)
from como_wm.planning.como_gjm import CoMoGJMConfig, como_gjm_action_batched
from como_wm.planning.policy_prior import (
    PolicyPriorNet,
    extract_mass_conditioned_features,
    extract_policy_features,
)


class MPPIConfig(NamedTuple):
    horizon: int = 12  # 12 * 0.04s = 0.48s lookahead
    num_samples: int = 256
    num_policy_samples: int = 48  # TD-MPC2 style policy-prior guided rollouts
    num_iters: int = 2
    temperature: float = 0.40
    noise_sigma: float = 0.32
    policy_noise_sigma: float = 0.16
    smooth_alpha: float = 0.60  # Temporally smooth torque plans
    dt: float = 0.04
    # Soft-capture + physical safety cost weights
    w_pos: float = 22.0
    w_rot: float = 4.5
    w_vel: float = 12.0
    w_speed_env: float = 30.0  # Velocity-envelope braking to prevent microgravity knock-away!
    w_canister: float = 25.0  # Barrier against bumping main target canister
    w_terminal: float = 2.8
    lambda_att: float = 3.0  # Test-time zero-shot tunable base attitude penalty!
    lambda_angvel: float = 1.5
    lambda_imp: float = 1.0  # Gentle pre-contact anti-ejection impulse penalty (>9cm only)
    w_ctrl: float = 0.12
    w_jlim: float = 15.0
    standoff_dist: float = 0.075
    close_pos_thresh: float = 0.050
    close_vel_thresh: float = 0.09
    close_rot_thresh: float = 0.52
    fk_mode: str = "space"  # "space" | "kinova"


class MPPIState(NamedTuple):
    mean_arm_actions: jax.Array  # (H, 7) warm-started arm torque plan


def mppi_init(cfg: MPPIConfig) -> MPPIState:
    return MPPIState(mean_arm_actions=jnp.zeros((cfg.horizon, 7), dtype=jnp.float32))


def _sample_smooth_noise(
    rng: jax.Array, num_samples: int, horizon: int, dim: int, sigma: float, alpha: float
) -> jax.Array:
    """Temporally correlated Gaussian noise via AR(1) scan for physically smooth torque plans."""
    raw = jax.random.normal(rng, (horizon, num_samples, dim)) * sigma
    beta = jnp.sqrt(jnp.maximum(1.0 - alpha * alpha, 1e-4))

    def ar_fn(prev, eps):
        cur = alpha * prev + beta * eps
        return cur, cur

    _, smooth = jax.lax.scan(ar_fn, raw[0], raw)
    return smooth  # (H, N, dim)


def _rollout_policy_prior(
    model: CoMoWorldModel,
    params,
    policy_net: Optional[PolicyPriorNet],
    policy_params,
    s0_p: StructuredState,
    ctx_p: PhysicsContext,
    grip_cmd: jax.Array,
    rng: jax.Array,
    cfg: MPPIConfig,
    mass_conditioned: bool = False,
    use_como_gjm: bool = False,
    gjm_cfg: CoMoGJMConfig = CoMoGJMConfig(),
) -> Tuple[jax.Array, StructuredState, object]:
    """Closed-loop imagined rollouts inside the world model driven by PolicyPriorNet or CoMo-GJM."""
    H, Np = cfg.horizon, cfg.num_policy_samples
    noise = _sample_smooth_noise(rng, Np, H, 7, cfg.policy_noise_sigma, cfg.smooth_alpha)
    noise = noise.at[:, 0, :].set(0.0)  # index 0 = noiseless proposal rollout

    def scan_fn(s_cur: StructuredState, step_noise: jax.Array):
        if use_como_gjm:
            pi_act = como_gjm_action_batched(model, params, s_cur, ctx_p, gjm_cfg)
        else:
            feat = (
                extract_mass_conditioned_features(s_cur, ctx_p.theta_base)
                if mass_conditioned
                else extract_policy_features(s_cur, fk_mode=cfg.fk_mode)
            )
            pi_act = policy_net.apply(policy_params, feat)
        arm_a = jnp.clip(pi_act[..., :7] + step_noise, -1.0, 1.0)
        grip_a = jnp.full((Np, 1), grip_cmd, dtype=jnp.float32)
        full_a = jnp.concatenate([arm_a, grip_a], axis=-1)
        s_next, aux = model.apply(params, s_cur, full_a, ctx_p, method=model.step)
        return s_next, (arm_a, s_next, aux)

    _, (arm_seq, traj, aux) = jax.lax.scan(scan_fn, s0_p, noise)
    return arm_seq, traj, aux


def _trajectory_cost(
    s0: StructuredState,
    traj: StructuredState,
    aux,
    arm_actions: jax.Array,
    R_b_ref: jax.Array,
    cfg: MPPIConfig,
) -> jax.Array:
    """Compute soft-capture + velocity-braking + base-disturbance + anti-ejection cost."""
    p_b_all = jnp.concatenate([s0.p_b[None], traj.p_b], axis=0)  # (H+1, N, 3)
    R_b_all = jnp.concatenate([s0.R_b[None], traj.R_b], axis=0)  # (H+1, N, 3, 3)
    q_all = jnp.concatenate([s0.q[None], traj.q], axis=0)  # (H+1, N, 9)
    p_o_all = jnp.concatenate([s0.p_o[None], traj.p_o], axis=0)  # (H+1, N, 3)
    R_o_all = jnp.concatenate([s0.R_o[None], traj.R_o], axis=0)  # (H+1, N, 3, 3)

    fk_fn = get_fk_fn(cfg.fk_mode)
    p_ee_b_all, R_ee_b_all = fk_fn(q_all)
    p_ee_w_all = p_b_all + jnp.einsum("...ij,...j->...i", R_b_all, p_ee_b_all)
    R_ee_w_all = jnp.einsum("...ij,...jk->...ik", R_b_all, R_ee_b_all)
    p_tg_w_all, R_tg_w_all = target_grasp_site_in_world(p_o_all, R_o_all)

    v_ee_w = (p_ee_w_all[1:] - p_ee_w_all[:-1]) / cfg.dt  # (H, N, 3)
    v_tg_w = (p_tg_w_all[1:] - p_tg_w_all[:-1]) / cfg.dt  # (H, N, 3)

    p_ee = p_ee_w_all[1:]
    R_ee = R_ee_w_all[1:]
    p_tg = p_tg_w_all[1:]
    R_tg = R_tg_w_all[1:]

    # Two-stage soft-approach standoff along target handle -X axis
    pos_vec = p_tg - p_ee
    dist_true = jnp.linalg.norm(pos_vec, axis=-1)
    approach_axis = -R_tg[..., :, 0]
    proj = jnp.sum(pos_vec * approach_axis, axis=-1, keepdims=True) * approach_axis
    lateral_err = jnp.linalg.norm(pos_vec - proj, axis=-1)
    standoff = cfg.standoff_dist * jnp.clip(lateral_err / 0.12, 0.0, 1.0)
    p_des = p_tg + standoff[..., None] * approach_axis

    pos_err = jnp.linalg.norm(p_des - p_ee, axis=-1)
    rot_err = rot_error_angle(R_ee, R_tg)
    rel_vel = jnp.linalg.norm(v_tg_w - v_ee_w, axis=-1)

    # Soft-capture velocity envelope: smoothly decelerate as gripper approaches handle!
    v_env_max = jnp.clip(1.8 * dist_true + 0.02, 0.02, 0.30)
    speed_excess = jnp.maximum(rel_vel - v_env_max, 0.0) ** 2

    # Canister collision clearance (target canister center at +0.03m along target +X, radius ~0.13m)
    canister_w = traj.p_o + jnp.einsum(
        "...ij,j->...i", traj.R_o, jnp.array([0.03, 0.0, 0.0], dtype=traj.p_o.dtype)
    )
    d_canister = jnp.linalg.norm(canister_w - p_ee, axis=-1)
    canister_pen = jnp.maximum(0.155 - d_canister, 0.0) ** 2

    # Test-time tunable base attitude disturbance penalty (ICML Fig. 5!)
    R_ref_bcast = jnp.broadcast_to(R_b_ref, traj.R_b.shape)
    base_att_rad = rot_error_angle(R_ref_bcast, traj.R_b)
    base_angvel = jnp.linalg.norm(traj.w_b_body, axis=-1)

    # Anti-ejection pre-contact impulse penalty: ONLY penalize unintended impacts far (>9cm) from handle center!
    # Does not inhibit final soft handle entry (<9cm).
    pre_contact_mask = (dist_true > 0.09).astype(jnp.float32)
    imp_mag = aux.gamma[..., 0] * jnp.linalg.norm(aux.impulse_b, axis=-1)

    # Joint limit barrier
    q_arm = traj.q[..., :7]
    q_lim = jnp.array([2.6, 2.0, 2.6, 2.2, 2.6, 2.0, 2.6], dtype=jnp.float32)
    jlim_viol = jnp.sum(jnp.maximum(jnp.abs(q_arm) - q_lim, 0.0) ** 2, axis=-1)

    ctrl_cost = jnp.sum(arm_actions * arm_actions, axis=-1)

    step_cost = (
        cfg.w_pos * pos_err
        + cfg.w_rot * rot_err
        + cfg.w_vel * rel_vel * jnp.exp(-2.5 * dist_true)
        + cfg.w_speed_env * speed_excess
        + cfg.w_canister * canister_pen
        + cfg.lambda_att * base_att_rad
        + cfg.lambda_angvel * base_angvel
        + cfg.lambda_imp * pre_contact_mask * imp_mag
        + cfg.w_ctrl * ctrl_cost
        + cfg.w_jlim * jlim_viol
    )

    terminal_cost = cfg.w_terminal * (
        cfg.w_pos * pos_err[-1]
        + cfg.w_rot * rot_err[-1]
        + cfg.w_vel * rel_vel[-1] * jnp.exp(-2.0 * dist_true[-1])
        + cfg.lambda_att * base_att_rad[-1]
    )
    return jnp.sum(step_cost, axis=0) + terminal_cost


def mppi_plan(
    model: CoMoWorldModel,
    params,
    s0: StructuredState,
    ctx: PhysicsContext,
    mppi_state: MPPIState,
    R_b_ref: jax.Array,
    rng: jax.Array,
    cfg: MPPIConfig,
    policy_net: Optional[PolicyPriorNet] = None,
    policy_params=None,
    mass_conditioned_policy: bool = False,
    use_como_gjm_prior: bool = False,
    gjm_cfg: CoMoGJMConfig = CoMoGJMConfig(),
) -> Tuple[jax.Array, MPPIState, dict[str, jax.Array]]:
    """Run parallel pure-JAX Latent MPPI planning (guided by PolicyPriorNet or zero-privileged CoMo-GJM)."""
    H, N = cfg.horizon, cfg.num_samples

    # Exact current EE & handle pose + velocity for disciplined soft-capture gripper closure
    fk_fn = get_fk_fn(cfg.fk_mode)
    p_ee_b0, R_ee_b0 = fk_fn(s0.q)
    p_ee_w0 = s0.p_b + s0.R_b @ p_ee_b0
    R_ee_w0 = s0.R_b @ R_ee_b0
    p_tg_w0, R_tg_w0 = target_grasp_site_in_world(s0.p_o, s0.R_o)
    dist0 = jnp.linalg.norm(p_tg_w0 - p_ee_w0)
    rot0 = rot_error_angle(R_ee_w0, R_tg_w0)

    # Exact analytical EE velocity in world frame via JAX autodiff of FK!
    _, dp_ee_b0 = jax.jvp(fk_fn, (s0.q[:7],), (s0.qd[:7],))
    v_ee_w0 = s0.R_b @ (s0.v_b_body + jnp.cross(s0.w_b_body, p_ee_b0) + dp_ee_b0[0])
    v_tg_w0 = s0.R_o @ (s0.v_o_body + jnp.cross(s0.w_o_body, jnp.array([-0.155, 0.0, 0.0])))
    rel_vel0 = jnp.linalg.norm(v_tg_w0 - v_ee_w0)

    # Close gripper strictly inside the soft-capture envelope (prevents knocking handle away!)
    already_closed = (s0.q[7] < 0.025) & (s0.q[8] < 0.025) & (dist0 < 0.06)
    ready_to_close = (
        (dist0 < cfg.close_pos_thresh)
        & (rel_vel0 < cfg.close_vel_thresh)
        & (rot0 < cfg.close_rot_thresh)
    )
    grip_cmd = jnp.where(ready_to_close | already_closed, -1.0, 0.85)

    # Broadcast initial state & context across candidates
    has_prior = (policy_net is not None) or use_como_gjm_prior
    N_gauss = N - (cfg.num_policy_samples if has_prior else 0)
    s0_g = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None, ...], (N_gauss,) + x.shape), s0)
    ctx_g = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None, ...], (N_gauss,) + x.shape), ctx)
    grip_seq_g = jnp.full((H, N_gauss, 1), grip_cmd, dtype=jnp.float32)

    if has_prior:
        rng, k_pi = jax.random.split(rng)
        Np = cfg.num_policy_samples
        s0_p = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None, ...], (Np,) + x.shape), s0)
        ctx_p = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[None, ...], (Np,) + x.shape), ctx)
        pi_arm_seq, pi_traj, pi_aux = _rollout_policy_prior(
            model,
            params,
            policy_net,
            policy_params,
            s0_p,
            ctx_p,
            grip_cmd,
            k_pi,
            cfg,
            mass_conditioned=mass_conditioned_policy,
            use_como_gjm=use_como_gjm_prior,
            gjm_cfg=gjm_cfg,
        )
        pi_costs = _trajectory_cost(s0_p, pi_traj, pi_aux, pi_arm_seq, R_b_ref, cfg)
    else:
        pi_arm_seq = None
        pi_costs = None

    def iter_fn(carry, _):
        mean_act, cur_rng, cur_sigma = carry
        cur_rng, k_noise = jax.random.split(cur_rng)
        noise = _sample_smooth_noise(k_noise, N_gauss, H, 7, cur_sigma, cfg.smooth_alpha)
        noise = noise.at[:, 0, :].set(0.0)
        cand_arm_g = jnp.clip(mean_act[:, None, :] + noise, -1.0, 1.0)
        cand_full_g = jnp.concatenate([cand_arm_g, grip_seq_g], axis=-1)

        traj_g, aux_g = rollout_world_model(model, params, s0_g, cand_full_g, ctx_g)
        costs_g = _trajectory_cost(s0_g, traj_g, aux_g, cand_arm_g, R_b_ref, cfg)

        if pi_arm_seq is not None:
            all_arm = jnp.concatenate([cand_arm_g, pi_arm_seq], axis=1)
            all_costs = jnp.concatenate([costs_g, pi_costs], axis=0)
        else:
            all_arm = cand_arm_g
            all_costs = costs_g

        min_cost = jnp.min(all_costs)
        weights = jax.nn.softmax(-(all_costs - min_cost) / cfg.temperature)
        new_mean = jnp.einsum("n,hnd->hd", weights, all_arm)
        return (new_mean, cur_rng, cur_sigma * 0.7), min_cost

    (opt_mean, _, _), min_costs = jax.lax.scan(
        iter_fn, (mppi_state.mean_arm_actions, rng, cfg.noise_sigma), None, length=cfg.num_iters
    )

    action = jnp.concatenate([opt_mean[0], jnp.array([grip_cmd], dtype=jnp.float32)])
    next_mean = jnp.concatenate([opt_mean[1:], opt_mean[-1:]], axis=0)
    next_state = MPPIState(mean_arm_actions=next_mean)
    return action, next_state, {"mppi_min_cost": min_costs[-1], "dist0": dist0, "rel_vel0": rel_vel0}
