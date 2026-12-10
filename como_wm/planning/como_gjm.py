"""CoMo-GJM: Zero-Privileged Learned Conservation-Consistent Generalized Jacobian & RNS Policy.

Derives a physics-grounded, OOD-mass-ratio-adaptive soft-capture action directly from CoMo-WM's
learned spatial inertia and coupling matrices (H_b(q; theta_b_hat), H_bm(q), M_g(q; theta_b_hat)),
label-free IC-CLS inertial estimates theta_b_hat, and analytical pure-JAX forward kinematics.

Zero privileged MuJoCo mass matrices, zero ground-truth mass/inertia labels, and zero privileged
actuator gear tables are used anywhere.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from como_wm.envs.physics_utils import get_fk_fn, skew, so3_log
from como_wm.models.como_wm import CoMoWorldModel, PhysicsContext, StructuredState


class CoMoGJMConfig(NamedTuple):
    kp_pos: float = 2.0
    kp_rot: float = 2.0
    vel_track_tau: float = 0.10
    rns_weight: float = 2.5  # Exact Reaction Null-Space angular reaction suppression gain
    posture_weight: float = 0.15
    damping_pinv: float = 0.03
    standoff_dist: float = 0.08
    max_v_des: float = 0.45
    max_w_des: float = 0.80
    max_qd: float = 1.2
    gn_damping: float = 0.12
    gn_iters: int = 2
    close_pos_thresh: float = 0.045
    close_vel_thresh: float = 0.06
    close_rot_thresh: float = 0.48
    fk_mode: str = "space"  # "space" | "kinova"
    q_nom: tuple[float, ...] = (0.0, -1.05, 0.0, 2.05, 0.0, -1.00, 0.0)
    disable_coupling: bool = False  # Causal ablation: zero out learned base-arm coupling C_bm = 0
    use_weighted_qp: bool = False  # True => single-shot test-time tunable attitude-reaction QP
    lambda_att: float = 0.0  # Test-time tunable base angular reaction penalty weight (weighted QP mode)
    w_rot_task: float = 0.35  # Orientation task weight in weighted QP mode
    k_att_restore: float = 1.5  # Base attitude restoration gain in weighted QP mode


def _kinematic_jacobians_in_base(q_arm: jax.Array, fk_mode: str = "space"):
    """Exact pure-JAX base-frame EE Jacobians J_b (6x6) and J_m (6x7)."""
    fk_fn = get_fk_fn(fk_mode)
    p_ee_b, R_ee_b = fk_fn(q_arm)
    J_m_lin = jax.jacfwd(lambda qa: fk_fn(qa)[0])(q_arm)  # (3, 7)
    dR_dq = jax.jacfwd(lambda qa: fk_fn(qa)[1])(q_arm)  # (3, 3, 7)
    # For each joint j: [omega_j]_x = (dR/dq_j) R^T
    S = jnp.einsum("ikj,lk->ilj", dR_dq, R_ee_b)  # (3, 3, 7)
    J_m_ang = jnp.stack([S[2, 1, :], S[0, 2, :], S[1, 0, :]], axis=0)  # (3, 7)
    J_m = jnp.concatenate([J_m_lin, J_m_ang], axis=0)  # (6, 7)

    eye3 = jnp.eye(3, dtype=q_arm.dtype)
    zero3 = jnp.zeros((3, 3), dtype=q_arm.dtype)
    J_b = jnp.block([[eye3, -skew(p_ee_b)], [zero3, eye3]])  # (6, 6)
    return p_ee_b, R_ee_b, J_b, J_m


def como_gjm_action_single(
    model: CoMoWorldModel,
    params,
    s: StructuredState,
    ctx: PhysicsContext,
    cfg: CoMoGJMConfig = CoMoGJMConfig(),
) -> jax.Array:
    """Compute 8D normalized action [7 arm torques, 1 gripper cmd] using ONLY CoMo-WM's learned physics."""
    q_arm = s.q[:7]
    qd_arm = s.qd[:7]
    q_nom = jnp.array(cfg.q_nom, dtype=q_arm.dtype)

    p_ee_b, R_ee_b, J_b, J_m = _kinematic_jacobians_in_base(q_arm, fk_mode=cfg.fk_mode)

    # Target handle pose & spatial velocity expressed in base frame F_b (strictly SE(3)-invariant!)
    R_b_T = s.R_b.T
    p_o_b = R_b_T @ (s.p_o - s.p_b)
    R_o_b = R_b_T @ s.R_o
    handle_off = jnp.array([-0.155, 0.0, 0.0], dtype=q_arm.dtype)
    p_tg_b = p_o_b + R_o_b @ handle_off
    R_tg_b = R_o_b

    v_tg_b = R_o_b @ (s.v_o_body + jnp.cross(s.w_o_body, handle_off))
    w_tg_b = R_o_b @ s.w_o_body

    # Current EE velocity in base frame
    nu_b = jnp.concatenate([s.v_b_body, s.w_b_body], axis=0)
    nu_ee_b = J_b @ nu_b + J_m @ qd_arm
    v_ee_b = nu_ee_b[:3]

    pos_err_vec = p_tg_b - p_ee_b
    dist = jnp.linalg.norm(pos_err_vec)
    rel_vel = jnp.linalg.norm(v_tg_b - v_ee_b)

    # Two-stage soft-approach standoff along target handle -X axis
    approach_axis = -R_tg_b[:, 0]
    align_err = jnp.linalg.norm(pos_err_vec - jnp.dot(pos_err_vec, approach_axis) * approach_axis)
    standoff = cfg.standoff_dist * jnp.clip(align_err / 0.12, 0.0, 1.0)
    p_des_b = p_tg_b + standoff * approach_axis

    v_des_b = v_tg_b + cfg.kp_pos * (p_des_b - p_ee_b)
    v_norm = jnp.linalg.norm(v_des_b)
    v_des_b = jnp.where(v_norm > cfg.max_v_des, v_des_b * (cfg.max_v_des / (v_norm + 1e-8)), v_des_b)

    rot_err_b = so3_log(R_tg_b @ R_ee_b.T)
    rot_mag = jnp.linalg.norm(rot_err_b)
    w_des_b = w_tg_b + cfg.kp_rot * rot_err_b
    w_norm = jnp.linalg.norm(w_des_b)
    w_des_b = jnp.where(w_norm > cfg.max_w_des, w_des_b * (cfg.max_w_des / (w_norm + 1e-8)), w_des_b)

    # Disciplined soft-capture gripper command
    already_closed = (s.q[7] < 0.025) & (s.q[8] < 0.025) & (dist < 0.06)
    ready_to_close = (
        (dist < cfg.close_pos_thresh)
        & (rel_vel < cfg.close_vel_thresh)
        & (rot_mag < cfg.close_rot_thresh)
    )
    grip_cmd = jnp.where(ready_to_close | already_closed, -1.0, 0.85)

    # Extract CoMo-WM's learned base-arm coupling C_bm(q; theta_b_hat) = -H_b^{-1} H_bm
    a_zero = jnp.concatenate([jnp.zeros(7, dtype=q_arm.dtype), jnp.array([grip_cmd], dtype=q_arm.dtype)])
    C_bm, _ = model.apply(params, s, a_zero, ctx, method=model.learned_coupling_and_qdd)
    if cfg.disable_coupling:
        C_bm = jnp.zeros_like(C_bm)

    # Learned Generalized Jacobian J_g_hat = J_m + J_b C_bm_hat (scale-invariant!)
    J_g = J_m + J_b @ C_bm  # (6, 7)
    # Compensate any nonzero system momentum drift nu_b_drift = nu_b - C_bm @ qd_arm
    nu_b_drift = nu_b - C_bm @ qd_arm
    x_dot_des = jnp.concatenate([v_des_b, w_des_b], axis=0) - J_b @ nu_b_drift

    C_rot = C_bm[3:6, :]  # (3, 7) learned angular coupling!
    if cfg.use_weighted_qp:
        # Single-shot reaction-aware QP trading off 6-DoF tracking vs 3-DoF base attitude disturbance
        att_vec_b = so3_log(s.R_b)
        w_b_restore = -cfg.k_att_restore * att_vec_b - nu_b_drift[3:6]
        W_task = jnp.diag(
            jnp.array([1.0, 1.0, 1.0, cfg.w_rot_task, cfg.w_rot_task, cfg.w_rot_task], dtype=q_arm.dtype)
        )
        H_qp = (
            J_g.T @ W_task @ J_g
            + cfg.lambda_att * (C_rot.T @ C_rot)
            + (cfg.damping_pinv ** 2) * jnp.eye(7, dtype=q_arm.dtype)
        )
        g_qp = (
            J_g.T @ W_task @ x_dot_des
            + cfg.lambda_att * (C_rot.T @ w_b_restore)
            + 5e-4 * (q_nom - q_arm)
        )
        qd_des = jnp.clip(jnp.linalg.solve(H_qp, g_qp), -cfg.max_qd, cfg.max_qd)
    else:
        # Damped pseudoinverse + Exact Learned Reaction Null-Space (RNS) recoil suppression
        JJT = J_g @ J_g.T + (cfg.damping_pinv ** 2) * jnp.eye(6, dtype=q_arm.dtype)
        J_g_pinv = J_g.T @ jnp.linalg.solve(JJT, jnp.eye(6, dtype=q_arm.dtype))  # (7, 6)
        qd_task = J_g_pinv @ x_dot_des
        N_null = jnp.eye(7, dtype=q_arm.dtype) - J_g_pinv @ J_g

        A_rns = C_rot @ N_null  # (3, 7)
        b_rns = -C_rot @ qd_task  # (3,)
        H_null = cfg.rns_weight * (A_rns.T @ A_rns) + cfg.posture_weight * jnp.eye(7, dtype=q_arm.dtype)
        g_null = cfg.rns_weight * (A_rns.T @ b_rns) + cfg.posture_weight * (q_nom - q_arm)
        qd_null = jnp.linalg.solve(H_null, g_null)
        qd_des = jnp.clip(qd_task + N_null @ qd_null, -cfg.max_qd, cfg.max_qd)

    # Once gripped (already_closed), gently damp arm motion instead of fighting contact stiffness
    qd_des = jnp.where(already_closed, 0.25 * qd_arm, qd_des)
    qdd_des = (qd_des - qd_arm) / cfg.vel_track_tau

    # Zero-privileged torque inversion: solve CoMo-WM's own learned qdd(s, a) == qdd_des via 2 Gauss-Newton steps!
    def qdd_of_arm_act(arm_a: jax.Array) -> jax.Array:
        full_a = jnp.concatenate([arm_a, jnp.array([grip_cmd], dtype=q_arm.dtype)])
        _, qdd_pred = model.apply(params, s, full_a, ctx, method=model.learned_coupling_and_qdd)
        return qdd_pred

    a_arm = jnp.zeros(7, dtype=q_arm.dtype)
    eye7 = jnp.eye(7, dtype=q_arm.dtype)
    for _ in range(cfg.gn_iters):
        qdd_cur = qdd_of_arm_act(a_arm)
        J_a = jax.jacfwd(qdd_of_arm_act)(a_arm)  # (7, 7)
        err = qdd_des - qdd_cur
        da = jnp.linalg.solve(J_a.T @ J_a + cfg.gn_damping * eye7, J_a.T @ err)
        a_arm = jnp.clip(a_arm + da, -1.0, 1.0)

    # Compliant post-capture damping: once gripper initiates/completes soft closure on the handle,
    # switch from free-flight inverse dynamics to gentle joint viscous damping (avoids fighting contact stiffness!)
    a_hold = jnp.clip(-0.08 * qd_arm, -0.10, 0.10)
    a_arm = jnp.where(grip_cmd < 0.0, a_hold, a_arm)

    return jnp.concatenate([a_arm, jnp.array([grip_cmd], dtype=q_arm.dtype)])


def como_gjm_action_batched(
    model: CoMoWorldModel,
    params,
    s_batch: StructuredState,
    ctx_batch: PhysicsContext,
    cfg: CoMoGJMConfig = CoMoGJMConfig(),
) -> jax.Array:
    """Batched pure-JAX CoMo-GJM proposal for parallel MPPI rollouts."""
    return jax.vmap(lambda s_, c_: como_gjm_action_single(model, params, s_, c_, cfg))(
        s_batch, ctx_batch
    )
