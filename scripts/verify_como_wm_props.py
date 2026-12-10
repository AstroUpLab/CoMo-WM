"""Numerical verification of Proposition 1 for CoMo-WM (with completely random untrained weights!):
  1. Exact SE(3) equivariance over H=30 multi-step rollouts under arbitrary global rigid transform G=(R, t).
  2. Exact total linear & angular momentum conservation across arbitrary contact impulses gamma_t * Lambda_t.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from como_wm.envs.physics_utils import so3_exp
from como_wm.models.como_wm import (
    CoMoWorldModel,
    StructuredState,
    extract_se3_invariant_features,
    rollout_world_model,
)


def apply_se3_transform(s: StructuredState, R_g: jax.Array, t_g: jax.Array) -> StructuredState:
    """Apply global rigid transform G = (R_g, t_g) in SE(3) to StructuredState."""
    return StructuredState(
        p_b=jnp.einsum("ij,...j->...i", R_g, s.p_b) + t_g,
        R_b=jnp.einsum("ij,...jk->...ik", R_g, s.R_b),
        v_b_body=s.v_b_body,  # Body-frame twists are strictly SE(3)-invariant!
        w_b_body=s.w_b_body,
        q=s.q,
        qd=s.qd,
        p_o=jnp.einsum("ij,...j->...i", R_g, s.p_o) + t_g,
        R_o=jnp.einsum("ij,...jk->...ik", R_g, s.R_o),
        v_o_body=s.v_o_body,
        w_o_body=s.w_o_body,
    )


def main():
    jax.config.update("jax_enable_x64", True)  # Verify theorem to float64 machine precision!
    rng = jax.random.PRNGKey(2027)
    k1, k2, k3, k4, k5 = jax.random.split(rng, 5)

    # Random initial state
    B, K, H = 4, 8, 30
    s0 = StructuredState(
        p_b=jax.random.normal(k1, (B, 3)),
        R_b=so3_exp(jax.random.normal(k1, (B, 3))),
        v_b_body=jax.random.normal(k2, (B, 3)) * 0.2,
        w_b_body=jax.random.normal(k2, (B, 3)) * 0.3,
        q=jax.random.normal(k3, (B, 9)) * 0.5,
        qd=jax.random.normal(k3, (B, 9)) * 0.4,
        p_o=jax.random.normal(k4, (B, 3)) + jnp.array([1.4, 0.0, 0.0]),
        R_o=so3_exp(jax.random.normal(k4, (B, 3))),
        v_o_body=jax.random.normal(k5, (B, 3)) * 0.2,
        w_o_body=jax.random.normal(k5, (B, 3)) * 0.4,
    )
    actions = jax.random.uniform(k5, (H, B, 8), minval=-1.0, maxval=1.0)
    inv_hist = jnp.broadcast_to(extract_se3_invariant_features(s0)[:, None, :], (B, K, 42))
    act_hist = jnp.zeros((B, K, 8))

    model = CoMoWorldModel(
        dt=0.04,
        use_momentum_structure=True,
        use_impulse_gate=True,
        use_context=True,
        allow_external_dissipation=False,
    )

    params = model.init(rng, method=lambda m: (
        m.step(s0, actions[0], m.encode_context(inv_hist, act_hist))
    ))
    params = jax.tree_util.tree_map(lambda x: x.astype(jnp.float64), params)

    # Rollout original state
    c0 = model.apply(params, inv_hist, act_hist, method=model.encode_context)
    traj, aux = rollout_world_model(model, params, s0, actions, c0)

    # Apply large random global SE(3) rigid transform G = (R_g, t_g)
    R_g = so3_exp(jnp.array([1.1, -0.7, 0.9]))
    t_g = jnp.array([12.5, -7.3, 4.2])
    s0_g = apply_se3_transform(s0, R_g, t_g)
    inv_hist_g = jnp.broadcast_to(extract_se3_invariant_features(s0_g)[:, None, :], (B, K, 42))
    c0_g = model.apply(params, inv_hist_g, act_hist, method=model.encode_context)
    traj_g, aux_g = rollout_world_model(model, params, s0_g, actions, c0_g)

    # Transform original rollout by G and compare against rollout of transformed state
    traj_expected = apply_se3_transform(traj, R_g, t_g)
    err_pb = float(jnp.max(jnp.abs(traj_g.p_b - traj_expected.p_b)))
    err_Rb = float(jnp.max(jnp.abs(traj_g.R_b - traj_expected.R_b)))
    err_po = float(jnp.max(jnp.abs(traj_g.p_o - traj_expected.p_o)))
    err_Ro = float(jnp.max(jnp.abs(traj_g.R_o - traj_expected.R_o)))
    err_vb = float(jnp.max(jnp.abs(traj_g.v_b_body - traj_expected.v_b_body)))
    err_wo = float(jnp.max(jnp.abs(traj_g.w_o_body - traj_expected.w_o_body)))

    # Check exact total momentum conservation across ALL H=30 steps (with active contact impulses!)
    P_drift = float(jnp.max(jnp.linalg.norm(aux.P_total_world - aux.P_total_world[0:1], axis=-1)))
    L_drift = float(jnp.max(jnp.linalg.norm(aux.L_total_world - aux.L_total_world[0:1], axis=-1)))
    mean_gamma = float(jnp.mean(aux.gamma))
    mean_imp = float(jnp.mean(jnp.linalg.norm(aux.impulse_b, axis=-1)))

    print("=== Proposition 1 Numerical Proof (Float64, Untrained Random Weights, H=30) ===")
    print(f"SE(3) Equivariance max error:")
    print(f"  p_b={err_pb:.2e}, R_b={err_Rb:.2e}, p_o={err_po:.2e}, R_o={err_Ro:.2e}, v_b={err_vb:.2e}, w_o={err_wo:.2e}")
    print(f"Total System Momentum Conservation across active impulses (mean gamma={mean_gamma:.3f}, mean |Lambda|={mean_imp:.3f}):")
    print(f"  Max |dP_total| = {P_drift:.2e}")
    print(f"  Max |dL_total| = {L_drift:.2e}")

    assert max(err_pb, err_Rb, err_po, err_Ro, err_vb, err_wo) < 1e-8, "SE(3) equivariance failed!"
    assert P_drift < 1e-11 and L_drift < 1e-11, "Momentum conservation failed!"
    print("[PASS] Proposition 1 verified to float64 machine precision!")


if __name__ == "__main__":
    main()
