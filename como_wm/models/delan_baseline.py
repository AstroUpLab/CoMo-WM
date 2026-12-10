"""Deep Lagrangian Network (DeLaN / LNN) Baseline on SE(3) for Free-Floating Coupled Manipulation.

Implements a smooth physics-informed Lagrangian dynamics baseline following Lutter et al. (ICLR 2019)
and Cranmer et al. (2020):
  - Same K=16 temporal-difference context encoder & SE(3)-invariant feature interface as CoMo-WM.
  - Smooth Cholesky-parameterized SPD generalized mass matrix M_phi(xi, c_t) = L L^T + eps I in S++^{21}
    over generalized velocities xdot = [nu_b^b (6), qd (9), nu_o^o (6)].
  - Exact Euler-Lagrange Coriolis / centrifugal terms via automatic differentiation of
    kinetic energy T = 0.5 * xdot^T M_phi(xi, c_t) xdot with respect to local configuration xi = [q, p_o^b].
  - Smooth midpoint/RK2 integration on SE(3) without hard coadjoint momentum conservation
    or discrete action-reaction contact impulses.
"""

from __future__ import annotations

import math
from typing import Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from como_wm.envs.physics_utils import so3_exp
from como_wm.models.como_wm import (
    MLP,
    PhysicsContext,
    StructuredState,
    TemporalDiffPhysicsEncoder,
    TransitionAux,
    build_spd_matrix,
    extract_se3_invariant_features,
)


class DeLaNWorldModel(nn.Module):
    """Smooth Deep Lagrangian Network (DeLaN/LNN) baseline with SE(3)-invariant features."""

    dt: float = 0.04
    n_joints: int = 9
    context_dim: int = 16
    hidden_dim: int = 256
    use_momentum_structure: bool = False  # Interface compatibility with train_variant
    use_ic_cls: bool = False
    use_impulse_gate: bool = False
    use_context: bool = True

    def setup(self):
        self.vdim = 6 + self.n_joints + 6  # 21: [v_b, w_b, qd, v_o, w_o]
        self.n_chol = (self.vdim * (self.vdim + 1)) // 2  # 231
        self.ctx_encoder = TemporalDiffPhysicsEncoder(
            context_dim=self.context_dim, hidden_dim=128
        )
        # Smooth configuration-dependent Cholesky factor L(xi, c_t) for SPD mass matrix M(xi)
        self.mass_chol_net = MLP((self.hidden_dim, self.hidden_dim), self.n_chol)
        # Smooth potential energy V(xi, c_t)
        self.pot_net = MLP((128, 128), 1)
        # Generalized non-conservative / actuation + contact force field tau(s_inv, a, c_t)
        self.gen_force_net = MLP((self.hidden_dim, self.hidden_dim), self.vdim)

    def encode_context(self, inv_hist: jax.Array, act_hist: jax.Array) -> PhysicsContext:
        batch_shape = inv_hist.shape[:-2]
        c_neural = self.ctx_encoder(inv_hist, act_hist)
        theta_base = jnp.ones(batch_shape + (4,), dtype=inv_hist.dtype)
        return PhysicsContext(theta_base=theta_base, c_neural=c_neural)

    def _mass_matrix_single(self, xi: jax.Array, c_neural: jax.Array) -> jax.Array:
        """Compute well-conditioned SPD M(xi, c_t) of shape (21, 21) initialized near I_21."""
        q_arm = xi[:7]
        q_fin = xi[7:9]
        p_o_b = xi[9:12]
        feat = jnp.concatenate([jnp.sin(q_arm), jnp.cos(q_arm), q_fin, p_o_b, c_neural], axis=-1)
        raw_chol = self.mass_chol_net(feat)
        tril_idx = jnp.tril_indices(self.vdim)
        L = jnp.zeros((self.vdim, self.vdim), dtype=raw_chol.dtype)
        L = L.at[tril_idx[0], tril_idx[1]].set(0.1 * raw_chol)
        diag_idx = jnp.arange(self.vdim)
        diag_vals = jax.nn.softplus(raw_chol[diag_idx * (diag_idx + 1) // 2 + diag_idx] + 0.5) + 0.25
        L = L.at[diag_idx, diag_idx].set(diag_vals)
        return L @ L.T + 1e-2 * jnp.eye(self.vdim, dtype=raw_chol.dtype)

    def _potential_single(self, xi: jax.Array, c_neural: jax.Array) -> jax.Array:
        q_arm = xi[:7]
        q_fin = xi[7:9]
        p_o_b = xi[9:12]
        feat = jnp.concatenate([jnp.sin(q_arm), jnp.cos(q_arm), q_fin, p_o_b, c_neural], axis=-1)
        return self.pot_net(feat)[0]

    def _lagrangian_accel_single(
        self, s: StructuredState, a: jax.Array, c_neural: jax.Array
    ) -> jax.Array:
        """Compute smooth Euler-Lagrange generalized acceleration xddot in R^{21} for one sample."""
        R_b_T = jnp.swapaxes(s.R_b, -1, -2)
        p_o_b = R_b_T @ (s.p_o - s.p_b)
        R_b_to_o = R_b_T @ s.R_o
        v_o_b = R_b_to_o @ s.v_o_body
        # Time derivative of local configuration xi = [q, p_o_b]
        p_o_b_dot = v_o_b - s.v_b_body - jnp.cross(s.w_b_body, p_o_b)
        xi = jnp.concatenate([s.q, p_o_b], axis=-1)  # (12,)
        xi_dot = jnp.concatenate([s.qd, p_o_b_dot], axis=-1)  # (12,)

        xdot = jnp.concatenate([s.v_b_body, s.w_b_body, s.qd, s.v_o_body, s.w_o_body], axis=-1)  # (21,)

        # Exact M(xi) and dM/dt = JVP(M, xi, xi_dot)
        M_mat, M_dot = jax.jvp(lambda z: self._mass_matrix_single(z, c_neural), (xi,), (xi_dot,))

        # Exact dL/dxi = d/dxi (0.5 xdot^T M(xi) xdot - V(xi))
        def lagrangian_fn(z):
            Mz = self._mass_matrix_single(z, c_neural)
            T = 0.5 * jnp.dot(xdot, Mz @ xdot)
            V = self._potential_single(z, c_neural)
            return T - V

        dL_dxi = jax.grad(lagrangian_fn)(xi)  # (12,): [dL/dq (9), dL/dp_o_b (3)]
        dL_dq = dL_dxi[:9]
        dL_dp = dL_dxi[9:12]
        # Map relative-position gradient dL/dp_o_b to base (-dL/dp) and target (+R_{b->o}^T dL/dp)
        dL_gen = jnp.concatenate(
            [-dL_dp, jnp.zeros((3,), dtype=xi.dtype), dL_dq, R_b_to_o.T @ dL_dp, jnp.zeros((3,), dtype=xi.dtype)],
            axis=-1,
        )

        inv_f = extract_se3_invariant_features(s)
        tau_gen = self.gen_force_net(jnp.concatenate([inv_f, a, c_neural], axis=-1))

        # Smooth Euler-Lagrange equation: M xddot = tau_gen - M_dot xdot + dL_gen
        rhs = 50.0 * jnp.tanh((tau_gen - (M_dot @ xdot) + dL_gen) / 50.0)
        xddot = jnp.linalg.solve(M_mat, rhs)
        return 40.0 * jnp.tanh(xddot / 40.0)

    def _integrate_from_accel(self, s: StructuredState, xddot: jax.Array, dt: float) -> StructuredState:
        half_dt = 0.5 * dt
        v_b_next = s.v_b_body + dt * xddot[..., 0:3]
        w_b_next = s.w_b_body + dt * xddot[..., 3:6]
        qd_next = s.qd + dt * xddot[..., 6:15]
        v_o_next = s.v_o_body + dt * xddot[..., 15:18]
        w_o_next = s.w_o_body + dt * xddot[..., 18:21]

        q_next = s.q + half_dt * (s.qd + qd_next)
        p_b_next = s.p_b + jnp.einsum("...ij,...j->...i", s.R_b, half_dt * (s.v_b_body + v_b_next))
        R_b_next = jnp.einsum("...ij,...jk->...ik", s.R_b, so3_exp(half_dt * (s.w_b_body + w_b_next)))
        p_o_next = s.p_o + jnp.einsum("...ij,...j->...i", s.R_o, half_dt * (s.v_o_body + v_o_next))
        R_o_next = jnp.einsum("...ij,...jk->...ik", s.R_o, so3_exp(half_dt * (s.w_o_body + w_o_next)))

        return StructuredState(
            p_b=p_b_next,
            R_b=R_b_next,
            v_b_body=v_b_next,
            w_b_body=w_b_next,
            q=q_next,
            qd=qd_next,
            p_o=p_o_next,
            R_o=R_o_next,
            v_o_body=v_o_next,
            w_o_body=w_o_next,
        )

    def step(
        self, s: StructuredState, a: jax.Array, ctx: PhysicsContext
    ) -> Tuple[StructuredState, TransitionAux]:
        """Single smooth RK2 / midpoint Euler-Lagrange step on SE(3)."""
        batch_shape = s.p_b.shape[:-1]
        if len(batch_shape) == 0:
            k1 = self._lagrangian_accel_single(s, a, ctx.c_neural)
            s_mid = self._integrate_from_accel(s, k1, 0.5 * self.dt)
            k2 = self._lagrangian_accel_single(s_mid, a, ctx.c_neural)
            s_next = self._integrate_from_accel(s, k2, self.dt)
        else:
            flat_n = math.prod(batch_shape)
            s_flat = jax.tree_util.tree_map(lambda x: x.reshape((flat_n,) + x.shape[len(batch_shape):]), s)
            a_flat = a.reshape((flat_n, a.shape[-1]))
            c_flat = ctx.c_neural.reshape((flat_n, ctx.c_neural.shape[-1]))

            def step_one(si, ai, ci):
                k1 = self._lagrangian_accel_single(si, ai, ci)
                s_mid = self._integrate_from_accel(si, k1, 0.5 * self.dt)
                k2 = self._lagrangian_accel_single(s_mid, ai, ci)
                return self._integrate_from_accel(si, k2, self.dt)

            s_next_flat = jax.vmap(step_one)(s_flat, a_flat, c_flat)
            s_next = jax.tree_util.tree_map(
                lambda x: x.reshape(batch_shape + x.shape[1:]), s_next_flat
            )

        zeros1 = jnp.zeros(batch_shape + (1,), dtype=s.p_b.dtype)
        zeros6 = jnp.zeros(batch_shape + (6,), dtype=s.p_b.dtype)
        zeros3 = jnp.zeros_like(s.p_b)
        return (
            s_next,
            TransitionAux(
                gamma=zeros1,
                impulse_b=zeros6,
                P_total_world=zeros3,
                L_total_world=zeros3,
                d_ext_norm=jnp.zeros(batch_shape, dtype=s.p_b.dtype),
            ),
        )
