"""CoMo-WM: Conservation-Structured Hybrid World Model with Differentiable In-Context
Conservation Least-Squares (IC-CLS) on SE(3) x se(3)*.

Key innovations:
  1. Exact SE(3)-Equivariant Strang-Split Integrator on SE(3) x se(3)* via Coadjoint Action Ad*.
  2. Action-Reaction Symmetric Impulse Gate (Newton's 3rd Law on se(3)*):
       Agent receives  +gamma_t * Lambda_t^b
       Target receives -gamma_t * Ad*_{T_{b->o}^{-1}}(Lambda_t^b)
     -> Guarantees EXACT total linear & angular momentum conservation across arbitrary contacts.
  3. Differentiable In-Context Conservation Least-Squares (IC-CLS):
     Exploits linearity of the se(3)* momentum conservation residual in unknown base inertial
     parameters theta_b = [m_b, I_xx, I_yy, I_zz] to solve for base mass/inertia analytically
     from a K-step observation window via a differentiable 4x4 ridge solve -- zero privileged
     mass labels, zero OOD saturation!
"""

from __future__ import annotations

from typing import NamedTuple, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp

from como_wm.envs.physics_utils import (
    get_fk_fn,
    rotmat_to_6d,
    skew,
    so3_exp,
    so3_log,
)


class StructuredState(NamedTuple):
    """Explicit physical state representation propagated by CoMo-WM."""

    p_b: jax.Array  # (..., 3)
    R_b: jax.Array  # (..., 3, 3)
    v_b_body: jax.Array  # (..., 3)
    w_b_body: jax.Array  # (..., 3)
    q: jax.Array  # (..., 9)
    qd: jax.Array  # (..., 9)
    p_o: jax.Array  # (..., 3)
    R_o: jax.Array  # (..., 3, 3)
    v_o_body: jax.Array  # (..., 3)
    w_o_body: jax.Array  # (..., 3)


class PhysicsContext(NamedTuple):
    """Combined analytical (IC-CLS) + neural latent physical context."""

    theta_base: jax.Array  # (..., 4) identified [m_b, I_xx, I_yy, I_zz] (strictly > 0)
    c_neural: jax.Array  # (..., context_dim) neural context for target inertia / residual physics


class TransitionAux(NamedTuple):
    """Auxiliary physical diagnostics returned by each CoMo-WM rollout step."""

    gamma: jax.Array  # (..., 1) contact event gate in [0, 1]
    impulse_b: jax.Array  # (..., 6) bounded body-frame action-reaction impulse [J_lin, J_ang]
    P_total_world: jax.Array  # (..., 3) model-predicted total world linear momentum
    L_total_world: jax.Array  # (..., 3) model-predicted total world angular momentum (origin)
    d_ext_norm: jax.Array  # (...,) norm of external dissipation residual


def coadjoint_transport_se3(
    P_lin: jax.Array, P_ang: jax.Array, dR: jax.Array, dp: jax.Array
) -> Tuple[jax.Array, jax.Array]:
    """Exact coadjoint action Ad*_{(dR, dp)^{-1}} on se(3)*."""
    dR_T = jnp.swapaxes(dR, -1, -2)
    P_lin_new = jnp.einsum("...ij,...j->...i", dR_T, P_lin)
    P_ang_shifted = P_ang - jnp.cross(dp, P_lin)
    P_ang_new = jnp.einsum("...ij,...j->...i", dR_T, P_ang_shifted)
    return P_lin_new, P_ang_new


def build_spd_matrix(
    raw_chol: jax.Array, dim: int, min_diag: float = 0.05, diag_bias: float = 0.0
) -> jax.Array:
    """Map unconstrained vector of length dim*(dim+1)//2 to SPD matrix L @ L^T + eps*I."""
    tril_idx = jnp.tril_indices(dim)
    batch_shape = raw_chol.shape[:-1]
    L = jnp.zeros(batch_shape + (dim, dim), dtype=raw_chol.dtype)
    L = L.at[..., tril_idx[0], tril_idx[1]].set(raw_chol)
    diag_idx = jnp.arange(dim)
    diag_vals = jax.nn.softplus(L[..., diag_idx, diag_idx] + diag_bias) + min_diag
    L = L.at[..., diag_idx, diag_idx].set(diag_vals)
    return jnp.einsum("...ik,...jk->...ij", L, L)


def extract_se3_invariant_features(s: StructuredState) -> jax.Array:
    """Compute strictly SE(3)-invariant feature vector from StructuredState (dim = 42)."""
    R_b_T = jnp.swapaxes(s.R_b, -1, -2)
    p_o_in_b = jnp.einsum("...ij,...j->...i", R_b_T, s.p_o - s.p_b)
    R_b_to_o = jnp.einsum("...ij,...jk->...ik", R_b_T, s.R_o)
    r6_b_to_o = rotmat_to_6d(R_b_to_o)

    v_o_in_b = jnp.einsum("...ij,...j->...i", R_b_to_o, s.v_o_body)
    w_o_in_b = jnp.einsum("...ij,...j->...i", R_b_to_o, s.w_o_body)
    rel_v_in_b = v_o_in_b - s.v_b_body

    return jnp.concatenate(
        [
            s.v_b_body,  # 0:3
            s.w_b_body,  # 3:6
            s.q,  # 6:15
            s.qd,  # 15:24
            p_o_in_b,  # 24:27
            r6_b_to_o,  # 27:33
            v_o_in_b,  # 33:36
            w_o_in_b,  # 36:39
            rel_v_in_b,  # 39:42
        ],
        axis=-1,
    )


class MLP(nn.Module):
    features: Tuple[int, ...]
    out_dim: int
    layer_norm: bool = True

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        for h in self.features:
            x = nn.Dense(h)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.silu(x)
        return nn.Dense(self.out_dim)(x)


class TemporalDiffPhysicsEncoder(nn.Module):
    """Temporal-difference neural context encoder for target inertia & residual physics."""

    context_dim: int = 16
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, inv_hist: jax.Array, act_hist: jax.Array) -> jax.Array:
        s_curr = inv_hist[..., :-1, :]
        s_diff = inv_hist[..., 1:, :] - inv_hist[..., :-1, :]
        a_curr = act_hist[..., :-1, :]

        trans = jnp.concatenate([s_curr, s_diff, a_curr], axis=-1)
        h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(trans)))
        h = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(h)))

        attn_w = jax.nn.softmax(nn.Dense(1)(h), axis=-2)
        h_attn = jnp.sum(attn_w * h, axis=-2)
        h_mean = jnp.mean(h, axis=-2)
        h_cat = jnp.concatenate([h_attn, h_mean], axis=-1)
        return nn.tanh(nn.Dense(self.context_dim)(nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim)(h_cat)))))


class CoMoWorldModel(nn.Module):
    """Conservation-Structured Hybrid World Model with Differentiable IC-CLS."""

    dt: float = 0.04
    n_joints: int = 9
    context_dim: int = 16
    hidden_dim: int = 256
    use_momentum_structure: bool = True  # False => unstructured BlackBox-MLP baseline
    use_impulse_gate: bool = True  # False => smooth conservation-only ablation
    use_context: bool = True  # False => no context / no IC-CLS ablation
    use_ic_cls: bool = True  # True => analytical conservation least-squares for [m_b, I_b]
    full_base_inertia: bool = False  # True => full 6-DoF symmetric SPD 3x3 base inertia tensor I_b
    allow_external_dissipation: bool = False  # True => AquaGrasp / AeroGrasp dissipative domains
    fk_mode: str = "space"  # "space" | "kinova"

    def setup(self):
        self.ctx_encoder = TemporalDiffPhysicsEncoder(
            context_dim=self.context_dim, hidden_dim=128
        )
        self.joint_net = MLP((self.hidden_dim, self.hidden_dim), self.n_joints)

        if self.use_momentum_structure:
            # Exact Parallel-Axis Spatial Inertia parameterization for unit-mass arm (m_arm = 1.0):
            #   r_arm(q) (3) + Cholesky I_arm(q) (6) + coupling H_bm(q) (6x9 = 54)
            # Guaranteed SPD, scale-anchored, and physically exact!
            self.arm_coupling_net = MLP((self.hidden_dim, self.hidden_dim), 3 + 6 + 6 * self.n_joints)
            # Lemma 1: SPD Schur floor S_arm(q) (9x9 SPD -> 45 chol params) so that
            #   H_m(q) = S_arm(q) + H_bm^T H_{b,arm}^{-1} H_bm
            #   M_g(q; theta_b) = H_m(q) - H_bm^T (H_{b,0}(theta_b) + H_{b,arm}(q))^{-1} H_bm >= S_arm(q) > 0
            # Guarantees exact analytical OOD extrapolation of joint accelerations across any mass ratio!
            self.arm_schur_net = MLP((self.hidden_dim, 128), (self.n_joints * (self.n_joints + 1)) // 2)
            # Learned dimensionless prior [m_b/m_arm, I_xx/m_arm, I_yy/m_arm, I_zz/m_arm]
            # Nominal sat_base=40kg, arm=8.3kg -> m_b/m_arm ~ 4.8, I_b/m_arm ~ 0.39
            self.log_theta_prior = self.param(
                "log_theta_prior", lambda rng: jnp.array([1.6, -0.9, -0.9, -0.9], dtype=jnp.float32)
            )
            if not self.use_ic_cls:
                self.base_inertia_net = MLP((128, 128), 4)
            # Target mass (1) & 3x3 SPD inertia I_o(c_t) (6)
            self.target_inertia_net = MLP((128, 128), 1 + 6)
        else:
            self.blackbox_dyn_net = MLP((self.hidden_dim, self.hidden_dim), 12)

        if self.use_impulse_gate:
            self.impulse_net = MLP((self.hidden_dim, self.hidden_dim), 1 + 6)

        if self.allow_external_dissipation:
            self.dissipation_net = MLP((128, 128), 12)

        self.reward_net = MLP((self.hidden_dim, 128), 1)
        self.q1_net = MLP((self.hidden_dim, self.hidden_dim), 1)
        self.q2_net = MLP((self.hidden_dim, self.hidden_dim), 1)

    def _arm_inertia_and_coupling(self, q: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Exact Parallel-Axis Spatial Inertia H_{b,arm}(q) (unit arm mass m_arm=1.0) & H_bm(q).

        Uses exact trigonometric kinematic basis [sin(q_arm), cos(q_arm), q_finger] since every
        entry of a manipulator's mass matrix is a trigonometric polynomial of revolute joint angles.
        """
        q_arm = q[..., :7]
        q_fin = q[..., 7:]
        q_feat = jnp.concatenate([jnp.sin(q_arm), jnp.cos(q_arm), q_fin], axis=-1)
        raw = self.arm_coupling_net(q_feat)
        batch_shape = q.shape[:-1]
        r_arm = raw[..., 0:3]  # (..., 3) effective arm CoM in base frame
        I_arm = build_spd_matrix(raw[..., 3:9], dim=3, min_diag=0.02, diag_bias=-1.5)  # (..., 3, 3)

        R_skew = skew(r_arm)  # [r]_x
        R_skew_sq = jnp.einsum("...ij,...jk->...ik", R_skew, R_skew)
        eye3 = jnp.broadcast_to(jnp.eye(3, dtype=q.dtype), batch_shape + (3, 3))

        top = jnp.concatenate([eye3, -R_skew], axis=-1)  # (..., 3, 6)
        bot = jnp.concatenate([R_skew, I_arm - R_skew_sq], axis=-1)  # (..., 3, 6)
        H_b_arm = jnp.concatenate([top, bot], axis=-2)  # (..., 6, 6)

        H_bm = raw[..., 9:].reshape(batch_shape + (6, self.n_joints))
        return H_b_arm, H_bm

    def _assemble_agent_inertia(self, q: jax.Array, theta_base: jax.Array) -> Tuple[jax.Array, jax.Array]:
        H_b_arm, H_bm = self._arm_inertia_and_coupling(q)
        batch_shape = q.shape[:-1]
        m_b = theta_base[..., 0]

        if not self.full_base_inertia:
            I_diag = theta_base[..., 1:4]
            diag6 = jnp.stack([m_b, m_b, m_b, I_diag[..., 0], I_diag[..., 1], I_diag[..., 2]], axis=-1)
            eye6 = jnp.broadcast_to(jnp.eye(6, dtype=q.dtype), batch_shape + (6, 6))
            H_b0 = diag6[..., :, None] * eye6
            return H_b0 + H_b_arm, H_bm

        # Full symmetric 3x3 SPD base inertia tensor I_b = [[Ixx,Ixy,Ixz],[Ixy,Iyy,Iyz],[Ixz,Iyz,Izz]]
        Ixx, Iyy, Izz = theta_base[..., 1], theta_base[..., 2], theta_base[..., 3]
        Ixy, Ixz, Iyz = theta_base[..., 4], theta_base[..., 5], theta_base[..., 6]
        r0 = jnp.stack([Ixx, Ixy, Ixz], axis=-1)
        r1 = jnp.stack([Ixy, Iyy, Iyz], axis=-1)
        r2 = jnp.stack([Ixz, Iyz, Izz], axis=-1)
        I_mat = jnp.stack([r0, r1, r2], axis=-2)  # (..., 3, 3)

        eye3 = jnp.broadcast_to(jnp.eye(3, dtype=q.dtype), batch_shape + (3, 3))
        z3 = jnp.zeros(batch_shape + (3, 3), dtype=q.dtype)
        top = jnp.concatenate([m_b[..., None, None] * eye3, z3], axis=-1)
        bot = jnp.concatenate([z3, I_mat], axis=-1)
        H_b0 = jnp.concatenate([top, bot], axis=-2)
        return H_b0 + H_b_arm, H_bm

    def _solve_ic_cls(self, inv_hist: jax.Array, act_hist: jax.Array) -> jax.Array:
        """Differentiable In-Context Conservation Least-Squares (IC-CLS) for theta_b = [m_b, I_xx, I_yy, I_zz].

        Solves exact linear conservation residual over the (K-1) consecutive history pairs:
            A_tau @ theta_b = b_tau
        weighted by learned non-contact probability (1 - gamma_tau)^2, with ridge prior theta_prior.
        Strictly SE(3)-invariant and extrapolates analytically to arbitrary OOD mass ratios!
        """
        v0 = inv_hist[..., :-1, 0:3]  # (..., K-1, 3)
        w0 = inv_hist[..., :-1, 3:6]
        q0 = inv_hist[..., :-1, 6:15]
        qd0 = inv_hist[..., :-1, 15:24]

        v1 = inv_hist[..., 1:, 0:3]
        w1 = inv_hist[..., 1:, 3:6]
        q1 = inv_hist[..., 1:, 6:15]
        qd1 = inv_hist[..., 1:, 15:24]

        # Midpoint relative frame displacement over dt
        dp = 0.5 * self.dt * (v0 + v1)  # (..., K-1, 3)
        dR = so3_exp(0.5 * self.dt * (w0 + w1))  # (..., K-1, 3, 3)
        dR_T = jnp.swapaxes(dR, -1, -2)

        # Arm-only momentum contribution P_arm = H_{b,arm}(q) nu_b + H_bm(q) qd
        H_arm0, H_bm0 = self._arm_inertia_and_coupling(q0)
        H_arm1, H_bm1 = self._arm_inertia_and_coupling(q1)
        nu0 = jnp.concatenate([v0, w0], axis=-1)
        nu1 = jnp.concatenate([v1, w1], axis=-1)
        P_arm0 = jnp.einsum("...ij,...j->...i", H_arm0, nu0) + jnp.einsum("...ij,...j->...i", H_bm0, qd0)
        P_arm1 = jnp.einsum("...ij,...j->...i", H_arm1, nu1) + jnp.einsum("...ij,...j->...i", H_bm1, qd1)

        P_arm0_lin_t, P_arm0_ang_t = coadjoint_transport_se3(
            P_arm0[..., :3], P_arm0[..., 3:6], dR, dp
        )
        b_lin = P_arm0_lin_t - P_arm1[..., :3]  # (..., K-1, 3)
        b_ang = P_arm0_ang_t - P_arm1[..., 3:6]  # (..., K-1, 3)
        b_vec = jnp.concatenate([b_lin, b_ang], axis=-1)  # (..., K-1, 6)

        # Block-decoupled, numerically bulletproof IC-CLS:
        # 1) Closed-form scalar ridge solve for base-to-arm mass ratio m_b from 3 linear momentum eqs
        a_lin_m = v1 - jnp.einsum("...ij,...j->...i", dR_T, v0)  # (..., K-1, 3)

        # Exact SE(3)-invariant target world-frame acceleration detector (0 in free flight, >0 on contact!):
        # ||v_o_in_b(t+1) - dR_b^T v_o_in_b(t)|| == ||v_o_world(t+1) - v_o_world(t)||
        vo0 = inv_hist[..., :-1, 33:36]
        vo1 = inv_hist[..., 1:, 33:36]
        dv_target_world = jnp.linalg.norm(
            vo1 - jnp.einsum("...ij,...j->...i", dR_T, vo0), axis=-1
        )  # (..., K-1)
        w_free = jnp.exp(-80.0 * dv_target_world)  # 1.000 in free flight regardless of base rotation!

        theta_prior = jnp.exp(jnp.clip(self.log_theta_prior, -3.0, 4.0))  # (4,)
        m_prior = theta_prior[0]
        I_prior = theta_prior[1:4]

        aa_m = jnp.sum(w_free * jnp.sum(a_lin_m * a_lin_m, axis=-1), axis=-1)  # (...,)
        ab_m = jnp.sum(w_free * jnp.sum(a_lin_m * b_lin, axis=-1), axis=-1)  # (...,)
        reg_m = 0.01 * aa_m + 3e-5
        m_raw = (ab_m + reg_m * m_prior) / (aa_m + reg_m)
        m_hat = 0.25 + jax.nn.softplus(jnp.clip(m_raw - 0.25, -20.0, 120.0))  # (...,)

        # 2) Safe ridge solve for base inertia from 3 angular momentum conservation eqs
        a_ang_m = jnp.einsum("...ij,...j->...i", dR_T, jnp.cross(dp, v0))  # (..., K-1, 3)
        b_ang_eff = b_ang - m_hat[..., None, None] * a_ang_m  # (..., K-1, 3)

        # Scale inertia ridge prior proportionally to identified mass ratio (m_hat / m_prior)
        I_prior_scaled = I_prior * (m_hat[..., None] / jnp.maximum(m_prior, 1e-3))

        if not self.full_base_inertia:
            eye3 = jnp.broadcast_to(jnp.eye(3, dtype=inv_hist.dtype), v0.shape[:-1] + (3, 3))
            diag_w1 = w1[..., :, None] * eye3
            dR_T_diag_w0 = dR_T * w0[..., None, :]
            A_ang_I = diag_w1 - dR_T_diag_w0  # (..., K-1, 3, 3)

            AtA_I = jnp.sum(
                w_free[..., None, None] * jnp.einsum("...ki,...kj->...ij", A_ang_I, A_ang_I), axis=-3
            )  # (..., 3, 3)
            Atb_I = jnp.sum(
                w_free[..., None] * jnp.einsum("...ki,...k->...i", A_ang_I, b_ang_eff), axis=-2
            )  # (..., 3)

            diag_I = jnp.diagonal(AtA_I, axis1=-2, axis2=-1)  # (..., 3)
            reg_I = 0.02 * diag_I + 5e-4
            eye3_b = jnp.broadcast_to(jnp.eye(3, dtype=inv_hist.dtype), AtA_I.shape)
            lhs_I = AtA_I + reg_I[..., :, None] * eye3_b
            rhs_I = Atb_I + reg_I * I_prior_scaled

            I_raw = jnp.linalg.solve(lhs_I, rhs_I[..., None])[..., 0]  # (..., 3)
            I_hat = 0.05 + jax.nn.softplus(jnp.clip(I_raw - 0.05, -20.0, 50.0))  # (..., 3)
            return jnp.concatenate([m_hat[..., None], I_hat], axis=-1)

        # Full 6-DoF symmetric SPD base inertia tensor phi_I = [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
        def _omega_sym_mat(w):
            wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
            z = jnp.zeros_like(wx)
            r0 = jnp.stack([wx, z, z, wy, wz, z], axis=-1)
            r1 = jnp.stack([z, wy, z, wx, z, wz], axis=-1)
            r2 = jnp.stack([z, z, wz, z, wx, wy], axis=-1)
            return jnp.stack([r0, r1, r2], axis=-2)  # (..., 3, 6)

        A_ang_I = _omega_sym_mat(w1) - jnp.einsum("...ij,...jk->...ik", dR_T, _omega_sym_mat(w0))  # (..., K-1, 3, 6)
        AtA_I = jnp.sum(
            w_free[..., None, None] * jnp.einsum("...ki,...kj->...ij", A_ang_I, A_ang_I), axis=-3
        )  # (..., 6, 6)
        Atb_I = jnp.sum(
            w_free[..., None] * jnp.einsum("...ki,...k->...i", A_ang_I, b_ang_eff), axis=-2
        )  # (..., 6)

        phi_prior = jnp.concatenate(
            [I_prior_scaled, jnp.zeros_like(I_prior_scaled)], axis=-1
        )  # (..., 6): zero off-diagonal prior
        diag_I = jnp.diagonal(AtA_I, axis1=-2, axis2=-1)  # (..., 6)
        reg_I = 0.02 * diag_I + 5e-4
        eye6_b = jnp.broadcast_to(jnp.eye(6, dtype=inv_hist.dtype), AtA_I.shape)
        lhs_I = AtA_I + reg_I[..., :, None] * eye6_b
        rhs_I = Atb_I + reg_I * phi_prior
        phi_raw = jnp.linalg.solve(lhs_I, rhs_I[..., None])[..., 0]  # (..., 6)

        # Differentiable SPD projection via symmetric eigendecomposition (preserves Lemma 5.2!)
        Ixx, Iyy, Izz = phi_raw[..., 0], phi_raw[..., 1], phi_raw[..., 2]
        Ixy, Ixz, Iyz = phi_raw[..., 3], phi_raw[..., 4], phi_raw[..., 5]
        I_raw_mat = jnp.stack(
            [
                jnp.stack([Ixx, Ixy, Ixz], axis=-1),
                jnp.stack([Ixy, Iyy, Iyz], axis=-1),
                jnp.stack([Ixz, Iyz, Izz], axis=-1),
            ],
            axis=-2,
        )
        eigvals, eigvecs = jnp.linalg.eigh(I_raw_mat)
        eigvals_pos = 0.05 + jax.nn.softplus(jnp.clip(eigvals - 0.05, -20.0, 50.0))
        I_spd = jnp.einsum("...ij,...j,...kj->...ik", eigvecs, eigvals_pos, eigvecs)
        phi_spd = jnp.stack(
            [
                I_spd[..., 0, 0],
                I_spd[..., 1, 1],
                I_spd[..., 2, 2],
                I_spd[..., 0, 1],
                I_spd[..., 0, 2],
                I_spd[..., 1, 2],
            ],
            axis=-1,
        )
        return jnp.concatenate([m_hat[..., None], phi_spd], axis=-1)

    def encode_context(self, inv_hist: jax.Array, act_hist: jax.Array) -> PhysicsContext:
        batch_shape = inv_hist.shape[:-2]
        t_dim = 7 if self.full_base_inertia else 4
        if not self.use_context:
            c_neural = jnp.zeros(batch_shape + (self.context_dim,), dtype=inv_hist.dtype)
            if self.use_momentum_structure:
                theta_prior = jnp.exp(jnp.clip(self.log_theta_prior, -1.0, 6.0))
                if self.full_base_inertia:
                    theta_prior = jnp.concatenate([theta_prior, jnp.zeros((3,), dtype=inv_hist.dtype)], axis=-1)
                theta_base = jnp.broadcast_to(theta_prior, batch_shape + (t_dim,))
            else:
                theta_base = jnp.ones(batch_shape + (t_dim,), dtype=inv_hist.dtype)
            return PhysicsContext(theta_base=theta_base, c_neural=c_neural)

        c_neural = self.ctx_encoder(inv_hist, act_hist)
        if not self.use_momentum_structure:
            theta_base = jnp.ones(batch_shape + (t_dim,), dtype=inv_hist.dtype)
        elif self.use_ic_cls:
            theta_base = self._solve_ic_cls(inv_hist, act_hist)
        else:
            raw = self.base_inertia_net(c_neural)
            theta_base = jax.nn.softplus(raw + jnp.array([3.0, 1.0, 1.0, 1.0])) + 0.2
            if self.full_base_inertia:
                theta_base = jnp.concatenate([theta_base, jnp.zeros(batch_shape + (3,), dtype=inv_hist.dtype)], axis=-1)
        return PhysicsContext(theta_base=theta_base, c_neural=c_neural)

    def _target_mass_and_inertia(self, c_neural: jax.Array) -> Tuple[jax.Array, jax.Array]:
        raw = self.target_inertia_net(c_neural)
        m_o = jax.nn.softplus(raw[..., :1] + 1.5) + 0.2  # (..., 1)
        I_o = build_spd_matrix(raw[..., 1:], dim=3, min_diag=0.04, diag_bias=-0.5)  # (..., 3, 3)
        return m_o, I_o

    def _context_feat(self, ctx: PhysicsContext) -> jax.Array:
        if not self.full_base_inertia:
            return jnp.concatenate([jnp.log(ctx.theta_base), ctx.c_neural], axis=-1)
        pos_part = jnp.log(jnp.maximum(ctx.theta_base[..., :4], 1e-4))
        Ixx, Iyy, Izz = ctx.theta_base[..., 1], ctx.theta_base[..., 2], ctx.theta_base[..., 3]
        off_norm = jnp.stack(
            [
                ctx.theta_base[..., 4] / (jnp.sqrt(Ixx * Iyy) + 1e-3),
                ctx.theta_base[..., 5] / (jnp.sqrt(Ixx * Izz) + 1e-3),
                ctx.theta_base[..., 6] / (jnp.sqrt(Iyy * Izz) + 1e-3),
            ],
            axis=-1,
        )
        return jnp.concatenate([pos_part, off_norm, ctx.c_neural], axis=-1)

    def agent_momentum_consistency_loss(
        self,
        s_curr: StructuredState,
        s_next: StructuredState,
        ctx: PhysicsContext,
        free_mask: jax.Array,
    ) -> jax.Array:
        """Unsupervised cross-horizon momentum conservation loss on observed free-flight transitions.

        Directly supervises H_{b,arm}(q) and H_bm(q) (with anchored unit arm mass m_arm = 1.0)
        using theta_base identified by IC-CLS on the past context window -- zero privileged labels!
        Normalized by effective base inertia so gradients are well-conditioned across all mass ratios.
        """
        if not self.use_momentum_structure:
            return jnp.array(0.0, dtype=s_curr.p_b.dtype)

        dp = 0.5 * self.dt * (s_curr.v_b_body + s_next.v_b_body)
        dR = so3_exp(0.5 * self.dt * (s_curr.w_b_body + s_next.w_b_body))

        H_b0, H_bm0 = self._assemble_agent_inertia(s_curr.q, ctx.theta_base)
        H_b1, H_bm1 = self._assemble_agent_inertia(s_next.q, ctx.theta_base)

        nu0 = jnp.concatenate([s_curr.v_b_body, s_curr.w_b_body], axis=-1)
        nu1 = jnp.concatenate([s_next.v_b_body, s_next.w_b_body], axis=-1)

        P0 = jnp.einsum("...ij,...j->...i", H_b0, nu0) + jnp.einsum("...ij,...j->...i", H_bm0, s_curr.qd)
        P0_lin_t, P0_ang_t = coadjoint_transport_se3(P0[..., :3], P0[..., 3:6], dR, dp)
        P0_transported = jnp.concatenate([P0_lin_t, P0_ang_t], axis=-1)

        # Compare predicted free-flight base twist nu1_hat against true nu1 (scale-invariant pseudo-Huber!)
        rhs1 = P0_transported - jnp.einsum("...ij,...j->...i", H_bm1, s_next.qd)
        nu1_hat = jnp.linalg.solve(H_b1, rhs1[..., None])[..., 0]
        diff = nu1_hat - nu1
        delta = 0.25
        huber = (delta * delta) * (jnp.sqrt(1.0 + jnp.sum(diff * diff, axis=-1) / (delta * delta)) - 1.0)
        return jnp.sum(free_mask * huber) / jnp.maximum(jnp.sum(free_mask), 1.0)

    def predict_reward(self, s: StructuredState, a: jax.Array, ctx: PhysicsContext) -> jax.Array:
        inv_f = extract_se3_invariant_features(s)
        inp = jnp.concatenate([inv_f, a, self._context_feat(ctx)], axis=-1)
        return self.reward_net(inp)[..., 0]

    def predict_q(
        self, s: StructuredState, a: jax.Array, ctx: PhysicsContext
    ) -> Tuple[jax.Array, jax.Array]:
        inv_f = extract_se3_invariant_features(s)
        inp = jnp.concatenate([inv_f, a, self._context_feat(ctx)], axis=-1)
        return self.q1_net(inp)[..., 0], self.q2_net(inp)[..., 0]

    def _generalized_joint_inertia(
        self, q: jax.Array, H_b_arm: jax.Array, H_b_total: jax.Array, H_bm: jax.Array
    ) -> jax.Array:
        """Lemma 1: Unconditionally SPD Schur-complement generalized manipulator inertia M_g(q; theta_b)."""
        q_arm = q[..., :7]
        q_fin = q[..., 7:]
        q_feat = jnp.concatenate([jnp.sin(q_arm), jnp.cos(q_arm), q_fin], axis=-1)
        S_arm = build_spd_matrix(self.arm_schur_net(q_feat), dim=self.n_joints, min_diag=0.05, diag_bias=-0.5)

        # H_m(q) = S_arm(q) + H_bm^T H_{b,arm}^{-1} H_bm
        # M_g(q; theta_b) = S_arm(q) + H_bm^T (H_{b,arm}^{-1} - H_{b,total}^{-1}) H_bm >= S_arm(q) > 0
        H_arm_inv_Hbm = jnp.linalg.solve(H_b_arm, H_bm)
        H_tot_inv_Hbm = jnp.linalg.solve(H_b_total, H_bm)
        delta_M = jnp.einsum("...ki,...kj->...ij", H_bm, H_arm_inv_Hbm - H_tot_inv_Hbm)
        # Symmetrize for numerical hygiene
        delta_M = 0.5 * (delta_M + jnp.swapaxes(delta_M, -1, -2))
        return S_arm + delta_M

    def learned_coupling_and_qdd(
        self, s: StructuredState, a: jax.Array, ctx: PhysicsContext
    ) -> Tuple[jax.Array, jax.Array]:
        """Return learned base-arm coupling C_bm (..., 6, 7) and predicted arm qdd (..., 7).

        Uses strictly learned CoMo-WM parameters and label-free IC-CLS theta_base (zero privileged physics).
        """
        inv_f = extract_se3_invariant_features(s)
        c_feat = self._context_feat(ctx)
        inp = jnp.concatenate([inv_f, a, c_feat], axis=-1)
        H_b_arm, M_bm = self._arm_inertia_and_coupling(s.q)
        M_b, _ = self._assemble_agent_inertia(s.q, ctx.theta_base)
        M_g = self._generalized_joint_inertia(s.q, H_b_arm, M_b, M_bm)
        tau_eff = self.joint_net(inp)
        qdd = jnp.linalg.solve(M_g, tau_eff[..., None])[..., 0]
        C_bm = -jnp.linalg.solve(M_b, M_bm[..., :7])
        return C_bm, qdd[..., :7]

    def step(
        self, s: StructuredState, a: jax.Array, ctx: PhysicsContext
    ) -> Tuple[StructuredState, TransitionAux]:
        """Single-step 2nd-order Strang-split physical transition on SE(3) x se(3)*."""
        inv_f = extract_se3_invariant_features(s)
        c_feat = self._context_feat(ctx)
        inp = jnp.concatenate([inv_f, a, c_feat], axis=-1)
        half_dt = 0.5 * self.dt

        if not self.use_momentum_structure:
            # --- Unstructured Black-Box SE(3)-Invariant Baseline ---
            qdd = self.joint_net(inp)
            qd_next = s.qd + self.dt * qdd
            q_next = s.q + half_dt * (s.qd + qd_next)

            acc = self.blackbox_dyn_net(inp)
            v_b_next = s.v_b_body + self.dt * acc[..., 0:3]
            w_b_next = s.w_b_body + self.dt * acc[..., 3:6]
            v_o_next = s.v_o_body + self.dt * acc[..., 6:9]
            w_o_next = s.w_o_body + self.dt * acc[..., 9:12]

            p_b_next = s.p_b + jnp.einsum("...ij,...j->...i", s.R_b, half_dt * (s.v_b_body + v_b_next))
            R_b_next = jnp.einsum("...ij,...jk->...ik", s.R_b, so3_exp(half_dt * (s.w_b_body + w_b_next)))
            p_o_next = s.p_o + jnp.einsum("...ij,...j->...i", s.R_o, half_dt * (s.v_o_body + v_o_next))
            R_o_next = jnp.einsum("...ij,...jk->...ik", s.R_o, so3_exp(half_dt * (s.w_o_body + w_o_next)))

            zeros1 = jnp.zeros(s.p_b.shape[:-1] + (1,), dtype=s.p_b.dtype)
            zeros6 = jnp.zeros(s.p_b.shape[:-1] + (6,), dtype=s.p_b.dtype)
            zeros3 = jnp.zeros_like(s.p_b)
            return (
                StructuredState(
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
                ),
                TransitionAux(
                    gamma=zeros1,
                    impulse_b=zeros6,
                    P_total_world=zeros3,
                    L_total_world=zeros3,
                    d_ext_norm=jnp.zeros(s.p_b.shape[:-1], dtype=s.p_b.dtype),
                ),
            )

        # ================== STRANG SPLITTING ON SE(3) x se(3)* ==================
        # 1. Schur-complement mass-ratio-aware joint dynamics (Lemma 1!)
        H_b_arm_t, M_bm_t = self._arm_inertia_and_coupling(s.q)
        M_b_t, _ = self._assemble_agent_inertia(s.q, ctx.theta_base)
        M_g_t = self._generalized_joint_inertia(s.q, H_b_arm_t, M_b_t, M_bm_t)
        tau_eff = self.joint_net(inp)
        qdd = jnp.linalg.solve(M_g_t, tau_eff[..., None])[..., 0]
        qd_next = s.qd + self.dt * qdd
        q_next = s.q + half_dt * (s.qd + qd_next)

        # Stage A: Half-Drift 1 (dt / 2)
        dp_b1 = s.v_b_body * half_dt
        dR_b1 = so3_exp(s.w_b_body * half_dt)
        p_b_mid = s.p_b + jnp.einsum("...ij,...j->...i", s.R_b, dp_b1)
        R_b_mid = jnp.einsum("...ij,...jk->...ik", s.R_b, dR_b1)

        dp_o1 = s.v_o_body * half_dt
        dR_o1 = so3_exp(s.w_o_body * half_dt)
        p_o_mid = s.p_o + jnp.einsum("...ij,...j->...i", s.R_o, dp_o1)
        R_o_mid = jnp.einsum("...ij,...jk->...ik", s.R_o, dR_o1)

        M_b_next, M_bm_next = self._assemble_agent_inertia(q_next, ctx.theta_base)

        nu_b_t = jnp.concatenate([s.v_b_body, s.w_b_body], axis=-1)
        P_agent_t = jnp.einsum("...ij,...j->...i", M_b_t, nu_b_t) + jnp.einsum(
            "...ij,...j->...i", M_bm_t, s.qd
        )
        Pa_lin_mid, Pa_ang_mid = coadjoint_transport_se3(
            P_agent_t[..., :3], P_agent_t[..., 3:6], dR_b1, dp_b1
        )

        m_o, I_o = self._target_mass_and_inertia(ctx.c_neural)
        Po_lin_t = m_o * s.v_o_body
        Po_ang_t = jnp.einsum("...ij,...j->...i", I_o, s.w_o_body)
        Po_lin_mid, Po_ang_mid = coadjoint_transport_se3(Po_lin_t, Po_ang_t, dR_o1, dp_o1)

        # Stage B: Middle Kick — Geometric-Proximity-Gated Action-Reaction Impulse on se(3)*
        if self.use_impulse_gate:
            R_b_mid_T = jnp.swapaxes(R_b_mid, -1, -2)
            p_b_to_o = jnp.einsum("...ij,...j->...i", R_b_mid_T, p_o_mid - p_b_mid)
            R_b_to_o = jnp.einsum("...ij,...jk->...ik", R_b_mid_T, R_o_mid)

            # Exact SE(3)-invariant kinematic distance from EE to target handle & canister
            q_mid = 0.5 * (s.q + q_next)
            p_ee_b, _ = get_fk_fn(self.fk_mode)(q_mid)
            handle_offset = jnp.array([-0.155, 0.0, 0.0], dtype=s.p_b.dtype)
            p_tg_b = p_b_to_o + jnp.einsum("...ij,j->...i", R_b_to_o, handle_offset)
            rel_ee_tg = p_tg_b - p_ee_b
            d_handle = jnp.linalg.norm(rel_ee_tg, axis=-1, keepdims=True)
            d_canister = jnp.linalg.norm(p_b_to_o - p_ee_b, axis=-1, keepdims=True)
            d_min = jnp.minimum(d_handle, d_canister)

            # Compact-support physical proximity gate: exact 0 beyond 11cm (eliminates free-flight leakage!),
            # smooth ramp over [7cm, 11cm] into the actual contact envelope
            prox_gate = jnp.clip((0.11 - d_min) / 0.04, 0.0, 1.0)

            imp_inp = jnp.concatenate([inp, rel_ee_tg, d_handle, d_canister], axis=-1)
            imp_raw = self.impulse_net(imp_inp)
            gamma = prox_gate * jax.nn.sigmoid(imp_raw[..., :1] - 1.5)
            J_lin_b = 1.5 * jnp.tanh(imp_raw[..., 1:4])
            J_ang_b = 0.6 * jnp.tanh(imp_raw[..., 4:7])
            impulse_b = jnp.concatenate([J_lin_b, J_ang_b], axis=-1)

            J_lin_o, J_ang_o = coadjoint_transport_se3(J_lin_b, J_ang_b, R_b_to_o, p_b_to_o)

            Pa_lin_kick = Pa_lin_mid + gamma * J_lin_b
            Pa_ang_kick = Pa_ang_mid + gamma * J_ang_b
            Po_lin_kick = Po_lin_mid - gamma * J_lin_o
            Po_ang_kick = Po_ang_mid - gamma * J_ang_o
        else:
            gamma = jnp.zeros(s.p_b.shape[:-1] + (1,), dtype=s.p_b.dtype)
            impulse_b = jnp.zeros(s.p_b.shape[:-1] + (6,), dtype=s.p_b.dtype)
            Pa_lin_kick, Pa_ang_kick = Pa_lin_mid, Pa_ang_mid
            Po_lin_kick, Po_ang_kick = Po_lin_mid, Po_ang_mid

        if self.allow_external_dissipation:
            d_ext = self.dissipation_net(inp) * self.dt
            Pa_lin_kick = Pa_lin_kick + d_ext[..., 0:3]
            Pa_ang_kick = Pa_ang_kick + d_ext[..., 3:6]
            Po_lin_kick = Po_lin_kick + d_ext[..., 6:9]
            Po_ang_kick = Po_ang_kick + d_ext[..., 9:12]
            d_ext_norm = jnp.linalg.norm(d_ext, axis=-1)
        else:
            d_ext_norm = jnp.zeros(s.p_b.shape[:-1], dtype=s.p_b.dtype)

        P_agent_kick = jnp.concatenate([Pa_lin_kick, Pa_ang_kick], axis=-1)
        rhs_mid = P_agent_kick - jnp.einsum("...ij,...j->...i", M_bm_next, qd_next)
        nu_b_mid = jnp.linalg.solve(M_b_next, rhs_mid[..., None])[..., 0]
        v_b_mid, w_b_mid = nu_b_mid[..., :3], nu_b_mid[..., 3:6]

        v_o_mid = Po_lin_kick / m_o
        w_o_mid = jnp.linalg.solve(I_o, Po_ang_kick[..., None])[..., 0]

        # Stage C: Half-Drift 2 (dt / 2)
        dp_b2 = v_b_mid * half_dt
        dR_b2 = so3_exp(w_b_mid * half_dt)
        p_b_next = p_b_mid + jnp.einsum("...ij,...j->...i", R_b_mid, dp_b2)
        R_b_next = jnp.einsum("...ij,...jk->...ik", R_b_mid, dR_b2)

        dp_o2 = v_o_mid * half_dt
        dR_o2 = so3_exp(w_o_mid * half_dt)
        p_o_next = p_o_mid + jnp.einsum("...ij,...j->...i", R_o_mid, dp_o2)
        R_o_next = jnp.einsum("...ij,...jk->...ik", R_o_mid, dR_o2)

        Pa_lin_next, Pa_ang_next = coadjoint_transport_se3(Pa_lin_kick, Pa_ang_kick, dR_b2, dp_b2)
        Po_lin_next, Po_ang_next = coadjoint_transport_se3(Po_lin_kick, Po_ang_kick, dR_o2, dp_o2)

        P_agent_next = jnp.concatenate([Pa_lin_next, Pa_ang_next], axis=-1)
        rhs_next = P_agent_next - jnp.einsum("...ij,...j->...i", M_bm_next, qd_next)
        nu_b_next = jnp.linalg.solve(M_b_next, rhs_next[..., None])[..., 0]
        v_b_next, w_b_next = nu_b_next[..., :3], nu_b_next[..., 3:6]

        v_o_next = Po_lin_next / m_o
        w_o_next = jnp.linalg.solve(I_o, Po_ang_next[..., None])[..., 0]

        # Model-implied world-frame total momentum
        Pa_lin_w = jnp.einsum("...ij,...j->...i", R_b_next, Pa_lin_next)
        Pa_ang_w = jnp.einsum("...ij,...j->...i", R_b_next, Pa_ang_next) + jnp.cross(p_b_next, Pa_lin_w)
        Po_lin_w = jnp.einsum("...ij,...j->...i", R_o_next, Po_lin_next)
        Po_ang_w = jnp.einsum("...ij,...j->...i", R_o_next, Po_ang_next) + jnp.cross(p_o_next, Po_lin_w)

        return (
            StructuredState(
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
            ),
            TransitionAux(
                gamma=gamma,
                impulse_b=impulse_b,
                P_total_world=Pa_lin_w + Po_lin_w,
                L_total_world=Pa_ang_w + Po_ang_w,
                d_ext_norm=d_ext_norm,
            ),
        )


def rollout_world_model(
    model: CoMoWorldModel,
    params,
    s0: StructuredState,
    actions: jax.Array,
    ctx: PhysicsContext,
) -> Tuple[StructuredState, TransitionAux]:
    """Pure-JAX multi-step open-loop rollout over action sequence of shape (H, ..., A)."""

    def scan_fn(s_cur: StructuredState, a_cur: jax.Array):
        s_next, aux = model.apply(params, s_cur, a_cur, ctx, method=model.step)
        return s_next, (s_next, aux)

    _, (traj_states, traj_aux) = jax.lax.scan(scan_fn, s0, actions)
    return traj_states, traj_aux


def structured_state_loss(
    pred: StructuredState,
    target: StructuredState,
    aux: TransitionAux,
    contact_target: jax.Array | None = None,
    w_rot: float = 2.0,
    w_vel: float = 0.5,
    w_contact_bce: float = 0.20,
    w_gate_sparse: float = 1e-3,
    w_free_imp: float = 2.0,
    w_d_ext: float = 1e-2,
) -> Tuple[jax.Array, dict[str, jax.Array]]:
    """Multi-step SE(3)-consistent trajectory prediction loss."""
    loss_pb = jnp.mean((pred.p_b - target.p_b) ** 2)
    loss_po = jnp.mean((pred.p_o - target.p_o) ** 2)

    R_b_err = so3_log(jnp.einsum("...ji,...jk->...ik", target.R_b, pred.R_b))
    R_o_err = so3_log(jnp.einsum("...ji,...jk->...ik", target.R_o, pred.R_o))
    loss_Rb = jnp.mean(jnp.sum(R_b_err**2, axis=-1))
    loss_Ro = jnp.mean(jnp.sum(R_o_err**2, axis=-1))

    loss_vb = jnp.mean((pred.v_b_body - target.v_b_body) ** 2) + jnp.mean(
        (pred.w_b_body - target.w_b_body) ** 2
    )
    loss_vo = jnp.mean((pred.v_o_body - target.v_o_body) ** 2) + jnp.mean(
        (pred.w_o_body - target.w_o_body) ** 2
    )
    loss_q = jnp.mean((pred.q - target.q) ** 2) + 0.8 * jnp.mean((pred.qd - target.qd) ** 2)

    loss_sparse = jnp.mean(aux.gamma)
    loss_d_ext = jnp.mean(aux.d_ext_norm**2)

    if contact_target is not None:
        g = jnp.clip(aux.gamma[..., 0], 1e-5, 1.0 - 1e-5)
        loss_bce = -jnp.mean(
            contact_target * jnp.log(g) + (1.0 - contact_target) * jnp.log(1.0 - g)
        )
        free_mask = 1.0 - contact_target
        eff_imp_sq = jnp.sum((aux.gamma * aux.impulse_b) ** 2, axis=-1)
        loss_free_imp = jnp.sum(free_mask * eff_imp_sq) / jnp.maximum(jnp.sum(free_mask), 1.0)
    else:
        loss_bce = jnp.array(0.0, dtype=loss_pb.dtype)
        loss_free_imp = jnp.array(0.0, dtype=loss_pb.dtype)

    total = (
        8.0 * (loss_pb + loss_po)
        + w_rot * (loss_Rb + loss_Ro)
        + w_vel * (loss_vb + loss_vo)
        + 2.0 * loss_q
        + w_contact_bce * loss_bce
        + w_gate_sparse * loss_sparse
        + w_free_imp * loss_free_imp
        + w_d_ext * loss_d_ext
    )
    metrics = {
        "loss": total,
        "loss_pb": loss_pb,
        "loss_po": loss_po,
        "loss_Rb": loss_Rb,
        "loss_Ro": loss_Ro,
        "loss_vb": loss_vb,
        "loss_vo": loss_vo,
        "loss_q": loss_q,
        "loss_bce": loss_bce,
        "mean_gamma": loss_sparse,
    }
    return total, metrics
