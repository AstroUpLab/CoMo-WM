"""SE(3)-Invariant Policy Prior (TD-MPC2 style) for warm-starting Latent MPPI rollouts.

Trained strictly on the same offline dataset as the world models (zero extra data) and shared
identically across CoMo-WM and BlackBox-MLP baselines for 100% apples-to-apples world-model evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import flax.linen as nn
import flax.serialization as fser
import jax
import jax.numpy as jnp
import numpy as np
import optax

from como_wm.envs.physics_utils import get_fk_fn
from como_wm.models.como_wm import (
    StructuredState,
    extract_se3_invariant_features,
)


def extract_policy_features(s: StructuredState, fk_mode: str = "space") -> jax.Array:
    """Strictly SE(3)-invariant policy features = 42 inv features + exact EE-to-handle rel pos (3) + dist (1) = 46."""
    inv_f = extract_se3_invariant_features(s)
    p_ee_b, _ = get_fk_fn(fk_mode)(s.q)
    R_b_T = jnp.swapaxes(s.R_b, -1, -2)
    p_o_in_b = jnp.einsum("...ij,...j->...i", R_b_T, s.p_o - s.p_b)
    R_b_to_o = jnp.einsum("...ij,...jk->...ik", R_b_T, s.R_o)
    p_tg_b = p_o_in_b + jnp.einsum(
        "...ij,j->...i", R_b_to_o, jnp.array([-0.155, 0.0, 0.0], dtype=s.p_b.dtype)
    )
    rel_ee_tg = p_tg_b - p_ee_b
    dist = jnp.linalg.norm(rel_ee_tg, axis=-1, keepdims=True)
    return jnp.concatenate([inv_f, rel_ee_tg, dist], axis=-1)


class PolicyPriorNet(nn.Module):
    hidden_dim: int = 256
    action_dim: int = 8

    @nn.compact
    def __call__(self, feat: jax.Array) -> jax.Array:
        x = feat
        for _ in range(3):
            x = nn.Dense(self.hidden_dim)(x)
            x = nn.LayerNorm()(x)
            x = nn.silu(x)
        return jnp.tanh(nn.Dense(self.action_dim)(x))


def train_policy_prior(
    train_npz_path: Path,
    save_path: Path,
    n_steps: int = 2500,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
):
    """Train SE(3)-invariant policy prior on clean oracle subset of offline trajectories (~10s on 4090)."""
    d = np.load(train_npz_path)
    states = StructuredState(
        p_b=jnp.asarray(d["p_b"][:, :-1]),
        R_b=jnp.asarray(d["R_b"][:, :-1]),
        v_b_body=jnp.asarray(d["v_b_body"][:, :-1]),
        w_b_body=jnp.asarray(d["w_b_body"][:, :-1]),
        q=jnp.asarray(d["q"][:, :-1]),
        qd=jnp.asarray(d["qd"][:, :-1]),
        p_o=jnp.asarray(d["p_o"][:, :-1]),
        R_o=jnp.asarray(d["R_o"][:, :-1]),
        v_o_body=jnp.asarray(d["v_o_body"][:, :-1]),
        w_o_body=jnp.asarray(d["w_o_body"][:, :-1]),
    )
    actions = jnp.asarray(d["actions"])  # (E, T, 8)

    # Filter to task-directed episodes (first half of behaviors are oracle/noisy-oracle with low final distance)
    feats = jax.vmap(extract_policy_features)(states)  # (E, T, 46)
    final_dist = feats[:, -1, -1]  # (E,)
    good_eps = np.asarray(final_dist) < 0.12
    if np.sum(good_eps) < 20:
        good_eps = np.ones(actions.shape[0], dtype=bool)
    X = feats[good_eps].reshape(-1, feats.shape[-1])
    Y = actions[good_eps].reshape(-1, actions.shape[-1])
    n_samples = X.shape[0]
    print(f"Training PolicyPriorNet on {int(np.sum(good_eps))} task-successful episodes ({n_samples} transitions)...")

    net = PolicyPriorNet()
    rng = jax.random.PRNGKey(seed)
    params = net.init(rng, X[:2])
    sched = optax.warmup_cosine_decay_schedule(1e-4, lr, 150, n_steps, 3e-5)
    opt = optax.adamw(sched, weight_decay=1e-4)
    opt_state = opt.init(params)

    @jax.jit
    def step_fn(p, ost, kr):
        idx = jax.random.randint(kr, (batch_size,), 0, n_samples)
        xb, yb = X[idx], Y[idx]

        def loss_fn(p_):
            pred = net.apply(p_, xb)
            return jnp.mean((pred - yb) ** 2)

        l, g = jax.value_and_grad(loss_fn)(p)
        u, ost = opt.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l

    for i in range(1, n_steps + 1):
        rng, kr = jax.random.split(rng)
        params, opt_state, l = step_fn(params, opt_state, kr)
        if i % 500 == 0 or i == n_steps:
            print(f"  [PolicyPrior] step={i:4d}/{n_steps} | mse={float(l):.5f}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(fser.to_bytes(params))
    print(f"  Saved PolicyPriorNet -> {save_path.name}")
    return net, params


def load_policy_prior(ckpt_path: Path) -> Tuple[PolicyPriorNet, dict]:
    net = PolicyPriorNet()
    template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 46), dtype=jnp.float32))
    params = fser.from_bytes(template, ckpt_path.read_bytes())
    return net, params


def extract_mass_conditioned_features(s: StructuredState, theta_base: jax.Array) -> jax.Array:
    """SE(3)-invariant 46D policy features + 4D label-free IC-CLS log(theta_base) = 50D."""
    base_f = extract_policy_features(s)
    log_tb = jnp.log(jnp.clip(theta_base, 1e-2, 1e3))
    log_tb_b = jnp.broadcast_to(log_tb, base_f.shape[:-1] + (4,))
    return jnp.concatenate([base_f, log_tb_b], axis=-1)


def train_mass_conditioned_policy_prior(
    train_npz_path: Path,
    wm_model,
    wm_params,
    save_path: Path,
    K: int = 16,
    n_steps: int = 2500,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
) -> Tuple[PolicyPriorNet, dict]:
    """Train IC-CLS mass-conditioned PolicyPriorNet strictly on the same offline dataset (zero mass labels)."""
    d = np.load(train_npz_path)
    states = StructuredState(
        p_b=jnp.asarray(d["p_b"][:, :-1]),
        R_b=jnp.asarray(d["R_b"][:, :-1]),
        v_b_body=jnp.asarray(d["v_b_body"][:, :-1]),
        w_b_body=jnp.asarray(d["w_b_body"][:, :-1]),
        q=jnp.asarray(d["q"][:, :-1]),
        qd=jnp.asarray(d["qd"][:, :-1]),
        p_o=jnp.asarray(d["p_o"][:, :-1]),
        R_o=jnp.asarray(d["R_o"][:, :-1]),
        v_o_body=jnp.asarray(d["v_o_body"][:, :-1]),
        w_o_body=jnp.asarray(d["w_o_body"][:, :-1]),
    )
    actions = jnp.asarray(d["actions"])  # (E, T, 8)
    E, T, _ = actions.shape

    # Extract label-free IC-CLS theta_base per episode from the K-step free-flight prefix
    inv_all = jax.vmap(extract_se3_invariant_features)(states)  # (E, T, 42)
    ctx_ep = wm_model.apply(
        wm_params, inv_all[:, :K, :], actions[:, :K, :], method=wm_model.encode_context
    )
    theta_ep = ctx_ep.theta_base  # (E, 4)
    theta_rep = jnp.broadcast_to(theta_ep[:, None, :], (E, T, 4))

    feats = jax.vmap(extract_mass_conditioned_features)(states, theta_rep)  # (E, T, 50)
    final_dist = feats[:, -1, 45]  # dist is index 45
    good_eps = np.asarray(final_dist) < 0.12
    if np.sum(good_eps) < 20:
        good_eps = np.ones(E, dtype=bool)
    X = feats[good_eps].reshape(-1, feats.shape[-1])
    Y = actions[good_eps].reshape(-1, actions.shape[-1])
    n_samples = X.shape[0]
    print(f"Training MassCond-PolicyPriorNet on {int(np.sum(good_eps))} episodes ({n_samples} transitions, 0 mass labels)...")

    net = PolicyPriorNet()
    rng = jax.random.PRNGKey(seed)
    params = net.init(rng, X[:2])
    sched = optax.warmup_cosine_decay_schedule(1e-4, lr, 150, n_steps, 3e-5)
    opt = optax.adamw(sched, weight_decay=1e-4)
    opt_state = opt.init(params)

    @jax.jit
    def step_fn(p, ost, kr):
        idx = jax.random.randint(kr, (batch_size,), 0, n_samples)
        xb, yb = X[idx], Y[idx]

        def loss_fn(p_):
            pred = net.apply(p_, xb)
            return jnp.mean((pred - yb) ** 2)

        l, g = jax.value_and_grad(loss_fn)(p)
        u, ost = opt.update(g, ost, p)
        return optax.apply_updates(p, u), ost, l

    for i in range(1, n_steps + 1):
        rng, kr = jax.random.split(rng)
        params, opt_state, l = step_fn(params, opt_state, kr)
        if i % 500 == 0 or i == n_steps:
            print(f"  [MassCond-PolicyPrior] step={i:4d}/{n_steps} | mse={float(l):.5f}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(fser.to_bytes(params))
    print(f"  Saved MassCond-PolicyPriorNet -> {save_path.name}")
    return net, params


def load_mass_conditioned_policy_prior(ckpt_path: Path) -> Tuple[PolicyPriorNet, dict]:
    net = PolicyPriorNet()
    template = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 50), dtype=jnp.float32))
    params = fser.from_bytes(template, ckpt_path.read_bytes())
    return net, params
