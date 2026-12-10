"""Pure-JAX GPU-Vectorized PPO Baseline directly on SpaceCapture-MJX (PureJaxRL style).

Provides a strong, fair, high-throughput model-free RL baseline using the exact same
SE(3)-invariant observation space and base-attitude-penalized reward as CoMo-WM.
"""

from __future__ import annotations

from typing import NamedTuple, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax


class ActorCritic(nn.Module):
    action_dim: int = 8
    hidden_dim: int = 256

    @nn.compact
    def __call__(self, x: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        init_h = nn.initializers.orthogonal(jnp.sqrt(2.0))
        init_out = nn.initializers.orthogonal(0.01)

        # Actor head
        a = x
        for _ in range(3):
            a = nn.tanh(nn.Dense(self.hidden_dim, kernel_init=init_h)(a))
        mean = nn.tanh(nn.Dense(self.action_dim, kernel_init=init_out)(a))
        log_std = self.param(
            "log_std", lambda rng: jnp.full((self.action_dim,), -0.5, dtype=jnp.float32)
        )
        log_std = jnp.clip(log_std, -3.0, 0.5)

        # Critic head
        v = x
        for _ in range(3):
            v = nn.tanh(nn.Dense(self.hidden_dim, kernel_init=init_h)(v))
        value = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.0))(v)[..., 0]
        return mean, log_std, value


class ObsNormState(NamedTuple):
    mean: jax.Array
    var: jax.Array
    count: jax.Array


def obs_norm_init(obs_dim: int) -> ObsNormState:
    return ObsNormState(
        mean=jnp.zeros((obs_dim,), dtype=jnp.float32),
        var=jnp.ones((obs_dim,), dtype=jnp.float32),
        count=jnp.array(1e-4, dtype=jnp.float32),
    )


def obs_norm_update(st: ObsNormState, batch_obs: jax.Array) -> ObsNormState:
    flat = batch_obs.reshape(-1, batch_obs.shape[-1])
    b_mean = jnp.mean(flat, axis=0)
    b_var = jnp.var(flat, axis=0)
    b_count = jnp.array(flat.shape[0], dtype=jnp.float32)

    delta = b_mean - st.mean
    tot_count = st.count + b_count
    new_mean = st.mean + delta * (b_count / tot_count)
    m_a = st.var * st.count
    m_b = b_var * b_count
    M2 = m_a + m_b + (delta**2) * (st.count * b_count / tot_count)
    new_var = M2 / tot_count
    return ObsNormState(mean=new_mean, var=new_var, count=tot_count)


def obs_normalize(st: ObsNormState, obs: jax.Array) -> jax.Array:
    return jnp.clip((obs - st.mean) / jnp.sqrt(st.var + 1e-6), -10.0, 10.0)


def gaussian_log_prob(mean: jax.Array, log_std: jax.Array, action: jax.Array) -> jax.Array:
    std = jnp.exp(log_std)
    var = std * std
    log_p = -0.5 * (((action - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))
    return jnp.sum(log_p, axis=-1)


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    return jnp.sum(log_std + 0.5 * (1.0 + jnp.log(2.0 * jnp.pi)), axis=-1)


class Transition(NamedTuple):
    obs: jax.Array
    action: jax.Array
    log_prob: jax.Array
    reward: jax.Array
    done: jax.Array
    value: jax.Array
    captured: jax.Array
    ejected: jax.Array
    max_att_deg: jax.Array
    pos_err: jax.Array
