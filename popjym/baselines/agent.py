"""Equinox actor-critic with a memax recurrent trunk."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from memax.equinox.train_utils import build_named_model

from popjym.core.spaces import Box, Discrete, MultiDiscrete, flatdim, flatten

MEMORY_MODELS = (
    "Identity",
    "GRU",
    "LSTM",
    "Elman",
    "ElmanReLU",
    "MGU",
    "IndRNN",
    "LRU",
    "LinearRNN",
    "FFM",
    "FART",
    "FWP",
    "S6",
    "NMax",
    "Stack",
    "Attention",
    "Attention-RoPE",
    "Attention-ALiBi",
    "DeltaNet",
    "DeltaProduct",
    "GDN",
    "TTTL",
    "TTTL-RoPE",
    "Spherical",
    "PSpherical",
)


class RecurrentActorCritic(eqx.Module):
    """Process one unbatched sequence with explicit episode-start flags.

    ``inputs`` is [time, features]. Batch with ``eqx.filter_vmap``. The returned
    carry is obtained through memax.latest_recurrent_state, including caches
    and complex-valued carries; it is never assumed to be a plain RNN vector.
    """

    memory: Any
    actor: eqx.nn.Linear
    critic: eqx.nn.Linear
    log_std: jax.Array | None
    action_kind: str = eqx.field(static=True)
    action_sizes: tuple = eqx.field(static=True)
    action_shape: tuple = eqx.field(static=True)
    action_low: tuple = eqx.field(static=True)
    action_high: tuple = eqx.field(static=True)

    def __init__(
        self,
        observation_space,
        action_space,
        *,
        key,
        memory="GRU",
        hidden_size=64,
        num_layers=1,
        memory_kwargs=None,
    ):
        if memory not in MEMORY_MODELS:
            raise ValueError(
                f"Unknown memory {memory!r}. Choices: {', '.join(MEMORY_MODELS)}"
            )
        if hidden_size < 4 or num_layers < 1:
            raise ValueError("hidden_size must be >= 4 and num_layers >= 1")
        self.action_shape = action_space.shape
        self.action_low = self.action_high = ()
        if isinstance(action_space, Discrete):
            self.action_kind, self.action_sizes = "discrete", (action_space.n,)
        elif isinstance(action_space, MultiDiscrete):
            self.action_kind = "multidiscrete"
            self.action_sizes = tuple(int(n) for n in action_space.nvec.flat)
        elif isinstance(action_space, Box):
            if not np.issubdtype(action_space.dtype, np.floating):
                raise ValueError("PPO Box actions must have a floating dtype")
            if not np.all(
                np.isfinite(action_space.low)
                & np.isfinite(action_space.high)
                & (action_space.low < action_space.high)
            ):
                raise ValueError(
                    "PPO continuous actions require finite, nondegenerate bounds"
                )
            self.action_kind, self.action_sizes = "box", (flatdim(action_space),)
            self.action_low = tuple(float(x) for x in action_space.low.flat)
            self.action_high = tuple(float(x) for x in action_space.high.flat)
        else:
            raise TypeError(
                "PPO supports Discrete, MultiDiscrete and continuous Box actions"
            )
        memory_key, actor_key, critic_key = jax.random.split(key, 3)
        self.memory = build_named_model(
            model_name=memory,
            input=flatdim(observation_space) + flatdim(action_space) + 1,
            hidden=hidden_size,
            output=hidden_size,
            num_layers=num_layers,
            key=memory_key,
            layer_kwargs=None if memory_kwargs is None else {memory: memory_kwargs},
        )
        self.actor = eqx.nn.Linear(hidden_size, sum(self.action_sizes), key=actor_key)
        self.actor = eqx.tree_at(
            lambda layer: (layer.weight, layer.bias),
            self.actor,
            (self.actor.weight * 0.01, jnp.zeros_like(self.actor.bias)),
        )
        self.critic = eqx.nn.Linear(hidden_size, 1, key=critic_key)
        self.log_std = (
            jnp.zeros(self.action_sizes[0]) if self.action_kind == "box" else None
        )

    def initialize_carry(self):
        return self.memory.initialize_carry()

    def __call__(self, carry, inputs, starts):
        history, features = self.memory(carry, (inputs, starts))
        policy = jax.vmap(self.actor)(features)
        values = jax.vmap(self.critic)(features)[..., 0]
        return self.memory.latest_recurrent_state(history), policy, values

    def _log_std(self):
        return jnp.clip(self.log_std, -5.0, 2.0)

    def sample(self, policy, key, *, deterministic=False):
        """Return environment action, stored policy action, and its log density.

        For Box actions the stored action is the pre-tanh Gaussian sample,
        avoiding unstable inverse-tanh reconstruction during PPO updates.
        """
        if self.action_kind == "box":
            raw = (
                policy
                if deterministic
                else policy
                + jnp.exp(self._log_std()) * jax.random.normal(key, policy.shape)
            )
            low, high = jnp.asarray(self.action_low), jnp.asarray(self.action_high)
            action = low + (jnp.tanh(raw) + 1) * (high - low) / 2
            return action.reshape(self.action_shape), raw, self.log_prob(policy, raw)
        keys = jax.random.split(key, len(self.action_sizes))
        actions, start = [], 0
        for n, subkey in zip(self.action_sizes, keys):
            logits = policy[start : start + n]
            actions.append(
                jnp.argmax(logits)
                if deterministic
                else jax.random.categorical(subkey, logits)
            )
            start += n
        action = jnp.asarray(actions, jnp.int32).reshape(self.action_shape)
        return action, action, self.log_prob(policy, action)

    def log_prob(self, policy, actions):
        if self.action_kind == "box":
            log_std = self._log_std()
            gaussian = (
                -0.5 * ((actions - policy) * jnp.exp(-log_std)) ** 2
                - log_std
                - 0.5 * jnp.log(2 * jnp.pi)
            )
            scale = (jnp.asarray(self.action_high) - jnp.asarray(self.action_low)) / 2
            log_jac = jnp.log(scale) + 2 * (
                jnp.log(2.0) - actions - jax.nn.softplus(-2 * actions)
            )
            return jnp.sum(gaussian - log_jac, axis=-1)
        if self.action_kind == "discrete":
            actions = actions[..., None]
        else:
            actions = actions.reshape(policy.shape[:-1] + (len(self.action_sizes),))
        log_prob, offset = jnp.zeros(policy.shape[:-1]), 0
        for i, n in enumerate(self.action_sizes):
            log_probs = jax.nn.log_softmax(policy[..., offset : offset + n])
            log_prob += jnp.take_along_axis(log_probs, actions[..., i, None], axis=-1)[
                ..., 0
            ]
            offset += n
        return log_prob

    def entropy(self, policy, key):
        if self.action_kind == "box":
            raw = policy + jnp.exp(self._log_std()) * jax.random.normal(
                key, policy.shape
            )
            return -self.log_prob(
                policy, raw
            )  # Reparameterized transformed-entropy estimate.
        entropy, offset = jnp.zeros(policy.shape[:-1]), 0
        for n in self.action_sizes:
            log_probs = jax.nn.log_softmax(policy[..., offset : offset + n])
            entropy -= jnp.sum(jnp.exp(log_probs) * log_probs, axis=-1)
            offset += n
        return entropy


def encode_inputs(env, observation, previous_action, previous_reward, starts):
    """Encode a batch, with no action/reward leakage across episode boundaries."""
    obs = jax.vmap(lambda x: flatten(env.observation_space, x))(observation)
    previous_action = jnp.where(starts[:, None], 0.0, previous_action)
    previous_reward = jnp.where(starts, 0.0, previous_reward)
    return jnp.concatenate((obs, previous_action, previous_reward[:, None]), axis=-1)
