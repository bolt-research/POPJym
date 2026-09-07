"""Observation encoding and previous-action/reward inputs for recurrent agents."""

import jax
import jax.numpy as jnp

from popjym.core.spaces import flatten


def encode_inputs(env, observation, previous_action, previous_reward, starts):
    """Encode a batch, with no action/reward leakage across episode boundaries."""
    obs = jax.vmap(lambda x: flatten(env.observation_space, x))(observation)
    previous_action = jnp.where(starts[:, None], 0.0, previous_action)
    previous_reward = jnp.where(starts, 0.0, previous_reward)
    return jnp.concatenate((obs, previous_action, previous_reward[:, None]), axis=-1)
