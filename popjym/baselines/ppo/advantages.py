"""Generalized advantage estimation with separate termination and truncation."""

import jax
import jax.numpy as jnp


def compute_gae(
    rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95
):
    """Bootstrap at truncation using the final observation; never cross resets."""

    def backward(advantage, transition):
        reward, value, next_value, term, trunc = transition
        delta = reward + gamma * (~term) * next_value - value
        advantage = delta + gamma * gae_lambda * (~(term | trunc)) * advantage
        return advantage, advantage

    _, advantages = jax.lax.scan(
        backward,
        jnp.zeros_like(values[0]),
        (rewards, values, next_values, terminated, truncated),
        reverse=True,
    )
    return advantages, advantages + values
