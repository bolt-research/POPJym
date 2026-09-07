"""PyTrees for rollout state, transitions, and the trainable PPO state."""

from typing import Any, NamedTuple

import equinox as eqx
import jax

from popjym.baselines.agents.recurrent import RecurrentActorCritic


class RunnerState(NamedTuple):
    key: jax.Array
    env_state: Any
    observation: Any
    memory: Any
    previous_action: jax.Array
    previous_reward: jax.Array
    starts: jax.Array
    episode_return: jax.Array
    episode_length: jax.Array


class Transition(NamedTuple):
    inputs: jax.Array
    starts: jax.Array
    actions: jax.Array
    log_probs: jax.Array
    values: jax.Array
    rewards: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    next_values: jax.Array
    episode_returns: jax.Array
    episode_lengths: jax.Array


class TrainState(eqx.Module):
    model: RecurrentActorCritic
    optimizer_state: Any
    runner: RunnerState
    updates: jax.Array
