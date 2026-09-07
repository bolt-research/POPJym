"""Episodic multi-armed bandits."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box, Discrete


class BanditState(NamedTuple):
    bandits: jax.Array
    num_steps: jax.Array
    last_obs: jax.Array


class MultiarmedBandit(POPJymEnv[BanditState]):
    """Episodic Bernoulli multi-armed bandits."""

    obs_requires_prev_action = True

    def __init__(self, num_bandits: int = 10, episode_length: int = 200):
        self.num_bandits = num_bandits
        self.max_episode_length = episode_length
        self.action_space = Discrete(num_bandits)
        self.observation_space = Discrete(2)
        self.state_space = Box(0, 1, (num_bandits,))

    def get_state(self, state):
        return state.bandits

    def get_obs(self, state):
        return state.last_obs

    def elapsed_steps(self, state):
        return state.num_steps

    def is_terminated(self, state):
        return jnp.bool_(False)

    def reset(self, key: jax.Array):
        bandits = jax.random.uniform(key, (self.num_bandits,), dtype=jnp.float32)
        return jnp.int32(0), BanditState(bandits, jnp.int32(0), jnp.int32(0))

    def step(self, key: jax.Array, state: BanditState, action):
        probability = state.bandits[jnp.asarray(action, dtype=jnp.int32)]
        obs = jax.random.bernoulli(key, probability).astype(jnp.int32)
        reward = jnp.where(obs == 1, 1.0, -1.0) / self.max_episode_length
        truncated = state.num_steps >= self.max_episode_length - 1
        next_state = BanditState(state.bandits, state.num_steps + 1, obs)
        return (
            obs,
            next_state,
            reward.astype(jnp.float32),
            jnp.bool_(False),
            truncated,
            {"bandits": state.bandits},
        )


class MultiarmedBanditEasy(MultiarmedBandit):
    pass


class MultiarmedBanditMedium(MultiarmedBandit):
    def __init__(self):
        super().__init__(num_bandits=20, episode_length=400)


class MultiarmedBanditHard(MultiarmedBandit):
    def __init__(self):
        super().__init__(num_bandits=30, episode_length=600)
