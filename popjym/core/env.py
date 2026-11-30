"""Common protocol for functional POPJym environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import jax
import jax.numpy as jnp

from popjym.core.observability import Observability
from popjym.core.spaces import Box, Discrete, MultiDiscrete, flatdim

State = TypeVar("State")


class POPJymEnv(ABC, Generic[State]):
    """A stateless environment object whose episode data lives in a PyTree.

    Environment instances contain configuration only. ``reset`` and ``step``
    are pure functions and can be closed over directly by :func:`jax.jit`.
    """

    max_episode_length: int
    observation_space: Any
    action_space: Any
    state_space: Any
    observability_level = Observability.PARTIAL
    obs_requires_prev_action = False
    metadata = {"render_modes": []}
    reward_range = (-float("inf"), float("inf"))

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def unwrapped(self):
        return self

    @property
    def num_actions(self) -> int:
        if isinstance(self.action_space, Discrete):
            return self.action_space.n
        if isinstance(self.action_space, MultiDiscrete):
            return int(self.action_space.nvec.prod())
        if isinstance(self.action_space, Box):
            return flatdim(self.action_space)
        raise TypeError("num_actions requires a Discrete, MultiDiscrete or Box space")

    @property
    def observation_size(self) -> int:
        return flatdim(self.observation_space)

    @abstractmethod
    def get_state(self, state: State) -> Any:
        """POPGym privileged state, distinct from the full simulator PyTree."""
        raise NotImplementedError

    @abstractmethod
    def get_obs(self, state: State) -> Any:
        """Observation of the current environment state."""
        raise NotImplementedError

    def last_observation(self, state: State) -> Any:
        """Observation returned by the most recent reset or step."""
        return self.get_obs(state)

    @abstractmethod
    def elapsed_steps(self, state: State) -> jax.Array:
        raise NotImplementedError

    @abstractmethod
    def is_terminated(self, state: State) -> jax.Array:
        raise NotImplementedError

    def is_truncated(self, state: State) -> jax.Array:
        return self.elapsed_steps(state) >= self.max_episode_length

    def is_terminal(self, state: State) -> jax.Array:
        """Whether the episode has ended for either reason."""
        return self.is_terminated(state) | self.is_truncated(state)

    def discount(self, state: State) -> jax.Array:
        """Bootstrap through time limits, but not natural terminal states."""
        return (~self.is_terminated(state)).astype(jnp.float32)

    @abstractmethod
    def reset(self, key: jax.Array) -> tuple[Any, State]:
        raise NotImplementedError

    @abstractmethod
    def step(
        self, key: jax.Array, state: State, action: Any
    ) -> tuple[Any, State, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        raise NotImplementedError

    def sample_action(self, key: jax.Array) -> jax.Array:
        return self.action_space.sample(key)
