"""Common protocol for functional POPGym environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import jax

State = TypeVar("State")


class POPGymEnv(ABC, Generic[State]):
    """A stateless environment object whose episode data lives in a PyTree.

    Environment instances contain configuration only. ``reset`` and ``step``
    are pure functions and can be closed over directly by :func:`jax.jit`.
    """

    obs_requires_prev_action = False
    max_episode_length: int
    observation_space: Any
    action_space: Any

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
