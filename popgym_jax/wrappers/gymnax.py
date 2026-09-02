"""A dependency-free adapter for the public Gymnax environment protocol."""

from __future__ import annotations

from functools import partial
from math import prod
from typing import Any, Generic, NamedTuple, TypeVar

import jax
import jax.numpy as jnp

from popgym_jax.core.env import POPGymEnv

State = TypeVar("State")


class EnvParams(NamedTuple):
    """Gymnax-style parameters describing a configured environment."""

    max_steps_in_episode: int


class GymnaxWrapper(Generic[State]):
    """Expose a :class:`POPGymEnv` through the Gymnax API contract.

    The wrapped environment remains the source of static configuration. The
    ``params`` argument is accepted to match Gymnax call sites and exposes the
    configured episode limit. Like Gymnax, :meth:`step` combines termination
    and truncation into ``done`` and automatically resets completed episodes.
    The original flags remain available in ``info``.
    """

    def __init__(self, env: POPGymEnv[State]):
        self._env = env

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    @property
    def default_params(self) -> EnvParams:
        return EnvParams(max_steps_in_episode=self._env.max_episode_length)

    @property
    def name(self) -> str:
        return type(self._env).__name__

    @property
    def num_actions(self) -> int:
        space = self._env.action_space
        if hasattr(space, "n"):
            return int(space.n)
        if hasattr(space, "nvec"):
            return int(prod(space.nvec))
        if hasattr(space, "shape"):
            return int(prod(space.shape))
        raise AttributeError("The wrapped action space has no finite action size")

    def action_space(self, params: EnvParams | None = None):
        del params
        return self._env.action_space

    def observation_space(self, params: EnvParams | None = None):
        del params
        return self._env.observation_space

    def sample_action(
        self, key: jax.Array, params: EnvParams | None = None
    ) -> jax.Array:
        return self.action_space(params).sample(key)

    def reset_env(
        self, key: jax.Array, params: EnvParams | None = None
    ) -> tuple[Any, State]:
        del params
        return self._env.reset(key)

    def step_env(
        self,
        key: jax.Array,
        state: State,
        action: Any,
        params: EnvParams | None = None,
    ) -> tuple[Any, State, jax.Array, jax.Array, dict[str, Any]]:
        del params
        observation, state, reward, terminated, truncated, info = self._env.step(
            key, state, action
        )
        done = jnp.logical_or(terminated, truncated)
        info = {**info, "terminated": terminated, "truncated": truncated}
        return observation, state, reward, done, info

    @partial(jax.jit, static_argnames=("self",))
    def reset(
        self, key: jax.Array, params: EnvParams | None = None
    ) -> tuple[Any, State]:
        if params is None:
            params = self.default_params
        return self.reset_env(key, params)

    @partial(jax.jit, static_argnames=("self",))
    def step(
        self,
        key: jax.Array,
        state: State,
        action: Any,
        params: EnvParams | None = None,
    ) -> tuple[Any, State, jax.Array, jax.Array, dict[str, Any]]:
        if params is None:
            params = self.default_params

        step_key, reset_key = jax.random.split(key)
        observation, step_state, reward, done, info = self.step_env(
            step_key, state, action, params
        )
        reset_observation, reset_state = self.reset_env(reset_key, params)

        state = jax.tree.map(
            lambda reset_value, step_value: jax.lax.select(
                done, reset_value, step_value
            ),
            reset_state,
            step_state,
        )
        observation = jax.tree.map(
            lambda reset_value, step_value: jax.lax.select(
                done, reset_value, step_value
            ),
            reset_observation,
            observation,
        )
        return observation, state, reward, done, info
