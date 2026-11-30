"""A dependency-free adapter for the public Gymnax environment protocol."""

from __future__ import annotations

from functools import partial
from typing import Any, Generic, NamedTuple, TypeVar

import jax
import jax.numpy as jnp

from popjym.core.env import POPJymEnv

State = TypeVar("State")


class EnvParams(NamedTuple):
    """Gymnax-style parameters describing a configured environment."""

    max_steps_in_episode: int

    def replace(self, **kwargs):
        """Flax-style functional parameter replacement without requiring Flax."""
        return self._replace(**kwargs)


class GymnaxWrapper(Generic[State]):
    """Expose a :class:`POPJymEnv` through the Gymnax API contract.

    The wrapped environment remains the source of static configuration. The
    ``params`` argument can shorten the native episode limit without changing
    reward scaling. ``legacy`` returns five values including ``done``;
    ``v1`` returns six values with separate termination/truncation flags.
    Both auto-reset and preserve the final observation and flags in ``info``.
    Space methods return native POPJym spaces without requiring Gymnax.
    """

    def __init__(self, env: POPJymEnv[State], *, api_version: str = "legacy"):
        if api_version not in ("legacy", "v1"):
            raise ValueError(
                "api_version must be 'legacy' (five values) or 'v1' (six values)"
            )
        self._env = env
        self.api_version = api_version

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
        return self._env.num_actions

    def action_space(self, params: EnvParams | None = None):
        del params
        return self._env.action_space

    def observation_space(self, params: EnvParams | None = None):
        del params
        return self._env.observation_space

    def state_space(self, params: EnvParams | None = None):
        """Space of ``get_state(state)``, the POPGym privileged state."""
        del params
        return self._env.state_space

    def get_state(self, state, params=None):
        del params
        return self._env.get_state(state)

    def get_obs(self, state, params=None, key=None):
        del params, key
        return self._env.get_obs(state)

    def observe(self, key, state, action=None, params=None):
        del key, action, params
        return self._env.last_observation(state)

    def is_terminated(self, state, params=None):
        del params
        return self._env.is_terminated(state)

    def is_truncated(self, state, params=None):
        params = self.default_params if params is None else params
        extra_limit = (params.max_steps_in_episode < self._env.max_episode_length) & (
            self._env.elapsed_steps(state) >= params.max_steps_in_episode
        )
        return self._env.is_truncated(state) | extra_limit

    def is_terminal(self, state, params=None):
        if self.api_version == "v1":
            return self.is_terminated(state, params)
        return self.is_terminated(state, params) | self.is_truncated(state, params)

    def discount(self, state, params=None):
        del params
        return self._env.discount(state)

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
        params = self.default_params if params is None else params
        observation, state, reward, terminated, truncated, info = self._env.step(
            key, state, action
        )
        extra_limit = (params.max_steps_in_episode < self._env.max_episode_length) & (
            self._env.elapsed_steps(state) >= params.max_steps_in_episode
        )
        truncated = truncated | extra_limit
        done = jnp.logical_or(terminated, truncated)
        info = {
            **info,
            "terminated": terminated,
            "truncated": truncated,
            "discount": (~terminated).astype(jnp.float32),
            "final_observation": observation,
        }
        return (
            observation,
            state,
            reward,
            (terminated if self.api_version == "v1" else done),
            info,
        )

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
    ) -> (
        tuple[Any, State, jax.Array, jax.Array, dict[str, Any]]
        | tuple[Any, State, jax.Array, jax.Array, jax.Array, dict[str, Any]]
    ):
        if params is None:
            params = self.default_params

        step_key, reset_key = jax.random.split(key)
        observation, step_state, reward, _, info = self.step_env(
            step_key, state, action, params
        )
        done = info["terminated"] | info["truncated"]
        reset_observation, reset_state = self.reset_env(reset_key, params)

        def select(reset_value, step_value):
            return jax.lax.select(done, reset_value, step_value)

        state = jax.tree.map(select, reset_state, step_state)
        observation = jax.tree.map(select, reset_observation, observation)
        if self.api_version == "v1":
            return (
                observation,
                state,
                reward,
                info["terminated"],
                info["truncated"],
                info,
            )
        return observation, state, reward, done, info
