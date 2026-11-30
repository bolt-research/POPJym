"""A partially observable Pendulum without angular velocity observations."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from popjym.core.env import POPJymEnv
from popjym.core.spaces import Box


class PendulumState(NamedTuple):
    physical: jax.Array
    num_steps: jax.Array
    last_obs: jax.Array


def _angle_normalize(theta: jax.Array) -> jax.Array:
    return ((theta + jnp.pi) % (2 * jnp.pi)) - jnp.pi


class PositionOnlyPendulum(POPJymEnv[PendulumState]):
    """Pendulum observations without angular velocity."""

    max_speed = 8.0
    max_torque = 2.0
    dt = 0.05
    gravity = 10.0
    mass = 1.0
    length = 1.0

    def __init__(
        self, max_episode_length: int = 200, noise_sigma: float = 0.0, *, g: float = 10.0
    ):
        # Gymnasium keeps the latent angle and angular velocity in float64.
        jax.config.update("jax_enable_x64", True)
        self.max_episode_length = max_episode_length
        self.noise_sigma = noise_sigma
        self.gravity = g
        self.action_space = Box(-self.max_torque, self.max_torque, (1,))
        self.observation_space = Box(-1.0, 1.0, (2,))
        self.state_space = Box(
            (-1.0, -1.0, -self.max_speed), (1.0, 1.0, self.max_speed)
        )

    def get_state(self, state):
        theta, velocity = state.physical
        return jnp.array([jnp.cos(theta), jnp.sin(theta), velocity], jnp.float32)

    def get_obs(self, state):
        return state.last_obs

    def elapsed_steps(self, state):
        return state.num_steps

    def is_terminated(self, state):
        return jnp.bool_(False)

    def _observe(self, physical: jax.Array) -> jax.Array:
        return jnp.array([jnp.cos(physical[0]), jnp.sin(physical[0])], jnp.float32)

    def _add_noise(self, key: jax.Array, obs: jax.Array) -> jax.Array:
        if not np.any(self.noise_sigma):
            return obs
        draw = jax.random.normal(key, obs.shape, dtype=jnp.float64)
        noise = (draw * jnp.asarray(self.noise_sigma)).astype(jnp.float32)
        return jnp.clip(obs + noise, -1.0, 1.0)

    def reset(self, key: jax.Array, *, options: dict | None = None):
        options = options or {}
        x_init = options.get("x_init", jnp.pi)
        y_init = options.get("y_init", 1.0)
        if not isinstance(x_init, jax.core.Tracer) and not isinstance(y_init, jax.core.Tracer):
            x_init, y_init = float(x_init), float(y_init)
            if x_init < 0 or y_init < 0:
                raise ValueError("Pendulum reset requires nonnegative x_init and y_init")
        init_key, noise_key = jax.random.split(key)
        theta_key, velocity_key = jax.random.split(init_key)
        theta = jax.random.uniform(
            theta_key, (), dtype=jnp.float64, minval=-x_init, maxval=x_init
        )
        theta_dot = jax.random.uniform(
            velocity_key, (), dtype=jnp.float64, minval=-y_init, maxval=y_init
        )
        physical = jnp.array([theta, theta_dot], dtype=jnp.float64)
        obs = self._add_noise(noise_key, self._observe(physical))
        return obs, PendulumState(physical, jnp.int32(0), obs)

    def step(self, key: jax.Array, state: PendulumState, action):
        theta, theta_dot = state.physical.astype(jnp.float64)
        torque = jnp.clip(
            jnp.asarray(action).reshape(-1)[0], -self.max_torque, self.max_torque
        )
        cost = _angle_normalize(theta) ** 2 + 0.1 * theta_dot**2 + 0.001 * torque**2
        theta_dot += (
            3 * self.gravity / (2 * self.length) * jnp.sin(theta)
            + 3.0 / (self.mass * self.length**2) * torque
        ) * self.dt
        theta_dot = jnp.clip(theta_dot, -self.max_speed, self.max_speed)
        theta += theta_dot * self.dt
        physical = jnp.array([theta, theta_dot], dtype=jnp.float64)
        raw_reward = -cost
        low = -16.2736044
        transformed = (raw_reward + (0.0 - low) / 2) / ((0.0 - low) / 2)
        reward = (transformed / self.max_episode_length).astype(jnp.float32)
        num_steps = state.num_steps + 1
        obs = self._add_noise(key, self._observe(physical))
        next_state = PendulumState(physical, num_steps, obs)
        return (
            obs,
            next_state,
            reward,
            jnp.bool_(False),
            num_steps >= self.max_episode_length,
            {},
        )


class PositionOnlyPendulumEasy(PositionOnlyPendulum):
    pass


class PositionOnlyPendulumMedium(PositionOnlyPendulum):
    def __init__(self):
        super().__init__(max_episode_length=150)


class PositionOnlyPendulumHard(PositionOnlyPendulum):
    def __init__(self):
        super().__init__(max_episode_length=100)
