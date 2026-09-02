"""A partially observable Pendulum without angular velocity observations."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popgym_jax.core.env import POPGymEnv
from popgym_jax.core.spaces import Box


class PendulumState(NamedTuple):
    physical: jax.Array
    num_steps: jax.Array


def _angle_normalize(theta: jax.Array) -> jax.Array:
    return ((theta + jnp.pi) % (2 * jnp.pi)) - jnp.pi


class PositionOnlyPendulum(POPGymEnv[PendulumState]):
    """Pendulum observations without angular velocity."""

    max_speed = 8.0
    max_torque = 2.0
    dt = 0.05
    gravity = 10.0
    mass = 1.0
    length = 1.0

    def __init__(self, max_episode_length: int = 200, noise_sigma: float = 0.0):
        self.max_episode_length = max_episode_length
        self.noise_sigma = noise_sigma
        self.action_space = Box(-self.max_torque, self.max_torque, (1,))
        self.observation_space = Box(-1.0, 1.0, (2,))

    def _observe(self, physical: jax.Array) -> jax.Array:
        return jnp.array([jnp.cos(physical[0]), jnp.sin(physical[0])], jnp.float32)

    def _add_noise(self, key: jax.Array, obs: jax.Array) -> jax.Array:
        if self.noise_sigma == 0:
            return obs
        noise = jax.random.normal(key, obs.shape, dtype=jnp.float32) * self.noise_sigma
        return jnp.clip(obs + noise, -1.0, 1.0)

    def reset(self, key: jax.Array):
        init_key, noise_key = jax.random.split(key)
        theta_key, velocity_key = jax.random.split(init_key)
        theta = jax.random.uniform(theta_key, (), minval=-jnp.pi, maxval=jnp.pi)
        theta_dot = jax.random.uniform(velocity_key, (), minval=-1.0, maxval=1.0)
        physical = jnp.array([theta, theta_dot], dtype=jnp.float32)
        state = PendulumState(physical, jnp.int32(0))
        return self._add_noise(noise_key, self._observe(physical)), state

    def step(self, key: jax.Array, state: PendulumState, action):
        theta, theta_dot = state.physical
        torque = jnp.clip(jnp.asarray(action).reshape(-1)[0], -self.max_torque, self.max_torque)
        cost = _angle_normalize(theta) ** 2 + 0.1 * theta_dot**2 + 0.001 * torque**2
        theta_dot += (
            3 * self.gravity / (2 * self.length) * jnp.sin(theta)
            + 3.0 / (self.mass * self.length**2) * torque
        ) * self.dt
        theta_dot = jnp.clip(theta_dot, -self.max_speed, self.max_speed)
        theta += theta_dot * self.dt
        physical = jnp.array([theta, theta_dot], dtype=jnp.float32)
        raw_reward = -cost
        low = -16.2736044
        transformed = (raw_reward + (0.0 - low) / 2) / ((0.0 - low) / 2)
        reward = (transformed / self.max_episode_length).astype(jnp.float32)
        num_steps = state.num_steps + 1
        next_state = PendulumState(physical, num_steps)
        obs = self._add_noise(key, self._observe(physical))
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
