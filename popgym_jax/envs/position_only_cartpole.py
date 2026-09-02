"""A partially observable CartPole exposing positions but not velocities."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from popgym_jax.core.env import POPGymEnv
from popgym_jax.core.spaces import Box, Discrete


class CartPoleState(NamedTuple):
    physical: jax.Array
    num_steps: jax.Array


class _CartPole(POPGymEnv[CartPoleState]):
    gravity = 9.8
    masscart = 1.0
    masspole = 0.1
    total_mass = masscart + masspole
    length = 0.5
    polemass_length = masspole * length
    force_mag = 10.0
    tau = 0.02
    theta_threshold_radians = 12 * 2 * math.pi / 360
    x_threshold = 2.4

    def __init__(
        self,
        max_episode_length: int = 200,
        observable: str = "position",
        noise_sigma: float = 0.0,
    ):
        self.max_episode_length = max_episode_length
        self.observable = observable
        self.noise_sigma = noise_sigma
        self.action_space = Discrete(2)
        high = 2 * self.x_threshold if observable == "position" else jnp.inf
        self.observation_space = Box(-float(high), float(high), (2,))

    def _observe(self, physical: jax.Array) -> jax.Array:
        if self.observable == "position":
            return physical[jnp.array([0, 2])]
        return physical[jnp.array([1, 3])]

    def _add_noise(self, key: jax.Array, obs: jax.Array) -> jax.Array:
        if self.noise_sigma == 0:
            return obs
        noise = jax.random.normal(key, obs.shape, dtype=jnp.float32) * self.noise_sigma
        if self.observable == "position":
            high = jnp.array(
                [2 * self.x_threshold, 2 * self.theta_threshold_radians], jnp.float32
            )
            return jnp.clip(obs + noise, -high, high)
        return obs + noise

    def reset(self, key: jax.Array):
        init_key, noise_key = jax.random.split(key)
        physical = jax.random.uniform(
            init_key, (4,), minval=-0.05, maxval=0.05, dtype=jnp.float32
        )
        state = CartPoleState(physical, jnp.int32(0))
        return self._add_noise(noise_key, self._observe(physical)), state

    def step(self, key: jax.Array, state: CartPoleState, action):
        x, x_dot, theta, theta_dot = state.physical
        force = jnp.where(jnp.asarray(action) == 1, self.force_mag, -self.force_mag)
        costheta = jnp.cos(theta)
        sintheta = jnp.sin(theta)
        temp = (
            force + self.polemass_length * theta_dot**2 * sintheta
        ) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length
            * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        physical = jnp.array(
            [
                x + self.tau * x_dot,
                x_dot + self.tau * xacc,
                theta + self.tau * theta_dot,
                theta_dot + self.tau * thetaacc,
            ],
            dtype=jnp.float32,
        )
        num_steps = state.num_steps + 1
        terminated = (
            (physical[0] < -self.x_threshold)
            | (physical[0] > self.x_threshold)
            | (physical[2] < -self.theta_threshold_radians)
            | (physical[2] > self.theta_threshold_radians)
        )
        truncated = num_steps >= self.max_episode_length
        next_state = CartPoleState(physical, num_steps)
        obs = self._add_noise(key, self._observe(physical))
        reward = jnp.float32(1.0 / self.max_episode_length)
        return obs, next_state, reward, terminated, truncated, {}


class PositionOnlyCartPole(_CartPole):
    def __init__(
        self, max_episode_length: int = 200, noise_sigma: float = 0.0
    ):
        super().__init__(
            max_episode_length=max_episode_length,
            observable="position",
            noise_sigma=noise_sigma,
        )


class PositionOnlyCartPoleEasy(PositionOnlyCartPole):
    pass


class PositionOnlyCartPoleMedium(PositionOnlyCartPole):
    def __init__(self):
        super().__init__(max_episode_length=400)


class PositionOnlyCartPoleHard(PositionOnlyCartPole):
    def __init__(self):
        super().__init__(max_episode_length=600)
