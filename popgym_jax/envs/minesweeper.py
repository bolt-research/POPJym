"""Classic Minesweeper with the board obscured."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from popgym_jax.core.env import POPGymEnv
from popgym_jax.core.spaces import Discrete, MultiDiscrete


class HiddenSquare(IntEnum):
    CLEAR = 0
    MINE = 1
    VIEWED = 2


class MineSweeperState(NamedTuple):
    hidden_grid: jax.Array
    neighbor_grid: jax.Array
    timestep: jax.Array


class MineSweeper(POPGymEnv[MineSweeperState]):
    """Minesweeper with the full board hidden from the agent."""

    CLEAR = int(HiddenSquare.CLEAR)
    MINE = int(HiddenSquare.MINE)
    VIEWED = int(HiddenSquare.VIEWED)
    obs_requires_prev_action = True

    def __init__(self, difficulty: str = "easy"):
        settings = {"easy": ((4, 4), 2), "medium": ((6, 6), 6), "hard": ((8, 8), 10)}
        if difficulty not in settings:
            raise ValueError(f"Unknown difficulty: {difficulty}")
        self.dims, self.num_mines = settings[difficulty]
        self.max_episode_length = self.dims[0] * self.dims[1] - self.num_mines
        self.success_reward_scale = 1.0 / self.max_episode_length
        self.fail_reward_scale = -0.5 - self.success_reward_scale
        self.bad_action_reward_scale = -0.5 / (self.max_episode_length - 2)
        self.observation_space = Discrete(min(self.num_mines + 1, 10))
        self.action_space = MultiDiscrete(self.dims)

    def reset(self, key: jax.Array):
        size = self.dims[0] * self.dims[1]
        mines = jax.random.permutation(key, jnp.arange(size))[: self.num_mines]
        flat = jnp.zeros((size,), dtype=jnp.int8).at[mines].set(self.MINE)
        hidden = flat.reshape(self.dims)
        padded = jnp.pad(hidden, ((1, 1), (1, 1)))
        neighbors = jnp.zeros(self.dims, dtype=jnp.int8)
        for dy in range(3):
            for dx in range(3):
                neighbors = neighbors + padded[
                    dy : dy + self.dims[0], dx : dx + self.dims[1]
                ]
        return jnp.int32(0), MineSweeperState(hidden, neighbors, jnp.int32(0))

    def step(self, key: jax.Array, state: MineSweeperState, action):
        del key
        action = jnp.asarray(action, dtype=jnp.int32)
        y, x = action[0], action[1]
        square = state.hidden_grid[y, x]
        is_mine = square == self.MINE
        viewed = square == self.VIEWED
        newly_clear = square == self.CLEAR
        hidden = state.hidden_grid.at[y, x].set(
            jnp.where(newly_clear, self.VIEWED, square)
        )
        reward = jnp.where(
            is_mine,
            self.fail_reward_scale,
            jnp.where(viewed, self.bad_action_reward_scale, self.success_reward_scale),
        ).astype(jnp.float32)
        timestep = state.timestep + 1
        terminated = is_mine | jnp.all(hidden != self.CLEAR)
        truncated = (timestep == self.max_episode_length) & ~terminated
        obs = state.neighbor_grid[y, x].astype(jnp.int32)
        return (
            obs,
            MineSweeperState(hidden, state.neighbor_grid, timestep),
            reward,
            terminated,
            truncated,
            {},
        )


class MineSweeperEasy(MineSweeper):
    pass


class MineSweeperMedium(MineSweeper):
    def __init__(self):
        super().__init__("medium")


class MineSweeperHard(MineSweeper):
    def __init__(self):
        super().__init__("hard")
