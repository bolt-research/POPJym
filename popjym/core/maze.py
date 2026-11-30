"""Shared JAX maze generation and movement logic for navigation tasks."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.env import POPJymEnv
from popjym.core.spaces import Discrete, MultiDiscrete


class Explored(IntEnum):
    NO = 0
    YES = 1


class Cell(IntEnum):
    FREE = 0
    OBSTACLE = 1
    START = 2
    GOAL = 3
    HIDDEN = 4


class Actions(IntEnum):
    LEFT = 0
    RIGHT = 1
    UP = 2
    DOWN = 3
    NONE = 4


# Integer aliases keep the JAX expressions concise while preserving the
# upstream enum-based public API.
FREE = int(Cell.FREE)
OBSTACLE = int(Cell.OBSTACLE)
START = int(Cell.START)
GOAL = int(Cell.GOAL)
HIDDEN = int(Cell.HIDDEN)
NONE = int(Actions.NONE)


class MazeState(NamedTuple):
    grid: jax.Array
    explored: jax.Array
    position: jax.Array
    curr_step: jax.Array
    last_action: jax.Array


def generate_maze(key: jax.Array, logical_height: int, logical_width: int):
    """Port mazelib's default random Hunt-and-Kill algorithm to JAX.

    Random hunts start walks only from visited cells. Like mazelib, at most
    height * width hunts are attempted; finished mazes can exit early.
    """
    height, width = 2 * logical_height + 1, 2 * logical_width + 1
    num_cells = logical_height * logical_width
    key, start_key = jax.random.split(key)
    start = jax.random.randint(start_key, (), 0, num_cells, dtype=jnp.int32)
    position = jnp.array(
        [2 * (start // logical_width) + 1, 2 * (start % logical_width) + 1], jnp.int32
    )
    grid = jnp.ones((height, width), jnp.int32).at[position[0], position[1]].set(FREE)
    deltas = jnp.array([[-2, 0], [2, 0], [0, -2], [0, 2]], jnp.int32)

    def neighbors(grid, position):
        candidates = position + deltas
        valid = jnp.all(
            (candidates > 0) & (candidates < jnp.array([height - 1, width - 1])), axis=1
        )
        safe = jnp.clip(candidates, 0, jnp.array([height - 1, width - 1]))
        return candidates, valid & (grid[safe[:, 0], safe[:, 1]] == OBSTACLE)

    def walk_cond(carry):
        _, grid, position = carry
        return (grid[position[0], position[1]] == FREE) & jnp.any(
            neighbors(grid, position)[1]
        )

    def walk_body(carry):
        key, grid, position = carry
        key, choice_key = jax.random.split(key)
        candidates, valid = neighbors(grid, position)
        logits = jnp.where(valid, jnp.float32(0), -jnp.inf)
        choice = jax.random.categorical(choice_key, logits)
        target = candidates[choice]
        wall = (position + target) // 2
        grid = grid.at[target[0], target[1]].set(FREE).at[wall[0], wall[1]].set(FREE)
        return key, grid, target

    def hunt_cond(carry):
        _, grid, _, count = carry
        return (count <= height * width) & jnp.any(grid[1::2, 1::2] == OBSTACLE)

    def hunt_body(carry):
        key, grid, position, count = carry
        key, grid, _ = jax.lax.while_loop(walk_cond, walk_body, (key, grid, position))
        key, hunt_key = jax.random.split(key)
        cell = jax.random.randint(hunt_key, (), 0, num_cells, dtype=jnp.int32)
        position = jnp.array(
            [2 * (cell // logical_width) + 1, 2 * (cell % logical_width) + 1], jnp.int32
        )
        return key, grid, position, count + 1

    key, grid, _, _ = jax.lax.while_loop(
        hunt_cond, hunt_body, (key, grid, position, jnp.int32(0))
    )
    key, side_key, start_index_key, goal_index_key = jax.random.split(key, 4)
    side = jax.random.randint(side_key, (), 0, 4, dtype=jnp.int32)

    def border_position(which_side, index_key):
        row = jax.random.randint(index_key, (), 0, logical_height, dtype=jnp.int32)
        col = jax.random.randint(
            jax.random.fold_in(index_key, 1), (), 0, logical_width, dtype=jnp.int32
        )
        branches = (
            lambda _: jnp.array([0, 2 * col + 1], jnp.int32),
            lambda _: jnp.array([2 * row + 1, width - 1], jnp.int32),
            lambda _: jnp.array([height - 1, 2 * col + 1], jnp.int32),
            lambda _: jnp.array([2 * row + 1, 0], jnp.int32),
        )
        return jax.lax.switch(which_side, branches, operand=None)

    start = border_position(side, start_index_key)
    goal = border_position((side + 2) % 4, goal_index_key)
    grid = grid.at[start[0], start[1]].set(START)
    grid = grid.at[goal[0], goal[1]].set(GOAL)
    return grid, start, goal


class MazeEnv(POPJymEnv[MazeState]):
    """Base class shared by POPGym's two navigation environments."""

    obs_requires_prev_action = True

    def __init__(
        self, maze_dims: tuple[int, int] = (10, 10), episode_length: int = 1024
    ):
        if any(d < 6 or d % 2 for d in maze_dims):
            raise ValueError(
                "Maze dimensions must be even and at least 6 (as in mazelib)"
            )
        self.input_dims = tuple(maze_dims)
        self.logical_dims = (maze_dims[0] // 2, maze_dims[1] // 2)
        self.maze_dims = self.logical_dims
        self.grid_shape = (maze_dims[0] + 1, maze_dims[1] + 1)
        self.max_episode_length = episode_length
        self.action_space = Discrete(4)
        self.observation_space = MultiDiscrete(tuple([5] * 9 + [5]))
        self.state_space = MultiDiscrete(
            ((5,) * self.grid_shape[1],) * self.grid_shape[0]
        )

    def get_obs(self, state):
        return self._observation(state, state.last_action)

    def elapsed_steps(self, state):
        return state.curr_step

    def is_truncated(self, state):
        # POPGym checks equality after incrementing the counter in step().
        return (state.curr_step > 0) & (state.curr_step == self.max_episode_length - 1)

    def _reset_maze(self, key: jax.Array):
        grid, start, _ = generate_maze(key, *self.logical_dims)
        explored = jnp.zeros(self.grid_shape, dtype=jnp.bool_)
        explored = explored.at[start[0], start[1]].set(True)
        return MazeState(grid, explored, start, jnp.int32(0), jnp.int32(NONE))

    def _move(self, state: MazeState, action) -> jax.Array:
        deltas = jnp.array([[0, -1], [0, 1], [-1, 0], [1, 0]], dtype=jnp.int32)
        candidate = state.position + deltas[jnp.asarray(action, dtype=jnp.int32)]
        candidate = jnp.clip(candidate, 0, jnp.asarray(self.grid_shape, jnp.int32) - 1)
        return jnp.where(
            state.grid[candidate[0], candidate[1]] == OBSTACLE,
            state.position,
            candidate,
        )

    def _observation(self, state: MazeState, action) -> jax.Array:
        # POPGym caps the inclusive row end at the width and the column end
        # at the height. The padded grid handles the slice's actual boundaries.
        start = jnp.maximum(state.position - 1, 0)
        end = jnp.minimum(
            state.position + 1, jnp.asarray(self.grid_shape[::-1], jnp.int32)
        )
        padded = jnp.pad(state.grid, ((0, 2), (0, 2)), constant_values=OBSTACLE)
        view = jax.lax.dynamic_slice(padded, (start[0], start[1]), (3, 3))
        valid = (jnp.arange(3)[:, None] <= end[0] - start[0]) & (
            jnp.arange(3)[None, :] <= end[1] - start[1]
        )
        view = jnp.where(valid, view, OBSTACLE)
        return jnp.concatenate(
            [view.reshape(-1), jnp.asarray([action], dtype=jnp.int32)]
        ).astype(jnp.int32)

    def get_state(self, state: MazeState) -> jax.Array:
        return jnp.where(state.explored, state.grid, HIDDEN)
