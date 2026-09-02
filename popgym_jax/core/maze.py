"""Shared JAX maze generation and movement logic for navigation tasks."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

import jax
import jax.numpy as jnp

from popgym_jax.core.env import POPGymEnv
from popgym_jax.core.spaces import Discrete, MultiDiscrete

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


def generate_maze(key: jax.Array, logical_height: int, logical_width: int):
    """Generate a perfect maze using randomized depth-first search."""

    height = 2 * logical_height + 1
    width = 2 * logical_width + 1
    num_cells = logical_height * logical_width
    key, start_key = jax.random.split(key)
    start_cell = jax.random.randint(start_key, (), 0, num_cells, dtype=jnp.int32)
    start_row, start_col = start_cell // logical_width, start_cell % logical_width
    grid = jnp.ones((height, width), dtype=jnp.int32)
    grid = grid.at[2 * start_row + 1, 2 * start_col + 1].set(FREE)
    visited = jnp.zeros((num_cells,), dtype=jnp.bool_).at[start_cell].set(True)
    stack = jnp.zeros((num_cells,), dtype=jnp.int32).at[0].set(start_cell)

    def condition(carry):
        return carry[-1] < num_cells

    def body(carry):
        current_key, current_grid, current_visited, current_stack, top, count = carry
        cell = current_stack[top - 1]
        row, col = cell // logical_width, cell % logical_width
        neighbor_rows = jnp.array([row, row, row - 1, row + 1])
        neighbor_cols = jnp.array([col - 1, col + 1, col, col])
        in_bounds = (
            (neighbor_rows >= 0)
            & (neighbor_rows < logical_height)
            & (neighbor_cols >= 0)
            & (neighbor_cols < logical_width)
        )
        safe_rows = jnp.clip(neighbor_rows, 0, logical_height - 1)
        safe_cols = jnp.clip(neighbor_cols, 0, logical_width - 1)
        neighbor_cells = safe_rows * logical_width + safe_cols
        valid = in_bounds & ~current_visited[neighbor_cells]
        current_key, choice_key = jax.random.split(current_key)
        choice = jax.random.categorical(
            choice_key, jnp.where(valid, 0.0, -jnp.inf)
        ).astype(jnp.int32)

        def advance(values):
            g, v, s, stack_top, visited_count = values
            next_cell = neighbor_cells[choice]
            next_row, next_col = safe_rows[choice], safe_cols[choice]
            current_y, current_x = 2 * row + 1, 2 * col + 1
            next_y, next_x = 2 * next_row + 1, 2 * next_col + 1
            wall_y, wall_x = (current_y + next_y) // 2, (current_x + next_x) // 2
            g = g.at[wall_y, wall_x].set(FREE).at[next_y, next_x].set(FREE)
            v = v.at[next_cell].set(True)
            s = s.at[stack_top].set(next_cell)
            return g, v, s, stack_top + 1, visited_count + 1

        def backtrack(values):
            g, v, s, stack_top, visited_count = values
            return g, v, s, stack_top - 1, visited_count

        current_grid, current_visited, current_stack, top, count = jax.lax.cond(
            jnp.any(valid),
            advance,
            backtrack,
            (current_grid, current_visited, current_stack, top, count),
        )
        return current_key, current_grid, current_visited, current_stack, top, count

    key, grid, _, _, _, _ = jax.lax.while_loop(
        condition,
        body,
        (key, grid, visited, stack, jnp.int32(1), jnp.int32(1)),
    )
    key, side_key, start_index_key, goal_index_key = jax.random.split(key, 4)
    side = jax.random.randint(side_key, (), 0, 4, dtype=jnp.int32)

    def border_position(which_side, index_key):
        row = jax.random.randint(index_key, (), 0, logical_height)
        col = jax.random.randint(jax.random.fold_in(index_key, 1), (), 0, logical_width)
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


class MazeEnv(POPGymEnv[MazeState]):
    """Base class shared by POPGym's two navigation environments."""

    obs_requires_prev_action = True

    def __init__(self, maze_dims: tuple[int, int] = (10, 10), episode_length: int = 1024):
        if maze_dims[0] % 2 or maze_dims[1] % 2:
            raise ValueError("Maze dimensions must be even")
        self.input_dims = tuple(maze_dims)
        self.logical_dims = (maze_dims[0] // 2, maze_dims[1] // 2)
        self.grid_shape = (maze_dims[0] + 1, maze_dims[1] + 1)
        self.max_episode_length = episode_length
        self.action_space = Discrete(4)
        self.observation_space = MultiDiscrete(tuple([5] * 9 + [5]))

    def _reset_maze(self, key: jax.Array):
        grid, start, _ = generate_maze(key, *self.logical_dims)
        explored = jnp.zeros(self.grid_shape, dtype=jnp.bool_)
        explored = explored.at[start[0], start[1]].set(True)
        return MazeState(grid, explored, start, jnp.int32(0))

    def _move(self, state: MazeState, action) -> jax.Array:
        deltas = jnp.array([[0, -1], [0, 1], [-1, 0], [1, 0]], dtype=jnp.int32)
        candidate = state.position + deltas[jnp.asarray(action, dtype=jnp.int32)]
        candidate = jnp.clip(candidate, 0, jnp.asarray(self.grid_shape) - 1)
        return jnp.where(
            state.grid[candidate[0], candidate[1]] == OBSTACLE,
            state.position,
            candidate,
        )

    def _observation(self, state: MazeState, action) -> jax.Array:
        padded = jnp.pad(state.grid, ((1, 1), (1, 1)), constant_values=OBSTACLE)
        view = jax.lax.dynamic_slice(
            padded, (state.position[0], state.position[1]), (3, 3)
        )
        return jnp.concatenate(
            [view.reshape(-1), jnp.asarray([action], dtype=jnp.int32)]
        ).astype(jnp.int32)

    def get_state(self, state: MazeState) -> jax.Array:
        return jnp.where(state.explored, state.grid, HIDDEN)
