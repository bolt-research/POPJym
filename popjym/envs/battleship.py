"""Classic Battleship with a hidden board and hit/miss observations."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from popjym.core.env import POPJymEnv
from popjym.core.spaces import Discrete, MultiDiscrete, TupleSpace


class BattleshipState(NamedTuple):
    board: jax.Array
    guesses: jax.Array
    hits: jax.Array
    num_steps: jax.Array
    last_obs: jax.Array


class Battleship(POPJymEnv[BattleshipState]):
    """Classic Battleship with a hidden board and hit/miss observations."""

    obs_requires_prev_action = True

    def __init__(
        self, board_size: int = 10, ship_sizes: tuple[int, ...] = (2, 3, 3, 4)
    ):
        self.board_size = board_size
        self.ship_sizes = tuple(ship_sizes)
        self.needed_hits = sum(self.ship_sizes)
        self.max_episode_length = board_size**2
        self.action_space = MultiDiscrete((board_size, board_size))
        self.observation_space = Discrete(2)
        grid_space = MultiDiscrete(((2,) * board_size,) * board_size)
        self.state_space = TupleSpace((grid_space, grid_space, self.observation_space))

    def get_state(self, state):
        return (
            state.board.astype(jnp.int32),
            state.guesses.astype(jnp.int32),
            state.last_obs,
        )

    def get_obs(self, state):
        return state.last_obs

    def elapsed_steps(self, state):
        return state.num_steps

    def is_terminated(self, state):
        return state.hits == self.needed_hits

    def _place_ship(self, key: jax.Array, board: jax.Array, ship_size: int):
        size = self.board_size
        ys, xs = jnp.indices((size, size))

        def condition(carry):
            _, _, valid = carry
            return ~valid

        def body(carry):
            current_key, current_board, _ = carry
            current_key, start_key, axis_key, sign_key = jax.random.split(
                current_key, 4
            )
            start = jax.random.randint(start_key, (2,), 0, size, dtype=jnp.int32)
            axis = jax.random.randint(axis_key, (), 0, 2, dtype=jnp.int32)
            positive = jax.random.bernoulli(sign_key, p=jnp.float32(0.5))
            sign = jnp.where(positive, 1, -1)
            end = start.at[axis].add(sign * (ship_size - 1))
            in_bounds = jnp.all((end >= 0) & (end < size))
            low = jnp.minimum(start, end)
            high = jnp.maximum(start, end)
            vertical = (xs == start[1]) & (ys >= low[0]) & (ys <= high[0])
            horizontal = (ys == start[0]) & (xs >= low[1]) & (xs <= high[1])
            segment = jnp.where(axis == 0, vertical, horizontal)
            valid = in_bounds & ~jnp.any(current_board & segment)
            return current_key, jnp.where(valid & segment, True, current_board), valid

        return jax.lax.while_loop(condition, body, (key, board, jnp.bool_(False)))[:2]

    def reset(self, key: jax.Array):
        board = jnp.zeros((self.board_size, self.board_size), dtype=jnp.bool_)
        for ship_size in self.ship_sizes:
            key, board = self._place_ship(key, board, ship_size)
        state = BattleshipState(
            board,
            jnp.zeros_like(board),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
        )
        return jnp.int32(0), state

    def step(self, key: jax.Array, state: BattleshipState, action):
        del key
        action = jnp.asarray(action, dtype=jnp.int32)
        y, x = action[0], action[1]
        hit = state.board[y, x] & ~state.guesses[y, x]
        guesses = state.guesses.at[y, x].set(True)
        hits = state.hits + hit.astype(jnp.int32)
        num_steps = state.num_steps + 1
        obs = hit.astype(jnp.int32)
        reward = jnp.where(
            hit,
            1.0 / self.needed_hits,
            -1.0 / (self.max_episode_length - self.needed_hits),
        ).astype(jnp.float32)
        terminated = hits == self.needed_hits
        truncated = num_steps >= self.max_episode_length
        next_state = BattleshipState(state.board, guesses, hits, num_steps, obs)
        return obs, next_state, reward, terminated, truncated, {}


class BattleshipEasy(Battleship):
    def __init__(self):
        super().__init__(board_size=8)


class BattleshipMedium(Battleship):
    pass


class BattleshipHard(Battleship):
    def __init__(self):
        super().__init__(board_size=12)
