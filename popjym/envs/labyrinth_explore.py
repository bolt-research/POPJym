"""A procedurally generated maze in which every free square must be visited."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from popjym.core.maze import FREE, GOAL, NONE, OBSTACLE, MazeEnv, MazeState


class LabyrinthExplore(MazeEnv):
    """Visit every traversable square in a freshly generated perfect maze."""

    def __init__(self, maze_dims=(10, 10), episode_length: int = 1024):
        super().__init__(maze_dims, episode_length)
        self.neg_reward_scale = -1.0 / self.max_episode_length

    def reset(self, key: jax.Array):
        state = self._reset_maze(key)
        # mazelib only records entrance coordinates; Explore never opens the exit.
        state = state._replace(grid=jnp.where(state.grid == GOAL, OBSTACLE, state.grid))
        return self._observation(state, NONE), state

    def is_terminated(self, state):
        return jnp.all((state.grid != OBSTACLE) == state.explored)

    def step(self, key: jax.Array, state: MazeState, action):
        del key
        position = self._move(state, action)
        new_square = ~state.explored[position[0], position[1]]
        explored = state.explored.at[position[0], position[1]].set(True)
        curr_step = state.curr_step + 1
        next_state = MazeState(
            state.grid, explored, position, curr_step, jnp.asarray(action, jnp.int32)
        )
        reward = jnp.where(
            new_square, 1.0 / jnp.sum(state.grid == FREE), self.neg_reward_scale
        ).astype(jnp.float32)
        terminated = jnp.all((state.grid != OBSTACLE) == explored)
        truncated = curr_step == self.max_episode_length - 1
        info = {"position": jnp.array([position[1], position[0]], jnp.int32)}
        return (
            self._observation(next_state, action),
            next_state,
            reward,
            terminated,
            truncated,
            info,
        )


class LabyrinthExploreEasy(LabyrinthExplore):
    pass


class LabyrinthExploreMedium(LabyrinthExplore):
    def __init__(self):
        super().__init__(maze_dims=(14, 14))


class LabyrinthExploreHard(LabyrinthExplore):
    def __init__(self):
        super().__init__(maze_dims=(18, 18))
