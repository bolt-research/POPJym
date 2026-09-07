"""A procedurally generated maze in which the agent must find the exit."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from popjym.core.maze import GOAL, NONE, MazeEnv, MazeState


class LabyrinthEscape(MazeEnv):
    """Find the goal entrance of a freshly generated perfect maze."""

    def __init__(self, maze_dims=(10, 10), episode_length: int = 1024):
        super().__init__(maze_dims, episode_length)
        self.neg_reward_scale = -1.0 / self.max_episode_length

    def reset(self, key: jax.Array):
        state = self._reset_maze(key)
        return self._observation(state, NONE), state

    def is_terminated(self, state):
        return state.grid[state.position[0], state.position[1]] == GOAL

    def step(self, key: jax.Array, state: MazeState, action):
        del key
        position = self._move(state, action)
        explored = state.explored.at[position[0], position[1]].set(True)
        curr_step = state.curr_step + 1
        next_state = MazeState(
            state.grid, explored, position, curr_step, jnp.asarray(action, jnp.int32)
        )
        at_goal = state.grid[position[0], position[1]] == GOAL
        reward = (self.neg_reward_scale + at_goal.astype(jnp.float32)).astype(
            jnp.float32
        )
        truncated = curr_step == self.max_episode_length - 1
        info = {"position": jnp.array([position[1], position[0]], jnp.int32)}
        return (
            self._observation(next_state, action),
            next_state,
            reward,
            at_goal,
            truncated,
            info,
        )


class LabyrinthEscapeEasy(LabyrinthEscape):
    pass


class LabyrinthEscapeMedium(LabyrinthEscape):
    def __init__(self):
        super().__init__(maze_dims=(14, 14))


class LabyrinthEscapeHard(LabyrinthEscape):
    def __init__(self):
        super().__init__(maze_dims=(18, 18))
